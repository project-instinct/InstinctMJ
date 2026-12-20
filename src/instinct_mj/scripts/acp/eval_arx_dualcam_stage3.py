"""Render REAL MuJoCo Dual-PiP videos for Stage 3 Zero-Reference Free-Goal Door Opening & Forward Walking."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from instinct_mj.rl.acp.arx_depth_stage2 import DEPTH_HIST_LEN
from instinct_mj.rl.acp.arx_dualcam_acp import (
    DualCamAttentionContactPlanner,
    DualCamTrackerAC,
    DualDepthCameraGPU,
)
from instinct_mj.rl.acp.arx_dualcam_stage3 import (
    FREE_EVAL_SCENARIOS,
    assemble_stage3_free_obs,
)
from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import ACT_DIM, PROPRIO_HIST, GenericArxEnvHelper
from instinct_mj.rl.supermimic.rotations import quat_to_mat
from instinct_mj.scripts.acp.eval_arx_dualcam import _colorize_depth


@torch.no_grad()
def render_stage3_free(
    checkpoint: str,
    out_dir: Path,
    scenarios: list[str] | None = None,
    max_steps: int = 400,
    width: int = 960,
    height: int = 544,
    fps: int = 25,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    meta = json.loads(Path(ck["meta_path"]).read_text())
    ds = load_arx_dynamic_dataset(cfg["dataset"], meta, device=device)
    helper = GenericArxEnvHelper(ds, meta, device=device)
    cam = DualDepthCameraGPU(meta, ds, device=device)

    ac = DualCamTrackerAC().to(device)
    state_key = "ac_ema" if ("ac_ema" in ck and "best_tag" not in ck) else "ac"
    ac.load_state_dict(ck[state_key])
    ac.eval()

    planner = DualCamAttentionContactPlanner().to(device)
    planner.load_state_dict(ck["planner"])
    planner.eval()

    m = make_eval_mj_model(dt=float(meta["timestep"]))
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=height, width=width)
    latch_id = int(meta["latch_act_id"])

    m_j_qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
    m_j_vadr = {m.joint(j).name: int(m.jnt_dofadr[j]) for j in range(m.njnt)}
    m_uni = mujoco.MjModel.from_xml_path(meta["xml"])
    u2m_q = np.zeros(m_uni.nq, dtype=np.int64)
    u2m_v = np.zeros(m_uni.nv, dtype=np.int64)
    for j in range(m_uni.njnt):
        jn = m_uni.joint(j).name
        qa, va = int(m_uni.jnt_qposadr[j]), int(m_uni.jnt_dofadr[j])
        mqa, mva = m_j_qadr[jn], m_j_vadr[jn]
        nq_j = 7 if m_uni.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        nv_j = 6 if m_uni.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        u2m_q[qa : qa + nq_j] = np.arange(mqa, mqa + nq_j)
        u2m_v[va : va + nv_j] = np.arange(mva, mva + nv_j)
    m2u_q = np.argsort(u2m_q)
    m2u_v = np.argsort(u2m_v)

    ref_name = "push_right_729" if "push_right_729" in ds.clip_names else "open_go_729"
    ref_cid = ds.clip_names.index(ref_name)
    q_template = ds.qpos[int(ds.clip_starts[ref_cid].item())].cpu().numpy().copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    step_stride = max(1, int(round(50 / fps)))

    for idx, sc in enumerate(FREE_EVAL_SCENARIOS):
        if scenarios and sc["name"] not in scenarios:
            continue
        q0 = q_template.copy()
        q0[0], q0[1], q0[2] = sc["x"], sc["y"], 0.77
        cy, sy = math.cos(0.5 * sc["yaw"]), math.sin(0.5 * sc["yaw"])
        q0[3], q0[4], q0[5], q0[6] = cy, 0.0, 0.0, sy
        q0[meta["door_qadr"]] = math.radians(sc["door_deg"])
        q0[meta["handle_qadr"]] = 0.0

        d.qpos[u2m_q] = q0
        d.qvel[u2m_v] = 0.0
        mujoco.mj_forward(m, d)
        locked = bool(sc["locked"])

        q_t = torch.tensor(d.qpos[m2u_q], dtype=torch.float32, device=device).unsqueeze(0)
        v_t = torch.tensor(d.qvel[m2u_v], dtype=torch.float32, device=device).unsqueeze(0)
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=device)
        prop_hist = helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()
        dn0, _, fw0, _ = cam.render_both(q_t, noise_scale=0.0)
        down_hist = dn0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        fwd_hist = fw0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        goal_w = torch.tensor([[sc["gx"], sc["gy"], 0.76]], dtype=torch.float32, device=device)
        goal_yaw = torch.tensor([math.pi], dtype=torch.float32, device=device)

        vcam = mujoco.MjvCamera()
        vcam.type = mujoco.mjtCamera.mjCAMERA_FREE
        vcam.azimuth, vcam.elevation, vcam.distance = 140.0, -20.0, 3.0

        frames = []
        max_door = float(sc["door_deg"])
        min_x = float(sc["x"])
        unlocked_ever = not locked
        fell = False
        da_sq = []
        steps = 0

        for step in range(max_steps):
            lk_t = torch.tensor([locked], dtype=torch.bool, device=device)
            vec_obs, dstack, _, pack = assemble_stage3_free_obs(
                helper, cam, planner, q_t, v_t, lk_t, prop_hist, down_hist, fwd_hist, goal_w, goal_yaw, noise_scale=0.0
            )
            down_hist = torch.cat([down_hist[:, 1:], pack["d_dn"].unsqueeze(1)], dim=1)
            fwd_hist = torch.cat([fwd_hist[:, 1:], pack["d_fw"].unsqueeze(1)], dim=1)

            if step % step_stride == 0:
                pelv = d.qpos[m_j_qadr["floating_base_joint"] : m_j_qadr["floating_base_joint"] + 3]
                vcam.lookat[:] = [pelv[0] + 0.2, pelv[1], 0.80]
                renderer.update_scene(d, camera=vcam)
                img = renderer.render().copy()
                inset_fwd = _colorize_depth(pack["d_fw"][0].cpu().numpy(), scale=2, border_rgb=(245, 225, 120), label="CAM2 FWD 18d 60x80")
                inset_dn = _colorize_depth(pack["d_dn"][0].cpu().numpy(), scale=4, border_rgb=(110, 235, 255), label="CAM1 DN 48d 24x32")
                fh, fw = inset_fwd.shape[:2]
                dh, dw = inset_dn.shape[:2]
                x_fwd = width - 12 - fw
                x_dn = x_fwd - 8 - dw
                img[12 : 12 + fh, x_fwd : x_fwd + fw] = inset_fwd
                img[12 : 12 + dh, x_dn : x_dn + dw] = inset_dn
                frames.append(img)

            a = ac.act(vec_obs, dstack)
            if step > 0:
                da_sq.append(float(((a[0, :29] - a_prev[0, :29]) ** 2).mean().item()))
            u = helper.action_to_ctrl(a, action_scale=float(cfg.get("action_scale", 0.25)))[0].cpu().numpy()

            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
                unlocked_ever = True
            elif (not locked) and d_q < DOOR_RELOCK_RAD and h_q < HANDLE_RELOCK_RAD and d_v < 0.0:
                locked = True
            kp_l = LATCH_KP if locked else 0.0
            kv_l = LATCH_KV if locked else 0.0
            m.actuator_gainprm[latch_id, 0] = kp_l
            m.actuator_biasprm[latch_id, 1] = -kp_l
            m.actuator_biasprm[latch_id, 2] = -kv_l

            d.ctrl[:] = u
            for _ in range(4):
                mujoco.mj_step(m, d)

            q_t = torch.tensor(d.qpos[m2u_q], dtype=torch.float32, device=device).unsqueeze(0)
            v_t = torch.tensor(d.qvel[m2u_v], dtype=torch.float32, device=device).unsqueeze(0)
            a_prev = a
            prop_hist = torch.cat([prop_hist[:, 1:], helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1)], dim=1)
            max_door = max(max_door, float(np.degrees(d_q)))
            min_x = min(min_x, float(q_t[0, 0].item()))
            steps = step + 1
            if float(q_t[0, 2].item()) < 0.44 or float(quat_to_mat(q_t[:, 3:7])[0, 2, 2].item()) < 0.55:
                fell = True
                break
            if float(q_t[0, 0].item()) <= sc["gx"] + 0.45:
                break

        mp4 = out_dir / f"arx_s3_{idx+1:02d}_{sc['name']}.mp4"
        imageio.mimsave(str(mp4), frames, fps=fps, codec="libx264", quality=8)
        da_rms = math.sqrt(np.mean(da_sq)) if da_sq else 0.0
        print(
            f"[S3 VIDEO] {mp4.name}: steps={steps}/{max_steps} unlk={int(unlocked_ever)} fell={int(fell)} | "
            f"door={max_door:.1f}deg x:{sc['x']:.2f}->{min_x:.2f} da={da_rms:.3f}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args()
    render_stage3_free(args.checkpoint, Path(args.out_dir), scenarios=args.scenarios, fps=args.fps)


if __name__ == "__main__":
    main()
