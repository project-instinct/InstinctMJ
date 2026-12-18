"""Evaluate & render REAL MuJoCo (`mujoco.mj_step`) videos for Generic Dynamic ARX ACP Stage 1 & Autonomous Stage 2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    PROPRIO_HIST,
    ActorCritic,
    DynamicAttentionContactPlanner,
    GenericArxEnvHelper,
)


@torch.no_grad()
def render_clips(
    checkpoint: str,
    out_dir: Path,
    autonomous_stage2: bool = True,
    clips: list[str] | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    meta = json.loads(Path(ck["meta_path"]).read_text())
    ds = load_arx_dynamic_dataset(cfg["dataset"], meta, device=device)
    helper = GenericArxEnvHelper(ds, meta, device=device)

    ac = ActorCritic().to(device)
    state_key = "ac_ema" if ("ac_ema" in ck and "best_tag" not in ck) else "ac"
    ac.load_state_dict(ck[state_key])
    ac.eval()

    planner = None
    eta_obs = 0.0
    if autonomous_stage2:
        planner = DynamicAttentionContactPlanner().to(device)
        planner.load_state_dict(ck["planner"])
        planner.eval()
        eta_obs = 1.0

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

    out_dir.mkdir(parents=True, exist_ok=True)
    target_clips = clips if clips else ds.clip_names
    step_stride = max(1, int(round(50 / fps)))
    prefix = "arx_s2" if autonomous_stage2 else "arx_s1"

    for cid, name in enumerate(ds.clip_names):
        if name not in target_clips:
            continue
        s0 = int(ds.clip_starts[cid].item())
        L = int(ds.clip_lengths[cid].item())
        kind = int(ds.clip_kinds[cid].item())

        d.qpos[u2m_q] = ds.qpos[s0].cpu().numpy()
        d.qvel[u2m_v] = ds.qvel[s0].cpu().numpy()
        mujoco.mj_forward(m, d)
        locked = bool(ds.locked[s0].item())

        q_t = ds.qpos[s0 : s0 + 1]
        v_t = ds.qvel[s0 : s0 + 1]
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=device)
        prop_hist = helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if kind == 0:
            cam.azimuth, cam.elevation, cam.distance = 130.0, -22.0, 3.2
        elif kind == 1:
            cam.azimuth, cam.elevation, cam.distance = 115.0, -24.0, 2.6
        else:
            cam.azimuth, cam.elevation, cam.distance = 140.0, -20.0, 3.0

        frames = []
        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0

        for step in range(L - 1):
            if step % step_stride == 0:
                pelv = d.qpos[m_j_qadr["floating_base_joint"] : m_j_qadr["floating_base_joint"] + 3]
                cam.lookat[:] = [pelv[0] + 0.2, pelv[1], 0.80]
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())

            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=device)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=device)
            obs, _, _ = helper.build_obs(
                q_t, v_t, lk_t, prop_hist, f_idx, noise_scale=0.0, planner=planner, eta_obs=eta_obs
            )
            a = ac.act(obs)
            u = helper.action_to_ctrl(a, action_scale=float(cfg.get("action_scale", 0.25)))[0].cpu().numpy()

            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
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
            f_next = torch.tensor([s0 + step + 1], dtype=torch.long, device=device)
            lk_t2 = torch.tensor([locked], dtype=torch.bool, device=device)
            _, _, failed, met = helper.compute_reward_and_done(q_t, v_t, lk_t2, a, a_prev, f_next)
            a_prev = a
            prop_hist = torch.cat([prop_hist[:, 1:], helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1)], dim=1)

            pelvis_errs.append(float(met["e_pelvis_mm"].item()))
            if kind == 0:
                obj_errs.append(float(met["e_blk_cm"].item()))
            elif kind == 1:
                obj_errs.append(float(met["e_brg_cm"].item()))
            else:
                obj_errs.append(float(met["e_door_deg"].item()))
                handle_errs.append(float(met["e_handle_deg"].item()))
            steps_done = step + 1
            if bool(failed.item()):
                break

        mp4 = out_dir / f"{prefix}_{cid+1:02d}_{name}.mp4"
        imageio.mimsave(str(mp4), frames, fps=fps, codec="libx264", quality=8)
        pct = 100.0 * steps_done / max(1, L - 1)
        unit = "deg" if kind == 2 else "cm"
        extra = f" hdl={np.mean(handle_errs):.1f}deg" if kind == 2 else ""
        print(
            f"[VIDEO] {mp4.name}: {pct:5.1f}% ({steps_done}/{L-1}) | "
            f"pelv={np.mean(pelvis_errs):.1f}mm | obj={np.mean(obj_errs):.2f}{unit}{extra}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stage1-ref", action="store_true", help="Evaluate with reference contacts instead of autonomous Stage 2 planner.")
    p.add_argument("--clips", nargs="*", default=None)
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args()
    render_clips(args.checkpoint, Path(args.out_dir), autonomous_stage2=not args.stage1_ref, clips=args.clips, fps=args.fps)


if __name__ == "__main__":
    main()
