"""Evaluate & render REAL MuJoCo videos for Dual-Camera Dynamic ARX ACP (with BOTH live depth PiP insets!).

Top-right dual PiP overlay:
  * Left  (cyan border):  Camera 1 — Downward 48° Tracker Camera (`24x32`, scaled 4x -> `96x128`)
  * Right (white border): Camera 2 — Forward  18° Planner Camera (`60x80`, scaled 2x -> `120x160`)
"""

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

from instinct_mj.rl.acp.arx_depth_stage2 import DEPTH_HIST_LEN
from instinct_mj.rl.acp.arx_dualcam_acp import (
    DualCamAttentionContactPlanner,
    DualCamTrackerAC,
    DualDepthCameraGPU,
    assemble_dualcam_obs,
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
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    PROPRIO_HIST,
    GenericArxEnvHelper,
)


def _colorize_depth(
    depth_norm: np.ndarray,
    scale: int,
    border_rgb: tuple[int, int, int] = (240, 240, 240),
    label: str = "",
) -> np.ndarray:
    """Colorize normalized [0, 1] depth (H, W) into a crisp RGB PiP inset (near=warm/yellow, far=deep blue)."""
    d = np.clip(1.0 - depth_norm, 0.0, 1.0)
    r = np.clip(1.5 * d - 0.2, 0.0, 1.0)
    g = np.clip(1.4 * np.sin(d * np.pi), 0.0, 1.0)
    b = np.clip(1.2 * (1.0 - d) + 0.15, 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)

    header_h = 16 if label else 0
    out = np.zeros((rgb.shape[0] + header_h + 4, rgb.shape[1] + 4, 3), dtype=np.uint8)
    out[:, :] = np.array(border_rgb, dtype=np.uint8)
    if header_h > 0:
        out[2 : 2 + header_h, 2:-2] = np.array([20, 24, 32], dtype=np.uint8)
    out[2 + header_h : -2, 2:-2] = rgb

    if label:
        try:
            from PIL import Image, ImageDraw

            im = Image.fromarray(out)
            draw = ImageDraw.Draw(im)
            draw.text((5, 3), label, fill=border_rgb)
            out = np.asarray(im, dtype=np.uint8)
        except ImportError:
            return out
    return out


@torch.no_grad()
def render_clips(
    checkpoint: str,
    out_dir: Path,
    clips: list[str] | None = None,
    stage1_ref: bool = False,
    width: int = 960,
    height: int = 544,
    fps: int = 25,
    steps: int | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    meta = json.loads(Path(ck["meta_path"]).read_text())
    ds = load_arx_dynamic_dataset(
        cfg["dataset"], meta, device=device, grasp_dwell_variants=cfg.get("grasp_dwell_variants", ())
    )
    helper = GenericArxEnvHelper(ds, meta, device=device)
    cam = DualDepthCameraGPU(meta, ds, device=device)

    ac = DualCamTrackerAC(contact_traj=cfg.get("contact_traj", False)).to(device)
    state_key = "ac_ema" if ("ac_ema" in ck and "best_tag" not in ck) else "ac"
    ac.load_state_dict(ck[state_key])
    ac.eval()

    planner = None
    eta_obs = 0.0
    if not stage1_ref:
        planner = DualCamAttentionContactPlanner().to(device)
        planner.load_state_dict(ck["planner"])
        planner.eval()
        eta_obs = 1.0

    m = make_eval_mj_model(dt=float(meta["timestep"]))
    # Make corridor side walls semi-transparent for spectator rendering only (depth cameras use NablaEngine BVH).
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "wall" in gname:
            m.geom_rgba[g, 3] = 0.08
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

    out_dir.mkdir(parents=True, exist_ok=True)
    target_clips = clips if clips else ds.clip_names
    step_stride = max(1, round(50 / fps))
    prefix = "arx_dual_s1" if stage1_ref else "arx_dual_s2"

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
        dn0, _, fw0, _ = cam.render_both(q_t, noise_scale=0.0)
        down_hist = dn0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        fwd_hist = fw0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()

        vcam = mujoco.MjvCamera()
        vcam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if kind == 0:
            vcam.azimuth, vcam.elevation, vcam.distance = 130.0, -22.0, 3.2
        elif kind == 1:
            vcam.azimuth, vcam.elevation, vcam.distance = 115.0, -24.0, 2.6
        else:
            vcam.azimuth, vcam.elevation, vcam.distance = 140.0, -20.0, 3.0

        frames = []
        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0

        for step in range(L - 1 if steps is None else min(steps, L - 1)):
            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=device)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=device)
            vec_obs, down_stack, _, pack = assemble_dualcam_obs(
                helper,
                cam,
                q_t,
                v_t,
                lk_t,
                prop_hist,
                down_hist,
                f_idx,
                noise_scale=0.0,
                planner=planner,
                fwd_hist=fwd_hist,
                eta_obs=eta_obs,
                render_forward=True,
                contact_traj=ac.contact_traj,
            )
            down_hist = torch.cat([down_hist[:, 1:], pack["d_dn"].unsqueeze(1)], dim=1)
            fwd_hist = torch.cat([fwd_hist[:, 1:], pack["d_fw"].unsqueeze(1)], dim=1)

            if step % step_stride == 0:
                pelv = d.qpos[m_j_qadr["floating_base_joint"] : m_j_qadr["floating_base_joint"] + 3]
                vcam.lookat[:] = [pelv[0] + 0.2, pelv[1], 0.80]
                renderer.update_scene(d, camera=vcam)
                img = renderer.render().copy()

                # Paste BOTH live depth camera PiPs in top-right corner!
                inset_fwd = _colorize_depth(
                    pack["d_fw"][0].cpu().numpy(),
                    scale=2,
                    border_rgb=(245, 225, 120),
                    label="CAM2 FWD 18d 60x80",
                )
                inset_dn = _colorize_depth(
                    pack["d_dn"][0].cpu().numpy(),
                    scale=4,
                    border_rgb=(110, 235, 255),
                    label="CAM1 DN 48d 24x32",
                )
                fh, fw = inset_fwd.shape[:2]
                dh, dw = inset_dn.shape[:2]
                x_fwd = width - 12 - fw
                x_dn = x_fwd - 8 - dw
                img[12 : 12 + fh, x_fwd : x_fwd + fw] = inset_fwd
                img[12 : 12 + dh, x_dn : x_dn + dw] = inset_dn
                frames.append(img)

            a = ac.act(vec_obs, down_stack)
            u = helper.action_to_ctrl(a, action_scale=float(cfg.get("action_scale", 0.25)))[0].cpu().numpy()

            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
            elif kind == 2 and (not locked) and d_q < DOOR_RELOCK_RAD and h_q < HANDLE_RELOCK_RAD and d_v < 0.0:
                locked = True
            kp_l = LATCH_KP if locked else 0.0
            kv_l = LATCH_KV if locked else 0.0
            m.actuator_gainprm[latch_id, 0] = kp_l
            m.actuator_biasprm[latch_id, 1] = -kp_l
            m.actuator_biasprm[latch_id, 2] = -kv_l

            d.ctrl[:] = u
            for _ in range(4):
                mujoco.mj_step(m, d)

            q_t = torch.tensor(d.qpos[u2m_q], dtype=torch.float32, device=device).unsqueeze(0)
            v_t = torch.tensor(d.qvel[u2m_v], dtype=torch.float32, device=device).unsqueeze(0)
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
        unit = "deg" if kind >= 2 else "cm"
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
    p.add_argument("--clips", nargs="*", default=None)
    p.add_argument("--stage1-ref", action="store_true", help="Eval Stage 1 downward-cam Tracker with ref contacts")
    p.add_argument("--steps", type=int, help="Optional per-clip render limit")
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args()
    render_clips(args.checkpoint, Path(args.out_dir), clips=args.clips, stage1_ref=args.stage1_ref, fps=args.fps, steps=args.steps)


if __name__ == "__main__":
    main()
