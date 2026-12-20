"""Evaluate sealed ARX courses in MuJoCo, with the two live tracker/planner depth inputs."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from instinct_mj.rl.acp import arx_gauntlet_scene as scene
from instinct_mj.rl.acp.arx_gauntlet_stage3 import (
    ACT_DIM,
    DEFAULT_CKPT,
    DEFAULT_DATA,
    Config,
    Course,
)

CASES = {
    "locked_center": (48.93, -0.69, 0.0),
    "locked_offset": (49.18, -0.9, 0.14),
    "locked_angle": (48.82, -0.46, -0.16),
}
# Additional local starts for camera and manipulation diagnostics. These
# never count as a complete gauntlet traversal.
PROBES = {
    "bridge": (scene.GAP[0] + 0.61, scene.GAP[1], math.pi / 2),
    "push": (scene.DOORS[1] + 0.85, -0.68, 0.0),
    "last_lock": (scene.DOORS[2] + 0.85, -0.68, 0.0),
}


def picture(renderer, m, d, camera, pack, locked):
    # Raise the spectator view near the gap so the bank faces don't hide
    # the placement. The robot's depth cameras keep their calibrated poses.
    near = np.clip((2.2 - abs(d.qpos[0] - scene.GAP[0])) / 1.25, 0.0, 1.0)
    near = near * near * (3 - 2 * near)
    camera.azimuth = 112.0 - 20.0 * near
    camera.elevation = -16.0 - 30.0 * near
    camera.distance = 3.35 + 0.35 * near
    camera.lookat[:] = [d.qpos[0] - 0.35, -0.52, 1.03 - 0.38 * near]
    renderer.update_scene(d, camera)
    # Only change the visualization copy. Keep collision and depth opaque.
    foreground = {
        m.geom("near_wall").id,
        *(m.geom("left" + s).id for s in scene.SUFFIX),
    }
    for geom in renderer.scene.geoms[: renderer.scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in foreground:
            geom.rgba[3] = 0.15
    image = renderer.render().copy()
    for j, (key, label) in enumerate((("d_fw", "FORWARD"), ("d_dn", "DOWN"))):
        x = image.shape[1] - 184
        y = 14 + 148 * j
        z = pack[key][0].cpu().numpy()
        buf = cv2.resize(
            np.uint8(255 * np.clip(1 - z, 0, 1)),
            (168, 126),
            interpolation=cv2.INTER_NEAREST,
        )
        image[y - 2 : y + 128, x - 2 : x + 170] = 20
        image[y : y + 126, x : x + 168] = cv2.applyColorMap(buf, cv2.COLORMAP_VIRIDIS)[
            :, :, ::-1
        ]
        cv2.putText(
            image,
            label,
            (x + 6, y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    status = "    ".join(
        f"{i + 1} {'PUSH' if not scene.DOOR_HAS_HANDLE[i] else ('LOCKED' if l else 'RELEASED')}"
        for i, l in enumerate(locked)
    )
    cv2.rectangle(image, (10, 12), (475, 44), (24, 34, 44), -1)
    cv2.putText(
        image,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 250, 255),
        1,
        cv2.LINE_AA,
    )
    return image


@torch.no_grad()
def evaluate(args):
    xml = scene.engine_xml()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml") as f:
        f.write(xml)
        f.flush()
        meta, engine = scene.metadata(f.name)
        m = mujoco.MjModel.from_xml_string(scene.scene_xml(real=True))
        mq, mv, mu = scene.model_order(engine, m)
        eq, ev = np.argsort(mq), np.argsort(mv)
        c = Course(
            meta,
            Config(
                load_stage2=args.checkpoint,
                dataset=args.dataset,
                use_compile=False,
                obs_noise_scale=0,
            ),
            evaluation=True,
        )
    c.ema.eval()
    args.output.mkdir(exist_ok=True, parents=True)
    camera = mujoco.MjvCamera()
    latch = [m.actuator("door_latch" + scene.SUFFIX[i]).id for i in scene.HANDLE_DOORS]
    with mujoco.Renderer(m, height=576, width=1024) as renderer:
        for case in args.cases:
            x, y, dyaw = (CASES | PROBES)[case]
            d = mujoco.MjData(m)
            q = c.standing_pose(c.stand.new_tensor([math.pi + dyaw]))
            q[0, :2] = q.new_tensor([x, y])
            q[:, c.angles] = 0.0
            q[:, c.handles] = 0.0
            q[:, c.plank] = c.rest
            if case == "bridge":
                q = c.ds.qpos[c.edge[:1]].clone()
            elif case in ("push", "last_lock"):
                q[0, c.plank] = c.seated
            if case in PROBES:
                q[0, c.angles[0]] = 1.5
                if case == "last_lock":
                    q[0, c.angles[1]] = 1.5
            d.qpos[:] = q.cpu().numpy()[0, mq]
            mujoco.mj_forward(m, d)
            v = q.new_zeros(1, m.nv)
            locks = torch.tensor(
                scene.DOOR_HAS_HANDLE, dtype=torch.bool, device=q.device
            ).unsqueeze(0)
            if case in PROBES:
                locks[0, 0] = False
            unlocked = np.zeros(len(latch), bool)
            bias = q.new_zeros(1, 29)
            action = (
                c.holding_action(q, bias)
                if case == "bridge"
                else q.new_zeros(1, ACT_DIM)
            )
            hist, down, front = c.histories(q, v, action, bias)
            dest = args.output / f"{case}.mp4"
            deltas = []
            initial = sum(x < door - 0.28 for door in scene.DOORS)
            passed = initial
            # Only the explicitly requested downstream probes skip the gap.
            crossed = False
            require_bridge = case not in ("push", "last_lock")
            result = "timeout"
            with imageio.get_writer(
                dest,
                fps=25,
                codec="libx264",
                quality=8,
                ffmpeg_params=["-threads", "2"],
            ) as writer:
                for t in range(args.steps):
                    locks = c.latch(q, v, locks)
                    lk = locks[0].cpu().numpy()
                    active = lk[list(scene.HANDLE_DOORS)]
                    unlocked |= ~active
                    m.actuator_gainprm[latch, 0] = scene.LATCH_KP * active
                    m.actuator_biasprm[latch, 1] = -scene.LATCH_KP * active
                    m.actuator_biasprm[latch, 2] = -scene.LATCH_KV * active
                    vec, depth, _, pack = c.observe(q, v, locks, hist, down, front, 0.0)
                    if t % 2 == 0:
                        writer.append_data(picture(renderer, m, d, camera, pack, lk))
                    previous = action
                    action = c.apply_action(c.ema.act(vec, depth), action)
                    if t:
                        deltas.append(
                            (action[:, :29] - previous[:, :29]).square().mean()
                        )
                    ctrl = c.helper.action_to_ctrl(action, c.cfg.action_scale)
                    d.ctrl[:] = np.pad(
                        ctrl[0].cpu().numpy(), (0, m.nu - ctrl.shape[1])
                    )[mu]
                    mujoco.mj_step(m, d, nstep=4)
                    mujoco.mj_forward(m, d)
                    prev_q = q
                    q = torch.as_tensor(d.qpos[eq], device="cuda", dtype=torch.float32)[
                        None
                    ]
                    v = torch.as_tensor(d.qvel[ev], device="cuda", dtype=torch.float32)[
                        None
                    ]
                    if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                        raise RuntimeError("nonfinite MuJoCo state")

                    def append(h, x):
                        return torch.cat([h[:, 1:], x[:, None]], 1)

                    hist = append(hist, c.helper.proprio_step(q, v, action))
                    down = append(down, pack["d_dn"])
                    front = append(front, pack["d_fw"])
                    if c.fall_ratio(q)[0] > 1:
                        result = "fall"
                        break
                    if scene.missed_bridge(prev_q, q, q[:, c.plank])[0]:
                        result = "missed bridge"
                        break
                    if prev_q[0, 0] >= scene.GAP[0] and q[0, 0] < scene.GAP[0]:
                        crossed = True
                    if passed < 3 and q[0, 0] < scene.DOORS[passed] - 0.28:
                        if lk[passed] or (
                            passed == 1 and require_bridge and not crossed
                        ):
                            result = "invalid crossing"
                            break
                        passed += 1
                    if passed == 3 and q[0, 0] < scene.FINISH:
                        result = "probe finished" if case in PROBES else "finished"
                        break
            print(
                case,
                result,
                "doors",
                passed - initial,
                "bridge crossed",
                crossed,
                "unlocked 1/3",
                unlocked,
                "steps",
                t + 1,
                "x",
                float(q[0, 0]),
                "da",
                float(torch.stack(deltas).mean().sqrt()) if deltas else None,
                dest,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--dataset", default=DEFAULT_DATA)
    parser.add_argument("--steps", type=int, default=Config.max_ep_steps)
    parser.add_argument(
        "--cases", nargs="+", choices=CASES | PROBES, default=list(CASES)
    )
    parser.add_argument("--output", type=Path, default=Path("acp_videos/gauntlet"))
    evaluate(parser.parse_args())
