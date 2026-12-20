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
from instinct_mj.rl.supermimic.rotations import quat_to_mat

CASES = {
    "locked_center": (48.93, -0.69, 0.0, False),
    "locked_offset": (49.18, -0.9, 0.14, False),
    "locked_angle": (48.82, -0.46, -0.16, False),
    "push": (48.94, -0.68, 0.0, True),
}


def picture(renderer, m, d, camera, pack, locked):
    camera.lookat[:] = [d.qpos[0] - 0.35, -0.52, 1.03]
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
        f"{i + 1} {'LOCKED' if l else 'OPEN LATCH'}" for i, l in enumerate(locked)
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
    camera.azimuth, camera.elevation, camera.distance = 112.0, -16.0, 3.35
    latch = [m.actuator("door_latch" + s).id for s in scene.SUFFIX]
    with mujoco.Renderer(m, height=576, width=1024) as renderer:
        for case in args.cases:
            x, y, dyaw, push = CASES[case]
            d = mujoco.MjData(m)
            q = c.standing_pose(c.stand.new_tensor([math.pi + dyaw]))
            q[0, :2] = q.new_tensor([x, y])
            q[:, c.angles] = 0.0
            q[:, c.handles] = 0.0
            for j, a in enumerate(c.cam.boxes):
                start = (46.5, -0.58, 0.23) if push and not j else scene.PARK[j]
                q[0, a : a + 7] = q.new_tensor([*start, 1, 0, 0, 0])
            d.qpos[:] = q.cpu().numpy()[0, mq]
            mujoco.mj_forward(m, d)
            v = q.new_zeros(1, m.nv)
            locks = torch.tensor(scene.DOOR_HAS_HANDLE, dtype=torch.bool, device=q.device).unsqueeze(0)
            unlocked = ~np.asarray(scene.DOOR_HAS_HANDLE, dtype=bool)
            hist, down, front = c.histories(
                q, v, q.new_zeros(1, ACT_DIM), q.new_zeros(1, 29)
            )
            action = q.new_zeros(1, ACT_DIM)
            dest = args.output / f"{case}.mp4"
            deltas = []
            passed = 0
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
                    unlocked |= ~lk
                    m.actuator_gainprm[latch, 0] = scene.LATCH_KP * lk
                    m.actuator_biasprm[latch, 1] = -scene.LATCH_KP * lk
                    m.actuator_biasprm[latch, 2] = -scene.LATCH_KV * lk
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
                    d.ctrl[:] = np.pad(ctrl[0].cpu().numpy(), (0, 2))[mu]
                    mujoco.mj_step(m, d, nstep=4)
                    mujoco.mj_forward(m, d)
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
                    if q[0, 2] < 0.44 or quat_to_mat(q[:, 3:7])[0, 2, 2] < 0.55:
                        result = "fall"
                        break
                    if passed < 3 and q[0, 0] < scene.DOORS[passed] - 0.28:
                        if lk[passed]:
                            result = "invalid crossing"
                            break
                        passed += 1
                    if passed == 3 and q[0, 0] < 40.95:
                        result = "finished"
                        break
            print(
                case,
                result,
                "doors",
                passed,
                "unlocked",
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
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path("acp_videos/gauntlet"))
    evaluate(parser.parse_args())
