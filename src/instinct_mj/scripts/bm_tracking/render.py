"""Render eight reference/simulation frame pairs on the exact clip terrain."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from instinct_mj.assets.acp_g1 import get_acp_g1_spec
from instinct_mj.rl.acp.planner import CONTACT_BODIES
from instinct_mj.tasks.bm_tracking.dataset import DEFAULT_DATASET, TrackingDataset

WIDTH = 280
HEIGHT = 236
ACCENT = ((0.23, 0.75, 0.99, 1), (1, 0.55, 0.23, 1))
MARKER_SIZES = (0.022, 0.022, 0.028, 0.022, 0.022, 0.022, 0.022, 0.022, 0.022)


def render_strip(library, index, eval_dir, output):
    clip = library.clips[index]
    rel = clip["motion_file"]
    path = library.root / rel
    raw = eval_dir / "raw" / rel
    with np.load(raw) as data, np.load(path) as source:
        sim = data["pose"]
        sim_joint_names = data["joint_names"].astype(str).tolist()
        names = source["joint_names"].astype(str).tolist()
        ref = np.column_stack((
            source["base_pos_w"], source["base_quat_w"],
            source["joint_pos"][:, [names.index(j) for j in sim_joint_names]],
        ))
    with np.load(raw.with_suffix(".contacts.npz")) as after, np.load(path.with_suffix(".contacts.npz")) as before:
        n = len(sim)
        ref_names = before["body_names"].astype(str).tolist()
        order = [ref_names.index(b) for b in CONTACT_BODIES]
        flags = (before["contact_flag"][:n, order].astype(bool), after["contact_flag"].astype(bool))
        points = (before["contact_pos_w"][:n, order], after["contact_pos_w"])
    # Cover the full rollout, with at least half the panels near the strongest
    # sustained label discrepancy or the failure if the clip terminated early.
    diff = (flags[0] != flags[1]).sum(axis=1)
    if n < len(ref):
        focus = n - 1
    elif diff.max(initial=0):
        score = np.convolve(diff, np.ones(min(n, 25)), mode="same")
        # When disagreement is broad, prefer a dynamic, high-value moment.
        focus = int(np.argmax(score + np.linalg.norm(np.gradient(ref[:n, :3], axis=0), axis=1)))
    else:
        focus = n // 2
    frames = np.sort(np.r_[np.linspace(0, n - 1, 4, dtype=int),
                           np.clip(focus + np.array([-18, -6, 6, 18]), 0, n - 1)])
    if n >= 8:
        for i in range(1, len(frames)):
            frames[i] = max(frames[i], frames[i - 1] + 1)
        frames[-1] = min(frames[-1], n - 1)
        for i in range(len(frames) - 2, -1, -1):
            frames[i] = min(frames[i], frames[i + 1] - 1)
    spec = library.local_spec(get_acp_g1_spec(self_collision=True), index)
    spec.visual.headlight.ambient[:] = (0.45, 0.45, 0.45)
    spec.visual.headlight.diffuse[:] = (0.48, 0.48, 0.48)
    model = spec.compile()
    data = mujoco.MjData(model)
    joints = [model.joint(name).qposadr.item() for name in sim_joint_names]
    root = model.jnt_qposadr[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)].item()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = (1, 1, 1, 0, 1, 1)
    cam = mujoco.MjvCamera()
    cam.elevation = -15
    cam.distance = 2.8
    heading_delta = ref[min(focus + 25, len(ref) - 1), :2] - ref[max(focus - 25, 0), :2]
    cam.azimuth = 105. + np.degrees(np.arctan2(heading_delta[1], heading_delta[0]))
    canvas = Image.new("RGB", (WIDTH * 8, HEIGHT * 2 + 85), (17, 24, 35))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 14)
    draw.text((12, 9), clip["name"], fill="#f2f5f7", font=font)
    draw.text((12, 38), "Reference and v3.1 contacts (blue)", fill="#8bd0f2", font=small)
    draw.text((12, HEIGHT + 62), "Simulated motion and force-based contacts (orange)", fill="#ff9f68", font=small)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for col, frame in enumerate(frames):
            cam.lookat[:] = ref[frame, :3]
            cam.lookat[2] -= 0.19
            for row, poses in enumerate((ref, sim)):
                pose = poses[frame]
                data.qpos[root:root + 7] = pose[:7]
                data.qpos[joints] = pose[7:]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam, scene_option=opt)
                scene = renderer.scene
                for body in np.flatnonzero(flags[row][frame]):
                    point = points[row][frame, body]
                    if not np.isfinite(point).all():
                        continue
                    size = MARKER_SIZES[body]
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                       np.array([size, size, size]), point, np.eye(3).ravel(), np.array(ACCENT[row]))
                    scene.ngeom += 1
                x, y = col * WIDTH, 57 + row * (HEIGHT + 25)
                canvas.paste(Image.fromarray(renderer.render()), (x, y))
                draw.text((x + 5, y + 5), f"{frame} · {frame / 50:.2f} s", fill="#ffffff", font=small,
                          stroke_width=2, stroke_fill="#111822")
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extra-disagreements", type=int, default=4)
    args = parser.parse_args()
    output = args.output or args.evaluation / "strips"
    output.mkdir(parents=True, exist_ok=True)
    with (args.evaluation / "per_clip.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    library = TrackingDataset(args.dataset, tuple(row["motion_file"] for row in rows))
    families = defaultdict(list)
    for i, row in enumerate(rows):
        families[row["family"]].append((i, row))
    selected = {}
    for family, group in families.items():
        selected[family] = min(group, key=lambda item: (
            item[1]["wash_accepted"] != "True", item[1]["simlabels_accepted"] != "True",
            item[1]["survived"] != "True", -int(item[1]["compared_frames"]), float(item[1]["root_pos_m_p95"]),
        ))[0]
    disagreements = sorted(
        ((i, r) for i, r in enumerate(rows) if r["strong_disagreement"] == "True" and r["simlabels_accepted"] == "True"),
        key=lambda item: float(item[1]["total_iou"] or 1),
    )
    for i, row in disagreements[:args.extra_disagreements]:
        selected[f"disagreement_{Path(row['motion_file']).stem}"] = i
    for name, index in selected.items():
        target = output / f"{name}.png"
        render_strip(library, index, args.evaluation, target)
        print(target, flush=True)


if __name__ == "__main__":
    main()
