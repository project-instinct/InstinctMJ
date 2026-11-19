"""Phase-aligned tracking, smoothness and collision gates for washed motion."""

from __future__ import annotations

import mujoco
import numpy as np

from instinct_mj.tasks.bm_tracking.dataset import FPS

TRACKING_FLOOR = dict(root_pos_m=0.075, root_ori_rad=0.20, joint_rms_rad=0.095, key_body_m=0.075)
TRACKING_CAP = dict(root_pos_m=0.25, root_ori_rad=0.55, joint_rms_rad=0.23, key_body_m=0.20)
SELF_PENETRATION_M = 0.0005
TERRAIN_PENETRATION_M = 0.002
MAX_PROJECTION_M = 0.025
CLEAN_WALKS = (
    "walk_flat__BG-Normal-Walking-00435_m06",
    "walk_kimodo__straight_norm",
    "walk_kimodo__straight_brisk",
)


def summarize(values):
    return dict(mean=float(np.mean(values)), p95=float(np.quantile(values, 0.95)), max=float(np.max(values)))


def tracking_errors(ref_root, ref_quat, ref_joint, ref_bodies, pose, bodies):
    return {
        "root_pos_m": np.linalg.norm(pose[:, :3] - ref_root, axis=-1),
        "root_ori_rad": 2 * np.arccos(np.abs((pose[:, 3:7] * ref_quat).sum(-1)).clip(0, 1)),
        "joint_rms_rad": np.sqrt(((pose[:, 7:] - ref_joint) ** 2).mean(-1)),
        "key_body_m": np.linalg.norm(bodies - ref_bodies, axis=-1).max(-1),
    }


def smoothness(pose):
    if len(pose) < 5:
        return np.inf, np.inf
    root = np.linalg.norm(np.diff(pose[:, :3], n=3, axis=0), axis=-1)
    joint = np.sqrt((np.diff(pose[:, 7:], n=3, axis=0) ** 2).mean(-1))
    return float(np.quantile(root, 0.95) * FPS ** 3), float(np.quantile(joint, 0.95) * FPS ** 3)


def penetration(model, data, poses, joint_names):
    indices = [model.joint(name).qposadr.item() for name in joint_names]
    root = model.jnt_qposadr[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)].item()
    terrain = model.geom_bodyid == model.body("terrain").id
    depth = np.zeros((len(poses), 2), dtype=np.float32)
    for i, pose in enumerate(poses):
        data.qpos[root:root + 7] = pose[:7]
        data.qpos[indices] = pose[7:]
        mujoco.mj_fwdPosition(model, data)
        if data.ncon:
            contact = data.contact
            on_terrain = terrain[contact.geom].any(axis=-1)
            signed = contact.dist
            depth[i, 0] = max(0., -signed[~on_terrain].min(initial=0))
            depth[i, 1] = max(0., -signed[on_terrain].min(initial=0))
    return depth


def calibrate(rows):
    # Fix the calibration set before evaluation. Check its observed native
    # reference depths as well as tracking success before using its results.
    clean = [
        row for row in rows if row["name"] in CLEAN_WALKS and row["survived"]
        and row["source_self_max_m"] <= SELF_PENETRATION_M
        and row["source_terrain_max_m"] <= TERRAIN_PENETRATION_M
        and all(row[f"{metric}_p95"] <= cap for metric, cap in TRACKING_CAP.items())
    ]
    tracking = {
        metric: min(cap, max(TRACKING_FLOOR[metric], 1.5 * max(
            (row[f"{metric}_p95"] for row in clean), default=0.
        )))
        for metric, cap in TRACKING_CAP.items()
    }
    return dict(
        clean_clips=[row["motion_file"] for row in clean], tracking=tracking,
        # Absolute noise floors keep an almost static reference from setting
        # unrealistically small jerk limits. Dynamic clips have their own scale.
        root_jerk_floor_mps3=max(50., 1.5 * max((r["root_jerk_p95_mps3"] for r in clean), default=0.)),
        joint_jerk_floor_radps3=max(275., 1.5 * max((r["joint_jerk_p95_radps3"] for r in clean), default=0.)),
    )


def apply_gates(row, calibration):
    tracking = [key for key, bound in calibration["tracking"].items()
                if row[f"{key}_p95"] > bound or row[f"{key}_max"] > 2 * bound]
    simlabels_failures = []
    if not row["survived"]:
        simlabels_failures.append("terminated")
    if row["invalid_samples"]:
        simlabels_failures.append("sim_contact_invalid")
    if row["projection_max_m"] > MAX_PROJECTION_M:
        simlabels_failures.append("contact_projection")
    simlabels_failures.extend(tracking)

    wash_failures = list(simlabels_failures)
    if row["sim_self_max_m"] > SELF_PENETRATION_M:
        wash_failures.append("self_penetration")
    if row["sim_terrain_max_m"] > TERRAIN_PENETRATION_M:
        wash_failures.append("terrain_penetration")
    for units, joint in (("mps3", False), ("radps3", True)):
        prefix = "joint" if joint else "root"
        bound = max(calibration[f"{prefix}_jerk_floor_{units}"], 2 * row[f"source_{prefix}_jerk_p95_{units}"])
        if row[f"{prefix}_jerk_p95_{units}"] > bound:
            wash_failures.append(f"{prefix}_jerk")
    row.update(
        simlabels_accepted=not simlabels_failures,
        wash_accepted=not wash_failures,
        simlabels_reasons=";".join(simlabels_failures),
        wash_reasons=";".join(wash_failures),
    )
