"""Evaluate a BeyondMimic checkpoint and export two simulator contact datasets."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml
from mjlab.utils.torch import configure_torch_backends
from tensordict import TensorDict

from instinct_mj.assets.acp_g1 import get_acp_g1_spec
from instinct_mj.rl.acp.planner import CONTACT_BODIES, CONTACT_LINKS
from instinct_mj.tasks.bm_tracking import TASK_ID
from instinct_mj.tasks.bm_tracking.config import make_env_cfg
from instinct_mj.tasks.bm_tracking.dataset import DEFAULT_DATASET, FPS, motion_family
from instinct_mj.tasks.registry import load_env_cls, load_instinct_rl_cfg, load_runner_cls, load_vecenv_cls

from .contacts import compare_body, make_labels, robot_body_weight, sample_contacts
from .quality import apply_gates, calibrate, penetration, smoothness, summarize, tracking_errors
from .train import checkpoint_residual, read_clips


def csv_write(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def sample_frame(env, motion):
    joints = motion.robot.data.joint_pos
    root = motion.robot.data.root_link_pos_w - env.scene.env_origins
    quat = motion.robot.data.root_link_quat_w
    pose = torch.cat((root, quat, joints), dim=-1)
    bodies = motion.robot_body_pos_w - env.scene.env_origins[:, None]
    contacts = sample_contacts(env)
    depths = []
    for name in ("self_collision", "terrain_depth"):
        data = env.scene[name].data
        depths.append(torch.minimum(data.dist.amin(dim=1), data.dist_history.amin(dim=(1, 2))))
    depth = -torch.stack(depths, dim=1).clamp_max(0)
    overflow = (env.sim.data.overflow != 0) | contacts[..., 10].any(dim=-1)
    return pose, bodies, contacts, depth, overflow


@torch.inference_mode()
def rollouts(env, policy):
    motion = env.command_manager.get_term("motion")
    ids = torch.arange(env.num_envs, device=env.device)
    for begin in range(0, len(motion.dataset.clips), env.num_envs):
        count = min(len(motion.dataset.clips) - begin, env.num_envs)
        clip_ids = (ids + begin).clamp(max=len(motion.dataset.clips) - 1)
        motion.clip_ids[:] = clip_ids
        obs, _ = env.reset()
        sizes = motion.motion.lengths[clip_ids].cpu().numpy()
        valid_frames = sizes.copy()
        failed_frame = np.full(env.num_envs, -1)
        reasons = [""] * env.num_envs
        log = []
        # Solve forces at the phase-zero pose using the same control applied to
        # its first integration step. There is no unrecorded settling phase.
        action = policy(TensorDict(obs, batch_size=[env.num_envs]))
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.forward()
        log.append(sample_frame(env, motion))
        for frame in range(1, int(sizes.max())):
            obs, _, terminated, truncated, _ = env.step(action)
            sample = sample_frame(env, motion)
            log.append(sample)
            bad_state = ~torch.isfinite(sample[0]).all(dim=-1)
            done = terminated | truncated | bad_state
            failed = done.cpu().numpy() & (failed_frame < 0) & (frame < sizes)
            failed_frame[failed] = frame
            valid_frames[failed] = frame + 1
            if failed.any():
                failed_ids = torch.as_tensor(np.flatnonzero(failed), device=env.device)
                manager = env.termination_manager
                names = (*manager.active_terms, "nonfinite_state")
                terms = [manager.get_term(name) for name in manager.active_terms] + [bad_state]
                matches = torch.stack(terms, dim=1)[failed_ids].cpu().numpy()
                for i, matched in zip(np.flatnonzero(failed), matches, strict=True):
                    reasons[i] = ";".join(name for name, hit in zip(names, matched, strict=True) if hit)
            if np.all(frame >= valid_frames[:count] - 1):
                break
            env_ids = done.nonzero().flatten()
            if len(env_ids):
                obs, _ = env.reset(env_ids=env_ids)
            action = policy(TensorDict(obs, batch_size=[env.num_envs]))
        data = [torch.stack(field).cpu().numpy() for field in zip(*log, strict=True)]
        for i in range(count):
            yield begin + i, int(failed_frame[i]), reasons[i], tuple(field[:valid_frames[i], i] for field in data)


def export_dataset(output, dataset, rows, accepted, *, washed, checkpoint):
    entries = []
    used_terrains = set()
    for row, entry in zip(rows, dataset.clips, strict=True):
        if not row[accepted]:
            continue
        path = entry["motion_file"]
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = output.parent / "raw" / path
        if washed:
            with np.load(dataset.root / path) as original, np.load(raw) as sim:
                pose = sim["pose"]
                joint_names = list(original["joint_names"].astype(str))
                active_joint_names = list(sim["joint_names"].astype(str))
                # Keep the original joint ordering with zero angles for the
                # welded wrists on the ACP model.
                positions = np.zeros_like(original["joint_pos"], dtype=np.float32)
                positions[:, [joint_names.index(j) for j in active_joint_names]] = pose[:, 7:]
                np.savez_compressed(target, framerate=original["framerate"], joint_names=original["joint_names"],
                                    joint_pos=positions, base_pos_w=pose[:, :3], base_quat_w=pose[:, 3:7])
        else:
            shutil.copy2(dataset.root / path, target)
        shutil.copy2(raw.with_suffix(".contacts.npz"), target.with_suffix(".contacts.npz"))
        used_terrains.add(entry["terrain_id"])
        entries.append({
            **entry,
            "contacts_source": "BeyondMimic MuJoCo Warp simulator forces",
            "contacts_provenance": {"checkpoint": str(checkpoint), "source_dataset": str(dataset.root)},
            "bm_washed_motion": washed,
        })
    terrains = [entry for entry in dataset.terrains if entry["terrain_id"] in used_terrains]
    for entry in terrains:
        for key in ("terrain_file", "terrain_geoms"):
            path = entry[key]
            (output / path).parent.mkdir(parents=True, exist_ok=True)
            if not (output / path).exists():
                shutil.copy2(dataset.root / path, output / path)
    metadata = dict(
        base_link=dataset.metadata["base_link"], label=output.name, source_dataset=str(dataset.root),
        motion_files=entries, terrains=terrains, training_approved=False,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "metadata.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))
    for report in ("per_clip.csv", "per_body_contacts.csv", "per_family.csv", "calibration.json"):
        shutil.copy2(output.parent / report, output / report)


def collect(env, policy, output):
    motion = env.command_manager.get_term("motion")
    dataset = motion.dataset
    robot_spec = get_acp_g1_spec(self_collision=True)
    joint_names = motion.robot.joint_names
    body_indices = [motion.cfg.body_names.index(name) for name in CONTACT_LINKS]
    rows, agreement = [], []
    for clip, failed_at, termination, fields in rollouts(env, policy):
        pose, bodies, samples, depths, overflows = fields
        entry = dataset.clips[clip]
        rel = entry["motion_file"]
        n = len(pose)
        start = int(motion.motion.starts[clip])
        full_length = int(motion.motion.lengths[clip])
        ref = slice(start, start + full_length)
        root = motion.motion.body_pos_w[ref, 0].cpu().numpy()
        quat = motion.motion.body_quat_w[ref, 0].cpu().numpy()
        joints = motion.motion.joint_pos[ref].cpu().numpy()
        key_bodies = motion.motion.body_pos_w[ref][:, body_indices].cpu().numpy()
        ref_pose = np.column_stack((root, quat, joints))
        native = dataset.local_spec(robot_spec, clip).compile()
        native_data = mujoco.MjData(native)
        mujoco.mj_forward(native, native_data)
        weight = robot_body_weight(native)
        valid_pose = np.isfinite(pose).all(axis=1) & np.isfinite(bodies).all(axis=(1, 2))
        keep = int(np.flatnonzero(~valid_pose)[0]) if not valid_pose.all() else n
        keep = max(keep, 1)
        invalid = int((~valid_pose).sum() + (overflows != 0).sum()
                      + (~np.isfinite(samples).all(axis=(1, 2))).sum())
        if not valid_pose[0]:
            raise RuntimeError(f"{rel}: simulator returned a nonfinite phase-zero pose")
        labels, projection_max = make_labels(samples[:keep], weight, native, native_data)
        sim_depth = np.maximum(penetration(native, native_data, pose[:keep], joint_names), depths[:keep])
        source_depth = penetration(native, native_data, ref_pose, joint_names)
        simulated_key_bodies = bodies[:keep, body_indices]
        errors = tracking_errors(root[:keep], quat[:keep], joints[:keep], key_bodies[:keep], pose[:keep], simulated_key_bodies)
        body_errors = np.linalg.norm(simulated_key_bodies - key_bodies[:keep], axis=-1)
        root_jerk, joint_jerk = smoothness(pose[:keep])
        src_root_jerk, src_joint_jerk = smoothness(ref_pose)
        row = dict(
            motion_file=rel, name=entry["name"], family=motion_family(entry),
            survived=failed_at < 0 and keep == full_length, fell_frame=failed_at if failed_at >= 0 else "",
            termination=termination,
            reference_frames=full_length, compared_frames=keep, invalid_samples=invalid,
            projection_max_m=projection_max, sim_self_max_m=float(sim_depth[:, 0].max()), sim_terrain_max_m=float(sim_depth[:, 1].max()),
            source_self_max_m=float(source_depth[:, 0].max()), source_terrain_max_m=float(source_depth[:, 1].max()),
            root_jerk_p95_mps3=root_jerk, joint_jerk_p95_radps3=joint_jerk,
            source_root_jerk_p95_mps3=src_root_jerk, source_joint_jerk_p95_radps3=src_joint_jerk,
        )
        for name, values in errors.items():
            row.update({f"{name}_{stat}": value for stat, value in summarize(values).items()})
        target = output / "raw" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, pose=pose[:keep], joint_names=joint_names, depths=sim_depth,
                            source_depths=source_depth, body_errors_m=body_errors, **errors, overflow=overflows[:keep])
        np.savez_compressed(target.with_suffix(".contacts.npz"), **labels)
        source_path = (dataset.root / rel).with_suffix(".contacts.npz")
        with np.load(source_path) as baseline:
            names = list(baseline["body_names"].astype(str))
            source = baseline["contact_flag"][:, [names.index(b) for b in CONTACT_BODIES]].astype(bool)
            version = json.loads(str(baseline["params"])).get("version", "unknown") if "params" in baseline else "unknown"
        if len(source) != full_length:
            raise ValueError(f"{source_path}: motion and labels have different frame counts")
        sim = labels["contact_flag"].astype(bool)
        diffs = [compare_body(sim[:, b], source[:keep, b]) for b in range(len(CONTACT_BODIES))]
        for index, (body, measures) in enumerate(zip(CONTACT_BODIES, diffs, strict=True)):
            tracking = {f"body_tracking_{stat}_m": value for stat, value in summarize(body_errors[:, index]).items()}
            agreement.append(dict(
                motion_file=rel, body=body, baseline_version=version,
                compared_frames=keep, **tracking, **measures,
            ))
        intersection = np.count_nonzero(sim & source[:keep])
        union = np.count_nonzero(sim | source[:keep])
        row.update(
            baseline_version=version, baseline_contacts=int(source[:keep].sum()), sim_contacts=int(sim.sum()),
            total_iou=float(intersection / union) if union else None,
            missed_contact_frames=sum(d["missed_frames"] for d in diffs),
            extra_contact_frames=sum(d["extra_frames"] for d in diffs),
            strong_disagreement=bool(union >= 10 and intersection / union < 0.5) or any(
                d["iou"] is not None and d["iou"] < 0.3 and max(d["sim_frames"], d["reference_frames"]) >= 10
                for d in diffs
            ),
        )
        rows.append(row)
        print(f"[{clip + 1}/{len(dataset.clips)}] {entry['name']} survived={row['survived']} "
              f"root p95={row['root_pos_m_p95']:.3f} m contact IoU={row['total_iou']}", flush=True)
    return rows, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calibration", type=Path, help="Freeze bounds from a prior clean-clip evaluation")
    parser.add_argument("--date", default="20261118")
    parser.add_argument("--residual", action=argparse.BooleanOptionalAction, default=None,
                        help="Override action mode recorded in the checkpoint directory")
    parser.add_argument("--eval-only", action="store_true", help="Write reports and raw rollouts for a training milestone")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    configure_torch_backends()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    if args.residual is None:
        args.residual = checkpoint_residual(args.checkpoint)
    cfg = make_env_cfg(args.dataset, read_clips(args.clips), play=True, record_contacts=True, residual=args.residual)
    cfg.auto_reset = False
    cfg.seed = 42
    cfg.scene.num_envs = min(args.num_envs, len(cfg.scene.spec_fn.__self__.clips))
    cfg.commands["motion"].debug_vis = False
    agent = load_instinct_rl_cfg(TASK_ID)
    (args.output / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    env = load_env_cls(TASK_ID)(cfg=cfg, device=args.device)
    vec = load_vecenv_cls(TASK_ID)(env)
    runner = load_runner_cls(TASK_ID)(vec, asdict(agent), device=args.device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
    motion = env.command_manager.get_term("motion")
    try:
        rows, agreement = collect(env, runner.get_inference_policy(device=args.device), args.output)
    finally:
        vec.close()
    calibration = json.loads(args.calibration.read_text()) if args.calibration else calibrate(rows)
    (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2))
    for row in rows:
        apply_gates(row, calibration)
    csv_write(args.output / "per_clip.csv", rows)
    csv_write(args.output / "per_body_contacts.csv", agreement)
    summaries = []
    for family in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == family]
        summaries.append(dict(
            family=family, clips=len(group), survived=sum(x["survived"] for x in group),
            simlabels_accepted=sum(x["simlabels_accepted"] for x in group),
            wash_accepted=sum(x["wash_accepted"] for x in group),
            median_observed_fraction=float(np.median([x["compared_frames"] / x["reference_frames"] for x in group])),
            median_root_pos_p95_m=float(np.median([x["root_pos_m_p95"] for x in group])),
            tracking_accepted_strong_disagreement=sum(x["strong_disagreement"] and x["simlabels_accepted"] for x in group),
        ))
    csv_write(args.output / "per_family.csv", summaries)
    iou = [row["total_iou"] for row in rows if row["total_iou"] is not None]
    survived_iou = [row["total_iou"] for row in rows if row["survived"] and row["total_iou"] is not None]
    summary = dict(
        clips=len(rows),
        survived=sum(row["survived"] for row in rows),
        median_tracked_fraction=float(np.median([row["compared_frames"] / row["reference_frames"] for row in rows])),
        median_contact_iou_v31=float(np.median(iou)) if iou else None,
        median_contact_iou_v31_survived=float(np.median(survived_iou)) if survived_iou else None,
        calibrated=bool(calibration["clean_clips"]),
        wash_accepted=sum(row["wash_accepted"] for row in rows) if calibration["clean_clips"] else 0,
        simlabels_accepted=sum(row["simlabels_accepted"] for row in rows) if calibration["clean_clips"] else 0,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if not args.eval_only:
        status = {
            "calibrated": summary["calibrated"],
            "bmwash_clips": summary["wash_accepted"],
            "simlabels_clips": summary["simlabels_accepted"],
        }
        if not calibration["clean_clips"]:
            status.update(bmwash_clips=0, simlabels_clips=0, reason="no_clean_calibration_clip")
            print("No clean calibration clip passed the source-depth and tracking checks.", flush=True)
        else:
            for name, washed, key in (("bmwash", True, "wash_accepted"), ("simlabels", False, "simlabels_accepted")):
                export_dataset(args.output / f"final_v4_{name}_{args.date}", motion.dataset, rows, key,
                               washed=washed, checkpoint=args.checkpoint)
        (args.output / "export_status.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
