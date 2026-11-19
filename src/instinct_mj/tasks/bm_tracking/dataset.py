"""TerrainMotion metadata and BeyondMimic's packed 50 Hz FK reference."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE, tile_corner
from instinct_mj.terrains.trimesh import MotionMatchedTerrainCfg
from instinct_mj.terrains.trimesh.mesh_terrains import _add_primitive_terrain_geoms, _geom_aabb_half_extent

FPS = 50
DEFAULT_DATASET = Path("~/Datasets/acp/final_v4").expanduser()


class TrackingDataset:
    def __init__(self, root: str | Path, clips: tuple[str, ...] = ()):
        self.root = Path(root).expanduser().resolve()
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        self.metadata = yaml.load((self.root / "metadata.yaml").read_text(), Loader=loader)
        all_clips = {entry["motion_file"]: entry for entry in self.metadata["motion_files"]}
        if len(all_clips) != len(self.metadata["motion_files"]):
            raise ValueError("Duplicate motion_file in metadata")
        if len(set(clips)) != len(clips):
            raise ValueError("Duplicate paths in clip selection")
        self.clips = [all_clips[path] for path in clips] if clips else list(all_clips.values())
        if not self.clips:
            raise ValueError("No clips selected")
        all_terrains = {entry["terrain_id"]: entry for entry in self.metadata["terrains"]}
        ids = sorted({clip["terrain_id"] for clip in self.clips})
        self.terrains = [all_terrains[key] for key in ids]
        tile_indexes = {key: i for i, key in enumerate(ids)}
        self.clip_tiles = np.array([tile_indexes[clip["terrain_id"]] for clip in self.clips])
        # Fit both the reference path and every primitive. The shared ACP
        # terrain builder then places the primitives without cropping them.
        span = np.asarray(TILE_SIZE) / 2
        self.max_frames = 0
        for clip in self.clips:
            with np.load(self.root / clip["motion_file"]) as source:
                root_positions = source["base_pos_w"]
                self.max_frames = max(self.max_frames, len(root_positions))
                span = np.maximum(span, np.abs(root_positions[:, :2]).max(0) + 1.0)
        for entry in self.terrains:
            geoms = yaml.load((self.root / entry["terrain_geoms"]).read_text(), Loader=loader)
            for geom in geoms:
                quat = np.asarray(geom.get("quat", [1., 0., 0., 0.]), dtype=np.float64)
                rot = np.empty(9)
                mujoco.mju_quat2Mat(rot, quat / np.linalg.norm(quat))
                extent = _geom_aabb_half_extent(geom["type"], np.asarray(geom["size"]), rot.reshape(3, 3))
                span = np.maximum(span, np.abs(geom["pos"][:2]) + extent[:2] + 0.05)
        self.tile_size = tuple(np.ceil(span * 2).tolist())
        self.origins = np.array([
            [*(tile_corner(i, len(ids), self.tile_size) + np.array(self.tile_size) / 2), 0.]
            for i in range(len(ids))
        ])

    def add_terrain(self, spec: mujoco.MjSpec, tile: int | None = None) -> None:
        spec.worldbody.add_body(name="terrain")
        cfg = MotionMatchedTerrainCfg(
            size=self.tile_size, use_input_origin_frame=True,
            path=str(self.root), metadata_yaml=str(self.root / "metadata.yaml"),
        )
        half_tile = np.r_[np.array(self.tile_size) / 2, 0.]
        tiles = range(len(self.terrains)) if tile is None else (tile,)
        for i in tiles:
            entry = self.terrains[i]
            path = self.root / entry["terrain_geoms"]
            corner = self.origins[i] - half_tile if tile is None else -half_tile
            for j, geometry in enumerate(_add_primitive_terrain_geoms(cfg, spec, str(path))):
                geom = geometry.geom
                geom.name = f"bm_terrain_{i}_{j}"
                geom.pos[:] += corner
                geom.friction[0] = 0.3
                geom.rgba[:] = (0.65, 0.69, 0.74, 1.0)

    def local_spec(self, robot_spec: mujoco.MjSpec, clip: int) -> mujoco.MjSpec:
        spec = robot_spec.copy()
        self.add_terrain(spec, int(self.clip_tiles[clip]))
        return spec


def motion_family(entry: dict) -> str:
    name = entry["name"].lower()
    if "ladder" in name:
        return "ladder"
    if "stair" in name:
        return "stairs"
    if "vault" in name:
        return "vault"
    if "precision_jump" in name:
        return "precision_jump"
    if "action_transition" in name or "cti" in entry["motion_file"].lower():
        return "CTI"
    if "walk" in name:
        return "walk"
    if "crossing" in name:
        return "speed_crossing"
    if "flip" in name:
        return "flip"
    return "other"


def difference(values: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(values, dt, axis=0) if len(values) > 1 else np.zeros_like(values)


def world_angular_velocity(quat: np.ndarray, dt: float) -> np.ndarray:
    """Finite difference of wxyz quaternions, in the world frame."""
    if len(quat) < 2:
        return np.zeros((*quat.shape[:-1], 3), dtype=quat.dtype)
    a, b = quat[:-1], quat[1:]
    av, bv = a[..., 1:], b[..., 1:]
    v = a[..., :1] * bv - b[..., :1] * av + np.cross(av, bv)
    w = (a * b).sum(-1, keepdims=True)
    v = np.where(w < 0, -v, v)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    step = v * (2 * np.arctan2(norm, np.abs(w)) / np.maximum(norm, 1e-12) / dt)
    return np.concatenate((step[:1], (step[1:] + step[:-1]) / 2, step[-1:]))


class PackedMotion:
    def __init__(self, dataset: TrackingDataset, robot_spec, joint_names, body_names, device):
        model = robot_spec.compile()
        data = mujoco.MjData(model)
        joints = [model.joint(name).qposadr.item() for name in joint_names]
        bodies = [model.body(name).id for name in body_names]
        root = model.jnt_qposadr[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)].item()
        fields = {name: [] for name in (
            "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"
        )}
        lengths = []
        for clip in dataset.clips:
            path = dataset.root / clip["motion_file"]
            with np.load(path) as source:
                if not math.isclose(float(source["framerate"]), FPS):
                    raise ValueError(f"{path}: expected {FPS} Hz for frame-aligned rollouts")
                source_names = source["joint_names"].astype(str).tolist()
                pos = source["joint_pos"][:, [source_names.index(name) for name in joint_names]]
                base_pos = source["base_pos_w"]
                base_quat = source["base_quat_w"]
            n = len(pos)
            norm = np.linalg.norm(base_quat, axis=-1, keepdims=True)
            if n < 2 or not (np.isfinite(pos).all() and np.isfinite(base_pos).all()
                             and np.isfinite(norm).all() and (norm > 0).all()):
                raise ValueError(f"{path}: invalid reference poses")
            qpos = np.tile(model.qpos0, (n, 1))
            qpos[:, joints] = pos
            qpos[:, root:root + 3] = base_pos
            qpos[:, root + 3:root + 7] = base_quat / norm
            xyz = np.empty((n, len(bodies), 3))
            quat = np.empty((n, len(bodies), 4))
            for i, q in enumerate(qpos):
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                xyz[i] = data.xpos[bodies]
                quat[i] = data.xquat[bodies]
            lengths.append(n)
            for name, values in zip(fields, (
                pos, difference(pos, 1 / FPS), xyz, quat,
                difference(xyz, 1 / FPS), world_angular_velocity(quat, 1 / FPS),
            ), strict=True):
                fields[name].append(values.astype(np.float32))
        for name, arrays in fields.items():
            setattr(self, name, torch.as_tensor(np.concatenate(arrays), device=device))
        self.lengths = torch.tensor(lengths, device=device)
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.time_step_total = sum(lengths)
