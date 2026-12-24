"""Unified 5-tree dynamic interactive scene + dataset loader for G1 29-DOF + motorized ARX X5
parallel grippers (`g1_arx_contacts`).

Scene topology (single source of truth for BOTH NablaEngine differentiable physics AND real MuJoCo eval/rendering):
  * Static terrain: 5 spatial tiles spaced 16 m apart along X:
      - Tile 0 (x=0):  `push_long`, `push_side` (ground + narrow ledge)
      - Tile 1 (x=16): `push` (ground + wide ledge)
      - Tile 2 (x=32): `edge_grip` (bank-1, bank1, bottom, support-1, support1, sill-1, sill1 — true gap!)
      - Tile 3 (x=48): handle demonstrations, including open_go_* and close_go_*.
      - Tile 4 (x=64): ajar_walk_* with the same frame and a passive leaf.
  * Dynamic Tree 0: Unitree G1 29-DOF (articulated wrists, simplified analytic collisions) + motorized
    ARX X5 parallel grippers (4 slide fingers, `left_sync`/`right_sync` equalities, 4 per-finger joint
    position servos mathematically equivalent to the tendon aperture actuators).
  * Dynamic Tree 1: Movable 8.0 kg wooden `block` (`block_free` freejoint, box `wood`).
  * Dynamic Tree 2: Movable 1.35 kg `bridge` plank (`bridge_free` freejoint, box `plank`).
  * Dynamic Tree 3: Articulated 18.0 kg hinged `door` (`door_hinge`, box `leaf`) + 0.45 kg spring-loaded
    `handle` (`handle_axis`, 3 capsules) mounted at Tile 3 origin + dynamic per-world `door_latch` PD
    actuator (`kp=4000, kv=250` when locked, `0, 0` when unlocked).
  * Dynamic Tree 4: 18 kg push_door on a passive hinge, with no handle or latch.
"""

from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from instinct_mj.assets.acp_g1 import get_acp_g1_spec
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import (
    acp_g1_actuator_cfgs,
    acp_g1_wrist_actuator_cfgs,
)

# Tile origins (16 m apart along X so tiles never overlap; all clips stay within [-2, +3] m locally)
TILE_ORIGINS = np.array(
    [
        [0.0, 0.0, 0.0],   # Tile 0: push_long, push_side
        [16.0, 0.0, 0.0],  # Tile 1: push
        [32.0, 0.0, 0.0],  # Tile 2: edge_grip
        [48.0, 0.0, 0.0],  # Tile 3: handle and latch
        [64.0, 0.0, 0.0],  # Tile 4: passive push leaf
    ],
    dtype=np.float64,
)

# Static boxes per tile: (name, pos, half_size, friction_slide, rgba)
TILE_STATIC_BOXES: dict[int, list[tuple[str, list[float], list[float], float, list[float]]]] = {
    0: [
        ("t0_ground", [0.0, 0.0, -0.15], [4.0, 4.0, 0.15], 0.55, [0.28, 0.39, 0.46, 1.0]),
        ("t0_ledge", [1.79, 0.0, 0.22], [0.59, 0.39, 0.22], 1.2, [0.38, 0.50, 0.61, 1.0]),
    ],
    1: [
        ("t1_ground", [0.0, 0.0, -0.15], [4.0, 2.0, 0.15], 0.55, [0.28, 0.39, 0.46, 1.0]),
        ("t1_ledge", [2.6, 0.0, 0.22], [1.4, 2.0, 0.22], 1.2, [0.38, 0.50, 0.61, 1.0]),
    ],
    2: [
        ("t2_bank_m1", [-1.72, 0.0, -0.46], [1.5, 2.1, 0.46], 1.2, [0.34, 0.44, 0.52, 1.0]),
        ("t2_bank_p1", [1.72, 0.0, -0.46], [1.5, 2.1, 0.46], 1.2, [0.34, 0.44, 0.52, 1.0]),
        ("t2_bottom", [0.0, 0.0, -0.95], [4.0, 3.0, 0.03], 1.2, [0.10, 0.14, 0.18, 1.0]),
        ("t2_support_m1", [-0.61, 0.35, 0.13], [0.115, 0.035, 0.13], 1.2, [0.46, 0.52, 0.58, 1.0]),
        ("t2_sill_m1", [-0.245, 0.0, 0.016], [0.025, 0.18, 0.016], 1.2, [0.85, 0.62, 0.22, 1.0]),
        ("t2_support_p1", [-0.61, 0.81, 0.13], [0.115, 0.035, 0.13], 1.2, [0.46, 0.52, 0.58, 1.0]),
        ("t2_sill_p1", [0.245, 0.0, 0.016], [0.025, 0.18, 0.016], 1.2, [0.85, 0.62, 0.22, 1.0]),
        # Corridor side walls matching Stage 3 gauntlet (rotated 180 deg around Z: y_g = -0.50 - y_t2)
        ("t2_near_wall", [0.0, 1.61, 0.85], [3.5, 0.06, 1.85], 1.0, [0.32, 0.46, 0.54, 1.0]),
        ("t2_far_wall", [0.0, -1.41, 0.85], [3.5, 0.06, 1.85], 1.0, [0.32, 0.46, 0.54, 1.0]),
    ],
    3: [
        ("t3_floor", [0.0, -0.60, -0.15], [5.0, 2.2, 0.15], 1.0, [0.58, 0.64, 0.68, 1.0]),
        # Full-width sealed doorway walls + lintel + corridor side walls (inner y in [-2.05, +0.85])
        ("t3_jamb_a", [0.0, 0.4375, 1.05], [0.065, 0.4125, 1.05], 1.0, [0.14, 0.24, 0.31, 1.0]),
        ("t3_jamb_b", [0.0, -1.54, 1.05], [0.065, 0.51, 1.05], 1.0, [0.14, 0.24, 0.31, 1.0]),
        ("t3_lintel", [0.0, -0.60, 2.40], [0.065, 1.45, 0.30], 1.0, [0.14, 0.24, 0.31, 1.0]),
        ("t3_near_wall", [0.0, -2.11, 0.85], [5.0, 0.06, 1.85], 1.0, [0.32, 0.46, 0.54, 1.0]),
        ("t3_far_wall", [0.0, 0.91, 0.85], [5.0, 0.06, 1.85], 1.0, [0.32, 0.46, 0.54, 1.0]),
    ],
}

TILE_STATIC_BOXES[4] = [
    (name.replace("t3_", "t4_"), pos, size, friction, color)
    for name, pos, size, friction, color in TILE_STATIC_BOXES[3]
]

# Mapping from group name in metadata.yaml -> (tile_id, obj_kind: 0=block, 1=bridge, 2=handle door, 3=push door)
GROUP_TO_TILE_KIND = {
    "push_long": (0, 0),
    "push_side": (0, 0),
    "push": (1, 0),
    "edge_grip": (2, 1),
    "arx_walk": (3, 2),
    "arx_latch": (3, 2),
    "arx_forward": (3, 2),
    "arx_stride": (3, 2),
}

# Parked resting poses for inactive dynamic objects (out of way, resting stably on their tiles)
BLOCK_PARK_QPOS = np.array([0.69, 0.0, 0.11, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
BRIDGE_PARK_QPOS = np.array([TILE_ORIGINS[2, 0] - 0.61, TILE_ORIGINS[2, 1] + 0.58, 0.34, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

LATCH_KP = 4000.0
LATCH_KV = 250.0
HANDLE_UNLOCK_RAD = 0.34
DOOR_RELOCK_RAD = 0.003
HANDLE_RELOCK_RAD = 0.06

# Default standing pose for the 29 G1 robot joints (matching ACP G1_CFG)
DEFAULT_G1_JOINT_POS_PATTERNS: list[tuple[str, float]] = [
    (r".*_hip_pitch_joint", -0.3),
    (r".*_knee_joint", 0.62),
    (r".*_ankle_pitch_joint", -0.33),
    (r".*_shoulder_pitch_joint", 0.35),
    (r"left_shoulder_roll_joint", 0.16),
    (r"right_shoulder_roll_joint", -0.16),
    (r".*_elbow_joint", 0.30),
]

# 9x7 local heightmap grid (identical to ACP tracker height scan: dx in [-0.4, 0.4], dy in [-0.3, 0.3], step 0.1m)
SCAN_DX = np.linspace(-0.4, 0.4, 9, dtype=np.float32)
SCAN_DY = np.linspace(-0.3, 0.3, 7, dtype=np.float32)


def build_arx_dynamic_spec(
    *,
    include_push: bool = True,
    include_static_boxes: bool = True,
    include_visuals: bool = True,
    dt: float = 0.005,
) -> mujoco.MjSpec:
    """Build the unified 5-tree dynamic ARX X5 MuJoCo MjSpec.

    Set ``include_static_boxes=False`` when generating the template XML for NablaEngine ``TerrainConfig``
    (which replaces the dummy ``floor`` plane with the exact static boxes in ``Terrain``).
    Set ``include_static_boxes=True, include_visuals=True`` for real MuJoCo evaluation and video rendering.
    """
    spec = get_acp_g1_spec(
        simplified_collision=True,
        articulated_wrists=True,
        grippers=True,
        gripper_model="arx_x5",
        gripper_width=None,  # Motorized 4-finger parallel jaws
    )
    spec.option.timestep = float(dt)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 10
    spec.option.ls_iterations = 20

    # Replace tendon gripper actuators with mathematically identical per-finger joint position servos
    # (under left_sync/right_sync, q1=q2 => F_tendon = 1200*(u - 2*q1) - 12*(2*v1) == 2400*(u/2 - q1) - 24*v1).
    # This allows official NablaEngine PhysicsParams(actuator_kp, actuator_kv) across ALL 34 actuators!
    for act in list(spec.actuators):
        if act.name in ("left_gripper", "right_gripper"):
            spec.delete(act)
    for ten in list(spec.tendons):
        if ten.name in ("left_aperture", "right_aperture"):
            spec.delete(ten)

    # Add 29 G1 joint position servos FIRST (indices 0..28), then 4 finger servos (29..32), then door_latch (33).
    act_cfgs = list(acp_g1_actuator_cfgs) + list(acp_g1_wrist_actuator_cfgs)

    def _pd_for(jname: str) -> tuple[float, float, float]:
        for cfg in act_cfgs:
            pats = (cfg.target_names_expr,) if isinstance(cfg.target_names_expr, str) else cfg.target_names_expr
            if any(re.fullmatch(p, jname) or re.match(p, jname) for p in pats):
                return float(cfg.stiffness), float(cfg.damping), float(cfg.effort_limit)
        raise KeyError(f"No ACP actuator cfg for joint {jname!r}")

    def _add_robot_actuators(body):
        for j in body.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                kp, kd, eff = _pd_for(j.name)
                act = spec.add_actuator(
                    name=j.name,
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    target=j.name,
                    forcelimited=True,
                    forcerange=[-eff, eff],
                )
                act.set_to_position(kp=kp, kv=kd)
        for child in body.bodies:
            _add_robot_actuators(child)

    _add_robot_actuators(spec.body("pelvis"))

    for side in ("left", "right"):
        for idx in (1, 2):
            jn = f"{side}_finger_{idx}_joint"
            act = spec.add_actuator(
                name=jn,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                target=jn,
                ctrllimited=True,
                ctrlrange=[0.0, 0.044],
                forcelimited=True,
                forcerange=[-10.0, 10.0],
            )
            act.set_to_position(kp=2400.0, kv=24.0)

    if include_visuals:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        spec.visual.headlight.ambient[:] = (0.35, 0.35, 0.35)
        spec.visual.headlight.diffuse[:] = (0.55, 0.55, 0.55)
        spec.visual.headlight.specular[:] = (0.1, 0.1, 0.1)
        spec.worldbody.add_light(pos=[0.0, -1.5, 4.0], dir=[0.0, 0.2, -1.0], castshadow=True)
        spec.worldbody.add_light(pos=[16.0, -1.5, 4.0], dir=[0.0, 0.2, -1.0], castshadow=True)
        spec.worldbody.add_light(pos=[32.0, -1.5, 4.0], dir=[0.0, 0.2, -1.0], castshadow=True)
        spec.worldbody.add_light(pos=[48.0, -1.5, 4.0], dir=[0.0, 0.2, -1.0], castshadow=True)

    if not include_static_boxes:
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0.0, 0.0, 0.05],
            friction=[1.0, 0.005, 0.0001],
            solref=[0.005, 1.0],
            solimp=[0.985, 0.995, 0.001, 0.5, 2.0],
        )
    else:
        for tid, boxes in TILE_STATIC_BOXES.items():
            ox, oy, oz = TILE_ORIGINS[tid]
            for bname, pos, size, fric, rgba in boxes:
                spec.worldbody.add_geom(
                    name=bname,
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[pos[0] + ox, pos[1] + oy, pos[2] + oz],
                    size=size,
                    friction=[fric, 0.005, 0.0001],
                    solref=[0.005, 1.0],
                    solimp=[0.985, 0.995, 0.001, 0.5, 2.0],
                    priority=1,
                    group=0,
                    rgba=rgba,
                )
        if include_visuals:
            # Decorative warning edge stripes on Tile 0 & Tile 1 ledges (no collision)
            for tid, lx, ys in ((0, 1.226, [-0.25, 0.0, 0.25]), (1, 1.226, [-1.0, -0.5, 0.0, 0.5, 1.0])):
                ox, oy, oz = TILE_ORIGINS[tid]
                for k, y in enumerate(ys):
                    spec.worldbody.add_geom(
                        name=f"t{tid}_stripe_{k}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[ox + lx, oy + y, oz + 0.441],
                        size=[0.026, 0.087, 0.001],
                        contype=0,
                        conaffinity=0,
                        density=0.0,
                        group=1,
                        rgba=[0.99, 0.69, 0.21, 1.0],
                    )

    # Dynamic Tree 1: Movable 8.0 kg wooden block
    block = spec.worldbody.add_body(name="block", pos=BLOCK_PARK_QPOS[:3].tolist())
    block.add_freejoint(name="block_free")
    block.add_geom(
        name="wood",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[0.26, 0.35, 0.11],
        mass=8.0,
        friction=[0.55, 0.005, 0.0001],
        solref=[0.005, 1.0],
        solimp=[0.985, 0.995, 0.001, 0.5, 2.0],
        priority=1,
        group=2,
        rgba=[0.65, 0.34, 0.13, 1.0],
    )
    if include_visuals:
        for k, y in enumerate((-0.24, -0.08, 0.08, 0.24)):
            block.add_geom(
                name=f"wood_slat_{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, y, 0.111],
                size=[0.25, 0.03, 0.002],
                contype=0,
                conaffinity=0,
                density=0.0,
                group=1,
                rgba=[0.82, 0.52, 0.25, 1.0],
            )

    # Dynamic Tree 2: Movable 1.35 kg bridge plank
    bridge = spec.worldbody.add_body(name="bridge", pos=BRIDGE_PARK_QPOS[:3].tolist())
    bridge.add_freejoint(name="bridge_free")
    bridge.add_geom(
        name="plank",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[0.27, 0.16, 0.08],
        mass=1.35,
        friction=[1.2, 0.005, 0.0001],
        solref=[0.005, 1.0],
        solimp=[0.985, 0.995, 0.001, 0.5, 2.0],
        priority=1,
        group=2,
        rgba=[0.78, 0.56, 0.32, 1.0],
    )
    if include_visuals:
        bridge.add_geom(
            name="plank_stripe",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.081],
            size=[0.26, 0.025, 0.0015],
            contype=0,
            conaffinity=0,
            density=0.0,
            group=1,
            rgba=[0.98, 0.78, 0.22, 1.0],
        )

    # Dynamic Tree 3: Articulated 18.0 kg hinged door + 0.45 kg spring-loaded handle (at Tile 3 origin)
    def add_leaf(tile, body, hinge, leaf):
        door = spec.worldbody.add_body(name=body, pos=TILE_ORIGINS[tile])
        door.add_joint(
            name=hinge,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 0.0, -1.0],
            limited=True,
            range=[0.0, 1.65],
            damping=2.0,
            frictionloss=0.35,
            solref_friction=[0.006, 1.0],
            solimp_friction=[0.995, 0.999, 0.001, 0.5, 2.0],
        )
        door.add_geom(
            name=leaf,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -0.507, 1.05],
            size=[0.019, 0.507, 1.04],
            mass=18.0,
            friction=[1.0, 0.005, 0.0001],
            group=2,
            rgba=[0.38, 0.61, 0.64, 1.0],
        )
        return door

    door = add_leaf(3, "door", "door_hinge", "leaf")
    if include_push:
        add_leaf(4, "push_door", "push_door_hinge", "push_leaf")
    handle = door.add_body(
        name="handle",
        pos=[0.0, -0.9, 0.98],
        ipos=[0.0, 0.0, 0.0],
        mass=0.45,
        inertia=[0.002, 0.004, 0.005],
    )
    handle.add_joint(
        name="handle_axis",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        pos=[0.0, 0.0, 0.0],
        axis=[-1.0, 0.0, 0.0],
        limited=True,
        range=[0.0, 0.61],
        stiffness=1.3,
        damping=0.12,
        armature=0.003,
        solref_limit=[0.005, 1.0],
    )
    handle.add_geom(
        name="stem",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.105, 0.0, 0.0, -0.105, 0.0, 0.0],
        size=[0.019, 0.0, 0.0],
        density=0.0,
        group=2,
        rgba=[0.95, 0.64, 0.2, 1.0],
    )
    handle.add_geom(
        name="lever_front",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.105, 0.0, 0.0, 0.105, 0.17, 0.0],
        size=[0.017, 0.0, 0.0],
        density=0.0,
        group=2,
        rgba=[0.95, 0.64, 0.2, 1.0],
    )
    handle.add_geom(
        name="lever_back",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.105, 0.0, 0.0, -0.105, 0.17, 0.0],
        size=[0.017, 0.0, 0.0],
        density=0.0,
        group=2,
        rgba=[0.95, 0.64, 0.2, 1.0],
    )

    # Dynamic door latch as a per-world PD position servo on door_hinge (idx 33, ctrl=0 always)
    latch_act = spec.add_actuator(
        name="door_latch",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        target="door_hinge",
        forcelimited=True,
        forcerange=[-500.0, 500.0],
    )
    latch_act.set_to_position(kp=LATCH_KP, kv=LATCH_KV)
    return spec


def make_nabla_terrain():
    """Return the NablaEngine Terrain object for the static boxes across all five tiles."""
    from nablaengine.terrain import Terrain

    eye9 = np.eye(3, dtype=np.float64).reshape(9)
    boxes = []
    for tid, blist in TILE_STATIC_BOXES.items():
        ox, oy, oz = TILE_ORIGINS[tid]
        for _, pos, size, _, _ in blist:
            boxes.append(np.concatenate([[pos[0] + ox, pos[1] + oy, pos[2] + oz], eye9, size]))
    return Terrain(boxes=np.asarray(boxes, dtype=np.float64))


@contextmanager
def arx_variant():
    """Scope the engine's single-variant build convention to startup only."""
    from nablaengine import jax_ffi, torch_ffi

    old = torch_ffi.VARIANTS, jax_ffi.VARIANTS, jax_ffi.FWD_VARIANT
    try:
        torch_ffi.VARIANTS = jax_ffi.VARIANTS = ((0, 2),)
        jax_ffi.FWD_VARIANT = (0, 2)
        yield
    finally:
        torch_ffi.VARIANTS, jax_ffi.VARIANTS, jax_ffi.FWD_VARIANT = old


def build_or_load_arx_dynamic_nabla(
    *,
    dualcam: bool = False,
    out_dir: Path | str = "~/.cache/instinct_mj/acp_nabla",
    arch: str = "sm_86",
    with_dr: bool = True,
    dt: float = 0.005,
    max_contacts: int = 64,
    max_rows: int = 448,
    islands: bool = True,
    sleeping: bool = False,
) -> tuple[Path, dict]:
    """Build the five-tree DualCam model or reuse the legacy four-tree layout.

    The older single-camera and state-only runners assume exactly three object
    kinds. Give DualCam its own cache and compile only the variant it uses.
    Keep sleeping off because gravity loads the two parked free bodies.
    """
    from nablaengine import torch_ffi
    from nablaengine.envs.convert import to_engine
    from nablaengine.model import capability
    from nablaengine.params import PhysicsParams
    from nablaengine.terrain import TERRAIN_ABI, TerrainConfig

    out_dir = Path(os.path.expanduser(str(out_dir)))
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("_five_dualcam_thick" if dualcam else "_thick") + ("_dr" if with_dr else "")
    meta_path = out_dir / f"acp_g1_29dof_arx_dynamic{suffix}_meta.json"
    xml_path = out_dir / f"acp_g1_29dof_arx_dynamic{suffix}.xml"

    settings = {"islands": islands, "sleeping": sleeping, "max_contacts": max_contacts, "max_rows": max_rows}
    if meta_path.exists() and xml_path.exists():
        meta = json.loads(meta_path.read_text())
        art_file = Path(meta.get("artifact", ""))
        if art_file.is_file() and meta.get("timestep") == dt and all(meta.get(k) == v for k, v in settings.items()):
            art_info = json.loads(art_file.read_text())
            art_abi = art_info.get("terrain_abi")
            if (
                ("push_door_qadr" in meta) == dualcam
                and art_abi == TERRAIN_ABI and art_info.get("arch") == arch
                and art_info.get("islands") == islands and art_info.get("sleeping") == sleeping
            ):
                return meta_path, meta

    spec = build_arx_dynamic_spec(include_push=dualcam, include_static_boxes=False, include_visuals=False, dt=dt)
    root = ET.fromstring(spec.to_xml())
    asset = root.find("asset")
    if asset is not None:
        root.remove(asset)
    for el in root.iter():
        for g in list(el.findall("geom")):
            if g.get("type") == "mesh" or g.get("mesh") is not None:
                el.remove(g)

    conv = to_engine(ET.tostring(root, encoding="unicode"))
    croot = ET.fromstring(conv.xml)
    cm = conv.model
    pelvis_id = cm.body("pelvis").id

    robot_geoms: set[str] = set()
    hand_arm_geoms: set[str] = set()
    for g in range(cm.ngeom):
        b = int(cm.geom_bodyid[g])
        if b > 0 and cm.body_rootid[b] == pelvis_id:
            gn = cm.geom(g).name
            robot_geoms.add(gn)
            bn = cm.body(b).name
            if any(k in bn for k in ("finger", "wrist", "elbow", "shoulder", "torso")):
                hand_arm_geoms.add(gn)

    obj_main = {"wood", "plank", "leaf", "push_leaf"}
    obj_handle = {"stem", "lever_front", "lever_back"}
    contact_el = croot.find("contact")
    for p in list(contact_el):
        g1, g2 = p.get("geom1"), p.get("geom2")
        s = {g1, g2}
        keep = False
        if "floor" in s:
            other = g2 if g1 == "floor" else g1
            if other in robot_geoms or other in ("wood", "plank"):
                if other == "wood":
                    p.set("friction", "0.55 0.55 0.005 0.0001 0.0001")
                elif other == "plank":
                    p.set("friction", "1.2 1.2 0.005 0.0001 0.0001")
                keep = True
        elif (
            (g1 in robot_geoms and g2 in obj_main) or (g2 in robot_geoms and g1 in obj_main)
            or (g1 in hand_arm_geoms and g2 in obj_handle) or (g2 in hand_arm_geoms and g1 in obj_handle)
        ):
            keep = True
        if keep:
            if p.get("condim") == "4":
                p.set("condim", "3")
        else:
            contact_el.remove(p)

    xml_pruned = ET.tostring(croot, encoding="unicode")
    xml_path.write_text(xml_pruned)
    mp = mujoco.MjModel.from_xml_string(xml_pruned)
    rep = capability.check(mp, scope="forest")
    assert rep.ok(), f"NablaEngine forest capability check failed: {rep.errors()}"

    foot_pair_ids = []
    pair_info = []
    for p in range(mp.npair):
        g1, g2 = int(mp.pair_geom1[p]), int(mp.pair_geom2[p])
        n1, n2 = mp.geom(g1).name, mp.geom(g2).name
        b1, b2 = mp.body(mp.geom_bodyid[g1]).name, mp.body(mp.geom_bodyid[g2]).name
        pair_info.append([n1, n2, b1, b2])
        if n1 == "floor" or n2 == "floor":
            other = g2 if n1 == "floor" else g1
            if "ankle_roll" in mp.body(mp.geom_bodyid[other]).name:
                foot_pair_ids.append(p)

    leg_bodies = tuple(
        mp.body(b).name
        for b in range(1, mp.nbody)
        if any(k in mp.body(b).name for k in ("_hip_", "_knee_", "_ankle_"))
    )
    # nb64 (NB=39 > 32) supports per-world actuator_kp, actuator_kv, torso COM offset, and friction
    # (dof_armature / body_inertial hooks target NB <= 32). This gives full PD + COM + friction DR
    # AND exact per-world dynamic door_latch locking/unlocking!
    pp = PhysicsParams(fields=("actuator_kp", "actuator_kv"), nu=int(mp.nu))

    tcfg = TerrainConfig(
        geoms="body",
        floor=False,
        mode="analytic",
        terrain_material=False,
        maxcon=max_contacts,
    )
    t0 = time.time()
    # Large CCD translation units can exhaust RAM with the engine CPU-count default.
    os.environ.setdefault("DK_BUILD_JOBS", "2")
    with arx_variant() if dualcam else nullcontext():
        art = torch_ffi.build(
            arch,
            model=mp,
            foot_pairs=foot_pair_ids,
            set_current=False,
            terrain=tcfg,
            com_body="torso_link",
            params=pp,
            **settings,
            contact_forces=True,
            contact_grad=False,
        )
    print(f"[INFO] Built ARX dynamic NablaEngine artifact in {time.time() - t0:.1f}s: {art}", flush=True)

    torso_id = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    leg_ids = [mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in leg_bodies]
    j_qadr = {mp.joint(j).name: int(mp.jnt_qposadr[j]) for j in range(mp.njnt)}
    j_vadr = {mp.joint(j).name: int(mp.jnt_dofadr[j]) for j in range(mp.njnt)}
    act_names = [mp.actuator(a).name for a in range(mp.nu)]
    # Robot 29 joint names in exact actuator order (0..28)
    robot_joint_names = act_names[:29]
    robot_q_idx = [j_qadr[jn] for jn in robot_joint_names]
    robot_v_idx = [j_vadr[jn] for jn in robot_joint_names]
    finger_names = ["left_finger_1_joint", "left_finger_2_joint", "right_finger_1_joint", "right_finger_2_joint"]
    finger_q_idx = [j_qadr[jn] for jn in finger_names]
    finger_v_idx = [j_vadr[jn] for jn in finger_names]

    art_info = json.loads(Path(str(art)).read_text()) if Path(str(art)).is_file() else {}
    meta = {
        **settings,
        "artifact": str(art),
        "xml": str(xml_path),
        "terrain_abi": int(art_info.get("terrain_abi", TERRAIN_ABI)),
        "mujoco_version": str(mujoco.__version__),
        "arch": str(arch),
        "with_dr": bool(with_dr),
        "timestep": float(mp.opt.timestep),
        "nq": int(mp.nq),
        "nv": int(mp.nv),
        "nu": int(mp.nu),
        "act_names": act_names,
        "robot_joint_names": robot_joint_names,
        "robot_q_idx": robot_q_idx,
        "robot_v_idx": robot_v_idx,
        "finger_names": finger_names,
        "finger_q_idx": finger_q_idx,
        "finger_v_idx": finger_v_idx,
        "block_qadr": j_qadr["block_free"],
        "block_vadr": j_vadr["block_free"],
        "bridge_qadr": j_qadr["bridge_free"],
        "bridge_vadr": j_vadr["bridge_free"],
        "door_qadr": j_qadr["door_hinge"],
        "door_vadr": j_vadr["door_hinge"],
        "handle_qadr": j_qadr["handle_axis"],
        "handle_vadr": j_vadr["handle_axis"],
        "latch_act_id": act_names.index("door_latch"),
        "foot_pair_ids": foot_pair_ids,
        "pair_info": pair_info,
        "leg_bodies": list(leg_bodies),
        "nominal_armature": [float(x) for x in mp.dof_armature],
        "nominal_torso_mass": float(mp.body_mass[torso_id]),
        "nominal_leg_masses": [float(mp.body_mass[b]) for b in leg_ids],
        "nominal_leg_inertias": [[float(v) for v in mp.body_inertia[b]] for b in leg_ids],
        "nominal_kp": [float(x) for x in mp.actuator_gainprm[:, 0]],
        "nominal_kv": [float(-x) for x in mp.actuator_biasprm[:, 2]],
        "robot_jnt_range": [
            [float(mp.jnt_range[mp.joint(jn).id, 0]), float(mp.jnt_range[mp.joint(jn).id, 1])]
            for jn in robot_joint_names
        ],
    }
    if dualcam:
        meta["push_door_qadr"] = j_qadr["push_door_hinge"]
        meta["push_door_vadr"] = j_vadr["push_door_hinge"]
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path, meta


def make_eval_mj_model(dt: float = 0.005) -> mujoco.MjModel:
    """Build real MuJoCo model with full visual meshes & exact physics matching NablaEngine."""
    spec = build_arx_dynamic_spec(include_static_boxes=True, include_visuals=True, dt=dt)
    m = spec.compile()
    m.geom_condim[:] = np.minimum(m.geom_condim, 3)
    return m


def _default_robot_q(robot_joint_names: list[str]) -> np.ndarray:
    q = np.zeros(len(robot_joint_names), dtype=np.float32)
    for i, jn in enumerate(robot_joint_names):
        for pat, val in DEFAULT_G1_JOINT_POS_PATTERNS:
            if re.fullmatch(pat, jn):
                q[i] = val
                break
    return q


def _yaw_from_quat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class StaticHeightMapGPU:
    """Exact analytic 9x7 local heightmap over the static boxes of the training tiles (GPU vectorized)."""

    def __init__(self, device: torch.device | str):
        boxes_min = []
        boxes_max = []
        boxes_top = []
        for tid, blist in TILE_STATIC_BOXES.items():
            ox, oy, oz = TILE_ORIGINS[tid]
            for _, pos, size, _, _ in blist:
                cx, cy, cz = pos[0] + ox, pos[1] + oy, pos[2] + oz
                sx, sy, sz = size
                boxes_min.append([cx - sx, cy - sy])
                boxes_max.append([cx + sx, cy + sy])
                boxes_top.append(cz + sz)
        self.bmin = torch.tensor(boxes_min, dtype=torch.float32, device=device)  # (M, 2)
        self.bmax = torch.tensor(boxes_max, dtype=torch.float32, device=device)  # (M, 2)
        self.btop = torch.tensor(boxes_top, dtype=torch.float32, device=device)  # (M,)
        # Grid offsets (63, 2) in y-major order matching ACP height scanner
        gx, gy = np.meshgrid(SCAN_DX, SCAN_DY, indexing="xy")  # (7, 9)
        self.grid = torch.tensor(np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1), dtype=torch.float32, device=device)

    @torch.no_grad()
    def sample(self, pelvis_pos: torch.Tensor, pelvis_yaw: torch.Tensor) -> torch.Tensor:
        """Return (B, 63) height scan: clamp(pelvis_z - ground_z - 0.5, -1.0, 1.0)."""
        c = torch.cos(pelvis_yaw).unsqueeze(-1)  # (B, 1)
        s = torch.sin(pelvis_yaw).unsqueeze(-1)
        dx = self.grid[:, 0].unsqueeze(0)  # (1, 63)
        dy = self.grid[:, 1].unsqueeze(0)
        wx = pelvis_pos[:, 0:1] + c * dx - s * dy  # (B, 63)
        wy = pelvis_pos[:, 1:2] + s * dx + c * dy
        # Check containment in each static box (B, 63, M)
        inside = (
            (wx.unsqueeze(-1) >= self.bmin[:, 0])
            & (wx.unsqueeze(-1) <= self.bmax[:, 0])
            & (wy.unsqueeze(-1) >= self.bmin[:, 1])
            & (wy.unsqueeze(-1) <= self.bmax[:, 1])
        )
        # Only consider surfaces below pelvis_z + 1.5 (ignore lintel overhead at z=2.14!)
        below = self.btop.view(1, 1, -1) <= (pelvis_pos[:, 2:3].unsqueeze(-1) + 0.9)
        valid = inside & below
        z_cand = torch.where(valid, self.btop.view(1, 1, -1), -1.5)
        ground_z = z_cand.max(dim=-1).values
        return (pelvis_pos[:, 2:3] - ground_z - 0.5).clamp(-1.0, 1.0)


@dataclass
class ArxDynamicDataset:
    """All 9 dynamic interaction clips packed as contiguous GPU tensors for zero-overhead indexing."""

    clip_names: list[str]
    clip_starts: torch.Tensor       # (C,) long
    clip_lengths: torch.Tensor      # (C,) long
    clip_tiles: torch.Tensor        # (C,) long (0..3)
    clip_kinds: torch.Tensor        # (C,) long (0=block, 1=bridge, 2=handle door, 3=push door)
    frame_clip_id: torch.Tensor     # (T,) long
    frame_tile_origin: torch.Tensor # (T, 3) float32
    frame_obj_kind: torch.Tensor    # (T,) long
    qpos: torch.Tensor              # (T, 56) float32
    qvel: torch.Tensor              # (T, 53) float32
    locked: torch.Tensor            # (T,) bool
    # 9 ACP tracked links FK in world coordinates (matching ACPKinematics link order!)
    ref_body_pos: torch.Tensor      # (T, 9, 3) float32
    ref_body_rot: torch.Tensor      # (T, 9, 3, 3) float32
    # 13-region contact labels & TRUE ACP next-onset contact targets in world coordinates
    region_flag: torch.Tensor       # (T, 13) bool
    region_pos_w: torch.Tensor      # (T, 13, 3) float32
    next_target_w: torch.Tensor     # (T, 13, 3) float32 (next distinct contact onset if in stance!)
    next_target_valid: torch.Tensor # (T, 13) bool
    next_target_dt: torch.Tensor    # (T, 13) float32 in [0, 1] (frames to target / 75)
    # Goal lookahead (0.5 s ahead pelvis pos & yaw in world coordinates)
    goal_pos_w: torch.Tensor        # (T, 3) float32
    goal_yaw: torch.Tensor          # (T,) float32
    # Convenience slices
    default_q: torch.Tensor         # (29,) float32
    jnt_lo: torch.Tensor            # (29,) float32
    jnt_hi: torch.Tensor            # (29,) float32
    contact_links: list[str]

    @property
    def num_clips(self) -> int:
        return len(self.clip_names)

    @property
    def total_frames(self) -> int:
        return int(self.qpos.shape[0])


def _dwell_frames(qpos: np.ndarray, hand_contact: np.ndarray, before_grasp: int, before_release: int) -> np.ndarray:
    """Source-frame index that pauses at the stillest frame just before the first grasp and before its release."""
    step = np.abs(np.diff(qpos, axis=0, append=qpos[-1:])).max(axis=1)
    on = int(np.flatnonzero(hand_contact)[0])
    off = on + int(np.flatnonzero(~hand_contact[on:])[0])
    hold_on = max(on - 30, 0) + int(np.argmin(step[max(on - 30, 0) : on]))
    hold_off = off - 30 + int(np.argmin(step[off - 30 : off]))
    if max(step[hold_on], step[hold_off]) * 50.0 > 0.15:
        raise ValueError("Cannot insert a pause: the reference is moving at the grasp/release")
    repeats = np.ones(len(qpos), dtype=np.int64)
    repeats[hold_on] += before_grasp
    repeats[hold_off] += before_release
    return np.repeat(np.arange(len(qpos)), repeats)


def load_arx_dynamic_dataset(
    dataset_dir: Path | str,
    meta: dict,
    device: torch.device | str = "cuda",
    grasp_dwell_variants: tuple[tuple[int, int], ...] = (),
) -> ArxDynamicDataset:
    """Load all dynamic ARX X5 clips (full robot + fingers + block/bridge/door/handle + 13-region contacts)."""
    from instinct_mj.rl.acp.planner import CONTACT_LINKS

    root = Path(os.path.expanduser(str(dataset_dir)))
    md = yaml.safe_load((root / "metadata.yaml").read_text())

    # Compile unified model once for exact mj_differentiatePos & FK of the 9 ACP contact links
    m_uni = mujoco.MjModel.from_xml_path(meta["xml"])
    d_uni = mujoco.MjData(m_uni)
    j_qadr = {m_uni.joint(j).name: int(m_uni.jnt_qposadr[j]) for j in range(m_uni.njnt)}
    contact_body_ids = [mujoco.mj_name2id(m_uni, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in CONTACT_LINKS]

    clip_names: list[str] = []
    clip_starts: list[int] = []
    clip_lengths: list[int] = []
    clip_tiles: list[int] = []
    clip_kinds: list[int] = []

    qpos_all, qvel_all, locked_all = [], [], []
    bpos_all, brot_all = [], []
    rflag_all, rpos_all, ntgt_all, nval_all, ndt_all = [], [], [], [], []
    gpos_all, gyaw_all = [], []
    f_cid_all, f_orig_all, f_kind_all = [], [], []

    cursor = 0
    dt_frame = 0.02  # 50 Hz
    lookahead_frames = 25  # 0.5 s lookahead goal

    # Same poses, different grasp/release timing, so contact flags cannot be inferred from the state alone.
    # Only the plank clip stands still at both events; the lever clips are walking when they let go.
    jobs = [(entry, None) for entry in md["motion_files"]]
    jobs += [(e, d) for e in md["motion_files"] if GROUP_TO_TILE_KIND[e["group"]][1] == 1 for d in grasp_dwell_variants]
    for cid, (entry, dwell) in enumerate(jobs):
        stem = Path(entry["motion_file"]).stem
        group = entry["group"]
        tid, kind = GROUP_TO_TILE_KIND[group]
        if stem.startswith("ajar_walk_") and "push_door_qadr" in meta:
            tid, kind = 4, 3
        origin = np.asarray(meta.get("push_origin", TILE_ORIGINS[4])) if kind == 3 else TILE_ORIGINS[tid]

        inter = np.load(root / "interaction" / f"{stem}.npz")
        cont = np.load(root / "motions" / f"{stem}.contacts.npz")
        src_m = mujoco.MjModel.from_xml_path(str(root / str(inter["scene"])))
        q_src = np.asarray(inter["qpos"], dtype=np.float64)
        src_idx = np.arange(len(q_src))
        if dwell is not None:
            src_idx = _dwell_frames(q_src, np.asarray(cont["region_flag"], dtype=bool)[:, 9:13].any(axis=1), *dwell)
            q_src = q_src[src_idx]
        T = len(q_src)

        q_uni = np.zeros((T, m_uni.nq), dtype=np.float64)
        # Park inactive objects cleanly on their resting tiles
        q_uni[:, meta["block_qadr"] : meta["block_qadr"] + 7] = BLOCK_PARK_QPOS
        q_uni[:, meta["bridge_qadr"] : meta["bridge_qadr"] + 7] = BRIDGE_PARK_QPOS
        q_uni[:, meta["door_qadr"]] = 0.0
        q_uni[:, meta["handle_qadr"]] = 0.0

        # Map every joint present in source scene into unified qpos (adding tile origin to freejoints!)
        for j in range(src_m.njnt):
            jn = src_m.joint(j).name
            if kind == 3 and jn == "handle_axis":
                continue
            if jn not in j_qadr:
                continue
            sa = int(src_m.jnt_qposadr[j])
            da = meta["push_door_qadr"] if kind == 3 and jn == "door_hinge" else j_qadr[jn]
            if src_m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                q_uni[:, da : da + 7] = q_src[:, sa : sa + 7]
                q_uni[:, da : da + 3] += origin[None, :]
            else:
                q_uni[:, da] = q_src[:, sa]

        # Exact velocities via MuJoCo's mj_differentiatePos (handles quaternions properly!)
        v_uni = np.zeros((T, m_uni.nv), dtype=np.float64)
        for t in range(T - 1):
            mujoco.mj_differentiatePos(m_uni, v_uni[t], dt_frame, q_uni[t], q_uni[t + 1])
        v_uni[-1] = v_uni[-2]

        # Exact FK of the 9 ACP contact links
        bp = np.zeros((T, len(CONTACT_LINKS), 3), dtype=np.float32)
        br = np.zeros((T, len(CONTACT_LINKS), 3, 3), dtype=np.float32)
        for t in range(T):
            d_uni.qpos[:] = q_uni[t]
            mujoco.mj_kinematics(m_uni, d_uni)
            for k, bid in enumerate(contact_body_ids):
                bp[t, k] = d_uni.xpos[bid]
                br[t, k] = d_uni.xmat[bid].reshape(3, 3)

        # Locked state
        if kind == 2 and "locked" in inter:
            lk = np.asarray(inter["locked"], dtype=bool)[src_idx]
        else:
            lk = np.zeros((T,), dtype=bool)

        # 13-region contact labels & next-contact targets
        rflag = np.asarray(cont["region_flag"], dtype=bool)[src_idx]  # (T, 13)
        rpos = np.asarray(cont["region_pos_w"], dtype=np.float32)[src_idx] + origin[None, None, :].astype(np.float32)
        rpos[~rflag] = 0.0

        # TRUE ACP next-onset contact targets for all 13 regions:
        #   - If NOT in contact at frame t: target = upcoming contact onset within 75 frames (1.5 s).
        #   - If IN contact at frame t: look past the current contact segment to the NEXT distinct onset
        #     within 75 frames (disambiguates left- vs right-foot-first gait like 729 vs 2268!),
        #     falling back to current contact pos if no further onset exists.
        ntgt = np.zeros((T, 13, 3), dtype=np.float32)
        nval = np.zeros((T, 13), dtype=bool)
        ndt = np.ones((T, 13), dtype=np.float32)
        horizon_look = 75
        for r in range(13):
            col = rflag[:, r]
            # Find segment start indices (False -> True transitions, plus t=0 if True)
            onsets = np.where(col & np.r_[True, ~col[:-1]])[0]
            # For each frame t, find the first onset strictly > t (if in contact) or >= t (if not in contact)
            for t in range(T):
                if col[t]:
                    # Find first onset strictly after current segment ends
                    nxt_cands = onsets[onsets > t]
                    # Skip if nxt_cands[0] is somehow inside same segment (impossible since onsets are False->True)
                    if len(nxt_cands) > 0 and (nxt_cands[0] - t) <= horizon_look:
                        nt = int(nxt_cands[0])
                        ntgt[t, r] = rpos[nt, r]
                        nval[t, r] = True
                        ndt[t, r] = float(nt - t) / float(horizon_look)
                    else:
                        ntgt[t, r] = rpos[t, r]
                        nval[t, r] = True
                        ndt[t, r] = 0.0
                else:
                    nxt_cands = onsets[onsets >= t]
                    if len(nxt_cands) > 0 and (nxt_cands[0] - t) <= horizon_look:
                        nt = int(nxt_cands[0])
                        ntgt[t, r] = rpos[nt, r]
                        nval[t, r] = True
                        ndt[t, r] = float(nt - t) / float(horizon_look)

        # Lookahead goal (pelvis pos & yaw 0.5 s ahead)
        idx_g = np.minimum(np.arange(T) + lookahead_frames, T - 1)
        gpos = q_uni[idx_g, :3].astype(np.float32)
        gyaw = _yaw_from_quat_np(q_uni[idx_g, 3:7]).astype(np.float32)

        clip_names.append(stem if dwell is None else f"{stem}_dwell{dwell[0]}_{dwell[1]}")
        clip_starts.append(cursor)
        clip_lengths.append(T)
        clip_tiles.append(tid)
        clip_kinds.append(kind)
        cursor += T

        qpos_all.append(q_uni.astype(np.float32))
        qvel_all.append(v_uni.astype(np.float32))
        locked_all.append(lk)
        bpos_all.append(bp)
        brot_all.append(br)
        rflag_all.append(rflag)
        rpos_all.append(rpos)
        ntgt_all.append(ntgt)
        nval_all.append(nval)
        ndt_all.append(ndt)
        gpos_all.append(gpos)
        gyaw_all.append(gyaw)
        f_cid_all.append(np.full(T, cid, dtype=np.int64))
        f_orig_all.append(np.broadcast_to(origin.astype(np.float32), (T, 3)).copy())
        f_kind_all.append(np.full(T, kind, dtype=np.int64))

    def_q = _default_robot_q(meta["robot_joint_names"])
    jrange = np.asarray(meta["robot_jnt_range"], dtype=np.float32)
    jmid = 0.5 * (jrange[:, 0] + jrange[:, 1])
    jhalf = 0.5 * (jrange[:, 1] - jrange[:, 0]) * 0.9
    q_all_np = np.concatenate(qpos_all)
    r_q_idx = np.asarray(meta["robot_q_idx"], dtype=np.int64)
    # Never penalize feasible dataset reference poses (e.g., edge_grip deep squat) as joint-limit violations.
    jnt_lo = np.maximum(jrange[:, 0], np.minimum(jmid - jhalf, q_all_np[:, r_q_idx].min(axis=0) - 0.02))
    jnt_hi = np.minimum(jrange[:, 1], np.maximum(jmid + jhalf, q_all_np[:, r_q_idx].max(axis=0) + 0.02))

    dev = torch.device(device)
    return ArxDynamicDataset(
        clip_names=clip_names,
        clip_starts=torch.tensor(clip_starts, dtype=torch.long, device=dev),
        clip_lengths=torch.tensor(clip_lengths, dtype=torch.long, device=dev),
        clip_tiles=torch.tensor(clip_tiles, dtype=torch.long, device=dev),
        clip_kinds=torch.tensor(clip_kinds, dtype=torch.long, device=dev),
        frame_clip_id=torch.tensor(np.concatenate(f_cid_all), dtype=torch.long, device=dev),
        frame_tile_origin=torch.tensor(np.concatenate(f_orig_all), dtype=torch.float32, device=dev),
        frame_obj_kind=torch.tensor(np.concatenate(f_kind_all), dtype=torch.long, device=dev),
        qpos=torch.tensor(q_all_np, dtype=torch.float32, device=dev),
        qvel=torch.tensor(np.concatenate(qvel_all), dtype=torch.float32, device=dev),
        locked=torch.tensor(np.concatenate(locked_all), dtype=torch.bool, device=dev),
        ref_body_pos=torch.tensor(np.concatenate(bpos_all), dtype=torch.float32, device=dev),
        ref_body_rot=torch.tensor(np.concatenate(brot_all), dtype=torch.float32, device=dev),
        region_flag=torch.tensor(np.concatenate(rflag_all), dtype=torch.bool, device=dev),
        region_pos_w=torch.tensor(np.concatenate(rpos_all), dtype=torch.float32, device=dev),
        next_target_w=torch.tensor(np.concatenate(ntgt_all), dtype=torch.float32, device=dev),
        next_target_valid=torch.tensor(np.concatenate(nval_all), dtype=torch.bool, device=dev),
        next_target_dt=torch.tensor(np.concatenate(ndt_all), dtype=torch.float32, device=dev),
        goal_pos_w=torch.tensor(np.concatenate(gpos_all), dtype=torch.float32, device=dev),
        goal_yaw=torch.tensor(np.concatenate(gyaw_all), dtype=torch.float32, device=dev),
        default_q=torch.tensor(def_q, dtype=torch.float32, device=dev),
        jnt_lo=torch.tensor(jnt_lo, dtype=torch.float32, device=dev),
        jnt_hi=torch.tensor(jnt_hi, dtype=torch.float32, device=dev),
        contact_links=list(CONTACT_LINKS),
    )
