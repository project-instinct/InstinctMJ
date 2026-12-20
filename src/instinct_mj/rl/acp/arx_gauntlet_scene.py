"""Shared MuJoCo and NablaEngine geometry for the sealed ARX corridor."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch

from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    TILE_STATIC_BOXES,
    arx_variant,
    build_arx_dynamic_spec,
)

DOORS = (48.0, 40.8, 37.8)
DOOR_HAS_HANDLE = (True, False, True)
HANDLE_DOORS = tuple(i for i, has in enumerate(DOOR_HAS_HANDLE) if has)
GAP = (44.4, -0.50, 0.0)
FINISH = DOORS[-1] - 1.65
# The edge_grip recording begins with the long axis across the two supports.
PLANK_START = (GAP[0] + 0.61, GAP[1] - 0.61, 0.166, -(0.5**0.5), 0.0, 0.0, 0.5**0.5)
PLANK_TARGET = (*GAP[:2], 0.166)
CACHE = Path.home() / ".cache/instinct_mj/arx_gauntlet"
SUFFIX = ("", "_2", "_3")
WALL = (0.32, 0.46, 0.54, 1.0)
FRAME = (0.14, 0.24, 0.31, 1.0)
# Tile 2 rotated by pi around Z. Keep the original banks and join their
# outer edges to the rest of the corridor. No continuous floor under the slit.
BOXES = [
    (name, (GAP[0] - p[0], GAP[1] - p[1], p[2]), tuple(r), tuple(color))
    for name, p, r, _, color in TILE_STATIC_BOXES[2]
]
start, end = 50.6, 34.6
center, half = (start + end) / 2, (start - end) / 2
for name, lo, hi in (
    ("approach", GAP[0] + 3.22, start + 0.1),
    ("exit", end - 0.1, GAP[0] - 3.22),
):
    BOXES.append(
        (
            name,
            ((lo + hi) / 2, GAP[1], -0.46),
            ((hi - lo) / 2, 2.1, 0.46),
            (0.34, 0.44, 0.52, 1.0),
        )
    )
BOXES.extend(
    [
        ("near_wall", (center, -1.76, 0.85), (half + 0.05, 0.06, 1.85), WALL),
        ("far_wall", (center, 0.76, 0.85), (half + 0.05, 0.06, 1.85), WALL),
        ("start_wall", (start, -0.5, 1.35), (0.06, 1.3, 1.35), WALL),
        ("end_wall", (end, -0.5, 1.35), (0.06, 1.3, 1.35), WALL),
    ]
)
for x, s in zip(DOORS, SUFFIX, strict=True):
    BOXES.extend(
        [
            ("left" + s, (x, -1.37, 1.05), (0.065, 0.33, 1.05), FRAME),
            ("right" + s, (x, 0.36, 1.05), (0.065, 0.34, 1.05), FRAME),
            ("lintel" + s, (x, -0.5, 2.4), (0.065, 1.215, 0.3), FRAME),
        ]
    )


def terrain():
    from nablaengine.terrain import Terrain

    return Terrain(
        boxes=np.array([[*p, *np.eye(3).ravel(), *r] for _, p, r, _ in BOXES])
    )


def scene_xml(real=False):
    """Reuse Tile 2’s free plank and only install handle hardware on locking doors."""
    root = ET.fromstring(
        build_arx_dynamic_spec(
            include_static_boxes=False, include_visuals=real, include_push=False
        ).to_xml()
    )
    world = root.find("worldbody")
    actuators = root.find("actuator")
    door = world.find("body[@name='door']")
    latch = actuators.find("*[@name='door_latch']")
    doors_el = [door]
    for x, s in zip(DOORS[1:], SUFFIX[1:], strict=True):
        extra = copy.deepcopy(door)
        extra.set("pos", f"{x} 0 0")
        for node in extra.iter():
            if node.get("name"):
                node.set("name", node.get("name") + s)
        world.append(extra)
        doors_el.append(extra)
        motor = copy.deepcopy(latch)
        motor.set("name", "door_latch" + s)
        motor.set("joint", "door_hinge" + s)
        actuators.append(motor)
    for d_el, suffix, has_handle in zip(doors_el, SUFFIX, DOOR_HAS_HANDLE, strict=True):
        if not has_handle:
            d_el.remove(d_el.find(f"body[@name='handle{suffix}']"))
            actuators.remove(actuators.find(f"*[@name='door_latch{suffix}']"))
    world.remove(world.find("body[@name='block']"))
    bridge = world.find("body[@name='bridge']")
    bridge.set("pos", " ".join(map(str, PLANK_START[:3])))
    bridge.set("quat", " ".join(map(str, PLANK_START[3:])))
    if real:
        from instinct_mj.assets.acp_g1 import ACP_G1_MESHES_DIR

        root.find("compiler").set("meshdir", str(ACP_G1_MESHES_DIR))
        world.remove(world.find("geom[@name='floor']"))
        for name, p, r, color in BOXES:
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="box",
                pos=" ".join(map(str, p)),
                size=" ".join(map(str, r)),
                rgba=" ".join(map(str, color)),
                friction="1.2 .005 .0001" if name.startswith("t2_") else "1 .005 .0001",
                priority="1",
                solref=".005 1",
                solimp=".985 .995 .001 .5 2",
            )
    else:
        root.remove(root.find("asset"))
        for node in root.iter():
            for geom in node.findall("geom"):
                if geom.get("mesh") or geom.get("type") == "mesh":
                    node.remove(geom)
    return ET.tostring(root, encoding="unicode")


def engine_xml():
    from nablaengine.envs.convert import to_engine

    conv = to_engine(scene_xml())
    root = ET.fromstring(conv.xml)
    m = conv.model
    robot = {
        m.geom(i).name
        for i, b in enumerate(m.geom_bodyid)
        if m.body_rootid[b] == m.body("pelvis").id
    }
    plank = {"plank"}
    doors = {
        name + s
        for name in ("leaf", "stem", "lever_front", "lever_back")
        for s in SUFFIX
    }
    contact = root.find("contact")
    for p in list(contact):
        pair = {p.get("geom1"), p.get("geom2")}
        # Terrain replaces the floor for robot and plank pairs. Hinges cannot
        # reach one another. Keep plank/door impacts.
        if (pair & robot and pair & (plank | doors | {"floor"})) or (
            pair & plank and pair <= plank | doors | {"floor"}
        ):
            p.set("condim", "3")
            if pair & plank and "floor" in pair:
                p.set("friction", "1.2 1.2 .005 .0001 .0001")
        else:
            contact.remove(p)
    return ET.tostring(root, encoding="unicode")


def metadata(xml):
    m = mujoco.MjModel.from_xml_path(str(xml))

    def addresses(name):
        j = m.joint(name)
        return int(j.qposadr[0]), int(j.dofadr[0])

    names = [m.actuator(i).name for i in range(29)]
    fingers = [f"{side}_finger_{i}_joint" for side in ("left", "right") for i in (1, 2)]
    meta = {
        "xml": str(xml),
        "nq": m.nq,
        "nv": m.nv,
        "nu": m.nu,
        "timestep": m.opt.timestep,
        "robot_joint_names": names,
        "robot_jnt_range": [m.joint(n).range.tolist() for n in names],
        "nominal_kp": m.actuator_gainprm[:, 0].tolist(),
        "nominal_kv": (-m.actuator_biasprm[:, 2]).tolist(),
    }
    for key, seq in (
        ("robot", names),
        ("finger", fingers),
        ("doors", ["door_hinge" + s for s in SUFFIX]),
        ("handles", ["handle_axis" + SUFFIX[i] for i in HANDLE_DOORS]),
    ):
        meta[key + "_q_idx"], meta[key + "_v_idx"] = map(
            list, zip(*(addresses(n) for n in seq), strict=True)
        )
    for key, j in (
        ("door", "door_hinge"),
        ("handle", "handle_axis"),
        ("bridge", "bridge_free"),
    ):
        meta[key + "_qadr"], meta[key + "_vadr"] = addresses(j)
    meta["latch_act_id"] = m.actuator("door_latch").id
    assert m.nv <= 64 and [
        m.actuator("door_latch" + SUFFIX[i]).id for i in HANDLE_DOORS
    ] == list(range(33, m.nu))
    return meta, m


def build(islands=True, arch="sm_86", cache=CACHE):
    from nablaengine import torch_ffi
    from nablaengine.params import PhysicsParams
    from nablaengine.terrain import TerrainConfig

    os.environ.setdefault("DK_BUILD_JOBS", "2")
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(exist_ok=True, parents=True)
    text = engine_xml()
    key = hashlib.sha256(text.encode()).hexdigest()[:16]
    xml = cache / f"scene_{key}.xml"
    manifest = cache / f"{arch}_{key}_{'islands' if islands else 'dense'}.json"
    xml.write_text(text)
    meta, m = metadata(xml)
    print(
        f"Gauntlet {m.nv} DOFs, {m.ntree} trees, {m.npair} pairs. {manifest}",
        flush=True,
    )
    if manifest.exists():
        path = cache / json.loads(manifest.read_text())
        if path.is_file():
            info = json.loads(path.read_text())
            if (
                info["islands"] == islands
                and info["arch"] == arch
                and info["sources_sha256"] == torch_ffi.sources_sha256()
                and all((cache / info[k]).exists() for k in ("library", "consts"))
            ):
                return dict(meta, artifact=str(path))
    feet = [
        i
        for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2, strict=True))
        if "floor" in (m.geom(a).name, m.geom(b).name)
        and "ankle_roll"
        in (m.body(m.geom_bodyid[a]).name + m.body(m.geom_bodyid[b]).name)
    ]
    with arx_variant():
        path = Path(
            torch_ffi.build(
                arch,
                model=m,
                foot_pairs=feet,
                set_current=False,
                params=PhysicsParams(fields=("actuator_kp", "actuator_kv"), nu=m.nu),
                com_body="torso_link",
                terrain=TerrainConfig(
                    geoms="body",
                    floor=False,
                    mode="analytic",
                    terrain_material=False,
                    maxcon=64,
                ),
                max_contacts=64,
                max_rows=448,
                islands=islands,
            )
        )
    import shutil

    info = json.loads(path.read_text())
    for file in [path, path.parent / info["library"], path.parent / info["consts"]]:
        if file.parent != cache:
            shutil.copy2(file, cache)
    manifest.write_text(json.dumps(path.name))
    return dict(meta, artifact=str(cache / path.name))


def initialize(meta):
    from nablaengine import torch_ffi

    with arx_variant():
        info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(terrain(), device="cuda")
    return info


def latch_state(locked, angle, handle, velocity):
    """Re-arm only on return to the jamb with the handle released."""
    engaged = (locked & (handle <= HANDLE_UNLOCK_RAD)) | (
        (angle < DOOR_RELOCK_RAD) & (handle < HANDLE_RELOCK_RAD) & (velocity < 0)
    )
    return torch.stack(
        [
            engaged[:, i] if has else torch.zeros_like(engaged[:, i])
            for i, has in enumerate(DOOR_HAS_HANDLE)
        ],
        -1,
    )


def latch_params(params, locked, layout):
    out = params.clone()
    for key, value in (("actuator_kp", LATCH_KP), ("actuator_kv", LATCH_KV)):
        start = layout["params." + key][0] + 33
        out[:, start : start + len(HANDLE_DOORS)] = (
            torch.stack([locked[:, i] for i in HANDLE_DOORS], -1).float() * value
        )
    return out


def door_index(x, hinges):
    return (x[:, None] < hinges[None, :2] - 0.45).sum(-1)


def course_stage(x, hinges):
    """Current interaction, with the bridge active until the far-bank landing."""
    return (
        (x < hinges[0] - 0.45).long()
        + (x < GAP[0] - 0.55).long()
        + (x < hinges[1] - 0.45).long()
    )


def waypoint(q, hinges):
    """Advance along -X with a smooth transition into the bridge lane."""
    x = q[:, 0]
    cleared = torch.sigmoid((hinges - 0.12 - x[:, None]) * 7)
    lane = torch.sigmoid((GAP[0] + 2.0 - x) * 4) * torch.sigmoid((x - GAP[0] + 1.7) * 4)
    gx = hinges[0] - 1.05 + (hinges[1] - hinges[0]) * cleared[:, 0]
    gx = gx + (hinges[2] - hinges[1]) * cleared[:, 1] - 1.15 * cleared[:, 2]
    # Align the right-hand shoulder with the brass lever (y=-0.82) when
    # approaching locked doors 1 & 3, and center at y=-0.68 for push door 2.
    near_lock1 = torch.sigmoid((x - (hinges[0] - 0.05)) * 6)
    near_lock3 = torch.sigmoid((hinges[1] - 0.65 - x) * 4) * torch.sigmoid(
        (x - (hinges[2] - 0.05)) * 6
    )
    lock_bias = -0.18 * torch.clamp(near_lock1 + near_lock3, 0.0, 1.0)
    gy = -0.70 + lock_bias + 0.20 * lane + 0.10 * cleared[:, 2]
    return torch.stack((gx, gy, torch.full_like(x, 0.76)), dim=-1)


def bridge_ready(plank):
    """Both ends overlap the two raised sills, with the board flat at sill height."""
    x, y, z, _w, i, j, k = plank.unbind(-1)
    along = (1 - 2 * (j.square() + k.square())).abs()
    up = 1 - 2 * (i.square() + j.square())
    return (
        ((x - GAP[0]).abs() + 0.22 < 0.27 * along)
        & ((y - GAP[1]).abs() < 0.11)
        & ((z - PLANK_TARGET[2]).abs() < 0.02)
        & (up > 0.995)
        & (along > 0.98)
    )


def missed_bridge(before, after, plank):
    crossed = (before[:, 0] >= GAP[0]) & (after[:, 0] < GAP[0])
    return crossed & (~bridge_ready(plank) | ((after[:, 1] - plank[:, 1]).abs() > 0.16))


def model_order(src, dst):
    """Indices gathering src qpos/qvel/ctrl into dst order, including the free joints."""
    q, v = [], []
    for j in range(dst.njnt):
        joint = src.joint(dst.joint(j).name)
        free = joint.type[0] == mujoco.mjtJoint.mjJNT_FREE
        q.extend(int(joint.qposadr[0]) + k for k in range(7 if free else 1))
        v.extend(int(joint.dofadr[0]) + k for k in range(6 if free else 1))
    u = [src.actuator(dst.actuator(i).name).id for i in range(dst.nu)]
    return np.asarray(q), np.asarray(v), np.asarray(u)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    print(build(not parser.parse_args().dense)["artifact"])
