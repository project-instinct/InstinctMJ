"""Shared MuJoCo and NablaEngine geometry for the sealed ARX corridor."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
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
    build_arx_dynamic_spec,
)

DOORS = (48.0, 45.3, 42.6)
DOOR_HAS_HANDLE = (True, False, True)  # True = locked handle door, False = handle-free push door
PARK = ((46.55, 2.1, 0.23), (43.85, 2.1, 0.23))
CRATE = (0.21, 0.30, 0.23)
CACHE = Path.home() / ".cache/instinct_mj/arx_gauntlet"
SUFFIX = ("", "_2", "_3")
WALL = (0.32, 0.46, 0.54, 1.0)
FRAME = (0.14, 0.24, 0.31, 1.0)
BOXES = [
    ("ground", (45, 0, -0.12), (6, 3, 0.12), (0.65, 0.69, 0.7, 1.0)),
    ("near_wall", (45, -1.76, 1.35), (5.65, 0.06, 1.35), WALL),
    ("far_wall", (45, 0.76, 1.35), (5.65, 0.06, 1.35), WALL),
    ("start_wall", (50.6, -0.5, 1.35), (0.06, 1.3, 1.35), WALL),
    ("end_wall", (39.4, -0.5, 1.35), (0.06, 1.3, 1.35), WALL),
]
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


def scene_xml(real=False, door_handles=DOOR_HAS_HANDLE):
    """Keep the first door and the two free joint names for the demonstration loader."""
    root = ET.fromstring(
        build_arx_dynamic_spec(
            include_static_boxes=False, include_visuals=real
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
    for d_el, s, has_handle in zip(doors_el, SUFFIX, door_handles, strict=True):
        if not has_handle:
            h_el = d_el.find(f"body[@name='handle{s}']")
            if h_el is not None:
                for geom in list(h_el.findall("geom")):
                    h_el.remove(geom)
    for name, pos in zip(("block", "bridge"), PARK, strict=True):
        body = world.find(f"body[@name='{name}']")
        body.set("pos", " ".join(map(str, pos)))
        for geom in body.findall("geom"):
            body.remove(geom)
        ET.SubElement(
            body,
            "geom",
            name=name + "_crate",
            type="box",
            size=" ".join(map(str, CRATE)),
            mass="5",
            group="2",
            rgba=".72 .38 .11 1",
            friction=".5 .005 .0001",
            priority="1",
        )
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
    boxes = {"block_crate", "bridge_crate"}
    doors = {
        name + s
        for name in ("leaf", "stem", "lever_front", "lever_back")
        for s in SUFFIX
    }
    contact = root.find("contact")
    for p in list(contact):
        pair = {p.get("geom1"), p.get("geom2")}
        # Terrain replaces the floor for robot and crate pairs. Hinges cannot
        # reach one another. Keep crate/door and crate/crate impacts.
        if (pair & robot and pair & (boxes | doors | {"floor"})) or (
            pair & boxes and pair <= boxes | doors | {"floor"}
        ):
            p.set("condim", "3")
            if pair & boxes and "floor" in pair:
                p.set("friction", ".5 .5 .005 .0001 .0001")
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
        ("handles", ["handle_axis" + s for s in SUFFIX]),
    ):
        meta[key + "_q_idx"], meta[key + "_v_idx"] = map(
            list, zip(*(addresses(n) for n in seq), strict=True)
        )
    for key, j in (
        ("door", "door_hinge"),
        ("handle", "handle_axis"),
        ("block", "block_free"),
        ("bridge", "bridge_free"),
    ):
        meta[key + "_qadr"], meta[key + "_vadr"] = addresses(j)
    meta["latch_act_id"] = m.actuator("door_latch").id
    assert m.nv <= 64 and [m.actuator("door_latch" + s).id for s in SUFFIX] == [
        33,
        34,
        35,
    ]
    return meta, m


@contextmanager
def _arx_variant():
    """Scope the engine's single-variant build convention to startup only."""
    from nablaengine import jax_ffi, torch_ffi

    old = torch_ffi.VARIANTS, jax_ffi.VARIANTS, jax_ffi.FWD_VARIANT
    try:
        torch_ffi.VARIANTS = jax_ffi.VARIANTS = ((0, 2),)
        jax_ffi.FWD_VARIANT = (0, 2)
        yield
    finally:
        torch_ffi.VARIANTS, jax_ffi.VARIANTS, jax_ffi.FWD_VARIANT = old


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
    with _arx_variant():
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

    with _arx_variant():
        info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(terrain(), device="cuda")
    return info


def latch_state(locked, angle, handle, velocity):
    """Re-arm only on return to the jamb with the handle released."""
    return (locked & (handle <= HANDLE_UNLOCK_RAD)) | (
        (angle < DOOR_RELOCK_RAD) & (handle < HANDLE_RELOCK_RAD) & (velocity < 0)
    )


def latch_params(params, locked, layout):
    out = params.clone()
    for key, value in (("actuator_kp", LATCH_KP), ("actuator_kv", LATCH_KV)):
        start = layout["params." + key][0] + 33
        out[:, start : start + 3] = locked.float() * value
    return out


def door_index(x, hinges):
    return (x[:, None] < hinges[None, :2] - 0.45).sum(-1)


def waypoint(q, hinges):
    """Continuous targets just beyond each portal, then past each crate."""
    x = q[:, 0]
    stage = torch.sigmoid((hinges[None, :] - x[:, None]) * 7)
    mid = torch.sigmoid((hinges[None, :2] - 1.42 - x[:, None]) * 7)
    gx = hinges[0] - 1.05 - 1.35 * (stage[:, :2] + mid).sum(-1) - 0.9 * stage[:, 2]
    gy = -0.78 + 0.18 * (stage.sum(-1) - mid.sum(-1))
    return torch.stack((gx, gy, torch.full_like(x, 0.76)), dim=-1)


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
