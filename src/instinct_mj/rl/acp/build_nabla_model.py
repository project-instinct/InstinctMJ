"""Build a NablaEngine-compatible ACP Unitree G1 MJCF + CUDA megakernel artifact.

Supports both the default 23-DOF ACP G1 (welded wrists, ``ACP_ARTICULATED_WRISTS=0``) and the 29-DOF
articulated-wrists variant (``ACP_ARTICULATED_WRISTS=1``). Uses ``get_acp_g1_spec(simplified_collision=True)``
so every collision geom is an analytic sphere/capsule (exact NablaEngine convex soft-contact gradients)
while preserving exact ACP masses, inertias (via parallel-axis merging of fixed descendants, including
welded wrist bodies), joint order, limits, armatures, damping, and PD servo gains.

Usage (two-step when InstinctMJ's venv has mujoco 3.11 and NablaEngine's build venv has mujoco>=3.17):
  1. ``.venv/bin/python -m instinct_mj.rl.acp.build_nabla_model --export-spec --out-dir /tmp/acp_nabla``
  2. ``.venv-nabla-build/bin/python -m instinct_mj.rl.acp.build_nabla_model --build --out-dir /tmp/acp_nabla --arch sm_86``
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def _body_inertia_mat(m: mujoco.MjModel, b: int) -> np.ndarray:
    R = _quat_to_mat(m.body_iquat[b])
    return R @ np.diag(m.body_inertia[b]) @ R.T


def _fmt(arr) -> str:
    return " ".join(f"{float(x):.10g}" for x in arr)


def export_acp_spec(
    out_dir: Path,
    articulated_wrists: bool = False,
    gripper_model: str = "panda",
    gripper_width: float | None = None,
) -> tuple[Path, Path]:
    """Export ACP's simplified-collision G1 MJCF + exact PD/joint/contact metadata into ``out_dir``."""
    import re

    from instinct_mj.assets.acp_g1 import write_acp_g1_mjcf
    from instinct_mj.rl.acp.planner import CONTACT_LINKS
    from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import (
        acp_g1_actuator_cfgs,
        acp_g1_wrist_actuator_cfgs,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    use_grippers = gripper_width is not None or gripper_model == "arx_x5"
    gw = gripper_width if gripper_width is not None else (0.034 if gripper_model == "arx_x5" else None)
    src_xml = Path(
        write_acp_g1_mjcf(
            simplified_collision=True,
            articulated_wrists=articulated_wrists,
            grippers=use_grippers,
            gripper_model=gripper_model,
            gripper_width=gw,
        )
    )
    m0 = mujoco.MjModel.from_xml_path(str(src_xml))

    act_cfgs = list(acp_g1_actuator_cfgs) + (list(acp_g1_wrist_actuator_cfgs) if articulated_wrists else [])

    def _pd_for(jname: str) -> dict:
        for cfg in act_cfgs:
            pats = (cfg.target_names_expr,) if isinstance(cfg.target_names_expr, str) else cfg.target_names_expr
            if any(re.fullmatch(p, jname) or re.match(p, jname) for p in pats):
                return {"kp": float(cfg.stiffness), "kd": float(cfg.damping), "eff": float(cfg.effort_limit)}
        raise KeyError(f"No ACP actuator cfg matched joint {jname!r}")

    joints = []
    for jid in range(m0.njnt):
        if m0.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        jname = m0.joint(jid).name
        dof = int(m0.jnt_dofadr[jid])
        pd = _pd_for(jname)
        joints.append(
            {
                "name": jname,
                "armature": float(m0.dof_armature[dof]),
                "damping": float(m0.dof_damping[dof]),
                "frictionloss": float(m0.dof_frictionloss[dof]),
                "limited": bool(m0.jnt_limited[jid]),
                "range": [float(m0.jnt_range[jid, 0]), float(m0.jnt_range[jid, 1])],
                **pd,
            }
        )

    tag = "29dof" if articulated_wrists else "23dof"
    if use_grippers:
        tag = f"{tag}_{gripper_model}"
    params_path = out_dir / f"acp_g1_{tag}_params.json"
    params_path.write_text(
        json.dumps(
            {
                "src_xml": str(src_xml),
                "articulated_wrists": bool(articulated_wrists),
                "gripper_model": gripper_model if use_grippers else "none",
                "gripper_width": gw,
                "tag": tag,
                "contact_links": list(CONTACT_LINKS),
                "joints": joints,
            },
            indent=2,
        )
    )
    print(f"Exported ACP G1 ({tag}) spec: {src_xml} -> {params_path} ({len(joints)} actuated joints)")
    return src_xml, params_path


def generate_nabla_mjcf(params_json: Path, out_xml: Path) -> tuple[Path, list[int], list[str]]:
    """Merge fixed descendants via parallel-axis theorem and write a NablaEngine-compatible MJCF.

    Returns ``(out_xml, foot_pair_ids, pair_source_bodies)`` where ``pair_source_bodies[pid]`` is the
    original (pre-merge) body name that owned collision geom ``pid``, so contact forces on merged fixed
    wrist/hand geoms still map back to ``left_wrist_yaw_link`` / ``right_wrist_yaw_link`` accurately.
    """
    params = json.loads(params_json.read_text())
    src_xml = Path(params["src_xml"])
    j_by_name = {x["name"].split("/")[-1]: x for x in params["joints"]}
    m0 = mujoco.MjModel.from_xml_path(str(src_xml))

    # For every moving body, absorb all fixed descendants (recursively) into its inertia AND transform
    # their collision geoms into the moving ancestor's local frame (preserving original body name for contact readout).
    merged = {}
    absorbed_geoms: dict[int, list[tuple[int, np.ndarray, np.ndarray, str]]] = {}
    for b in range(1, m0.nbody):
        if m0.body_jntnum[b] == 0:
            continue
        cluster = [(b, np.zeros(3), np.eye(3))]
        stack = [(b, np.zeros(3), np.eye(3))]
        while stack:
            cur, p_cur, R_cur = stack.pop()
            for c in range(1, m0.nbody):
                if m0.body_parentid[c] == cur and m0.body_jntnum[c] == 0:
                    p_c = p_cur + R_cur @ m0.body_pos[c]
                    R_c = R_cur @ _quat_to_mat(m0.body_quat[c])
                    cluster.append((c, p_c, R_c))
                    stack.append((c, p_c, R_c))
        tot_m = sum(float(m0.body_mass[c]) for c, _, _ in cluster)
        com = sum(float(m0.body_mass[c]) * (p_c + R_c @ m0.body_ipos[c]) for c, p_c, R_c in cluster) / max(tot_m, 1e-9)
        I = np.zeros((3, 3))
        for c, p_c, R_c in cluster:
            mc = float(m0.body_mass[c])
            if mc <= 0:
                continue
            Ic = R_c @ _body_inertia_mat(m0, c) @ R_c.T
            r = (p_c + R_c @ m0.body_ipos[c]) - com
            I += Ic + mc * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        I = 0.5 * (I + I.T)
        eigvals, eigvecs = np.linalg.eigh(I)
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 0] *= -1
        q_i = np.zeros(4)
        mujoco.mju_mat2Quat(q_i, eigvecs.flatten())
        merged[m0.body(b).name] = (tot_m, com, np.maximum(eigvals, 1e-9), q_i)

        geoms_b = []
        for c, p_c, R_c in cluster:
            orig_bname = m0.body(c).name
            for g in range(m0.ngeom):
                if m0.geom_bodyid[g] == c and (m0.geom_contype[g] != 0 or m0.geom_conaffinity[g] != 0):
                    gt = int(m0.geom_type[g])
                    if gt not in (
                        int(mujoco.mjtGeom.mjGEOM_SPHERE),
                        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                        int(mujoco.mjtGeom.mjGEOM_BOX),
                    ):
                        continue
                    gp = p_c + R_c @ m0.geom_pos[g]
                    gR = R_c @ _quat_to_mat(m0.geom_quat[g])
                    gq = np.zeros(4)
                    mujoco.mju_mat2Quat(gq, gR.flatten())
                    geoms_b.append((g, gp, gq, orig_bname))
        absorbed_geoms[b] = geoms_b

    root = ET.Element("mujoco", model="acp_g1_nabla")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(
        root,
        "option",
        timestep="0.005",
        iterations="10",
        ls_iterations="20",
        integrator="implicitfast",
        solver="Newton",
        cone="pyramidal",
    )
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 1", contype="0", conaffinity="0")

    moving = [b for b in range(1, m0.nbody) if m0.body_jntnum[b] > 0]
    b_to_el = {0: wb}
    col_geoms: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    foot_geom_names: set[str] = set()
    jnt_order: list[str] = []

    for b in moving:
        bname = m0.body(b).name
        p_id = int(m0.body_parentid[b])
        # Walk up if parent was fixed (not expected in G1 tree, but safe)
        p_pos = m0.body_pos[b].copy()
        p_R = _quat_to_mat(m0.body_quat[b])
        while p_id != 0 and p_id not in b_to_el:
            p_pos = m0.body_pos[p_id] + _quat_to_mat(m0.body_quat[p_id]) @ p_pos
            p_R = _quat_to_mat(m0.body_quat[p_id]) @ p_R
            p_id = int(m0.body_parentid[p_id])
        pq = np.zeros(4)
        mujoco.mju_mat2Quat(pq, p_R.flatten())
        el = ET.SubElement(b_to_el[p_id], "body", name=bname, pos=_fmt(p_pos), quat=_fmt(pq))
        b_to_el[b] = el

        tm, tcom, tdiag, tq = merged[bname]
        ET.SubElement(el, "inertial", pos=_fmt(tcom), quat=_fmt(tq), mass=f"{tm:.10g}", diaginertia=_fmt(tdiag))

        jid = int(m0.body_jntadr[b])
        jname = m0.joint(jid).name
        if m0.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            ET.SubElement(el, "freejoint", name=jname)
        else:
            ji = j_by_name[jname]
            jnt_order.append(jname)
            attrs = dict(
                name=jname,
                type="hinge",
                pos=_fmt(m0.jnt_pos[jid]),
                axis=_fmt(m0.jnt_axis[jid]),
                armature=f"{ji['armature']:.10g}",
                damping=f"{ji['damping']:.10g}",
                frictionloss=f"{ji['frictionloss']:.10g}",
                actuatorfrclimited="true",
                actuatorfrcrange=f"{-ji['eff']:.10g} {ji['eff']:.10g}",
            )
            if ji["limited"]:
                attrs["limited"] = "true"
                attrs["range"] = _fmt(ji["range"])
            ET.SubElement(el, "joint", **attrs)

        for k, (g, gp, gq, orig_bname) in enumerate(absorbed_geoms[b]):
            gt = int(m0.geom_type[g])
            tname = {
                int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
                int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
                int(mujoco.mjtGeom.mjGEOM_BOX): "box",
            }[gt]
            gname = f"{bname}_col_{k}"
            sz = m0.geom_size[g]
            sz_str = (
                f"{sz[0]:.10g}"
                if tname == "sphere"
                else (f"{sz[0]:.10g} {sz[1]:.10g}" if tname == "capsule" else _fmt(sz))
            )
            ET.SubElement(
                el,
                "geom",
                name=gname,
                type=tname,
                pos=_fmt(gp),
                quat=_fmt(gq),
                size=sz_str,
                contype="0",
                conaffinity="0",
            )
            col_geoms.append((gname, orig_bname, m0.geom_friction[g], m0.geom_solref[g], m0.geom_solimp[g]))
            if "ankle_roll" in orig_bname:
                foot_geom_names.add(gname)

    contact_el = ET.SubElement(root, "contact")
    # Pass all collision pairs as runtime-friction-controlled pairs so feet, knees, hands, pelvis all receive per-env DR friction.
    foot_pair_ids: list[int] = list(range(len(col_geoms)))
    pair_source_bodies: list[str] = []
    for pid, (gname, orig_bname, fric, solref, solimp) in enumerate(col_geoms):
        mu = float(fric[0])
        ET.SubElement(
            contact_el,
            "pair",
            name=f"pair_floor_{gname}",
            geom1="floor",
            geom2=gname,
            condim="3",
            friction=f"{mu:.10g} {mu:.10g} {float(fric[1]):.10g} {float(fric[2]):.10g} {float(fric[2]):.10g}",
            solref=_fmt(solref),
            solimp=_fmt(solimp),
        )
        pair_source_bodies.append(orig_bname)

    act_el = ET.SubElement(root, "actuator")
    for jname in jnt_order:
        ji = j_by_name[jname]
        kp, kd = ji["kp"], ji["kd"]
        ET.SubElement(
            act_el,
            "general",
            name=f"{jname}_pd",
            joint=jname,
            gaintype="fixed",
            gainprm=f"{kp:.10g}",
            biastype="affine",
            biasprm=f"0 {-kp:.10g} {-kd:.10g}",
        )

    ET.indent(root, space="  ")
    out_xml.write_text(ET.tostring(root, encoding="unicode"))
    print(f"Wrote {out_xml} (moving_bodies={len(moving)}, joints={len(jnt_order)}, col_geoms={len(col_geoms)}, foot_pairs={len(foot_pair_ids)})")
    return out_xml, foot_pair_ids, pair_source_bodies


def build_artifact(
    params_json: Path,
    out_dir: Path,
    arch: str = "sm_86",
    max_contacts: int = 64,
    max_rows: int = 320,
    cap_points: int = 5,
    with_dr: bool = True,
    contact_grad: bool = False,
    rebuild_meta: Path | None = None,
) -> Path:
    """Compile the NablaEngine CUDA megakernel artifact and save pair-to-body & DR metadata next to it."""
    from nablaengine import engines, torch_ffi
    from nablaengine.model import capability
    from nablaengine.params import PhysicsParams
    from nablaengine.terrain import TerrainConfig

    if rebuild_meta is not None:
        # The deployed 23-DOF directory has just an XML and a pair/body map.
        # Reuse that exact model, including the original fixed-body ownership.
        meta_path = rebuild_meta.resolve()
        previous = json.loads(meta_path.read_text())
        out_xml = meta_path.parent / previous["xml"]
        foot_pair_ids = previous["foot_pair_ids"]
        pair_source_bodies = previous["pair_source_bodies"]
        joint_names = previous["joint_names"]
        wrists = previous["articulated_wrists"]
    else:
        params = json.loads(params_json.read_text())
        wrists = bool(params.get("articulated_wrists", False))
        tag = params.get("tag") or ("29dof" if wrists else "23dof")
        out_xml = out_dir / f"acp_g1_{tag}_nabla.xml"
        _, foot_pair_ids, pair_source_bodies = generate_nabla_mjcf(params_json, out_xml)
        joint_names = [x["name"] for x in params["joints"]]
        meta_suffix = "_dr" if with_dr else ""
        meta_path = out_dir / f"acp_g1_{tag}{meta_suffix}_nabla_meta.json"

    m = mujoco.MjModel.from_xml_path(str(out_xml))
    engines.prefer_forest(m)
    rep = capability.check(m, foot_pairs=foot_pair_ids, com_body="torso_link", scope="forest")
    print(rep.table())
    print(rep.summary())
    assert rep.ok(), "NablaEngine capability check failed!"

    leg_bodies = tuple(
        m.body(b).name
        for b in range(1, m.nbody)
        if any(k in m.body(b).name for k in ("_hip_", "_knee_", "_ankle_"))
    )
    phys_params = (
        PhysicsParams(
            fields=("dof_armature", "torso_mass", "body_inertial", "actuator_kp", "actuator_kv"),
            inertial_bodies=leg_bodies,
            nu=int(m.nu),
        )
        if with_dr
        else None
    )

    has_box_robot_geom = any(int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX) for g in range(m.ngeom) if m.geom_bodyid[g] > 0)
    tcfg = TerrainConfig(
        geoms="body",
        floor=False,
        mode="analytic" if has_box_robot_geom else "native",
        cap_points=cap_points,
        maxcon=max_contacts,
    )
    art = torch_ffi.build(
        arch,
        model=m,
        foot_pairs=foot_pair_ids,
        set_current=False,
        terrain=tcfg,
        com_body="torso_link",
        params=phys_params,
        max_contacts=max_contacts,
        max_rows=max_rows,
        contact_forces="substeps",
        contact_surrogate=not contact_grad,
        contact_grad=bool(contact_grad),
    )
    art_path = Path(str(art))
    art_info = json.loads(art_path.read_text()) if art_path.is_file() else {}
    import nablaengine
    from nablaengine.terrain import TERRAIN_ABI

    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    leg_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in leg_bodies]
    meta_data = {
        "artifact": str(art_path),
        "xml": str(out_xml.resolve()),
        "nabla_version": getattr(nablaengine, "__version__", "unknown"),
        "terrain_abi": int(art_info.get("terrain_abi", TERRAIN_ABI)),
        "mujoco_version": str(mujoco.__version__),
        "arch": str(arch),
        "max_contacts": int(max_contacts),
        "max_rows": int(max_rows),
        "articulated_wrists": wrists,
        "with_dr": bool(with_dr),
        "contact_grad": bool(contact_grad),
        "contact_forces": "substeps",
        "contact_surrogate": not contact_grad,
        "timestep": float(m.opt.timestep),
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "joint_names": joint_names,
        "foot_pair_ids": foot_pair_ids,
        "pair_source_bodies": pair_source_bodies,
        "leg_bodies": list(leg_bodies),
        "nominal_armature": [float(x) for x in m.dof_armature],
        "nominal_torso_mass": float(m.body_mass[torso_id]),
        "nominal_leg_masses": [float(m.body_mass[b]) for b in leg_ids],
        "nominal_leg_inertias": [[float(v) for v in m.body_inertia[b]] for b in leg_ids],
        "nominal_kp": [float(x) for x in m.actuator_gainprm[:, 0]],
        "nominal_kv": [float(-x) for x in m.actuator_biasprm[:, 2]],
    }
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta_data, indent=2) + "\n")
    tmp.replace(meta_path)
    print(f"Built ACP NablaEngine artifact: {art_path}\nSaved metadata: {meta_path}")
    return art_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-spec", action="store_true", help="Export ACP G1 simplified MJCF + params JSON.")
    p.add_argument("--build", action="store_true", help="Build NablaEngine MJCF + CUDA artifact.")
    p.add_argument("--rebuild-meta", type=Path, help="Rebuild an existing metadata file using its XML and body map.")
    p.add_argument("--out-dir", type=Path, default=Path.home() / ".cache/instinct_mj/acp_nabla")
    p.add_argument("--articulated-wrists", action="store_true", default=os.environ.get("ACP_ARTICULATED_WRISTS") == "1")
    p.add_argument("--gripper-model", choices=("panda", "arx_x5"), default="panda")
    p.add_argument("--gripper-width", type=float, default=None)
    p.add_argument("--arch", default=os.environ.get("NABLA_ARCH", "sm_86"))
    p.add_argument("--max-contacts", type=int, default=64)
    p.add_argument("--max-rows", type=int, default=320)
    p.add_argument("--no-with-dr", action="store_true", help="Disable per-world PhysicsParams DR.")
    p.add_argument("--contact-grad", action=argparse.BooleanOptionalAction, default=False,
                   help="Opt in to contact VJPs instead of backward contact surrogates.")
    args = p.parse_args()
    tag = "29dof" if args.articulated_wrists else "23dof"
    if args.gripper_width is not None or args.gripper_model == "arx_x5":
        tag = f"{tag}_{args.gripper_model}"
    params_json = args.out_dir / f"acp_g1_{tag}_params.json"
    if args.export_spec:
        export_acp_spec(
            args.out_dir,
            articulated_wrists=args.articulated_wrists,
            gripper_model=args.gripper_model,
            gripper_width=args.gripper_width,
        )
    if args.build or args.rebuild_meta:
        build_artifact(
            params_json,
            args.out_dir,
            arch=args.arch,
            max_contacts=args.max_contacts,
            max_rows=args.max_rows,
            with_dr=not args.no_with_dr,
            contact_grad=args.contact_grad,
            rebuild_meta=args.rebuild_meta,
        )


if __name__ == "__main__":
    main()
