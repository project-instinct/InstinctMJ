"""Panda and ARX X5 parallel grippers mounted on the ACP G1 wrist yaw links."""

from pathlib import Path

import mujoco as mj

MAX_WIDTH = 0.08
_MESH_DIR = Path(__file__).resolve().parent / "resources/acp_g1/panda"
_WHITE = (0.90, 0.92, 0.93, 1)
_BLACK = (0.12, 0.14, 0.16, 1)


def _visual(frame, part, colors):
    for i, color in enumerate(colors):
        frame.add_geom(
            type=mj.mjtGeom.mjGEOM_MESH, meshname=f"panda_{part}_{i}", rgba=color,
            group=1, contype=0, conaffinity=0, density=0,
        )


def _couple(spec, side, max_width=MAX_WIDTH, force=35):
    # The sum of the two outward slide distances is the jaw opening in metres.
    joints = [f"{side}_finger_{i}_joint" for i in (1, 2)]
    tendon = spec.add_tendon(name=f"{side}_aperture")
    for name in joints:
        tendon.wrap_joint(name, 1.0)
    spec.add_equality(
        name=f"{side}_sync", type=mj.mjtEq.mjEQ_JOINT, name1=joints[0], name2=joints[1],
        data=[0, 1] + [0] * 10, solref=[0.005, 1],
    )
    actuator = spec.add_actuator(
        name=f"{side}_gripper", trntype=mj.mjtTrn.mjTRN_TENDON, target=tendon.name,
        ctrllimited=True, ctrlrange=[0, max_width], forcelimited=True, forcerange=[-force, force],
    )
    actuator.set_to_position(kp=1200, kv=12)


def add_grippers(spec: mj.MjSpec, width: float | None) -> None:
    """None selects motorized jaws. A constant gap keeps ACP joint and body indices intact."""
    if width is not None and not 0 <= width <= MAX_WIDTH:
        raise ValueError(f"gripper_width must be in [0, {MAX_WIDTH}] metres")
    for path in sorted(_MESH_DIR.glob("*.obj")):
        spec.add_mesh(name=f"panda_{path.stem}", file=str(path))
    for side in ("left", "right"):
        wrist = _remove_hand(spec, side)
        # Panda Z (reach) -> wrist X, Panda Y (closing axis) -> wrist Z.
        mount = dict(pos=[0.04, 0, 0], quat=[0.5, 0.5, 0.5, 0.5])
        if width is None:
            palm = wrist.add_body(name=f"{side}_panda", **mount)
        else:
            palm = wrist.add_frame(**mount)
        _visual(palm, "hand", [_WHITE, _BLACK, _BLACK, _WHITE, _WHITE])
        palm.add_site(name=f"{side}_grasp", pos=[0, 0, 0.103], size=[0.003, 0, 0], group=4)
        palm.add_geom(
            name=f"{side}_palm", type=mj.mjtGeom.mjGEOM_CAPSULE, group=3,
            fromto=[0, -0.075, 0.026, 0, 0.075, 0.026], size=[0.031, 0, 0],
            mass=0.73 if width is None else 0,
        )
        for i, sign in enumerate((1, -1), 1):
            name = f"{side}_finger_{i}"
            transform = dict(pos=[0, sign * (width or 0) / 2, 0.0584],
                             quat=[1, 0, 0, 0] if sign == 1 else [0, 0, 0, 1])
            if width is None:
                finger = palm.add_body(name=name, **transform)
                finger.add_joint(
                    name=f"{name}_joint", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0],
                    range=[0, MAX_WIDTH / 2], limited=True, armature=0.1, damping=1,
                )
            else:
                finger = palm.add_frame(**transform)
            _visual(finger, "finger", [_WHITE, _BLACK])
            finger.add_geom(
                name=f"{name}_shaft", type=mj.mjtGeom.mjGEOM_CAPSULE, group=3,
                fromto=[0, 0.016, 0.009, 0, 0.016, 0.034], size=[0.009, 0, 0],
                mass=0.015 if width is None else 0,
            )
            if width is None:
                finger.add_geom(
                    name=f"{name}_pad", type=mj.mjtGeom.mjGEOM_BOX, group=3,
                    pos=[0, 0.005, 0.044], size=[0.009, 0.005, 0.009],
                    density=0, friction=[1.5, 0.005, 0.0001], condim=4, priority=1,
                    solref=[0.005, 1], solimp=[0.97, 0.99, 0.001, 0.5, 2],
                )
                continue
            # Two rounded pads also work with ACP's sphere/capsule clearance estimator.
            for j, z in enumerate((0.041, 0.047)):
                finger.add_geom(
                    name=f"{name}_pad_{j}", type=mj.mjtGeom.mjGEOM_CAPSULE, group=3,
                    fromto=[-0.005, 0.005, z, 0.005, 0.005, z], size=[0.005, 0, 0],
                    density=0, friction=[1.5, 0.005, 0.0001], solref=[0.005, 1],
                )
        if width is None:
            _couple(spec, side)


def _remove_hand(spec, side):
    wrist = spec.body(f"{side}_wrist_yaw_link")
    for geom in list(wrist.geoms):
        if geom.meshname == f"{side}_sphere_hand" or geom.type == mj.mjtGeom.mjGEOM_SPHERE:
            spec.delete(geom)
    return wrist


# ARX_Model X5-2023 links 6, 7 and 8. Inertias are in the original mesh frames.
_ARX_INERTIAL = (
    dict(mass=.454239426, ipos=[.04172549, .00002365, .00014038],
         fullinertia=[.00038084, .00028683, .00050806, .00000018, -.00000421, .00000165]),
    dict(mass=.064798174, ipos=[-.00035522, -.00782704, -.00298832],
         fullinertia=[.00002362, .00003030, .00003182, .00000354, -.00000141, -.00000139]),
    dict(mass=.064798173, ipos=[-.00035522, .00782769, .00242006],
         fullinertia=[.00002396, .00003063, .00003182, -.00000354, .00000342, -.00000072]),
)


def add_arx_grippers(spec: mj.MjSpec, width: float | None) -> None:
    """Match the ARX interaction captures. Fixed jaws belong to the wrist for ACP contact sensing."""
    if width is not None and not 0 <= width <= .088:
        raise ValueError("ARX gripper_width must be in [0, 0.088] metres")
    for i in (6, 7, 8):
        path = _MESH_DIR.parent / "arx_x5" / f"link{i}.STL"
        spec.add_mesh(name=f"arx{i}", file=str(path))

    def part(parent, name, index, **mount):
        if width is None:
            frame = parent.add_body(name=name, **mount, **_ARX_INERTIAL[index])
        else:
            frame = parent.add_frame(**mount)
        frame.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"arx{index+6}", group=1,
                       rgba=[.27, .31, .36, 1] if index else [.78, .83, .89, 1],
                       contype=0, conaffinity=0, density=0)
        return frame

    box = dict(type=mj.mjtGeom.mjGEOM_BOX, group=3, density=0)
    for side in ("left", "right"):
        wrist = _remove_hand(spec, side)
        palm = part(wrist, f"{side}_arx", 0, pos=[.0415, 0, 0], quat=[.70710678, .70710678, 0, 0])
        palm.add_site(name=f"{side}_grasp", pos=[.135, 0, 0], size=[.003, 0, 0], group=4)
        palm.add_geom(**box, name=f"{side}_palm", pos=[.042, 0, 0], size=[.041, .086, .029])
        for i, sign in enumerate((1, -1), 1):
            name = f"{side}_finger_{i}"
            origin = .024896 if i == 1 else -.0249
            finger = part(palm, name, i, pos=[.08657, origin + sign * (width or 0) / 2, -.0002436])
            if width is None:
                finger.add_joint(name=f"{name}_joint", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, sign, 0],
                                 range=[0, .044], limited=True, armature=.03, damping=1)
            finger.add_geom(**box, name=f"{name}_shaft", pos=[.016, -.009 * sign, 0], size=[.016, .007, .015])
            finger.add_geom(**box, name=f"{name}_pad", pos=[.050, -.02089 * sign, 0], size=[.020, .004, .01],
                            condim=4, priority=1, friction=[1.5, .005, .0001],
                            solref=[.005, 1], solimp=[.97, .99, .001, .5, 2])
        if width is None:
            _couple(spec, side, max_width=.088, force=10)
