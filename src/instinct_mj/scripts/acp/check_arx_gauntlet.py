"""Check the gauntlet in separate processes (torch_ffi has one active model).

Run with --save-dense reference.pt, then --compare reference.pt.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from nablaengine import torch_ffi

from instinct_mj.rl.acp import arx_gauntlet_scene as scene
from instinct_mj.rl.acp.arx_dualcam_acp import DEPTH_MAX, DEPTH_MIN
from instinct_mj.rl.acp.arx_gauntlet_stage3 import Config, Trainer


def check_latches(tr):
    press = torch.eye(3, dtype=torch.bool, device="cuda")
    c = tr.course
    closed = c.has_handle.expand(3, -1)
    z = press.float() * 0
    unlocked = scene.latch_state(closed, z, press.float() * 0.53, z)
    assert torch.equal(unlocked, closed & ~press)
    assert torch.equal(scene.latch_state(unlocked, z + 0.4, z, z - 1), unlocked)
    assert torch.equal(scene.latch_state(unlocked, z, z, z - 1), closed)
    par = scene.latch_params(tr.state["params"][:3], unlocked, tr.layout)
    for key, k in (("kp", scene.LATCH_KP), ("kv", scene.LATCH_KV)):
        i = tr.layout["params.actuator_" + key][0] + 33
        assert torch.equal(
            par[:, i : i + len(scene.HANDLE_DOORS)],
            unlocked[:, scene.HANDLE_DOORS].float() * k,
        )
    # Deflect all three doors identically. The flat middle door and any
    # released latch must stay put while locked neighbours restore.
    q = tr.state["q"][:3].clone()
    q[:, 0] = 49.3
    q[:, c.angles] = 0.04
    q[:, c.handles] = press[:, scene.HANDLE_DOORS].float() * 0.53
    v = torch.zeros_like(tr.state["v"][:3])
    u = q.new_zeros(3, c.meta["nu"])
    _, w, _ = torch_ffi.step(
        q, v, v.clone(), u, q.new_ones(3), par, iterations=10, substeps=4, normal=2
    )
    speed = w[:, c.vel]
    print("hinge speeds after 4 substeps", speed.tolist())
    assert (speed[unlocked] < -0.05).all() and (speed[~unlocked].abs() < 0.02).all()
    print("independent press/hold/relock and per-world actuator gains verified")


def physics(tr):
    c, s = tr.course, tr.state
    q, v = s["q"].clone(), s["v"].clone()
    free = q[: tr.nfree]
    stage = scene.course_stage(free[:, 0], c.hinges)
    counts = stage.bincount(minlength=4)
    print("free starts", counts.tolist())
    assert (counts - q.new_tensor(c.cfg.stage_fractions) * tr.nfree).abs().max() <= 1
    assert torch.equal(s["locked"][: tr.nfree, 0], stage == 0)
    assert s["locked"][: tr.nfree, 2].all()
    assert (free[stage >= 1, c.angles[0]] == 1.5).all()
    assert (free[stage < 3, c.angles[1]] == 0).all()
    assert (free[stage == 3, c.angles[1]] == 1.5).all()
    assert scene.bridge_ready(free[stage >= 2, c.plank]).all()
    idx = scene.door_index(free[:, 0], c.hinges)
    token = c.object_goal(free, v[: tr.nfree], idx, c.commands(free, locked=s["locked"][: tr.nfree])[3], locked=s["locked"][: tr.nfree])
    has_h = c.has_handle[idx]
    assert torch.equal(token[:, 5] > 0, (stage != 1) & has_h)
    assert (token[stage == 1, 2] < 0).any()
    assert not s["passed"].any()
    assert torch.equal(s["locked"][: tr.nfree, 1], (stage < 3) & bool(scene.DOOR_HAS_HANDLE[1]))
    ref = s["frame"][tr.nfree :]
    assert (c.ds.frame_obj_kind[ref] == 1).any()
    assert (c.ds.frame_obj_kind[ref] == 2).any()
    print(
        "edge_grip in reference starts",
        int((c.ds.frame_obj_kind[ref] == 1).sum()),
        "/",
        len(ref),
    )
    assert (c.ds.frame_obj_kind[ref] == 3).any()
    locked = s["locked"].clone()
    for i in range(3):
        src = 0 if scene.DOOR_HAS_HANDLE[i] else 1
        pool = c.door_demo[c.ds.frame_obj_kind[c.door_demo] == 2 + src]
        f = pool[torch.linspace(0, len(pool) - 1, 180, device="cuda").long()]
        sl = slice(i * 180, (i + 1) * 180)
        q[sl] = c.ds.qpos[f]
        v[sl] = c.ds.qvel[f]
        q[sl, 0] += scene.DOORS[i] - scene.DOORS[src]
        q[sl, c.angles[0] :] = 0
        v[sl, c.vel[0] :] = 0
        q[sl, c.angles[i]] = c.ds.qpos[f, c.angles[src]]
        v[sl, c.vel[i]] = c.ds.qvel[f, c.vel[src]]
        if scene.DOOR_HAS_HANDLE[i]:
            h = scene.HANDLE_DOORS.index(i)
            q[sl, c.handles[h]] = c.ds.qpos[f, c.handles[0]]
            v[sl, c.handle_vel[h]] = c.ds.qvel[f, c.handle_vel[0]]
            locked[sl, i] = c.ds.locked[f]
    # Replay the recorded pickup, lift, seating on the two sills and traversal.
    frames = c.edge[torch.linspace(0, len(c.edge) - 1, 380, device="cuda").long()]
    q[540:920] = c.ds.qpos[frames]
    v[540:920] = c.ds.qvel[frames]
    edge = c.ds.qpos[c.edge]
    torch.testing.assert_close(edge[0, c.plank], c.rest, atol=0.001, rtol=0)
    assert not scene.bridge_ready(edge[:1, c.plank]).item()
    assert scene.bridge_ready(edge[-1:, c.plank]).item()
    assert not scene.missed_bridge(edge[:-1], edge[1:], edge[1:, c.plank]).any()
    assert scene.missed_bridge(edge[:1], edge[-1:], edge[:1, c.plank]).item()
    assert (c.fall_ratio(edge) <= 1).all()
    # Inspect the actual planner token during the recorded clockwise turn
    # and after seating, before the robot has landed on the far bank.
    edge_v = c.ds.qvel[c.edge]
    token = c.object_goal(
        edge, edge_v, scene.door_index(edge[:, 0], c.hinges), c.commands(edge)[3]
    )
    assert token[240, 3] < 0
    seated = scene.bridge_ready(edge[:, c.plank]) & (edge[:, 0] >= scene.GAP[0])
    assert seated.any()
    assert (token[seated, 3] == 0).all() and (token[seated, 4] == 1).all()
    assert (token[seated, 2] < 0).all()
    # Compare gravity on the rack, on the sills and inside the gap. The
    # sideways plank fits through the gap and must not hit a phantom floor.
    q[-3:] = c.stand
    v[-3:] = 0
    q[-3, c.plank] = c.rest
    q[-2, c.plank] = q.new_tensor([*scene.PLANK_TARGET, 1, 0, 0, 0])
    q[-1, c.plank] = c.rest
    q[-1, c.plank.start : c.plank.start + 3] = q.new_tensor([*scene.GAP[:2], 0.026])
    params = scene.latch_params(s["params"], c.latch(q, v, locked), tr.layout)
    u = torch.nn.functional.pad(
        c.helper.action_to_ctrl(s["prev"]), (0, c.meta["nu"] - 34)
    )
    inputs = (q.requires_grad_(), v.requires_grad_(), u.requires_grad_())
    p, w, _ = torch_ffi.step(
        q, v, s["warm"], u, s["friction"], params, iterations=10, substeps=4, normal=2
    )
    assert (p[540:920, c.plank] - q[540:920, c.plank]).abs().max() > 0.001
    fall = w[-3:, c.meta["bridge_vadr"] + 2].detach()
    print("plank vertical velocity (resting, seated, in gap)", fall.tolist())
    assert (fall[:2].abs() < 0.04).all() and fall[-1] < -0.18
    grads = torch.autograd.grad(
        (p, w), inputs, (torch.randn_like(p), torch.randn_like(w))
    )
    out = {
        k: x.detach().cpu()
        for k, x in zip(
            ("q", "v", "ctrl", "q1", "v1", "dq", "dv", "du"),
            (*inputs, p, w, *grads),
            strict=True,
        )
    }
    assert all(torch.isfinite(x).all() for x in out.values())
    return out


def check_bridge_reference(c, m, order):
    # Check the complete clip, including the final frames excluded at reset.
    d = mujoco.MjData(m)
    edge = c.ds.frame_obj_kind == 1
    rows = c.ds.qpos[edge].cpu().numpy()[:, order]
    body = [m.body(name).id for name in c.ds.contact_links]
    refs = c.ds.ref_body_pos[edge].cpu().numpy()
    axes = c.ds.ref_body_rot[edge].cpu().numpy()
    pos_err = rot_err = 0.0
    for row, ref, mat in zip(rows, refs, axes, strict=True):
        d.qpos[:] = row
        mujoco.mj_kinematics(m, d)
        pos_err = max(pos_err, np.max(np.abs(d.xpos[body] - ref)))
        rot_err = max(rot_err, np.max(np.abs(d.xmat[body].reshape(-1, 3, 3) - mat)))
    print(
        "edge_grip frames", len(rows), "FK position/rotation errors", pos_err, rot_err
    )
    assert pos_err < 1.0e-5 and rot_err < 1.0e-6
    # Let gravity settle each placement without hand contact.
    for row, rest in [(rows[0], "support"), (rows[-1], "sill")]:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = row
        d.qpos[:2] = [49, -0.5]
        mujoco.mj_step(m, d, nstep=100)
        plank = m.geom("plank").id
        supports = {
            m.geom(g).name
            for pair in d.contact.geom
            if plank in pair
            for g in pair
            if g != plank
        }
        print("settled contacts", sorted(supports))
        assert supports == {f"t2_{rest}_m1", f"t2_{rest}_p1"}


@torch.no_grad()
def check_scene(c):
    m = mujoco.MjModel.from_xml_string(scene.scene_xml(real=True))
    eng = mujoco.MjModel.from_xml_path(c.meta["xml"])
    order, _, _ = scene.model_order(eng, m)
    d = mujoco.MjData(m)
    check_bridge_reference(c, m, order)
    assert m.nv == 50 and m.ntree == 5 and m.nu == 35
    assert abs(m.body("bridge").mass[0] - 1.35) < 1.0e-6
    np.testing.assert_allclose(m.geom("plank").size, [0.27, 0.16, 0.026])
    assert not any("crate" in m.geom(i).name for i in range(m.ngeom))
    for typ, name in [
        (mujoco.mjtObj.mjOBJ_BODY, "block"),
        (mujoco.mjtObj.mjOBJ_BODY, "handle_2"),
        (mujoco.mjtObj.mjOBJ_ACTUATOR, "door_latch_2"),
        (mujoco.mjtObj.mjOBJ_JOINT, "handle_axis_2"),
    ]:
        assert mujoco.mj_name2id(m, typ, name) == -1
    for suffix in scene.SUFFIX:
        assert abs(m.body("door" + suffix).mass[0] - 18) < 1.0e-5
        if suffix != "_2":
            assert m.joint("handle_axis" + suffix).stiffness[0] > 0
    # Setting only a pure yaw quaternion would lift one foot and push
    # the other underground because the standing reference has trunk tilt.
    poses = c.standing_pose(c.stand.new_tensor([np.pi - 0.18, np.pi, np.pi + 0.18]))
    for row in poses.cpu().numpy():
        d.qpos[:] = row[order]
        mujoco.mj_forward(m, d)
        for side in ("left", "right"):
            gap = mujoco.mj_geomDistance(
                m,
                d,
                m.geom(side + "_foot4_collision").id,
                m.geom("approach").id,
                0.1,
                None,
            )
            assert abs(gap) < 0.001, gap
    q = poses[1].cpu().numpy()[order]

    def contact(name, x, y):
        d.qpos[:] = q
        d.qpos[0:2] = x, y
        mujoco.mj_forward(m, d)
        gid = m.geom(name).id
        assert any(
            gid in pair.geom
            and any(
                m.body_rootid[m.geom_bodyid[i]] == m.body("pelvis").id
                for i in pair.geom
            )
            for pair in d.contact
        ), name

    for x, suffix in zip(scene.DOORS, scene.SUFFIX, strict=True):
        contact("left" + suffix, x, -1.35)
        contact("right" + suffix, x, 0.34)
        contact("near_wall", x + 0.7, -1.68)
        contact("far_wall", x + 0.7, 0.69)
    print("12 physical robot/jamb and robot/wall probes passed")
    names = [b[0] for b in scene.BOXES] + ["plank"] + ["leaf" + s for s in scene.SUFFIX]
    names += [
        g + scene.SUFFIX[i]
        for g in ("stem", "lever_front", "lever_back")
        for i in scene.HANDLE_DOORS
    ]
    m.geom_group[:] = 5
    for name in names:
        m.geom_group[m.geom(name).id] = 0
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    gid = np.zeros(1, dtype=np.int32)

    def ray(p, vec):
        dist = mujoco.mj_ray(
            m,
            d,
            np.ascontiguousarray(p, dtype=float),
            np.ascontiguousarray(vec, dtype=float),
            group,
            1,
            -1,
            gid,
        )
        return DEPTH_MAX if dist < 0 else dist

    states = c.stand.repeat(6, 1)
    states[:, 0] = c.hinges.repeat(2) + 0.93
    states[:, 1] = -0.68
    states[:, 3:7] = states.new_tensor([0.0, 0.0, 0.0, 1.0])
    states[:, c.angles] = 0
    states[3:, c.angles] = states.new_tensor([0.27, 0.57, 0.85])
    states[3:, c.handles] = 0.36
    states = torch.cat((states, c.ds.qpos[c.edge[[0, 90, 208, 310, 440, 510, 600]]]))
    extra = c.standing_pose(states.new_tensor([np.pi]))
    extra[0, :2] = states.new_tensor([scene.GAP[0] + 0.67, scene.GAP[1]])
    states = torch.cat((states, extra))
    cam = c.cam
    _, _, pt, rt, slots = cam._torso_and_objs(states)
    down, _, front, _ = cam.render_both(states)
    errors = []
    seen = set()
    for b in range(len(states)):
        d.qpos[:] = states[b].cpu().numpy()[order]
        mujoco.mj_forward(m, d)
        origins, dirs, expected = [], [], []
        for name in names:
            g = m.geom(name).id
            center = d.geom_xpos[g].copy()
            axis = np.array([0.0, 0.0, 1.0])
            dist = m.geom_size[g, 2] + 0.075
            if name.startswith("leaf"):
                axis = d.geom_xmat[g].reshape(3, 3)[:, 0]
                dist = 0.09
            if name.startswith("stem"):
                center += d.geom_xmat[g].reshape(3, 3)[:, 2] * 0.064
            if name.endswith("wall"):
                axis = (
                    np.array([0.0, 1.0, 0.0])
                    if "near" in name or "far" in name
                    else np.array([1.0, 0.0, 0.0])
                )
                dist = 0.2
            if name == "t2_bottom":
                center[1] += 0.55
            if name == "plank":
                axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
            if name.startswith("t2_support"):
                axis = np.array([1.0, 0.0, 0.0])
                dist = 0.17
            if name.startswith("t2_sill"):
                axis = (
                    np.array([1.0, 0.0, 0.0])
                    if name.endswith("p1")
                    else np.array([-1.0, 0.0, 0.0])
                )
                dist = 0.08
            if name.startswith("t2_bank"):
                center[1] += 0.32
            if name.startswith(("left", "right")):
                axis = np.array([1.0, 0.0, 0.0])
                dist = 0.18
            origins.append(center + axis * dist)
            dirs.append(-axis)
            expected.append(ray(origins[-1], dirs[-1]))
            assert gid[0] == g, (name, m.geom(gid[0]).name)
        got, _ = cam.sr.cast(
            states.new_zeros(1, 3),
            torch.eye(3, device="cuda"),
            states.new_tensor(np.array(origins)),
            states.new_tensor(np.array(dirs)),
            DEPTH_MAX,
            objects=slots[b : b + 1],
        )
        err = np.abs(got[0].cpu().numpy() - expected)
        assert max(err) < 1.0e-4, (names[np.argmax(err)], max(err))
        torso = d.body("torso_link")
        R = torso.xmat.reshape(3, 3)
        np.testing.assert_allclose(pt[b].cpu().numpy(), torso.xpos, rtol=0, atol=1e-5)
        np.testing.assert_allclose(rt[b].cpu().numpy(), R, rtol=0, atol=1e-5)
        for which, img in (("down", down), ("fwd", front)):
            pos = torso.xpos + R @ getattr(cam, which + "_off_torso").cpu().numpy()
            vecs = getattr(cam, which + "_dirs").cpu().numpy() @ R.T
            ref = []
            for vec in vecs:
                distance = ray(pos, vec)
                if distance < DEPTH_MAX and gid[0] >= 0:
                    seen.add(m.geom(gid[0]).name)
                ref.append(distance)
            errors.extend(
                np.abs(
                    img[b].flatten().cpu().numpy() * DEPTH_MAX
                    - np.clip(ref, DEPTH_MIN, DEPTH_MAX)
                )
            )
    print(
        "SceneRays",
        len(names) * len(states),
        "targeted rays;",
        len(errors),
        "depth pixels. Mean/max error (m)",
        np.mean(errors),
        max(errors),
        "hits",
        sorted(seen),
    )
    assert {
        "leaf",
        "leaf_2",
        "leaf_3",
        "lever_front",
        "lever_front_3",
        "plank",
        "t2_bottom",
        "t2_sill_m1",
        "t2_sill_p1",
    } <= seen
    assert np.isfinite(errors).all() and max(errors) < 1.0e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--save-dense", type=Path)
    opt.add_argument("--compare", type=Path)
    parser.add_argument("--load-stage2", default=Config.load_stage2)
    args = parser.parse_args()
    torch.manual_seed(123)
    tr = Trainer(
        Config(
            load_stage2=args.load_stage2,
            use_compile=False,
            use_cuda_graph=False,
            islands=args.compare is not None,
        )
    )
    check_latches(tr)
    result = physics(tr)
    if args.save_dense:
        torch.save(result, args.save_dense)
        return
    dense = torch.load(args.compare, weights_only=True)
    print(
        "islands vs dense max absolute error",
        {k: (result[k] - x).abs().max().item() for k, x in dense.items()},
    )
    for k, x in dense.items():
        torch.testing.assert_close(result[k], x, rtol=0, atol=0)
    check_scene(tr.course)


if __name__ == "__main__":
    main()
