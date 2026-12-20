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
    closed = torch.ones_like(press)
    z = press.float() * 0
    unlocked = scene.latch_state(closed, z, press.float() * 0.53, z)
    assert torch.equal(unlocked, ~press)
    assert torch.equal(scene.latch_state(unlocked, z + 0.4, z, z - 1), unlocked)
    assert torch.equal(scene.latch_state(unlocked, z, z, z - 1), closed)
    par = scene.latch_params(tr.state["params"][:3], unlocked, tr.layout)
    for key, k in (("kp", scene.LATCH_KP), ("kv", scene.LATCH_KV)):
        i = tr.layout["params.actuator_" + key][0] + 33
        assert torch.equal(par[:, i : i + 3], unlocked.float() * k)
    # Deflect all three doors identically. The unlocked hinge in each row
    # must stay put, while both locked neighbours get a restoring torque.
    c = tr.course
    q = tr.state["q"][:3].clone()
    q[:, 0] = 49.3
    q[:, c.angles] = 0.04
    q[:, c.handles] = press.float() * 0.53
    v = torch.zeros_like(tr.state["v"][:3])
    u = q.new_zeros(3, c.meta["nu"])
    _, w, _ = torch_ffi.step(
        q, v, v.clone(), u, q.new_ones(3), par, iterations=10, substeps=4, normal=2
    )
    speed = w[:, c.vel]
    print("hinge speeds after 4 substeps", speed.tolist())
    assert (speed[unlocked] < -0.05).all() and (speed[press].abs() < 0.02).all()
    print("independent press/hold/relock and per-world actuator gains verified")


def physics(tr):
    c, s = tr.course, tr.state
    q, v = s["q"].clone(), s["v"].clone()
    # Replay identical door interactions translated to each of the three portals.
    f = c.demo[torch.linspace(0, len(c.demo) - 1, 200, device="cuda").long()]
    locked = s["locked"].clone()
    for i in range(3):
        sl = slice(i * 200, (i + 1) * 200)
        q[sl, : c.meta["block_qadr"]] = c.ds.qpos[f, : c.meta["block_qadr"]]
        v[sl, : c.meta["block_vadr"]] = c.ds.qvel[f, : c.meta["block_vadr"]]
        q[sl, 0] -= 2.7 * i
        q[sl, c.angles[i]] = c.ds.qpos[f, c.angles[0]]
        q[sl, c.handles[i]] = c.ds.qpos[f, c.handles[0]]
        v[sl, c.vel[i]] = c.ds.qvel[f, c.vel[0]]
        v[sl, c.vel[i] + 1] = c.ds.qvel[f, c.vel[0] + 1]
        locked[sl, i] = c.ds.locked[f]
        for j, a in enumerate(c.cam.boxes):
            q[sl, a : a + 3] = c.park[j]
    # Position a set of crates within pushing range.
    for i, a in enumerate(c.cam.boxes):
        sl = slice(600 + 50 * i, 650 + 50 * i)
        q[sl] = c.stand
        q[sl, :3] = q.new_tensor([49.15, -0.6, 0.77])
        q[sl, 3:7] = q.new_tensor([0, 0, 0, 1])
        v[sl] = 0
        v[sl, 0] = -1.5
        for j, adr in enumerate(c.cam.boxes):
            q[sl, adr : adr + 3] = c.park[j]
            q[sl, adr + 3 : adr + 7] = q.new_tensor([1, 0, 0, 0])
        q[sl, a : a + 2] = q[sl, :2]
        q[sl, a] -= torch.linspace(0.248, 0.27, 50, device=q.device)
    params = scene.latch_params(s["params"], c.latch(q, v, locked), tr.layout)
    u = torch.nn.functional.pad(c.helper.action_to_ctrl(s["prev"]), (0, 2))
    inputs = (q.requires_grad_(), v.requires_grad_(), u.requires_grad_())
    p, w, _ = torch_ffi.step(
        q, v, s["warm"], u, s["friction"], params, iterations=10, substeps=4, normal=2
    )
    for i, a in enumerate(c.cam.boxes):
        sl = slice(600 + 50 * i, 650 + 50 * i)
        displacement = q[sl, a] - p[sl, a]
        print("crate", i + 1, "max push (m)", displacement.detach().max().item())
        assert (displacement > 1.0e-4).any()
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


@torch.no_grad()
def check_scene(c):
    m = mujoco.MjModel.from_xml_string(scene.scene_xml(real=True))
    eng = mujoco.MjModel.from_xml_path(c.meta["xml"])
    order, _, _ = scene.model_order(eng, m)
    d = mujoco.MjData(m)
    assert m.nv == 57 and m.ntree == 6
    for suffix in scene.SUFFIX:
        assert abs(m.body("door" + suffix).mass[0] - 18) < 1.0e-5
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
                m.geom("ground").id,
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
    names = [b[0] for b in scene.BOXES] + ["block_crate", "bridge_crate"]
    names += [
        g + s
        for g in ("leaf", "stem", "lever_front", "lever_back")
        for s in scene.SUFFIX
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
    for i, a in enumerate(c.cam.boxes):
        states[:, a : a + 7] = states.new_tensor(
            [scene.DOORS[i] - 1.45, -0.57, 0.23, 1.0, 0.0, 0.0, 0.0]
        )
        states[3:, a + 1] += 0.22
        states[3:, a + 3 : a + 7] = states.new_tensor([np.cos(0.2), 0, 0, np.sin(0.2)])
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
            if name == "ground":
                center[:2] = [49, -0.4]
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
        for which, img in (("down", down), ("fwd", front)):
            pos = (pt[b] + rt[b] @ getattr(cam, which + "_off_torso")).cpu().numpy()
            vecs = (getattr(cam, which + "_dirs") @ rt[b].T).cpu().numpy()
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
    assert np.isfinite(errors).all() and max(errors) < 1.0e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--save-dense", type=Path)
    opt.add_argument("--compare", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    tr = Trainer(
        Config(
            use_compile=False, use_cuda_graph=False, islands=args.compare is not None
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
        torch.testing.assert_close(result[k], x, rtol=1.0e-5, atol=1.0e-5)
    check_scene(tr.course)


if __name__ == "__main__":
    main()
