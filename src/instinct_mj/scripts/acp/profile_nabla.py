"""Short Stage 1/2 physics benchmark. No checkpoint, logging or training loop.

    python -m instinct_mj.scripts.acp.profile_nabla --dataset DIR --artifact META.json [--verify]

--breakdown adds per-component timers inside the graph.
Use --no-compile to measure without torch.compile, --eager to disable policy graph replay.
The optional checks exercise the default noisy, delayed, 23-DOF PODS configuration.
"""

import argparse
import copy
import dataclasses
import os
import random
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp import nabla_runner, sdf_contact
from instinct_mj.rl.acp.mdp import XI_BIAS, XI_LAG
from instinct_mj.rl.supermimic.mdp import unflatten_state
from instinct_mj.tasks.registry import (
    load_env_cfg,
    load_env_cls,
    load_instinct_rl_cfg,
    load_runner_cls,
)

TASK = "Instinct-ACP-Stage2-Nabla-G1-v1"


def verify_critic(r):
    """Compare one optimized fit minibatch with the original weighted objective."""
    data = r._captured_bptt.outputs
    x = data["X"][:-1].flatten(0, 1)
    size = len(x) // r.cfg["critic_minibatches"]
    idx = torch.randperm(len(x), device=r.device)[:size]
    y, w = data["targets"].flatten()[idx], data["weights"].flatten()[idx]
    params = tuple(r.critic.parameters())
    reference = (w * (r.critic(x[idx]) - y).square()).sum() / w.sum().clamp_min(1.0)
    result = r._critic_loss(r.critic, x.index_select(0, idx), y, w, w.sum())
    torch.testing.assert_close(result, reference)
    expected = torch.autograd.grad(reference, params)
    actual = torch.autograd.grad(result, params)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
    print(
        "Critic gradient max error",
        max((a - b).abs().max().item() for a, b in zip(actual, expected, strict=True)),
    )


def verify_fk(r, state):
    """Check the full tracked-body transform, including welded hands, and its VJP."""
    q, v = r.nabla.state_to_mj(state)
    inputs = tuple(t.detach().requires_grad_() for t in r.nabla.mj_to_state(q, v))
    eager = r.kin.forward_all(*inputs)
    compiled = r.nabla.fk_all(inputs)
    cot = tuple(torch.randn_like(t) for t in eager)
    for label, reference, result in (
        ("FK", eager, compiled),
        (
            "FK VJP",
            torch.autograd.grad(eager, inputs, cot),
            torch.autograd.grad(compiled, inputs, cot),
        ),
    ):
        worst = max(
            float((u - w).detach().abs().max())
            for u, w in zip(reference, result, strict=True)
        )
        print(f"{label} max error {worst:.6g}")
        torch.testing.assert_close(reference, result, atol=5e-5, rtol=2e-5)


def verify_critic_epoch(r):
    """Exercise replay including a zero-weight batch and a nonfinite gradient."""
    from instinct_mj.rl.acp.optim import MuonAdam

    graph = r._captured_critic
    assert graph.graph is not None
    critic = copy.deepcopy(r.critic)
    opt = MuonAdam([critic], r.opt_v.lr)
    opt.load_state_dict(copy.deepcopy(r.opt_v.state_dict()))
    batch = {k: t.clone() for k, t in graph.inputs.items()}
    x, y, w, masses = (batch[k] for k in ("x", "y", "w", "masses"))
    n = len(masses)
    for case in ("normal", "nonfinite", "empty"):
        if case == "nonfinite":
            y.chunk(n)[0].fill_(torch.nan)
        if case == "empty":
            w.chunk(n)[0].zero_()
            masses[0].zero_()
        expected = r._fit_minibatches(critic, opt, x, y, w, masses, len(x) // n, False)
        actual = r._fit_minibatches(
            r.critic, r.opt_v, x, y, w, masses, len(x) // n, False
        )
        torch.testing.assert_close(actual, expected, equal_nan=True)
        for a, b in zip(r.critic.parameters(), critic.parameters(), strict=True):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(r.opt_v.state[a], opt.state[b])
    print("Critic epoch matches eager parameters, moments and counters")


class Breakdown:
    """CUDA event intervals. Nested totals include their children.

    External events become nodes in the rollout graph. Only install these
    hooks for timing runs because the events add a small replay overhead.
    """

    def __init__(self, runner):
        self.hooks = ExitStack()
        self.captured = []
        self.live = []
        self.rows = []

        self._time(sdf_contact, "_seg_min", replay=True, label="sdf_forward")
        self._time(
            sdf_contact._SegMinSdf, "backward", replay=True, label="sdf_backward"
        )
        for obj, names in (
            (runner.nabla.torch_ffi, ("_forward_impl", "_backward_impl", "raycast")),
            (
                runner.nabla,
                (
                    "state_to_mj",
                    "mj_to_state",
                    "fk_all",
                    "_world_fz_per_link",
                    "step_mj",
                ),
            ),
            (
                runner,
                ("_imagine", "_actor_vjp", "reward_term", "critic_input", "observe"),
            ),
        ):
            for name in names:
                self._time(obj, name, replay=True)
        for obj, names in (
            (runner.env, ("reset_envs",)),
            (
                runner,
                ("sample_valid_starts", "_run_bptt", "_fit_value", "_policy_step"),
            ),
            (nabla_runner, ("pods_compute_targets",)),
        ):
            for name in names:
                self._time(obj, name, replay=False)
        self._time(runner.env, "step", replay=False, label="env_step")
        if runner.reset_bins is not None:
            self._time(runner.reset_bins, "record", replay=False, label="bins_record")
        from instinct_mj.envs.mdp.events import motion_reference

        for obj, names in (
            (runner.reader, ("contact", "goal")),
            (runner.buffer, ("add",)),
            (runner.unwrapped, ("_reset_idx",)),
            (runner.unwrapped.sim, ("step", "sense")),
            (runner.unwrapped.scene, ("reset",)),
            (runner.unwrapped.observation_manager, ("compute",)),
            (
                motion_reference,
                ("_reset_batched_rejection", "_reject_penetrating_noise"),
            ),
        ):
            for name in names:
                self._time(
                    obj, name, replay=False, label=f"{type(obj).__name__}.{name}"
                )
        self._time(runner.opt_pods, "step", replay=False, label="pods_optimizer")

    def _time(self, obj, name, *, replay, label=None):
        fn = getattr(obj, name)

        @wraps(fn)
        def timed(*args, **kwargs):
            if replay and not torch.cuda.is_current_stream_capturing():
                return fn(*args, **kwargs)
            start, stop = (
                torch.cuda.Event(enable_timing=True, external=replay) for _ in range(2)
            )
            events = self.captured if replay else self.live
            events.append((label or name, start, stop))
            start.record()
            result = fn(*args, **kwargs)
            stop.record()
            return result

        # Preserve the Warp graph break even during warmup. Tracing the
        # timing wrapper can otherwise trigger a recompile during capture.
        wrapper = torch.compiler.disable(timed) if name == "_seg_min" else timed
        self.hooks.enter_context(patch.object(obj, name, wrapper))

    def finish_iteration(self, measured):
        if measured:
            row = defaultdict(float)
            by_name = {}
            for name, start, stop in self.captured + self.live:
                row[name] += start.elapsed_time(stop)
                by_name[name] = (start, stop)
            row["pods_including_targets"] = by_name["_run_bptt"][1].elapsed_time(
                by_name["_fit_value"][0]
            )
            self.rows.append(row)
        self.live.clear()

    def report(self):
        print("Captured calls", dict(Counter(k for k, *_ in self.captured)))
        print("Mean CUDA event times in ms (inclusive)")
        for name in sorted(set().union(*self.rows)):
            print(f"  {name:28} {np.mean([row[name] for row in self.rows]):8.3f}")


def verify_reset(r):
    """Compare the private rejection probe to a full-world collision pass."""
    import warp as wp

    from instinct_mj.envs.mdp.events.motion_reference import terrain_penetration_depth

    env = r.unwrapped
    for probe in getattr(env, "_reset_rejection_probes", {}).values():
        assert probe is not None, "Expected shared collision geometry on this dataset"
        q = wp.to_torch(env.sim.wp_data.qpos)
        depth, overflow = probe.depth(q[:, probe.free_q], q[:, probe.joint_q])
        reference = terrain_penetration_depth(env)
        print(
            "Reset probe calls",
            probe.num_calls,
            "overflows",
            probe.num_overflow_calls,
            "penetrating worlds",
            (reference > 0).sum().item(),
            "max depth error",
            (depth - reference).abs().max().item(),
        )
        assert not overflow
        torch.testing.assert_close(depth, reference, atol=1e-6, rtol=0)


def verify_terrain_sdf(r, state):
    """Compare pruned label and torso distances and pose VJPs with all grid candidates."""
    import warp as wp

    fk = r.kin.forward_all(*state)

    def evaluate(sdf, p, R):
        d = sdf.distance(p, R)
        return d.detach(), *torch.autograd.grad(d.sum(), (p, R))

    links = r.mdp.contact_ste.sdf
    for sdf, ids in (
        (r.mdp.violation_sdf, r.mdp.violation_ids),
        (links, slice(len(links.bounds))),
    ):
        if sdf.grid._local_bounds is None:
            continue
        p, R = (v[:, ids].detach().requires_grad_() for v in fk[:2])
        actual = evaluate(sdf, p, R)
        # Force every bound to be negative enough to visit every candidate.
        # Use the same kernel to isolate pruning from differences in FP32
        # contraction between the segment and pair kernels near sharp edges.
        center, half = sdf.grid._local_bounds
        wide = wp.from_torch(torch.full_like(wp.to_torch(half), 1e6), dtype=wp.vec3)
        with patch.object(sdf.grid, "_local_bounds", (center, wide)):
            exhaustive = evaluate(sdf, p, R)
        for a, b in zip(actual, exhaustive, strict=True):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        # Also cross-check the clearance with the independent pairwise reduction.
        with patch.object(sdf.grid, "_local_bounds", None), torch.no_grad():
            pairwise = sdf.distance(p, R)
        torch.testing.assert_close(actual[0], pairwise, atol=1e-6, rtol=0)
        error = (actual[0] - pairwise).abs().max().item()
        print(
            f"Terrain SDF and VJPs exact vs unpruned in {len(p)} worlds, {p.shape[1]} links, pairwise max {error:.4g} m"
        )


def verify_bridge(r, s):
    state = unflatten_state(s["s"])
    verify_terrain_sdf(r, state)
    p, R = state[:2]
    n, scanner = r.nabla, r.scanner
    with torch.no_grad():
        native = r.mdp.scan(p, R)
        ffi, scanner._nabla = scanner._nabla, None
        try:
            warp = r.mdp.scan(p, R)
        finally:
            scanner._nabla = ffi
    err = (warp - native).abs()
    print(f"{err.numel()} rays, max {err.max():.6g} m, mean {err.mean():.6g} m")
    torch.testing.assert_close(warp, native, atol=1e-3, rtol=0)

    xi = r.xi_of(s["env"], s["xi_dyn"])
    lag = xi[:, XI_LAG].flatten()
    print(
        "Lag counts",
        lag.long().bincount().tolist(),
        "encoder bias std",
        xi[:, XI_BIAS].std().item(),
    )
    assert n.substep_lag and lag.max() == n.substeps and xi[:, XI_BIAS].std() > 0
    q, v = n.state_to_mj(state)
    v.requires_grad_()
    prev = s["a_prev"]
    a = (prev + 0.1).requires_grad_()
    no_delay = xi.clone()
    no_delay[:, XI_LAG] = 0

    def transition(ctx):
        out = n.step_mj(q, v, a, prev, ctx)
        grad, gv = torch.autograd.grad(out[1].sum(), (a, v))
        assert torch.isfinite(grad).all() and torch.isfinite(gv).all()
        assert not out[4].requires_grad
        return out[0].detach(), out[1].detach(), out[4].detach(), grad, gv

    split, delayed = transition(no_delay), transition(xi)
    assert not torch.equal(split[1], delayed[1])
    assert (delayed[3][lag == n.substeps] == 0).all()
    n.substep_lag = n.split_steps = False
    try:
        fused = transition(no_delay)
        for a1, a2 in zip(fused, split, strict=True):
            torch.testing.assert_close(a1, a2, atol=2e-5, rtol=2e-5)
        ct = n.torch_ffi.last_contacts(r.device)
        assert ct["pair"].shape[:2] == (len(q), n.substeps)
        # Independent reference, with the signed sum taken before abs/max.
        pair = ct["pair"].long()
        slot = n._pair_to_slot[pair.clamp_min(0)]
        fz = torch.where(ct["valid"], ct["force"][..., 2], 0.0)
        peaks = torch.stack(
            [
                (fz * (slot == k)).sum(-1).abs().amax(1)
                for k in range(fused[2].shape[1])
            ],
            -1,
        )
        assert torch.equal(peaks > n.contact_threshold, fused[2] > 0)
        print(
            "Contact table",
            tuple(pair.shape),
            "positive flags",
            (fused[2] > 0).sum().item(),
            "max gradient difference",
            (fused[3] - split[3]).abs().max().item(),
        )
        n.nabla_grad_decay = 0.97
        decayed = transition(no_delay)
        torch.testing.assert_close(decayed[3], fused[3])
        torch.testing.assert_close(decayed[4], 0.97 * fused[4])
        n.nabla_cone_mu, n.nabla_impulse_clip = 0.1, 0.02
        relaxed = transition(no_delay)
        assert all(
            torch.equal(u, w) for u, w in zip(fused[:3], relaxed[:3], strict=True)
        )
        assert not torch.equal(fused[3], relaxed[3])
    finally:
        n.nabla_cone_mu, n.nabla_impulse_clip, n.nabla_grad_decay = 0.0, None, 1.0
        n.substep_lag = n.split_steps = True


def verify_contact_direction(device):
    """Check all nine links against a primitive floor and the vertical face of a convex hull."""
    import mujoco

    from instinct_mj.rl.acp.nabla_physics import ContactLabelSTE

    wall = '<mesh name="wall" vertex="0 -2 -2  0 2 -2  0 2 2  0 -2 2  -1 0 0"/>'
    for axis, asset, geom in (
        (2, "", '<geom type="box" pos="0 0 -0.1" size="2 2 0.1"/>'),
        (0, wall, '<geom type="mesh" mesh="wall"/>'),
    ):
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><asset>{asset}</asset><worldbody><body name="terrain">{geom}</body></worldbody></mujoco>'
        )
        ste = ContactLabelSTE(model, device, d0=0.008, tau=0.008)
        sdf = ste.sdf
        # Put the closest surface of each link at the sigmoid midpoint.
        support = torch.minimum(sdf.seg_a[:, axis], sdf.seg_b[:, axis]) - sdf.radii
        p = torch.zeros(2, len(sdf.bounds), 3, device=device)
        p[..., axis] = ste.d0 - torch.stack([support[a:b].min() for a, b in sdf.bounds])
        R = torch.eye(3, device=device).expand(*p.shape[:2], 3, 3)
        sign = torch.tensor([[1.0], [-1.0]], device=device)
        measured = torch.sigmoid(-10 * sign).expand_as(p[..., axis])
        p.requires_grad_()
        value = ste(measured, p, R)
        assert torch.equal(value, measured)
        grad = torch.autograd.grad((value * sign).sum(), p)[0][..., axis]
        assert (grad * sign < 0).all()
        # The surrogate is smooth. The binary forward pass itself has no such FD.
        with torch.no_grad():
            eps = 0.0002
            step = torch.zeros_like(p)
            step[..., axis] = eps
            fd = (
                sign
                * (ste.probability(p + step, R) - ste.probability(p - step, R))
                / (2 * eps)
            )
        torch.testing.assert_close(grad, fd, rtol=0.002, atol=1e-4)
        torch.testing.assert_close(
            grad * sign, torch.full_like(grad, -0.25 / ste.tau), rtol=0.002, atol=1e-4
        )
        print(
            f"Contact axis {axis}, {len(sdf.bounds)} links, max relative FD error {((grad - fd) / grad).abs().max():.4g}"
        )


def verify_contact_label(r, s, h):
    """Isolate label gradients from survival, critic and other reward terms."""
    mdp, ste = r.mdp, r.mdp.contact_ste
    assert ste is not None and "track_contact_label" not in mdp.stopgrad
    assert not r.nabla.info.get("contact_grad") and "contact_acc" in mdp.stopgrad
    original = r.reward_term

    def label_only(*args):
        _, d, terms = original(*args)
        f, phase, logits = args[2], args[3], args[9]
        sign = 2.0 * mdp.motion.flag(f, phase).float() - 1.0
        expected = (logits.sigmoid() * sign).mean(-1) * mdp.w["track_contact_label"]
        label = terms["track_contact_label"]
        torch.testing.assert_close(label, expected, rtol=1e-6, atol=1e-7)
        return label * mdp.dt, d.detach(), terms

    inputs = {
        **{"s:" + k: v for k, v in s.items()},
        **{"h:" + k: v for k, v in h.items()},
        "e:obs": torch.tensor(0.0, device=r.device),
        "e:rew": torch.tensor(0.0, device=r.device),
        "e:vmax": torch.tensor(r.v_max, device=r.device),
    }
    with (
        patch.object(r, "reward_term", label_only),
        patch.object(r, "_captured_bptt", None),
        patch.dict(r.cfg, no_critic=True, term_penalty=0.0),
    ):
        out = r._run_bptt(inputs, 0)
    # Undo the mean over environments in the actor loss.
    g = out["pods"][0][2] * r.cfg["pi_batch"]
    assert torch.isfinite(g).all() and g.abs().max() > 0
    print(
        f"Label-only action gradient RMS norm {g.norm(dim=-1).square().mean().sqrt():.7g}"
    )


def verify_graph(r, s, h):
    """Capture probes for the first noisy policy input, action perturbation and binary flags."""
    cap, vjp = r._captured_bptt, r._actor_vjp

    def probe(loss, im):
        result = vjp(loss, im)
        result["noise"] = (im["As"][0] - im["APis"][0]).detach()
        result["flags"] = im["Ls"][0]
        return result

    def snapshot(data):
        obs, policy, grad = data["pods"][0]
        return [
            v.detach().clone()
            for v in (
                obs[0],
                data["noise"],
                policy,
                grad,
                data["loss"],
                data["flags"],
                data["X"],
            )
        ]

    print("Noise amplitudes", r.mdp.scan_noise, r.mdp.goal_noise, r.mdp.planner_z_noise)
    r._actor_vjp = probe
    for mode in (0, 1, 2) if r.planner is not None else (0,):
        inputs = {
            **{"s:" + k: v for k, v in s.items()},
            **{"h:" + k: v for k, v in h.items()},
            "e:obs": torch.tensor(0.65 if mode else 0.0, device=r.device),
            "e:rew": torch.tensor(0.2 if mode == 2 else 0.0, device=r.device),
            "e:vmax": torch.tensor(20.0, device=r.device),
        }
        for _ in range(cap.warmup + 1 if mode == 0 else 2):
            r._run_bptt(inputs, mode)
        rng = torch.cuda.get_rng_state()
        cap.graph.replay()
        first = snapshot(cap.outputs)
        cap.graph.replay()
        second = snapshot(cap.outputs)
        assert all(torch.isfinite(v).all() for v in first + second)
        assert not torch.equal(first[1], second[1])
        # policy_obs packs history, optional 63-cell crop, targets and goal.
        history = r.hist * r.mdp.proprio_noise.numel()
        assert not torch.equal(first[0][:, :history], second[0][:, :history])
        if r.has_tracker_scan and r.mdp.scan_noise > 0:
            crop = slice(history, history + 63)
            assert not torch.equal(first[0][:, crop], second[0][:, crop])
        if r.mdp.goal_noise > 0:
            assert not torch.equal(first[0][:, -3:], second[0][:, -3:])
        torch.cuda.set_rng_state(rng)
        r._captured_bptt = None
        eager = snapshot(r._run_bptt(inputs, mode))
        r._captured_bptt = cap
        print(
            f"Mode {mode} noise std {first[1].std():.5g}, mean change {(first[1] - second[1]).abs().mean():.5g}, "
            f"max gradient error {(first[3] - eager[3]).abs().max():.5g}"
        )
        for u, w in zip(first, eager, strict=True):
            torch.testing.assert_close(u, w)
    r._actor_vjp = vjp


@torch.no_grad()
def verify_collection(r):
    """Run after timing. Exercise the real manager actions and compare with the imagination bridge."""
    from instinct_mj.rl.acp.mdp import XI_ARM, XI_COM, XI_FRIC, XI_KD, XI_KP, XI_MASS

    env, n = r.unwrapped, r.nabla
    data = env.sim.data
    ids = torch.arange(r.N, device=r.device)
    dyn = r.reader.dynamic_context()
    xi = r.xi_of(ids, dyn)
    assert torch.isfinite(xi).all()
    for name, sl in (
        ("bias", XI_BIAS),
        ("COM", XI_COM),
        ("kp", XI_KP),
        ("kd", XI_KD),
        ("mass", XI_MASS),
        ("armature", XI_ARM),
        ("friction", XI_FRIC),
    ):
        x = xi[:, sl]
        print(name, x.min().item(), x.max().item())
        assert x.std(0).max() > 0
    print(
        "Actuator lag histogram",
        xi[:, XI_LAG].flatten().long().bincount(minlength=5).tolist(),
    )
    assert (r.action_noise_std > 0).any()
    # On reset an empty delay buffer repeats the first command. Match only established histories.
    active = env.episode_length_buf > 0
    if r.has_depth:
        age = torch.full_like(ids, r.buffer.size - 1)
        history = r.buffer.depth1_at(age, ids)
        obs = r.obs[:, r.depth_spec.obs_slice].reshape_as(history)
        error = (history[active] - obs[active]).abs()
        print(
            "Replay vs observed depth history max/mean",
            error.max().item(),
            error.mean().item(),
        )
        assert error.max() <= 0.5 / 255 + 1e-6
    prev = r.reader.last_action()
    action = torch.randn_like(prev) * 0.05
    q, v, _, _, flag, _, warm = n.step_mj(
        data.qpos[:], data.qvel[:], action, prev, xi, warm=data.qacc_warmstart[:]
    )
    env.step(action)
    for name, actual, ref in (
        ("q", data.qpos[:], q),
        ("v", data.qvel[:], v),
        ("warm", data.qacc_warmstart[:], warm),
    ):
        print(
            "real vs imagined", name, (actual[active] - ref[active]).abs().max().item()
        )
    measured = r.reader.contact().bool()[active]
    flag = flag[active]
    print("Flag mismatches", (measured != (flag > 0)).sum().item())

    torch.testing.assert_close(data.qpos[active], q[active], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(data.qvel[active], v[active], atol=1e-4, rtol=1e-5)
    assert torch.equal(measured, flag > 0)
    if r.has_depth:
        verify_depth(r)
    verify_observation_noise(r)


def verify_observation_noise(r):
    # Destructive history pushes only at the end of the isolated diagnostic.
    manager = r.unwrapped.observation_manager

    def sample():
        policy = manager.compute_group("policy", update_history=True)
        if isinstance(policy, torch.Tensor):
            dims = [int(np.prod(x)) for x in manager.group_obs_term_dim["policy"]]
            policy = dict(
                zip(
                    manager.active_terms["policy"],
                    policy.split(dims, dim=1),
                    strict=True,
                )
            )
        return {k: v.clone() for k, v in policy.items()}, manager.compute_group(
            "planner"
        ).clone()

    a, p = sample()
    b, q = sample()
    for key in (
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "goal_command",
        "tracker_height_scan",
    ):
        if key not in a:
            continue
        length = max(manager.get_term_cfg("policy", key).history_length, 1)
        change = (b[key] - a[key]).reshape(r.N, length, -1)[:, -1]
        print("Same-state noise change RMS", key, change.square().mean().sqrt().item())
        assert torch.isfinite(change).all() and change.abs().max() > 0
    if p.numel():
        print(
            "Planner z noise change RMS",
            (p - q).view(r.N, -1, 3)[..., 2].square().mean().sqrt().item(),
        )
        assert torch.isfinite(q).all() and not torch.equal(p, q)


@torch.no_grad()
def verify_depth(r):
    """Same camera pose, intrinsics, visual groups, near plane and clean image processing."""
    import warp as wp

    from instinct_mj.rl.acp.vision import (
        dequantize_depth,
        quantize_depth,
        read_camera_clean_frame,
        read_camera_noised_frame,
        read_depth_delay,
    )

    cam, sim = r.camera, r.unwrapped.sim
    model = sim.mj_model
    joint = next(
        i
        for i in range(model.njnt)
        if model.joint(i).name.endswith("left_shoulder_pitch_joint")
    )
    sim.data.qpos[::2, model.jnt_qposadr[joint]] = -1.38
    sim.refresh_kinematics()
    cam._elapsed_since_refresh.fill_(cam.cfg.update_period)
    cam.prepare_rays()
    # Use the original camera's continuation on the MJWarp reference too.
    with patch.object(
        cam, "_raycast_active_rays", type(cam)._raycast_active_rays.__get__(cam)
    ):
        sim._sense_kernel()
        mj_id = wp.to_torch(cam._ray_geomid).clone()
        cam.postprocess_rays()
        ref = read_camera_clean_frame(cam).clone()
        ref_dist = cam._distances.clone()
        noisy = read_camera_noised_frame(cam).clone()
    rays = r.native_collector.rays
    rays.fill(cam)
    gid = wp.to_torch(cam._ray_geomid).clone()
    cam.postprocess_rays()
    clean = read_camera_clean_frame(cam)
    err = (clean - ref).abs()
    sample = read_camera_noised_frame(cam).clone()
    delta = (ref_dist - cam._distances).abs()
    print(
        "Ray range max/mean, miss disagreements",
        delta.max().item(),
        delta.mean().item(),
        ((ref_dist < 0) != (cam._distances < 0)).sum().item(),
    )
    for w, k in (delta > 0.01).nonzero()[:4].tolist():
        print(
            "Ray outlier",
            w,
            k,
            int(mj_id[w, k]),
            int(gid[w, k]),
            ref_dist[w, k].item(),
            cam._distances[w, k].item(),
        )
    print(
        "Depth normalized max/mean, >1e-4",
        err.max().item(),
        err.mean().item(),
        (err > 1e-4).sum().item(),
    )
    # Compare visible robot triangle IDs in the unfiltered primary cast.
    visual = torch.as_tensor(rays.visual_ids, device=r.device)
    arm = torch.tensor(
        [
            g
            for g in rays.visual_ids
            if any(
                x in model.body(model.geom_bodyid[g]).name
                for x in ("wrist", "elbow", "shoulder")
            )
        ],
        device=r.device,
    )
    arm_mask = torch.isin(mj_id, arm)
    matched = (gid >> 24 == 4) & (
        visual[(gid & 0xFFFFFF).clamp_max(len(visual) - 1)] == mj_id
    )
    print(
        "Arm pixels, matched IDs",
        arm_mask.sum().item(),
        (arm_mask & matched).sum().item(),
    )
    assert arm_mask.any() and matched[arm_mask].float().mean() > 0.99
    assert torch.isfinite(clean).all()
    rays.fill(cam)
    cam.postprocess_rays()
    new = read_camera_noised_frame(cam)
    assert torch.isfinite(new).all() and (new != sample).any()
    print(
        "MJWarp/native noise std",
        (noisy - ref).std().item(),
        (sample - clean).std().item(),
        "repeated-frame mean change",
        (new - sample).abs().mean().item(),
    )
    assert (dequantize_depth(quantize_depth(new)) - new).abs().max() <= 0.5 / 255 + 1e-6
    delay = read_depth_delay(r.unwrapped)
    assert delay.max() <= r.depth_spec.max_delay
    stack = r.buffer.depth_at(
        torch.full_like(delay, r.buffer.size - 1, dtype=torch.long),
        torch.arange(r.N, device=r.device),
    )
    print(
        "Depth delay histogram, replay shape",
        delay.long().bincount().tolist(),
        tuple(stack.shape),
    )
    assert stack.shape[1:] == r.depth_spec.shape and torch.isfinite(stack).all()
    assert err.mean() < 1e-4 and (err > 1e-4).float().mean() < 0.001


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--check-collection",
        action="store_true",
        help="Check native physics, noise and depth without policy updates",
    )
    parser.add_argument("--nabla-collect", action="store_true")
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Add inclusive CUDA event timings to graph replay.",
    )
    args = parser.parse_args()
    if (args.verify or args.breakdown) and args.eager:
        parser.error("Graph verification and breakdown need graph replay")
    if args.verify and args.iters + args.warm < 4:
        parser.error(
            "Verification needs at least four policy updates for graph capture"
        )
    if args.iters < 1 or args.warm < (4 if args.breakdown else 0):
        parser.error(
            "Use positive --iters and at least four --warm iterations for --breakdown"
        )
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = dataclasses.replace(load_env_cfg(args.task), dataset=args.dataset)
    cfg.scene.num_envs = args.num_envs
    agent = load_instinct_rl_cfg(args.task).to_dict()
    agent.update(
        nabla_artifact=args.artifact, compile=args.compile, compile_policy=args.compile
    )
    agent["nabla_collect"] = args.nabla_collect or args.check_collection
    agent["profile_phases"] = True
    if args.check_collection and not agent["action_noise"]:
        print("Collection check enabling action_noise=0.03 for this probe")
        agent["action_noise"] = 0.03
    if args.eager:
        agent["cuda_graph_policy"] = False
    env = load_env_cls(args.task)(cfg=cfg, device="cuda:0")
    events = None
    try:
        vec = InstinctRlVecEnvWrapper(
            env,
            policy_group=agent["policy_observation_group"],
            critic_group=agent["critic_observation_group"],
        )
        r = load_runner_cls(args.task)(vec, agent, log_dir=None, device="cuda:0")
        r.setup_training()
        print(
            args.task,
            args.num_envs,
            agent["pi_batch"],
            agent["horizon"],
            r.nabla.info["key"],
        )
        stats = {
            k: []
            for k in (
                "r",
                "ep_len",
                "term",
                "done",
                "jl_soft",
                "rec_episodes",
                "rec_samples",
            )
        }
        if args.check_collection:
            r.collect(max(12, r.buffer.depth_history_back + 2), stats)
            verify_collection(r)
            return
        r.collect(agent["warmup_steps"], stats)
        events = Breakdown(r) if args.breakdown else None
        times = []
        cpu = []
        for i in range(args.warm + args.iters):
            if i == args.warm:
                r._collect_events.clear()
            a = stamp()
            start_cpu = time.process_time()
            r.collect(1, stats)
            b = stamp()
            r.wm_update()
            if r.planner_trainer is not None:
                r.planner_update()
            c = stamp()
            out = r.policy_update()
            d = stamp()
            if i >= args.warm:
                cpu.append(time.process_time() - start_cpu)
            if events:
                events.finish_iteration(i >= args.warm)
            r.it += 1
            assert all(torch.isfinite(x).all() for x in out[:5])
            if args.verify:
                # Check raw actor inputs and gradients before finite_pods_rows
                # can hide a bad row. All checks are outside the timed region.
                assert not out[5].get("critic_nonfinite_envs", 0)
                for rollout in r._captured_bptt.outputs.get("pods", ()):
                    assert all(torch.isfinite(x).all() for x in rollout)
            if i >= args.warm:
                times.append(np.diff([a, b, c, d]) * 1e3)
        ms = np.mean(times, axis=0)
        print(
            f"collect {ms[0]:.3f} ms, WM/planner {ms[1]:.3f} ms, policy {ms[2]:.3f} ms, "
            f"total {ms.sum():.3f} ms, {1000 / ms.sum():.3f} it/s"
        )
        if not args.eager and args.iters + args.warm >= 4:
            assert r._captured_bptt.graph is not None
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        print(
            "GPU processes at end (pid, MiB)",
            rows.strip().replace("\n", " / "),
            "own pid",
            os.getpid(),
        )
        print(
            f"Peak PyTorch allocated {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB, reserved {torch.cuda.max_memory_reserved() / 2**30:.3f} GiB"
        )
        assert all(torch.isfinite(x).all() for x in r.reader.state())
        print(f"Process CPU {100000 * np.mean(cpu) / ms.sum():.1f}% of one core")
        if r._collect_events:
            from instinct_mj.rl.acp.runner import phase_totals_ms

            phases = np.array(phase_totals_ms(r._collect_events)) / args.iters
            print("Collect phases (pre, env_step, post, stats), ms", phases.round(3))
        if events:
            events.report()
            events.hooks.close()
        if args.verify:
            s, h = r.sample_valid_starts(agent["pi_batch"])
            verify_reset(r)
            verify_critic(r)
            verify_fk(r, unflatten_state(s["s"]))
            verify_bridge(r, s)
            r._captured_bptt.invalidate()
            verify_contact_direction(r.device)
            verify_contact_label(r, s, h)
            verify_graph(r, s, h)
            verify_critic_epoch(r)
    finally:
        if events:
            events.hooks.close()
        env.close()


if __name__ == "__main__":
    main()
