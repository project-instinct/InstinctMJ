"""Env vs imagination parity for ``Instinct-SuperMimic-Plane-G1-v0``.

Steps the real env and, from the recorded ``wm_state`` / ``sim_context`` / ``ref_cursor`` groups, rebuilds the policy and critic
observations and the per-term reward with ``SuperMimicImagination``. They must match what the env computed (policy corruption
is switched off so the comparison is exact).

    uv run --no-sync pytest tests/test_supermimic_parity.py        # skipped without CUDA or the dataset
    uv run --no-sync python tests/test_supermimic_parity.py --dataset <motion dir> [--selection <yaml>|None] [--num-envs 16]

The dataset defaults to ``$INSTINCT_SUPERMIMIC_PARITY_DATASET`` or ``~/Datasets/lafan1_gmr_unitree_g1_instinct``.
"""

from __future__ import annotations

import argparse
import os

import pytest
import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_vecenv_cls
from instinct_mj.tasks.shadowing.supermimic.supermimic_imagination import REWARD_TERMS
from instinct_mj.tasks.shadowing.supermimic.supermimic_provider import build_imagination

TASK = "Instinct-SuperMimic-Plane-G1-v0"
RELATIVE_REFERENCE_CACHES = (
    "_reference_relative_base_pos",
    "_reference_relative_delta_quat",
    "_reference_link_pos_relative_w",
    "_reference_link_quat_relative_w",
)


DEFAULT_DATASET = os.path.expanduser(
    os.environ.get("INSTINCT_SUPERMIMIC_PARITY_DATASET", "~/Datasets/lafan1_gmr_unitree_g1_instinct")
)
#: float32 round-off of the recomputed terms; the reward is dt-scaled (about 0.02 per step at most)
TOLERANCE = 1e-5


def run_parity(args: argparse.Namespace) -> dict[str, float]:
    cfg = load_env_cfg(TASK)
    cfg.dataset = args.dataset
    cfg.motion_selection = None if args.selection == "None" else args.selection
    cfg.scene.num_envs = args.num_envs
    cfg.__post_init__()  # apply the dataset fields (as tyro does)
    cfg.observations["policy"].enable_corruption = False
    device = "cuda:0"
    env = load_env_cls(TASK)(cfg=cfg, device=device)
    vec = load_vecenv_cls(TASK)(env, policy_group="policy", critic_group="critic")
    obs_format = vec.get_obs_format()
    imag = build_imagination(vec, obs_format)
    unwrapped = vec.unwrapped
    n, h = vec.num_envs, imag.history_length
    print("history", h, "terms", imag.history_terms)

    _, extras = vec.reset()
    packed = extras["observations"]
    zeros = torch.zeros(n, vec.num_actions, device=device)
    hist_state = [packed["wm_state"].clone() for _ in range(h)]
    hist_action = [zeros.clone() for _ in range(h)]
    prev_action = zeros.clone()
    age = torch.zeros(n, dtype=torch.long, device=device)  # steps since the episode started

    rm = unwrapped.reward_manager
    errs: dict[str, float] = {}

    def track(name: str, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> None:
        if mask.any():
            e = (a[mask] - b[mask]).abs().max().item()
            errs[name] = max(errs.get(name, 0.0), e)

    for step in range(args.steps):
        state, context, cursor = packed["wm_state"], packed["sim_context"], packed["ref_cursor"]
        env_index = torch.arange(n, device=device)
        ref0 = imag.begin_rollout({"ref_cursor": cursor}, env_index, horizon=2)
        hs = torch.stack(hist_state, 1)
        ha = torch.stack(hist_action, 1)
        full_hist = age >= h  # history window fully inside the current episode
        pol = imag.policy_obs(state, context, prev_action, ref0, hs, ha)
        track("policy_obs", pol, packed["policy"], full_hist)
        crit = imag.critic_obs(state, context, ref0, prev_action)
        track("critic_obs", crit, packed["critic"], torch.ones(n, dtype=torch.bool, device=device))
        if step == 0:
            # per-term breakdown of the observations, once
            for group, built in (("policy", pol), ("critic", crit)):
                off = 0
                for term, shape in obs_format[group].items():
                    d = int(torch.tensor(shape).prod())
                    m = full_hist if group == "policy" else torch.ones(n, dtype=torch.bool, device=device)
                    if m.any():
                        e = (built[m, off : off + d] - packed[group][m, off : off + d]).abs().max().item()
                        print(f"  {group}.{term:20s} max|err| = {e:.2e}")
                    off += d

        action = args.action_std * torch.randn(n, vec.num_actions, device=device)
        _, _, dones, extras = vec.step(action)
        packed_next = extras["observations"]
        alive = dones == 0
        # The env's own reward terms (functions, weights, dt) evaluated on the observed post-step state, i.e. on the state the
        # world model learns. (mjlab computes the step's reward before its final kinematics refresh, so the handed-out reward
        # sees body poses / velocities one physics substep earlier; that is mjlab's step order, not a difference in the terms.)
        # The motion reference caches the reference links aligned to the robot's root (``reference_link_*_relative_w``) per
        # reference time; the cache was filled at reward time, so drop it to re-evaluate on the observed state.
        motion_reference = unwrapped.scene["motion_reference"]
        for cache in RELATIVE_REFERENCE_CACHES:
            getattr(motion_reference, cache).timestamp[:] = -1.0
        env_terms = []
        for name in REWARD_TERMS:
            tc = rm.get_term_cfg(name)
            env_terms.append(tc.func(unwrapped, **tc.params) * tc.weight * unwrapped.step_dt)
        env_terms = torch.stack(env_terms, -1)
        ref1 = imag.advance(ref0)
        im_terms = imag.reward(packed_next["wm_state"], action, prev_action, ref1)
        # the same with the reference one step behind, to show that a reference off-by-one would be detected
        im_terms_prev_ref = imag.reward(packed_next["wm_state"], action, prev_action, ref0)
        for i, name in enumerate(REWARD_TERMS):
            track(f"reward.{name}", im_terms[:, i], env_terms[:, i], alive)
            track(f"reward.{name} (ref t)", im_terms_prev_ref[:, i], env_terms[:, i], alive)
        pt = imag.termination_prob(packed_next["wm_state"], ref1)[:, 0]
        if step % 20 == 0:
            print(
                f"step {step}: alive {int(alive.sum())}/{n}, term_prob(alive) max"
                f" {pt[alive].max().item() if alive.any() else 0:.3f}"
            )

        # roll the histories; reset envs restart with a fresh history
        hist_state = hist_state[1:] + [packed_next["wm_state"].clone()]
        hist_action = hist_action[1:] + [action.clone()]
        prev_action = action.clone()
        age = torch.where(alive, age + 1, torch.zeros_like(age))
        reset = ~alive
        if reset.any():
            prev_action[reset] = 0.0
            for k in range(h):
                hist_state[k][reset] = packed_next["wm_state"][reset]
                hist_action[k][reset] = 0.0
        packed = packed_next

    vec.close()
    return errs


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--selection", default="None")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--action-std", type=float, default=0.3)
    return p.parse_args(argv)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
@pytest.mark.skipif(not os.path.isdir(DEFAULT_DATASET), reason=f"motion dataset {DEFAULT_DATASET} not found")
def test_imagination_matches_env():
    errs = run_parity(_parse([]))
    # the imagined reward at ref t+1 must match the env's terms; the "ref t" rows must not (the check can see an off-by-one)
    bad = {k: v for k, v in errs.items() if "(ref t)" not in k and v > TOLERANCE}
    assert not bad, bad
    assert errs["reward.body_position (ref t)"] > 10 * TOLERANCE


if __name__ == "__main__":
    print("max |imagination - env|:")
    for k, v in run_parity(_parse()).items():
        print(f"  {k:40s} {v:.3e}")
