"""Train the registered BeyondMimic terrain task with mjlab RSL-RL PPO."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.utils.torch import configure_torch_backends

from instinct_mj.tasks.bm_tracking import TASK_ID
from instinct_mj.tasks.bm_tracking.config import make_env_cfg
from instinct_mj.tasks.bm_tracking.dataset import DEFAULT_DATASET
from instinct_mj.tasks.registry import load_env_cls, load_instinct_rl_cfg, load_runner_cls, load_vecenv_cls


def read_clips(path: Path | None) -> tuple[str, ...]:
    return tuple(line.strip() for line in path.read_text().splitlines() if line.strip()) if path else ()


def checkpoint_residual(checkpoint: Path) -> bool:
    config = checkpoint.parent / "run.json"
    return bool(json.loads(config.read_text()).get("residual")) if config.exists() else False


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--clips", type=Path, help="One metadata motion_file path per line")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--warm-start", action="store_true", help="Load only actor and critic from a prior run")
    parser.add_argument("--start-iteration", type=int, help="Preserve iteration numbering when warm-starting")
    parser.add_argument("--residual", action=argparse.BooleanOptionalAction, default=None,
                        help="Learn joint-position corrections around the next reference pose")
    args = parser.parse_args(argv)
    if args.warm_start and args.checkpoint is None:
        parser.error("--warm-start requires --checkpoint")
    if args.start_iteration is not None and (args.start_iteration < 0 or not args.warm_start):
        parser.error("--start-iteration requires --warm-start and a nonnegative value")
    if args.num_envs < 1 or args.iterations < 1 or args.save_interval < 1:
        parser.error("Number of environments, iterations and save interval must be positive")
    if args.checkpoint:
        recorded = checkpoint_residual(args.checkpoint)
        if args.residual is not None and args.residual != recorded:
            parser.error("Checkpoint and requested joint-position action modes differ")
        args.residual = recorded
    args.residual = bool(args.residual)
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    torch.set_num_threads(2)
    clips = read_clips(args.clips)
    cfg = make_env_cfg(args.dataset, clips, residual=args.residual)
    cfg.scene.num_envs = args.num_envs
    agent = load_instinct_rl_cfg(TASK_ID)
    cfg.seed = agent.seed
    agent.save_interval = args.save_interval
    agent.max_iterations = args.iterations
    if args.residual:
        agent.actor.distribution_cfg["init_std"] = 0.35
    with (args.output / "run.json").open("w") as f:
        json.dump({"task": TASK_ID, **vars(args), "agent": asdict(agent)}, f, default=str, indent=2)
    env = load_env_cls(TASK_ID)(cfg=cfg, device=args.device)
    vec = load_vecenv_cls(TASK_ID)(env)
    runner = load_runner_cls(TASK_ID)(vec, asdict(agent), str(args.output), args.device)
    if args.checkpoint:
        load_cfg = {"actor": True, "critic": True} if args.warm_start else None
        runner.load(str(args.checkpoint), load_cfg=load_cfg, map_location=args.device)
        if args.start_iteration is not None:
            runner.current_learning_iteration = args.start_iteration
        elif not args.warm_start:
            runner.current_learning_iteration += 1
    motion = env.command_manager.get_term("motion")
    print(f"{len(motion.dataset.clips)} clips, {len(motion.dataset.terrains)} terrain tiles, "
          f"{motion.motion.time_step_total} reference frames", flush=True)
    try:
        runner.learn(num_learning_iterations=args.iterations)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
