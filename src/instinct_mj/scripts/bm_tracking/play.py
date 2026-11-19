"""Open a trained BeyondMimic policy on one clip's terrain in the native viewer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from mjlab.managers import TerminationTermCfg
from mjlab.viewer import NativeMujocoViewer

from instinct_mj.tasks.bm_tracking import TASK_ID
from instinct_mj.tasks.bm_tracking.command import clip_finished
from instinct_mj.tasks.bm_tracking.config import make_env_cfg
from instinct_mj.tasks.bm_tracking.dataset import DEFAULT_DATASET
from instinct_mj.tasks.registry import load_env_cls, load_instinct_rl_cfg, load_runner_cls, load_vecenv_cls

from .train import checkpoint_residual


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--clip", required=True, help="The motion_file path from metadata.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    cfg = make_env_cfg(args.dataset, (args.clip,), play=True, residual=checkpoint_residual(args.checkpoint))
    cfg.terminations["motion_finished"] = TerminationTermCfg(func=clip_finished, time_out=True)
    env = load_env_cls(TASK_ID)(cfg=cfg, device=args.device)
    vec = load_vecenv_cls(TASK_ID)(env)
    try:
        agent = load_instinct_rl_cfg(TASK_ID)
        runner = load_runner_cls(TASK_ID)(vec, asdict(agent), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
        NativeMujocoViewer(vec, runner.get_inference_policy(device=args.device)).run()
    finally:
        vec.close()


if __name__ == "__main__":
    main()
