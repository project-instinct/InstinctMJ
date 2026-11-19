"""Plot BeyondMimic training metrics and phase-zero evaluation milestones."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--eval", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    events = EventAccumulator(str(args.run), size_guidance={"scalars": 0}).Reload()

    with plt.rc_context({
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "figure.facecolor": "#f7fafc", "axes.facecolor": "#ffffff",
    }):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), constrained_layout=True)
        specs = (
            ("Train/mean_reward", "Return", "Reward"),
            ("Train/mean_episode_length", "Episode length", "Seconds"),
            ("Metrics/motion/error_anchor_pos", "Torso position error", "m"),
            ("Metrics/motion/error_anchor_rot", "Torso orientation error", "rad"),
            ("Metrics/motion/error_body_pos", "Relative body position error", "m"),
        )
        for ax, (key, title, unit) in zip(axes.flat, specs):
            samples = events.Scalars(key)
            steps = np.array([row.step for row in samples])
            values = np.array([row.value for row in samples])
            if title == "Episode length":
                values *= 0.02
            ax.plot(steps, values, color="#64809f", alpha=0.27, linewidth=0.85)
            win = min(len(values), 25)
            if win:
                ax.plot(steps[win - 1:], np.convolve(values, np.ones(win) / win, mode="valid"),
                        color="#176b87", linewidth=1.8)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_ylabel(unit)
        ax = axes.flat[-1]
        by_family = {}
        for evaluation in args.eval or []:
            config = json.loads((evaluation / "run.json").read_text())
            step = int(Path(config["checkpoint"]).stem.split("_")[-1])
            with (evaluation / "per_family.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    by_family.setdefault(row["family"], []).append(
                        (step, int(row["survived"]) / int(row["clips"]), int(row["simlabels_accepted"]) / int(row["clips"]))
                    )
        for family, outcomes in sorted(by_family.items()):
            step, survived, accepted = zip(*sorted(outcomes), strict=True)
            line, = ax.plot(step, np.asarray(survived) * 100, marker="o", label=family, linewidth=1.4)
            ax.plot(step, np.asarray(accepted) * 100, marker="x", linestyle="--", color=line.get_color(), linewidth=0.9)
        ax.set(title="Phase-zero survival and label acceptance (dashed)", ylabel="Clips (%)", ylim=(-5, 105))
        if by_family:
            ax.legend(bbox_to_anchor=(1, 1), loc="upper right", frameon=True, fontsize=7, ncols=2)
        for ax in axes.flat:
            ax.set_xlabel("PPO iteration")
            ax.grid(alpha=0.14)
        fig.suptitle(f"BeyondMimic on ACP terrain · {args.run.name}", fontsize=14, fontweight="bold")
        fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
