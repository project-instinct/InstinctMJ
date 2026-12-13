# InstinctMJ · ACP with SuperMimic

[![mjlab](https://img.shields.io/badge/framework-mjlab-4C7AF2.svg)](https://github.com/mujocolab/mjlab)
[![MuJoCo Warp](https://img.shields.io/badge/simulator-MuJoCo%20Warp-silver.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://docs.python.org/3/)
[![instinct_rl](https://img.shields.io/badge/training-instinct__rl-brightgreen.svg)](https://github.com/project-instinct/instinct_rl)

The `acp` branch reproduces **ACP**, *Humanoid Mobility via Attention-based Contacts*
([arXiv 2610.31608](https://arxiv.org/abs/2610.31608)), on the Unitree G1 in `mjlab` / MuJoCo Warp, with the paper's PPO replaced by
**SuperMimic** ([HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)): a learned world model and backpropagation
through imagined rollouts. The ACP MDP and contact planner follow the paper; open choices are marked `# ACP-unspecified` in code.

## Stages

| Stage | Height-scan task | Depth-camera task | What is trained |
|---|---|---|---|
| 1 | `Instinct-ACP-Track-G1-v1` | `Instinct-ACP-Depth-Track-G1-v1` | the contact-conditioned tracker on the reference contact targets, from scratch |
| 2 | `Instinct-ACP-Stage2-G1-v1` | `Instinct-ACP-Depth-Stage2-G1-v1` | the attention contact planner (hindsight labels) while the tracker moves from the reference to the planner's contact commands |
| 3 | `Instinct-ACP-Stage3-G1-v1` | `Instinct-ACP-Depth-Stage3-G1-v1` | reference tracking and goal reaching with the planner throughout, two critics (Vm, Vfs) |

Each stage starts from the previous stage's checkpoint. The play variants (`...-Play-v1`) run the trained policy. The tracker
exteroception switches cleanly between height scan and head-mounted ray-caster depth camera via `tracker_perception` in the env config
(`"heightmap"` or `"depth"`, or CLI `--env.tracker-perception heightmap|depth`), and the runner automatically adapts the policy
architecture (MLP vs. Conv2d depth encoder + visual-latent world model). `ACP_ARTICULATED_WRISTS=1` (the one remaining environment
switch: it sets the joint layout at import time) enables 29-joint articulated wrists instead of the default 23-joint welded wrists.

## Learning loop

The runner (`src/instinct_mj/rl/acp/runner.py`, Stage 3: `stage3_runner.py`) follows the official SuperMimic:

- world model: LayerNorm + GELU MLP predicting velocity increments, semi-implicit integration, trained on complete 8-step windows
  with the official generalized-coordinate loss (plus the ACP contact head trained on MuJoCo contact forces, and visual-latent
  prediction for depth tasks);
- policy: 32-step BPTT through the world model, critic bootstrap, λ-returns clamped at the analytic value bound;
- Muon + fused Adam, constant learning rate 2e-4, TF32, replay ratio 16;
- episode starts from the official `ReturnSampler`; the reference stays at the clip's last frame.

The world-model and policy updates run as CUDA graphs.

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pip install uv
uv sync
```

- Python 3.11–3.13 (`requires-python = ">=3.11,<3.14"`), Linux x86_64.
- `mjlab 1.6.1` (`stable/mjlab-v1.6.1`, with MuJoCo Warp 4.0.1 support) must be next to this directory as `../mjlab` (installed editable from that path).
- `mujoco-core 4.0.1`, `mujoco-warp 4.0.1`, and `warp-lang >= 1.15.0` (locked at `1.20.0`) are installed by `uv sync`.
- `instinct_rl 1.0.2` is installed from the commit recorded in `uv.lock`.

## Data

Download the ACP `TerrainMotion` dataset from [BotWorld](https://botworld.enkeebot.com/asset/94201b8e-0cba-4bfb-86d0-95f1a5c3f291),
then set `MOTION_FOLDER` in `src/instinct_mj/tasks/acp/config/g1/acp_tracking_cfg.py` (or pass `ACP_DATASET=<dir>` with
`instinct_mj.scripts.acp.train_on_dataset`) to the extracted folder containing `metadata.yaml` (motion files, terrain ids, groups),
the motion `.npz` files with their `.contacts.npz` contact labels, and `terrains/` (STL plus analytic `geoms.yaml`).

## Usage

```bash
uv run instinct-train Instinct-ACP-Track-G1-v1                                   # Stage 1
uv run instinct-train Instinct-ACP-Stage2-G1-v1 --agent.load-run <stage1 run dir> --agent.load-checkpoint model_<it>.pt
uv run instinct-train Instinct-ACP-Stage3-G1-v1 --agent.load-run <stage2 run dir> --agent.load-checkpoint model_<it>.pt

# per-clip evaluation from the clip start
uv run python -m instinct_mj.scripts.acp.eval_tracker --dataset <dir> <run>/model_<it>.pt --mode robust --out eval.json
```

Everything is a cfg field of the task: `--env.<field>` (e.g. `--env.dataset <dir>`, `--env.joint-sigma`, `--env.action-scale`; see `AcpTrackEnvCfg`) and `--agent.<field>` (`rl/acp/config.py`); `--help` after the task id lists them with their defaults.

The defaults are the recommended configuration (Stage 1: 4096 envs, Stages 2 / 3: 2048). Common overrides: `--num-envs`,
`--agent.max-iterations`, `--agent.save-interval`, `--agent.experiment-name`. A stopped run resumes from its own checkpoint with
the same `--agent.load-run` / `--agent.load-checkpoint`. Runs are written to `logs/instinct_rl/<experiment_name>/`: `model_<it>.pt`
(policy, planner) and the `acp_state_<it>.pt` sidecar (world model, critics, optimizers) needed to resume.

## Code map

- `src/instinct_mj/tasks/acp/`: the ACP tasks (registered in `config/g1/__init__.py`); rewards, terminations and resets are defined
  in `acp_env_cfg.make_*`.
- `src/instinct_mj/rl/acp/`: the SuperMimic runner (`runner.py`, `stage3_runner.py`), the analytic MDP of the imagination (`mdp.py`,
  `stage3_mdp.py`), the depth encoder and visual-latent world model (`vision.py`), the planner (`planner.py`) and its hindsight
  training (`stage2.py`, `hindsight.py`), optimizers and CUDA-graph updates (`optim.py`).
- `src/instinct_mj/scripts/acp/`: evaluation and data tools.
- `src/instinct_mj/rl/supermimic/`: the world model and helpers shared with the perceptive shadowing tasks.

When a reward, termination or observation of the env changes, the matching analytic term of the imagination in `rl/acp/mdp.py`
(Stage 3: `stage3_mdp.py`) has to change with it; `python -m instinct_mj.scripts.acp.check_stage3` compares the two for Stage 3.

## Other tasks in this repository

- Perceptive shadowing parkour with SuperMimic (`Instinct-Perceptive-Shadowing-Render-G1-v0`,
  `Instinct-Perceptive-Shadowing-Latent-G1-v0`): see [src/instinct_mj/rl/supermimic/README.md](src/instinct_mj/rl/supermimic/README.md)
  (and the `supermimic` branch).
- BeyondMimic PPO tracking on ACP terrains (`Instinct-BM-Track-Terrain-G1`): `src/instinct_mj/tasks/bm_tracking/` and
  `src/instinct_mj/scripts/bm_tracking/`.

## Acknowledgements

Built on **ACP**, **SuperMimic** (Liao et al., CoRL 2026; [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic))
and [**supermimic_vibed**](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang (ETH Zurich, MIT License). Not affiliated with
the ACP or SuperMimic authors.

```bibtex
@misc{acp2026,
  title         = {Humanoid Mobility via Attention-based Contacts},
  year          = {2026},
  eprint        = {2610.31608},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.31608}
}

@misc{liao2026supermimic,
  title         = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author        = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  year          = {2026},
  eprint        = {2610.28480},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  note          = {CoRL 2026},
  url           = {https://arxiv.org/abs/2610.28480}
}

@misc{zhang2026supermimicvibed,
  title        = {supermimic\_vibed: an open reproduction of SuperMimic},
  author       = {Zhang, Chong},
  year         = {2026},
  howpublished = {\url{https://github.com/zita-ch/supermimic_vibed}}
}
```

## License

[CC BY-NC 4.0](LICENSE): no commercial use. Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CONTRIBUTOR_AGREEMENT.md](CONTRIBUTOR_AGREEMENT.md).

Checkpoints trained outside InstinctMJ are not compatible: the joint order comes from the MJCF and differs from IsaacLab.
