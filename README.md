# InstinctMJ · ACP with NablaEngine

[![mjlab](https://img.shields.io/badge/framework-mjlab-4C7AF2.svg)](https://github.com/mujocolab/mjlab)
[![NablaEngine](https://img.shields.io/badge/physics-NablaEngine-orange.svg)](https://github.com/cmjang/NablaEngine)
[![MuJoCo Warp](https://img.shields.io/badge/simulator-MuJoCo%20Warp-silver.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://docs.python.org/3/)
[![instinct_rl](https://img.shields.io/badge/training-instinct__rl-brightgreen.svg)](https://github.com/project-instinct/instinct_rl)

The `acp-nabla` branch reproduces **ACP**, *Humanoid Mobility via Attention-based Contacts*
([arXiv 2610.31608](https://arxiv.org/abs/2610.31608)), on the Unitree G1 in `mjlab`, replacing the learned world model of the `acp`
(SuperMimic) branch with exact GPU-differentiable MuJoCo physics via our maintained fork of
[**NablaEngine**](https://github.com/cmjang/NablaEngine). The ACP MDP, contact planner, and hindsight labeling follow the paper;
open choices are marked `# ACP-unspecified` in code. The SuperMimic runners from `acp` are also kept in this branch for comparison.

## Stages

| Stage | Height-scan (Nabla) | Depth-camera (Nabla) | What is trained |
|---|---|---|---|
| 1 | `Instinct-ACP-Track-Nabla-G1-v1` | `Instinct-ACP-Depth-Track-Nabla-G1-v1` | contact-conditioned tracker on reference contact targets, from scratch |
| 2 | `Instinct-ACP-Stage2-Nabla-G1-v1` | `Instinct-ACP-Depth-Stage2-Nabla-G1-v1` | attention / depth contact planner (hindsight labels) while the tracker anneals from reference to planner contacts |
| 3 | `Instinct-ACP-Stage3-Nabla-G1-v1` | `Instinct-ACP-Depth-Stage3-Nabla-G1-v1` | reference tracking and goal reaching with the planner throughout, dual critics (`Vm`, `Vfs`) |

Additional variants registered in `src/instinct_mj/tasks/acp/config/g1/__init__.py`:
- **Freestyle Arena Stage 3 (single depth camera)**: `Instinct-ACP-Depth-Arena-Stage3-Nabla-G1-v1` (Nabla BPTT) and
  `Instinct-ACP-Depth-Arena-Stage3-PPO-G1-v1` (clipped PPO with dual critics `Vm`/`Vfs` and optional `NablaCollector` for physics parity).
- **ARX 29-DOF + X5 gripper interactive tasks**: `Instinct-ACP-ARX-{Track,Stage2,Stage3}-Nabla-G1-v1`.
- **SuperMimic baselines**: `Instinct-ACP-{Track,Stage2,Stage3}-G1-v1` and `Instinct-ACP-Depth-{Track,Stage2,Stage3}-G1-v1`.

Each stage starts from the previous stage's checkpoint. Play variants (`...-Play-v1`) run the trained policy. The tracker
exteroception switches between height scan and head-mounted ray-caster depth camera via `tracker_perception` (`"heightmap"` or
`"depth"`, or CLI `--env.tracker-perception heightmap|depth`). `ACP_ARTICULATED_WRISTS=1` (the one remaining environment switch,
read at import time) enables 29-joint articulated wrists instead of the default 23-joint welded wrists.

## Learning loop

The Nabla runners (`src/instinct_mj/rl/acp/nabla_runner.py`, Stage 3 PPO: `stage3_ppo_runner.py`) share the ACP collection,
`ACPMDP` / `ACPStage3MDP` analytic rewards & terminations, `ReturnSampler`, hindsight replay, and planner training with `ACPRunner`,
while replacing the neural world model with exact differentiable physics:

- **physics (`ACPNablaPhysics`)**: exact GPU-differentiable MuJoCo stepping via
  [cmjang/NablaEngine](https://github.com/cmjang/NablaEngine) (`nablaengine.torch_ffi`) covering 3D primitives, convex mesh hulls,
  and native MuJoCo heightfields, with per-env encoder bias, differentiable action-delay blending, friction, and torso CoM offset;
- **no world-model training**: `wm_only_iters=0`, no neural dynamics fitting or rollout drift;
- **policy**: short-horizon BPTT directly through NablaEngine with median-relative per-sample action cotangent clipping
  (`clip_rows_to_median`), critic bootstrap, λ-returns, and optional frozen-teacher consolidation (`teacher.py`);
- **collection**: native NablaEngine rollout collection by default (`--agent.nabla-collect True`, with depth rendering + self-occlusion),
  while keeping MuJoCo Warp for `eval_tracker` and play/verification.

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pip install uv
uv sync
```

Install our maintained **NablaEngine** fork ([cmjang/NablaEngine](https://github.com/cmjang/NablaEngine)) into the same virtual
environment:

```bash
git clone https://github.com/cmjang/NablaEngine.git ../NablaEngine
uv pip install --no-build-isolation -e ../NablaEngine
```

- Python 3.11–3.13 (`requires-python = ">=3.11,<3.14"`), Linux x86_64.
- `mjlab 1.6.1` (`stable/mjlab-v1.6.1`, with MuJoCo Warp 4.0.1 support) must be next to this directory as `../mjlab` (installed editable from that path).
- `mujoco-core 4.0.1`, `mujoco-warp 4.0.1`, and `warp-lang >= 1.15.0` (locked at `1.20.0`) are installed by `uv sync`.
- `instinct_rl 1.0.2` is installed from the commit recorded in `uv.lock`.

## Data

Download the ACP `TerrainMotion` dataset from [BotWorld](https://botworld.enkeebot.com/asset/94201b8e-0cba-4bfb-86d0-95f1a5c3f291),
then pass `--env.dataset <dir>` (or set `MOTION_FOLDER` in `src/instinct_mj/tasks/acp/config/g1/acp_tracking_cfg.py`) to the
extracted folder containing `metadata.yaml` (motion files, terrain ids, groups), the motion `.npz` files with their `.contacts.npz`
contact labels, and `terrains/` (STL plus analytic `geoms.yaml`).

## Usage

```bash
# Heightmap Nabla pipeline
uv run instinct-train Instinct-ACP-Track-Nabla-G1-v1 --env.dataset <dir>
uv run instinct-train Instinct-ACP-Stage2-Nabla-G1-v1 --env.dataset <dir> --agent.load-run <stage1 run dir> --agent.load-checkpoint model_<it>.pt
uv run instinct-train Instinct-ACP-Stage3-Nabla-G1-v1 --env.dataset <dir> --agent.load-run <stage2 run dir> --agent.load-checkpoint model_<it>.pt

# Pure depth-camera pipeline (Stage 1/2 Nabla + Stage 3 Nabla or PPO on Freestyle Arena)
uv run instinct-train Instinct-ACP-Depth-Track-Nabla-G1-v1 --env.dataset <dir>
uv run instinct-train Instinct-ACP-Depth-Stage2-Nabla-G1-v1 --env.dataset <dir> --agent.load-run <stage1 run dir> --agent.load-checkpoint model_<it>.pt
uv run instinct-train Instinct-ACP-Depth-Arena-Stage3-PPO-G1-v1 --env.dataset <dir> --agent.load-run <stage2 run dir> --agent.load-checkpoint model_<it>.pt

# per-clip evaluation from the clip start
uv run python -m instinct_mj.scripts.acp.eval_tracker --dataset <dir> <run>/model_<it>.pt --mode robust --out eval.json
```

Everything is a cfg field of the task: `--env.<field>` (e.g. `--env.dataset <dir>`, `--env.joint-sigma`, `--env.action-scale`; see `AcpTrackEnvCfg`) and `--agent.<field>` (`rl/acp/config.py`, `rl/acp/nabla_runner.py`); `--help` after the task id lists them with their defaults.

Runs are written to `logs/instinct_rl/<experiment_name>/`: `model_<it>.pt` (policy, planner) and the `acp_state_<it>.pt` sidecar
(critics, optimizers, replay/bin state) needed to resume with the same `--agent.load-run` / `--agent.load-checkpoint`.

## Code map

- `src/instinct_mj/tasks/acp/`: ACP tasks (registered in `config/g1/__init__.py`), procedural/arena goal terrains (`goal_terrains.py`),
  and rewards/terminations/resets (`acp_env_cfg.make_*`).
- `src/instinct_mj/rl/acp/`: NablaEngine physics bridge (`nabla_physics.py`), Nabla runners (`nabla_runner.py`, `arx_nabla_runner.py`),
  Stage 3 PPO runner (`stage3_ppo_runner.py`), frozen teacher consolidation (`teacher.py`), SuperMimic runners (`runner.py`,
  `stage3_runner.py`), analytic MDP (`mdp.py`, `stage3_mdp.py`), depth encoder (`vision.py`), contact planner (`planner.py`) and
  hindsight training (`stage2.py`, `hindsight.py`).
- `src/instinct_mj/scripts/acp/`: evaluation, rollout recording, and data tools.
- `src/instinct_mj/rl/supermimic/`: world model and helpers shared with the perceptive shadowing tasks.

When a reward, termination or observation of the env changes, the matching analytic term in `rl/acp/mdp.py`
(Stage 3: `stage3_mdp.py`) has to change with it; `python -m instinct_mj.scripts.acp.check_stage3` compares the two for Stage 3.

## Other tasks in this repository

- Perceptive shadowing parkour with SuperMimic (`Instinct-Perceptive-Shadowing-Render-G1-v0`,
  `Instinct-Perceptive-Shadowing-Latent-G1-v0`): see [src/instinct_mj/rl/supermimic/README.md](src/instinct_mj/rl/supermimic/README.md)
  (and the `supermimic` branch).
- BeyondMimic PPO tracking on ACP terrains (`Instinct-BM-Track-Terrain-G1`): `src/instinct_mj/tasks/bm_tracking/` and
  `src/instinct_mj/scripts/bm_tracking/`.

## Acknowledgements

Built on **ACP**, [**NablaEngine**](https://github.com/cmjang/NablaEngine), **SuperMimic** (Liao et al., CoRL 2026;
[HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)), and
[**supermimic_vibed**](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang (ETH Zurich, MIT License). Not affiliated with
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
