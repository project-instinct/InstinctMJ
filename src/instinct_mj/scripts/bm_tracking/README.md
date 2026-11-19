# BeyondMimic on ACP terrain

`Instinct-BM-Track-Terrain-G1` uses mjlab's RSL-RL BeyondMimic PPO and tracking MDP with the ACP G1 and PD gains. The command packs body poses from forward kinematics and frame-indexed joint state at 50 Hz. An environment resamples a clip and time bin when it resets. Its origin follows the clip's tile. The near-square grid shares one tile per distinct metadata terrain ID and fits the source primitives without cropping them.

The tracker sees the current reference and the next 2, 5 and 10 frames. The pilot compares the stock position-target action convention and `--residual`, which learns adjustments to the next reference joint pose. Both use the same tracking rewards and self-collision geometry. Training and evaluation use fixed physics, the ACP PD gains with zero delay, and exact reference reset poses and velocities subject to the robot's joint limits. Training samples the reference start frame adaptively. Evaluation uses deterministic inference from phase zero.

## Train and evaluate

Create a plaintext pilot manifest with one `motion_file` from the dataset metadata per line. The full run omits `--clips`. Each command writes to a new output directory.

```bash
BM_ROOT=/home/duanxin/Datasets/acp/bm_wash_20261118
systemd-run --user --unit=acp-bm-pilot --collect -p MemoryMax=14G -p WorkingDirectory="$PWD" \
  uv run --no-sync python -m instinct_mj.scripts.bm_tracking.train \
  --clips "$BM_ROOT/pilot_clips.txt" --output "$BM_ROOT/pilot" \
  --num-envs 512 --iterations 1200 --save-interval 100

uv run --no-sync python -m instinct_mj.scripts.bm_tracking.rollout \
  --checkpoint "$BM_ROOT/pilot/model_400.pt" --clips "$BM_ROOT/pilot_clips.txt" \
  --output "$BM_ROOT/pilot_eval_400" --eval-only

uv run --no-sync python -m instinct_mj.scripts.bm_tracking.render \
  --evaluation "$BM_ROOT/pilot_eval_400"

uv run --no-sync python -m instinct_mj.scripts.bm_tracking.curves \
  --run "$BM_ROOT/pilot" --eval "$BM_ROOT/pilot_eval_400" --output "$BM_ROOT/pilot_curves.png"
```

The training script accepts `--checkpoint` to resume. Use `--warm-start` when transferring to a different clip selection. Keep the checkpoint and its `run.json` together to preserve the action convention. The same training options are available through `instinct-train Instinct-BM-Track-Terrain-G1`. On a desktop, `instinct-play Instinct-BM-Track-Terrain-G1 --checkpoint … --clip …` opens the native viewer on the chosen metadata motion path.

## Outputs and acceptance

Rollout writes raw 50 Hz simulation poses, per-body forces and the strongest contact point and normal. Body weight uses the pelvis subtree mass. Labels turn on at 3.5% of body weight and turn off below 2% after three consecutive frames. The position uses the terrain witness projected onto the source primitive. Brief gaps retain the nearest observed point and mark it in `contact_point_held`.

`per_clip.csv` gives first termination, 50 Hz tracking errors, geometry and smoothness gates. For terminated clips its contact counts cover the recorded prefix. `per_body_contacts.csv` compares the shipped v3.1 sidecar using frame IoU, missed and extra frames and segments, and matched onset and offset frames. Timing averages exclude censored boundaries. The strips show the source and simulated poses at identical times, with the two sets of contact positions.

Omit `--eval-only` to export both viewer-compatible dataset trees. A previously calibrated `calibration.json` can be pinned with `--calibration`. Calibration uses named clean walks that pass the native reference geometry checks and complete the rollout. The original-motion product requires successful tracking and valid contact data. The washed product also checks simulated geometry with MuJoCo Warp physics substep history and native MuJoCo at every output frame. The depth limits are 0.5 mm for self-collision and 2 mm for terrain. The smoothness gate uses framewise root and joint jerk against the clean calibration and source clip. Only clips that pass each product's gates enter that product's metadata.
