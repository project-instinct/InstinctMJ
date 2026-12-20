# Native ACP collection

Add `--agent.nabla-collect True` to a G1 Nabla Track, Stage 2 or Stage 3 task, including
the Depth variants. The default is false. Evaluation through `eval_tracker.py`
continues to use MJWarp. Use a matching G1 artifact with per-substep forces
and the full ACP physics parameter layout.

The runner installs the collector during training setup. mjlab still owns the
initial reset, legal-start checks, episode logic, actuator queues and observation
histories. During collection each delayed PD command goes to NablaEngine once.
The four steps share the same startup DR parameters as imagination. The existing
FK refresh keeps mjlab's derived body and site data current for rewards and
terminations. A reset or teleport refreshes contact readings without advancing
the simulation clock. The contact sensor history records net world forces and
the planner uses the last substep's strongest contact position.

Height scans use the collision terrain, including the shifted retry rays. The
camera uses compiled mesh triangles with back-face culling to match MJWarp.
It sees robot visual group 2 and terrain group 0. It uses the prepared rays of
each environment and recasts only refreshed cameras during partial resets.
Camera noise, crop, normalization, image history, delayed observation and replay
quantization run through the same ACP code as MJWarp. This changes real
collection. The existing imagination policy still encodes its starting depth
stack once per rollout.

For a short GPU check, set `DATASET` and `META` to the dataset directory and
the G1 metadata file in the calling shell.

```bash
python -m instinct_mj.scripts.acp.profile_nabla \
    --task Instinct-ACP-Depth-Track-Nabla-G1-v1 \
    --dataset "$DATASET" --artifact "$META" --num-envs 64 --check-collection --no-compile
```

The diagnostic uses fresh exploration noise even on tasks whose default
collection noise is zero. It checks delayed controls, contact flags, replay
history and MJWarp camera agreement. It perturbs the shoulder pose and ends
without updating the policy. For timing, omit `--check-collection --no-compile`,
set `--num-envs 1024` and compare the same command with and without
`--nabla-collect`. Timing runs include short in-memory policy updates and
write no checkpoints.
