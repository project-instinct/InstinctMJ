"""NablaEngine differentiable physics runners for ALL THREE stages of ACP:

  * Stage 1 (Track): ``ACPNablaRunner`` (``Instinct-ACP-Track-Nabla-G1-v1`` / Depth variant)
  * Stage 2 (Planner + Tracker annealing): ``ACPNablaRunner`` (``Instinct-ACP-Stage2-Nabla-G1-v1`` / Depth variant)
  * Stage 3 (Mixed reference + procedural goal-reaching, dual critics): ``ACPStage3NablaRunner``
    (``Instinct-ACP-Stage3-Nabla-G1-v1`` / Depth variant)

Design:
  * Reuses the ACPRunner and ACPStage3Runner collection loop, with MJWarp by default or
    NablaEngine via ``--agent.nabla-collect True``. Both paths share
    ``ACPMDP`` / ``ACPStage3MDP`` rewards & terminations, ``ReturnSampler`` adaptive bins,
    ``EpisodeRecorder`` + hindsight labeling + ``PartitionedReplay`` + ``AttentionContactPlanner``
    + ``PlannerTrainer``, Stage 2 ``eta_obs`` / ``eta_rew`` schedules, Stage 3 dual critics (``Vm``
    + ``Vfs``), separate return normalization, ``StumbleHead``, and ``OnPolicyRunner`` / ONNX export.
  * Replaces the learned neural world model with ``ACPNablaPhysics`` (exact GPU-differentiable
    MuJoCo physics via ``NablaEngine``) + NablaMimic median-relative per-sample action cotangent
    clipping (``clip_rows_to_median``) at every step of the ``H``-step BPTT rollout.
  * Zero world model training (``wm_only_iters=0``, ``wm_batches=1`` no-op except Stage 3's
    lightweight ``StumbleHead`` and optional depth-encoder reconstruction).
  * Fully compatible with Stage 1 -> Stage 2 -> Stage 3 checkpoint chaining (``--agent.load-run``).
"""

from __future__ import annotations

import copy
import gc
import itertools
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from instinct_mj.rl.nablamimic.ops import clip_rows_to_median, pods_compute_targets
from instinct_mj.rl.supermimic.mdp import unflatten_state

from .mdp import ODO_HIST, targets_to_world
from .motion import NUM_CONTACT, PELVIS
from .nabla_physics import ACPNablaPhysics, ContactLabelSTE
from .optim import CapturedUpdate, graph_state
from .runner import ACPRunner, advance_reference_frame, lambda_return_targets
from .stage3_runner import ACPStage3Runner
from .teacher import FrozenTeacher


@dataclass(kw_only=True)
class ACPNablaCfg:
    """Additional hyperparameters mixed into ACP runner configs for NablaEngine physics."""

    nabla_collect: bool = True
    """Use NablaEngine dynamics, contact tables and rays for real collection as well as imagination."""
    cuda_graph_policy: bool = True
    """Capture the imagination rollout, backward pass and fixed-size critic epochs."""
    nabla_artifact: str = ""
    """Path to prebuilt ACP NablaEngine meta/artifact .json (empty = auto-discover cache)."""
    nabla_terrain_resolution: float = 0.04
    """Heightfield tile resolution [m] uploaded to NablaEngine (default 0.04)."""
    nabla_iterations: int = 10
    """Newton contact solver iterations per substep (default 10)."""
    nabla_substeps: int = 4
    """Physics substeps per control step (default 4, 4 x 5 ms = 20 ms)."""
    nabla_normal: int = 3
    """Mode 3 freezes unstable self-contact normals and near-parallel capsule parameters."""
    nabla_grad_decay: float = 1.0
    """Multiplier on qpos and qvel cotangents per control interval. 1 keeps the exact gradient."""
    nabla_cone_mu: float = 0.0
    """Backward pyramidal cone relaxation in (m/s²)². 0 disables it, e.g. 0.1 for smoothing."""
    nabla_impulse_clip: float | None = None
    """Scale explicit contact partials above this per-substep impulse in N s. None disables clipping."""
    nabla_substep_lag: bool | None = None
    """Auto-detect actuator delay by default. True forces integer substep delay handling."""
    nabla_contact_temp: float = 2.0
    """Normal-force temperature [N] mapping exact NablaEngine contact forces to contact logits (default 2.0)."""
    cot_clip: float = 3.0
    """NablaMimic median-relative per-sample action-cotangent clip kappa for direct BPTT (0 = off; default 3.0)."""
    nabla_utd: float = 1.0
    """Policy updates per vectorized real-env step (default 1.0; NablaEngine needs no WM replay ratio)."""
    term_penalty: float = 0.5
    """Official nablapo quadratic pre-termination margin penalty weight on ACP failure margins (default 0.5)."""
    use_pods: bool = True
    """Use PODS multistep action-target regression anchored on clean actor mean a_pi (default True)."""
    pods_steps: int = 8
    """Number of actor minibatch regression steps per BPTT window (default 8)."""
    pods_batch: int = 8192
    """Minibatch size per PODS regression step (default 8192)."""
    pods_step_rms: float = 0.03
    """Target RMS setpoint step in rad (default 0.03)."""
    pods_step_floor: float = 0.3
    """Final cosine fraction of pods_step_rms (default 0.3)."""
    pods_decay_iters: int = 10000
    """Cosine decay horizon for pods_step_rms and pods_lr (default 10000)."""
    pods_lr: float = 6e-4
    """Adam learning rate for PODS actor regression (default 6e-4)."""
    pods_clip: float = 3.0
    """Median-relative per-row clip kappa on window action gradients dJ/da (default 3.0)."""
    pods_max_rad: float = 0.15
    """Per-joint physical setpoint trust bound [rad] on PODS action targets (0 = off; default 0.15)."""
    warm_start_heightmap: str = ""
    """Depth tracker: ``model_<it>.pt`` of a heightmap tracker (same actor hidden layers) to start the actor and the critic from (ignored when resuming)."""
    teacher_checkpoint: str = ""
    """``model_<it>.pt`` of an earlier tracker with the same network: a frozen reference on the clips it tracked to the end (Extreme-RGMT's consolidation, empty = off)."""
    teacher_rollouts: str = ""
    """``rollouts.yaml`` of ``record_rollouts`` for that checkpoint (which clips it tracked to the end)."""
    teacher_ref_contacts: bool = False
    """The frozen reference reads the reference contact targets, whatever the student reads (Stage 2: the planner's), so wrong planner commands do not teach the
    tracker to give up a motion it knew."""
    teacher_weight: float = 0.3
    """Weight of the squared action distance to the frozen reference in the PODS regression."""
    s2_anchor_weight: float = 0.0
    """Stage 3 BPTT: RLHF-style quadratic KL anchor weight in goal return (per second, in rad^2) toward frozen Stage 2 actor."""
    s2_upper_scale: float = 2.0
    """Relative anchor weight multiplier on upper-body (waist/arm) joints vs leg joints when s2_anchor_weight > 0."""
    s2_pods_anchor: float = 0.0
    """Stage 3 BPTT: proximal quadratic anchor weight in PODS actor regression toward frozen Stage 2 actor mean."""
    s2_trust_rad: float = 0.0
    """Stage 3: hard limit [rad] of the PODS targets around the frozen Stage 2 action, per joint (upper body: divided by ``s2_upper_scale``); 0 = off.
    The actor is regressed onto targets inside this box on the states it visits itself (kickstarting, arXiv 2402.02868), so it cannot walk away from Stage 2."""
    s3_cpu_replay: bool = False
    """Stage 3: episode recorder and planner replay in CPU RAM (4.3 MB of depth history per env: 8.9 GB for 2048 envs)."""
    s3_freeze_pol_norm: bool = False
    """Stage 3: keep the observation statistics of Stage 2. Otherwise the inputs of the frozen Stage 2 actor drift with the running statistics."""
    goal_pods_step_scale: float = 1.0
    """Relative PODS physical step_rms multiplier for goal rollouts vs reference rollouts (< 1.0 keeps Stage 2 dominant)."""
    s3_goal_record_start_iter: int = 0
    """Stage 3: iteration before which NO goal episodes enter planner replay (0 = disabled, legacy behavior)."""
    s3_planner_freeze_iters: int = 0
    """Stage 3: iterations during which DepthContactPlanner stays frozen (0 = disabled, legacy behavior)."""
    s3_planner_min_ref_samples: int = 0
    """Stage 3: minimum reference samples required in replay before planner unfreezes."""
    s3_planner_lr: float = 0.0
    """Stage 3: override planner Adam LR if > 0 (e.g. 3e-5)."""
    s3_planner_anchor_coef: float = 0.0
    """Stage 3: proximal L2 anchor penalty toward Stage 2 planner weights (0 = off)."""
    s3_planner_max_goal_frac: float = 0.0
    """Stage 3: cap on goal-partition fraction per planner minibatch (0 = uncapped proportional)."""
    s3_planner_goal_max_xy: float = 0.5
    """Stage 3: max min_xy_ok [m] for admitting a goal episode when clean gating is active."""
    s3_planner_max_stumble_rate: float = 1.0
    """Stage 3: max mean stumbling link fraction during approach for admitting a goal episode."""
    s3_planner_min_speed: float = 0.0
    """Stage 3: min avg travel speed [m/s] (when init_xy >= 1.0 m) for admitting a goal episode."""


def finite_critic_batch(X: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor):
    """Drop the envs whose imagined rollout went non-finite from the critic fit. X (HZ+1, B, D), targets / weights (HZ, B).

    A rare non-finite physics step (one env of thousands) gives NaN rewards; the lambda-return then turns that env's targets into NaN and one
    critic step would make every critic weight NaN (curated28 S2 fix3, it 3510: critic NaN -> PODS targets dead -> survival 0.006). The actor
    side already zeroes non-finite rows (clip_rows_to_median / pods_compute_targets)."""
    ok = torch.isfinite(X).all(-1).all(0) & torch.isfinite(targets).all(0) & torch.isfinite(weights).all(0)  # (B,)
    X = torch.where(ok[None, :, None], X, torch.zeros_like(X))
    targets = torch.where(ok[None], targets, torch.zeros_like(targets))
    weights = torch.where(ok[None], weights, torch.zeros_like(weights))
    return X, targets, weights, (~ok).sum()


def finite_pods_rows(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor):
    """PODS regression rows (N, D) / (N, nu) / (N,): a row with a non-finite actor input, target or weight gets weight 0 and finite zeros
    (``0 * NaN`` in the weighted loss would otherwise void the whole minibatch)."""
    ok = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1) & torch.isfinite(w)
    return (torch.where(ok[:, None], x, torch.zeros_like(x)), torch.where(ok[:, None], y, torch.zeros_like(y)),
            torch.where(ok, w, torch.zeros_like(w)))


class ACPNablaMixin:
    """Mixin swapping ``ACPRunner`` / ``ACPStage3Runner``'s neural world model for ``ACPNablaPhysics``."""

    policy_graph_capable = True

    def check_policy_graph_options(self):
        # The neural-WM runner's optimizer and WM graph restrictions do not apply.
        if self.cfg["term_source"] != "analytic":
            raise ValueError("Nabla BPTT graphs require analytic terminations")

    def setup_training(self) -> None:
        # Disable neural-WM CUDA graphs & warmup before delegating to ACPRunner/ACPStage3Runner setup_training
        self.cfg["cuda_graph_wm"] = False
        self.cfg["wm_only_iters"] = 0
        self.cfg["wm_batches"] = 1
        # Initialize opt_pods BEFORE super().setup_training() so _load_sidecar() can restore its state cleanly
        if self.cfg.get("use_pods", True):
            self.opt_pods = torch.optim.Adam(self.ac.actor.parameters(), lr=float(self.cfg.get("pods_lr", 6e-4)))
        else:
            self.opt_pods = None
        super().setup_training()
        warm = self.cfg.get("warm_start_heightmap", "")
        if warm and self.resume_path is None:
            self._warm_start_heightmap(warm)
        self.teacher = None
        if self.cfg.get("teacher_checkpoint", ""):
            if isinstance(self, ACPStage3Runner) or not self.cfg.get("use_pods", True):
                raise ValueError("teacher_checkpoint needs the PODS update of Stage 1 / 2")
            self.teacher = FrozenTeacher(self, self.cfg["teacher_checkpoint"], self.cfg["teacher_rollouts"])
        n_freeze = int(self.cfg.get("resume_actor_freeze_iters", 0))
        self._actor_freeze_until = self.it + n_freeze if ((self.resume_path is not None or warm) and n_freeze > 0) else -1
        if self._actor_freeze_until > 0:
            print(f"[resume] actor frozen until it {self._actor_freeze_until}: collection + critic fit only (the buffer restarts with fresh"
                  " post-reset states, the critic's gradient dominates the actor step)", flush=True)

        # Override UTD: NablaEngine has no neural WM to overfit, so 1 real env step/update is ample.
        if self.cfg.get("nabla_utd", 0.0) > 0:
            self.utd = float(self.cfg["nabla_utd"])

        # Initialize exact differentiable MuJoCo physics covering dataset tiles (+ Stage 3 arena tiles)
        self.nabla = ACPNablaPhysics(
            self.unwrapped,
            self.mdp,
            self.kin,
            artifact=self.cfg.get("nabla_artifact", ""),
            terrain_resolution=self.cfg.get("nabla_terrain_resolution", 0.04),
            heightmap_cache_dir=self.cfg.get("heightmap_cache_dir", "~/.cache/instinct_mj/acp_heightmaps"),
            iterations=self.cfg.get("nabla_iterations", 10),
            substeps=self.cfg.get("nabla_substeps", 4),
            normal=self.cfg.get("nabla_normal", 3),
            fk_all=self.fk_all,
            nabla_grad_decay=self.cfg.get("nabla_grad_decay", 1.0),
            nabla_cone_mu=self.cfg.get("nabla_cone_mu", 0.0),
            nabla_impulse_clip=self.cfg.get("nabla_impulse_clip"),
            nabla_substep_lag=self.cfg.get("nabla_substep_lag"),
            contact_threshold=float(self.reader.contact_threshold),
            contact_temp=self.cfg.get("nabla_contact_temp", 2.0),
            device=self.device,
        )

        if self.cfg.get("nabla_collect", True):
            from .nabla_collect import NablaCollector

            self.native_collector = NablaCollector(self)
            self.unwrapped.install_collector(self.native_collector)

        # Explicit geometry-only rewards, force-VJP artifacts and disabled
        # label gradients keep their existing behavior.
        if self.mdp.geo is None and not self.nabla.info.get("contact_grad") and "track_contact_label" not in self.mdp.stopgrad:
            self.mdp.contact_ste = ContactLabelSTE(
                self.unwrapped.sim.mj_model, self.device, self.cfg["geo_contact_d0"], self.cfg["geo_contact_tau"]
            )

        # Skip WM input normalizer work during collect() (save GPU time, zero WM needed)
        _zero_wm_in = torch.zeros(1, self.wm.in_dim, device=self.device)
        self.sim_stats = lambda *args, **kwargs: _zero_wm_in
        self.wm.in_norm.update = lambda *args, **kwargs: None

        # Freeze unused placeholder neural WM weights
        for p_ in self.wm.parameters():
            p_.requires_grad_(False)
        if self.cfg["exact_scan"]:
            self.scanner.use_nabla(self.nabla.torch_ffi)

        # Keep the base runner's address-stable normalizer, but do the
        # sampling, annealing and PODS regression eagerly.
        if self.cfg["compile_policy"]:
            self._critic_loss = torch.compile(self._critic_loss)
        self._captured_policy = None
        self._captured_bptt = (CapturedUpdate(self._bptt, state=self._bptt_state)
                               if self.cfg.get("cuda_graph_policy") else None)

        self._captured_critic = None
        if self._captured_bptt is not None and not self.cfg["no_critic"]:
            self._captured_critic = CapturedUpdate(
                self._critic_epoch,
                state=lambda: graph_state([self.critic], [self.opt_v], grad_modules=[self.critic]),
            )
        self._nabla_diag_prev: dict[str, int] = {}

    def _warm_start_heightmap(self, path: str) -> None:
        """Depth tracker from the ``model_<it>.pt`` of a heightmap tracker with the same hidden layers: the actor, the statistics of the shared observations, the
        action std and the critic (privileged, the same in both) are taken over; the height-scan columns are dropped (= the mean scan), the columns of the
        visual latent start at 0. The iteration, the optimizers and the reset bins start fresh."""
        if not self.has_depth:
            raise ValueError("warm_start_heightmap is for the depth tracker")
        ck = torch.load(path, map_location=self.device, weights_only=True)
        src, nsrc = ck["model_state_dict"], ck["policy_normalizer_state_dict"]
        n_nd, w = self.depth_start, src["actor.0.weight"]
        n_scan = w.shape[1] - n_nd  # policy: 5-step proprioception | height scan | contact targets (27) + goal (3)
        a = n_nd - 3 * NUM_CONTACT - 3
        if n_scan != 63:
            raise ValueError(f"{path}: {w.shape[1]} policy inputs, expected {n_nd} + the 63 of the 9 x 7 scan")
        keep = torch.cat((torch.arange(a), torch.arange(a + n_scan, w.shape[1]))).to(self.device)
        with torch.no_grad():
            actor = self.ac.actor.state_dict()
            new = {k: src["actor." + k] for k in actor}
            new["0.weight"] = torch.zeros_like(actor["0.weight"])
            new["0.weight"][:, :n_nd] = w[:, keep]
            self.ac.actor.load_state_dict(new)
            self.ac.std.copy_(src["std"])
            n = self.pol_norm
            for k, depth0 in (("_mean", 0.5), ("_var", 0.09), ("_std", 0.3)):
                buf = getattr(n, k)
                buf[:, :n_nd] = nsrc[k][:, keep]
                buf[:, n_nd:] = depth0
            n.count.copy_(torch.clamp(nsrc["count"], max=5_000_000).to(n.count))  # (still follows the new clips)
        side = torch.load(self._sidecar(path), map_location=self.device, weights_only=False)
        self.critic.load_state_dict(side["critic"])
        print(f"[warm start] actor, critic and normalizer of the heightmap tracker {path} (it {ck['iter']}); latent columns 0", flush=True)

    def _extra_log_metrics(self, row: dict[str, float]) -> None:
        """Log per-log-interval NablaEngine solver/overflow/replay diagnostics without per-step GPU syncs."""
        diag_fn = getattr(self.nabla.torch_ffi, "read_diagnostics", None)
        if diag_fn is None:
            return
        try:
            cur = diag_fn(self.device, reset=False)
        except Exception:
            return
        keys = (
            "fwd_unsupported_worlds",
            "fwd_iteration_limit_worlds",
            "nonconv_records",
            "singular_records",
            "nonfinite_rows",
            "replay_mismatch_worlds",
            "fwd_contact_overflow_worlds",
            "fwd_row_overflow_worlds",
        )
        alerts = []
        alert_keys = {
            "nonfinite_rows",
            "replay_mismatch_worlds",
            "fwd_contact_overflow_worlds",
            "fwd_row_overflow_worlds",
            "fwd_unsupported_worlds",
        }
        for k in keys:
            if k not in cur:
                continue
            val = int(cur[k])
            delta = val - self._nabla_diag_prev.get(k, 0)
            self._nabla_diag_prev[k] = val
            row[f"nabla_diag/{k}"] = float(delta)
            if k in alert_keys and delta > 0:
                alerts.append(f"{k}=+{delta}")
        if alerts:
            print(f"  [WARN] nabla_diag it {self.it}: " + " ".join(alerts), flush=True)

    def _bptt_state(self):
        modules = [self.ac, self.critic, self.pol_norm, self.planner, self.term_head,
                   getattr(self, "critic_goal", None), getattr(self, "stumble_head", None),
                   getattr(self, "depth_enc", None), getattr(self, "_s2_actor", None), getattr(self, "_goal_prior", None)]
        return dict(graph_state([m for m in modules if m is not None]), static=self.static)

    def _run_bptt(self, inputs, mode):
        frozen = self.it < self._actor_freeze_until
        graph = self._captured_bptt
        if self._policy_mode != (mode, frozen):
            if graph is not None and self._policy_mode is not None:
                graph.invalidate()
                gc.collect()
                torch.cuda.empty_cache()  # the old graph's pool: the engine allocates outside torch and cannot reuse it (CUDA error 2 at the re-capture)
            self._policy_mode = (mode, frozen)

        # Actor and critics remain differentiable with respect to their inputs.
        # Optimizer gradients are produced outside capture, except direct BPTT.
        modules = [self.critic, self.term_head, getattr(self, "critic_goal", None), getattr(self, "stumble_head", None)]
        if self.cfg.get("use_pods", True) or frozen:
            modules.append(self.ac.actor)
        params = [p for m in modules if m is not None for p in m.parameters() if p.requires_grad]
        try:
            for p in params:
                p.requires_grad_(False)
            return (graph or self._bptt)(inputs)
        finally:
            for p in params:
                p.requires_grad_(True)

    def _actor_vjp(self, loss, *rollouts):
        if self._policy_mode[1]:
            return {}
        if self.cfg.get("use_pods", True):
            grads = torch.autograd.grad(loss, [im["delta"] for im in rollouts])
            return {"pods": [(torch.stack(im["ActorIns"]), torch.stack(im["APis"]), g)
                             for im, g in zip(rollouts, grads, strict=True)]}
        return {"actor_grads": torch.autograd.grad(loss, tuple(self.ac.actor.parameters()))}

    def _direct_step(self, grads):
        self.opt_pi.zero_grad(set_to_none=True)
        for param, grad in zip(self.ac.actor.parameters(), grads, strict=True):
            param.grad = grad.clone()
        gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.ac.actor.parameters(), 0.1)
        if torch.isfinite(gn):
            self.opt_pi.step()
        return gn

    def _pods_cosine(self, floor: float) -> float:
        decay = max(1, int(self.cfg.get("pods_decay_iters", 6000)))
        if self.it >= decay:
            return floor
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * self.it / decay))

    def _acp_term_penalty(self, fk_all, f_flat, origin_rep) -> torch.Tensor:
        """Official nablapo quadratic-to-linear pre-termination margin penalty on ACP's 4 failure thresholds."""
        mdp = self.mdp
        bp, bR = fk_all[0][:, :NUM_CONTACT], fk_all[1][:, :NUM_CONTACT]
        e_z = mdp.pelvis_height_error(bp, f_flat, origin_rep)
        e_pg = mdp.projected_gravity_error(bR, f_flat)
        e_xy, e_foot = mdp.tracking_errors(bp, f_flat, origin_rep)
        h_z = mdp.pelvis_height_threshold(f_flat)
        h_pg = float(mdp.tp["base_pg_too_far"]["projected_gravity_threshold"])
        h_xy = float(mdp.tp["base_xy_too_far"]["distance_threshold"]) if "base_xy_too_far" in mdp.tp else None
        h_f = float(mdp.tp["foot_pos_too_far"]["distance_threshold"]) if "foot_pos_too_far" in mdp.tp else None  # (Stage 2 has no foot_pos_too_far)

        def _huber_quad(x: torch.Tensor) -> torch.Tensor:
            # Quadratic for x <= 2 (value <= 4), linear continuation for x > 2 so severe errors keep corrective gradient
            return torch.where(x <= 2.0, x * x, 4.0 * x - 4.0)

        hz_margin = (0.4 * h_z).clamp(min=1e-3) if isinstance(h_z, torch.Tensor) else max(0.4 * h_z, 1e-3)
        pen = (
            _huber_quad(torch.relu(e_z - 0.6 * h_z) / hz_margin)
            + _huber_quad(torch.relu(e_pg - 0.6 * h_pg) / max(0.4 * h_pg, 1e-3))
        )
        if h_xy is not None:
            pen = pen + _huber_quad(torch.relu(e_xy - 0.6 * h_xy) / max(0.4 * h_xy, 1e-3))
        if h_f is not None:
            pen = pen + _huber_quad(torch.relu(e_foot - 0.6 * h_f) / max(0.4 * h_f, 1e-3))
        return -float(self.cfg.get("term_penalty", 0.5)) * mdp.dt * pen

    def wm_update(self):
        """No neural world model to train! Only runs Stage 3's StumbleHead (if present) and depth recon (if has_depth)."""
        dev = self.device
        zero = torch.zeros((), device=dev)
        out = {"wm": zero, "wm8": zero, "bce": zero}

        # Depth variant: train only the depth encoder + decoder via clean/noised reconstruction on real buffered stacks
        if self.has_depth and self.latent_dec is not None:
            n_img = min(int(self.cfg.get("latent_recon_images", 512)), max(1, self.buffer.size * self.N))
            age = torch.randint(0, self.buffer.size, (n_img,), device=dev)
            env_ids = torch.randint(0, self.N, (n_img,), device=dev)
            depth_in = self.buffer.depth_at(age, env_ids, clean=False)
            target = self.buffer.depth_at(age, env_ids, clean=True) if self.depth_spec.recon_clean else depth_in
            z = self.encode_depth(depth_in, amp=True)
            pred = self.latent_dec(z)
            recon = F.l1_loss(pred, target)
            self.opt_wm.zero_grad(set_to_none=True)
            recon.backward()
            torch.nn.utils.clip_grad_norm_(list(self.depth_enc.parameters()) + list(self.latent_dec.parameters()), 1.0)
            self.opt_wm.step()
            out.update({"latent": zero, "latent_k": zero, "recon": recon.detach()})

        # Stage 3: keep StumbleHead trained on real goal-reaching transitions
        if hasattr(self, "stumble_update"):
            self.stumble_update()

        return out

    def _imagine(self, s: dict, h: dict, graph_eta: tuple | None = None) -> dict:
        """Exact differentiable H-step NablaEngine rollout for ACP Stage 1 / Stage 2 / Stage 3 (reference regime)."""
        c, mdp, kin = self.cfg, self.mdp, self.kin
        HZ = self.horizon
        S = unflatten_state(s["s"])
        f, phase, origin, a_prev, a_prev2, env_idx = s["f"], s["phase"], s["origin"], s["a_prev"], s["a_prev2"], s["env"]
        xi = self.xi_of(env_idx, s["xi_dyn"])
        xi_n = mdp.normalize_xi(xi)
        com_full = self.nabla._pack_com_and_dr(xi)
        gpos, gyaw, gt = s["goal"][:, :3], s["goal"][:, 3], s["goal"][:, 4]
        if graph_eta is None:
            eta_obs, eta_rew = self.eta()
            use_planner = self.planner is not None and (eta_obs > 0 or eta_rew > 0)
            plan_rew = eta_rew > 0
        else:
            eta_obs, eta_rew, mode = graph_eta
            use_planner, plan_rew = mode >= 1, mode >= 2
        ep_use = self.rollout_choice(S[0].shape[0], eta_obs) if use_planner else None

        with torch.no_grad():
            B = S[0].shape[0]
            hS = tuple(x.flatten(0, 1) for x in unflatten_state(h["s"]))
            fk = kin.forward(*hS)
            xi_h = xi.unsqueeze(1).expand(-1, ODO_HIST, -1).flatten(0, 1)
            o_hist = mdp.proprio(fk[1][:, PELVIS], fk[3][:, PELVIS], hS[4], hS[5], h["a_prev"].flatten(0, 1), xi_h).view(B, ODO_HIST, -1)
            noise = (2 * torch.rand_like(o_hist) - 1) * mdp.proprio_noise
            o_hist = (o_hist + noise.gather(1, h["slot"].unsqueeze(-1).expand_as(noise)))[:, ODO_HIST - self.hist :]
            lp_hist = fk[2 if mdp.contact_acc_vel else 0].view(B, ODO_HIST, NUM_CONTACT, 3)[:, -2:].transpose(0, 1).contiguous()
            pelvis_hist = mdp.pose_history(fk[0][:, PELVIS].view(B, ODO_HIST, 3), fk[1][:, PELVIS].view(B, ODO_HIST, 3, 3))
            odo_delay, odo_drift = s["odo_delay"], s["odo_drift"]
            z = self.encode_depth(s["depth"]).detach() if self.has_depth else None
            zs, z_stride = [z], HZ
            depth_stacks = [s["depth"]] if self.has_depth else None
            if self.has_depth and "depth_ahead" in s:
                z_stride = int(c["imagine_depth_stride"])
                zs += list(self.encode_depth(s["depth_ahead"].flatten(0, 1)).detach().view(B, -1, z.shape[-1]).unbind(1))
                depth_stacks += list(s["depth_ahead"].unbind(1))

        ep0 = s["ep_step"].float()
        S0, f0 = S, f
        eps_rep = c["imagine_ref_replay_eps"]
        cot_clip = float(c.get("cot_clip", 3.0))

        Su, Reps = [], []
        clip_end = self.motion.clip_end[self.motion.clip_id[f0]]
        Ss, As, Aps, Aps2, Fs, Ls, Gs, Ptgt, Hard = [], [], [], [], [], [], [], [], []
        ActorIns, APis, RefTgts = [], [], []
        use_pods = bool(c.get("use_pods", True)) and torch.is_grad_enabled()
        teacher_ref = self.teacher is not None and bool(c.get("teacher_ref_contacts", False))
        delta = torch.zeros((HZ, B, self.mdp.act_ids.numel()), device=self.device, requires_grad=True) if use_pods else None
        fk = fk0 = self.fk_all(S)
        Fk, Fkc = [], []
        qpos, qvel = self.nabla.state_to_mj(S)
        warm = None

        for t in range(HZ):
            if t > 0:
                o_hist = self.push(o_hist, S, fk, a_prev, xi)
            Aps.append(a_prev), Aps2.append(a_prev2)
            _, _, _, scan, tgt, valid, goal, gpos, gyaw, gt, pelvis_hist = self.observe(
                fk, f, phase, origin, gpos, gyaw, gt, pelvis_hist, odo_delay, odo_drift, t > 0
            )
            Gs.append(torch.cat((gpos, gyaw.unsqueeze(-1), gt.unsqueeze(-1)), -1))
            choice = None
            goal_noisy = mdp.noisy_goal(goal)
            if use_planner:
                d_pl = depth_stacks[t // z_stride] if self.planner_is_depth else None
                ptgt, pvalid, use = self._plan(o_hist, scan, goal_noisy, eta_obs, observation_only=not plan_rew and graph_eta is None, depth=d_pl, use=ep_use)
                cmd_tgt, cmd_valid = (ptgt, pvalid) if ep_use is None else self.commanded_contacts(use, (ptgt, pvalid), (tgt, valid))
                Ptgt.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), cmd_tgt), cmd_valid))
                choice = (use, ptgt)
            obs = self.assemble(o_hist, scan, tgt, valid, goal_noisy, choice)
            if teacher_ref:
                RefTgts.append(mdp.noisy_targets(tgt, valid).detach())
            x_in = self.normalize_non_depth(obs)
            if self.has_depth:
                x_in = torch.cat((x_in, zs[t // z_stride]), -1)
            a_pi = self.ac.actor(x_in)
            a_exec = a_pi + c["imagine_action_noise"] * torch.randn_like(a_pi) if c["imagine_action_noise"] > 0 else a_pi
            if delta is not None:
                # Forward physics uses noisy a_exec (randomized smoothing), PODS anchors targets on CLEAN a_pi! The per-step cotangent clip comes BEFORE
                # the probe delta, as official nablapo core/windows.py (noise -> clip_rows_to_median -> + d): it bounds the closed-loop gradient
                # (state -> obs -> actor -> action) of every step, dJ/d delta[t] is the unclipped action gradient of the step
                a = clip_rows_to_median(a_exec, cot_clip) + delta[t]
                ActorIns.append(x_in.detach())
                APis.append(a_pi.detach())
            else:
                a = clip_rows_to_median(a_exec, cot_clip)

            # Exact differentiable MuJoCo physics step via NablaEngine (no redundant mat<->quat roundtrips!)
            qpos, qvel, S, fk, logits, hard, warm = self.nabla.step_mj(qpos, qvel, a, a_prev, xi, warm=warm, com_full=com_full)

            a_prev2, a_prev = a_prev, a
            f = advance_reference_frame(f, clip_end)
            Ss.append(S), As.append(a), Fs.append(f), Ls.append(logits), Hard.append(hard.detach()), Fk.append(fk)
            if eps_rep > 0:
                replaced = mdp.link_deviation(S, f, origin, fk) > eps_rep
                ref = mdp.reference_state(f, origin)
                S = tuple(torch.where(replaced.view(-1, *[1] * (x.dim() - 1)), r_.detach(), x) for x, r_ in zip(S, ref))
                fk = self.fk_all(S)
                qpos, qvel = self.nabla.state_to_mj(S)
                warm = None
                Reps.append(replaced)
            Su.append(S), Fkc.append(fk)

        gpos, gyaw, gt = mdp.goal_update(f, phase, origin, gpos, gyaw, gt)
        Gs.append(torch.cat((gpos, gyaw.unsqueeze(-1), gt.unsqueeze(-1)), -1))
        if use_planner and plan_rew:
            o_hist = self.push(o_hist, S, fk, a_prev, xi)
            _, _, _, scan, tgt, valid, goal, _, _, _, pelvis_hist = self.observe(
                fk, f, phase, origin, gpos, gyaw, gt, pelvis_hist, odo_delay, odo_drift, True
            )
            d_pl = depth_stacks[-1] if self.planner_is_depth else None
            ptgt, pvalid, _ = self._plan(o_hist, scan, mdp.noisy_goal(goal), eta_obs, depth=d_pl, use=ep_use)
            if ep_use is not None:
                ptgt, pvalid = self.commanded_contacts(ep_use, (ptgt, pvalid), (tgt, valid))
            Ptgt.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), ptgt), pvalid))

        return {
            "S0": S0, "f0": f0, "S": S, "f": f, "phase": phase, "origin": origin, "xi": xi, "xi_n": xi_n,
            "Ss": Ss, "As": As, "Aps": Aps, "Aps2": Aps2, "Fs": Fs, "Ls": Ls, "Gs": Gs, "Ptgt": Ptgt,
            "Hard": Hard, "lp_hist": lp_hist, "ep0": ep0, "eta_rew": eta_rew, "plan_rew": plan_rew,
            "Su": Su, "Reps": Reps, "fk0": fk0, "Fk": Fk, "Fkc": Fkc,
            "delta": delta, "ActorIns": ActorIns, "APis": APis, "RefTgts": RefTgts,
        }

    def _bptt(self, x):
        c, mdp, dev = self.cfg, self.mdp, self.device
        B, HZ = c["pi_batch"], self.horizon
        s = {k[2:]: v for k, v in x.items() if k.startswith("s:")}
        h = {k[2:]: v for k, v in x.items() if k.startswith("h:")}
        im = self._imagine(s, h, (x["e:obs"], x["e:rew"], self._policy_mode[0]))
        v_max = x["e:vmax"]

        S0, f0, phase, origin, xi, xi_n = im["S0"], im["f0"], im["phase"], im["origin"], im["xi"], im["xi_n"]
        Ss, As, Aps, Aps2, Fs, Ls, Gs = im["Ss"], im["As"], im["Aps"], im["Aps2"], im["Fs"], im["Ls"], im["Gs"]
        flat = lambda xs: torch.stack(xs).flatten(0, 1)
        rep = lambda x: x.unsqueeze(0).expand(HZ, *x.shape).flatten(0, 1)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        replay = c["imagine_ref_replay_eps"] > 0
        Sc = im["Su"] if replay else Ss
        S_cont = tuple(flat([St[i] for St in Sc]) for i in range(6)) if replay else S_all
        flat_fk = lambda fks: tuple(torch.stack([F[i] for F in fks]).flatten(0, 1) for i in range(4))
        fk_all = flat_fk(im["Fk"])
        fk_cont = flat_fk(im["Fkc"]) if replay else fk_all
        planned = None
        if im["Ptgt"] and im["plan_rew"]:
            planned = (torch.stack([p[0] for p in im["Ptgt"][1:]]).flatten(0, 1), torch.stack([p[1] for p in im["Ptgt"][1:]]).flatten(0, 1))
        eta_rew = im["eta_rew"] if im["plan_rew"] else None
        qd_start = torch.cat((S0[5].unsqueeze(0), torch.stack([St[5] for St in Sc[:-1]])), 0).flatten(0, 1)
        f_flat, origin_rep = flat(Fs), rep(origin)
        r, d, terms = self.reward_term(
            S_all, qd_start, f_flat, rep(phase), origin_rep, flat(As), flat(Aps), flat(Aps2), rep(xi), flat(Ls),
            im["lp_hist"], im["ep0"], planned, eta_rew, HZ, fk_all,
        )
        if self._captured_bptt is None and not bool(torch.isfinite(r).all()) and getattr(self, "_nonfinite_reports", 0) < 20:  # report which term / input went non-finite first
            bad = [k for k, v_ in terms.items() if not bool(torch.isfinite(v_).all())]
            ins = {f"S{i}": bool(torch.isfinite(x).all()) for i, x in enumerate(S_all)}
            if planned is not None:
                ins["planned_pos"], ins["planned_mask"] = bool(torch.isfinite(planned[0]).all()), bool(torch.isfinite(planned[1].float()).all())
            self._nonfinite_reports = getattr(self, "_nonfinite_reports", 0) + 1
            print(f"[nonfinite] it {self.it} non-finite reward terms {bad} finite inputs {ins}", flush=True)
        if float(c.get("term_penalty", 0.5)) > 0.0:
            tp = self._acp_term_penalty(fk_all, f_flat, origin_rep)
            r = r + tp
            terms["term_pen"] = tp / mdp.dt
        if replay:
            d = mdp.soft_termination(S_cont, f_flat, origin_rep, rep(phase), fk=fk_cont)
        G1 = torch.stack(Gs[1:]).flatten(0, 1)
        X1 = self.critic_input(S_cont, f_flat, rep(phase), origin_rep, rep(xi_n), G1[:, :3], G1[:, 3], fk_cont) if c["term_source"] != "analytic" else None

        def feats_at(rows):
            if X1 is not None:
                return X1[rows]
            return self.critic_input(
                tuple(x[rows] for x in S_cont), f_flat[rows], rep(phase)[rows], origin_rep[rows], rep(xi_n)[rows],
                G1[rows, :3], G1[rows, 3], tuple(x[rows] for x in fk_cont),
            )

        d, term_stats = self.apply_term_source(d, X1)
        r, d = r.view(HZ, B), d.view(HZ, B)
        # cumprod backward synchronizes on zeros. Keep the survival recurrence on device.
        alive = torch.stack(list(itertools.accumulate((1 - d).unbind(0), torch.mul)))
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
        disc = c["gamma"] ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
        J = (disc * c_t * r).sum(0)
        cT = alive[-1]
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        if not c["no_critic"]:
            J = J + (c["gamma"] ** HZ) * cT * self.value_bound(self.critic(feats_at(slice(-B, None))), v_max)
        loss = -J.mean()

        result = self._actor_vjp(loss, im)
        if im["RefTgts"]:
            result["ref_targets"] = torch.stack(im["RefTgts"])
        with torch.no_grad():
            if not c["no_critic"]:
                X0 = self.critic_input(S0, f0, phase, origin, xi_n, Gs[0][:, :3], Gs[0][:, 3], im["fk0"])
                X = torch.cat((X0.unsqueeze(0), feats_at(slice(None)).view(HZ, B, -1)), 0)
                targets = lambda_return_targets(rews, dones, self.critic(X), c["gamma"], c["lam"]).clamp(max=v_max)
                X, targets, weights, n_bad = finite_critic_batch(X, targets, c_t.detach())
                result.update(X=X, targets=targets, weights=weights)
                term_stats["critic_nonfinite_envs"] = n_bad.float()
            term_means = {k: v.view(HZ, B).mean() for k, v in terms.items()}
            term_means.update(term_stats)
            term_means["jl_soft"] = mdp.joint_violation(S_all[4])[0]
            term_means["jl_hard"] = torch.stack(im["Hard"]).mean()
        return dict(result, loss=loss.detach(), survival=cT.mean().detach(), reward=(r_sum / HZ / mdp.dt).mean(),
                    terms=term_means, c_t=c_t.detach())

    @staticmethod
    def _wait_for_readback(device):
        """Sleep through pending CUDA work before a required host decision."""
        if torch.device(device).type == "cuda":
            ready = torch.cuda.Event(blocking=True)
            ready.record(torch.cuda.current_stream(device))
            ready.synchronize()

    def _policy_step(self, s: dict, h: dict, graph_eta: tuple | None = None):
        c, mdp, dev = self.cfg, self.mdp, self.device
        eta_obs, eta_rew = self.eta()
        self.update_value_bound(eta_rew)
        inputs = {**{"s:" + k: v for k, v in s.items()}, **{"h:" + k: v for k, v in h.items()},
                  "e:obs": torch.tensor(eta_obs, device=dev), "e:rew": torch.tensor(eta_rew, device=dev),
                  "e:vmax": torch.tensor(self.v_max, device=dev)}
        data = self._run_bptt(inputs, self.policy_graph_mode(eta_obs, eta_rew))
        term_stats = {k: v.clone() for k, v in data["terms"].items()}
        if self._policy_mode[1]:
            gn = torch.zeros((), device=dev)
        elif "pods" in data:
            x_all, a_pi_all, grad_a = data["pods"][0]
            c_t = data["c_t"]
            act_scale = mdp.act_scale_j[mdp.act_ids]
            step_rms = float(c.get("pods_step_rms", 0.03)) * self._pods_cosine(float(c.get("pods_step_floor", 0.3)))
            # The positive-row median reads a dynamic number of entries.
            self._wait_for_readback(dev)
            tgt, w_rows, pstats = pods_compute_targets(
                grad_a, a_pi_all, act_scale, float(c.get("pods_clip", 3.0)), step_rms,
                action_bound=0.0, row_weight=c_t.detach(),
                max_delta_rad=float(c.get("pods_max_rad", 0.15)),
            )
            lr_now = float(c.get("pods_lr", 6e-4)) * self._pods_cosine(0.1)
            for pg in self.opt_pods.param_groups:
                pg["lr"] = lr_now
            x_flat = x_all.reshape(-1, x_all.shape[-1])
            y_flat = tgt.reshape(-1, tgt.shape[-1])
            w_flat = w_rows.reshape(-1)
            x_flat, y_flat, w_flat = finite_pods_rows(x_flat, y_flat, w_flat)
            n_tot = x_flat.shape[0]
            mb_n = min(int(c.get("pods_batch", 8192)), n_tot)
            gn = torch.zeros((), device=dev)
            anchor, t_loss = None, torch.zeros((), device=dev)
            if self.teacher is not None:
                anchor = finite_pods_rows(*self.teacher.labels(self, s, x_all, w_rows, data.get("ref_targets")))
                anchor = anchor if len(anchor[0]) else None
            for _ in range(int(c.get("pods_steps", 8))):
                idx = torch.randint(0, n_tot, (mb_n,), device=dev)
                out = self.ac.actor(x_flat.index_select(0, idx))
                err = (out - y_flat[idx]) * act_scale
                wb = w_flat[idx]
                reg_loss = (wb * (err ** 2).mean(-1)).sum() / wb.sum().clamp(min=1.0)
                if anchor is not None:
                    xt, yt, wt = anchor
                    j = torch.randint(0, len(xt), (min(mb_n, len(xt)),), device=dev)
                    t_loss = (wt[j] * (((self.ac.actor(xt[j]) - yt[j]) * act_scale) ** 2).mean(-1)).sum() / wt[j].sum().clamp(min=1.0)
                    reg_loss = reg_loss + float(c["teacher_weight"]) * t_loss
                self.opt_pods.zero_grad(set_to_none=True)
                reg_loss.backward()
                gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
                if torch.isfinite(gn):
                    self.opt_pods.step()
            term_stats.update({
                "pods_clip_frac": torch.tensor(pstats["pods_clip_frac"], device=dev),
                "pods_eta": torch.tensor(pstats["pods_eta"], device=dev),
            })
            if self.teacher is not None:
                term_stats["teacher_rms_rad"] = t_loss.detach().sqrt()
        else:
            gn = self._direct_step(data["actor_grads"])

        v_loss = torch.zeros((), device=dev)
        if not c["no_critic"]:
            v_loss = self._fit_value(self.critic, self.opt_v, data["X"], data["targets"], data["weights"])

        return (data["loss"].clone(), v_loss.detach(), data["reward"].clone(), gn.detach(),
                data["survival"].clone(), term_stats)

    def _critic_epoch(self, batch):
        """The dense, fixed-shape path. The caller checks the norms before accepting the fit."""
        x, y, w, masses = (batch[k] for k in ("x", "y", "w", "masses"))
        norms = []
        n = len(masses)
        for xb, yb, wb, mass in zip(x.chunk(n), y.chunk(n), w.chunk(n), masses, strict=True):
            loss = self._critic_loss(self.critic, xb, yb, wb, mass)
            self.opt_v.zero_grad(set_to_none=False)
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0))
            self.opt_v.step()
        return {"loss": loss.detach(), "finite": torch.isfinite(torch.stack(norms)).all()}

    def _try_critic_graph(self, batch):
        """Save parameters and optimizer state once for the entire deterministic fit.

        If any norm was nonfinite, restore the original tensors in place and
        retry the same shuffled rows eagerly with the per-minibatch guards.
        The fixed ACP critic has no stochastic layers or running statistics.
        """
        state = self.opt_v.state
        if not all(state.get(p) for p in self.critic.parameters()):
            return None  # initialize Adam and Muon lazily on a valid eager minibatch
        tensors = list(self.critic.parameters())
        tensors.extend(t for entry in state.values() for t in entry.values() if torch.is_tensor(t))
        saved = [t.detach().clone() for t in tensors]
        accepted = False
        try:
            ok = batch["masses"].new_ones((), dtype=torch.bool)
            for _ in range(self.cfg["critic_epochs"]):
                result = self._captured_critic(batch)
                ok.logical_and_(result["finite"])
            self._wait_for_readback(ok.device)
            accepted = bool(ok)
            return result["loss"].clone() if accepted else None
        finally:
            if not accepted:
                with torch.no_grad():
                    for dst, src in zip(tensors, saved, strict=True):
                        dst.copy_(src)

    def _fit_value(self, critic, opt, X, targets, weights, *, mixed=False):
        """Shuffle once per window and reuse the same minibatches over all epochs."""
        features = X[:-1].flatten(0, 1)
        n = len(features)
        batches = max(1, self.cfg["critic_minibatches"])
        # Stage 3 includes a partial final batch and logs the mean loss.
        size = math.ceil(n / batches) if mixed else n // batches
        if not size:
            return targets.new_zeros(())
        order = torch.randperm(n, device=X.device)
        if not mixed:
            order = order[:size * batches]
        x = features.index_select(0, order)
        y, w = targets.flatten()[order], weights.flatten()[order]
        # Empty minibatches skip the entire optimizer step including momentum.
        # Survival weights are constant across epochs, so check them together.
        masses = torch.stack([part.sum() for part in w.split(size)])
        return self._fit_minibatches(critic, opt, x, y, w, masses, size, mixed)

    def _fit_minibatches(self, critic, opt, x, y, w, masses, size, mixed):
        active = [i for i, live in enumerate((masses > 0).tolist()) if live]
        graph = self._captured_critic if not mixed and critic is self.critic and opt is self.opt_v else None
        if graph is not None and len(active) == len(masses) and self.cfg["critic_epochs"] > 0:
            loss = self._try_critic_graph({"x": x, "y": y, "w": w, "masses": masses})
            if loss is not None:
                return loss
        reported = y.new_zeros(())
        for _ in range(self.cfg["critic_epochs"]):
            for i in active:
                rows = slice(i * size, (i + 1) * size)
                loss = self._critic_loss(critic, x[rows], y[rows], w[rows], masses[i])
                opt.zero_grad(set_to_none=graph is None or graph.graph is None)
                loss.backward()
                if torch.isfinite(nn.utils.clip_grad_norm_(critic.parameters(), 1.0)):
                    opt.step()
                reported = reported + loss.detach() if mixed else loss.detach()
        return reported / max(1, len(active) * self.cfg["critic_epochs"]) if mixed else reported

    @staticmethod
    def _critic_loss(critic, x, y, w, mass):
        return (w * (critic(x) - y).square()).sum() / mass.clamp_min(1.0)

    def save(self, path: str, infos=None) -> None:
        """Save checkpoint + Nabla sidecar (includes ``opt_pods``, omits unused 37 MB placeholder ``wm``)."""
        super().save(path, infos=infos)
        sidecar = self._sidecar(path)
        ck = torch.load(sidecar, map_location="cpu", weights_only=False)
        ck.pop("wm", None)
        ck.pop("opt_wm", None)
        if self.opt_pods is not None:
            ck["opt_pods"] = self.opt_pods.state_dict()
        torch.save(ck, sidecar)

    def _load_sidecar(self, path: str) -> None:
        """Load sidecar leniently wrt ``wm`` keys and restore ``opt_pods`` when resuming a Nabla checkpoint."""
        ck = torch.load(self._sidecar(path), map_location=self.device, weights_only=False)
        xi_ok = (
            "xi_mean" not in ck
            or (
                torch.allclose(ck["xi_mean"].to(self.device), self.mdp.xi_mean)
                and torch.allclose(ck["xi_scale"].to(self.device), self.mdp.xi_scale)
            )
        )
        if "critic" in ck and xi_ok:
            self.critic.load_state_dict(ck["critic"])
            self.opt_v.load_state_dict(ck["opt_v"])
        if self.opt_pods is not None and "opt_pods" in ck:
            try:
                self.opt_pods.load_state_dict(ck["opt_pods"])
            except Exception as exc:  # noqa: BLE001 - retain compatibility with old optional PODS sidecars
                print(f"[INFO] Skipped loading opt_pods state ({exc})", flush=True)
        self.wall_offset, self.sim_steps = ck.get("wall_time", 0.0), ck.get("sim_steps", 0)
        if self.latent_dec is not None and "latent_dec" in ck:
            self.latent_dec.load_state_dict(ck["latent_dec"])
        if self.planner_trainer is not None and "planner_trainer" in ck:
            self.planner_trainer.load_state_dict(ck["planner_trainer"])
        if self.reset_bins is not None and "motion_names" in ck and xi_ok:
            if "wm" not in ck:
                ck["wm"] = self.wm.state_dict()
                ck["opt_wm"] = self.opt_wm.state_dict()
            super()._load_sidecar(path, ck)  # pass the patched dict: reloading the file would lose the injected wm


class ACPNablaRunner(ACPNablaMixin, ACPRunner):
    """ACP Stage 1 (Track) and Stage 2 (Planner + Tracker) runner powered by NablaEngine exact differentiable physics."""


class ACPStage3NablaRunner(ACPNablaMixin, ACPStage3Runner):
    """ACP Stage 3 (Mixed Reference + Procedural Goal-Reaching, Dual Critics) runner powered by NablaEngine."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cuda:0"):
        # ACPStage3NablaRunner implements imagine_action_noise & bptt_stopgrad_terms in both ref & goal rollouts;
        # bypass ACPStage3Runner's neural-WM-only guard cleanly.
        saved_noise = train_cfg.get("imagine_action_noise", 0.0)
        saved_stopgrad = train_cfg.get("bptt_stopgrad_terms", "")
        train_cfg = dict(train_cfg)
        train_cfg["imagine_action_noise"] = 0.0
        train_cfg["bptt_stopgrad_terms"] = ""
        super().__init__(env, train_cfg, log_dir, device)
        self.cfg["imagine_action_noise"] = saved_noise
        self.cfg["bptt_stopgrad_terms"] = saved_stopgrad

    def setup_training(self) -> None:
        super().setup_training()
        c, dev = self.cfg, self.device
        # Frozen Stage 2 actor snapshot for RLHF-style quadratic KL anchoring (zero GAN, CUDA-graph safe)
        self._s2_actor = None
        self._s2_joint_w = None
        if any(float(c.get(k, 0.0)) > 0.0 for k in ("s2_anchor_weight", "s2_pods_anchor", "s2_trust_rad")):
            self._s2_actor = copy.deepcopy(self.ac.actor).to(dev).eval()
            for p in self._s2_actor.parameters():
                p.requires_grad_(False)
            robot_joints = list(self.unwrapped.scene["robot"].joint_names)
            act_names = [robot_joints[int(i)] for i in self.mdp.act_ids.tolist()]
            up_scale = float(c.get("s2_upper_scale", 2.0))
            jw = [1.0 if any(k in n for k in ("hip", "knee", "ankle")) else up_scale for n in act_names]
            self._s2_joint_w = torch.tensor(jw, dtype=torch.float32, device=dev)
            if self.resume_path is not None:
                side = self._sidecar(self.resume_path)
                if os.path.exists(side):
                    ck = torch.load(side, map_location=dev, weights_only=False)
                    if ck.get("s2_actor") is not None:
                        self._s2_actor.load_state_dict(ck["s2_actor"])
            print(
                f"[stage3-nabla] Stage 2 KL anchor active: bptt_w={float(c.get('s2_anchor_weight', 0.0)):.1f}, "
                f"pods_w={float(c.get('s2_pods_anchor', 0.0)):.2f}, trust={float(c.get('s2_trust_rad', 0.0)):.3f} rad, upper_scale={up_scale:.1f}, "
                f"goal_step_scale={float(c.get('goal_pods_step_scale', 1.0)):.2f}",
                flush=True,
            )
        if c.get("s3_freeze_pol_norm", False):
            self.pol_norm.update = lambda _x: None
        # Optional clean Planner anti-pollution settings (same 5 gates as Stage 3 PPO)
        if self.recorder is not None and (int(c.get("s3_goal_record_start_iter", 0)) > 0 or float(c.get("s3_planner_max_stumble_rate", 1.0)) < 1.0):
            self.recorder.stop_work_at_goal = True
        if self.replay is not None and float(c.get("s3_planner_max_goal_frac", 0.0)) > 0.0:
            self.replay.max_goal_frac = float(c["s3_planner_max_goal_frac"])
        if self.planner_trainer is not None:
            if float(c.get("s3_planner_lr", 0.0)) > 0.0:
                for pg in self.planner_trainer.opt.param_groups:
                    pg["lr"] = float(c["s3_planner_lr"])
            if float(c.get("s3_planner_anchor_coef", 0.0)) > 0.0:
                self.planner_trainer.set_anchor(float(c["s3_planner_anchor_coef"]))
                if self.resume_path is not None:
                    side = self._sidecar(self.resume_path)
                    if os.path.exists(side):
                        ck = torch.load(side, map_location=dev, weights_only=False)
                        if ck.get("planner_anchor") is not None:
                            self.planner_trainer._anchor_params = [t.to(dev) for t in ck["planner_anchor"]]

    def make_recorder(self, pts_shape, pts_dtype):
        if not self.cfg.get("s3_cpu_replay", False):
            return super().make_recorder(pts_shape, pts_dtype)
        from .stage2 import EpisodeRecorder

        return EpisodeRecorder(self.N, "cpu", points_shape=pts_shape, points_dtype=pts_dtype)

    def make_replay(self):
        if not self.cfg.get("s3_cpu_replay", False):
            return super().make_replay()
        from .stage2 import PartitionedReplay

        c = self.cfg
        points = dict(points_shape=self.depth_spec.shape, points_dtype=torch.uint8) if self.planner_is_depth else {}
        return PartitionedReplay(c["planner_replay_capacity"], c["planner_tile_capacity"], "cpu", c["planner_ref_tile_capacity"], **points)

    def recorder_fields(self, progress: torch.Tensor, ctx: dict) -> dict:
        fields = super().recorder_fields(progress, ctx)
        if self.recorder is not None and getattr(self.recorder, "stop_work_at_goal", False):
            from instinct_mj.tasks.acp.mdp import goal as goal_mdp

            fields["stumble_frac"] = goal_mdp.stumbling_links(self.unwrapped).mean(-1) * self.goal_term.flag("stumble").float()
        return fields

    def record_episodes(self, done_ids: torch.Tensor, stats: dict, failed: torch.Tensor | None = None) -> None:
        c = self.cfg
        strict = (
            int(c.get("s3_goal_record_start_iter", 0)) > 0
            or float(c.get("s3_planner_max_stumble_rate", 1.0)) < 1.0
            or float(c.get("s3_planner_min_speed", 0.0)) > 0.0
        )
        if not strict:
            super().record_episodes(done_ids, stats, failed=failed)
            return
        from .stage2 import add_episodes

        episodes = self.recorder.finish(
            done_ids, only_successful=True, failed=failed, any_start=c.get("planner_success_any_start", False)
        )
        allow_goal = self.it >= int(c.get("s3_goal_record_start_iter", 0))
        max_xy = float(c.get("s3_planner_goal_max_xy", 0.35))
        max_stumble = float(c.get("s3_planner_max_stumble_rate", 0.025))
        min_speed = float(c.get("s3_planner_min_speed", 0.25))
        clean_eps = []
        for ep in episodes:
            if not ep.is_goal:
                clean_eps.append(ep)
                continue
            if not allow_goal or ep.failed or ep.min_xy_ok > max_xy or ep.proprio.shape[0] < 15:
                continue
            if ep.stumble_rate > max_stumble:
                continue
            travel_s = max(ep.proprio.shape[0] * self.mdp.dt, 0.2)
            if ep.init_xy >= 1.0 and (ep.init_xy / travel_s) < min_speed:
                continue
            clean_eps.append(ep)
        added = add_episodes(self.replay, clean_eps)
        stats["rec_episodes"].append(float(added["ref_episodes"] + added["goal_episodes"]))
        stats["rec_samples"].append(float(added["samples"]))

    def planner_update(self):
        c = self.cfg
        if self.it < int(c.get("s3_planner_freeze_iters", 0)):
            return None
        if self.replay is not None and self.replay.ref_size < int(c.get("s3_planner_min_ref_samples", 0)):
            return None
        return super().planner_update()

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos=infos)
        sidecar = self._sidecar(path)
        ck = torch.load(sidecar, map_location="cpu", weights_only=False)
        if getattr(self, "_s2_actor", None) is not None:
            ck["s2_actor"] = {k: v.cpu() for k, v in self._s2_actor.state_dict().items()}
        if self.planner_trainer is not None and getattr(self.planner_trainer, "_anchor_params", None) is not None:
            ck["planner_anchor"] = [t.cpu() for t in self.planner_trainer._anchor_params]
        torch.save(ck, sidecar)

    def _imagine_goal(self, s: dict, h: dict) -> dict:
        """Exact differentiable H-step NablaEngine rollout on Stage 3 procedural goal-reaching arena tiles."""
        c, mdp, kin = self.cfg, self.mdp, self.kin
        HZ = self.horizon
        S = unflatten_state(s["s"])
        a_prev, a_prev2, env_idx = s["a_prev"], s["a_prev2"], s["env"]
        xi = self.xi_of(env_idx, s["xi_dyn"])
        xi_n = mdp.normalize_xi(xi)
        com_full = self.nabla._pack_com_and_dr(xi)
        gpos, gyaw = s["goal"][:, :3], s["goal"][:, 3]
        with torch.no_grad():
            B = S[0].shape[0]
            hS = tuple(x.flatten(0, 1) for x in unflatten_state(h["s"]))
            fk = kin.forward(*hS)
            xi_h = xi.unsqueeze(1).expand(-1, ODO_HIST, -1).flatten(0, 1)
            o_hist = mdp.proprio(fk[1][:, PELVIS], fk[3][:, PELVIS], hS[4], hS[5], h["a_prev"].flatten(0, 1), xi_h).view(B, ODO_HIST, -1)
            noise = (2 * torch.rand_like(o_hist) - 1) * mdp.proprio_noise
            o_hist = (o_hist + noise.gather(1, h["slot"].unsqueeze(-1).expand_as(noise)))[:, ODO_HIST - self.hist :]
            lp_hist = fk[2 if mdp.contact_acc_vel else 0].view(B, ODO_HIST, NUM_CONTACT, 3)[:, -2:].transpose(0, 1).contiguous()
            pelvis_hist = mdp.pose_history(fk[0][:, PELVIS].view(B, ODO_HIST, 3), fk[1][:, PELVIS].view(B, ODO_HIST, 3, 3))
            odo_delay, odo_drift = s["odo_delay"], s["odo_drift"]
            no_ref = (torch.zeros(B, NUM_CONTACT, 3, device=self.device), torch.zeros(B, NUM_CONTACT, dtype=torch.bool, device=self.device))
            use_all = torch.ones(B, dtype=torch.bool, device=self.device)
            z = self.encode_depth(s["depth"]).detach() if self.has_depth else None
            zs, z_stride = [z], HZ
            depth_stacks = [s["depth"]] if self.has_depth else None
            if self.has_depth and "depth_ahead" in s:
                z_stride = int(c["imagine_depth_stride"])
                zs += list(self.encode_depth(s["depth_ahead"].flatten(0, 1)).detach().view(B, -1, z.shape[-1]).unbind(1))
                depth_stacks += list(s["depth_ahead"].unbind(1))

        Ss, As, Aps, Aps2, Ls, Pw, Pb, Hard, Fks = [], [], [], [], [], [], [], [], []
        ActorIns, APis, AS2s = [], [], []
        use_pods = bool(c.get("use_pods", True)) and torch.is_grad_enabled()
        delta = torch.zeros((HZ, B, self.mdp.act_ids.numel()), device=self.device, requires_grad=True) if use_pods else None
        cot_clip = float(c.get("cot_clip", 3.0))
        warm = None

        def observe(fk_, hist_, push_):
            bp, bR, _, _ = mdp.base_of(fk_)
            if push_:
                hist_ = mdp.push_pose(hist_, bp, bR)
            ep_, eyaw = mdp.estimated_pose(hist_, odo_delay, odo_drift)
            eR = mdp.yaw_rotation(eyaw)
            return mdp.scan(ep_, eR), mdp.goal_command(ep_, eR, gpos, gyaw), hist_

        fk = self.fk_all(S)
        qpos, qvel = self.nabla.state_to_mj(S)
        for t in range(HZ + 1):
            if t > 0:
                o_hist = self.push(o_hist, S, fk, a_prev, xi)
            Fks.append(fk)
            scan, goal, pelvis_hist = observe(fk, pelvis_hist, t > 0)
            goal_noisy = mdp.noisy_goal(goal)
            d_pl = depth_stacks[min(t // z_stride, len(depth_stacks) - 1)] if self.planner_is_depth else None
            ptgt, pvalid, _ = self._plan(o_hist, scan, goal_noisy, 1.0, depth=d_pl)
            Pw.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), ptgt), pvalid))
            Pb.append((ptgt, pvalid))
            if t == HZ:
                break
            Aps.append(a_prev), Aps2.append(a_prev2)
            obs = self.assemble(o_hist, scan, *no_ref, goal_noisy, (use_all, ptgt))
            x_in = self.normalize_non_depth(obs)
            if self.has_depth:
                x_in = torch.cat((x_in, zs[min(t // z_stride, len(zs) - 1)]), -1)
            a_pi = self.ac.actor(x_in)
            if self._s2_actor is not None:
                with torch.no_grad():
                    AS2s.append(self._s2_actor(x_in))
            a_exec = a_pi + c["imagine_action_noise"] * torch.randn_like(a_pi) if c["imagine_action_noise"] > 0 else a_pi
            if delta is not None:
                a = clip_rows_to_median(a_exec, cot_clip) + delta[t]  # official order: noise -> cotangent clip -> + d
                ActorIns.append(x_in.detach())
                APis.append(a_pi.detach())
            else:
                a = clip_rows_to_median(a_exec, cot_clip)
            qpos, qvel, S, fk, logits, hard, warm = self.nabla.step_mj(qpos, qvel, a, a_prev, xi, warm=warm, com_full=com_full)
            a_prev2, a_prev = a_prev, a
            Ss.append(S), As.append(a), Ls.append(logits), Hard.append(hard.detach())

        return {
            "S0": unflatten_state(s["s"]), "S": S, "Ss": Ss, "As": As, "Aps": Aps, "Aps2": Aps2,
            "Ls": Ls, "Pw": Pw, "Pb": Pb, "Hard": Hard, "Fks": Fks,
            "lp_hist": lp_hist, "ep0": s["ep_step"].float(), "xi": xi, "xi_n": xi_n,
            "gpos": gpos, "gyaw": gyaw, "tile": s["tile"],
            "f0": s["f"], "phase": s["phase"], "origin": s["origin"], "contact_prev0": s["contact_prev"],
            "delta": delta, "ActorIns": ActorIns, "APis": APis, "AS2s": AS2s,
        }

    def _fit_critic_weighted(self, critic, opt, X: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Survival-weighted critic fit over complete minibatches (excludes post-failure frames)."""
        X, targets, weights, self._critic_nonfinite_envs = finite_critic_batch(X, targets, weights)
        return self._fit_value(critic, opt, X, targets, weights, mixed=True)

    def _bptt(self, x):
        warm = bool(self._policy_mode[0])
        c, mdp, dev, HZ = self.cfg, self.mdp, self.device, self.horizon
        B_g = int(c["pi_batch"] * c["pi_goal_fraction"])
        B_m = c["pi_batch"] - B_g
        pick = lambda prefix: {k[len(prefix):]: v for k, v in x.items() if k.startswith(prefix)}
        s_m, h_m, s_g, h_g = pick("sm:"), pick("hm:"), pick("sg:"), pick("hg:")
        v_max, v_max_goal = x["e:vmax"], x["e:vmax_goal"]
        im_m = self._imagine(s_m, h_m, (x["e:obs"], x["e:rew"], 2))
        with torch.set_grad_enabled(not warm):
            im_g = self._imagine_goal(s_g, h_g)
            ret_g = self._return_goal(im_g, B_g, v_max_goal, graph=True)
        ret_m = self._return_ref(im_m, B_m, v_max, graph=True)

        # Compute survival weights c_t for PODS and critic fitting
        alive_m = torch.cumprod(1 - ret_m["dones"], 0)
        c_t_m = torch.cat((torch.ones(1, B_m, device=dev), alive_m[:-1]), 0)
        alive_g = torch.cumprod(1 - ret_g["dones"], 0)
        c_t_g = torch.cat((torch.ones(1, B_g, device=dev), alive_g[:-1]), 0)

        # Add pre-termination margin penalty consistently to BOTH ref actor return J AND ref critic rewards rews!
        if float(c.get("term_penalty", 0.5)) > 0.0:
            flat_fk_m = tuple(torch.stack([F_[i] for F_ in im_m["Fk"]]).flatten(0, 1) for i in range(4))
            f_flat_m = torch.stack(im_m["Fs"]).flatten(0, 1)
            origin_rep_m = im_m["origin"].unsqueeze(0).expand(HZ, *im_m["origin"].shape).flatten(0, 1)
            tp_m = self._acp_term_penalty(flat_fk_m, f_flat_m, origin_rep_m).view(HZ, B_m)
            disc = c["gamma"] ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
            ret_m["J"] = ret_m["J"] + (disc * c_t_m.detach() * tp_m).sum(0)
            ret_m["rews"] = ret_m["rews"] + tp_m.detach()
            ret_m["terms"]["term_pen"] = (tp_m / mdp.dt).detach().mean()

        # RLHF-style quadratic KL anchor in goal BPTT return (convex, differentiable, zero GAN)
        s2_w = float(c.get("s2_anchor_weight", 0.0))
        if s2_w > 0.0 and self._s2_actor is not None and im_g["AS2s"]:
            act_scale = mdp.act_scale_j[mdp.act_ids]
            a_g_all = torch.stack(im_g["As"])       # (HZ, B_g, 23) differentiable wrt delta!
            a_s2_all = torch.stack(im_g["AS2s"])    # (HZ, B_g, 23) detached Stage 2 natural-motion anchor
            diff_rad = (a_g_all - a_s2_all) * act_scale
            pen_g = -s2_w * mdp.dt * (self._s2_joint_w * diff_rad.square()).mean(-1)  # (HZ, B_g)
            disc = c["gamma"] ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
            ret_g["J"] = ret_g["J"] + (disc * c_t_g.detach() * pen_g).sum(0)
            ret_g["rews"] = ret_g["rews"] + pen_g.detach()
            ret_g["terms"]["s2_anchor"] = (pen_g / mdp.dt).detach().mean()
            ret_g["terms"]["s2_rad"] = diff_rad.detach().square().mean().sqrt()

        std_m, std_g = self._scale(ret_m["J"], x["rs:prev"][0], x["rs:has"][0]), self._scale(ret_g["J"], x["rs:prev"][1], x["rs:has"][1])
        J_m = ret_m["J"] / std_m
        J_g = ret_g["J"] / std_g
        loss = -(J_m.sum() / B_m) if warm else -(J_m.sum() + J_g.sum()) / (B_m + B_g)

        result = self._actor_vjp(loss, im_m) if warm else self._actor_vjp(loss, im_m, im_g)
        with torch.no_grad():
            ret_m["terms"]["jl_soft"] = mdp.joint_violation(ret_m["S_all"][4])[0]
            ret_m["terms"]["jl_hard"] = ret_m["hard"]
        del ret_m["S_all"]
        for ret in (ret_m, ret_g):
            del ret["J"]
        return dict(result, ref=ret_m, goal=ret_g, cm=c_t_m, cg=c_t_g, loss=loss.detach(),
                    std_m=std_m, std_g=std_g, J_m=J_m.detach(), J_g=J_g.detach())

    def _policy_step(self, x: dict, warm: bool, graph: bool = False) -> dict:
        """Run mixed BPTT, then update the actor and both critics outside capture."""
        c, mdp, dev, HZ = self.cfg, self.mdp, self.device, self.horizon
        B_g = int(c["pi_batch"] * c["pi_goal_fraction"])
        B_m = c["pi_batch"] - B_g
        v_max, v_max_goal = x["e:vmax"], x["e:vmax_goal"]
        data = self._run_bptt(x, self.policy_graph_mode(warm))
        ret_m, ret_g = data["ref"], data["goal"]
        c_t_m, c_t_g = data["cm"], data["cg"]
        std_m, std_g = data["std_m"], data["std_g"]
        J_m, J_g, loss = data["J_m"], data["J_g"], data["loss"]
        pods_log: dict[str, torch.Tensor] = {}
        if self._policy_mode[1]:
            gn = torch.zeros((), device=dev)
        elif "pods" in data:
            act_scale = mdp.act_scale_j[mdp.act_ids]
            step_rms = float(c.get("pods_step_rms", 0.015)) * self._pods_cosine(float(c.get("pods_step_floor", 0.25)))
            pods_clip = float(c.get("pods_clip", 3.0))
            max_rad = float(c.get("pods_max_rad", 0.15))
            x_m, a_pi_m, grad_m = data["pods"][0]
            if warm:
                tgt, w_rows, pstats_m = pods_compute_targets(
                    grad_m, a_pi_m, act_scale, pods_clip, step_rms,
                    action_bound=0.0, row_weight=c_t_m.detach(), max_delta_rad=max_rad,
                )
                x_all = x_m
                pods_log["ref/pods_clip_frac"] = torch.tensor(pstats_m["pods_clip_frac"], device=dev)
                pods_log["ref/pods_eta"] = torch.tensor(pstats_m["pods_eta"], device=dev)
            else:
                # Separate-regime PODS: normalize ref and goal independently to the same physical step_rms so
                # sparse goal-reaching gradients are never drowned out by dense reference-tracking gradients!
                x_g, a_pi_g, grad_g = data["pods"][1]
                tgt_m, w_m, pstats_m = pods_compute_targets(
                    grad_m, a_pi_m, act_scale, pods_clip, step_rms,
                    action_bound=0.0, row_weight=c_t_m.detach(), max_delta_rad=max_rad,
                )
                g_step_rms = step_rms * float(c.get("goal_pods_step_scale", 1.0))
                tgt_g, w_g, pstats_g = pods_compute_targets(
                    grad_g, a_pi_g, act_scale, pods_clip, g_step_rms,
                    action_bound=0.0, row_weight=c_t_g.detach(), max_delta_rad=max_rad,
                )
                wm_norm = w_m / w_m.sum().clamp(min=1.0) * (1.0 - float(c["pi_goal_fraction"])) * (HZ * (B_m + B_g))
                wg_norm = w_g / w_g.sum().clamp(min=1.0) * float(c["pi_goal_fraction"]) * (HZ * (B_m + B_g))
                x_all = torch.cat((x_m, x_g), dim=1)
                tgt = torch.cat((tgt_m, tgt_g), dim=1)
                w_rows = torch.cat((wm_norm, wg_norm), dim=1)
                pods_log["ref/pods_clip_frac"] = torch.tensor(pstats_m["pods_clip_frac"], device=dev)
                pods_log["ref/pods_eta"] = torch.tensor(pstats_m["pods_eta"], device=dev)
                pods_log["goal/pods_clip_frac"] = torch.tensor(pstats_g["pods_clip_frac"], device=dev)
                pods_log["goal/pods_eta"] = torch.tensor(pstats_g["pods_eta"], device=dev)
                pods_log["goal/pods_grad_ratio"] = torch.tensor(
                    pstats_g["pods_med_norm"] / max(pstats_m["pods_med_norm"], 1e-12), device=dev
                )
            trust = float(c.get("s2_trust_rad", 0.0))
            if self._s2_actor is not None:
                with torch.no_grad():
                    a_s2 = self._s2_actor(x_all)
                    dev_rad = (torch.cat([p[1] for p in data["pods"][: 1 if warm else 2]], dim=1) - a_s2) * act_scale
                    pods_log["s2/dev_rms_rad"] = dev_rad.square().mean().sqrt()
                    if trust > 0.0:
                        box = trust / (self._s2_joint_w * act_scale)
                        inside = a_s2 + (tgt - a_s2).clamp(-box, box)
                        pods_log["s2/clamped_frac"] = (inside != tgt).float().mean()
                        tgt = inside
            lr_now = float(c.get("pods_lr", 2.5e-4)) * self._pods_cosine(0.1)
            for pg in self.opt_pods.param_groups:
                pg["lr"] = lr_now
            x_flat = x_all.reshape(-1, x_all.shape[-1])
            y_flat = tgt.reshape(-1, tgt.shape[-1])
            w_flat = w_rows.reshape(-1)
            x_flat, y_flat, w_flat = finite_pods_rows(x_flat, y_flat, w_flat)
            n_tot = x_flat.shape[0]
            mb_n = min(int(c.get("pods_batch", 8192)), n_tot)
            gn = torch.zeros((), device=dev)
            s2_pods_w = float(c.get("s2_pods_anchor", 0.0))
            for _ in range(int(c.get("pods_steps", 8))):
                idx = torch.randint(0, n_tot, (mb_n,), device=dev)
                xb = x_flat.index_select(0, idx)
                out_a = self.ac.actor(xb)
                err = (out_a - y_flat[idx]) * act_scale
                wb = w_flat[idx]
                reg_loss = (wb * (err ** 2).mean(-1)).sum() / wb.sum().clamp(min=1.0)
                if s2_pods_w > 0.0 and self._s2_actor is not None:
                    with torch.no_grad():
                        a_s2_b = self._s2_actor(xb)
                    anc = (self._s2_joint_w * ((out_a - a_s2_b) * act_scale).square()).mean(-1)
                    reg_loss = reg_loss + s2_pods_w * (wb * anc).sum() / wb.sum().clamp(min=1.0)
                self.opt_pods.zero_grad(set_to_none=True)
                reg_loss.backward()
                gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
                if torch.isfinite(gn):
                    self.opt_pods.step()
        else:
            gn = self._direct_step(data["actor_grads"])

        v_loss = vg_loss = torch.zeros((), device=dev)
        if not c["no_critic"]:
            v_loss = self._fit_critic_weighted(
                self.critic, self.opt_v, ret_m["X"],
                self._gae_targets(self.critic, ret_m["X"], ret_m["rews"], ret_m["dones"], v_max),
                c_t_m.detach(),
            )
            vg_loss = self._fit_critic_weighted(
                self.critic_goal, self.opt_vg, ret_g["X"],
                self._gae_targets(self.critic_goal, ret_g["X"], ret_g["rews"], ret_g["dones"], v_max_goal),
                c_t_g.detach(),
            )

        term_means = dict(ret_m["terms"])
        if pods_log:
            term_means.update(pods_clip_frac=pods_log["ref/pods_clip_frac"], pods_eta=pods_log["ref/pods_eta"])
        r_comb = (ret_m["reward"] * B_m + ret_g["reward"] * B_g) / (B_m + B_g)
        log = {
            "goal/imagination_reward": ret_g["reward"], "goal/imagination_survival": ret_g["survival"],
            "goal/vfs_loss": vg_loss, "goal/return_std": std_g, "ref/return_std": std_m,
            "goal/return_mean": J_g.detach().mean(), "ref/return_mean": J_m.detach().mean(),
            **pods_log, **ret_g["terms"],
        }
        metrics = {
            "pi": loss.detach(), "v": v_loss, "ir": r_comb, "gn": gn.detach(), "surv": ret_m["survival"],
            "rs": torch.stack((std_m, std_g)).detach(),
            **{"t:" + k: t for k, t in term_means.items()}, **{"l:" + k: t for k, t in log.items()},
        }
        return {k: v.clone() for k, v in metrics.items()}
