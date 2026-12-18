"""NablaEngine differentiable physics runners for ALL THREE stages of ACP:

  * Stage 1 (Track): ``ACPNablaRunner`` (``Instinct-ACP-Track-Nabla-G1-v1`` / Depth variant)
  * Stage 2 (Planner + Tracker annealing): ``ACPNablaRunner`` (``Instinct-ACP-Stage2-Nabla-G1-v1`` / Depth variant)
  * Stage 3 (Mixed reference + procedural goal-reaching, dual critics): ``ACPStage3NablaRunner``
    (``Instinct-ACP-Stage3-Nabla-G1-v1`` / Depth variant)

Design:
  * Reuses 100% of ``ACPRunner`` / ``ACPStage3Runner`` infrastructure: real ``mjwarp`` collection,
    ``ACPMDP`` / ``ACPStage3MDP`` rewards & terminations, ``ReturnSampler`` adaptive bins,
    ``EpisodeRecorder`` + hindsight labeling + ``PartitionedReplay`` + ``AttentionContactPlanner``
    + ``PlannerTrainer``, Stage 2 ``eta_obs`` / ``eta_rew`` schedules, Stage 3 dual critics (``Vm``
    + ``Vfs``), separate return normalization, ``StumbleHead``, and ``OnPolicyRunner`` / ONNX export.
  * Replaces ONLY the learned neural world model with ``ACPNablaPhysics`` (exact GPU-differentiable
    MuJoCo physics via ``NablaEngine``) + NablaMimic median-relative per-sample action cotangent
    clipping (``clip_rows_to_median``) at every step of the ``H``-step BPTT rollout.
  * Zero world model training (``wm_only_iters=0``, ``wm_batches=1`` no-op except Stage 3's
    lightweight ``StumbleHead`` and optional depth-encoder reconstruction).
  * Fully compatible with Stage 1 -> Stage 2 -> Stage 3 checkpoint chaining (``--agent.load-run``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from instinct_mj.rl.nablamimic.ops import clip_rows_to_median, pods_compute_targets
from instinct_mj.rl.supermimic.mdp import unflatten_state

from .mdp import ODO_HIST, targets_to_world
from .motion import NUM_CONTACT, PELVIS
from .nabla_physics import ACPNablaPhysics
from .runner import ACPRunner, advance_reference_frame, lambda_return_targets
from .stage3_runner import ACPStage3Runner


@dataclass(kw_only=True)
class ACPNablaCfg:
    """Additional hyperparameters mixed into ACP runner configs for NablaEngine physics."""

    nabla_artifact: str = ""
    """Path to prebuilt ACP NablaEngine meta/artifact .json (empty = auto-discover cache)."""
    nabla_terrain_resolution: float = 0.04
    """Heightfield tile resolution [m] uploaded to NablaEngine (default 0.04)."""
    nabla_iterations: int = 10
    """Newton contact solver iterations per substep (default 10)."""
    nabla_substeps: int = 4
    """Physics substeps per control step (default 4, 4 x 5 ms = 20 ms)."""
    nabla_normal: int = 3
    """Adjoint normal-derivative mode (default 3: full analytic normal derivative)."""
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


class ACPNablaMixin:
    """Mixin swapping ``ACPRunner`` / ``ACPStage3Runner``'s neural world model for ``ACPNablaPhysics``."""

    policy_graph_capable = False  # NablaEngine already executes as a fused CUDA megakernel

    def setup_training(self) -> None:
        # Disable neural-WM CUDA graphs & warmup before delegating to ACPRunner/ACPStage3Runner setup_training
        self.cfg["cuda_graph_wm"] = False
        self.cfg["cuda_graph_policy"] = False
        self.cfg["wm_only_iters"] = 0
        self.cfg["wm_batches"] = 1
        # Initialize opt_pods BEFORE super().setup_training() so _load_sidecar() can restore its state cleanly
        if self.cfg.get("use_pods", True):
            self.opt_pods = torch.optim.Adam(self.ac.actor.parameters(), lr=float(self.cfg.get("pods_lr", 6e-4)))
        else:
            self.opt_pods = None
        super().setup_training()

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
            contact_threshold=float(self.reader.contact_threshold),
            contact_temp=self.cfg.get("nabla_contact_temp", 2.0),
            device=self.device,
        )

        # Skip WM input normalizer work during collect() (save GPU time, zero WM needed)
        _zero_wm_in = torch.zeros(1, self.wm.in_dim, device=self.device)
        self.sim_stats = lambda *args, **kwargs: _zero_wm_in
        self.wm.in_norm.update = lambda *args, **kwargs: None

        # Freeze unused placeholder neural WM weights
        for p_ in self.wm.parameters():
            p_.requires_grad_(False)
        self._last_cot_stats: list = []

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
        h_z = float(mdp.tp["base_pos_too_far"]["distance_threshold"])
        h_pg = float(mdp.tp["base_pg_too_far"]["projected_gravity_threshold"])
        h_xy = float(mdp.tp["base_xy_too_far"]["distance_threshold"])
        h_f = float(mdp.tp["foot_pos_too_far"]["distance_threshold"])

        def _huber_quad(x: torch.Tensor) -> torch.Tensor:
            # Quadratic for x <= 2 (value <= 4), linear continuation for x > 2 so severe errors keep corrective gradient
            return torch.where(x <= 2.0, x * x, 4.0 * x - 4.0)

        pen = (
            _huber_quad(torch.relu(e_z - 0.6 * h_z) / max(0.4 * h_z, 1e-3))
            + _huber_quad(torch.relu(e_pg - 0.6 * h_pg) / max(0.4 * h_pg, 1e-3))
            + _huber_quad(torch.relu(e_xy - 0.6 * h_xy) / max(0.4 * h_xy, 1e-3))
            + _huber_quad(torch.relu(e_foot - 0.6 * h_f) / max(0.4 * h_f, 1e-3))
        )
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
        gpos, gyaw, gt = s["goal"][:, :3], s["goal"][:, 3], s["goal"][:, 4]
        if graph_eta is None:
            eta_obs, eta_rew = self.eta()
            use_planner = self.planner is not None and (eta_obs > 0 or eta_rew > 0)
            plan_rew = eta_rew > 0
        else:
            eta_obs, eta_rew, mode = graph_eta
            use_planner, plan_rew = mode >= 1, mode >= 2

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

        ep0 = s["ep_step"].float()
        S0, f0 = S, f
        eps_rep = c["imagine_ref_replay_eps"]
        cot_clip = float(c.get("cot_clip", 3.0))
        cot_stats: list = []
        self._last_cot_stats = cot_stats

        Su, Reps = [], []
        clip_end = self.motion.clip_end[self.motion.clip_id[f0]]
        Ss, As, Aps, Aps2, Fs, Ls, Gs, Ptgt, Hard = [], [], [], [], [], [], [], [], []
        ActorIns, APis = [], []
        use_pods = bool(c.get("use_pods", True)) and torch.is_grad_enabled()
        delta = torch.zeros((HZ, B, self.mdp.act_ids.numel()), device=self.device, requires_grad=True) if use_pods else None
        fk = fk0 = self.fk_all(S)
        Fk, Fkc = [], []
        qpos, qvel = self.nabla.state_to_mj(S)
        warm = None

        for t in range(HZ):
            if t > 0:
                o_hist = self.push(o_hist, S, fk, a_prev, xi)
            Aps.append(a_prev), Aps2.append(a_prev2)
            bp, bR, bw, scan, tgt, valid, goal, gpos, gyaw, gt, pelvis_hist = self.observe(
                fk, f, phase, origin, gpos, gyaw, gt, pelvis_hist, odo_delay, odo_drift, t > 0
            )
            Gs.append(torch.cat((gpos, gyaw.unsqueeze(-1), gt.unsqueeze(-1)), -1))
            choice = None
            goal_noisy = mdp.noisy_goal(goal)
            if use_planner:
                ptgt, pvalid, use = self._plan(o_hist, scan, goal_noisy, eta_obs, observation_only=not plan_rew and graph_eta is None)
                Ptgt.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), ptgt), pvalid))
                choice = (use, ptgt)
            obs = self.assemble(o_hist, scan, tgt, valid, goal_noisy, choice)
            x_in = self.normalize_non_depth(obs)
            if self.has_depth:
                x_in = torch.cat((x_in, z.detach()), -1)
            a_pi = self.ac.actor(x_in)
            a_exec = a_pi + c["imagine_action_noise"] * torch.randn_like(a_pi) if c["imagine_action_noise"] > 0 else a_pi
            if delta is not None:
                # Forward physics uses noisy a_exec (randomized smoothing), PODS anchors targets on CLEAN a_pi!
                a = a_exec + delta[t]
                ActorIns.append(x_in.detach())
                APis.append(a_pi.detach())
            else:
                a = clip_rows_to_median(a_exec, cot_clip, cot_stats)

            # Exact differentiable MuJoCo physics step via NablaEngine (no redundant mat<->quat roundtrips!)
            qpos, qvel, S, fk, logits, hard, warm = self.nabla.step_mj(qpos, qvel, a, a_prev, xi, warm=warm)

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
            bp, bR, bw, scan, tgt, valid, goal, _, _, _, pelvis_hist = self.observe(
                fk, f, phase, origin, gpos, gyaw, gt, pelvis_hist, odo_delay, odo_drift, True
            )
            ptgt, pvalid, _ = self._plan(o_hist, scan, mdp.noisy_goal(goal), eta_obs)
            Ptgt.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), ptgt), pvalid))

        return {
            "S0": S0, "f0": f0, "S": S, "f": f, "phase": phase, "origin": origin, "xi": xi, "xi_n": xi_n,
            "Ss": Ss, "As": As, "Aps": Aps, "Aps2": Aps2, "Fs": Fs, "Ls": Ls, "Gs": Gs, "Ptgt": Ptgt,
            "Hard": Hard, "lp_hist": lp_hist, "ep0": ep0, "eta_rew": eta_rew, "plan_rew": plan_rew,
            "Su": Su, "Reps": Reps, "fk0": fk0, "Fk": Fk, "Fkc": Fkc,
            "delta": delta, "ActorIns": ActorIns, "APis": APis,
        }

    def _policy_step(self, s: dict, h: dict, graph_eta: tuple | None = None):
        """NablaMimic / NablaPO policy update: exact NablaEngine BPTT + term_penalty + clean PODS + survival-weighted critic."""
        c, mdp, dev = self.cfg, self.mdp, self.device
        B, HZ = c["pi_batch"], self.horizon
        use_pods = bool(c.get("use_pods", True))
        frozen = (self.wm, self.critic, *([self.term_head] if self.term_head is not None else []))
        for m_ in frozen:
            for p_ in m_.parameters():
                p_.requires_grad_(False)
        if use_pods:
            for p_ in self.ac.actor.parameters():
                p_.requires_grad_(False)

        im = self._imagine(s, h, None)
        self.update_value_bound(float(im["eta_rew"]))
        v_max = self.v_max

        S0, f0, S, f, phase, origin, xi, xi_n = im["S0"], im["f0"], im["S"], im["f"], im["phase"], im["origin"], im["xi"], im["xi_n"]
        Ss, As, Aps, Aps2, Fs, Ls, Gs = im["Ss"], im["As"], im["Aps"], im["Aps2"], im["Fs"], im["Ls"], im["Gs"]
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731
        rep = lambda x: x.unsqueeze(0).expand(HZ, *x.shape).flatten(0, 1)  # noqa: E731
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        replay = c["imagine_ref_replay_eps"] > 0
        Sc = im["Su"] if replay else Ss
        S_cont = tuple(flat([St[i] for St in Sc]) for i in range(6))
        flat_fk = lambda fks: tuple(torch.stack([F[i] for F in fks]).flatten(0, 1) for i in range(4))  # noqa: E731
        fk_all, fk_cont = flat_fk(im["Fk"]), flat_fk(im["Fkc"])
        planned = None
        if im["Ptgt"] and im["plan_rew"]:
            planned = (torch.stack([p[0] for p in im["Ptgt"][1:]]).flatten(0, 1), torch.stack([p[1] for p in im["Ptgt"][1:]]).flatten(0, 1))
        eta_rew = torch.tensor(im["eta_rew"], device=dev) if im["plan_rew"] else None
        qd_start = torch.cat((S0[5].unsqueeze(0), torch.stack([St[5] for St in Sc[:-1]])), 0).flatten(0, 1)
        f_flat, origin_rep = flat(Fs), rep(origin)
        r, d, terms = self.reward_term(
            S_all, qd_start, f_flat, rep(phase), origin_rep, flat(As), flat(Aps), flat(Aps2), rep(xi), flat(Ls),
            im["lp_hist"], im["ep0"], planned, eta_rew, HZ, fk_all,
        )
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
        alive = torch.cumprod(1 - d, 0)
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
        disc = c["gamma"] ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
        J = (disc * c_t * r).sum(0)
        cT = alive[-1]
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        if not c["no_critic"]:
            J = J + (c["gamma"] ** HZ) * cT * self.value_bound(self.critic(feats_at(slice(-B, None))), v_max)
        loss = -J.mean()

        if use_pods and im["delta"] is not None:
            grad_a = torch.autograd.grad(loss, im["delta"])[0]
            for p_ in self.ac.actor.parameters():
                p_.requires_grad_(True)
            x_all = torch.stack(im["ActorIns"], 0)  # (HZ, B, D)
            a_pi_all = torch.stack(im["APis"], 0)  # (HZ, B, nu)
            act_scale = mdp.act_scale_j[mdp.act_ids]
            step_rms = float(c.get("pods_step_rms", 0.03)) * self._pods_cosine(float(c.get("pods_step_floor", 0.3)))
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
            n_tot = x_flat.shape[0]
            mb_n = min(int(c.get("pods_batch", 8192)), n_tot)
            gn = torch.zeros((), device=dev)
            for _ in range(int(c.get("pods_steps", 8))):
                idx = torch.randint(0, n_tot, (mb_n,), device=dev)
                out = self.ac.actor(x_flat[idx])
                err = (out - y_flat[idx]) * act_scale
                wb = w_flat[idx]
                reg_loss = (wb * (err ** 2).mean(-1)).sum() / wb.sum().clamp(min=1.0)
                self.opt_pods.zero_grad(set_to_none=True)
                reg_loss.backward()
                gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
                if torch.isfinite(gn):
                    self.opt_pods.step()
            term_stats.update({
                "pods_clip_frac": torch.tensor(pstats["pods_clip_frac"], device=dev),
                "pods_eta": torch.tensor(pstats["pods_eta"], device=dev),
            })
        else:
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
            nn.utils.clip_grad_value_(self.ac.actor.parameters(), 0.1)
            if torch.isfinite(gn):
                self.opt_pi.step()

        for m_ in frozen:
            if m_ is self.wm:
                continue
            for p_ in m_.parameters():
                p_.requires_grad_(True)

        v_loss = torch.zeros((), device=dev)
        if not c["no_critic"]:
            with torch.no_grad():
                X0 = self.critic_input(S0, f0, phase, origin, xi_n, Gs[0][:, :3], Gs[0][:, 3], im["fk0"])
                X = torch.cat((X0.unsqueeze(0), (feats_at(slice(None)) if X1 is None else X1.detach()).view(HZ, B, -1)), 0)
                V = self.critic(X)
                targets = lambda_return_targets(rews, dones, V, c["gamma"], c["lam"]).clamp(max=v_max)
            Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
            Wf = c_t.detach().reshape(-1)  # survival-weighted critic fit (exclude post-failure frames!)
            n = Xf.shape[0]
            mb = n // c["critic_minibatches"]
            perm = torch.randperm(n, device=dev)
            for _ in range(c["critic_epochs"]):
                for i in range(c["critic_minibatches"]):
                    idx = perm[i * mb : (i + 1) * mb]
                    wb = Wf[idx]
                    v_loss = (wb * ((self.critic(Xf[idx]) - Yf[idx]) ** 2)).sum() / wb.sum().clamp(min=1.0)
                    self.opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                    self.opt_v.step()

        term_means = {k: v.detach().view(HZ, B).mean() for k, v in terms.items()}
        term_means.update(term_stats)
        with torch.no_grad():
            term_means["jl_soft"] = mdp.joint_violation(S_all[4])[0]
            term_means["jl_hard"] = torch.stack(im["Hard"]).mean()
        return loss.detach(), v_loss.detach(), (r_sum / HZ / mdp.dt).mean(), gn.detach(), cT.mean().detach(), term_means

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
            except Exception as exc:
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
            super()._load_sidecar(path)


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

    def _imagine_goal(self, s: dict, h: dict) -> dict:
        """Exact differentiable H-step NablaEngine rollout on Stage 3 procedural goal-reaching arena tiles."""
        c, mdp, kin = self.cfg, self.mdp, self.kin
        HZ = self.horizon
        S = unflatten_state(s["s"])
        a_prev, a_prev2, env_idx = s["a_prev"], s["a_prev2"], s["env"]
        xi = self.xi_of(env_idx, s["xi_dyn"])
        xi_n = mdp.normalize_xi(xi)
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

        Ss, As, Aps, Aps2, Ls, Pw, Pb, Hard, Fks = [], [], [], [], [], [], [], [], []
        ActorIns, APis = [], []
        use_pods = bool(c.get("use_pods", True)) and torch.is_grad_enabled()
        delta = torch.zeros((HZ, B, self.mdp.act_ids.numel()), device=self.device, requires_grad=True) if use_pods else None
        cot_clip = float(c.get("cot_clip", 3.0))
        cot_stats: list = []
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
            ptgt, pvalid, _ = self._plan(o_hist, scan, goal_noisy, 1.0)
            Pw.append((targets_to_world(*mdp.estimated_pose(pelvis_hist, odo_delay, odo_drift), ptgt), pvalid))
            Pb.append((ptgt, pvalid))
            if t == HZ:
                break
            Aps.append(a_prev), Aps2.append(a_prev2)
            obs = self.assemble(o_hist, scan, *no_ref, goal_noisy, (use_all, ptgt))
            x_in = self.normalize_non_depth(obs)
            if self.has_depth:
                x_in = torch.cat((x_in, z.detach()), -1)
            a_pi = self.ac.actor(x_in)
            a_exec = a_pi + c["imagine_action_noise"] * torch.randn_like(a_pi) if c["imagine_action_noise"] > 0 else a_pi
            if delta is not None:
                a = a_exec + delta[t]
                ActorIns.append(x_in.detach())
                APis.append(a_pi.detach())
            else:
                a = clip_rows_to_median(a_exec, cot_clip, cot_stats)
            qpos, qvel, S, fk, logits, hard, warm = self.nabla.step_mj(qpos, qvel, a, a_prev, xi, warm=warm)
            a_prev2, a_prev = a_prev, a
            Ss.append(S), As.append(a), Ls.append(logits), Hard.append(hard.detach())

        return {
            "S0": unflatten_state(s["s"]), "S": S, "Ss": Ss, "As": As, "Aps": Aps, "Aps2": Aps2,
            "Ls": Ls, "Pw": Pw, "Pb": Pb, "Hard": Hard, "Fks": Fks,
            "lp_hist": lp_hist, "ep0": s["ep_step"].float(), "xi": xi, "xi_n": xi_n,
            "gpos": gpos, "gyaw": gyaw, "tile": s["tile"],
            "f0": s["f"], "phase": s["phase"], "origin": s["origin"], "contact_prev0": s["contact_prev"],
            "delta": delta, "ActorIns": ActorIns, "APis": APis,
        }

    def _fit_critic_weighted(self, critic, opt, X: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Survival-weighted critic fit over complete minibatches (excludes post-failure frames)."""
        c, dev = self.cfg, self.device
        Xf, Yf, Wf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1), weights.reshape(-1)
        n = Xf.shape[0]
        n_mb = max(1, int(c["critic_minibatches"]))
        mb = max(1, (n + n_mb - 1) // n_mb)
        loss_sum = torch.zeros((), device=dev)
        steps = 0
        perm = torch.randperm(n, device=dev)
        for _ in range(c["critic_epochs"]):
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                wb = Wf[idx]
                v_loss = (wb * ((critic(Xf[idx]) - Yf[idx]) ** 2)).sum() / wb.sum().clamp(min=1.0)
                opt.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
                loss_sum = loss_sum + v_loss.detach()
                steps += 1
        return loss_sum / max(steps, 1)

    def _policy_step(self, x: dict, warm: bool, graph: bool = False) -> dict:
        """Stage 3 NablaEngine mixed reference + goal-reaching update with clean PODS + dual survival-weighted critics."""
        c, mdp, dev, HZ = self.cfg, self.mdp, self.device, self.horizon
        B_g = int(c["pi_batch"] * c["pi_goal_fraction"])
        B_m = c["pi_batch"] - B_g
        use_pods = bool(c.get("use_pods", True))
        pick = lambda prefix: {k[len(prefix):]: v for k, v in x.items() if k.startswith(prefix)}  # noqa: E731
        s_m, h_m, s_g, h_g = pick("sm:"), pick("hm:"), pick("sg:"), pick("hg:")
        v_max, v_max_goal = x["e:vmax"], x["e:vmax_goal"]
        frozen = (self.wm, self.critic, self.critic_goal, self.stumble_head, *([self.term_head] if self.term_head is not None else []))
        for m_ in frozen:
            for p_ in m_.parameters():
                p_.requires_grad_(False)
        if use_pods:
            for p_ in self.ac.actor.parameters():
                p_.requires_grad_(False)

        im_m = self._imagine(s_m, h_m, (x["e:obs"], x["e:rew"], 2))
        with torch.set_grad_enabled(not warm):
            im_g = self._imagine_goal(s_g, h_g)
            ret_g = self._return_goal(im_g, B_g, v_max_goal, graph)
        ret_m = self._return_ref(im_m, B_m, v_max, graph)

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

        std_m, std_g = self._scale(ret_m["J"], x["rs:prev"][0], x["rs:has"][0]), self._scale(ret_g["J"], x["rs:prev"][1], x["rs:has"][1])
        J_m = ret_m["J"] / std_m
        J_g = ret_g["J"] / std_g
        loss = -(J_m.sum() / B_m) if warm else -(J_m.sum() + J_g.sum()) / (B_m + B_g)

        pods_log: dict[str, torch.Tensor] = {}
        if use_pods and im_m["delta"] is not None:
            act_scale = mdp.act_scale_j[mdp.act_ids]
            step_rms = float(c.get("pods_step_rms", 0.015)) * self._pods_cosine(float(c.get("pods_step_floor", 0.25)))
            pods_clip = float(c.get("pods_clip", 3.0))
            max_rad = float(c.get("pods_max_rad", 0.15))
            x_m = torch.stack(im_m["ActorIns"], 0)
            a_pi_m = torch.stack(im_m["APis"], 0)
            if warm or im_g["delta"] is None:
                grad_m = torch.autograd.grad(loss, im_m["delta"])[0]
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
                grad_m, grad_g = torch.autograd.grad(loss, (im_m["delta"], im_g["delta"]))
                x_g = torch.stack(im_g["ActorIns"], 0)
                a_pi_g = torch.stack(im_g["APis"], 0)
                tgt_m, w_m, pstats_m = pods_compute_targets(
                    grad_m, a_pi_m, act_scale, pods_clip, step_rms,
                    action_bound=0.0, row_weight=c_t_m.detach(), max_delta_rad=max_rad,
                )
                tgt_g, w_g, pstats_g = pods_compute_targets(
                    grad_g, a_pi_g, act_scale, pods_clip, step_rms,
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
            for p_ in self.ac.actor.parameters():
                p_.requires_grad_(True)
            lr_now = float(c.get("pods_lr", 2.5e-4)) * self._pods_cosine(0.1)
            for pg in self.opt_pods.param_groups:
                pg["lr"] = lr_now
            x_flat = x_all.reshape(-1, x_all.shape[-1])
            y_flat = tgt.reshape(-1, tgt.shape[-1])
            w_flat = w_rows.reshape(-1)
            n_tot = x_flat.shape[0]
            mb_n = min(int(c.get("pods_batch", 8192)), n_tot)
            gn = torch.zeros((), device=dev)
            for _ in range(int(c.get("pods_steps", 8))):
                idx = torch.randint(0, n_tot, (mb_n,), device=dev)
                out_a = self.ac.actor(x_flat[idx])
                err = (out_a - y_flat[idx]) * act_scale
                wb = w_flat[idx]
                reg_loss = (wb * (err ** 2).mean(-1)).sum() / wb.sum().clamp(min=1.0)
                self.opt_pods.zero_grad(set_to_none=True)
                reg_loss.backward()
                gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
                if torch.isfinite(gn):
                    self.opt_pods.step()
            ret_m["terms"]["pods_clip_frac"] = pods_log["ref/pods_clip_frac"]
            ret_m["terms"]["pods_eta"] = pods_log["ref/pods_eta"]
        else:
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
            nn.utils.clip_grad_value_(self.ac.actor.parameters(), 0.1)
            if torch.isfinite(gn):
                self.opt_pi.step()

        for m_ in frozen:
            if m_ is self.wm:
                continue
            for p_ in m_.parameters():
                p_.requires_grad_(True)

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
        with torch.no_grad():
            term_means["jl_soft"] = mdp.joint_violation(ret_m["S_all"][4])[0]
            term_means["jl_hard"] = ret_m["hard"]
        r_comb = (ret_m["reward"] * B_m + ret_g["reward"] * B_g) / (B_m + B_g)
        log = {
            "goal/imagination_reward": ret_g["reward"], "goal/imagination_survival": ret_g["survival"],
            "goal/vfs_loss": vg_loss, "goal/return_std": std_g, "ref/return_std": std_m,
            "goal/return_mean": J_g.detach().mean(), "ref/return_mean": J_m.detach().mean(),
            **pods_log, **ret_g["terms"],
        }
        return {
            "pi": loss.detach(), "v": v_loss, "ir": r_comb, "gn": gn.detach(), "surv": ret_m["survival"],
            "rs": torch.stack((std_m, std_g)).detach(),
            **{"t:" + k: t for k, t in term_means.items()}, **{"l:" + k: t for k, t in log.items()},
        }
