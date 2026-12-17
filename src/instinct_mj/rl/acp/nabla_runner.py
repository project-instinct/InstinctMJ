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

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from instinct_mj.rl.nablamimic.ops import clip_rows_to_median
from instinct_mj.rl.supermimic.mdp import unflatten_state

from .mdp import ODO_HIST, targets_to_world
from .motion import NUM_CONTACT, PELVIS
from .nabla_physics import ACPNablaPhysics
from .runner import ACPRunner, advance_reference_frame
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
    """NablaMimic median-relative per-sample action-cotangent clip kappa at every BPTT step (0 = off; default 3.0)."""
    nabla_utd: float = 1.0
    """Policy updates per vectorized real-env step (default 1.0; NablaEngine needs no WM replay ratio)."""


class ACPNablaMixin:
    """Mixin swapping ``ACPRunner`` / ``ACPStage3Runner``'s neural world model for ``ACPNablaPhysics``."""

    policy_graph_capable = False  # NablaEngine already executes as a fused CUDA megakernel

    def setup_training(self) -> None:
        # Disable neural-WM CUDA graphs & warmup before delegating to ACPRunner/ACPStage3Runner setup_training
        self.cfg["cuda_graph_wm"] = False
        self.cfg["cuda_graph_policy"] = False
        self.cfg["wm_only_iters"] = 0
        self.cfg["wm_batches"] = 1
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
            a = self.actor_action(obs, z)
            if c["imagine_action_noise"] > 0:
                a = a + c["imagine_action_noise"] * torch.randn_like(a)

            # NablaMimic median-relative per-sample cotangent clipping at every BPTT step
            a = clip_rows_to_median(a, cot_clip, cot_stats)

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
        }

    def _load_sidecar(self, path: str) -> None:
        """Load sidecar leniently wrt ``wm`` keys so Nabla runs can also resume from Stage 1/2 SuperMimic checkpoints."""
        ck = torch.load(self._sidecar(path), map_location=self.device, weights_only=False)
        if "critic" in ck:
            self.critic.load_state_dict(ck["critic"])
            self.opt_v.load_state_dict(ck["opt_v"])
        self.wall_offset, self.sim_steps = ck.get("wall_time", 0.0), ck.get("sim_steps", 0)
        if self.latent_dec is not None and "latent_dec" in ck:
            self.latent_dec.load_state_dict(ck["latent_dec"])
        if self.planner_trainer is not None and "planner_trainer" in ck:
            self.planner_trainer.load_state_dict(ck["planner_trainer"])
        if self.reset_bins is not None and "motion_names" in ck:
            # Delegate exact bin restoration to base class logic by temporarily keeping wm optional
            if "wm" not in ck:
                ck["wm"] = self.wm.state_dict()
                ck["opt_wm"] = self.opt_wm.state_dict()
            # Re-run full bin restoration via base only if xi matches
            if "xi_mean" in ck and torch.allclose(ck["xi_mean"].to(self.device), self.mdp.xi_mean) and torch.allclose(ck["xi_scale"].to(self.device), self.mdp.xi_scale):
                super()._load_sidecar(path)


class ACPNablaRunner(ACPNablaMixin, ACPRunner):
    """ACP Stage 1 (Track) and Stage 2 (Planner + Tracker) runner powered by NablaEngine exact differentiable physics."""


class ACPStage3NablaRunner(ACPNablaMixin, ACPStage3Runner):
    """ACP Stage 3 (Mixed Reference + Procedural Goal-Reaching, Dual Critics) runner powered by NablaEngine."""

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
            a = self.actor_action(obs, z)
            a = clip_rows_to_median(a, cot_clip, cot_stats)
            qpos, qvel, S, fk, logits, hard, warm = self.nabla.step_mj(qpos, qvel, a, a_prev, xi, warm=warm)
            a_prev2, a_prev = a_prev, a
            Ss.append(S), As.append(a), Ls.append(logits), Hard.append(hard.detach())

        return {
            "S0": unflatten_state(s["s"]), "S": S, "Ss": Ss, "As": As, "Aps": Aps, "Aps2": Aps2,
            "Ls": Ls, "Pw": Pw, "Pb": Pb, "Hard": Hard, "Fks": Fks,
            "lp_hist": lp_hist, "ep0": s["ep_step"].float(), "xi": xi, "xi_n": xi_n,
            "gpos": gpos, "gyaw": gyaw, "tile": s["tile"],
            "f0": s["f"], "phase": s["phase"], "origin": s["origin"], "contact_prev0": s["contact_prev"],
        }
