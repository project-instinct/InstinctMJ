"""Frozen reference policy that keeps the tracker from forgetting the clips it already tracked (the consolidation term of Extreme-RGMT, arXiv 2607.20110)."""

from __future__ import annotations

import copy
import os

import torch
import yaml

_ENC = "encoders._parallel_blocks.depth_image."


class FrozenTeacher:
    """An earlier checkpoint of the same network with its own normalizer and depth encoder. It labels imagined states of the clips it tracked to the end.

    ``rollouts``: the ``rollouts.yaml`` of ``record_rollouts`` for that checkpoint (``success`` per clip)."""

    def __init__(self, runner, path: str, rollouts: str):
        dev = runner.device
        ck = torch.load(os.path.expanduser(path), map_location=dev, weights_only=True)
        sd, norm = ck["model_state_dict"], ck["policy_normalizer_state_dict"]
        frozen = lambda net, prefix: self._load(net, {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
        self.actor = frozen(runner.ac.actor, "actor.")
        self.nd = runner.depth_start if runner.has_depth else norm["_mean"].shape[1]
        self.eps = runner.pol_norm.eps
        self.mean, self.std = norm["_mean"], norm["_std"] + self.eps
        self.enc = None
        if runner.has_depth:
            self.enc, self.shape, self.sl = frozen(runner.depth_enc, _ENC), runner.depth_spec.shape, runner.depth_spec.obs_slice
        with open(os.path.expanduser(rollouts)) as fh:
            done = {c["clip"] for c in yaml.safe_load(fh)["clips"].values() if c["success"]}
        names = list(runner.motion_names)
        self.mastered = torch.tensor([n in done for n in names], device=dev)
        missing = done - set(names)
        if missing or not bool(self.mastered.any()):
            raise ValueError(f"{rollouts}: {len(missing)} mastered clips are not in the dataset, e.g. {sorted(missing)[:3]}")
        print(f"[teacher] {path} (it {ck['iter']}): frozen reference on {int(self.mastered.sum())} / {len(names)} clips", flush=True)

    @staticmethod
    def _load(net, state):
        net = copy.deepcopy(net)
        net.load_state_dict(state)
        return net.eval().requires_grad_(False)

    @torch.no_grad()
    def labels(self, runner, s: dict, x_all: torch.Tensor, w: torch.Tensor, ref_targets: torch.Tensor | None = None):
        """Rows of the mastered clips. ``x_all`` (HZ, B, D): the student's actor inputs, ``w`` (HZ, B): row weights, ``ref_targets`` (HZ, B, 27): contact
        targets the teacher reads instead of the student's (raw policy observation).
        Returns the student inputs (N, D), the teacher's actions (N, nu) and the weights (N,)."""
        m = self.mastered[runner.motion.clip_id[s["f"]]].nonzero().squeeze(-1)
        x = x_all[:, m]
        n = runner.pol_norm
        obs = x[..., : self.nd] * (n._std[:, : self.nd] + n.eps) + n._mean[:, : self.nd]
        if ref_targets is not None:
            obs[..., runner.targets_slice] = ref_targets[:, m]
        inp = (obs - self.mean[:, : self.nd]) / self.std[:, : self.nd]
        if self.enc is not None and len(m):
            z, stride = self._encode(s["depth"][m]).unsqueeze(0), len(x)
            if "depth_ahead" in s:
                ahead = s["depth_ahead"][m]
                stride = int(runner.cfg["imagine_depth_stride"])
                z = torch.cat((z, self._encode(ahead.flatten(0, 1)).view(len(m), -1, z.shape[-1]).transpose(0, 1)))
            inp = torch.cat((inp, z[torch.arange(len(x), device=x.device) // stride]), -1)
        return x.flatten(0, 1), self.actor(inp.flatten(0, 1)), w[:, m].flatten()

    def _encode(self, depth):
        x = (depth.flatten(1) - self.mean[:, self.sl]) / self.std[:, self.sl]
        return self.enc(x.view(-1, *self.shape))
