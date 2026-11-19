"""Keep BeyondMimic checkpoints complete and resume adaptive phase sampling."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from mjlab.rl.runner import MjlabOnPolicyRunner


class MultiMotionRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        motion = self.env.unwrapped.command_manager.get_term("motion")
        state = dict(
            clips=[entry["motion_file"] for entry in motion.dataset.clips],
            failure_counts=motion.bin_failed_count.cpu(),
        )
        dest = Path(path)
        with NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            super().save(str(temporary), {**(infos or {}), "bm_tracking": state})
            os.replace(temporary, dest)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is not None and not load_cfg.get("iteration"):
            return infos
        state = (infos or {}).get("bm_tracking")
        if state is not None:
            motion = self.env.unwrapped.command_manager.get_term("motion")
            clips = [entry["motion_file"] for entry in motion.dataset.clips]
            if clips != state["clips"] or motion.bin_failed_count.shape != state["failure_counts"].shape:
                raise ValueError("Checkpoint clip selection differs. Use --warm-start to transfer the policy.")
            motion.bin_failed_count.copy_(state["failure_counts"])
        return infos
