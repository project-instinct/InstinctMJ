from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from ..grouped_ray_caster import GroupedRayCasterCamera
from .noisy_camera import NoisyCameraMixin
from .noisy_raycaster_camera import NoisyRayCasterCamera

if TYPE_CHECKING:
    from .noisy_grouped_raycaster_camera_cfg import NoisyGroupedRayCasterCameraCfg


class NoisyGroupedRayCasterCamera(NoisyCameraMixin, GroupedRayCasterCamera):
    cfg: NoisyGroupedRayCasterCameraCfg

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        self.build_noise_pipeline()
        self.build_history_buffers()

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """Reset the sensor and noise pipeline."""
        super().reset(env_ids)
        self.reset_noise_pipeline(env_ids)
        self.reset_history_buffers(env_ids)

    """
    Implementation
    """

    def postprocess_rays(self) -> None:
        """Fills the buffers of the sensor data."""

        super().postprocess_rays()
        if self._last_refresh_all:
            self.apply_noise_pipeline_to_all_data_types(None)
            self.update_history_buffers(self._ALL_INDICES)
            return
        env_ids = self._last_refresh_ids
        assert env_ids is not None
        if env_ids.numel() == 0:
            return
        self.apply_noise_pipeline_to_all_data_types(env_ids)
        self.update_history_buffers(env_ids)
