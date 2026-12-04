from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.utils.lab_api import math as math_utils

from .grouped_ray_caster import GroupedRayCaster

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer

    from .grouped_ray_caster_camera_cfg import GroupedRayCasterCameraCfg


@dataclass
class CameraData:
    """Data container for the camera sensor."""

    ##
    # Frame state.
    ##

    pos_w: torch.Tensor | None = None
    """Position of the sensor origin in world frame, following ROS convention.

    Shape is (N, 3) where N is the number of sensors.
    """

    quat_w_world: torch.Tensor | None = None
    """Quaternion orientation `(w, x, y, z)` of the sensor origin in world frame, following the world coordinate frame

    .. note::
        World frame convention follows the camera aligned with forward axis +X and up axis +Z.

    Shape is (N, 4) where N is the number of sensors.
    """

    ##
    # Camera data
    ##

    image_shape: tuple[int, int] | None = None
    """A tuple containing (height, width) of the camera sensor."""

    intrinsic_matrices: torch.Tensor | None = None
    """The intrinsic matrices for the camera.

    Shape is (N, 3, 3) where N is the number of sensors.
    """

    output: dict[str, torch.Tensor] | None = None
    """The retrieved sensor data with sensor types as key."""

    info: list[dict[str, Any]] | None = None
    """The retrieved sensor info with sensor types as key."""

    ##
    # Additional Frame orientation conventions
    ##

    @property
    def quat_w_ros(self) -> torch.Tensor:
        """Quaternion orientation `(w, x, y, z)` of the sensor origin in the world frame, following ROS convention."""
        return math_utils.convert_camera_frame_orientation_convention(self.quat_w_world, origin="world", target="ros")

    @property
    def quat_w_opengl(self) -> torch.Tensor:
        """Quaternion orientation `(w, x, y, z)` of the sensor origin in the world frame, following OpenGL convention."""
        return math_utils.convert_camera_frame_orientation_convention(
            self.quat_w_world, origin="world", target="opengl"
        )


class GroupedRayCasterCamera(GroupedRayCaster):
    """Grouped ray-cast camera sensor."""

    cfg: GroupedRayCasterCameraCfg
    """The configuration parameters."""

    UNSUPPORTED_TYPES: ClassVar[set[str]] = {
        "rgb",
        "instance_id_segmentation",
        "instance_id_segmentation_fast",
        "instance_segmentation",
        "instance_segmentation_fast",
        "semantic_segmentation",
        "skeleton_data",
        "motion_vectors",
        "bounding_box_2d_tight",
        "bounding_box_2d_tight_fast",
        "bounding_box_2d_loose",
        "bounding_box_2d_loose_fast",
        "bounding_box_3d",
        "bounding_box_3d_fast",
    }
    """A set of sensor types that are not supported by the ray-caster camera."""

    def __init__(self, cfg: GroupedRayCasterCameraCfg):
        """Initializes the camera object.

        Args:
            cfg: The configuration parameters.

        Raises:
            ValueError: If the provided data types are not supported by the grouped-ray-caster camera.
        """
        # perform check on supported data types
        self._check_supported_data_types(cfg)
        # initialize base class
        super().__init__(cfg)
        # create empty variables for storing output data
        self._camera_data = CameraData()
        self._frame = torch.empty(0, dtype=torch.long)

        self._offset_quat: torch.Tensor | None = None
        self._offset_pos: torch.Tensor | None = None
        self._focal_length: float = 1.0
        self._update_period_s: float = max(float(cfg.update_period), 0.0)
        self._elapsed_since_refresh: torch.Tensor = torch.empty(0)
        self._refresh_mask: torch.Tensor = torch.empty(0, dtype=torch.bool)
        self._last_refresh_all: bool = True
        self._last_refresh_ids: torch.Tensor | None = None
        self._partial_reset_ids: torch.Tensor | None = None
        self._has_fresh_sense = False

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        update_period_str = f"{self._update_period_s:.6f}" if self._update_period_s > 0.0 else "every sense()"
        return (
            f"Grouped-Ray-Caster-Camera @ '{self.cfg.name}': \n"
            f"\tupdate period (s)    : {update_period_str}\n"
            f"\tnumber of sensors    : {self._num_envs}\n"
            f"\tnumber of rays/sensor: {self.num_rays}\n"
            f"\ttotal number of rays : {self.num_rays * self._num_envs}\n"
            f"\timage shape          : {self.image_shape}"
        )

    """
    Properties
    """

    @property
    def image_shape(self) -> tuple[int, int]:
        """A tuple containing (height, width) of the camera sensor."""
        return (self.cfg.pattern.height, self.cfg.pattern.width)

    @property
    def frame(self) -> torch.Tensor:
        """Frame number when the measurement took place."""
        return self._frame

    @property
    def refresh_mask(self) -> torch.Tensor:
        """Mask of environments that refreshed in the latest sense call."""
        return self._refresh_mask

    """
    Operations.
    NOTE: Since RayCasterCamera is a direct subclass of RayCaster, GroupedRayCasterCamera has to copy some of the code
    from RayCasterCamera. (Code duplication is not ideal, shall be optimized in the future.)
    """

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        # Create all indices buffer
        self._ALL_INDICES = torch.arange(self._num_envs, device=device, dtype=torch.long)
        # Create frame count buffer
        self._frame = torch.zeros(self._num_envs, device=device, dtype=torch.long)
        # Keep per-env refresh timers (seconds).
        self._elapsed_since_refresh = torch.zeros(self._num_envs, device=device, dtype=torch.float32)
        self._refresh_mask = torch.ones(self._num_envs, device=device, dtype=torch.bool)
        if self._update_period_s > 0.0:
            # Force first sense to produce a fresh frame.
            self._elapsed_since_refresh.fill_(self._update_period_s)
        # create buffers
        self._create_buffers()
        # compute intrinsic matrices
        self._compute_intrinsic_matrices()
        # Compute camera rays from intrinsic matrices.
        self.ray_starts, self.ray_directions = self._compute_pinhole_rays_from_intrinsics(
            self._camera_data.intrinsic_matrices
        )
        if self.ray_directions.shape[1] != self._num_rays:
            raise ValueError(
                "Pattern ray count mismatch between base sensor initialization and camera intrinsic reconstruction."
            )
        # set offsets
        quat_w = math_utils.convert_camera_frame_orientation_convention(
            torch.tensor([self.cfg.offset.rot], device=device), origin=self.cfg.offset.convention, target="world"
        )
        self._offset_quat = quat_w.repeat(self._num_envs, 1)
        self._offset_pos = torch.tensor(list(self.cfg.offset.pos), device=device, dtype=torch.float32).repeat(
            self._num_envs, 1
        )
        self._has_fresh_sense = False

    def set_intrinsic_matrices(
        self, matrices: torch.Tensor, focal_length: float = 1.0, env_ids: Sequence[int] | None = None
    ):
        """Set the intrinsic matrix of the camera.

        Args:
            matrices: The intrinsic matrices for the camera. Shape is (N, 3, 3).
            focal_length: Focal length to use when computing aperture values (in cm). Defaults to 1.0.
            env_ids: A sensor ids to manipulate. Defaults to None, which means all sensor indices.
        """
        # resolve env_ids
        if env_ids is None:
            env_ids = self._ALL_INDICES
        device = self._runtime_device
        assert device is not None
        env_ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
        # save new intrinsic matrices and focal length
        self._camera_data.intrinsic_matrices[env_ids] = matrices.to(device)
        self._focal_length = focal_length
        # recompute ray directions
        ray_starts, ray_directions = self._compute_pinhole_rays_from_intrinsics(
            self._camera_data.intrinsic_matrices[env_ids]
        )
        self.ray_starts[env_ids] = ray_starts
        self.ray_directions[env_ids] = ray_directions
        self._has_fresh_sense = False

    def reset(self, env_ids: Sequence[int] | None = None):
        # reset the timestamps
        super().reset(env_ids)
        device = self._runtime_device
        assert device is not None
        if env_ids is None:
            env_ids_t = self._ALL_INDICES
            is_partial = False
        else:
            env_ids_t = torch.as_tensor(env_ids, device=device, dtype=torch.long)
            is_partial = int(env_ids_t.numel()) < self._num_envs
        # reset the data
        # note: this recomputation is useful if one performs events such as randomizations on the camera poses.
        pos_w, quat_w = self._compute_camera_world_poses(env_ids_t)
        self._camera_data.pos_w[env_ids_t] = pos_w
        self._camera_data.quat_w_world[env_ids_t] = quat_w
        # Reset the frame count
        self._frame[env_ids_t] = 0
        if self._update_period_s > 0.0:
            self._elapsed_since_refresh[env_ids_t] = self._update_period_s
        self._refresh_mask[env_ids_t] = True
        self._partial_reset_ids = env_ids_t if is_partial else None
        self._has_fresh_sense = False

    def update(self, dt: float) -> None:
        super().update(dt)
        self._partial_reset_ids = None
        if self._update_period_s <= 0.0:
            self._has_fresh_sense = False
            return
        self._elapsed_since_refresh += float(dt)
        self._has_fresh_sense = False

    def set_world_poses(
        self,
        positions: torch.Tensor | None = None,
        orientations: torch.Tensor | None = None,
        env_ids: Sequence[int] | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ):
        """Set the pose of the camera w.r.t. the world frame using specified convention.

        Since different fields use different conventions for camera orientations, the method allows users to
        set the camera poses in the specified convention. Possible conventions are:

        - :obj:`"opengl"` - forward axis: -Z - up axis +Y - Offset is applied in the OpenGL (Usd.Camera) convention
        - :obj:`"ros"`    - forward axis: +Z - up axis -Y - Offset is applied in the ROS convention
        - :obj:`"world"`  - forward axis: +X - up axis +Z - Offset is applied in the World Frame convention

        See :func:`convert_orientation_convention` for more details on these
        conventions.

        Args:
            positions: The cartesian coordinates (in meters). Shape is (N, 3).
                Defaults to None, in which case the camera position in not changed.
            orientations: The quaternion orientation in (w, x, y, z). Shape is (N, 4).
                Defaults to None, in which case the camera orientation in not changed.
            env_ids: A sensor ids to manipulate. Defaults to None, which means all sensor indices.
            convention: The convention in which the poses are fed. Defaults to "ros".

        Raises:
            RuntimeError: If the camera prim is not set. Need to call :meth:`initialize` method first.
        """
        # resolve env_ids
        if env_ids is None:
            env_ids = self._ALL_INDICES
        device = self._runtime_device
        assert device is not None
        env_ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)

        # get current positions
        pos_w, quat_w = self._compute_view_world_poses(env_ids)
        if positions is not None:
            # transform to camera frame
            pos_offset_world_frame = positions.to(device) - pos_w
            self._offset_pos[env_ids] = math_utils.quat_apply(math_utils.quat_inv(quat_w), pos_offset_world_frame)
        if orientations is not None:
            # convert rotation matrix from input convention to world
            quat_w_set = math_utils.convert_camera_frame_orientation_convention(
                orientations.to(device), origin=convention, target="world"
            )
            self._offset_quat[env_ids] = math_utils.quat_mul(math_utils.quat_inv(quat_w), quat_w_set)

        # update the data
        pos_w, quat_w = self._compute_camera_world_poses(env_ids)
        self._camera_data.pos_w[env_ids] = pos_w
        self._camera_data.quat_w_world[env_ids] = quat_w
        self._has_fresh_sense = False

    def set_world_poses_from_view(
        self, eyes: torch.Tensor, targets: torch.Tensor, env_ids: Sequence[int] | None = None
    ):
        """Set the poses of the camera from the eye position and look-at target position.

        Args:
            eyes: The positions of the camera's eye. Shape is N, 3).
            targets: The target locations to look at. Shape is (N, 3).
            env_ids: A sensor ids to manipulate. Defaults to None, which means all sensor indices.

        Raises:
            RuntimeError: If the camera prim is not set. Need to call :meth:`initialize` method first.
            NotImplementedError: If the stage up-axis is not "Y" or "Z".

        Note:
            In MuJoCo (mjlab), the up-axis is always "Z", so the NotImplementedError will not be raised.
        """
        device = self._runtime_device
        assert device is not None
        # camera position and rotation in opengl convention
        orientations = math_utils.quat_from_matrix(
            math_utils.create_rotation_matrix_from_view(eyes, targets, up_axis="Z", device=device)
        )
        self.set_world_poses(eyes, orientations, env_ids, convention="opengl")

    """
    Implementation.
    """

    def prepare_rays(self) -> None:
        """PRE-GRAPH: Prepare grouped camera rays from camera world poses."""

        pos_w, quat_w = self._compute_camera_world_poses(None)
        partial_reset_ids = self._partial_reset_ids
        self._partial_reset_ids = None
        partial_refresh = False
        refresh_ids: torch.Tensor | None = None
        if (
            partial_reset_ids is not None
            and self._update_period_s <= 0.0
            and self._cached_world_origins is not None
            and self._cached_world_rays is not None
        ):
            # Partial reset (e.g. ACP/SuperMimic post-step reset(env_ids=done_ids)):
            # only cast/noise/append-history for reset envs; non-reset envs already
            # sensed this step.
            partial_refresh = True
            refresh_ids = partial_reset_ids
            self._refresh_mask.zero_()
            self._refresh_mask[refresh_ids] = True
            self._last_refresh_all = False
            self._last_refresh_ids = refresh_ids
            if refresh_ids.numel() > 0:
                self._camera_data.pos_w[refresh_ids] = pos_w[refresh_ids]
                self._camera_data.quat_w_world[refresh_ids] = quat_w[refresh_ids]
                self._frame[refresh_ids] += 1
        elif self._update_period_s > 0.0:
            refresh_mask = self._elapsed_since_refresh >= (self._update_period_s - 1e-8)
            self._refresh_mask = refresh_mask
            if bool(torch.all(refresh_mask)):
                self._elapsed_since_refresh = torch.remainder(self._elapsed_since_refresh, self._update_period_s)
                self._camera_data.pos_w.copy_(pos_w)
                self._camera_data.quat_w_world.copy_(quat_w)
                self._frame += 1
                self._last_refresh_all = True
                self._last_refresh_ids = None
            else:
                partial_refresh = True
                refresh_ids = refresh_mask.nonzero(as_tuple=False).squeeze(-1)
                self._last_refresh_all = False
                self._last_refresh_ids = refresh_ids
                if refresh_ids.numel() > 0:
                    self._elapsed_since_refresh[refresh_ids] = torch.remainder(
                        self._elapsed_since_refresh[refresh_ids], self._update_period_s
                    )
                    self._camera_data.pos_w[refresh_ids] = pos_w[refresh_ids]
                    self._camera_data.quat_w_world[refresh_ids] = quat_w[refresh_ids]
                    self._frame[refresh_ids] += 1
        else:
            self._refresh_mask.fill_(True)
            self._camera_data.pos_w.copy_(pos_w)
            self._camera_data.quat_w_world.copy_(quat_w)
            self._frame += 1
            self._last_refresh_all = True
            self._last_refresh_ids = None

        rot_mat = math_utils.matrix_from_quat(quat_w)
        if partial_refresh and self._cached_world_origins is not None and self._cached_world_rays is not None:
            # Partial refresh (e.g. partial env reset): only rotate rays for refreshed envs and
            # pass zero-length directions for stale envs so Warp raycast skips them.
            assert refresh_ids is not None
            ray_starts_w = self._cached_world_origins
            ray_dirs_backend = torch.zeros_like(self._cached_world_rays)
            n_ref = int(refresh_ids.numel())
            if n_ref > 0:
                rot_ref_t = rot_mat[refresh_ids].transpose(-1, -2)
                rs_local = (
                    self.ray_starts[refresh_ids]
                    if self.ray_starts.shape[0] == self._num_envs
                    else self.ray_starts.expand(n_ref, -1, -1)
                )
                rd_local = (
                    self.ray_directions[refresh_ids]
                    if self.ray_directions.shape[0] == self._num_envs
                    else self.ray_directions.expand(n_ref, -1, -1)
                )
                rs_w = torch.bmm(rs_local, rot_ref_t) + pos_w[refresh_ids].unsqueeze(1)
                rd_w = torch.bmm(rd_local, rot_ref_t)
                ray_starts_w[refresh_ids] = rs_w
                self._cached_world_rays[refresh_ids] = rd_w
                ray_dirs_backend[refresh_ids] = rd_w
            self._write_world_rays_to_backend(ray_starts_w, ray_dirs_backend)
            self._cached_frame_pos = pos_w.unsqueeze(1)
            self._cached_frame_mat = rot_mat.unsqueeze(1)
            return

        rot_mat_t = rot_mat.transpose(-1, -2)
        ray_starts_w = torch.bmm(self.ray_starts, rot_mat_t)
        ray_starts_w += pos_w.unsqueeze(1)
        ray_directions_w = torch.bmm(self.ray_directions, rot_mat_t)

        self._write_world_rays_to_backend(ray_starts_w, ray_directions_w)

        self._cached_world_origins = ray_starts_w
        self._cached_world_rays = ray_directions_w
        self._cached_frame_pos = pos_w.unsqueeze(1)
        self._cached_frame_mat = rot_mat.unsqueeze(1)

    def postprocess_rays(self) -> None:
        if self._needs_filter_continue or self.cfg.debug_vis or "normals" in self.cfg.data_types:
            super().postprocess_rays()
        else:
            # Fast path: only distances are needed by depth camera outputs.
            assert self._ray_dist is not None
            distances_raw = wp.to_torch(self._ray_dist)
            distances_raw.masked_fill_(distances_raw > self.cfg.max_distance, -1.0)
            self._distances = distances_raw
            self._invalidate_cache()

        if not self._last_refresh_all:
            refresh_ids = self._last_refresh_ids
            assert refresh_ids is not None
            if refresh_ids.numel() == 0:
                self._has_fresh_sense = True
                return
        else:
            refresh_ids = None

        distances = self._distances if refresh_ids is None else self._distances[refresh_ids]
        local_dir_x = self.ray_directions[:, :, 0]
        if refresh_ids is not None and local_dir_x.shape[0] == self._num_envs:
            local_dir_x = local_dir_x[refresh_ids]

        # update output buffers
        if "distance_to_image_plane" in self.cfg.data_types:
            # Since ray_directions_w = quat_apply(quat_w, ray_directions), rotating d * ray_directions_w
            # back into the camera frame yields d * ray_directions[:, :, 0] identically.
            miss = distances < 0
            distance_to_image_plane = distances * local_dir_x
            if self.cfg.depth_clipping_behavior == "max":
                distance_to_image_plane = torch.where(
                    miss, distance_to_image_plane.new_full((), self.cfg.max_distance), distance_to_image_plane
                )
                distance_to_image_plane = torch.clamp(distance_to_image_plane, max=self.cfg.max_distance)
            elif self.cfg.depth_clipping_behavior == "zero":
                distance_to_image_plane = torch.where(
                    miss | (distance_to_image_plane > self.cfg.max_distance),
                    torch.zeros_like(distance_to_image_plane),
                    distance_to_image_plane,
                )
            else:
                distance_to_image_plane = torch.where(
                    miss, distance_to_image_plane.new_full((), float("nan")), distance_to_image_plane
                )
            out_img = distance_to_image_plane.view(-1, *self.image_shape, 1)
            if refresh_ids is None:
                self._camera_data.output["distance_to_image_plane"] = out_img
            else:
                self._camera_data.output["distance_to_image_plane"][refresh_ids] = out_img

        if "distance_to_camera" in self.cfg.data_types:
            miss = distances < 0
            ray_depth_camera = torch.where(miss, distances.new_full((), float("inf")), distances)
            if self.cfg.depth_clipping_behavior == "max":
                ray_depth_camera = torch.clamp(ray_depth_camera, max=self.cfg.max_distance)
            elif self.cfg.depth_clipping_behavior == "zero":
                ray_depth_camera = torch.where(
                    ray_depth_camera > self.cfg.max_distance,
                    torch.zeros_like(ray_depth_camera),
                    ray_depth_camera,
                )
            out_cam = ray_depth_camera.view(-1, *self.image_shape, 1)
            if refresh_ids is None:
                self._camera_data.output["distance_to_camera"] = out_cam
            else:
                self._camera_data.output["distance_to_camera"][refresh_ids] = out_cam

        if "normals" in self.cfg.data_types:
            raycast_data = self.raycast_data
            if refresh_ids is None:
                self._camera_data.output["normals"] = raycast_data.normals_w.view(-1, *self.image_shape, 3)
            else:
                self._camera_data.output["normals"][refresh_ids] = raycast_data.normals_w[refresh_ids].view(
                    -1, *self.image_shape, 3
                )

        self._has_fresh_sense = True

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        """Debug visualization for the grouped ray-caster camera.

        Uses mjlab DebugVisualizer native API.
        """
        if not self.cfg.debug_vis:
            return

        env_ids = list(visualizer.get_env_indices(self._num_envs))
        if not env_ids:
            return

        meansize = max(float(visualizer.meansize), 1e-6)
        point_radius = max(0.003 * meansize, 0.01)
        frame_scale = max(0.15 * meansize, 0.1)
        frame_axis_radius = max(0.01 * meansize, 0.005)
        raycast_data = self.raycast_data

        # Only visualize rays that actually hit a surface (distance >= 0).
        # Miss rays keep the ray origin as their hit position, which would cluster
        # all miss points inside the robot head and make them invisible.
        hit_mask = (raycast_data.distances[env_ids] >= 0).reshape(-1)  # (len(env_ids)*num_rays,)
        viz_points = raycast_data.hit_pos_w[env_ids].reshape(-1, 3)
        viz_points = viz_points[hit_mask]

        max_points = 512
        if viz_points.shape[0] > max_points:
            stride = max(1, viz_points.shape[0] // max_points)
            viz_points = viz_points[::stride]
        viz_points_np = viz_points.cpu().numpy()

        for point in viz_points_np:
            visualizer.add_sphere(
                center=point,
                radius=point_radius,
                color=(1.0, 0.1, 0.1, 0.6),
            )

        camera_pos = self._camera_data.pos_w[env_ids]
        camera_quat = self._camera_data.quat_w_world[env_ids]
        camera_rot = math_utils.matrix_from_quat(camera_quat)
        camera_pos_np = camera_pos.cpu().numpy()
        camera_rot_np = camera_rot.cpu().numpy()
        for idx in range(len(env_ids)):
            visualizer.add_frame(
                position=camera_pos_np[idx],
                rotation_matrix=camera_rot_np[idx],
                scale=frame_scale,
                axis_radius=frame_axis_radius,
                alpha=0.9,
            )

    """
    Private Helpers
    """

    def _check_supported_data_types(self, cfg: GroupedRayCasterCameraCfg):
        """Checks if the data types are supported by the grouped-ray-caster camera."""
        # check if there is any intersection in unsupported types
        # reason: we cannot obtain this data from simplified warp-based ray caster
        common_elements = set(cfg.data_types) & GroupedRayCasterCamera.UNSUPPORTED_TYPES
        if common_elements:
            raise ValueError(
                f"GroupedRayCasterCamera class does not support the following sensor types: {common_elements}."
                "\n\tThis is because these sensor types cannot be obtained in a fast way using ''warp''."
                "\n\tHint: If you need these sensor types, use a full camera sensor"
                " backend instead of the grouped ray-caster path."
            )

    def _create_buffers(self):
        """Create buffers for storing data."""
        device = self._runtime_device
        assert device is not None
        # prepare drift
        self.drift = torch.zeros(self._num_envs, 3, device=device)
        # create the data object
        # -- pose of the cameras
        self._camera_data.pos_w = torch.zeros((self._num_envs, 3), device=device)
        self._camera_data.quat_w_world = torch.zeros((self._num_envs, 4), device=device)
        # -- intrinsic matrix
        self._camera_data.intrinsic_matrices = torch.zeros((self._num_envs, 3, 3), device=device)
        self._camera_data.intrinsic_matrices[:, 2, 2] = 1.0
        self._camera_data.image_shape = self.image_shape
        # -- output data
        # create the buffers to store the annotator data.
        self._camera_data.output = {}
        self._camera_data.info = [{name: None for name in self.cfg.data_types}] * self._num_envs
        for name in self.cfg.data_types:
            if name in ["distance_to_image_plane", "distance_to_camera"]:
                shape = (self.cfg.pattern.height, self.cfg.pattern.width, 1)
            elif name in ["normals"]:
                shape = (self.cfg.pattern.height, self.cfg.pattern.width, 3)
            else:
                raise ValueError(f"Received unknown data type: {name}. Please check the configuration.")
            # allocate tensor to store the data
            self._camera_data.output[name] = torch.zeros((self._num_envs, *shape), device=device)

    def _compute_intrinsic_matrices(self):
        """Computes the intrinsic matrices for the camera based on the config provided."""
        # get the sensor properties
        pattern_cfg = self.cfg.pattern
        if self.cfg.focal_length is not None and self.cfg.horizontal_aperture is not None:
            vertical_aperture = self.cfg.vertical_aperture
            # Compute vertical aperture from the image aspect ratio if omitted.
            if vertical_aperture is None:
                vertical_aperture = self.cfg.horizontal_aperture * pattern_cfg.height / pattern_cfg.width
            f_x = pattern_cfg.width * self.cfg.focal_length / self.cfg.horizontal_aperture
            f_y = pattern_cfg.height * self.cfg.focal_length / vertical_aperture
            c_x = self.cfg.horizontal_aperture_offset * f_x + pattern_cfg.width / 2
            c_y = self.cfg.vertical_aperture_offset * f_y + pattern_cfg.height / 2
            self._focal_length = self.cfg.focal_length
        else:
            half_fovy = 0.5 * math.radians(pattern_cfg.fovy)
            f_y = 0.5 * pattern_cfg.height / max(math.tan(half_fovy), 1e-8)
            f_x = f_y
            c_x = pattern_cfg.width / 2
            c_y = pattern_cfg.height / 2
            self._focal_length = 1.0

        # allocate the intrinsic matrices
        self._camera_data.intrinsic_matrices[:, 0, 0] = f_x
        self._camera_data.intrinsic_matrices[:, 0, 2] = c_x
        self._camera_data.intrinsic_matrices[:, 1, 1] = f_y
        self._camera_data.intrinsic_matrices[:, 1, 2] = c_y

    def _compute_pinhole_rays_from_intrinsics(
        self, intrinsic_matrices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pinhole rays from intrinsic matrices."""
        device = self._runtime_device
        assert device is not None
        # get image plane mesh grid
        grid = torch.meshgrid(
            torch.arange(start=0, end=self.cfg.pattern.width, dtype=torch.int32, device=device),
            torch.arange(start=0, end=self.cfg.pattern.height, dtype=torch.int32, device=device),
            indexing="xy",
        )
        pixels = torch.vstack(list(map(torch.ravel, grid))).T
        # convert to homogeneous coordinate system
        pixels = torch.hstack([pixels, torch.ones((len(pixels), 1), device=device)])
        # move each pixel coordinate to the center of the pixel
        pixels += torch.tensor([[0.5, 0.5, 0]], device=device)
        pixels = pixels.to(dtype=intrinsic_matrices.dtype)
        # get pixel coordinates in camera frame
        pix_in_cam_frame = torch.matmul(torch.inverse(intrinsic_matrices), pixels.T)
        # Convert from image camera frame (x-right, y-down, z-forward) to
        # world camera frame (x-forward, y-left, z-up).
        transform_vec = (
            torch.tensor([1, -1, -1], device=device, dtype=intrinsic_matrices.dtype).unsqueeze(0).unsqueeze(2)
        )
        pix_in_cam_frame = pix_in_cam_frame[:, [2, 0, 1], :] * transform_vec
        # normalize ray directions
        ray_directions = (pix_in_cam_frame / torch.norm(pix_in_cam_frame, dim=1, keepdim=True)).permute(0, 2, 1)
        # for camera, we always ray-cast from the sensor's origin
        ray_starts = torch.zeros_like(ray_directions, device=device)
        return ray_starts, ray_directions

    def _compute_view_world_poses(
        self, env_ids: Sequence[int] | torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Obtains the pose of the view the camera is attached to in the world frame.

        Returns:
            A tuple of the position (in meters) and quaternion (w, x, y, z).
        """
        device = self._runtime_device
        runtime_data = self._runtime_data
        metadata = self._require_attachment_frame_metadata()
        assert device is not None and runtime_data is not None
        env_sel: slice | torch.Tensor = (
            slice(None) if env_ids is None else torch.as_tensor(env_ids, device=device, dtype=torch.long)
        )
        pos_w, frame_mat = self._compute_attached_frame_world_pose(env_ids)
        if metadata.frame_type == "body":
            quat_w = runtime_data.xquat[env_sel, metadata.body_id]
        else:
            quat_w = math_utils.quat_from_matrix(frame_mat)
        return pos_w, quat_w

    def _compute_camera_world_poses(
        self, env_ids: Sequence[int] | torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes the pose of the camera in the world frame.

        This function applies the offset pose to the pose of the view the camera is attached to.

        Returns:
            A tuple of the position (in meters) and quaternion (w, x, y, z) in "world" convention.
        """
        device = self._runtime_device
        assert device is not None
        env_sel: slice | torch.Tensor = (
            slice(None) if env_ids is None else torch.as_tensor(env_ids, device=device, dtype=torch.long)
        )
        pos_w, quat_w = self._compute_view_world_poses(env_ids)
        # apply offsets (non-mutating so view tensors from runtime_data stay untouched)
        pos_w = pos_w + math_utils.quat_apply(quat_w, self._offset_pos[env_sel])
        quat_w = math_utils.quat_mul(quat_w, self._offset_quat[env_sel])

        return pos_w, quat_w

    def _sense_on_demand(self) -> None:
        """Run sensing on demand when the camera data is requested."""
        if self._runtime_ctx is None:
            return
        if self._runtime_model is None or self._runtime_data is None or self._runtime_wp_device is None:
            return
        self.prepare_rays()
        render_context = self._get_backend_render_context()
        with wp.ScopedDevice(self._runtime_wp_device):
            mjwarp.refit_bvh(self._runtime_model, self._runtime_data, render_context)
            self.raycast_kernel(rc=render_context)
        self.postprocess_rays()

    def _compute_data(self) -> CameraData:
        if not self._has_fresh_sense:
            self._sense_on_demand()
        return self._camera_data
