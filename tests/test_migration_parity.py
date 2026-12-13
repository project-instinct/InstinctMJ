from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
import yaml
from mjlab.managers import RewardManager, RewardTermCfg
from mjlab.sensor import ContactSensorCfg

import instinct_mj.tasks  # noqa: F401
from instinct_mj.assets.unitree_g1 import beyondmimic_g1_29dof_delayed_actuator_cfgs
from instinct_mj.envs.manager_based_rl_env_cfg import InstinctRlEnvCfg
from instinct_mj.managers import MultiRewardCfg, MultiRewardManager
from instinct_mj.monitors import ContactForceMonitorTerm, MonitorManager, MonitorTerm, MonitorTermCfg
from instinct_mj.tasks.parkour.config.parkour_env_cfg import ROUGH_TERRAINS_CFG, ROUGH_TERRAINS_CFG_PLAY
from instinct_mj.tasks.registry import list_tasks, load_env_cfg, load_instinct_rl_cfg
from instinct_mj.tasks.shadowing.beyondmimic.config.g1 import beyondmimic_plane_cfg
from instinct_mj.tasks.shadowing.perceptive.config.g1 import perceptive_vae_cfg
from instinct_mj.tasks.shadowing.whole_body.config.g1 import plane_shadowing_cfg
from instinct_mj.utils.buffers import AsyncCircularBuffer
from instinct_mj.utils.dict import class_to_dict


def _load_env_cfg_or_none(task_name: str, play: bool = False):
    """The env cfg of a registered task, or None when the task needs a local motion dataset that is not on this machine (e.g. CI)."""
    try:
        return load_env_cfg(task_name, play=play)
    except FileNotFoundError:
        return None


class BufferParityTest(unittest.TestCase):
    def test_async_circular_buffer_keeps_independent_batch_history(self) -> None:
        buffer = AsyncCircularBuffer(max_len=3, batch_size=3, device="cpu")
        buffer.append(torch.tensor([[1.0], [10.0], [100.0]]))
        buffer.append(torch.tensor([[2.0], [200.0]]), batch_ids=[0, 2])

        torch.testing.assert_close(
            buffer.buffer,
            torch.tensor(
                [
                    [[1.0], [1.0], [2.0]],
                    [[10.0], [10.0], [10.0]],
                    [[100.0], [100.0], [200.0]],
                ]
            ),
        )
        torch.testing.assert_close(buffer.current_length, torch.tensor([2, 1, 2]))

        buffer.reset([1])
        buffer.append(torch.tensor([[99.0]]), batch_ids=[1])
        torch.testing.assert_close(buffer.buffer[1], torch.tensor([[99.0], [99.0], [99.0]]))


class ConfigParityTest(unittest.TestCase):
    def test_monitor_none_and_config_copy_match_source_behavior(self) -> None:
        manager = MonitorManager(None, object())
        self.assertIsNone(manager.cfg)
        self.assertEqual(manager.active_terms, {})

        class TestMonitorTerm(MonitorTerm):
            def get_log(self, is_episode=False):
                return {}

        monitors = {"test": MonitorTermCfg(func=TestMonitorTerm)}
        manager = MonitorManager(monitors, object())
        self.assertIs(monitors["test"].func, TestMonitorTerm)
        self.assertIsInstance(manager.cfg["test"].func, TestMonitorTerm)

    def test_registered_configs_are_yaml_serializable(self) -> None:
        for task_name in list_tasks():
            for play in (False, True):
                cfg = _load_env_cfg_or_none(task_name, play)
                if cfg is None:
                    continue
                exported = class_to_dict(cfg)
                serialized = yaml.dump(exported, sort_keys=False)
                self.assertNotIn(" at 0x", serialized)
                # Class and function objects must be reduced to strings: python
                # tags dump fine but cannot be read back with yaml.safe_load.
                self.assertNotIn("!!python/", serialized)
                yaml.safe_load(serialized)
                actuator = exported["scene"]["entities"]["robot"]["articulation"]["actuators"][0]
                self.assertEqual(actuator["transmission_type"], "joint")

    def test_registered_configs_export_runtime_shape(self) -> None:
        manager_names = (
            "actions",
            "commands",
            "observations",
            "rewards",
            "terminations",
            "events",
            "curriculum",
            "monitors",
        )
        self.assertEqual(len(list_tasks()), 20)
        for task_name in list_tasks():
            for play in (False, True):
                cfg = _load_env_cfg_or_none(task_name, play)
                if cfg is None:
                    continue
                self.assertIsInstance(cfg, InstinctRlEnvCfg)
                for manager_name in manager_names:
                    self.assertIsInstance(getattr(cfg, manager_name), dict)
                expected_manager = (
                    RewardManager if task_name.startswith("Instinct-Locomotion-Flat-G1") else MultiRewardManager
                )
                if expected_manager is MultiRewardManager:
                    self.assertIsInstance(cfg.rewards, MultiRewardCfg)
                    self.assertEqual(set(cfg.rewards), {"rewards"})
                    self.assertIsInstance(cfg.rewards["rewards"], dict)
                else:
                    self.assertNotIsInstance(cfg.rewards, MultiRewardCfg)
                    self.assertTrue(
                        all(
                            term_cfg is None or isinstance(term_cfg, RewardTermCfg) for term_cfg in cfg.rewards.values()
                        )
                    )

                exported = class_to_dict(cfg)
                self.assertEqual(exported["run_name"], cfg.run_name)
                self.assertEqual(set(exported["rewards"]), set(cfg.rewards))
                self.assertIn("monitors", exported)

            load_instinct_rl_cfg(task_name).to_dict()

    def test_multi_reward_marker_routes_reward_manager(self) -> None:
        from unittest.mock import MagicMock, patch

        from mjlab.envs import ManagerBasedRlEnv

        from instinct_mj.envs.manager_based_rl_env import InstinctRlEnv

        flat_terms = load_env_cfg("Instinct-Locomotion-Flat-G1-v0").rewards
        grouped_terms = MultiRewardCfg({"rewards": dict(flat_terms)})

        for rewards, expects_multi in ((flat_terms, False), (grouped_terms, True)):
            with self.subTest(multi=expects_multi):
                env = object.__new__(InstinctRlEnv)
                # The reward/monitor managers are resolved from the cfg, so a
                # downstream repo can swap either class without editing the env.
                multi_reward_manager = MagicMock()
                env.cfg = SimpleNamespace(
                    rewards=rewards,
                    monitors=None,
                    scale_rewards_by_dt=True,
                    multi_reward_manager_class_type=multi_reward_manager,
                    monitor_manager_class_type=MonitorManager,
                )
                seen_by_parent = {}

                def fake_load_managers(self) -> None:
                    seen_by_parent["rewards"] = self.cfg.rewards
                    self.reward_manager = "mjlab-native"

                with patch.object(ManagerBasedRlEnv, "load_managers", fake_load_managers):
                    InstinctRlEnv.load_managers(env)

                # The marker must survive manager loading so later reads stay routable.
                self.assertIs(env.cfg.rewards, rewards)
                self.assertIsInstance(env.monitor_manager, MonitorManager)
                if expects_multi:
                    # The parent must not build reward terms from the grouped config.
                    self.assertEqual(seen_by_parent["rewards"], {})
                    multi_reward_manager.assert_called_once_with(grouped_terms, env, scale_by_dt=True)
                    self.assertIs(env.reward_manager, multi_reward_manager.return_value)
                else:
                    self.assertIs(seen_by_parent["rewards"], flat_terms)
                    multi_reward_manager.assert_not_called()
                    self.assertEqual(env.reward_manager, "mjlab-native")

    def test_whole_body_policy_switchboard_matches_source(self) -> None:
        from instinct_mj.tasks.shadowing.whole_body.config.g1 import rl_cfg as whole_body_rl_cfg

        variants = (
            (whole_body_rl_cfg.MlpPolicyCfg, "ActorCritic", [512, 256, 128], "_MLPPolicy"),
            (whole_body_rl_cfg.MoEPolicyCfg, "MoEActorCritic", [256, 256, 128], "_MoEPolicy"),
            (whole_body_rl_cfg.EquivalentMlpPolicyCfg, "ActorCritic", [1024, 1024, 640], "_EquivalentMlpPolicy"),
            (whole_body_rl_cfg.EncoderPolicyCfg, "EncoderActorCritic", [512, 256, 128], "_MlpEncoder"),
        )
        for policy_cls, class_name, hidden_dims, run_name in variants:
            with self.subTest(policy=policy_cls.__name__):
                policy = policy_cls()
                self.assertEqual(policy.class_name, class_name)
                self.assertEqual(list(policy.actor_hidden_dims), hidden_dims)
                self.assertEqual(list(policy.critic_hidden_dims), hidden_dims)
                self.assertEqual(policy.init_noise_std, 1.0)
                self.assertEqual(policy.activation, "elu")
                self.assertEqual(whole_body_rl_cfg._policy_run_name(policy), run_name)

        moe_policy = whole_body_rl_cfg.MoEPolicyCfg()
        self.assertEqual(moe_policy.num_moe_experts, 8)
        self.assertEqual(list(moe_policy.moe_gate_hidden_dims), [128, 64])

        encoder_policy = whole_body_rl_cfg.EncoderPolicyCfg()
        for encoder_configs in (encoder_policy.encoder_configs, encoder_policy.critic_encoder_configs):
            motion_ref = encoder_configs.motion_ref
            self.assertIsInstance(motion_ref, whole_body_rl_cfg.MotionRefEncoderMlpCfg)
            self.assertEqual(list(motion_ref.hidden_sizes), [256, 128])
            self.assertEqual(motion_ref.nonlinearity, "CELU")
            self.assertEqual(motion_ref.output_size, 64)

        # MoE stays the active selection and the runner derives its suffix from it.
        runner_cfg = whole_body_rl_cfg.g1_shadowing_ppo_runner_cfg()
        self.assertIsInstance(runner_cfg.policy, whole_body_rl_cfg.MoEPolicyCfg)
        self.assertTrue(runner_cfg.run_name.startswith("_MoEPolicy"))
        self.assertTrue(whole_body_rl_cfg.g1_multi_reward_shadowing_ppo_runner_cfg().run_name.endswith("_Adv622"))

    def test_parkour_target_semantics(self) -> None:
        cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")
        rewards = cfg.rewards["rewards"]
        self.assertIn("dof_vel_limits", rewards)
        self.assertEqual(rewards["dof_vel_limits"].weight, -1.0)
        self.assertEqual(rewards["dof_vel_limits"].params["soft_ratio"], 0.9)

        self.assertEqual(ROUGH_TERRAINS_CFG.horizontal_scale, 0.05)
        self.assertEqual(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs"].step_width, 0.3)
        self.assertEqual(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs_high"].step_width, 1.5)
        self.assertEqual(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs_inv"].step_width, 0.3)
        self.assertEqual(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs_inv_high"].step_width, 1.5)
        self.assertIn("mesh_boxes", ROUGH_TERRAINS_CFG.sub_terrains)
        self.assertNotIn("dense_boxes", ROUGH_TERRAINS_CFG.sub_terrains)
        for sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.values():
            self.assertEqual(sub_terrain_cfg.wall_prob, [0.0, 0.0, 0.0, 0.0])

    def test_shadowing_active_presets(self) -> None:
        self.assertEqual(beyondmimic_plane_cfg.MOTION_NAME, "LafanSprint1")
        beyond_buffer = beyondmimic_plane_cfg.motion_reference_cfg.motion_buffers["LafanSprint1"]
        self.assertTrue(
            str(beyond_buffer.path).endswith("UbisoftLAFAN1_GMR_g1_29dof_torsoBase_retargetted_instinctnpz")
        )

        whole_buffer = next(iter(plane_shadowing_cfg.motion_reference_cfg.motion_buffers.values()))
        self.assertTrue(str(whole_buffer.path).endswith("NoKov-Marslab-Motions-instinctnpz/20251016_diveroll4_single"))
        self.assertIsNone(whole_buffer.filtered_motion_selection_filepath)
        self.assertEqual(whole_buffer.env_starting_stub_sampling_strategy, "independent")

        perceptive_cfg = load_env_cfg("Instinct-Perceptive-Shadowing-G1-v0")
        motion_reference = next(sensor for sensor in perceptive_cfg.scene.sensors if sensor.name == "motion_reference")
        motion_buffer = next(iter(motion_reference.motion_buffers.values()))
        self.assertEqual(os.path.expanduser(str(motion_buffer.path)), os.path.expanduser("~/Xyk/Datasets/her_leveled"))
        self.assertEqual(perceptive_cfg.scene.num_envs, 1024)
        generator = perceptive_cfg.scene.terrain.terrain_generator
        self.assertEqual(generator.size, (30, 16))
        self.assertEqual((generator.num_rows, generator.num_cols), (3, 3))
        terrain_cfg = generator.sub_terrains["motion_matched"]
        self.assertTrue(terrain_cfg.use_input_origin_frame)
        contact_sensor = next(sensor for sensor in perceptive_cfg.scene.sensors if sensor.name == "contact_forces")
        self.assertIs(type(contact_sensor), ContactSensorCfg)
        self.assertEqual(contact_sensor.reduce, "netforce")
        self.assertEqual(contact_sensor.fields, ("found", "force"))

        vae_buffer = perceptive_vae_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
        self.assertEqual(vae_buffer.max_origins_per_motion, 9)

    def test_perceptive_height_scanner_uses_mjlab_native_configuration(self) -> None:
        from mjlab.sensor import RayCastSensorCfg

        for task_name in (
            "Instinct-Perceptive-Shadowing-G1-v0",
            "Instinct-Perceptive-HOI-Shadowing-G1-v0",
        ):
            cfg = load_env_cfg(task_name)
            height_scanner = next(sensor for sensor in cfg.scene.sensors if sensor.name == "height_scanner")
            self.assertIs(type(height_scanner), RayCastSensorCfg)
            self.assertEqual(height_scanner.max_distance, 5.0)
            self.assertTrue(height_scanner.exclude_parent_body)
            self.assertEqual(height_scanner.include_geom_groups, (0,))

            height_scan = cfg.observations["critic"].terms["height_scan"]
            self.assertEqual(height_scan.params, {"sensor_name": "height_scanner"})
            self.assertEqual(height_scan.clip, [-20.0, 20.0])

    def test_non_raycast_changes_preserve_source_semantics(self) -> None:
        delay_periods = [actuator.delay_update_period for actuator in beyondmimic_g1_29dof_delayed_actuator_cfgs]
        self.assertEqual(len(set(delay_periods)), 5)
        self.assertEqual(delay_periods[0], delay_periods[2])
        self.assertEqual(delay_periods[5], delay_periods[6])

        task_sensors = {
            "Instinct-Locomotion-Flat-G1-v0": ("feet_contact_forces", "base_contact_forces"),
            "Instinct-Parkour-Target-Amp-G1-v0": ("contact_forces", "torso_contact_forces"),
            "Instinct-BeyondMimic-Plane-G1-v0": ("undesired_contact_forces",),
            "Instinct-Perceptive-Shadowing-G1-v0": ("contact_forces",),
            "Instinct-Shadowing-WholeBody-Plane-G1-v0": ("undesired_contact_forces",),
        }
        for task_name, sensor_names in task_sensors.items():
            cfg = load_env_cfg(task_name)
            sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
            for sensor_name in sensor_names:
                sensor = sensors[sensor_name]
                self.assertIsNone(sensor.secondary)
                self.assertEqual(sensor.reduce, "netforce")

        for task_name, sensor_name in (
            ("Instinct-Locomotion-Flat-G1-v0", "feet_contact_forces"),
            ("Instinct-Parkour-Target-Amp-G1-v0", "contact_forces"),
            ("Instinct-Perceptive-Shadowing-G1-v0", "contact_forces"),
            ("Instinct-Perceptive-HOI-Shadowing-G1-v0", "contact_forces"),
        ):
            cfg = load_env_cfg(task_name)
            sensor = next(sensor for sensor in cfg.scene.sensors if sensor.name == sensor_name)
            self.assertIs(type(sensor), ContactSensorCfg)
            self.assertEqual(sensor.fields, ("found", "force"))
            self.assertTrue(sensor.track_air_time)

        for task_name in (
            "Instinct-Parkour-Target-Amp-G1-v0",
            "Instinct-BeyondMimic-Plane-G1-v0",
            "Instinct-Perceptive-Shadowing-G1-v0",
            "Instinct-Perceptive-HOI-Shadowing-G1-v0",
        ):
            cfg = load_env_cfg(task_name)
            self.assertGreaterEqual(cfg.sim.contact_sensor_maxmatch, cfg.sim.nconmax)

        whole_body_cfg = load_env_cfg("Instinct-Shadowing-WholeBody-Plane-G1-v0")
        self.assertEqual(whole_body_cfg.scene.num_envs, 2048)

    def test_public_runner_configs_are_registry_sources(self) -> None:
        from instinct_mj.tasks.locomotion.config.g1.rl_cfg import G1FlatPPORunnerCfg
        from instinct_mj.tasks.shadowing.perceptive.config.g1.rl_cfg import (
            G1PerceptiveShadowingPPORunnerCfg,
            G1PerceptiveVaePPORunnerCfg,
        )

        cases = (
            ("Instinct-Locomotion-Flat-G1-v0", G1FlatPPORunnerCfg),
            ("Instinct-Perceptive-Shadowing-G1-v0", G1PerceptiveShadowingPPORunnerCfg),
            ("Instinct-Perceptive-Vae-G1-v0", G1PerceptiveVaePPORunnerCfg),
        )
        for task_name, cfg_type in cases:
            public_cfg = cfg_type()
            registered_cfg = load_instinct_rl_cfg(task_name)
            self.assertIsInstance(registered_cfg, cfg_type)
            self.assertEqual(public_cfg.to_dict(), registered_cfg.to_dict())
            self.assertIsNone(public_cfg.load_run)
            self.assertFalse(public_cfg.resume)


class RewardParityTest(unittest.TestCase):
    def test_air_time_uses_mjlab_found_contact_state(self) -> None:
        from mjlab.sensor import ContactMatch

        cfg = ContactSensorCfg(
            name="contact",
            primary=ContactMatch(mode="body", pattern="foot"),
            fields=("found",),
            reduce="netforce",
            track_air_time=True,
        )
        sensor = cfg.build()
        sensor._air_time_state = SimpleNamespace(
            current_air_time=torch.zeros((1, 1)),
            last_air_time=torch.zeros((1, 1)),
            current_contact_time=torch.zeros((1, 1)),
            last_contact_time=torch.zeros((1, 1)),
        )
        sensor._extract_sensor_data = lambda *_: SimpleNamespace(found=torch.tensor([[0.0]]))
        sensor._update_air_time_tracking(0.1)
        torch.testing.assert_close(sensor._air_time_state.current_air_time, torch.tensor([[0.1]]))
        torch.testing.assert_close(sensor._air_time_state.current_contact_time, torch.tensor([[0.0]]))

        sensor._extract_sensor_data = lambda *_: SimpleNamespace(found=torch.tensor([[0.0]]))
        sensor._update_air_time_tracking(0.1)
        torch.testing.assert_close(sensor._air_time_state.current_air_time, torch.tensor([[0.2]]))
        torch.testing.assert_close(sensor._air_time_state.current_contact_time, torch.tensor([[0.0]]))

        sensor._extract_sensor_data = lambda *_: SimpleNamespace(found=torch.tensor([[1.0]]))
        sensor._update_air_time_tracking(0.1)
        torch.testing.assert_close(sensor._air_time_state.last_air_time, torch.tensor([[0.3]]))
        torch.testing.assert_close(sensor._air_time_state.current_contact_time, torch.tensor([[0.1]]))

    def test_contact_monitor_reduces_mjlab_history_axis(self) -> None:
        force_history = torch.zeros((2, 2, 3, 3))
        force_history[0, 0, 1, 0] = 3.0
        force_history[0, 1, 2, 1] = 4.0
        force_history[1, 0, 0, 0] = 1.0
        force_history[1, 1, 1, 1] = 2.0

        term = object.__new__(ContactForceMonitorTerm)
        term._contact_sensor = SimpleNamespace(data=SimpleNamespace(force_history=force_history))
        term._body_ids = [0, 1]
        term._force_mean = torch.zeros(2)
        term._force_max = torch.zeros(2)
        term.update(dt=0.02)

        torch.testing.assert_close(term._force_mean, torch.tensor([3.5, 1.5]))
        torch.testing.assert_close(term._force_max, torch.tensor([4.0, 2.0]))


class TerrainFrameParityTest(unittest.TestCase):
    def test_input_origin_frame_keeps_zero_border_offset(self) -> None:
        import trimesh

        from instinct_mj.terrains.trimesh.mesh_terrains import _load_motion_matched_terrain_mesh

        mesh = trimesh.creation.box(extents=(4.0, 4.0, 1.0))
        mesh.apply_translation((0.0, 0.0, 2.0))
        with tempfile.TemporaryDirectory() as tmp_dir:
            mesh_path = os.path.join(tmp_dir, "terrain.stl")
            mesh.export(mesh_path)
            _, border_height = _load_motion_matched_terrain_mesh(
                terrain_abspath=mesh_path,
                terrain_file="terrain.stl",
                size=(4.0, 4.0),
                crop_to_size=True,
                use_input_origin_frame=True,
            )
        self.assertEqual(border_height, 0.0)


if __name__ == "__main__":
    unittest.main()
