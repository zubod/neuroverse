import unittest

import numpy as np

from environment import EmbodiedSurvivalEnv
from environment_v2 import EmbodiedSurvivalEnvV2


class EmbodiedSurvivalV2Tests(unittest.TestCase):
    def make_env(self, center, position, plant):
        env = EmbodiedSurvivalEnvV2(task_config={
            "water_center": center,
            "plant_count": 10,
            "toxicity_max": 0.8,
        })
        env.reset(seed=123)
        env.x, env.y = position
        env.hunger = 60.0
        env.thirst = 70.0
        env.energy = 80.0
        env.age = 40
        env.tolerance = 0.5
        env.last_action_success = 1.0
        env.plants = [dict(plant)]
        env.visited.fill(False)
        env.visited[env.x, env.y] = True
        return env

    def test_observation_shape_dtype_and_bounds(self):
        env = EmbodiedSurvivalEnvV2()
        obs, _ = env.reset(seed=2026)
        self.assertEqual(obs.shape, (25,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))
        obs, _, terminated, truncated, _ = env.step(6)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(obs.shape, (25,))
        self.assertTrue(env.observation_space.contains(obs))
        env.close()

    def test_observation_is_translation_invariant_when_local_geometry_matches(self):
        plant_a = {"x": 5, "y": 7, "biomass": 0.8, "nutrition": 1.0, "toxicity": 0.2}
        plant_b = {"x": 17, "y": 19, "biomass": 0.8, "nutrition": 1.0, "toxicity": 0.2}
        a = self.make_env((8, 8), (6, 6), plant_a)
        b = self.make_env((20, 20), (18, 18), plant_b)
        obs_a, obs_b = a._observation(), b._observation()
        np.testing.assert_array_equal(obs_a, obs_b)
        a.close()
        b.close()

    def test_nearest_edible_plant_is_selected_over_closer_toxic_plant(self):
        env = EmbodiedSurvivalEnvV2(task_config={"plant_count": 10})
        env.reset(seed=44)
        env.x, env.y = 10, 10
        env.tolerance = 0.2
        env.plants = [
            {"x": 11, "y": 10, "biomass": 0.9, "nutrition": 1.0, "toxicity": 0.9},
            {"x": 13, "y": 10, "biomass": 0.7, "nutrition": 1.0, "toxicity": 0.1},
        ]
        plant = env._observation_plant()
        self.assertEqual((plant["x"], plant["y"]), (13, 10))
        obs = env._observation()
        self.assertGreater(obs[4], 0.0)
        self.assertLess(obs[4], 1.0)
        env.close()

    def test_affordance_flags_match_exact_environment_preconditions(self):
        env = EmbodiedSurvivalEnvV2(task_config={"water_center": (16, 16), "plant_count": 10})
        env.reset(seed=55)
        env.x, env.y = 14, 15
        env.tolerance = 0.5
        env.plants = [
            {"x": 14, "y": 16, "biomass": 0.5, "nutrition": 1.0, "toxicity": 0.2}
        ]
        obs = env._observation()
        self.assertEqual(obs[15], 1.0)
        self.assertEqual(obs[16], 1.0)
        self.assertTrue(all(v in (-1.0, 1.0) for v in obs[17:25]))
        env.close()

    def test_move_legality_flags_match_step_geometry(self):
        env = EmbodiedSurvivalEnvV2(task_config={"water_center": (16, 16), "plant_count": 10})
        env.reset(seed=66)
        env.x, env.y = 0, 5
        obs = env._observation()
        # Action 3 moves left and is clipped to a no-op; action 6 moves down.
        self.assertEqual(obs[17 + 3], -1.0)
        self.assertEqual(obs[17 + 6], 1.0)
        env.x, env.y = 15, 15
        obs = env._observation()
        # Action 7 enters the water obstacle at (16,16).
        self.assertEqual(obs[17 + 7], -1.0)
        env.close()

    def test_action_masks_match_exact_legal_moves_and_interaction_affordances(self):
        env = EmbodiedSurvivalEnvV2(task_config={"water_center": (16, 16), "plant_count": 10})
        env.reset(seed=771)
        env.x, env.y = 14, 15
        env.plants = [
            {"x": 14, "y": 16, "biomass": 0.5, "nutrition": 1.0, "toxicity": 0.2}
        ]
        observation = env._observation()
        mask = env.action_masks()
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, (10,))
        np.testing.assert_array_equal(mask[:8], observation[17:25] > 0.0)
        self.assertEqual(bool(mask[8]), observation[15] > 0.0)
        self.assertEqual(bool(mask[9]), observation[16] > 0.0)
        self.assertTrue(mask.any())
        env.close()

    def test_action_mask_always_leaves_at_least_one_legal_action(self):
        env = EmbodiedSurvivalEnvV2()
        for seed in range(100):
            env.reset(seed=seed)
            mask = env.action_masks()
            self.assertEqual(mask.shape, (10,))
            self.assertTrue(mask.any(), f"no legal action at seed {seed}")
        env.close()

    def test_observation_contains_no_absolute_coordinate_channels(self):
        env = EmbodiedSurvivalEnvV2()
        env.reset(seed=77)
        self.assertEqual(env.observation_space.shape, (25,))
        self.assertFalse(hasattr(env, "absolute_coordinate_observation"))
        env.close()

    def test_unclipped_reward_components_reconcile_exactly(self):
        env = EmbodiedSurvivalEnvV2(
            reward_config={"reward_clip_min": -10.0, "reward_clip_max": 10.0}
        )
        env.reset(seed=991)
        for action in [0, 7, 9, 3, 8, 6, 2, 9, 4, 1] * 8:
            _, _, terminated, truncated, info = env.step(action)
            components = info["reward_components"]
            expected = (
                components["need_relief"] + components["survival_bonus"]
                + components["exploration"] + components["invalid_action"]
            )
            self.assertAlmostEqual(components["clipped_reward"], expected, places=8)
            self.assertAlmostEqual(info["episode_return"], components["clipped_reward"], places=8)
            if terminated or truncated:
                break
        env.close()

    def test_reward_clip_caps_large_positive_need_relief(self):
        env = EmbodiedSurvivalEnvV2(task_config={"water_center": (16, 16)})
        env.reset(seed=992)
        env.x, env.y = 14, 15
        env.thirst = 90.0
        _, reward, terminated, truncated, info = env.step(9)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["water_drunk"], 1)
        self.assertEqual(reward, 0.1)
        self.assertGreater(info["reward_components"]["need_relief"] +
                           info["reward_components"]["survival_bonus"], reward)
        env.close()

    def test_v2_preserves_v1_transition_reward_and_episode_dynamics(self):
        task = {
            "water_center": (8, 23), "plant_count": 25,
            "toxicity_max": 0.7, "hunger_rate": 0.45, "thirst_rate": 0.53,
        }
        v1 = EmbodiedSurvivalEnv(task_config=task)
        v2 = EmbodiedSurvivalEnvV2(task_config=task)
        v1.reset(seed=8801)
        v2.reset(seed=8801)
        actions = [0, 7, 9, 3, 8, 6, 2, 9, 4, 1] * 30
        for action in actions:
            _, reward1, term1, trunc1, info1 = v1.step(action)
            _, reward2, term2, trunc2, info2 = v2.step(action)
            self.assertEqual(reward1, reward2)
            self.assertEqual(term1, term2)
            self.assertEqual(trunc1, trunc2)
            self.assertEqual(info1, info2)
            self.assertEqual((v1.x, v1.y), (v2.x, v2.y))
            self.assertEqual((v1.hunger, v1.thirst, v1.energy),
                             (v2.hunger, v2.thirst, v2.energy))
            if term1 or trunc1:
                break
        v1.close()
        v2.close()


if __name__ == "__main__":
    unittest.main()
