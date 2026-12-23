import unittest
import numpy as np

from environment import EmbodiedSurvivalEnv, WORLD_SIZE


class EmbodiedSurvivalEnvTests(unittest.TestCase):
    def test_observation_shape_and_bounds(self):
        env = EmbodiedSurvivalEnv()
        for seed in range(100):
            obs, _ = env.reset(seed=seed)
            self.assertEqual(obs.shape, (17,))
            self.assertTrue(np.all(obs >= -1.0), f"observation below -1 for seed {seed}: {obs}")
            self.assertTrue(np.all(obs <= 1.0), f"observation above 1 for seed {seed}: {obs}")

    def test_seed_reproduces_initial_world(self):
        first = EmbodiedSurvivalEnv()
        second = EmbodiedSurvivalEnv()
        obs_a, _ = first.reset(seed=77)
        obs_b, _ = second.reset(seed=77)
        self.assertTrue(np.array_equal(obs_a, obs_b))
        self.assertEqual(first.plants, second.plants)

    def test_agent_can_drink_from_adjacent_tile(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=10)
        env.x, env.y = 14, 15
        env.thirst = 70.0
        _, _, terminated, _, info = env.step(9)
        self.assertFalse(terminated)
        self.assertEqual(info["water_drunk"], 1)
        self.assertLess(env.thirst, 50.0)

    def test_agent_can_eat_adjacent_non_toxic_plant(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=11)
        env.x, env.y = 4, 4
        env.tolerance = 0.5
        env.hunger = 70.0
        env.plants = [{"x":5,"y":4,"biomass":0.8,"nutrition":1.0,"toxicity":0.1}]
        _, _, terminated, _, info = env.step(8)
        self.assertFalse(terminated)
        self.assertEqual(info["food_eaten"], 1)
        self.assertLess(env.hunger, 50.0)

    def test_toxic_plant_is_not_eaten(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=12)
        env.x, env.y = 4, 4
        env.tolerance = 0.1
        env.hunger = 70.0
        env.plants = [{"x":5,"y":4,"biomass":0.8,"nutrition":1.0,"toxicity":0.9}]
        _, _, _, _, info = env.step(8)
        self.assertEqual(info["food_eaten"], 0)

    def test_action_and_failed_eating_diagnostics(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=13)
        env.x, env.y = 4, 4
        env.hunger = 70.0
        env.tolerance = 0.5
        env.plants = [{"x":5,"y":4,"biomass":0.8,"nutrition":1.0,"toxicity":0.1}]
        _, _, _, _, first = env.step(8)
        self.assertEqual(first["eat_attempts"], 1)
        self.assertEqual(first["food_eaten"], 1)
        self.assertEqual(first["failed_eat_attempts"], 0)
        env.plants = []
        _, _, _, _, second = env.step(8)
        self.assertEqual(second["eat_attempts"], 2)
        self.assertEqual(second["failed_eat_attempts"], 1)
        self.assertEqual(second["action_counts"][8], 2)
        self.assertAlmostEqual(
            second["episode_return"],
            second["reward_components"]["clipped_reward"]
            + second["reward_components"]["terminal_penalty"],
            places=7,
        )

    def test_default_reward_config_preserves_original_coefficients(self):
        env = EmbodiedSurvivalEnv()
        self.assertEqual(env.reward_config, {
            "survival_bonus": 0.002,
            "exploration_bonus": 0.015,
            "invalid_action_penalty": 0.006,
            "reward_clip_min": -0.1,
            "reward_clip_max": 0.1,
            "terminal_penalty": -1.0,
            "need_relief_mode": "sum",
            "potential_discount": 0.99,
        })
        env.close()

    def test_custom_survival_bonus_is_used_and_reported(self):
        env = EmbodiedSurvivalEnv(reward_config={"survival_bonus": 0.012})
        env.reset(seed=1234)
        _, reward, terminated, truncated, info = env.step(6)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["reward_components"]["survival_bonus"], 0.012)
        self.assertEqual(info["reward_config"]["survival_bonus"], 0.012)
        self.assertTrue(np.isfinite(reward))
        env.close()

    def test_max_need_relief_prioritizes_the_larger_survival_need(self):
        env = EmbodiedSurvivalEnv(reward_config={"need_relief_mode": "max"})
        drink_relief = env._calculate_need_relief(
            80.0, 20.0, 50.0, 80.43, 0.0, 50.0
        )
        eat_relief = env._calculate_need_relief(
            80.0, 20.0, 50.0, 50.43, 20.52, 50.0
        )
        self.assertLess(drink_relief, 0.0)
        self.assertGreater(eat_relief, 0.0)
        self.assertGreater(eat_relief, drink_relief)
        env.close()

    def test_unknown_need_relief_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            EmbodiedSurvivalEnv(reward_config={"need_relief_mode": "arbitrary"})

    def test_invalid_reward_config_is_rejected(self):
        with self.assertRaises(ValueError):
            EmbodiedSurvivalEnv(reward_config={"survival_bonus": -0.1})
        with self.assertRaises(ValueError):
            EmbodiedSurvivalEnv(reward_config={"unknown_bonus": 0.1})
        with self.assertRaises(ValueError):
            EmbodiedSurvivalEnv(reward_config={"reward_clip_min": 0.2, "reward_clip_max": 0.1})

    def test_gamma_matched_potential_reward_uses_discounted_next_potential(self):
        env = EmbodiedSurvivalEnv(
            reward_config={"need_relief_mode": "potential_sum", "potential_discount": 0.99}
        )
        old = (80.0, 30.0, 40.0)
        new = (55.0, 50.0, 60.0)
        old_phi = -(old[0] + old[1]) + 0.25 * old[2]
        new_phi = -(new[0] + new[1]) + 0.25 * new[2]
        expected = (0.99 * new_phi - old_phi) / 100.0
        actual = env._calculate_need_relief(*old, *new, terminated=False)
        self.assertAlmostEqual(actual, expected, places=10)
        env.close()

    def test_gamma_matched_potential_zeroes_next_potential_on_true_terminal(self):
        env = EmbodiedSurvivalEnv(
            reward_config={"need_relief_mode": "potential_sum", "potential_discount": 0.99}
        )
        old = (80.0, 30.0, 40.0)
        new = (100.0, 50.0, 60.0)
        old_phi = -(old[0] + old[1]) + 0.25 * old[2]
        expected = -old_phi / 100.0
        actual = env._calculate_need_relief(*old, *new, terminated=True)
        self.assertAlmostEqual(actual, expected, places=10)
        env.close()

    def test_cumulative_sum_need_relief_telescopes_to_episode_endpoint(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=441)
        initial = (env.hunger, env.thirst, env.energy)
        for action in [0, 7, 9, 3, 8, 6, 2, 9, 4, 1] * 20:
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        expected = (
            (initial[0] - env.hunger)
            + (initial[1] - env.thirst)
            + 0.25 * (env.energy - initial[2])
        ) / 100.0
        self.assertAlmostEqual(env.reward_totals["need_relief"], expected, places=8)
        env.close()

    def test_water_diagnostics_include_mean_distance_and_action_counts(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=14)
        env.x, env.y = 14, 15
        env.thirst = 70.0
        _, _, terminated, _, info = env.step(9)
        self.assertFalse(terminated)
        self.assertEqual(info["water_drunk"], 1)
        self.assertEqual(info["water_attempts"], 1)
        self.assertEqual(info["failed_drink_attempts"], 0)
        self.assertEqual(info["action_counts"][9], 1)
        self.assertEqual(info["water_distance_mean"], info["water_distance_final"])


    def test_water_distance_observation_matches_nearest_water_rule(self):
        env = EmbodiedSurvivalEnv(task_config={"water_center": (20, 20)})
        env.reset(seed=91)
        water_cells = env._water_cells()
        for x in range(WORLD_SIZE):
            for y in range(WORLD_SIZE):
                env.x, env.y = x, y
                obs = env._observation()
                decoded_x = (float(obs[3]) + 1.0) * 0.5 * (WORLD_SIZE - 1)
                decoded_y = (float(obs[4]) + 1.0) * 0.5 * (WORLD_SIZE - 1)
                self.assertAlmostEqual(decoded_x, x, places=5)
                self.assertAlmostEqual(decoded_y, y, places=5)
                observed_distance = (float(obs[12]) + 1.0) * (WORLD_SIZE - 1)
                nearest_distance = min(
                    abs(wx - x) + abs(wy - y) for wx, wy in water_cells
                )
                self.assertAlmostEqual(
                    observed_distance, nearest_distance, places=4,
                    msg=f"water-distance observation mismatch at {(x, y)}",
                )
                vector_distance = (
                    abs(float(obs[10])) + abs(float(obs[11]))
                ) * (WORLD_SIZE - 1)
                self.assertAlmostEqual(
                    vector_distance, nearest_distance, places=4,
                    msg=f"water direction vector mismatch at {(x, y)}",
                )


    def test_drink_success_matches_nearest_water_geometry_everywhere(self):
        water_center = (20, 20)
        water_cells = [
            (x, y)
            for x in (water_center[0] - 1, water_center[0])
            for y in (water_center[1] - 1, water_center[1], water_center[1] + 1)
        ]
        for x in range(WORLD_SIZE):
            for y in range(WORLD_SIZE):
                with self.subTest(position=(x, y)):
                    env = EmbodiedSurvivalEnv(task_config={"water_center": water_center})
                    env.reset(seed=92)
                    env.x, env.y = x, y
                    env.thirst = 50.0
                    nearest = min(abs(wx - x) + abs(wy - y) for wx, wy in water_cells)
                    _, _, terminated, _, info = env.step(9)
                    self.assertFalse(terminated)
                    self.assertEqual(info["water_drunk"], int(nearest <= 1))
                    self.assertEqual(info["failed_drink_attempts"], int(nearest > 1))
                    env.close()


    def test_float32_water_distance_round_trip_preserves_integer_bins(self):
        from diagnose_reptile_ppo_mechanics import distance_bin, thirst_bin

        max_distance = 2 * (WORLD_SIZE - 1)
        for true_distance in range(max_distance + 1):
            with self.subTest(true_distance=true_distance):
                # Match environment._observation(): unit(wd / (2 * (WORLD_SIZE - 1)))
                encoded = np.float32(
                    2.0 * (true_distance / max_distance) - 1.0
                )
                decoded = (float(encoded) + 1.0) * (WORLD_SIZE - 1)
                expected = (
                    "adjacent_le1" if true_distance <= 1 else
                    "near_2_4" if true_distance <= 4 else
                    "mid_5_10" if true_distance <= 10 else
                    "far_gt10"
                )
                self.assertEqual(distance_bin(decoded), expected)

        # Explicit regression for the original failure: distance 1 decodes just
        # above 1.0 in float32 and must still remain in the adjacent category.
        encoded_one = np.float32(2.0 * (1.0 / max_distance) - 1.0)
        decoded_one = (float(encoded_one) + 1.0) * (WORLD_SIZE - 1)
        self.assertGreater(decoded_one, 1.0)
        self.assertEqual(distance_bin(decoded_one), "adjacent_le1")

        for thirst, expected in ((35.0, "mid_35_70"), (70.0, "high_ge70")):
            encoded_thirst = np.float32(2.0 * (thirst / 100.0) - 1.0)
            decoded_thirst = (float(encoded_thirst) + 1.0) * 50.0
            self.assertEqual(thirst_bin(decoded_thirst), expected)

if __name__ == "__main__":
    unittest.main()
