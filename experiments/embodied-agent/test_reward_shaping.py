import unittest

from environment import EmbodiedSurvivalEnv
from experiment_reptile_reward_shaping import WaterPotentialReward


class WaterPotentialRewardTests(unittest.TestCase):
    def test_approaching_water_produces_positive_shaping(self):
        env = WaterPotentialReward(
            EmbodiedSurvivalEnv(task_config={"water_center": (8, 8)}),
            coefficient=0.2,
            gamma=0.99,
        )
        env.reset(seed=123)
        base = env.unwrapped
        base.x, base.y = 4, 4
        before = env._potential()
        # Action 7 is (+1,+1), which moves from (4,4) closer to the water.
        _, _, terminated, truncated, info = env.step(7)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertGreater(info["water_potential_shaping"], 0.0)
        self.assertAlmostEqual(
            info["water_potential_shaping"],
            0.2 * (0.99 * env._potential() - before),
            places=7,
        )
        env.close()

    def test_moving_away_from_water_produces_negative_shaping(self):
        env = WaterPotentialReward(
            EmbodiedSurvivalEnv(task_config={"water_center": (8, 8)}),
            coefficient=0.2,
            gamma=0.99,
        )
        env.reset(seed=123)
        base = env.unwrapped
        base.x, base.y = 10, 10
        # The nearest water cell is (8,9); action 7 moves to (11,11), farther away.
        _, _, terminated, truncated, info = env.step(7)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertLess(info["water_potential_shaping"], 0.0)
        env.close()

    def test_zero_coefficient_preserves_original_reward(self):
        base_env = EmbodiedSurvivalEnv(task_config={"water_center": (8, 8)})
        wrapped = WaterPotentialReward(
            EmbodiedSurvivalEnv(task_config={"water_center": (8, 8)}),
            coefficient=0.0,
        )
        obs_a, _ = base_env.reset(seed=456)
        obs_b, _ = wrapped.reset(seed=456)
        self.assertTrue((obs_a == obs_b).all())
        _, reward_a, term_a, trunc_a, _ = base_env.step(2)
        _, reward_b, term_b, trunc_b, info_b = wrapped.step(2)
        self.assertEqual(reward_a, reward_b)
        self.assertEqual(term_a, term_b)
        self.assertEqual(trunc_a, trunc_b)
        self.assertEqual(info_b["water_potential_shaping"], 0.0)
        base_env.close()
        wrapped.close()


if __name__ == "__main__":
    unittest.main()
