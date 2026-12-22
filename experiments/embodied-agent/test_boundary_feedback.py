"""Regression probes for movement feedback at world boundaries.

The no-op test is an expected failure until the separately approved environment
fix is made. It records the desired contract without changing environment logic.
"""
import unittest

from environment import EmbodiedSurvivalEnv


class BoundaryMovementFeedbackTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_boundary_noop_is_reported_as_failed_action(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=5301)
        env.x, env.y = 0, 5
        env.hunger = 30.0
        env.thirst = 30.0
        env.energy = 80.0

        _, _, _, _, info = env.step(3)  # (-1, 0), clipped back to (0, 5)

        self.assertEqual((env.x, env.y), (0, 5))
        self.assertEqual(info["blocked_moves"], 1)
        self.assertEqual(env.last_action_success, 0.0)
        self.assertAlmostEqual(info["reward_components"]["invalid_action"], -0.006)
        self.assertAlmostEqual(
            info["episode_return"],
            info["reward_components"]["clipped_reward"]
            + info["reward_components"]["terminal_penalty"],
            places=7,
        )

    def test_move_along_boundary_that_changes_cell_is_successful(self):
        env = EmbodiedSurvivalEnv()
        env.reset(seed=5302)
        env.x, env.y = 0, 5
        env.hunger = 30.0
        env.thirst = 30.0
        env.energy = 80.0

        _, _, _, _, info = env.step(6)  # (0, +1), remains on x=0 but changes y

        self.assertEqual((env.x, env.y), (0, 6))
        self.assertEqual(info["blocked_moves"], 0)
        self.assertEqual(env.last_action_success, 1.0)
        self.assertAlmostEqual(info["reward_components"]["invalid_action"], 0.0)


if __name__ == "__main__":
    unittest.main()
