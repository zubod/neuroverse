import unittest

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from train_ppo_v2 import (
    baseline_action_v2,
    behavior_clone_policy,
    collect_teacher_dataset,
)


class PPOImitationTests(unittest.TestCase):
    def test_teacher_never_selects_unavailable_interactions_or_illegal_moves(self):
        env = EmbodiedSurvivalEnvV2(task_config={"plant_count": 20})
        obs, _ = env.reset(seed=1234)
        for _ in range(500):
            action = baseline_action_v2(obs)
            if action < 8:
                self.assertGreater(obs[17 + action], 0.0)
            elif action == 8:
                self.assertGreater(obs[15], 0.0)
            else:
                self.assertGreater(obs[16], 0.0)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        env.close()

    def test_behavior_cloning_reduces_teacher_cross_entropy(self):
        task = {
            "water_center": (8, 23), "plant_count": 35,
            "toxicity_max": 0.6, "hunger_rate": 0.45, "thirst_rate": 0.53,
        }
        observations, actions = collect_teacher_dataset([task], 1, 20261224)
        observations = observations[:512]
        actions = actions[:512]
        self.assertEqual(observations.shape, (512, 25))
        self.assertEqual(actions.shape, (512,))
        env = DummyVecEnv([lambda: EmbodiedSurvivalEnvV2(task_config=task)])
        model = PPO(
            "MlpPolicy", env,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
            n_steps=16, batch_size=8, n_epochs=1,
            seed=50101, device="cpu", verbose=0,
        )
        metrics = behavior_clone_policy(
            model, observations, actions, epochs=8, batch_size=64, seed=7
        )
        self.assertEqual(metrics["samples"], 512)
        self.assertLess(metrics["final_cross_entropy"], metrics["initial_cross_entropy"])
        self.assertGreaterEqual(metrics["final_teacher_action_accuracy"], 0.0)
        self.assertLessEqual(metrics["final_teacher_action_accuracy"], 1.0)
        env.close()


if __name__ == "__main__":
    unittest.main()
