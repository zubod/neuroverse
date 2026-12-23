import unittest

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from diagnose_ppo_v2_inference_temperature import choose_action


class MaskablePPOV2Tests(unittest.TestCase):
    def test_maskable_policy_never_samples_a_masked_action(self):
        task = {"water_center": (16, 16), "plant_count": 20}
        env = EmbodiedSurvivalEnvV2(task_config=task)
        model_env = DummyVecEnv([lambda: EmbodiedSurvivalEnvV2(task_config=task)])
        model = MaskablePPO(
            "MlpPolicy", model_env,
            policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}},
            n_steps=16, batch_size=8, n_epochs=1,
            seed=901, device="cpu", verbose=0,
        )
        obs, _ = env.reset(seed=902)
        for step_index in range(250):
            mask = env.action_masks()
            self.assertTrue(mask.any())
            action, _ = model.predict(obs, action_masks=mask, deterministic=False)
            action = int(np.asarray(action).item())
            self.assertTrue(mask[action], f"masked action {action} selected for mask {mask}")
            for temperature in (0.0, 0.5, 1.0, 2.0):
                sampled = choose_action(
                    model, obs, temperature, 100000 + step_index, action_masks=mask
                )
                self.assertTrue(
                    mask[sampled],
                    f"temperature {temperature} selected masked action {sampled} for mask {mask}",
                )
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset(seed=903 + step_index)
        env.close()
        model_env.close()


if __name__ == "__main__":
    unittest.main()
