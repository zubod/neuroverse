import unittest

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from diagnose_ppo_v2_inference_temperature import choose_action
from diagnose_maskable_ppo_v2_action_preferences import build_probes, masked_policy_probs
from train_maskable_ppo_v2 import collect_maskable_teacher_dataset, make_maskable_ppo, policy_state_sha256
from train_ppo_v2 import behavior_clone_policy


class MaskablePPOV2Tests(unittest.TestCase):
    def test_teacher_warm_start_uses_only_legal_actions_and_updates_actor(self):
        task = {"water_center": (16, 16), "plant_count": 20}
        reward_config = {
            "survival_bonus": 0.01,
            "need_relief_mode": "sum",
            "reward_clip_min": -10.0,
            "reward_clip_max": 10.0,
        }
        observations, actions, action_masks = collect_maskable_teacher_dataset(
            [task], episodes_per_task=1, seed_offset=1200,
            reward_config=reward_config,
        )
        self.assertEqual(observations.shape[1], EmbodiedSurvivalEnvV2.OBSERVATION_SIZE)
        self.assertEqual(action_masks.shape, (len(actions), 10))
        self.assertTrue(np.all((actions >= 0) & (actions < 10)))
        self.assertTrue(action_masks[np.arange(len(actions)), actions].all())

        env = DummyVecEnv([
            lambda: EmbodiedSurvivalEnvV2(task_configs=[task], reward_config=reward_config)
        ])
        model = make_maskable_ppo(env, seed=1201, ent_coef=0.005, target_kl=0.03)
        sample_obs = torch.as_tensor(observations[:32], dtype=torch.float32)
        sample_masks = torch.as_tensor(action_masks[:32], dtype=torch.bool)
        with torch.no_grad():
            masked_probs = model.policy.get_distribution(
                sample_obs, action_masks=sample_masks
            ).distribution.probs
        self.assertTrue(torch.all(masked_probs[~sample_masks] == 0).item())

        before = policy_state_sha256(model)
        metrics = behavior_clone_policy(
            model, observations[:512], actions[:512],
            epochs=1, batch_size=64, seed=1202,
            action_masks=action_masks[:512],
        )
        after = policy_state_sha256(model)
        self.assertNotEqual(before, after)
        self.assertEqual(metrics["samples"], 512)
        self.assertTrue(metrics["action_mask_aware"])
        self.assertGreater(metrics["final_teacher_action_accuracy"], 0.0)
        env.close()

    def test_fixed_state_audit_uses_exact_legal_action_masks(self):
        probes = build_probes()
        self.assertEqual(len(probes), 192)
        task = {"water_center": (24, 24), "plant_count": 10, "toxicity_max": 0.7}
        env = DummyVecEnv([lambda: EmbodiedSurvivalEnvV2(task_config=task)])
        model = make_maskable_ppo(env, seed=1210, ent_coef=0.005, target_kl=0.03)
        for probe in probes:
            mask = np.asarray(probe["action_mask"], dtype=np.bool_)
            self.assertTrue(mask.any())
            self.assertTrue(mask[probe["teacher_action"]])
            probs = masked_policy_probs(model, probe["observation"], mask)
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
            self.assertTrue(np.all(probs[~mask] == 0.0))
        env.close()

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
