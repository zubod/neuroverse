import unittest

import numpy as np
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import policy_state_sha256
from train_maskable_transfer import (
    ADAPTATION_TARGET_KL,
    ADAPTATION_ENTROPY,
    aggregate,
    clear_optimizer_state,
    make_env,
    make_maskable_ppo,
)
from train_transfer import ADAPTATION_BUDGETS, HELD_OUT_TASKS, META_TRAIN_TASKS


class MaskableTransferTests(unittest.TestCase):
    def test_meta_and_held_out_task_sets_are_disjoint(self):
        self.assertEqual(len(META_TRAIN_TASKS), 32)
        self.assertEqual(len(HELD_OUT_TASKS), 4)
        train = {str(sorted(task.items())) for task in META_TRAIN_TASKS}
        held_out = {str(sorted(task.items())) for task in HELD_OUT_TASKS}
        self.assertTrue(train.isdisjoint(held_out))
        self.assertTrue(all(budget % (256 * 4) == 0 for budget in ADAPTATION_BUDGETS))
        self.assertEqual(ADAPTATION_BUDGETS, (0, 1024, 5120, 10240))

    def test_maskable_policy_uses_live_action_masks_and_optimizer_reset_preserves_weights(self):
        task = {"water_center": (16, 16), "plant_count": 20}
        env = make_env(task_config=task, n_envs=1)
        model = make_maskable_ppo(
            env, seed=77101,
            ent_coef=ADAPTATION_ENTROPY,
            target_kl=ADAPTATION_TARGET_KL,
        )
        model.learn(total_timesteps=256)
        self.assertGreater(len(model.policy.optimizer.state), 0)
        before = policy_state_sha256(model)
        cleared = clear_optimizer_state(model)
        self.assertGreater(cleared, 0)
        self.assertEqual(len(model.policy.optimizer.state), 0)
        self.assertEqual(before, policy_state_sha256(model))

        probe_env = EmbodiedSurvivalEnvV2(task_config=task)
        obs, _ = probe_env.reset(seed=77102)
        mask = probe_env.action_masks()
        self.assertTrue(mask.any())
        action, _ = model.predict(obs, action_masks=mask, deterministic=False)
        self.assertTrue(mask[int(np.asarray(action).item())])
        probe_env.close()
        env.close()

    def test_aggregate_compares_adapted_policy_to_frozen_zero_shot(self):
        metrics = ("survival_steps", "episode_return", "water_drunk", "water_distance_final")
        methods = (
            "frozen_meta_policy",
            "meta_initialization_adapted",
            "random_initialization_scratch",
        )
        task = {"task_index": 0, "curves": {}}
        for method in methods:
            task["curves"][method] = {}
            budgets = ("0",) if method == "frozen_meta_policy" else ("0", "1024", "5120", "10240")
            for budget in budgets:
                task["curves"][method][budget] = {
                    "metrics": {
                        metric: {"mean": float(
                            100 + (20 if method == "meta_initialization_adapted" and budget != "0" else 0)
                            - (10 if method == "random_initialization_scratch" else 0)
                        )} for metric in metrics
                    }
                }
        seed = {"training_seed": 101, "held_out_task_results": [task]}
        result = aggregate([seed])
        self.assertEqual(result["0"]["frozen_meta_policy"]["survival_steps"]["mean_across_seed_task_groups"], 100.0)
        self.assertEqual(result["1024"]["frozen_meta_policy"]["survival_steps"]["mean_across_seed_task_groups"], 100.0)
        self.assertEqual(result["1024"]["paired_deltas"]["meta_minus_frozen_meta_policy"]["survival_steps"]["mean"], 20.0)
        self.assertEqual(result["1024"]["paired_deltas"]["meta_minus_random_initialization_scratch"]["survival_steps"]["mean"], 30.0)


if __name__ == "__main__":
    unittest.main()
