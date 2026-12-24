import unittest

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import make_maskable_ppo
from train_maskable_dagger_v2 import collect_student_state_labels, summarize_stages


class MaskableDaggerTests(unittest.TestCase):
    def test_stage_summary_includes_deterministic_and_stochastic_student_metrics(self):
        metrics = ("survival_steps", "water_drunk", "episode_return", "water_distance_final")
        methods = ("teacher_rule", "student_maskable_deterministic", "student_maskable_stochastic")
        stages = {}
        for stage_name in ("initial_bc", "dagger_round_1"):
            stages[stage_name] = {}
            for method in methods:
                value = 3000.0 if method == "teacher_rule" else (250.0 if method.endswith("deterministic") else 140.0)
                stages[stage_name][method] = {
                    "metrics": {metric: {"mean": value} for metric in metrics}
                }
        seed = {"held_out_task_results": [{"stages": stages}]}
        result = summarize_stages([seed], dagger_rounds=1)
        self.assertEqual(
            result["dagger_round_1"]["student_maskable_stochastic"]["survival_steps"]["mean_across_seed_task_groups"],
            140.0,
        )
        self.assertEqual(
            result["initial_bc"]["student_maskable_deterministic"]["survival_steps"]["mean_across_seed_task_groups"],
            250.0,
        )

    def test_student_state_collection_keeps_legal_teacher_labels_and_masks(self):
        task = {"water_center": (16, 16), "plant_count": 20}
        env = DummyVecEnv([
            lambda: EmbodiedSurvivalEnvV2(
                task_config=task,
                reward_config={
                    "survival_bonus": 0.01,
                    "need_relief_mode": "sum",
                    "reward_clip_min": -10.0,
                    "reward_clip_max": 10.0,
                },
            )
        ])
        model = make_maskable_ppo(env, seed=88101, ent_coef=0.005, target_kl=0.03)
        observations, actions, masks, record = collect_student_state_labels(
            model, [task], episodes_per_task=1, seed_offset=88102
        )
        self.assertEqual(observations.shape[1], EmbodiedSurvivalEnvV2.OBSERVATION_SIZE)
        self.assertEqual(masks.shape, (len(actions), 10))
        self.assertTrue(masks[np.arange(len(actions)), actions].all())
        self.assertTrue(masks.any(axis=1).all())
        self.assertEqual(record["episodes"], 1)
        self.assertEqual(record["samples"], len(actions))
        self.assertEqual(sum(record["teacher_action_counts"]), len(actions))
        self.assertEqual(sum(record["student_action_counts"]), len(actions))
        self.assertGreater(record["episode_records"][0]["survival_steps"], 0)
        env.close()


if __name__ == "__main__":
    unittest.main()
