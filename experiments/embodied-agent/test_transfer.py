import unittest
import numpy as np

from environment import EmbodiedSurvivalEnv
from train_transfer import META_TRAIN_TASKS, HELD_OUT_TASKS, ADAPTATION_BUDGETS


class TransferEnvironmentTests(unittest.TestCase):
    def test_meta_and_held_out_tasks_are_disjoint(self):
        train = {str(sorted(task.items())) for task in META_TRAIN_TASKS}
        held_out = {str(sorted(task.items())) for task in HELD_OUT_TASKS}
        self.assertEqual(len(META_TRAIN_TASKS), 32)
        self.assertEqual(len(HELD_OUT_TASKS), 4)
        self.assertTrue(train.isdisjoint(held_out))

    def test_held_out_tasks_use_unseen_water_positions_and_parameter_values(self):
        train_centers = {tuple(task["water_center"]) for task in META_TRAIN_TASKS}
        self.assertTrue(all(tuple(task["water_center"]) not in train_centers for task in HELD_OUT_TASKS))
        train_counts = {task["plant_count"] for task in META_TRAIN_TASKS}
        train_toxicity = {task["toxicity_max"] for task in META_TRAIN_TASKS}
        train_hunger = {task["hunger_rate"] for task in META_TRAIN_TASKS}
        train_thirst = {task["thirst_rate"] for task in META_TRAIN_TASKS}
        self.assertTrue(all(task["plant_count"] not in train_counts for task in HELD_OUT_TASKS))
        self.assertTrue(all(task["toxicity_max"] not in train_toxicity for task in HELD_OUT_TASKS))
        self.assertTrue(all(task["hunger_rate"] not in train_hunger for task in HELD_OUT_TASKS))
        self.assertTrue(all(task["thirst_rate"] not in train_thirst for task in HELD_OUT_TASKS))

    def test_task_config_changes_resource_layout_and_rates(self):
        task = {
            "water_center": (8, 23),
            "plant_count": 65,
            "toxicity_max": 0.55,
            "hunger_rate": 0.45,
            "thirst_rate": 0.53,
        }
        env = EmbodiedSurvivalEnv(task_config=task)
        env.reset(seed=19)
        self.assertEqual(len(env.plants), 65)
        self.assertEqual(env._water_target(), min(
            env._water_cells(),
            key=lambda p: abs(p[0]-env.x) + abs(p[1]-env.y)
        ))
        self.assertEqual(env.task_config["water_center"], (8, 23))
        self.assertAlmostEqual(env.task_config["hunger_rate"], 0.45)
        self.assertTrue(all(p["toxicity"] <= 0.55 for p in env.plants))

    def test_task_sampling_is_seed_reproducible(self):
        first = EmbodiedSurvivalEnv(task_configs=META_TRAIN_TASKS)
        second = EmbodiedSurvivalEnv(task_configs=META_TRAIN_TASKS)
        obs_a, _ = first.reset(seed=1234)
        obs_b, _ = second.reset(seed=1234)
        self.assertTrue(np.array_equal(obs_a, obs_b))
        self.assertEqual(first.task_config, second.task_config)
        self.assertEqual(first.plants, second.plants)

    def test_observations_stay_in_bounds_for_all_held_out_tasks(self):
        for index, task in enumerate(HELD_OUT_TASKS):
            env = EmbodiedSurvivalEnv(task_config=task)
            for seed in range(10):
                obs, _ = env.reset(seed=10_000 + index * 100 + seed)
                self.assertEqual(obs.shape, (17,))
                self.assertTrue(np.all(obs >= -1.0))
                self.assertTrue(np.all(obs <= 1.0))

    def test_adaptation_budgets_are_exact_rollout_multiples(self):
        self.assertEqual(ADAPTATION_BUDGETS, (0, 1024, 5120, 10240))
        self.assertTrue(all(budget % 256 == 0 for budget in ADAPTATION_BUDGETS))



    def test_water_obstacle_tracks_configured_location(self):
        task = {"water_center": (8, 23), "plant_count": 65, "toxicity_max": 0.55,
                "hunger_rate": 0.45, "thirst_rate": 0.53}
        env = EmbodiedSurvivalEnv(task_config=task)
        env.reset(seed=7)
        env.x, env.y = 15, 15
        env.visited.fill(False)
        env.visited[15, 15] = True
        env.step(7)
        self.assertEqual((env.x, env.y), (16, 16))
        env.x, env.y = 7, 22
        env.visited.fill(False)
        env.visited[7, 22] = True
        env.step(7)
        self.assertEqual((env.x, env.y), (7, 22))

    def test_water_attempts_are_counted_and_success_requires_adjacency(self):
        task = {"water_center": (8, 23), "plant_count": 65, "toxicity_max": 0.55,
                "hunger_rate": 0.45, "thirst_rate": 0.53}
        env = EmbodiedSurvivalEnv(task_config=task)
        env.reset(seed=11)
        env.x, env.y = 0, 0
        _, _, _, _, info = env.step(9)
        self.assertEqual(info["water_attempts"], 1)
        self.assertEqual(info["water_drunk"], 0)
        env.x, env.y = 7, 21
        _, _, _, _, info = env.step(9)
        self.assertEqual(info["water_attempts"], 2)
        self.assertEqual(info["water_drunk"], 1)
        self.assertEqual(info["water_distance"], 1)

if __name__ == "__main__":
    unittest.main()
