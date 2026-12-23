"""Trace Reptile/PPO action-policy dynamics during held-out online adaptation.

Uses immutable Run-65 checkpoints. Captures deterministic action counts and mean
categorical action probabilities at budgets 0/1024/5120/10240 on the same held-out
resource-scarcity tasks and evaluation seeds. No checkpoints are saved or promoted.
"""
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import obs_as_tensor

from environment import EmbodiedSurvivalEnv, WORLD_SIZE
from train_transfer import make_env, METRICS

SEEDS = (101, 202, 303)
WATER_CENTERS = ((8, 23), (23, 8))
PLANT_COUNTS = (12, 65)
TASKS = [
    {
        "water_center": center,
        "plant_count": count,
        "toxicity_max": 0.30,
        "hunger_rate": 0.50,
        "thirst_rate": 0.50,
    }
    for center in WATER_CENTERS
    for count in PLANT_COUNTS
]
BUDGETS = (0, 1024, 5120, 10240)
EPISODES = 20


def evaluate_policy_dynamics(model, task, seeds):
    env = EmbodiedSurvivalEnv(task_config=task)
    action_counts = np.zeros(10, dtype=np.int64)
    probability_sums = {
        "all": np.zeros(10, dtype=np.float64),
        "high_thirst": np.zeros(10, dtype=np.float64),
        "adjacent_water": np.zeros(10, dtype=np.float64),
        "high_thirst_adjacent_water": np.zeros(10, dtype=np.float64),
        "within_15_water": np.zeros(10, dtype=np.float64),
        "high_thirst_within_15_water": np.zeros(10, dtype=np.float64),
    }
    probability_counts = {key: 0 for key in probability_sums}
    distance_probability_sums = {}
    distance_probability_counts = {}
    rows = []
    model.policy.set_training_mode(False)

    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            obs_tensor = obs_as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1), model.device)
            with torch.no_grad():
                probs = model.policy.get_distribution(obs_tensor).distribution.probs[0].cpu().numpy()
            thirst_value = (float(obs[1]) + 1.0) * 50.0
            thirst_high = bool(thirst_value >= 65.0 - 1e-4)  # tolerance for float32 boundary decode
            water_distance = (float(obs[12]) + 1.0) * (WORLD_SIZE - 1)
            rounded_distance = int(round(water_distance))
            if abs(water_distance - rounded_distance) > 1e-4:
                raise RuntimeError(f"non-integer decoded Manhattan water distance: {water_distance}")
            adjacent_water = rounded_distance <= 1
            within_15_water = rounded_distance <= 15
            buckets = ["all"]
            if thirst_high:
                buckets.append("high_thirst")
            if adjacent_water:
                buckets.append("adjacent_water")
            if thirst_high and adjacent_water:
                buckets.append("high_thirst_adjacent_water")
            if within_15_water:
                buckets.append("within_15_water")
            if thirst_high and within_15_water:
                buckets.append("high_thirst_within_15_water")
            distance_key = str(rounded_distance)
            distance_probability_sums.setdefault(distance_key, np.zeros(10, dtype=np.float64))
            distance_probability_counts[distance_key] = distance_probability_counts.get(distance_key, 0) + 1
            distance_probability_sums[distance_key] += probs
            for bucket in buckets:
                probability_sums[bucket] += probs
                probability_counts[bucket] += 1

            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
            action_counts[action] += 1
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        rows.append({key: float(info[key]) for key in METRICS})
        rows[-1]["termination_reason"] = info["termination_reason"]
        rows[-1]["action_counts"] = list(info["action_counts"])

    env.close()
    means = {
        key: (probability_sums[key] / probability_counts[key]).tolist()
        if probability_counts[key] else None
        for key in probability_sums
    }
    metrics = {
        metric: statistics.fmean(row[metric] for row in rows)
        for metric in METRICS
    }
    return {
        "episodes": len(rows),
        "metrics": metrics,
        "episode_details": rows,
        "deterministic_action_counts": action_counts.tolist(),
        "mean_action_probabilities": means,
        "probability_sample_counts": probability_counts,
        "visited_water_distance_histogram": distance_probability_counts,
        "visited_distance_action_probabilities": {
            key: (distance_probability_sums[key] / distance_probability_counts[key]).tolist()
            for key in sorted(distance_probability_counts, key=int)
        },
    }


def main():
    root = Path("artifacts/run65")
    # actions/download-artifact@v4 nests a single downloaded artifact in its artifact-name directory.
    if not any(root.glob("reptile_ppo_seed_*.zip")):
        nested = list(root.glob("*/reptile_ppo_seed_*.zip"))
        if nested:
            root = nested[0].parent
    out = Path("artifacts/reptile_adaptation_dynamics")
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for seed in SEEDS:
        checkpoints = {
            "reptile": root / f"reptile_ppo_seed_{seed}.zip",
            "ppo": root / f"multitask_ppo_baseline_seed_{seed}.zip",
        }
        for label, path in checkpoints.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing immutable Run-65 checkpoint: {path}")

        for task_index, task in enumerate(TASKS):
            center_index = WATER_CENTERS.index(task["water_center"])
            eval_seeds = list(range(91000 + center_index * 100 + seed,
                                    91000 + center_index * 100 + seed + EPISODES))
            row = {
                "training_seed": seed,
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "adaptation_budgets": list(BUDGETS),
                "models": {},
            }
            for label, path in checkpoints.items():
                train_env = make_env(task_config=task)
                train_env.seed(seed * 10000 + center_index * 100)
                model = PPO.load(str(path), env=train_env, device="cpu")
                model.policy.optimizer.state.clear()
                phases = {}
                previous = 0
                for budget in BUDGETS:
                    increment = budget - previous
                    if increment:
                        model.learn(total_timesteps=increment, reset_num_timesteps=False)
                    phases[str(budget)] = evaluate_policy_dynamics(model, task, eval_seeds)
                    previous = budget
                row["models"][label] = {
                    "source_checkpoint": path.name,
                    "phases": phases,
                    "final_num_timesteps": int(model.num_timesteps),
                }
                train_env.close()
                del model
            records.append(row)
            (out / f"seed_{seed}_task_{task_index}.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    summary = {
        "experiment": "Run-65 Reptile/PPO policy dynamics during held-out adaptation",
        "source_artifact_id": 17614452869,
        "training_seeds": list(SEEDS),
        "tasks": TASKS,
        "adaptation_budgets": list(BUDGETS),
        "evaluation_episodes_per_phase": EPISODES,
        "records": records,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "interpretation_guard": (
            "Action distributions and behavior changes are diagnostic. They do not alone "
            "establish a causal mechanism or general learning-to-learn."
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
