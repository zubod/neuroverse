"""Paired Run-65 Reptile/PPO evaluation under abundant vs scarce food.

Both models start from immutable Run-65 checkpoints. Each is evaluated frozen and
after the same 10,240-step online adaptation budget. Paired task configurations
differ only in plant_count; hunger and thirst rise at the same rate.
No checkpoint is saved or promoted.
"""
import json
import statistics
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from train_transfer import make_env, evaluate, METRICS

SEEDS = (101, 202, 303)
WATER_CENTERS = ((8, 23), (23, 8))
PLANT_COUNTS = (12, 65)
TASKS = [
    {
        "water_center": center,
        "plant_count": plant_count,
        "toxicity_max": 0.30,
        "hunger_rate": 0.50,
        "thirst_rate": 0.50,
    }
    for center in WATER_CENTERS
    for plant_count in PLANT_COUNTS
]
ADAPTATION_STEPS = 10_240
EVAL_EPISODES = 20


def find_checkpoint(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {name} under {root}, found {len(matches)}")
    return matches[0]


def metric_means(report):
    return {metric: report["metrics"][metric]["mean"] for metric in METRICS}


def main():
    root = Path("artifacts/run65")
    out = Path("artifacts/resource_scarcity_comparison")
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for seed in SEEDS:
        reptile_path = find_checkpoint(root, f"reptile_ppo_seed_{seed}.zip")
        ppo_path = find_checkpoint(root, f"multitask_ppo_baseline_seed_{seed}.zip")
        for task_index, task in enumerate(TASKS):
            pair_index = WATER_CENTERS.index(task["water_center"])
            eval_seeds = list(range(81000 + pair_index * 100 + seed, 81000 + pair_index * 100 + seed + EVAL_EPISODES))
            row = {
                "training_seed": seed,
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "adaptation_steps": ADAPTATION_STEPS,
                "models": {},
            }
            for label, checkpoint in (("reptile", reptile_path), ("ppo", ppo_path)):
                env = make_env(task_config=task)
                env.seed(seed * 10000 + pair_index * 100)
                model = PPO.load(str(checkpoint), env=env, device="cpu")
                model.policy.optimizer.state.clear()
                frozen = evaluate(model, task, eval_seeds)
                model.learn(total_timesteps=ADAPTATION_STEPS, reset_num_timesteps=False)
                adapted = evaluate(model, task, eval_seeds)
                row["models"][label] = {
                    "checkpoint": checkpoint.name,
                    "frozen": metric_means(frozen),
                    "adapted": metric_means(adapted),
                    "frozen_episode_details": frozen["episodes_detail"],
                    "adapted_episode_details": adapted["episodes_detail"],
                    "adaptation_timesteps": int(model.num_timesteps),
                }
                env.close()
                del model
            records.append(row)
            (out / f"seed_{seed}_task_{task_index}.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    aggregate = {}
    for plant_count in PLANT_COUNTS:
        selected = [r for r in records if r["task_config"]["plant_count"] == plant_count]
        aggregate[str(plant_count)] = {}
        for label in ("reptile", "ppo"):
            aggregate[str(plant_count)][label] = {}
            for phase in ("frozen", "adapted"):
                aggregate[str(plant_count)][label][phase] = {
                    metric: statistics.fmean(r["models"][label][phase][metric] for r in selected)
                    for metric in METRICS
                }
    summary = {
        "experiment": "Paired Reptile vs PPO resource-scarcity evaluation",
        "source_checkpoint_artifact_id": 17614452869,
        "source_training_protocol": "Run 65 immutable checkpoints; no retraining of meta-initializations",
        "training_seeds": list(SEEDS),
        "task_configs": TASKS,
        "paired_design": "Each water center is tested with plant_count 12 and 65; all other task parameters are identical. Hunger and thirst rates are both 0.50.",
        "adaptation_steps_per_model_task": ADAPTATION_STEPS,
        "evaluation_episodes_per_model_task": EVAL_EPISODES,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "aggregate": aggregate,
        "records": records,
        "interpretation_guard": "Compare the paired plant-count conditions separately for Reptile and PPO. This evaluates resource scarcity and online adaptation; it does not by itself identify a unique causal mechanism or establish general learning-to-learn.",
    }
    (out / "resource_scarcity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
