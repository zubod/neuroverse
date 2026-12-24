"""Matched deterministic-vs-stochastic inference audit for Run #357.

Evaluates immutable frozen and 10,240-step adapted Reptile checkpoints on the
same held-out task/episode seeds under deterministic and stochastic masked
inference. No training, optimizer steps, checkpoint writes, or promotions.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


HELD_OUT_TASKS = [
    {"water_center": (8, 23), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (23, 8), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (8, 23), "plant_count": 110, "toxicity_max": 0.90,
     "hunger_rate": 0.58, "thirst_rate": 0.70},
    {"water_center": (23, 8), "plant_count": 110, "toxicity_max": 0.90,
     "hunger_rate": 0.58, "thirst_rate": 0.70},
]


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def run_episode(model, task, eval_seed, mode, sampling_seed):
    random.seed(int(sampling_seed))
    np.random.seed(int(sampling_seed) % (2**32 - 1))
    torch.manual_seed(int(sampling_seed))
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    done = False
    positions = Counter()
    steps = 0
    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        action, _ = model.predict(
            obs, deterministic=(mode == "deterministic"), action_masks=mask
        )
        obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        positions[(int(env.x), int(env.y))] += 1
        steps += 1
        done = bool(terminated or truncated)
    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "final_hunger": float(info["hunger"]),
        "final_thirst": float(info["thirst"]),
        "final_energy": float(info["energy"]),
        "action_counts": [int(x) for x in info["action_counts"]],
        "unique_positions": len(positions),
        "repeated_position_visits": sum(v - 1 for v in positions.values() if v > 1),
        "position_revisit_rate": (
            float(sum(v - 1 for v in positions.values() if v > 1)) / max(steps, 1)
        ),
    }
    env.close()
    return result


def stats(values):
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "population_sd": statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=8)
    parser.add_argument("--eval-seed-base", type=int, default=700000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_stochastic_audit"))
    args = parser.parse_args()
    if args.episodes_per_task < 5:
        raise SystemExit("at least five paired episodes per held-out task are required")

    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 matched deterministic/stochastic inference audit",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "configuration": {
            "held_out_tasks": HELD_OUT_TASKS,
            "episodes_per_task_per_training_seed": args.episodes_per_task,
            "training_seeds": [int(x["training_seed"]) for x in summary["seed_results"]],
            "inference_modes": ["deterministic", "stochastic"],
            "models": ["reptile_frozen", "reptile_adapted_10240"],
        },
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "matched_groups": [],
    }

    for seed_record in summary["seed_results"]:
        train_seed = int(seed_record["training_seed"])
        frozen_path = locate(args.reptile_artifact_root, seed_record["reptile_checkpoint"])
        frozen = MaskablePPO.load(str(frozen_path), device="cpu")
        for task_index, task in enumerate(HELD_OUT_TASKS):
            task_record = next(
                x for x in seed_record["held_out_task_results"]
                if int(x["task_index"]) == task_index
            )
            adapted_path = locate(
                args.reptile_artifact_root,
                task_record["adapted_checkpoints"]["reptile"]["checkpoint"],
            )
            adapted = MaskablePPO.load(str(adapted_path), device="cpu")
            for episode_index in range(args.episodes_per_task):
                eval_seed = args.eval_seed_base + train_seed * 10_000 + task_index * 100 + episode_index
                group = {
                    "training_seed": train_seed,
                    "task_index": task_index,
                    "task_config": task,
                    "episode_index": episode_index,
                    "evaluation_seed": eval_seed,
                    "results": {},
                }
                for mode in ("deterministic", "stochastic"):
                    for label, model in (
                        ("reptile_frozen", frozen),
                        ("reptile_adapted_10240", adapted),
                    ):
                        sampling_seed = eval_seed + (0 if mode == "deterministic" else 1_000_000_000)
                        group["results"][f"{label}_{mode}"] = run_episode(
                            model, task, eval_seed, mode, sampling_seed
                        )
                for mode in ("deterministic", "stochastic"):
                    frozen_result = group["results"][f"reptile_frozen_{mode}"]
                    adapted_result = group["results"][f"reptile_adapted_10240_{mode}"]
                    group[f"survival_delta_adapted_minus_frozen_{mode}"] = (
                        adapted_result["survival_steps"] - frozen_result["survival_steps"]
                    )
                    group[f"water_delta_adapted_minus_frozen_{mode}"] = (
                        adapted_result["water_drunk"] - frozen_result["water_drunk"]
                    )
                    group[f"food_delta_adapted_minus_frozen_{mode}"] = (
                        adapted_result["food_eaten"] - frozen_result["food_eaten"]
                    )
                report["matched_groups"].append(group)
            del adapted
        del frozen

    aggregate = {}
    for mode in ("deterministic", "stochastic"):
        survival = [x[f"survival_delta_adapted_minus_frozen_{mode}"] for x in report["matched_groups"]]
        water = [x[f"water_delta_adapted_minus_frozen_{mode}"] for x in report["matched_groups"]]
        food = [x[f"food_delta_adapted_minus_frozen_{mode}"] for x in report["matched_groups"]]
        aggregate[mode] = {
            "paired_survival_delta": stats(survival),
            "paired_water_delta": stats(water),
            "paired_food_delta": stats(food),
            "adapted_survival_better_groups": sum(x > 0 for x in survival),
            "adapted_survival_equal_groups": sum(x == 0 for x in survival),
            "adapted_survival_worse_groups": sum(x < 0 for x in survival),
        }
    report["aggregate"] = aggregate
    report["matched_group_count"] = len(report["matched_groups"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_stochastic_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "matched_group_count": report["matched_group_count"],
        "aggregate": aggregate,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "checkpoints_saved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
