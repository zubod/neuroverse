"""Full 240-episode validation of the minimal two-cycle escape inference rule.

Applies the same A->B->A anti-backtracking rule tested on the 12 regression
episodes to every original Run #357 held-out evaluation seed for all frozen
Reptile adaptation checkpoints. Inference-only; no training/checkpoint writes.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environment import MOVE_VECTORS, WORLD_SIZE
from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def policy_probs(model, obs, mask):
    tensor, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=tensor.device).reshape(1, -1)
    with torch.no_grad():
        probs = model.policy.get_distribution(
            tensor, action_masks=mask_tensor
        ).distribution.probs[0]
    return probs.detach().cpu().numpy()


def next_position(env, action):
    dx, dy = MOVE_VECTORS[action]
    return (
        int(np.clip(env.x + int(dx), 0, WORLD_SIZE - 1)),
        int(np.clip(env.y + int(dy), 0, WORLD_SIZE - 1)),
    )


def run_cycle_escape(model, task, eval_seed):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    positions = [(int(env.x), int(env.y))]
    cycle_detections = 0
    overrides = 0
    action_counts = [0] * 10
    done = False

    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        probs = policy_probs(model, obs, mask)
        original = int(np.argmax(probs))
        action = original
        if len(positions) >= 3 and positions[-1] == positions[-3] and positions[-2] != positions[-1]:
            cycle_detections += 1
            blocked_return = positions[-2]
            for candidate in np.argsort(probs)[::-1]:
                candidate = int(candidate)
                if not mask[candidate]:
                    continue
                if candidate >= 8 or next_position(env, candidate) != blocked_return:
                    action = candidate
                    break
            if action != original:
                overrides += 1
        action_counts[action] += 1
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))

    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "final_hunger": float(info["hunger"]),
        "final_thirst": float(info["thirst"]),
        "action_counts": [int(x) for x in info["action_counts"]],
        "unique_positions": len(set(positions)),
        "cycle_detections": cycle_detections,
        "overrides": overrides,
    }
    env.close()
    return result


def summarize(rows, key):
    values = [float(row[key]) for row in rows]
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "population_sd": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_cycle_escape_full_audit"))
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 full held-out evaluation with two-cycle escape inference",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "episodes": [],
    }

    for seed_record in summary["seed_results"]:
        seed = int(seed_record["training_seed"])
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            task = task_record["task_config"]
            model_path = locate(
                args.reptile_artifact_root,
                task_record["adapted_checkpoints"]["reptile"]["checkpoint"],
            )
            model = MaskablePPO.load(str(model_path), device="cpu")
            frozen_rows = task_record["curves"]["reptile_frozen"]["0"]["episodes_detail"]
            adapted_rows = task_record["curves"]["reptile_adapted"]["10240"]["episodes_detail"]
            eval_seeds = task_record["evaluation_seeds"]
            for i, eval_seed in enumerate(eval_seeds):
                actual = run_cycle_escape(model, task, int(eval_seed))
                frozen = frozen_rows[i]
                adapted = adapted_rows[i]
                report["episodes"].append({
                    "training_seed": seed,
                    "task_index": task_index,
                    "episode_index": i,
                    "evaluation_seed": int(eval_seed),
                    "cycle_escape": actual,
                    "source_frozen_survival": float(frozen["survival_steps"]),
                    "source_adapted_survival": float(adapted["survival_steps"]),
                    "survival_delta_vs_source_adapted": (
                        actual["survival_steps"] - float(adapted["survival_steps"])
                    ),
                    "survival_delta_vs_source_frozen": (
                        actual["survival_steps"] - float(frozen["survival_steps"])
                    ),
                    "catastrophic_source_regression": (
                        float(frozen["survival_steps"]) >= 3000
                        and float(adapted["survival_steps"]) < 500
                    ),
                    "catastrophic_regression_rescued": (
                        float(frozen["survival_steps"]) >= 3000
                        and float(adapted["survival_steps"]) < 500
                        and actual["survival_steps"] >= 3000
                    ),
                })
            del model

    rows = report["episodes"]
    delta = [x["survival_delta_vs_source_adapted"] for x in rows]
    catastrophic = [x for x in rows if x["catastrophic_source_regression"]]
    report["episode_count"] = len(rows)
    report["aggregate"] = {
        "source_adapted_survival": summarize(
            [{"v": x["source_adapted_survival"]} for x in rows], "v"
        ),
        "cycle_escape_survival": summarize(
            [{"v": x["cycle_escape"]["survival_steps"]} for x in rows], "v"
        ),
        "paired_delta_vs_source_adapted": summarize([{"v": x} for x in delta], "v"),
        "better_than_source_adapted": sum(x > 0 for x in delta),
        "equal_to_source_adapted": sum(x == 0 for x in delta),
        "worse_than_source_adapted": sum(x < 0 for x in delta),
        "source_adapted_catastrophic_count": len(catastrophic),
        "catastrophic_regressions_rescued": sum(x["catastrophic_regression_rescued"] for x in rows),
        "cycle_escape_catastrophic_count": sum(
            x["cycle_escape"]["survival_steps"] < 500 and x["source_frozen_survival"] >= 3000
            for x in rows
        ),
        "mean_cycle_detections": statistics.fmean(x["cycle_escape"]["cycle_detections"] for x in rows),
        "mean_overrides": statistics.fmean(x["cycle_escape"]["overrides"] for x in rows),
    }
    by_task = {}
    for task_index in range(4):
        subset = [x for x in rows if x["task_index"] == task_index]
        ds = [x["survival_delta_vs_source_adapted"] for x in subset]
        by_task[str(task_index)] = {
            "episode_count": len(subset),
            "mean_survival_delta": statistics.fmean(ds),
            "better": sum(x > 0 for x in ds),
            "equal": sum(x == 0 for x in ds),
            "worse": sum(x < 0 for x in ds),
            "catastrophic_regressions_rescued": sum(x["catastrophic_regression_rescued"] for x in subset),
        }
    report["by_task"] = by_task
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_cycle_escape_full_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "episode_count": report["episode_count"],
        "aggregate": report["aggregate"],
        "by_task": by_task,
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
