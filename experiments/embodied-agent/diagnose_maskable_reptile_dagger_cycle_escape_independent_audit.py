"""Independent-seed evaluation of deterministic, stochastic, and anti-cycle inference.

Uses immutable Run #357 adapted Reptile checkpoints. No training or checkpoint writes.
For each of 3 training seeds x 4 held-out tasks x 20 new evaluation seeds, compares
greedy argmax, categorical masked sampling, and bounded two-cycle escape.
"""
from __future__ import annotations

import argparse
import json
import statistics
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
        probs = model.policy.get_distribution(tensor, action_masks=mask_tensor).distribution.probs[0]
    return probs.detach().cpu().numpy()


def next_position(env, action):
    dx, dy = MOVE_VECTORS[action]
    return (int(np.clip(env.x + int(dx), 0, WORLD_SIZE - 1)),
            int(np.clip(env.y + int(dy), 0, WORLD_SIZE - 1)))


def run_episode(model, task, eval_seed, mode):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    rng = np.random.default_rng(int(eval_seed) + 700000003)
    positions = [(int(env.x), int(env.y))]
    detections = overrides = 0
    done = False
    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        probs = policy_probs(model, obs, mask)
        original = int(np.argmax(probs))
        action = original
        cycle_detected = (
            len(positions) >= 3
            and positions[-1] == positions[-3]
            and positions[-2] != positions[-1]
        )
        if mode == "stochastic":
            action = int(rng.choice(len(probs), p=probs))
        elif mode in ("cycle_escape", "cycle_escape_sample") and cycle_detected:
            detections += 1
            blocked_return = positions[-2]
            candidates = [
                int(candidate) for candidate in np.argsort(probs)[::-1]
                if mask[int(candidate)]
                and (int(candidate) >= 8 or next_position(env, int(candidate)) != blocked_return)
            ]
            if candidates:
                if mode == "cycle_escape":
                    action = candidates[0]
                else:
                    weights = np.asarray([probs[candidate] for candidate in candidates], dtype=np.float64)
                    weight_sum = float(weights.sum())
                    if weight_sum > 0.0:
                        weights /= weight_sum
                    else:
                        weights.fill(1.0 / len(candidates))
                    action = int(rng.choice(candidates, p=weights))
            if action != original:
                overrides += 1
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))
    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "cycle_detections": detections,
        "overrides": overrides,
        "unique_positions": len(set(positions)),
    }
    env.close()
    return result


def summarize(values):
    values = [float(x) for x in values]
    return {"mean": statistics.fmean(values), "median": statistics.median(values),
            "population_sd": statistics.pstdev(values), "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_cycle_escape_independent"))
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=9100000)
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 independent-seed inference comparison",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "evaluation_seed_base": args.seed_base,
        "episodes_per_task": args.episodes_per_task,
        "training_performed": False, "optimizer_steps_performed": False,
        "environment_steps_performed": True, "checkpoints_saved": False,
        "checkpoints_modified": False, "models_promoted": False,
        "production_or_browser_simulation_changed": False, "groups": [],
    }
    for seed_record in summary["seed_results"]:
        train_seed = int(seed_record["training_seed"])
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            task = task_record["task_config"]
            checkpoint = locate(args.reptile_artifact_root, task_record["adapted_checkpoints"]["reptile"]["checkpoint"])
            model = MaskablePPO.load(str(checkpoint), device="cpu")
            for i in range(args.episodes_per_task):
                eval_seed = args.seed_base + train_seed * 10000 + task_index * 1000 + i
                rows = {mode: run_episode(model, task, eval_seed, mode)
                        for mode in ("greedy", "stochastic", "cycle_escape", "cycle_escape_sample")}
                report["groups"].append({
                    "training_seed": train_seed, "task_index": task_index,
                    "episode_index": i, "evaluation_seed": eval_seed, "results": rows,
                })
            del model
    groups = report["groups"]
    report["episode_count"] = len(groups)
    report["aggregate"] = {}
    greedy = [g["results"]["greedy"]["survival_steps"] for g in groups]
    for mode in ("greedy", "stochastic", "cycle_escape", "cycle_escape_sample"):
        vals = [g["results"][mode]["survival_steps"] for g in groups]
        deltas = [v - b for v, b in zip(vals, greedy)]
        report["aggregate"][mode] = {
            "survival": summarize(vals),
            "catastrophic_count_below_500": sum(v < 500 for v in vals),
            "episodes_below_3000": sum(v < 3000 for v in vals),
            "better_than_greedy": sum(d > 0 for d in deltas),
            "equal_to_greedy": sum(d == 0 for d in deltas),
            "worse_than_greedy": sum(d < 0 for d in deltas),
            "mean_paired_delta_vs_greedy": statistics.fmean(deltas),
        }
    for mode in ("cycle_escape", "cycle_escape_sample"):
        report["aggregate"][mode]["mean_overrides"] = statistics.fmean(
            g["results"][mode]["overrides"] for g in groups)
        report["aggregate"][mode]["mean_cycle_detections"] = statistics.fmean(
            g["results"][mode]["cycle_detections"] for g in groups)
    report["aggregate"]["stochastic"]["mean_water_drunk"] = statistics.fmean(
        g["results"]["stochastic"]["water_drunk"] for g in groups)
    report["aggregate"]["greedy"]["mean_water_drunk"] = statistics.fmean(
        g["results"]["greedy"]["water_drunk"] for g in groups)
    report["by_task"] = {}
    for task_index in range(4):
        subset = [g for g in groups if g["task_index"] == task_index]
        report["by_task"][str(task_index)] = {}
        for mode in ("greedy", "stochastic", "cycle_escape", "cycle_escape_sample"):
            vals = [g["results"][mode]["survival_steps"] for g in subset]
            report["by_task"][str(task_index)][mode] = {
                "mean_survival": statistics.fmean(vals),
                "episodes_below_3000": sum(v < 3000 for v in vals),
                "catastrophic_below_500": sum(v < 500 for v in vals),
            }
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_cycle_escape_independent.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"episode_count": report["episode_count"], "aggregate": report["aggregate"],
                      "by_task": report["by_task"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
