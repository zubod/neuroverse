"""Inference-only temperature sweep for immutable PPO v2 checkpoints.

No environment/optimizer training occurs. Compare greedy argmax with categorical
sampling at multiple temperatures on identical held-out task/episode seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_transfer import HELD_OUT_TASKS


METRICS = (
    "survival_steps", "food_eaten", "water_drunk", "water_attempts",
    "water_distance_mean", "failed_drink_attempts", "failed_eat_attempts",
    "blocked_moves", "episode_return",
)


def locate_checkpoint(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {filename} under {root}; found {len(matches)}")
    return matches[0]


def choose_action(model, obs, temperature, sample_seed, action_masks=None):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        if action_masks is None:
            distribution = model.policy.get_distribution(obs_tensor).distribution
        else:
            mask_tensor = torch.as_tensor(action_masks, dtype=torch.bool, device=obs_tensor.device).reshape(1, -1)
            distribution = model.policy.get_distribution(
                obs_tensor, action_masks=mask_tensor
            ).distribution
        probabilities = distribution.probs
        if temperature == 0:
            action = int(probabilities.argmax(dim=1).item())
        else:
            logits = torch.where(
                probabilities > 0,
                torch.log(probabilities),
                torch.full_like(probabilities, -torch.inf),
            ) / float(temperature)
            tempered = torch.softmax(logits, dim=1)
            generator = torch.Generator(device=tempered.device)
            generator.manual_seed(int(sample_seed))
            action = int(torch.multinomial(tempered, num_samples=1, generator=generator).item())
    return action


def evaluate(model, task, seeds, temperature, reward_config=None, use_masks=False):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=reward_config)
    rows = []
    for episode_index, seed in enumerate(seeds):
        obs, _ = env.reset(seed=int(seed))
        done = False
        step_index = 0
        while not done:
            sample_seed = int(seed) * 100_003 + step_index * 97 + episode_index
            action_masks = env.action_masks() if use_masks else None
            action = choose_action(model, obs, temperature, sample_seed, action_masks)
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            step_index += 1
        row = {key: float(info[key]) for key in METRICS}
        row["action_counts"] = [int(x) for x in info["action_counts"]]
        row["termination_reason"] = info["termination_reason"]
        rows.append(row)
    env.close()
    return {
        "episodes": len(rows),
        "metrics": {
            metric: {
                "mean": statistics.fmean(row[metric] for row in rows),
                "median": statistics.median(row[metric] for row in rows),
                "population_sd": statistics.pstdev(row[metric] for row in rows),
                "min": min(row[metric] for row in rows),
                "max": max(row[metric] for row in rows),
            }
            for metric in METRICS
        },
        "action_counts_total": [
            sum(row["action_counts"][i] for row in rows) for i in range(10)
        ],
        "termination_reasons": {
            reason: sum(row["termination_reason"] == reason for row in rows)
            for reason in sorted({row["termination_reason"] for row in rows})
        },
        "episodes_detail": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=Path("artifacts/ppo_v2"))
    parser.add_argument("--source-training-artifact-id", type=int, default=17693366489)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    parser.add_argument("--mask-actions", action="store_true")
    parser.add_argument("--eval-seed-offset", type=int, default=900000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_temperature"))
    args = parser.parse_args()
    if args.eval_episodes <= 0 or len(args.train_seeds) < 3:
        raise SystemExit("positive evaluation episodes and at least three model seeds are required")
    if any(t < 0 for t in args.temperatures) or len(set(args.temperatures)) != len(args.temperatures):
        raise SystemExit("temperatures must be unique non-negative values")
    args.output.mkdir(parents=True, exist_ok=True)

    summary_filename = "maskable_ppo_v2_summary.json" if args.mask_actions else "ppo_v2_candidate_summary.json"
    summary_matches = list(args.checkpoint_root.rglob(summary_filename))
    if len(summary_matches) != 1:
        raise RuntimeError(
            f"expected exactly one {summary_filename} under {args.checkpoint_root}; "
            f"found {len(summary_matches)}"
        )
    training_summary = json.loads(summary_matches[0].read_text(encoding="utf-8"))
    reward_config = training_summary.get("reward_config", {})
    if not isinstance(reward_config, dict):
        raise RuntimeError("training artifact reward_config must be a JSON object")

    report = {
        "experiment": "PPO v2 inference temperature sweep",
        "policy_type": "MaskablePPO" if args.mask_actions else "PPO",
        "action_masks_enabled": bool(args.mask_actions),
        "evaluation_seed_offset": args.eval_seed_offset,
        "reward_config_from_training_artifact": reward_config,
        "source_training_artifact_id": args.source_training_artifact_id,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_for_learning": False,
        "checkpoints_modified": False,
        "checkpoints_saved": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "evaluation_episodes_per_task_temperature": args.eval_episodes,
        "temperatures": args.temperatures,
        "training_seeds": args.train_seeds,
        "held_out_tasks": HELD_OUT_TASKS,
        "checkpoint_hashes": {},
        "seed_results": [],
    }

    for seed in args.train_seeds:
        checkpoint_name = f"maskable_ppo_v2_seed_{seed}.zip" if args.mask_actions else f"ppo_v2_seed_{seed}.zip"
        checkpoint = locate_checkpoint(args.checkpoint_root, checkpoint_name)
        report["checkpoint_hashes"][checkpoint.name] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = (
            MaskablePPO.load(str(checkpoint), device="cpu")
            if args.mask_actions else PPO.load(str(checkpoint), device="cpu")
        )
        seed_record = {"training_seed": seed, "checkpoint": checkpoint.name, "task_results": []}
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                args.eval_seed_offset + seed * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            row = {
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "temperatures": {},
            }
            for temperature in args.temperatures:
                row["temperatures"][str(temperature)] = evaluate(
                    model, task, eval_seeds, temperature, reward_config, args.mask_actions
                )
            seed_record["task_results"].append(row)
        report["seed_results"].append(seed_record)
        (args.output / f"temperature_seed_{seed}.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del model

    (args.output / "temperature_sweep_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {}
    for temperature in args.temperatures:
        groups = [
            task["temperatures"][str(temperature)]
            for seed in report["seed_results"]
            for task in seed["task_results"]
        ]
        summary[str(temperature)] = {
            metric: statistics.fmean(group["metrics"][metric]["mean"] for group in groups)
            for metric in ("survival_steps", "food_eaten", "water_drunk",
                           "failed_drink_attempts", "failed_eat_attempts",
                           "blocked_moves", "episode_return")
        }
        summary[str(temperature)]["action_counts_total"] = [
            sum(group["action_counts_total"][i] for group in groups) for i in range(10)
        ]
    print(json.dumps({"summary": summary, "checkpoint_hashes": report["checkpoint_hashes"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
