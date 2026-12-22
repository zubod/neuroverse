"""Paired replay of immutable Run #39 policies before/after boundary-feedback fix.

No training occurs and source checkpoints are never modified. The same frozen
Reptile and multi-task PPO policies are replayed in the exact pre-fix and
post-fix environments with paired task/episode seeds and RNG resets.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv as FixedEnv
from train_transfer import META_TRAIN_TASKS, HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run39")
BASELINE_SOURCE = Path("environment_before_boundary_fix.py")
OUTPUT = Path("artifacts/boundary_feedback_ablation")
BASELINE_COMMIT = "19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930"
EXPECTED_BASELINE_SHA256 = "67fbb463ee24a6af77a0732a403a98830309f4cf1ba017c5e59f5d207b6e2d46"
EXPECTED_FIXED_SHA256 = "3f7630f121475e92ecba797d891f0c5408f092c89363d15ead5912be4b722e9c"
SEEDS = (101, 202, 303)
EPISODE_SEEDS = (62001, 62002, 62003, 62004, 62005)
MODES = ("deterministic", "stochastic")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline_env():
    if not BASELINE_SOURCE.is_file():
        raise FileNotFoundError(f"Missing pre-fix environment source: {BASELINE_SOURCE}")
    actual = sha256(BASELINE_SOURCE)
    if actual != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(
            f"Pre-fix environment hash mismatch: expected {EXPECTED_BASELINE_SHA256}, got {actual}"
        )
    spec = importlib.util.spec_from_file_location("environment_before_boundary_fix", BASELINE_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the pre-fix environment module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_path(filename):
    matches = list(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one immutable checkpoint named {filename}; found {len(matches)}"
        )
    return matches[0]


def selected_tasks():
    tasks = []
    for center in ((8, 8), (23, 23)):
        task = next(t for t in META_TRAIN_TASKS if tuple(t["water_center"]) == center)
        tasks.append({"label": f"train_{center[0]}_{center[1]}", "config": task})
    for i, task in enumerate(HELD_OUT_TASKS):
        tasks.append({"label": f"heldout_{i}_{tuple(task['water_center'])}", "config": task})
    return tasks


def rollout(model, env_class, task, episode_seed, mode, torch_seed, move_vectors, world_size):
    env = env_class(task_config=task)
    obs, _ = env.reset(seed=episode_seed)
    if mode == "stochastic":
        torch.manual_seed(torch_seed)

    boundary_noops = 0
    boundary_noop_successes = 0
    done = False
    info = {}
    while not done:
        action, _ = model.predict(obs, deterministic=(mode == "deterministic"))
        action = int(np.asarray(action).item())
        old_x, old_y = env.x, env.y
        is_boundary_noop = False
        if action < 8:
            dx, dy = move_vectors[action]
            nx = int(np.clip(old_x + int(dx), 0, world_size - 1))
            ny = int(np.clip(old_y + int(dy), 0, world_size - 1))
            is_boundary_noop = (nx, ny) == (old_x, old_y)

        obs, _, terminated, truncated, info = env.step(action)
        if is_boundary_noop:
            boundary_noops += 1
            if float(env.last_action_success) == 1.0:
                boundary_noop_successes += 1
        done = terminated or truncated

    result = {
        "episode_seed": int(episode_seed),
        "mode": mode,
        "survival_steps": int(info["survival_steps"]),
        "termination_reason": info["termination_reason"],
        "food_eaten": int(info["food_eaten"]),
        "water_attempts": int(info["water_attempts"]),
        "water_drunk": int(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "blocked_moves": int(info["blocked_moves"]),
        "boundary_noops": int(boundary_noops),
        "boundary_noop_reported_successes": int(boundary_noop_successes),
        "invalid_action_reward_total": float(info["reward_components"]["invalid_action"]),
        "clipped_reward_total": float(info["reward_components"]["clipped_reward"]),
        "episode_return": float(info["episode_return"]),
        "action_counts": [int(x) for x in info["action_counts"]],
    }
    env.close()
    return result


def mean(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def summarize(rows):
    keys = (
        "survival_steps", "food_eaten", "water_attempts", "water_drunk",
        "water_distance_mean", "water_distance_final", "blocked_moves",
        "boundary_noops", "boundary_noop_reported_successes",
        "invalid_action_reward_total", "clipped_reward_total", "episode_return",
    )
    out = {key: mean(rows, key) for key in keys}
    out["episodes"] = len(rows)
    out["termination_counts"] = {
        reason: sum(row["termination_reason"] == reason for row in rows)
        for reason in sorted({row["termination_reason"] for row in rows})
    }
    out["mean_action_counts"] = np.mean(
        np.asarray([row["action_counts"] for row in rows], dtype=float), axis=0
    ).tolist() if rows else [0.0] * 10
    return out


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fixed_path = Path("environment.py")
    baseline_hash = sha256(BASELINE_SOURCE)
    fixed_hash = sha256(fixed_path)
    if fixed_hash != EXPECTED_FIXED_SHA256:
        raise RuntimeError(
            f"Post-fix environment hash mismatch: expected {EXPECTED_FIXED_SHA256}, got {fixed_hash}"
        )

    baseline_module = load_baseline_env()
    env_versions = {
        "before_fix": baseline_module.EmbodiedSurvivalEnv,
        "after_fix": FixedEnv,
    }
    move_vectors = baseline_module.MOVE_VECTORS
    world_size = baseline_module.WORLD_SIZE

    model_specs = (
        ("reptile_frozen", "reptile_ppo_seed_{seed}.zip"),
        ("multitask_ppo_frozen", "multitask_ppo_baseline_seed_{seed}.zip"),
    )
    checkpoints = {
        (label, seed): checkpoint_path(pattern.format(seed=seed))
        for label, pattern in model_specs
        for seed in SEEDS
    }

    report = {
        "experiment": "paired frozen-policy replay across boundary feedback correction",
        "source_run_id": 51147096283,
        "source_artifact_id": 17585797518,
        "baseline_environment_commit": BASELINE_COMMIT,
        "baseline_environment_sha256": baseline_hash,
        "fixed_environment_sha256": fixed_hash,
        "checkpoints_immutable": True,
        "training_performed": False,
        "paired_design": {
            "training_seeds": list(SEEDS),
            "episode_seeds": list(EPISODE_SEEDS),
            "inference_modes": list(MODES),
            "task_count": 6,
            "models": [spec[0] for spec in model_specs],
            "environment_versions": list(env_versions),
            "torch_rng_reset_to_same_seed_for_each_stochastic_pair": True,
        },
        "results": [],
    }

    all_rows = []
    for task_entry in selected_tasks():
        task = task_entry["config"]
        for model_label, _ in model_specs:
            for seed in SEEDS:
                model = PPO.load(str(checkpoints[(model_label, seed)]), device="cpu")
                for mode in MODES:
                    for episode_seed in EPISODE_SEEDS:
                        pair_seed = seed * 1_000_000 + episode_seed
                        paired = {}
                        for env_label, env_class in env_versions.items():
                            row = rollout(
                                model, env_class, task, episode_seed, mode,
                                pair_seed, move_vectors, world_size,
                            )
                            row.update({
                                "task": task_entry["label"],
                                "task_config": task,
                                "model": model_label,
                                "training_seed": seed,
                                "environment": env_label,
                            })
                            paired[env_label] = row
                            all_rows.append(row)

                        before = paired["before_fix"]
                        after = paired["after_fix"]
                        report["results"].append({
                            "task": task_entry["label"],
                            "model": model_label,
                            "training_seed": seed,
                            "episode_seed": episode_seed,
                            "mode": mode,
                            "before_fix": before,
                            "after_fix": after,
                            "paired_delta_after_minus_before": {
                                key: float(after[key] - before[key])
                                for key in (
                                    "survival_steps", "food_eaten", "water_attempts",
                                    "water_drunk", "water_distance_mean", "blocked_moves",
                                    "boundary_noops", "boundary_noop_reported_successes",
                                    "invalid_action_reward_total", "episode_return",
                                )
                            },
                        })
                del model

    report["aggregate"] = {}
    for model_label, _ in model_specs:
        report["aggregate"][model_label] = {}
        for mode in MODES:
            report["aggregate"][model_label][mode] = {}
            for env_label in env_versions:
                subset = [
                    row for row in all_rows
                    if row["model"] == model_label
                    and row["mode"] == mode
                    and row["environment"] == env_label
                ]
                report["aggregate"][model_label][mode][env_label] = summarize(subset)

            pairs = [
                item for item in report["results"]
                if item["model"] == model_label and item["mode"] == mode
            ]
            report["aggregate"][model_label][mode]["paired_mean_delta_after_minus_before"] = {
                key: float(np.mean([
                    item["paired_delta_after_minus_before"][key] for item in pairs
                ]))
                for key in (
                    "survival_steps", "water_drunk", "water_distance_mean",
                    "boundary_noops", "boundary_noop_reported_successes",
                    "invalid_action_reward_total", "episode_return",
                )
            }

    out = OUTPUT / "run39_boundary_feedback_paired_replay.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BOUNDARY_FEEDBACK_ABLATION_REPORT={out}")
    print("CHECKPOINTS_IMMUTABLE=True TRAINING_PERFORMED=False")
    for model_label in report["aggregate"]:
        for mode in MODES:
            aggregate = report["aggregate"][model_label][mode]
            for env_label in env_versions:
                row = aggregate[env_label]
                print(
                    model_label, mode, env_label,
                    "episodes", row["episodes"],
                    "boundary_noops", round(row["boundary_noops"], 3),
                    "false_noop_successes", round(row["boundary_noop_reported_successes"], 3),
                    "invalid_reward", round(row["invalid_action_reward_total"], 4),
                    "survival", round(row["survival_steps"], 2),
                    "water", round(row["water_drunk"], 3),
                )
            print("PAIRED_DELTA", model_label, mode,
                  aggregate["paired_mean_delta_after_minus_before"])


if __name__ == "__main__":
    main()
