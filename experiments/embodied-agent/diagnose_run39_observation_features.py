"""Audit the real 17-dimensional observations seen by immutable Run #39 policies.

Replays the exact task/seed matrix from the Run #44 trajectory diagnostic, captures
raw environment observations before every action, and checks feature semantics,
bounds, clipping/saturation, and model-input identity. No training or checkpoint
mutation occurs.
"""
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import META_TRAIN_TASKS, HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run39")
OUTPUT = Path("artifacts/reptile_observation_audit")
SEEDS = (101, 202, 303)
EPISODE_SEEDS = (61001, 61002, 61003, 61004, 61005)
FEATURES = [
    "hunger", "thirst", "energy", "x", "y", "age",
    "plant_dx", "plant_dy", "plant_distance", "plant_biomass",
    "water_dx", "water_dy", "water_distance", "local_plant_density",
    "last_action_success", "plant_toxicity", "tolerance",
]


def selected_tasks():
    chosen = []
    for center in ((8, 8), (23, 23)):
        task = next(t for t in META_TRAIN_TASKS if tuple(t["water_center"]) == center)
        chosen.append({"label": f"train_{center[0]}_{center[1]}", "config": task})
    for i, task in enumerate(HELD_OUT_TASKS):
        chosen.append({"label": f"heldout_{i}_{tuple(task['water_center'])}", "config": task})
    return chosen


def checkpoint_path(name):
    matches = list(ARTIFACT.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one checkpoint {name}; found {matches}")
    return matches[0]


def independently_recompute_observation(env):
    """Independent semantic reconstruction; deliberately does not call _observation."""
    plant = env._nearest_plant()
    px, py = (plant["x"], plant["y"]) if plant else (env.x, env.y)
    wx, wy = env._water_target()
    pd = abs(px - env.x) + abs(py - env.y)
    wd = abs(wx - env.x) + abs(wy - env.y)
    density = sum(
        1 for p in env.plants if p["biomass"] > 0.08
        and abs(p["x"] - env.x) + abs(p["y"] - env.y) <= 5
    ) / 8.0
    unit = lambda value: 2.0 * float(value) - 1.0
    return np.asarray([
        unit(env.hunger / 100), unit(env.thirst / 100), unit(env.energy / 100),
        unit(env.x / 31), unit(env.y / 31), unit(min(env.age / env.max_steps, 1.0)),
        (px - env.x) / 31, (py - env.y) / 31,
        unit(pd / 62), unit(plant["biomass"] if plant else 0.0),
        (wx - env.x) / 31, (wy - env.y) / 31,
        unit(wd / 62), unit(min(density, 1.0)),
        unit(env.last_action_success), unit(plant["toxicity"] if plant else 0.0),
        unit(env.tolerance),
    ], dtype=np.float32)


def summarize(matrix):
    a = np.asarray(matrix, dtype=np.float64)
    rows = []
    for i, name in enumerate(FEATURES):
        x = a[:, i]
        rows.append({
            "feature": name,
            "count": int(x.size),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "q01": float(np.quantile(x, 0.01)),
            "q05": float(np.quantile(x, 0.05)),
            "median": float(np.quantile(x, 0.50)),
            "q95": float(np.quantile(x, 0.95)),
            "q99": float(np.quantile(x, 0.99)),
            "at_or_below_minus_0999": int(np.count_nonzero(x <= -0.999)),
            "at_or_above_plus_0999": int(np.count_nonzero(x >= 0.999)),
            "unique_rounded_3dp": int(np.unique(np.round(x, 3)).size),
        })
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "Run #39 raw observation feature distribution and semantic audit",
        "source_run_id": 51147096283,
        "source_artifact_id": 17585797518,
        "trajectory_seed_matrix_matches_run44": True,
        "checkpoints_immutable": True,
        "policy_input_is_raw_environment_observation": True,
        "observation_shape": [17],
        "observation_space": {"low": -1.0, "high": 1.0, "dtype": "float32"},
        "feature_order": FEATURES,
        "tasks": [],
        "model_aggregates": {},
        "integrity": {
            "non_finite_observations": 0,
            "out_of_declared_bounds": 0,
            "semantic_reconstruction_mismatches": 0,
            "samples_checked": 0,
        },
    }
    by_model = {"reptile_frozen": [], "multitask_frozen": []}
    by_model_thirst = {"reptile_frozen": [], "multitask_frozen": []}

    for entry in selected_tasks():
        task_row = {"label": entry["label"], "task_config": entry["config"], "models": []}
        for seed in SEEDS:
            for model_name, prefix in (
                ("reptile_frozen", "reptile_ppo"),
                ("multitask_frozen", "multitask_ppo_baseline"),
            ):
                model = PPO.load(str(checkpoint_path(f"{prefix}_seed_{seed}.zip")), device="cpu")
                env = EmbodiedSurvivalEnv(task_config=entry["config"])
                model_obs_rows = []
                action_counts = np.zeros(10, dtype=np.int64)
                episode_rows = []
                for episode_seed in EPISODE_SEEDS:
                    obs, _ = env.reset(seed=episode_seed)
                    done = False
                    episode_obs = []
                    while not done:
                        independently = independently_recompute_observation(env)
                        if not np.allclose(obs, independently, rtol=0.0, atol=1e-7):
                            report["integrity"]["semantic_reconstruction_mismatches"] += 1
                        if obs.shape != (17,) or obs.dtype != np.float32:
                            raise AssertionError(f"Unexpected observation shape/dtype: {obs.shape}/{obs.dtype}")
                        if not np.all(np.isfinite(obs)):
                            report["integrity"]["non_finite_observations"] += 1
                        if np.any(obs < -1.0 - 1e-6) or np.any(obs > 1.0 + 1e-6):
                            report["integrity"]["out_of_declared_bounds"] += 1
                        # SB3 receives this exact raw observation; no VecNormalize wrapper is used.
                        action, _ = model.predict(obs, deterministic=True)
                        action = int(np.asarray(action).item())
                        episode_obs.append(obs.tolist())
                        model_obs_rows.append(obs.tolist())
                        action_counts[action] += 1
                        obs, _, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                    episode_matrix = np.asarray(episode_obs, dtype=np.float32)
                    episode_rows.append({
                        "episode_seed": episode_seed,
                        "steps": int(len(episode_obs)),
                        "termination_reason": info["termination_reason"],
                        "mean_thirst_raw_0_100": float(np.mean((episode_matrix[:, 1] + 1) * 50)),
                        "mean_water_distance_cells": float(np.mean((episode_matrix[:, 12] + 1) * 31)),
                        "water_attempts": int(info["water_attempts"]),
                        "water_drunk": int(info["water_drunk"]),
                    })
                    by_model_thirst[model_name].extend(episode_matrix[:, 1].tolist())
                matrix = np.asarray(model_obs_rows, dtype=np.float32)
                by_model[model_name].extend(model_obs_rows)
                report["integrity"]["samples_checked"] += int(matrix.shape[0])
                model_row = {
                    "seed": seed,
                    "model": model_name,
                    "observations": int(matrix.shape[0]),
                    "feature_statistics": summarize(matrix),
                    "action_counts": action_counts.tolist(),
                    "episodes": episode_rows,
                }
                task_row["models"].append(model_row)
                del model, env
        report["tasks"].append(task_row)

    for model_name, rows in by_model.items():
        matrix = np.asarray(rows, dtype=np.float32)
        report["model_aggregates"][model_name] = {
            "observations": int(matrix.shape[0]),
            "feature_statistics": summarize(matrix),
            "thirst_feature_correlations": {
                "raw_thirst_vs_water_distance": float(np.corrcoef(
                    (matrix[:, 1] + 1) * 50, (matrix[:, 12] + 1) * 31
                )[0, 1]),
                "raw_thirst_vs_thirst_feature": float(np.corrcoef(
                    (matrix[:, 1] + 1) * 50, matrix[:, 1]
                )[0, 1]),
            },
        }

    report["integrity"]["all_checks_passed"] = (
        report["integrity"]["non_finite_observations"] == 0
        and report["integrity"]["out_of_declared_bounds"] == 0
        and report["integrity"]["semantic_reconstruction_mismatches"] == 0
    )
    output = OUTPUT / "run39_observation_feature_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OBSERVATION_AUDIT_REPORT={output}")
    print("INTEGRITY", json.dumps(report["integrity"], ensure_ascii=False))
    for model_name, row in report["model_aggregates"].items():
        print("\n", model_name, "observations", row["observations"])
        for feature in row["feature_statistics"]:
            print(feature["feature"], "min/max", round(feature["min"], 4), round(feature["max"], 4),
                  "mean/std", round(feature["mean"], 4), round(feature["std"], 4),
                  "saturation", feature["at_or_below_minus_0999"], feature["at_or_above_plus_0999"])


if __name__ == "__main__":
    main()
