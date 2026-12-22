"""Trace existing Run #39 checkpoints on train and held-out water geometries."""
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import META_TRAIN_TASKS, HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run39")
OUTPUT = Path("artifacts/reptile_diagnostics")
SEEDS = (101, 202, 303)
EPISODE_SEEDS = (61001, 61002, 61003, 61004, 61005)


def selected_tasks():
    chosen = []
    for center in ((8, 8), (23, 23)):
        task = next(t for t in META_TRAIN_TASKS if tuple(t["water_center"]) == center)
        chosen.append({"label": f"train_{center[0]}_{center[1]}", "config": task})
    for i, task in enumerate(HELD_OUT_TASKS):
        chosen.append({"label": f"heldout_{i}_{tuple(task['water_center'])}", "config": task})
    return chosen


def trace_model(model, task, episode_seed):
    env = EmbodiedSurvivalEnv(task_config=task)
    obs, _ = env.reset(seed=episode_seed)
    rows = []
    done = False
    while not done:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=model.device).reshape(1, -1)
        with torch.no_grad():
            probs = model.policy.get_distribution(obs_tensor).distribution.probs[0].cpu().numpy()
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())
        x0, y0 = env.x, env.y
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append({
            "step": env.steps,
            "x_before": x0,
            "y_before": y0,
            "x_after": env.x,
            "y_after": env.y,
            "action": action,
            "action_probabilities": [float(x) for x in probs],
            "thirst": float(env.thirst),
            "water_distance": float(info["water_distance"]),
            "water_attempts": int(info["water_attempts"]),
            "water_drunk": int(info["water_drunk"]),
            "reward": float(reward),
        })
        done = terminated or truncated
    result = {
        "episode_seed": episode_seed,
        "steps": len(rows),
        "termination_reason": info["termination_reason"],
        "final_position": [env.x, env.y],
        "water_center": list(task["water_center"]),
        "action_counts": info["action_counts"],
        "water_attempts": info["water_attempts"],
        "water_drunk": info["water_drunk"],
        "water_distance_mean": info["water_distance_mean"],
        "water_distance_final": info["water_distance_final"],
        "blocked_moves": info["blocked_moves"],
        "trace": rows,
    }
    env.close()
    return result


def checkpoint_path(name):
    matches = list(ARTIFACT.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one checkpoint named {name} under {ARTIFACT}; found {len(matches)}: {matches}"
        )
    return matches[0]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    expected = [
        f"{prefix}_seed_{seed}.zip"
        for seed in SEEDS
        for prefix in ("reptile_ppo", "multitask_ppo_baseline")
    ]
    resolved = {name: checkpoint_path(name) for name in expected}
    print("Resolved Run #39 checkpoints:")
    for name, path in resolved.items():
        print(f"  {name}: {path}")

    report = {
        "source_run_id": 51147096283,
        "source_artifact_id": 17585797518,
        "purpose": "Diagnose Reptile directional collapse and water behavior on meta-train and held-out geometries.",
        "checkpoint_paths": {name: str(path) for name, path in resolved.items()},
        "tasks": [],
    }
    for task_entry in selected_tasks():
        task_record = {"label": task_entry["label"], "task_config": task_entry["config"], "models": []}
        for seed in SEEDS:
            candidates = [
                ("reptile_frozen", resolved[f"reptile_ppo_seed_{seed}.zip"]),
                ("multitask_frozen", resolved[f"multitask_ppo_baseline_seed_{seed}.zip"]),
            ]
            for model_name, path in candidates:
                model = PPO.load(str(path), device="cpu")
                episodes = [trace_model(model, task_entry["config"], es) for es in EPISODE_SEEDS]
                counts = np.asarray([ep["action_counts"] for ep in episodes], dtype=float)
                flat_probs = np.asarray(
                    [step["action_probabilities"] for ep in episodes for step in ep["trace"]],
                    dtype=float,
                )
                model_record = {
                    "seed": seed,
                    "model": model_name,
                    "checkpoint": str(path),
                    "episodes": episodes,
                    "mean_action_counts": counts.mean(axis=0).tolist(),
                    "mean_action_probability": flat_probs.mean(axis=0).tolist(),
                }
                task_record["models"].append(model_record)
                del model
        report["tasks"].append(task_record)
    out = OUTPUT / "run39_policy_trajectory_diagnostics.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DIAGNOSTIC_REPORT={out}")
    for task in report["tasks"]:
        print("\n", task["label"])
        for m in task["models"]:
            if m["model"] == "reptile_frozen":
                print(m["seed"], m["model"], "actions", [round(x, 2) for x in m["mean_action_counts"]],
                      "mean_probs", [round(x, 3) for x in m["mean_action_probability"]])


if __name__ == "__main__":
    main()
