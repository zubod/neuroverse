"""Compare deterministic and stochastic inference for immutable Run #39 checkpoints.

This is a diagnostic only: it does not train, rewrite, or promote checkpoints.
It measures whether deterministic argmax creates apparent directional collapse
when the learned categorical distribution remains high-entropy.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import META_TRAIN_TASKS, HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run39")
OUTPUT = Path("artifacts/reptile_inference_ablation")
SEEDS = (101, 202, 303)
EPISODE_SEEDS = (62001, 62002, 62003, 62004, 62005)
THIRST_LEVELS = (15.0, 40.0, 70.0, 95.0)


def selected_tasks():
    tasks = []
    for center in ((8, 8), (23, 23)):
        task = next(t for t in META_TRAIN_TASKS if tuple(t["water_center"]) == center)
        tasks.append({"label": f"train_{center[0]}_{center[1]}", "config": task})
    for i, task in enumerate(HELD_OUT_TASKS):
        tasks.append({"label": f"heldout_{i}_{tuple(task['water_center'])}", "config": task})
    return tasks


def checkpoint_path(name):
    matches = list(ARTIFACT.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one checkpoint named {name} under {ARTIFACT}; found {len(matches)}"
        )
    return matches[0]


def policy_probabilities(model, obs):
    tensor = torch.as_tensor(obs, dtype=torch.float32, device=model.device).reshape(1, -1)
    with torch.no_grad():
        probs = model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy()
    probs = np.asarray(probs, dtype=np.float64)
    probs /= probs.sum()
    return probs


def probe_thirst_response(model, task):
    env = EmbodiedSurvivalEnv(task_config=task)
    env.reset(seed=63001)
    cx, cy = task["water_center"]
    positions = {
        "near_water": (cx + 1, cy),
        "far_corner": (1, 1),
    }
    rows = []
    for position_name, (x, y) in positions.items():
        for thirst in THIRST_LEVELS:
            env.x, env.y = x, y
            env.thirst = thirst
            env.hunger = 30.0
            env.energy = 80.0
            probs = policy_probabilities(model, env._observation())
            entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
            rows.append({
                "position": position_name,
                "xy": [x, y],
                "thirst": thirst,
                "water_distance": min(abs(wx-x) + abs(wy-y) for wx, wy in env._water_cells()),
                "probabilities": probs.tolist(),
                "drink_probability": float(probs[9]),
                "argmax_action": int(np.argmax(probs)),
                "entropy_nats": entropy,
            })
    env.close()
    return rows


def run_episode(model, task, episode_seed, mode, torch_seed):
    env = EmbodiedSurvivalEnv(task_config=task)
    obs, _ = env.reset(seed=episode_seed)
    if mode == "stochastic":
        torch.manual_seed(torch_seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=(mode == "deterministic"))
        obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        done = terminated or truncated
    env.close()
    return {
        "episode_seed": episode_seed,
        "mode": mode,
        "survival_steps": int(info["survival_steps"]),
        "termination_reason": info["termination_reason"],
        "water_attempts": int(info["water_attempts"]),
        "water_drunk": int(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "blocked_moves": int(info["blocked_moves"]),
        "food_eaten": int(info["food_eaten"]),
        "action_counts": [int(x) for x in info["action_counts"]],
    }


def summarize_episodes(episodes):
    keys = (
        "survival_steps", "water_attempts", "water_drunk",
        "water_distance_mean", "water_distance_final", "blocked_moves", "food_eaten",
    )
    summary = {
        key: float(np.mean([row[key] for row in episodes]))
        for key in keys
    }
    summary["mean_action_counts"] = np.mean(
        np.asarray([row["action_counts"] for row in episodes], dtype=float), axis=0
    ).tolist()
    summary["termination_counts"] = {
        reason: sum(row["termination_reason"] == reason for row in episodes)
        for reason in sorted({row["termination_reason"] for row in episodes})
    }
    summary["episodes"] = len(episodes)
    return summary


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    expected = [
        f"{prefix}_seed_{seed}.zip"
        for seed in SEEDS
        for prefix in ("reptile_ppo", "multitask_ppo_baseline")
    ]
    resolved = {name: checkpoint_path(name) for name in expected}
    report = {
        "source_run_id": 51147096283,
        "source_artifact_id": 17585797518,
        "purpose": "Determine whether deterministic argmax causes apparent action collapse and measure policy sensitivity to thirst and water proximity.",
        "inference_modes": ["deterministic", "stochastic"],
        "episode_seeds": list(EPISODE_SEEDS),
        "thirst_probe_levels": list(THIRST_LEVELS),
        "tasks": [],
    }
    for task_entry in selected_tasks():
        task_record = {
            "label": task_entry["label"],
            "task_config": task_entry["config"],
            "models": [],
        }
        for seed in SEEDS:
            for model_name, prefix in (
                ("reptile_frozen", "reptile_ppo"),
                ("multitask_frozen", "multitask_ppo_baseline"),
            ):
                name = f"{prefix}_seed_{seed}.zip"
                model = PPO.load(str(resolved[name]), device="cpu")
                probes = probe_thirst_response(model, task_entry["config"])
                episodes = []
                for mode in ("deterministic", "stochastic"):
                    for episode_seed in EPISODE_SEEDS:
                        episodes.append(run_episode(
                            model,
                            task_entry["config"],
                            episode_seed,
                            mode,
                            torch_seed=seed * 1_000_000 + episode_seed,
                        ))
                grouped = {
                    mode: summarize_episodes([row for row in episodes if row["mode"] == mode])
                    for mode in ("deterministic", "stochastic")
                }
                task_record["models"].append({
                    "seed": seed,
                    "model": model_name,
                    "checkpoint": name,
                    "thirst_response_probes": probes,
                    "episodes_detail": episodes,
                    "summary_by_inference_mode": grouped,
                })
                del model
        report["tasks"].append(task_record)

    out = OUTPUT / "run39_deterministic_vs_stochastic.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"INFERENCE_ABLATION_REPORT={out}")
    for task in report["tasks"]:
        print("\\n" + task["label"])
        for row in task["models"]:
            if row["model"] != "reptile_frozen":
                continue
            print("seed", row["seed"], "Reptile")
            for mode, metrics in row["summary_by_inference_mode"].items():
                print(mode, "survival", round(metrics["survival_steps"], 1),
                      "water", round(metrics["water_drunk"], 2),
                      "attempts", round(metrics["water_attempts"], 2),
                      "blocked", round(metrics["blocked_moves"], 1),
                      "actions", [round(x, 1) for x in metrics["mean_action_counts"]])
            for position in ("near_water", "far_corner"):
                p = [x for x in row["thirst_response_probes"] if x["position"] == position]
                print(position, "drink_p_by_thirst",
                      [round(x["drink_probability"], 4) for x in p],
                      "argmax", [x["argmax_action"] for x in p])


if __name__ == "__main__":
    main()
