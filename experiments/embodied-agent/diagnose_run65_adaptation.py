"""Audit Run 65 Reptile adaptation under deterministic and stochastic inference.

Loads immutable Run 65 checkpoints; performs no training and writes only diagnostics.
"""
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import HELD_OUT_TASKS, METRICS, make_env

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_diagnostics")
SEEDS = (101, 202, 303)
EPISODES = 20
EVAL_START = 70_000


def evaluate(model, task, seeds, deterministic):
    env = EmbodiedSurvivalEnv(task_config=task)
    rows = []
    for seed in seeds:
        np.random.seed(int(seed))
        random.seed(int(seed))
        torch.manual_seed(int(seed))
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            done = terminated or truncated
        row = {key: float(info[key]) for key in METRICS}
        row["action_counts"] = list(info["action_counts"])
        row["termination_reason"] = info["termination_reason"]
        row["reward_components"] = dict(info["reward_components"])
        rows.append(row)
    env.close()
    return {
        "episodes": len(rows),
        "metrics": {
            metric: {
                "mean": statistics.fmean(row[metric] for row in rows),
                "population_sd": statistics.pstdev(row[metric] for row in rows),
            } for metric in METRICS
        },
        "termination_reasons": {
            reason: sum(row["termination_reason"] == reason for row in rows)
            for reason in sorted({row["termination_reason"] for row in rows})
        },
        "mean_action_counts": [
            statistics.fmean(row["action_counts"][i] for row in rows)
            for i in range(10)
        ],
        "mean_reward_components": {
            key: statistics.fmean(row["reward_components"][key] for row in rows)
            for key in rows[0]["reward_components"]
        },
    }


def policy_probe(model, task):
    env = EmbodiedSurvivalEnv(task_config=task)
    env.reset(seed=12345)
    water = env._water_cells()[0]
    probes = []
    water_cells = set(env._water_cells())
    land_cells = [
        (x, y)
        for x in range(32)
        for y in range(32)
        if (x, y) not in water_cells
    ]
    near_position = min(
        land_cells,
        key=lambda p: min(abs(p[0]-wx) + abs(p[1]-wy) for wx, wy in water_cells),
    )
    far_position = max(
        land_cells,
        key=lambda p: min(abs(p[0]-wx) + abs(p[1]-wy) for wx, wy in water_cells),
    )
    for distance_name, position in (
        ("near", near_position),
        ("far", far_position),
    ):
        x, y = position
        env.x, env.y = x, y
        for thirst in (15.0, 70.0, 95.0):
            env.thirst = thirst
            env.hunger = 50.0
            env.energy = 80.0
            obs = env._observation()
            tensor = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                distribution = model.policy.get_distribution(tensor)
                probs = distribution.distribution.probs.detach().cpu().numpy()[0]
            entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum())
            probes.append({
                "distance": distance_name,
                "thirst": thirst,
                "drink_probability": float(probs[9]),
                "argmax_action": int(np.argmax(probs)),
                "entropy_nats": entropy,
                "probabilities": [float(x) for x in probs],
            })
    env.close()
    return probes


def checkpoint_path(filename):
    """Find a checkpoint inside the artifact directory, including download-artifact's name subfolder."""
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one checkpoint named {filename!r} under {ARTIFACT}; "
            f"found {len(matches)}: {[str(path) for path in matches]}"
        )
    return matches[0]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "Run 65 deterministic-vs-stochastic adaptation audit",
        "source_artifact_id": 17614452869,
        "training_seeds": list(SEEDS),
        "episodes_per_task_mode": EPISODES,
        "models": {},
        "policy_probes": {},
    }
    for seed in SEEDS:
        paths = {
            "reptile_frozen": f"reptile_ppo_seed_{seed}.zip",
            "reptile_adapted_10240": f"adapted_reptile_seed_{seed}_task_{{task_index}}.zip",
            "multitask_frozen": f"multitask_ppo_baseline_seed_{seed}.zip",
            "multitask_adapted_10240": f"adapted_multitask_seed_{seed}_task_{{task_index}}.zip",
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = list(range(EVAL_START + task_index * 1000, EVAL_START + task_index * 1000 + EPISODES))
            for model_name, path_template in paths.items():
                filename = path_template.format(task_index=task_index)
                path = checkpoint_path(filename)
                model = PPO.load(str(path), device="cpu")
                model.set_env(make_env(task_config=task))
                key = f"seed_{seed}_task_{task_index}_{model_name}"
                results["models"][key] = {
                    "checkpoint": path.name,
                    "deterministic": evaluate(model, task, eval_seeds, True),
                    "stochastic": evaluate(model, task, eval_seeds, False),
                }
                results["policy_probes"][key] = policy_probe(model, task)
                model.get_env().close()
                del model
    (OUTPUT / "run65_adaptation_diagnostics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
