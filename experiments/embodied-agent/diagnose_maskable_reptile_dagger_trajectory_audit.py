"""Replay only the paired evaluation episodes where Run #357 adaptation changed survival.

Uses immutable frozen/adapted checkpoints and the original deterministic,
masked evaluation protocol. Records step-by-step trajectories for the changed
episodes only. Inference-only: no training, optimizer steps, checkpoint writes,
or model promotion.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from environment import MOVE_VECTORS
from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r} under {root}; found {len(matches)}")
    return matches[0]


def replay_episode(model, task, seed, expected, model_label, seed_label, task_index, episode_index):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(seed))
    done = False
    trace = []
    first_drink_step = None
    first_eat_step = None
    high_thirst_legal_drink_steps = 0
    high_thirst_drink_actions = 0
    legal_drink_ignored_steps = 0
    path = [(int(env.x), int(env.y))]
    action_counts = [0] * 10

    while not done:
        step_index = len(trace)
        mask = np.asarray(env.action_masks(), dtype=np.bool_)
        action_value, _ = model.predict(
            obs, deterministic=True, action_masks=mask
        )
        action = int(np.asarray(action_value).item())
        if action < 0 or action >= len(mask) or not bool(mask[action]):
            raise RuntimeError(f"masked action emitted: {action}")
        water_target = env._water_target()
        plant = env._observation_plant()
        water_distance = int(round((float(obs[11]) + 1.0) * 31.0))
        plant_distance = int(round((float(obs[6]) + 1.0) * 31.0))
        thirst_before = float(env.thirst)
        hunger_before = float(env.hunger)
        energy_before = float(env.energy)
        x_before, y_before = int(env.x), int(env.y)
        if thirst_before >= 70.0 and bool(mask[9]):
            high_thirst_legal_drink_steps += 1
            high_thirst_drink_actions += int(action == 9)
        if bool(mask[9]) and action != 9:
            legal_drink_ignored_steps += 1
        if action == 9 and first_drink_step is None:
            first_drink_step = step_index
        if action == 8 and first_eat_step is None:
            first_eat_step = step_index
        action_counts[action] += 1
        move = MOVE_VECTORS[action] if action < 8 else None
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        path.append((int(env.x), int(env.y)))
        trace.append({
            "step": step_index,
            "position_before": [x_before, y_before],
            "position_after": [int(env.x), int(env.y)],
            "hunger_before": hunger_before,
            "thirst_before": thirst_before,
            "energy_before": energy_before,
            "water_target": [int(water_target[0]), int(water_target[1])],
            "water_distance_before": water_distance,
            "plant_position": [int(plant["x"]), int(plant["y"])] if plant else None,
            "plant_distance_before": plant_distance,
            "legal_action_ids": np.flatnonzero(mask).astype(int).tolist(),
            "action": action,
            "move_vector": [int(move[0]), int(move[1])] if move is not None else None,
            "reward": float(reward),
            "last_action_success": float(env.last_action_success),
            "hunger_after": float(env.hunger),
            "thirst_after": float(env.thirst),
            "water_distance_after": int(round((float(obs[11]) + 1.0) * 31.0)),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })

    result = {
        "model": model_label,
        "training_seed": int(seed_label),
        "task_index": int(task_index),
        "episode_index": int(episode_index),
        "evaluation_seed": int(seed),
        "actual": {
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
        },
        "expected": {
            "survival_steps": float(expected["survival_steps"]),
            "termination_reason": str(expected["termination_reason"]),
            "food_eaten": float(expected["food_eaten"]),
            "water_drunk": float(expected["water_drunk"]),
            "water_distance_mean": float(expected["water_distance_mean"]),
            "water_distance_final": float(expected["water_distance_final"]),
            "final_hunger": float(expected["final_hunger"]),
            "final_thirst": float(expected["final_thirst"]),
            "final_energy": float(expected["final_energy"]),
            "action_counts": [int(x) for x in expected["action_counts"]],
        },
        "episode_metrics_match_source": (
            abs(float(info["survival_steps"]) - float(expected["survival_steps"])) < 1e-8
            and str(info["termination_reason"]) == str(expected["termination_reason"])
            and [int(x) for x in info["action_counts"]] == [int(x) for x in expected["action_counts"]]
        ),
        "first_drink_step": first_drink_step,
        "first_eat_step": first_eat_step,
        "high_thirst_legal_drink_steps": high_thirst_legal_drink_steps,
        "high_thirst_drink_actions": high_thirst_drink_actions,
        "legal_drink_ignored_steps": legal_drink_ignored_steps,
        "unique_positions": len(set(path)),
        "path_length": len(path) - 1,
        "trace": trace,
    }
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_trajectory_audit"))
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 paired trajectory replay for survival-changing held-out episodes",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "paired_episodes": [],
    }

    for seed_record in summary["seed_results"]:
        seed = int(seed_record["training_seed"])
        frozen_path = locate(args.reptile_artifact_root, seed_record["reptile_checkpoint"])
        frozen_model = MaskablePPO.load(str(frozen_path), device="cpu")
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            frozen_rows = task_record["curves"]["reptile_frozen"]["0"]["episodes_detail"]
            adapted_rows = task_record["curves"]["reptile_adapted"]["10240"]["episodes_detail"]
            eval_seeds = task_record["evaluation_seeds"]
            changed = [
                i for i, (frozen, adapted) in enumerate(zip(frozen_rows, adapted_rows))
                if float(frozen["survival_steps"]) != float(adapted["survival_steps"])
            ]
            if not changed:
                continue
            adapted_path = locate(
                args.reptile_artifact_root,
                task_record["adapted_checkpoints"]["reptile"]["checkpoint"],
            )
            adapted_model = MaskablePPO.load(str(adapted_path), device="cpu")
            for episode_index in changed:
                episode_seed = int(eval_seeds[episode_index])
                frozen_trace = replay_episode(
                    frozen_model, task_record["task_config"], episode_seed,
                    frozen_rows[episode_index], "reptile_frozen", seed, task_index, episode_index,
                )
                adapted_trace = replay_episode(
                    adapted_model, task_record["task_config"], episode_seed,
                    adapted_rows[episode_index], "reptile_adapted_10240", seed, task_index, episode_index,
                )
                report["paired_episodes"].append({
                    "training_seed": seed,
                    "task_index": task_index,
                    "task_config": task_record["task_config"],
                    "episode_index": episode_index,
                    "evaluation_seed": episode_seed,
                    "frozen": frozen_trace,
                    "adapted": adapted_trace,
                    "survival_delta_adapted_minus_frozen": (
                        adapted_trace["actual"]["survival_steps"] - frozen_trace["actual"]["survival_steps"]
                    ),
                    "both_replays_match_source": (
                        frozen_trace["episode_metrics_match_source"]
                        and adapted_trace["episode_metrics_match_source"]
                    ),
                })
            del adapted_model
        del frozen_model

    report["paired_episode_count"] = len(report["paired_episodes"])
    report["all_episode_replays_match_source"] = all(
        row["both_replays_match_source"] for row in report["paired_episodes"]
    )
    report["survival_changing_groups"] = len({
        (row["training_seed"], row["task_index"]) for row in report["paired_episodes"]
    })
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_trajectory_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "paired_episode_count": report["paired_episode_count"],
        "survival_changing_groups": report["survival_changing_groups"],
        "all_episode_replays_match_source": report["all_episode_replays_match_source"],
        "training_performed": False,
        "optimizer_steps_performed": False,
        "checkpoints_saved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
