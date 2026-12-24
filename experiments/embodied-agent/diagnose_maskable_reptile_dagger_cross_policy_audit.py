"""Cross-evaluate frozen/adapted policies on the exact states from Run #357.

Inference-only diagnostic. It replays the 12 paired trajectories already verified
against the source artifact and evaluates BOTH policies on every visited state.
This separates policy preference changes from state-distribution changes and
quantifies resource-directed movement, argmax margins, and repeated-state loops.
No training, optimizer steps, checkpoint writes, or promotions.
"""
from __future__ import annotations

import argparse
import json
import math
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
    result = probs.detach().cpu().numpy().astype(np.float64)
    if np.any(result[~np.asarray(mask, dtype=bool)] != 0.0):
        raise AssertionError("masked action received nonzero probability")
    return result


def distance(a, b):
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


def next_position(env, action):
    dx, dy = MOVE_VECTORS[action]
    return (
        int(np.clip(env.x + int(dx), 0, WORLD_SIZE - 1)),
        int(np.clip(env.y + int(dy), 0, WORLD_SIZE - 1)),
    )


def action_resource_effects(env, mask):
    water = env._water_target()
    plant = env._observation_plant()
    current_water = distance((env.x, env.y), water)
    current_plant = distance((env.x, env.y), (plant["x"], plant["y"])) if plant else None
    effects = []
    for action in range(10):
        if not bool(mask[action]):
            continue
        if action < 8:
            pos = next_position(env, action)
            effects.append({
                "action": action,
                "water_distance_delta": distance(pos, water) - current_water,
                "plant_distance_delta": (
                    distance(pos, (plant["x"], plant["y"])) - current_plant
                    if plant else None
                ),
            })
    return current_water, current_plant, effects


def summarize(rows, label):
    if not rows:
        return {"label": label, "states": 0}
    def mean(key):
        vals = [float(x[key]) for x in rows if x[key] is not None]
        return float(np.mean(vals)) if vals else None
    return {
        "label": label,
        "states": len(rows),
        "argmax_action_counts": dict(Counter(str(x["argmax"]) for x in rows)),
        "water_distance_reducing_argmax_rate": mean("argmax_reduces_water_distance"),
        "plant_distance_reducing_argmax_rate": mean("argmax_reduces_plant_distance"),
        "water_distance_reducing_selected_rate": mean("selected_reduces_water_distance"),
        "plant_distance_reducing_selected_rate": mean("selected_reduces_plant_distance"),
        "mean_p_drink": mean("p_drink"),
        "mean_p_eat": mean("p_eat"),
        "mean_argmax_margin": mean("argmax_margin"),
        "mean_policy_entropy": mean("entropy"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_cross_policy_audit"))
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))

    report = {
        "experiment": "Run #357 frozen/adapted cross-policy evaluation on matched trajectory states",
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
        train_seed = int(seed_record["training_seed"])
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
                episode = {
                    "training_seed": train_seed,
                    "task_index": task_index,
                    "episode_index": int(episode_index),
                    "evaluation_seed": episode_seed,
                    "task_config": task_record["task_config"],
                    "trajectories": {},
                }
                for trajectory_model, expected in (
                    ("frozen", frozen_rows[episode_index]),
                    ("adapted", adapted_rows[episode_index]),
                ):
                    env = EmbodiedSurvivalEnvV2(
                        task_config=task_record["task_config"],
                        reward_config=REWARD_CONFIG,
                    )
                    obs, _ = env.reset(seed=episode_seed)
                    done = False
                    trace_rows = []
                    chosen_counts = Counter()
                    both_rows = {"frozen": [], "adapted": []}
                    state_visits = Counter()
                    while not done:
                        mask = np.asarray(env.action_masks(), dtype=bool)
                        water_d, plant_d, effects = action_resource_effects(env, mask)
                        probs_by_model = {
                            "frozen": policy_probs(frozen_model, obs, mask),
                            "adapted": policy_probs(adapted_model, obs, mask),
                        }
                        selected_action = int(np.argmax(probs_by_model[trajectory_model]))
                        # The source evaluation uses deterministic masked inference.
                        for label, probs in probs_by_model.items():
                            order = np.argsort(probs)[::-1]
                            argmax = int(order[0])
                            effect = next((x for x in effects if x["action"] == argmax), None)
                            selected_effect = next((x for x in effects if x["action"] == selected_action), None)
                            positive = probs[probs > 0]
                            entropy = float(-(positive * np.log(positive)).sum())
                            both_rows[label].append({
                                "argmax": argmax,
                                "argmax_reduces_water_distance": (
                                    float(effect["water_distance_delta"] < 0) if effect else None
                                ),
                                "argmax_reduces_plant_distance": (
                                    float(effect["plant_distance_delta"] < 0)
                                    if effect and effect["plant_distance_delta"] is not None else None
                                ),
                                "selected_reduces_water_distance": (
                                    float(selected_effect["water_distance_delta"] < 0)
                                    if selected_effect else None
                                ),
                                "selected_reduces_plant_distance": (
                                    float(selected_effect["plant_distance_delta"] < 0)
                                    if selected_effect and selected_effect["plant_distance_delta"] is not None else None
                                ),
                                "p_drink": float(probs[9]),
                                "p_eat": float(probs[8]),
                                "argmax_margin": float(probs[order[0]] - probs[order[1]]),
                                "entropy": entropy,
                            })
                        chosen_counts[str(selected_action)] += 1
                        state_key = (int(env.x), int(env.y), round(float(env.thirst), 1), round(float(env.hunger), 1))
                        state_visits[state_key] += 1
                        before = [int(env.x), int(env.y)]
                        obs, reward, terminated, truncated, info = env.step(selected_action)
                        done = bool(terminated or truncated)
                        trace_rows.append({
                            "step": len(trace_rows),
                            "position": before,
                            "position_after": [int(env.x), int(env.y)],
                            "thirst": float(env.thirst),
                            "hunger": float(env.hunger),
                            "water_distance_before": int(water_d),
                            "plant_distance_before": int(plant_d) if plant_d is not None else None,
                            "legal_actions": np.flatnonzero(mask).astype(int).tolist(),
                            "selected_action": selected_action,
                            "frozen_argmax": int(np.argmax(probs_by_model["frozen"])),
                            "adapted_argmax": int(np.argmax(probs_by_model["adapted"])),
                            "frozen_probs": [float(x) for x in probs_by_model["frozen"]],
                            "adapted_probs": [float(x) for x in probs_by_model["adapted"]],
                        })
                    actual = {
                        "survival_steps": float(info["survival_steps"]),
                        "termination_reason": str(info["termination_reason"]),
                        "food_eaten": float(info["food_eaten"]),
                        "water_drunk": float(info["water_drunk"]),
                        "water_distance_mean": float(info["water_distance_mean"]),
                        "water_distance_final": float(info["water_distance_final"]),
                        "final_hunger": float(info["hunger"]),
                        "final_thirst": float(info["thirst"]),
                        "action_counts": [int(x) for x in info["action_counts"]],
                    }
                    expected_match = (
                        abs(actual["survival_steps"] - float(expected["survival_steps"])) < 1e-8
                        and actual["termination_reason"] == str(expected["termination_reason"])
                        and actual["action_counts"] == [int(x) for x in expected["action_counts"]]
                    )
                    episode["trajectories"][trajectory_model] = {
                        "actual": actual,
                        "expected_metrics_match_source": expected_match,
                        "selected_action_counts": dict(chosen_counts),
                        "unique_full_states": len(state_visits),
                        "repeated_full_state_visits": sum(v - 1 for v in state_visits.values() if v > 1),
                        "cross_evaluation": {
                            label: summarize(rows, label) for label, rows in both_rows.items()
                        },
                        "trace": trace_rows,
                    }
                    env.close()
                episode["both_replays_match_source"] = all(
                    episode["trajectories"][label]["expected_metrics_match_source"]
                    for label in ("frozen", "adapted")
                )
                report["paired_episodes"].append(episode)
            del adapted_model
        del frozen_model

    report["paired_episode_count"] = len(report["paired_episodes"])
    report["all_replays_match_source"] = all(x["both_replays_match_source"] for x in report["paired_episodes"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_cross_policy_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "paired_episode_count": report["paired_episode_count"],
        "all_replays_match_source": report["all_replays_match_source"],
        "training_performed": False,
        "optimizer_steps_performed": False,
        "checkpoints_saved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
