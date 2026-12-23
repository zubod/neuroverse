"""Read-only Run 65 state/reward/GAE audit for drink behavior.

Replays immutable frozen/adapted checkpoints. Records pre-action thirst and
water distance, policy probabilities, sampled actions, one-step reward deltas,
and correctly episode-bounded GAE. No learn(), optimizer steps, or checkpoint
writes are performed.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv, WORLD_SIZE
from train_transfer import HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_state_reward_audit")
SEEDS = (101, 202, 303)
ROLLOUT_STEPS = 4096
GAMMA = 0.99
GAE_LAMBDA = 0.95
POLICIES = (
    "reptile_frozen",
    "reptile_adapted_10240",
    "multitask_ppo_frozen",
    "multitask_ppo_adapted_10240",
)
REWARD_KEYS = (
    "need_relief", "survival_bonus", "exploration",
    "invalid_action", "clipped_reward", "terminal_penalty",
)


def checkpoint_path(filename):
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename!r}; found {len(matches)}"
        )
    return matches[0]


def thirst_bin(value):
    if value < 35:
        return "low_lt35"
    if value < 70:
        return "mid_35_70"
    return "high_ge70"


def distance_bin(value):
    if value <= 1:
        return "adjacent_le1"
    if value <= 4:
        return "near_2_4"
    if value <= 10:
        return "mid_5_10"
    return "far_gt10"


def empty_accumulator():
    return {
        "state_count": 0,
        "sum_thirst": 0.0,
        "sum_distance": 0.0,
        "sum_drink_probability": 0.0,
        "drink_action_count": 0,
        "drink_successes": 0,
        "sum_drink_reward": 0.0,
        "sum_drink_advantage": 0.0,
        "positive_drink_advantages": 0,
        "sum_drink_need_relief": 0.0,
        "sum_drink_invalid_penalty": 0.0,
        "sum_drink_clipped_reward": 0.0,
        "sum_drink_terminal_penalty": 0.0,
    }


def add_transition(acc, row):
    acc["state_count"] += 1
    acc["sum_thirst"] += row["thirst_before"]
    acc["sum_distance"] += row["water_distance_before"]
    acc["sum_drink_probability"] += row["drink_probability"]
    if row["action"] == 9:
        acc["drink_action_count"] += 1
        acc["drink_successes"] += row["drink_success"]
        acc["sum_drink_reward"] += row["reward"]
        acc["sum_drink_advantage"] += row["advantage"]
        acc["positive_drink_advantages"] += int(row["advantage"] > 0)
        acc["sum_drink_need_relief"] += row["reward_components"]["need_relief"]
        acc["sum_drink_invalid_penalty"] += row["reward_components"]["invalid_action"]
        acc["sum_drink_clipped_reward"] += row["reward_components"]["clipped_reward"]
        acc["sum_drink_terminal_penalty"] += row["reward_components"]["terminal_penalty"]


def summarize_acc(acc):
    n = acc["state_count"]
    d = acc["drink_action_count"]
    return {
        "state_count": n,
        "mean_thirst": acc["sum_thirst"] / n if n else None,
        "mean_water_distance": acc["sum_distance"] / n if n else None,
        "mean_drink_probability": acc["sum_drink_probability"] / n if n else None,
        "drink_action_count": d,
        "drink_action_rate": d / n if n else None,
        "drink_successes": acc["drink_successes"],
        "drink_success_rate": acc["drink_successes"] / d if d else None,
        "mean_drink_reward": acc["sum_drink_reward"] / d if d else None,
        "mean_drink_gae_advantage": acc["sum_drink_advantage"] / d if d else None,
        "positive_drink_gae_fraction": (
            acc["positive_drink_advantages"] / d if d else None
        ),
        "mean_drink_need_relief_delta": (
            acc["sum_drink_need_relief"] / d if d else None
        ),
        "mean_drink_invalid_penalty_delta": (
            acc["sum_drink_invalid_penalty"] / d if d else None
        ),
        "mean_drink_clipped_reward_delta": (
            acc["sum_drink_clipped_reward"] / d if d else None
        ),
        "mean_drink_terminal_penalty_delta": (
            acc["sum_drink_terminal_penalty"] / d if d else None
        ),
    }


def replay(model, task, seed, steps=ROLLOUT_STEPS):
    env = EmbodiedSurvivalEnv(task_config=task)
    obs, _ = env.reset(seed=int(seed))
    rows = []
    reward_baseline = {key: 0.0 for key in REWARD_KEYS}
    previous_water_drunk = 0

    for step_index in range(steps):
        thirst_before = float((obs[1] + 1.0) * 50.0)
        # Reconstruct the observation channel and independently measure the
        # true pre-action Manhattan distance from the environment coordinates.
        observed_water_distance = float((obs[12] + 1.0) * (WORLD_SIZE - 1))
        water_distance_before = float(min(
            abs(wx - env.x) + abs(wy - env.y) for wx, wy in env._water_cells()
        ))
        distance_error = abs(observed_water_distance - water_distance_before)
        if distance_error > 1e-5:
            raise AssertionError(
                f"Water-distance observation mismatch at step {step_index}: "
                f"obs={observed_water_distance}, env={water_distance_before}, "
                f"position={(env.x, env.y)}"
            )
        obs_tensor, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            actions, values, _ = model.policy(obs_tensor)
            distribution = model.policy.get_distribution(obs_tensor).distribution
            probabilities = distribution.probs.detach().cpu().numpy()[0]
        action = int(actions.detach().cpu().numpy().reshape(-1)[0])
        value = float(values.detach().cpu().numpy().reshape(-1)[0])

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        cumulative = dict(info["reward_components"])
        component_delta = {
            key: float(cumulative[key] - reward_baseline[key])
            for key in REWARD_KEYS
        }
        reward_baseline = {key: float(cumulative[key]) for key in REWARD_KEYS}

        # water_drunk is cumulative within an episode: take its one-step delta.
        water_drunk_now = int(info["water_drunk"])
        drink_success = max(0, water_drunk_now - previous_water_drunk)
        if drink_success:
            if action != 9:
                raise AssertionError(
                    f"Water counter increased without drink action at step {step_index}: "
                    f"action={action}, delta={drink_success}"
                )
            if water_distance_before > 1:
                raise AssertionError(
                    f"Successful drink outside legal range at step {step_index}: "
                    f"distance={water_distance_before}, position={(env.x, env.y)}"
                )
        previous_water_drunk = water_drunk_now

        next_tensor, _ = model.policy.obs_to_tensor(next_obs)
        with torch.no_grad():
            next_value = (
                0.0 if terminated else
                float(model.policy.predict_values(next_tensor).detach().cpu().numpy().reshape(-1)[0])
            )

        delta = float(reward) + GAMMA * next_value - value
        rows.append({
            "step": step_index,
            "action": action,
            "thirst_before": thirst_before,
            "water_distance_before": water_distance_before,
            "drink_probability": float(probabilities[9]),
            "observed_water_distance": observed_water_distance,
            "water_distance_observation_error": distance_error,
            "reward": float(reward),
            "reward_components": component_delta,
            "drink_success": int(drink_success),
            "delta": delta,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })

        if done:
            obs, _ = env.reset(seed=int(seed) + 100000 + step_index + 1)
            reward_baseline = {key: 0.0 for key in REWARD_KEYS}
            previous_water_drunk = 0
        else:
            obs = next_obs

    # GAE recursion stops at both termination and truncation. For truncation,
    # delta already bootstraps from V(terminal_observation), unlike termination.
    gae = 0.0
    for row in reversed(rows):
        continuation = 0.0 if (row["terminated"] or row["truncated"]) else 1.0
        gae = row["delta"] + GAMMA * GAE_LAMBDA * continuation * gae
        row["advantage"] = float(gae)

    env.close()
    return rows


def aggregate_rows(rows):
    cells = defaultdict(empty_accumulator)
    all_states = empty_accumulator()
    for row in rows:
        key = f'{thirst_bin(row["thirst_before"])}__{distance_bin(row["water_distance_before"])}'
        add_transition(cells[key], row)
        add_transition(all_states, row)
    return {
        "all_states": summarize_acc(all_states),
        "state_cells": {
            key: summarize_acc(value)
            for key, value in sorted(cells.items())
        },
    }


def merge_accumulators(target, source):
    for key, value in source.items():
        target[key] += value


def main():
    report = {
        "experiment": "Run 65 read-only state, reward, and GAE conditioning audit",
        "source_checkpoint_artifact_id": 17614452869,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_for_learning": False,
        "checkpoint_files_modified": False,
        "replay_steps_per_policy_group": ROLLOUT_STEPS,
        "total_replay_steps_expected": (
            len(SEEDS) * len(HELD_OUT_TASKS) * len(POLICIES) * ROLLOUT_STEPS
        ),
        "gae": {"gamma": GAMMA, "lambda": GAE_LAMBDA},
        "truncation_bootstrap": "bootstrap V(next_obs) in delta; stop recursive GAE at reset",
        "water_drunk_counter": "one-step success derived from per-episode counter delta; asserted action=9 and true pre-action distance<=1",
        "distance_validation": "observation channel independently checked against environment coordinates on every replay step; max error tolerance 1e-5",
        "state_bins": {
            "thirst": ["low_lt35", "mid_35_70", "high_ge70"],
            "water_distance": ["adjacent_le1", "near_2_4", "mid_5_10", "far_gt10"],
        },
        "groups": {},
    }
    merged = {label: defaultdict(empty_accumulator) for label in POLICIES}

    for seed in SEEDS:
        for task_index, task in enumerate(HELD_OUT_TASKS):
            group_key = f"seed_{seed}_task_{task_index}"
            report["groups"][group_key] = {}
            model_specs = {
                "reptile_frozen": f"reptile_ppo_seed_{seed}.zip",
                "reptile_adapted_10240": f"adapted_reptile_seed_{seed}_task_{task_index}.zip",
                "multitask_ppo_frozen": f"multitask_ppo_baseline_seed_{seed}.zip",
                "multitask_ppo_adapted_10240": f"adapted_multitask_seed_{seed}_task_{task_index}.zip",
            }
            replay_seed = seed * 10000 + task_index * 100 + 17
            for label in POLICIES:
                model = PPO.load(str(checkpoint_path(model_specs[label])), device="cpu")
                rows = replay(model, task, replay_seed)
                del model
                report["groups"][group_key][label] = aggregate_rows(rows)
                for row in rows:
                    cell_key = (
                        f'{thirst_bin(row["thirst_before"])}__'
                        f'{distance_bin(row["water_distance_before"])}'
                    )
                    add_transition(merged[label][cell_key], row)
                    add_transition(merged[label]["__all_states__"], row)
                report["groups"][group_key][label]["replay_steps"] = len(rows)
                report["groups"][group_key][label]["episode_terminations"] = sum(
                    row["terminated"] or row["truncated"] for row in rows
                )
                report["groups"][group_key][label]["truncations"] = sum(
                    row["truncated"] for row in rows
                )

    report["aggregate"] = {}
    for label in POLICIES:
        report["aggregate"][label] = {
            "all_states": summarize_acc(merged[label]["__all_states__"]),
            "state_cells": {
                key: summarize_acc(value)
                for key, value in sorted(merged[label].items())
                if key != "__all_states__"
            },
        }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "run65_state_reward_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "aggregate": {
            label: report["aggregate"][label]["all_states"]
            for label in POLICIES
        },
        "output": str(target),
        "total_replay_steps": report["total_replay_steps_expected"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
