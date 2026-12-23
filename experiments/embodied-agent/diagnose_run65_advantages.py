"""Read-only Run 65 PPO advantage and Reptile outer-update audit.

Replays immutable frozen/adapted checkpoints with stochastic on-policy actions,
computes GAE advantages without optimizer updates, and numerically checks the
Reptile outer-update implementation. No learn(), optimizer.step(), or saves.
"""
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_reptile import reptile_outer_update
from train_transfer import HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_advantage_audit")
SEEDS = (101, 202, 303)
ROLLOUT_STEPS = 512
GAMMA = 0.99
GAE_LAMBDA = 0.95
ACTION_NAMES = [f"move_{i}" for i in range(8)] + ["eat", "drink"]


def checkpoint_path(filename):
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def check_reptile_update():
    theta = {"w": torch.tensor([1.0, -2.0]), "b": torch.tensor([0.5])}
    phi_a = {"w": torch.tensor([3.0, 0.0]), "b": torch.tensor([1.5])}
    phi_b = {"w": torch.tensor([-1.0, 2.0]), "b": torch.tensor([-0.5])}
    expected = {
        "w": theta["w"] + 0.1 * ((phi_a["w"] - theta["w"] + phi_b["w"] - theta["w"]) / 2),
        "b": theta["b"] + 0.1 * ((phi_a["b"] - theta["b"] + phi_b["b"] - theta["b"]) / 2),
    }
    actual = reptile_outer_update(theta, [phi_a, phi_b], 0.1)
    permuted = reptile_outer_update(theta, [phi_b, phi_a], 0.1)
    full_step = reptile_outer_update(theta, [phi_a, phi_b], 1.0)
    avg = {k: (phi_a[k] + phi_b[k]) / 2 for k in theta}
    checks = {
        "matches_explicit_formula": all(torch.allclose(actual[k], expected[k]) for k in theta),
        "task_order_invariant": all(torch.allclose(actual[k], permuted[k]) for k in theta),
        "epsilon_one_equals_task_mean": all(torch.allclose(full_step[k], avg[k]) for k in theta),
        "does_not_mutate_input_meta_state": torch.equal(theta["w"], torch.tensor([1.0, -2.0])),
    }
    if not all(checks.values()):
        raise AssertionError(f"Reptile outer-update unit audit failed: {checks}")
    return checks


def rollout_gae(model, task, seed, steps=ROLLOUT_STEPS):
    env = EmbodiedSurvivalEnv(task_config=task)
    obs, _ = env.reset(seed=int(seed))
    records = []
    previous_reward_totals = {key: 0.0 for key in ("need_relief", "survival_bonus", "exploration", "invalid_action", "clipped_reward", "terminal_penalty")}
    for _ in range(steps):
        obs_tensor, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            actions, values, _ = model.policy(obs_tensor)
            distribution = model.policy.get_distribution(obs_tensor).distribution
            probs = distribution.probs.detach().cpu().numpy()[0]
        action = int(actions.detach().cpu().numpy().reshape(-1)[0])
        value = float(values.detach().cpu().numpy().reshape(-1)[0])
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        cumulative = dict(info["reward_components"])
        step_components = {key: float(cumulative[key] - previous_reward_totals[key]) for key in cumulative}
        previous_reward_totals = {key: float(cumulative[key]) for key in cumulative}
        records.append({
            "action": action,
            "value": value,
            "reward": float(reward),
            "done": done,
            "thirst_before": float(obs[1] + 1.0) * 50.0,
            "water_distance_after": float(info["water_distance"]),
            "drink_probability": float(probs[9]),
            "reward_components": step_components,
            "water_drunk": int(info["water_drunk"]),
            "termination_reason": info["termination_reason"],
        })
        if done:
            obs, _ = env.reset(seed=int(seed) + 100000 + len(records))
            previous_reward_totals = {key: 0.0 for key in previous_reward_totals}
        else:
            obs = next_obs

    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        bootstrap_value = float(model.policy.predict_values(obs_tensor).detach().cpu().numpy().reshape(-1)[0])

    advantages = [0.0] * len(records)
    gae = 0.0
    for i in range(len(records) - 1, -1, -1):
        row = records[i]
        nonterminal = 0.0 if row["done"] else 1.0
        next_value = bootstrap_value if i == len(records) - 1 else records[i + 1]["value"]
        delta = row["reward"] + GAMMA * next_value * nonterminal - row["value"]
        gae = delta + GAMMA * GAE_LAMBDA * nonterminal * gae
        advantages[i] = float(gae)

    raw = np.asarray(advantages, dtype=np.float64)
    normalized = (raw - raw.mean()) / (raw.std() + 1e-8)
    for i, row in enumerate(records):
        row["advantage"] = float(raw[i])
        row["normalized_advantage"] = float(normalized[i])

    per_action = {}
    for action, name in enumerate(ACTION_NAMES):
        rows = [r for r in records if r["action"] == action]
        if not rows:
            per_action[str(action)] = {"name": name, "count": 0}
            continue
        per_action[str(action)] = {
            "name": name,
            "count": len(rows),
            "mean_advantage": statistics.fmean(r["advantage"] for r in rows),
            "median_advantage": statistics.median(r["advantage"] for r in rows),
            "positive_advantage_fraction": statistics.fmean(r["advantage"] > 0 for r in rows),
            "mean_normalized_advantage": statistics.fmean(r["normalized_advantage"] for r in rows),
            "mean_reward": statistics.fmean(r["reward"] for r in rows),
            "mean_thirst_before": statistics.fmean(r["thirst_before"] for r in rows),
            "mean_water_distance_after": statistics.fmean(r["water_distance_after"] for r in rows),
            "mean_drink_probability": statistics.fmean(r["drink_probability"] for r in rows),
            "successful_drinks": sum(r["water_drunk"] for r in rows),
            "need_relief_reward_sum": sum(r["reward_components"]["need_relief"] for r in rows),
            "invalid_action_reward_sum": sum(r["reward_components"]["invalid_action"] for r in rows),
        }
    drink_rows = [r for r in records if r["action"] == 9]
    report = {
        "steps": len(records),
        "episode_terminations": sum(r["done"] for r in records),
        "mean_advantage_all_actions": float(raw.mean()),
        "advantage_std_all_actions": float(raw.std()),
        "drink_action_count": len(drink_rows),
        "drink_action": per_action["9"],
        "per_action": per_action,
        "reward_component_totals": {
            key: sum(r["reward_components"][key] for r in records)
            for key in records[0]["reward_components"]
        },
        "successful_drinks_total": sum(r["water_drunk"] for r in records),
    }
    env.close()
    return report


def main():
    report = {
        "experiment": "Run 65 read-only PPO GAE advantage and Reptile outer-update audit",
        "source_checkpoint_artifact_id": 17614452869,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_for_learning": False,
        "checkpoint_files_modified": False,
        "replay_environment_steps": ROLLOUT_STEPS,
        "gae": {"gamma": GAMMA, "lambda": GAE_LAMBDA},
        "meta_update_source": "train_reptile.py reptile_outer_update",
        "meta_update_unit_checks": check_reptile_update(),
        "groups": {},
    }
    for seed in SEEDS:
        for task_index, task in enumerate(HELD_OUT_TASKS):
            key = f"seed_{seed}_task_{task_index}"
            model_specs = {
                "reptile_frozen": f"reptile_ppo_seed_{seed}.zip",
                "reptile_adapted_10240": f"adapted_reptile_seed_{seed}_task_{task_index}.zip",
                "multitask_ppo_frozen": f"multitask_ppo_baseline_seed_{seed}.zip",
                "multitask_ppo_adapted_10240": f"adapted_multitask_seed_{seed}_task_{task_index}.zip",
            }
            group = {}
            for label, filename in model_specs.items():
                model = PPO.load(str(checkpoint_path(filename)), device="cpu")
                group[label] = rollout_gae(
                    model, task, seed=seed * 10000 + task_index * 100 + 17
                )
                del model
            report["groups"][key] = group

    summary = {}
    for label in (
        "reptile_frozen", "reptile_adapted_10240",
        "multitask_ppo_frozen", "multitask_ppo_adapted_10240",
    ):
        rows = [g[label] for g in report["groups"].values()]
        drink = [r["drink_action"] for r in rows]
        summary[label] = {
            "groups": len(rows),
            "mean_drink_action_count": statistics.fmean(r["drink_action_count"] for r in rows),
            "groups_with_zero_drink_samples": sum(r["drink_action_count"] == 0 for r in rows),
            "mean_drink_advantage": statistics.fmean(
                r["mean_advantage"] for r in drink if r["count"] > 0
            ) if any(r["count"] > 0 for r in drink) else None,
            "mean_drink_positive_advantage_fraction": statistics.fmean(
                r["positive_advantage_fraction"] for r in drink if r["count"] > 0
            ) if any(r["count"] > 0 for r in drink) else None,
            "mean_drink_normalized_advantage": statistics.fmean(
                r["mean_normalized_advantage"] for r in drink if r["count"] > 0
            ) if any(r["count"] > 0 for r in drink) else None,
            "mean_drink_successes": statistics.fmean(r["successful_drinks_total"] for r in rows),
            "mean_rollout_reward": statistics.fmean(
                r["reward_component_totals"]["clipped_reward"]
                + r["reward_component_totals"]["terminal_penalty"] for r in rows
            ),
        }
    report["summary"] = summary
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "run65_advantage_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "meta_update_unit_checks": report["meta_update_unit_checks"],
                      "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
