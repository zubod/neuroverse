"""Read-only layer/logit audit for immutable Run 65 checkpoints.

Compares frozen and adapted actor layers, action-head rows, logits and action
probabilities on identical controlled states across all 12 seed/task groups.
No training or checkpoint writes are performed.
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_actor_layer_audit")
SEEDS = (101, 202, 303)
THIRST_LEVELS = (15.0, 70.0, 95.0)
DISTANCES = ("near", "far")


def checkpoint_path(filename):
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def actor_parameters(model):
    return {
        name: tensor.detach().float().cpu()
        for name, tensor in model.policy.named_parameters()
        if ("mlp_extractor.policy_net" in name or "action_net" in name)
    }


def layer_parameter_audit(frozen, adapted):
    before, after = actor_parameters(frozen), actor_parameters(adapted)
    if before.keys() != after.keys():
        raise RuntimeError("Actor parameter names differ between checkpoints")
    layers = {}
    for name in before:
        a, b = before[name], after[name]
        delta = b - a
        base_norm = float(torch.linalg.vector_norm(a))
        delta_norm = float(torch.linalg.vector_norm(delta))
        item = {
            "shape": list(a.shape),
            "base_l2": base_norm,
            "delta_l2": delta_norm,
            "relative_delta_l2": delta_norm / max(base_norm, 1e-12),
            "changed_fraction": float(torch.count_nonzero(delta).item()) / max(delta.numel(), 1),
        }
        if name.endswith("action_net.weight") and delta.ndim == 2:
            item["per_action_row_delta_l2"] = [
                float(torch.linalg.vector_norm(row)) for row in delta
            ]
        elif name.endswith("action_net.bias") and delta.ndim == 1:
            item["per_action_bias_delta"] = [float(v) for v in delta]
        layers[name] = item
    return layers


def build_probe_observations(task):
    env = EmbodiedSurvivalEnv(task_config=task)
    env.reset(seed=12345)
    water = set(env._water_cells())
    land = [(x, y) for x in range(32) for y in range(32) if (x, y) not in water]
    if not water or not land:
        raise RuntimeError("Probe map must contain both water and land cells")

    def distance(point):
        return min(abs(point[0] - wx) + abs(point[1] - wy) for wx, wy in water)

    positions = {
        "near": min(land, key=distance),
        "far": max(land, key=distance),
    }
    probes = []
    for distance_label in DISTANCES:
        x, y = positions[distance_label]
        for thirst in THIRST_LEVELS:
            env.x, env.y = x, y
            env.thirst, env.hunger, env.energy = thirst, 50.0, 80.0
            obs = np.asarray(env._observation(), dtype=np.float32)
            probes.append({
                "distance": distance_label,
                "manhattan_distance": int(distance((x, y))),
                "thirst": thirst,
                "observation": obs,
            })
    env.close()
    return probes


def policy_output(model, observation):
    obs = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        distribution = model.policy.get_distribution(obs).distribution
        logits = distribution.logits.detach().cpu().numpy()[0]
        probabilities = distribution.probs.detach().cpu().numpy()[0]
    return logits, probabilities


def main():
    report = {
        "experiment": "Run 65 actor layer, action-head and logit shift audit",
        "source_checkpoint_artifact_id": 17614452869,
        "training_performed": False,
        "checkpoint_files_modified": False,
        "action_index_for_drink": 9,
        "groups": {},
    }
    for seed in SEEDS:
        for task_index, task in enumerate(HELD_OUT_TASKS):
            group_name = f"seed_{seed}_task_{task_index}"
            pairs = {
                "reptile": (
                    f"reptile_ppo_seed_{seed}.zip",
                    f"adapted_reptile_seed_{seed}_task_{task_index}.zip",
                ),
                "multitask_ppo": (
                    f"multitask_ppo_baseline_seed_{seed}.zip",
                    f"adapted_multitask_seed_{seed}_task_{task_index}.zip",
                ),
            }
            group = {}
            probes = build_probe_observations(task)
            for method, (frozen_name, adapted_name) in pairs.items():
                frozen = PPO.load(str(checkpoint_path(frozen_name)), device="cpu")
                adapted = PPO.load(str(checkpoint_path(adapted_name)), device="cpu")
                rows = []
                for probe in probes:
                    frozen_logits, frozen_probs = policy_output(frozen, probe["observation"])
                    adapted_logits, adapted_probs = policy_output(adapted, probe["observation"])
                    rows.append({
                        "distance": probe["distance"],
                        "manhattan_distance": probe["manhattan_distance"],
                        "thirst": probe["thirst"],
                        "frozen_logits": [float(v) for v in frozen_logits],
                        "adapted_logits": [float(v) for v in adapted_logits],
                        "logit_delta": [float(v) for v in adapted_logits - frozen_logits],
                        "frozen_probabilities": [float(v) for v in frozen_probs],
                        "adapted_probabilities": [float(v) for v in adapted_probs],
                        "probability_delta": [float(v) for v in adapted_probs - frozen_probs],
                        "frozen_argmax": int(np.argmax(frozen_probs)),
                        "adapted_argmax": int(np.argmax(adapted_probs)),
                    })
                group[method] = {
                    "actor_layers": layer_parameter_audit(frozen, adapted),
                    "probe_outputs": rows,
                }
                del frozen, adapted
            report["groups"][group_name] = group

    summary = {}
    for method in ("reptile", "multitask_ppo"):
        rows = [group[method] for group in report["groups"].values()]
        layer_names = sorted({
            name for row in rows for name in row["actor_layers"]
        })
        layer_summary = {}
        for name in layer_names:
            values = [row["actor_layers"][name]["relative_delta_l2"]
                      for row in rows if name in row["actor_layers"]]
            layer_summary[name] = {
                "mean_relative_delta_l2": statistics.fmean(values),
                "median_relative_delta_l2": statistics.median(values),
                "min": min(values), "max": max(values),
                "group_count": len(values),
            }
        probe_summary = {}
        for distance in DISTANCES:
            for thirst in THIRST_LEVELS:
                matching = [
                    next(p for p in row["probe_outputs"]
                         if p["distance"] == distance and p["thirst"] == thirst)
                    for row in rows
                ]
                action_count = len(matching[0]["probability_delta"])
                per_action = {}
                for action in range(action_count):
                    deltas = [p["probability_delta"][action] for p in matching]
                    per_action[str(action)] = {
                        "mean_probability_delta": statistics.fmean(deltas),
                        "median_probability_delta": statistics.median(deltas),
                        "positive_group_count": sum(v > 0 for v in deltas),
                        "negative_group_count": sum(v < 0 for v in deltas),
                        "near_zero_group_count": sum(abs(v) <= 1e-8 for v in deltas),
                    }
                drink_deltas = [p["probability_delta"][9] for p in matching]
                logit_drink = [p["logit_delta"][9] for p in matching]
                probe_summary[f"{distance}_thirst_{int(thirst)}"] = {
                    "actions": per_action,
                    "drink_probability_delta": {
                        "mean": statistics.fmean(drink_deltas),
                        "median": statistics.median(drink_deltas),
                        "positive_group_count": sum(v > 0 for v in drink_deltas),
                        "negative_group_count": sum(v < 0 for v in drink_deltas),
                    },
                    "drink_logit_delta": {
                        "mean": statistics.fmean(logit_drink),
                        "median": statistics.median(logit_drink),
                    },
                    "adapted_drink_probability_mean": statistics.fmean(
                        p["adapted_probabilities"][9] for p in matching
                    ),
                }
        summary[method] = {
            "actor_layer_movement": layer_summary,
            "state_conditioned_action_shifts": probe_summary,
        }
    report["summary"] = summary
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "run65_actor_layer_logit_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
