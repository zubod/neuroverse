"""Evaluate immutable Run-65 Reptile/PPO checkpoints on one fixed valid observation bank.

Inference-only: no optimizer steps, environment stepping, checkpoint writes, or promotion.
The probe bank is built from valid environment layouts and controlled in-range states,
then reused byte-for-byte for every checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv, WORLD_SIZE

SOURCE_ARTIFACT_ID = 17614452869
SOURCE_ARTIFACT_SHA256 = "6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be"
TRAINING_SEEDS = (101, 202, 303)
WATER_CENTERS = ((8, 23), (23, 8))
PLANT_COUNTS = (12, 65)
TASKS = [
    {
        "water_center": center,
        "plant_count": count,
        "toxicity_max": 0.30,
        "hunger_rate": 0.50,
        "thirst_rate": 0.50,
    }
    for center in WATER_CENTERS
    for count in PLANT_COUNTS
]
DISTANCES = (1, 2, 4, 8, 15, 20)
THIRST_VALUES = (35.0, 65.0, 90.0)
HUNGER_VALUES = (35.0, 65.0)
ENERGY_VALUES = (55.0, 90.0)
LAST_ACTION_SUCCESS_VALUES = (0.0, 1.0)
LAYOUT_SEEDS = (101, 202, 303)
POSITIONS_PER_DISTANCE = 4
ACTION_NAMES = [f"move_{i}" for i in range(8)] + ["eat", "drink"]


def nearest_water_distance(x, y, water_cells):
    return min(abs(wx - x) + abs(wy - y) for wx, wy in water_cells)


def choose_positions(task, distance, count, task_index):
    env = EmbodiedSurvivalEnv(task_config=task)
    water_cells = set(env._water_cells())
    candidates = [
        (x, y)
        for x in range(WORLD_SIZE)
        for y in range(WORLD_SIZE)
        if (x, y) not in water_cells
        and nearest_water_distance(x, y, water_cells) == distance
    ]
    env.close()
    if len(candidates) < count:
        raise RuntimeError(
            f"Only {len(candidates)} valid positions for distance={distance}, task={task_index}"
        )
    rng = random.Random(65000 + task_index * 100 + distance)
    return sorted(rng.sample(candidates, count))


def build_probe_bank(
    tasks=None,
    layout_seeds=LAYOUT_SEEDS,
    distances=DISTANCES,
    positions_per_distance=POSITIONS_PER_DISTANCE,
    thirst_values=THIRST_VALUES,
    hunger_values=HUNGER_VALUES,
    energy_values=ENERGY_VALUES,
    last_action_success_values=LAST_ACTION_SUCCESS_VALUES,
):
    tasks = TASKS if tasks is None else tasks
    observations = []
    metadata = []

    for task_index, task in enumerate(tasks):
        env = EmbodiedSurvivalEnv(task_config=task)
        water_cells = env._water_cells()
        positions = {
            distance: choose_positions(task, distance, positions_per_distance, task_index)
            for distance in distances
        }

        for layout_seed in layout_seeds:
            env.reset(seed=int(layout_seed))
            for distance in distances:
                for x, y in positions[distance]:
                    if (x, y) in water_cells:
                        raise AssertionError("probe position overlaps a water cell")
                    if nearest_water_distance(x, y, water_cells) != distance:
                        raise AssertionError("probe position has incorrect water distance")

                    for thirst in thirst_values:
                        for hunger in hunger_values:
                            for energy in energy_values:
                                for last_success in last_action_success_values:
                                    env.x, env.y = x, y
                                    env.thirst = float(thirst)
                                    env.hunger = float(hunger)
                                    env.energy = float(energy)
                                    env.age = min(900, env.max_steps - 1)
                                    env.steps = env.age
                                    env.visited.fill(False)
                                    env.visited[x, y] = True
                                    env.last_action_success = float(last_success)
                                    obs = env._observation()

                                    if obs.shape != (17,) or not np.isfinite(obs).all():
                                        raise AssertionError("invalid probe observation shape or values")
                                    if np.any(obs < -1.0) or np.any(obs > 1.0):
                                        raise AssertionError("probe observation outside declared Box")
                                    decoded_distance = (float(obs[12]) + 1.0) * (WORLD_SIZE - 1)
                                    if abs(decoded_distance - distance) > 1e-4:
                                        raise AssertionError(
                                            f"distance decode mismatch: {decoded_distance} vs {distance}"
                                        )
                                    decoded_thirst = (float(obs[1]) + 1.0) * 50.0
                                    if abs(decoded_thirst - thirst) > 1e-4:
                                        raise AssertionError("thirst feature decode mismatch")

                                    observations.append(obs.copy())
                                    metadata.append({
                                        "task_index": task_index,
                                        "layout_seed": int(layout_seed),
                                        "distance": int(distance),
                                        "thirst": float(thirst),
                                        "hunger": float(hunger),
                                        "energy": float(energy),
                                        "last_action_success": float(last_success),
                                        "x": int(x),
                                        "y": int(y),
                                    })
        env.close()

    matrix = np.asarray(observations, dtype=np.float32)
    metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    bank_hash = hashlib.sha256(
        matrix.tobytes(order="C") + metadata_json.encode("utf-8")
    ).hexdigest()
    return matrix, metadata, bank_hash


def locate_checkpoint(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one immutable checkpoint named {filename}, found {len(matches)}"
        )
    return matches[0]


def aggregate_rows(probabilities, logits, entropies, metadata, indices):
    selected = np.asarray(indices, dtype=np.int64)
    probs = probabilities[selected]
    raw_logits = logits[selected]
    entropy = entropies[selected]
    argmax = np.argmax(probs, axis=1)
    return {
        "count": int(len(selected)),
        "mean_action_probabilities": probs.mean(axis=0).tolist(),
        "mean_action_logits": raw_logits.mean(axis=0).tolist(),
        "mean_entropy_nats": float(entropy.mean()),
        "argmax_action_counts": np.bincount(argmax, minlength=10).tolist(),
        "drink_probability_mean": float(probs[:, 9].mean()),
        "drink_argmax_fraction": float(np.mean(argmax == 9)),
    }


def summarize_policy(probabilities, logits, entropies, metadata):
    groups = defaultdict(list)
    for index, row in enumerate(metadata):
        groups["overall"].append(index)
        groups[f"task_{row['task_index']}"].append(index)
        groups[f"distance_{row['distance']}"].append(index)
        groups[f"thirst_{int(row['thirst'])}"].append(index)
        if row["thirst"] >= 65.0:
            groups["high_thirst"].append(index)
            groups[f"high_thirst_distance_{row['distance']}"].append(index)
        if row["distance"] <= 1:
            groups["adjacent_water"].append(index)
            if row["thirst"] >= 65.0:
                groups["high_thirst_adjacent_water"].append(index)
    return {
        key: aggregate_rows(probabilities, logits, entropies, metadata, indices)
        for key, indices in sorted(groups.items())
    }


def paired_delta(reptile_probs, ppo_probs, reptile_entropy, ppo_entropy, metadata):
    delta = reptile_probs - ppo_probs
    groups = defaultdict(list)
    for index, row in enumerate(metadata):
        groups["overall"].append(index)
        groups[f"distance_{row['distance']}"].append(index)
        if row["thirst"] >= 65.0:
            groups["high_thirst"].append(index)
            groups[f"high_thirst_distance_{row['distance']}"].append(index)
        if row["distance"] <= 1 and row["thirst"] >= 65.0:
            groups["high_thirst_adjacent_water"].append(index)

    result = {}
    for key, indices in sorted(groups.items()):
        idx = np.asarray(indices, dtype=np.int64)
        drink_delta = delta[idx, 9]
        result[key] = {
            "count": int(len(idx)),
            "mean_probability_delta_policy_a_minus_policy_b": delta[idx].mean(axis=0).tolist(),
            "drink_probability_delta_mean": float(drink_delta.mean()),
            "drink_probability_delta_median": float(np.median(drink_delta)),
            "drink_probability_delta_p10": float(np.quantile(drink_delta, 0.10)),
            "drink_probability_delta_p90": float(np.quantile(drink_delta, 0.90)),
            "fraction_states_policy_a_higher_drink_probability": float(np.mean(drink_delta > 0)),
            "mean_entropy_delta_policy_a_minus_policy_b": float(
                (reptile_entropy[idx] - ppo_entropy[idx]).mean()
            ),
            "fraction_identical_argmax_actions": float(
                np.mean(np.argmax(reptile_probs[idx], axis=1) == np.argmax(ppo_probs[idx], axis=1))
            ),
        }
    return result


def evaluate_checkpoint(path: Path, observations: np.ndarray):
    model = PPO.load(str(path), device="cpu")
    model.policy.set_training_mode(False)
    all_probs, all_logits, all_entropy = [], [], []

    with torch.no_grad():
        for start in range(0, len(observations), 512):
            batch = torch.as_tensor(
                observations[start:start + 512], dtype=torch.float32, device=model.device
            )
            distribution = model.policy.get_distribution(batch).distribution
            probs = distribution.probs
            latent_pi = model.policy.mlp_extractor.forward_actor(batch)
            logits = model.policy.action_net(latent_pi)
            entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
            all_probs.append(probs.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_entropy.append(entropy.cpu().numpy())

    del model
    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_entropy, axis=0),
    )


def main():
    root = Path("artifacts/run65")
    out = Path("artifacts/fixed_state_probe")
    out.mkdir(parents=True, exist_ok=True)

    observations, metadata, bank_hash = build_probe_bank()
    checkpoint_results = {}
    policy_arrays = {}
    checkpoint_hashes = {}

    for seed in TRAINING_SEEDS:
        for label, filename in (
            ("reptile", f"reptile_ppo_seed_{seed}.zip"),
            ("ppo", f"multitask_ppo_baseline_seed_{seed}.zip"),
        ):
            checkpoint = locate_checkpoint(root, filename)
            checkpoint_hashes[filename] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            probs, logits, entropy = evaluate_checkpoint(checkpoint, observations)
            policy_arrays[(seed, label)] = (probs, logits, entropy)
            checkpoint_results[f"seed_{seed}_{label}"] = {
                "checkpoint": filename,
                "checkpoint_sha256": checkpoint_hashes[filename],
                "groups": summarize_policy(probs, logits, entropy, metadata),
            }

    # Run 65 also preserved the final 10,240-step task-adapted checkpoints.
    # Evaluate these without further training on the same frozen probe bank.
    adapted_task_configs = [
        {"water_center": (8, 23), "plant_count": 65, "toxicity_max": 0.55,
         "hunger_rate": 0.45, "thirst_rate": 0.53},
        {"water_center": (23, 8), "plant_count": 65, "toxicity_max": 0.55,
         "hunger_rate": 0.45, "thirst_rate": 0.53},
        {"water_center": (8, 23), "plant_count": 110, "toxicity_max": 0.90,
         "hunger_rate": 0.58, "thirst_rate": 0.70},
        {"water_center": (23, 8), "plant_count": 110, "toxicity_max": 0.90,
         "hunger_rate": 0.58, "thirst_rate": 0.70},
    ]
    for seed in TRAINING_SEEDS:
        for task_index, task_config in enumerate(adapted_task_configs):
            for label, filename in (
                ("reptile", f"adapted_reptile_seed_{seed}_task_{task_index}.zip"),
                ("ppo", f"adapted_multitask_seed_{seed}_task_{task_index}.zip"),
            ):
                policy_label = f"{label}_adapted_task_{task_index}"
                checkpoint = locate_checkpoint(root, filename)
                checkpoint_hashes[filename] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                probs, logits, entropy = evaluate_checkpoint(checkpoint, observations)
                policy_arrays[(seed, policy_label)] = (probs, logits, entropy)
                checkpoint_results[f"seed_{seed}_{policy_label}"] = {
                    "checkpoint": filename,
                    "checkpoint_sha256": checkpoint_hashes[filename],
                    "adaptation_task_config": task_config,
                    "adaptation_budget_environment_steps": 10240,
                    "groups": summarize_policy(probs, logits, entropy, metadata),
                }

    paired = {}
    paired_adapted = {}
    adaptation_vs_frozen = {}
    for seed in TRAINING_SEEDS:
        reptile = policy_arrays[(seed, "reptile")]
        ppo = policy_arrays[(seed, "ppo")]
        paired[f"seed_{seed}"] = paired_delta(
            reptile[0], ppo[0], reptile[2], ppo[2], metadata
        )
        for task_index in range(4):
            reptile_adapted = policy_arrays[(seed, f"reptile_adapted_task_{task_index}")]
            ppo_adapted = policy_arrays[(seed, f"ppo_adapted_task_{task_index}")]
            key = f"seed_{seed}_task_{task_index}"
            paired_adapted[key] = paired_delta(
                reptile_adapted[0], ppo_adapted[0],
                reptile_adapted[2], ppo_adapted[2], metadata
            )
            adaptation_vs_frozen[key] = {
                "reptile_adapted_minus_frozen": paired_delta(
                    reptile_adapted[0], reptile[0],
                    reptile_adapted[2], reptile[2], metadata
                ),
                "ppo_adapted_minus_frozen": paired_delta(
                    ppo_adapted[0], ppo[0],
                    ppo_adapted[2], ppo[2], metadata
                ),
            }

    arrays_path = out / "fixed_state_policy_arrays.npz"
    np.savez_compressed(
        arrays_path,
        observations=observations,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        **{
            f"seed_{seed}_{label}_{kind}": array
            for (seed, label), arrays in policy_arrays.items()
            for kind, array in zip(("probabilities", "logits", "entropy"), arrays)
        },
    )

    summary = {
        "experiment": "Run-65 fixed identical observation-bank policy comparison",
        "source_artifact_id": SOURCE_ARTIFACT_ID,
        "source_artifact_sha256": SOURCE_ARTIFACT_SHA256,
        "source_checkpoint_sha256": checkpoint_hashes,
        "probe_bank_sha256": bank_hash,
        "probe_count": int(len(observations)),
        "observation_shape": list(observations.shape),
        "tasks": TASKS,
        "water_distance_values": list(DISTANCES),
        "adapted_checkpoint_budget_environment_steps": 10240,
        "adapted_checkpoint_task_configs": adapted_task_configs,
        "thirst_values": list(THIRST_VALUES),
        "hunger_values": list(HUNGER_VALUES),
        "energy_values": list(ENERGY_VALUES),
        "layout_seeds": list(LAYOUT_SEEDS),
        "positions_per_distance": POSITIONS_PER_DISTANCE,
        "actions": ACTION_NAMES,
        "inference_only": True,
        "optimizer_steps_performed": False,
        "environment_steps_performed": False,
        "checkpoints_modified": False,
        "checkpoints_saved": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "policies": checkpoint_results,
        "paired_reptile_minus_ppo": paired,
        "paired_adapted_reptile_minus_ppo": paired_adapted,
        "adapted_minus_frozen_policy_deltas": adaptation_vs_frozen,
        "interpretation_guard": (
            "This is a fixed-state action-preference comparison on valid constructed observations. "
            "It isolates policy outputs from policy-induced state-occupancy changes, but does not "
            "measure trajectory success or establish causal learning-to-learn."
        ),
        "arrays_file": arrays_path.name,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "experiment": summary["experiment"],
        "probe_count": summary["probe_count"],
        "probe_bank_sha256": bank_hash,
        "source_checkpoint_sha256": checkpoint_hashes,
        "inference_only": True,
        "optimizer_steps_performed": False,
        "paired_reptile_minus_ppo": {
            key: value["overall"] for key, value in paired.items()
        },
        "adapted_minus_frozen_overall": {
            key: {
                "reptile": value["reptile_adapted_minus_frozen"]["overall"],
                "ppo": value["ppo_adapted_minus_frozen"]["overall"],
            }
            for key, value in adaptation_vs_frozen.items()
        },
        "arrays_file": arrays_path.name,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
