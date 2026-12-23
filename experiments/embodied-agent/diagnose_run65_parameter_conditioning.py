"""Parameter and state-conditioning audit of immutable Run 65 checkpoints.

No training is performed. Compares frozen vs 10,240-step adapted Reptile and
multi-task PPO checkpoints across all 12 seed/task groups.
"""
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import HELD_OUT_TASKS

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_parameter_audit")
SEEDS = (101, 202, 303)
THIRST_LEVELS = (15.0, 70.0, 95.0)


def checkpoint_path(filename):
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename!r}; found {len(matches)}"
        )
    return matches[0]


def layer_group(name):
    if "mlp_extractor.policy_net" in name or "action_net" in name:
        return "actor"
    if "mlp_extractor.value_net" in name or "value_net" in name:
        return "critic"
    return "shared_or_other"


def parameter_delta(base, adapted):
    base_params = dict(base.policy.named_parameters())
    adapted_params = dict(adapted.policy.named_parameters())
    if base_params.keys() != adapted_params.keys():
        raise RuntimeError("Checkpoint parameter names differ")
    groups = {}
    total_base_sq = total_delta_sq = 0.0
    for name in base_params:
        a = base_params[name].detach().float().cpu()
        b = adapted_params[name].detach().float().cpu()
        delta = b - a
        dnorm = float(torch.linalg.vector_norm(delta))
        bnorm = float(torch.linalg.vector_norm(a))
        count = delta.numel()
        changed = int(torch.count_nonzero(delta).item())
        group = layer_group(name)
        row = groups.setdefault(group, {
            "delta_l2_sq": 0.0, "base_l2_sq": 0.0,
            "parameter_count": 0, "changed_parameter_count": 0,
            "layers": {},
        })
        row["delta_l2_sq"] += dnorm * dnorm
        row["base_l2_sq"] += bnorm * bnorm
        row["parameter_count"] += count
        row["changed_parameter_count"] += changed
        row["layers"][name] = {
            "delta_l2": dnorm,
            "base_l2": bnorm,
            "relative_delta_l2": dnorm / max(bnorm, 1e-12),
            "changed_fraction": changed / max(count, 1),
        }
        total_delta_sq += dnorm * dnorm
        total_base_sq += bnorm * bnorm
    for row in groups.values():
        row["delta_l2"] = math.sqrt(row.pop("delta_l2_sq"))
        row["base_l2"] = math.sqrt(row.pop("base_l2_sq"))
        row["relative_delta_l2"] = row["delta_l2"] / max(row["base_l2"], 1e-12)
        row["changed_fraction"] = (
            row["changed_parameter_count"] / max(row["parameter_count"], 1)
        )
    return {
        "total_delta_l2": math.sqrt(total_delta_sq),
        "total_base_l2": math.sqrt(total_base_sq),
        "total_relative_delta_l2": math.sqrt(total_delta_sq) / max(math.sqrt(total_base_sq), 1e-12),
        "groups": groups,
    }


def probe_policy(model, task):
    env = EmbodiedSurvivalEnv(task_config=task)
    env.reset(seed=12345)
    water_cells = set(env._water_cells())
    land = [(x, y) for x in range(32) for y in range(32) if (x, y) not in water_cells]
    def distance(p):
        return min(abs(p[0]-wx) + abs(p[1]-wy) for wx, wy in water_cells)
    near = min(land, key=distance)
    far = max(land, key=distance)
    rows = []
    for label, (x, y) in (("near", near), ("far", far)):
        env.x, env.y = x, y
        for thirst in THIRST_LEVELS:
            env.thirst, env.hunger, env.energy = thirst, 50.0, 80.0
            obs = torch.as_tensor(env._observation(), dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                dist = model.policy.get_distribution(obs).distribution
                probs = dist.probs.detach().cpu().numpy()[0]
            entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum())
            rows.append({
                "distance": label,
                "manhattan_distance": int(distance((x, y))),
                "thirst": thirst,
                "drink_probability": float(probs[9]),
                "argmax_action": int(np.argmax(probs)),
                "entropy_nats": entropy,
                "action_probabilities": [float(v) for v in probs],
            })
    env.close()
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "Run 65 parameter movement and policy conditioning audit",
        "source_checkpoint_artifact_id": 17614452869,
        "source_diagnostic_artifact_id": 17616394010,
        "training_performed": False,
        "groups": {},
    }
    for seed in SEEDS:
        for task_index, task in enumerate(HELD_OUT_TASKS):
            prefix = f"seed_{seed}_task_{task_index}"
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
            for method, (frozen_name, adapted_name) in pairs.items():
                frozen = PPO.load(str(checkpoint_path(frozen_name)), device="cpu")
                adapted = PPO.load(str(checkpoint_path(adapted_name)), device="cpu")
                group[method] = {
                    "parameter_delta": parameter_delta(frozen, adapted),
                    "frozen_probe": probe_policy(frozen, task),
                    "adapted_probe": probe_policy(adapted, task),
                }
                del frozen, adapted
            results["groups"][prefix] = group

    summary = {}
    for method in ("reptile", "multitask_ppo"):
        rows = [g[method] for g in results["groups"].values()]
        summary[method] = {}
        for key in ("total_relative_delta_l2",):
            vals = [r["parameter_delta"][key] for r in rows]
            summary[method][key] = {
                "mean": statistics.fmean(vals),
                "median": statistics.median(vals),
                "min": min(vals), "max": max(vals),
            }
        available_groups = sorted({
            group_name
            for row in rows
            for group_name in row["parameter_delta"]["groups"]
        })
        summary[method]["layer_group_relative_delta_l2"] = {}
        for group_name in available_groups:
            vals = [
                r["parameter_delta"]["groups"][group_name]["relative_delta_l2"]
                for r in rows if group_name in r["parameter_delta"]["groups"]
            ]
            summary[method]["layer_group_relative_delta_l2"][group_name] = {
                "mean": statistics.fmean(vals),
                "median": statistics.median(vals),
                "group_count": len(vals),
            }
        for checkpoint_state in ("frozen_probe", "adapted_probe"):
            for distance in ("near", "far"):
                for thirst in THIRST_LEVELS:
                    vals = [
                        next(p["drink_probability"] for p in r[checkpoint_state]
                             if p["distance"] == distance and p["thirst"] == thirst)
                        for r in rows
                    ]
                    summary[method].setdefault(checkpoint_state, {}).setdefault(distance, {})[str(int(thirst))] = {
                        "mean_drink_probability": statistics.fmean(vals),
                        "sd_across_groups": statistics.pstdev(vals),
                    }
    results["summary"] = summary
    out = OUTPUT / "run65_parameter_conditioning_audit.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "output": str(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
