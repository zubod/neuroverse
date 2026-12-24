"""Fixed-state action-preference audit for MaskablePPO checkpoints.

Uses geometry-valid observations and each probe's exact environment action mask.
Inference-only: no environment transitions or optimizer updates are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_ppo_v2 import baseline_action_v2


def build_probes():
    env = EmbodiedSurvivalEnvV2(task_config={
        "water_center": (24, 24),
        "plant_count": 10,
        "toxicity_max": 0.7,
    })
    env.reset(seed=20261224)
    probes = []
    for thirst in (10.0, 35.0, 70.0, 95.0):
        for hunger in (10.0, 35.0, 70.0, 95.0):
            for water_distance in (1, 2, 5, 10):
                for plant_distance in (1, 5, 10):
                    env.x = 23 - water_distance
                    env.y = 24
                    env.hunger = hunger
                    env.thirst = thirst
                    env.energy = 80.0
                    env.age = 100
                    env.tolerance = 0.5
                    env.last_action_success = 0.0
                    env.plants = [{
                        "x": env.x,
                        "y": env.y - plant_distance,
                        "biomass": 0.8,
                        "nutrition": 1.0,
                        "toxicity": 0.2,
                    }]
                    obs = env._observation()
                    observed_water_distance = int(round((float(obs[11]) + 1.0) * 31.0))
                    observed_plant_distance = int(round((float(obs[6]) + 1.0) * 31.0))
                    if observed_water_distance != water_distance:
                        raise AssertionError(
                            f"water probe mismatch: expected {water_distance}, got {observed_water_distance}"
                        )
                    if observed_plant_distance != plant_distance:
                        raise AssertionError(
                            f"plant probe mismatch: expected {plant_distance}, got {observed_plant_distance}"
                        )
                    mask = np.asarray(env.action_masks(), dtype=np.bool_)
                    teacher_action = int(baseline_action_v2(obs))
                    if not mask.any() or not mask[teacher_action]:
                        raise AssertionError("teacher selected an illegal action in fixed-state probe")
                    probes.append({
                        "thirst": thirst,
                        "hunger": hunger,
                        "water_distance": water_distance,
                        "plant_distance": plant_distance,
                        "observation": obs.astype(np.float32).tolist(),
                        "action_mask": mask.tolist(),
                        "teacher_action": teacher_action,
                        "can_drink": bool(obs[16] > 0),
                        "can_eat": bool(obs[15] > 0),
                    })
    env.close()
    return probes


def locate_checkpoint(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {filename} under {root}; found {len(matches)}")
    return matches[0]


def masked_policy_probs(model, observation, action_mask):
    obs_tensor, _ = model.policy.obs_to_tensor(
        np.asarray(observation, dtype=np.float32)
    )
    mask_tensor = torch.as_tensor(
        action_mask, dtype=torch.bool, device=obs_tensor.device
    ).reshape(1, -1)
    with torch.no_grad():
        probs = model.policy.get_distribution(
            obs_tensor, action_masks=mask_tensor
        ).distribution.probs
    result = probs.detach().cpu().numpy()[0]
    if np.any(result[~np.asarray(action_mask, dtype=np.bool_)] != 0.0):
        raise AssertionError("MaskablePPO assigned probability to an illegal action")
    return result


def group_mean(rows, predicate, field):
    values = [float(row[field]) for row in rows if predicate(row)]
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "population_sd": statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None,
    }


def audit_model(model, probes):
    rows = []
    for probe in probes:
        probs = masked_policy_probs(
            model, probe["observation"], probe["action_mask"]
        )
        teacher_action = int(probe["teacher_action"])
        rows.append({
            **{k: probe[k] for k in (
                "thirst", "hunger", "water_distance", "plant_distance",
                "can_drink", "can_eat",
            )},
            "teacher_action": teacher_action,
            "teacher_action_probability": float(probs[teacher_action]),
            "teacher_action_match": int(np.argmax(probs)) == teacher_action,
            "probabilities": [float(x) for x in probs],
            "argmax_action": int(np.argmax(probs)),
            "p_eat": float(probs[8]),
            "p_drink": float(probs[9]),
            "entropy": float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum()),
        })

    thirst_water = {}
    for thirst in (10.0, 35.0, 70.0, 95.0):
        thirst_water[str(int(thirst))] = {}
        for distance in (1, 2, 5, 10):
            thirst_water[str(int(thirst))][str(distance)] = group_mean(
                rows,
                lambda r, t=thirst, d=distance: r["thirst"] == t and r["water_distance"] == d,
                "p_drink",
            )

    return {
        "probe_count": len(rows),
        "teacher_argmax_agreement": group_mean(rows, lambda r: True, "teacher_action_match"),
        "mean_teacher_action_probability": group_mean(rows, lambda r: True, "teacher_action_probability"),
        "mean_p_drink_when_thirst_low": group_mean(rows, lambda r: r["thirst"] <= 35, "p_drink"),
        "mean_p_drink_when_thirst_high": group_mean(rows, lambda r: r["thirst"] >= 70, "p_drink"),
        "mean_p_drink_when_can_drink": group_mean(rows, lambda r: r["can_drink"], "p_drink"),
        "mean_p_drink_when_cannot_drink": group_mean(rows, lambda r: not r["can_drink"], "p_drink"),
        "mean_p_eat_when_hunger_low": group_mean(rows, lambda r: r["hunger"] <= 35, "p_eat"),
        "mean_p_eat_when_hunger_high": group_mean(rows, lambda r: r["hunger"] >= 70, "p_eat"),
        "mean_entropy": group_mean(rows, lambda r: True, "entropy"),
        "argmax_action_counts": {
            str(action): sum(row["argmax_action"] == action for row in rows)
            for action in range(10)
        },
        "p_drink_by_thirst_and_water_distance": thirst_water,
        "probes": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-root", type=Path, required=True)
    parser.add_argument("--no-bc-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_action_preferences"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    probes = build_probes()
    report = {
        "experiment": "MaskablePPO fixed-state action preference audit",
        "probe_count": len(probes),
        "action_masks_used": True,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "models": {},
    }
    model_roots = [("bc_only", args.bc_root)] + [
        (f"no_bc_replica_{index + 1}", root)
        for index, root in enumerate(args.no_bc_root)
    ]
    for label, root in model_roots:
        report["models"][label] = {}
        for seed in (101, 202, 303):
            checkpoint = locate_checkpoint(
                root, f"maskable_ppo_v2_seed_{seed}.zip"
            )
            model = MaskablePPO.load(str(checkpoint), device="cpu")
            report["models"][label][str(seed)] = {
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                **audit_model(model, probes),
            }
            del model
    (args.output / "maskable_action_preferences.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compact = {
        label: {
            seed: {
                "teacher_argmax_agreement": row["teacher_argmax_agreement"]["mean"],
                "teacher_action_probability": row["mean_teacher_action_probability"]["mean"],
                "low_thirst_p_drink": row["mean_p_drink_when_thirst_low"]["mean"],
                "high_thirst_p_drink": row["mean_p_drink_when_thirst_high"]["mean"],
                "high_hunger_p_eat": row["mean_p_eat_when_hunger_high"]["mean"],
                "mean_entropy": row["mean_entropy"]["mean"],
                "argmax_action_counts": row["argmax_action_counts"],
            }
            for seed, row in seeds.items()
        }
        for label, seeds in report["models"].items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
