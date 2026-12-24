"""Read-only fixed-state audit for DAgger-initialized MaskablePPO Reptile.

Verifies the DAgger round-3 prior against both immutable source artifacts,
then compares frozen/adapted Reptile, frozen DAgger, multitask and scratch
policies on one common 192-state probe bank with exact legal-action masks.
No training, optimizer steps, environment transitions, checkpoint writes or
promotions are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from sb3_contrib import MaskablePPO

from diagnose_maskable_ppo_v2_action_preferences import build_probes, audit_model
from train_maskable_ppo_v2 import policy_state_sha256


def mean(values):
    return statistics.fmean(values) if values else None


def locate_file(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename!r} under {root}; found {len(matches)}"
        )
    return matches[0]


def summarize_group(row):
    probes = row["probes"]
    high_valid = [p["p_drink"] for p in probes if p["thirst"] >= 70 and p["can_drink"]]
    low_valid = [p["p_drink"] for p in probes if p["thirst"] <= 35 and p["can_drink"]]
    high_invalid = [p["p_drink"] for p in probes if p["thirst"] >= 70 and not p["can_drink"]]
    high_hunger_valid = [p["p_eat"] for p in probes if p["hunger"] >= 70 and p["can_eat"]]
    return {
        "high_thirst_can_drink_p": mean(high_valid),
        "low_thirst_can_drink_p": mean(low_valid),
        "high_thirst_cannot_drink_p": mean(high_invalid),
        "high_hunger_can_eat_p": mean(high_hunger_valid),
        "teacher_argmax_agreement": row["teacher_argmax_agreement"]["mean"],
        "mean_teacher_action_probability": row["mean_teacher_action_probability"]["mean"],
        "mean_entropy": row["mean_entropy"]["mean"],
        "argmax_action_counts": row["argmax_action_counts"],
        "probe_count": row["probe_count"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--dagger-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--source-dagger-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reptile_dagger_fixed_state"))
    args = parser.parse_args()

    reptile_summary = json.loads(
        locate_file(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8")
    )
    dagger_summary = json.loads(
        locate_file(args.dagger_artifact_root, "maskable_dagger_summary.json").read_text(encoding="utf-8")
    )
    if reptile_summary.get("initialization_mode") != "independent_dagger_round3":
        raise RuntimeError("Reptile artifact is not marked as independent DAgger round-3 initialized")
    if reptile_summary.get("dagger_init_source_artifact_id") != args.source_dagger_artifact_id:
        raise RuntimeError("DAgger source artifact ID does not match the Reptile training summary")

    dagger_seed_records = {int(x["training_seed"]): x for x in dagger_summary["seed_results"]}
    probes = build_probes()
    output = {
        "experiment": "DAgger-initialized Reptile fixed-state action preference audit",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "source_dagger_artifact_id": args.source_dagger_artifact_id,
        "probe_count": len(probes),
        "action_masks_used": True,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": False,
        "checkpoints_modified": False,
        "checkpoints_saved": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "models": {},
        "seed_mapping_verification": [],
    }

    def inspect(label, seed, task_index, root, filename, expected_zip_hash, expected_state_hash):
        path = locate_file(root, filename)
        zip_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_zip_hash and zip_hash != expected_zip_hash:
            raise RuntimeError(f"checkpoint ZIP SHA mismatch for {filename}")
        model = MaskablePPO.load(str(path), device="cpu")
        state_hash = policy_state_sha256(model)
        if expected_state_hash and state_hash != expected_state_hash:
            raise RuntimeError(f"policy-state SHA mismatch for {filename}")
        row = audit_model(model, probes)
        del model
        key = f"{label}_seed_{seed}" + (f"_task_{task_index}" if task_index is not None else "")
        output["models"][key] = {
            "method": label,
            "seed": int(seed),
            "task_index": task_index,
            "checkpoint": filename,
            "checkpoint_sha256": zip_hash,
            "policy_state_sha256": state_hash,
            **summarize_group(row),
            "p_drink_by_thirst_and_water_distance": row["p_drink_by_thirst_and_water_distance"],
            "full_probe_rows": row["probes"],
        }

    for seed_record in reptile_summary["seed_results"]:
        seed = int(seed_record["training_seed"])
        dagger_seed = int(seed_record["dagger_initialization_seed"])
        if int(seed_record["dagger_initialization_seed"]) != int(reptile_summary["dagger_init_seed_mapping"][str(seed)]):
            raise RuntimeError(f"unexpected DAgger seed mapping for Reptile seed {seed}")
        dagger_record = dagger_seed_records.get(dagger_seed)
        if dagger_record is None:
            raise RuntimeError(f"missing DAgger source seed {dagger_seed}")
        dagger_round3 = dagger_record["stages"]["dagger_round_3"]
        dagger_filename = seed_record["dagger_initialization_checkpoint"]
        dagger_state_hash = seed_record["dagger_initialization_policy_state_sha256"]
        dagger_zip_hash = seed_record["dagger_initialization_checkpoint_sha256"]
        if dagger_round3["policy_state_sha256"] != dagger_state_hash:
            raise RuntimeError(f"DAgger round-3 state hash mismatch for source seed {dagger_seed}")
        output["seed_mapping_verification"].append({
            "reptile_seed": seed,
            "dagger_seed": dagger_seed,
            "policy_state_sha256": dagger_state_hash,
            "checkpoint_sha256_expected": dagger_zip_hash,
            "state_hash_match": True,
        })
        inspect("dagger_frozen", seed, None, args.dagger_artifact_root, dagger_filename,
                dagger_zip_hash, dagger_state_hash)
        inspect("reptile_frozen", seed, None, args.reptile_artifact_root,
                seed_record["reptile_checkpoint"], seed_record["reptile_checkpoint_sha256"],
                seed_record["reptile_policy_state_sha256"])
        inspect("multitask_frozen", seed, None, args.reptile_artifact_root,
                seed_record["multitask_checkpoint"], seed_record["multitask_checkpoint_sha256"],
                seed_record["multitask_policy_state_sha256"])
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            for method in ("reptile", "multitask", "scratch"):
                checkpoint = task_record["adapted_checkpoints"][method]
                inspect(f"{method}_adapted", seed, task_index, args.reptile_artifact_root,
                        checkpoint["checkpoint"], None, checkpoint["policy_state_sha256"])

    aggregate = {}
    methods = sorted({v["method"] for v in output["models"].values()})
    for method in methods:
        rows = [v for v in output["models"].values() if v["method"] == method]
        aggregate[method] = {
            "checkpoint_groups": len(rows),
            "high_thirst_can_drink_p": mean([r["high_thirst_can_drink_p"] for r in rows]),
            "low_thirst_can_drink_p": mean([r["low_thirst_can_drink_p"] for r in rows]),
            "high_thirst_minus_low_thirst_drink_p": mean([
                r["high_thirst_can_drink_p"] - r["low_thirst_can_drink_p"]
                for r in rows if r["high_thirst_can_drink_p"] is not None and r["low_thirst_can_drink_p"] is not None
            ]),
            "high_thirst_cannot_drink_p": mean([r["high_thirst_cannot_drink_p"] for r in rows]),
            "high_hunger_can_eat_p": mean([r["high_hunger_can_eat_p"] for r in rows]),
            "teacher_argmax_agreement": mean([r["teacher_argmax_agreement"] for r in rows]),
            "mean_teacher_action_probability": mean([r["mean_teacher_action_probability"] for r in rows]),
            "mean_entropy": mean([r["mean_entropy"] for r in rows]),
            "mean_argmax_action_counts": [
                mean([r["argmax_action_counts"][str(action)] for r in rows])
                for action in range(10)
            ],
        }
    output["aggregate"] = aggregate
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "reptile_dagger_fixed_state_audit.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "checkpoint_groups": len(output["models"]),
                      "seed_mapping_verification": output["seed_mapping_verification"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
