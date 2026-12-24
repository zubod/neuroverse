"""Read-only fixed-state action-preference audit for the Run 313 DAgger policy.

Uses the same 192 geometry-valid v2 probes and exact action masks as the Run 322
Reptile audit. Evaluates the immutable final DAgger checkpoints only; no training,
optimizer or environment-transition steps are performed.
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


def summarize(row):
    probes = row["probes"]
    high_valid = [p["p_drink"] for p in probes if p["thirst"] >= 70 and p["can_drink"]]
    low_valid = [p["p_drink"] for p in probes if p["thirst"] <= 35 and p["can_drink"]]
    high_eat = [p["p_eat"] for p in probes if p["hunger"] >= 70 and p["can_eat"]]
    low_eat = [p["p_eat"] for p in probes if p["hunger"] <= 35 and p["can_eat"]]
    return {
        "high_thirst_can_drink_p": mean(high_valid),
        "low_thirst_can_drink_p": mean(low_valid),
        "high_minus_low_thirst_drink_p": mean(high_valid) - mean(low_valid),
        "high_hunger_can_eat_p": mean(high_eat),
        "low_hunger_can_eat_p": mean(low_eat),
        "high_minus_low_hunger_eat_p": mean(high_eat) - mean(low_eat),
        "teacher_argmax_agreement": row["teacher_argmax_agreement"]["mean"],
        "mean_teacher_action_probability": row["mean_teacher_action_probability"]["mean"],
        "mean_entropy": row["mean_entropy"]["mean"],
        "argmax_action_counts": row["argmax_action_counts"],
    }


def locate_file(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename!r} under {root}; found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/run313_dagger_fixed_state"))
    parser.add_argument("--source-artifact-id", type=int, default=17736098390)
    parser.add_argument("--label", type=str, default="Run 313 DAgger")
    parser.add_argument("--stage", type=str, default="dagger_round_3")
    args = parser.parse_args()
    if not args.label.strip() or args.source_artifact_id <= 0:
        raise SystemExit("label must be non-empty and source artifact ID must be positive")
    source_path = locate_file(args.artifact_root, "maskable_dagger_summary.json")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    probes = build_probes()
    output = {
        "experiment": f"{args.label} fixed-state action preference audit",
        "source_artifact_id": args.source_artifact_id,
        "source_stage": args.stage,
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
    }
    for seed_record in source["seed_results"]:
        seed = int(seed_record["training_seed"])
        if args.stage not in seed_record["stages"]:
            raise KeyError(f"stage {args.stage!r} missing for seed {seed_record['training_seed']}")
        stage = seed_record["stages"][args.stage]
        if args.stage == "initial_bc":
            checkpoint_name = f"maskable_dagger_seed_{seed}_initial_bc"
        elif args.stage.startswith("dagger_round_") and args.stage.removeprefix("dagger_round_").isdigit():
            checkpoint_name = f"maskable_dagger_seed_{seed}_round_{int(args.stage.removeprefix('dagger_round_'))}"
        else:
            raise ValueError(f"unsupported DAgger checkpoint stage: {args.stage!r}")
        filename = checkpoint_name + ".zip"
        checkpoint = locate_file(args.artifact_root, filename)
        zip_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = MaskablePPO.load(str(checkpoint), device="cpu")
        state_hash = policy_state_sha256(model)
        if state_hash != stage["policy_state_sha256"]:
            raise RuntimeError(f"policy-state SHA mismatch for {filename}")
        row = audit_model(model, probes)
        del model
        output["models"][str(seed)] = {
            "seed": seed,
            "checkpoint": filename,
            "checkpoint_sha256": zip_hash,
            "policy_state_sha256": state_hash,
            **summarize(row),
            "p_drink_by_thirst_and_water_distance": row["p_drink_by_thirst_and_water_distance"],
            "full_probe_rows": row["probes"],
        }
    models = list(output["models"].values())
    output["aggregate"] = {
        "checkpoint_groups": len(models),
        "high_thirst_can_drink_p": mean([m["high_thirst_can_drink_p"] for m in models]),
        "low_thirst_can_drink_p": mean([m["low_thirst_can_drink_p"] for m in models]),
        "high_minus_low_thirst_drink_p": mean([m["high_minus_low_thirst_drink_p"] for m in models]),
        "high_hunger_can_eat_p": mean([m["high_hunger_can_eat_p"] for m in models]),
        "low_hunger_can_eat_p": mean([m["low_hunger_can_eat_p"] for m in models]),
        "high_minus_low_hunger_eat_p": mean([m["high_minus_low_hunger_eat_p"] for m in models]),
        "teacher_argmax_agreement": mean([m["teacher_argmax_agreement"] for m in models]),
        "mean_teacher_action_probability": mean([m["mean_teacher_action_probability"] for m in models]),
        "mean_entropy": mean([m["mean_entropy"] for m in models]),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "dagger_fixed_state_action_audit.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"aggregate": output["aggregate"], "models": output["models"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
