"""Run one seed of the novel-task adaptation extension to Reptile protocol v4.

Reuses the pre-registered adapt_and_compare implementation. All adaptation
copies are new artifacts; immutable source checkpoints are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import gymnasium
import numpy as np
import sb3_contrib
import stable_baselines3
import torch

from diagnose_maskable_novel_task_generalization import NOVEL_TASKS
from train_maskable_reptile_v2 import (
    ADAPTATION_BUDGETS,
    ADAPTATION_ENTROPY,
    ADAPTATION_TARGET_KL,
    adapt_and_compare,
    configure_determinism,
    load_dagger_round3_initialization,
    locate_artifact_file,
)
from train_maskable_transfer import REWARD_CONFIG


TRAIN_TO_DAGGER_SEED = {101: 404, 202: 505, 303: 606}
EXPECTED_BUDGETS = (0, 1024, 5120, 10240)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_metadata():
    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[-1].strip()
                break
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "sb3_contrib": sb3_contrib.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "mkldnn_deterministic": torch.backends.mkldnn.deterministic,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seed", type=int, required=True, choices=(101, 202, 303))
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--dagger-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--source-dagger-artifact-id", type=int, required=True)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--meta-envs", type=int, default=4)
    parser.add_argument("--eval-seed-base", type=int, default=14000000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.eval_episodes != 20 or args.meta_envs != 4:
        raise SystemExit("novel-task extension fixes 20 evaluation episodes and four adaptation environments")
    if tuple(ADAPTATION_BUDGETS) != EXPECTED_BUDGETS:
        raise RuntimeError(f"Protocol v4 budget mismatch: {ADAPTATION_BUDGETS}")

    configure_determinism()
    args.output.mkdir(parents=True, exist_ok=True)

    source_summary_path = locate_artifact_file(
        args.reptile_artifact_root, "maskable_reptile_summary.json"
    )
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    matches = [
        row for row in source_summary["seed_results"]
        if int(row["training_seed"]) == args.training_seed
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one Run357 record for seed {args.training_seed}")
    source = matches[0]

    dagger_seed = TRAIN_TO_DAGGER_SEED[args.training_seed]
    if int(source["dagger_initialization_seed"]) != dagger_seed:
        raise RuntimeError(
            f"DAgger seed mapping mismatch: expected {dagger_seed}, "
            f"Run357 summary has {source['dagger_initialization_seed']}"
        )
    dagger_checkpoint, dagger_policy_hash, dagger_zip_hash = load_dagger_round3_initialization(
        args.dagger_artifact_root, dagger_seed
    )
    reptile_checkpoint = locate_artifact_file(
        args.reptile_artifact_root, source["reptile_checkpoint"]
    )
    multitask_checkpoint = locate_artifact_file(
        args.reptile_artifact_root, source["multitask_checkpoint"]
    )
    reptile_zip_hash = sha256_file(reptile_checkpoint)
    multitask_zip_hash = sha256_file(multitask_checkpoint)
    if reptile_zip_hash != source["reptile_checkpoint_sha256"]:
        raise RuntimeError("Run357 Reptile checkpoint SHA-256 mismatch")
    if multitask_zip_hash != source["multitask_checkpoint_sha256"]:
        raise RuntimeError("Run357 multitask checkpoint SHA-256 mismatch")

    seed_record = {
        "training_seed": args.training_seed,
        "dagger_initialization_seed": dagger_seed,
        "source_artifact_ids": {
            "reptile_multitask": args.source_reptile_artifact_id,
            "dagger_round3": args.source_dagger_artifact_id,
        },
        "source_pretraining_steps": {
            "reptile": int(source["reptile_pretraining_steps"]),
            "multitask": int(source["multitask_pretraining_steps"]),
        },
        "source_checkpoints": {
            "dagger": {
                "filename": dagger_checkpoint.name,
                "policy_state_sha256": dagger_policy_hash,
                "zip_sha256": dagger_zip_hash,
            },
            "reptile": {
                "filename": reptile_checkpoint.name,
                "policy_state_sha256": source["reptile_policy_state_sha256"],
                "zip_sha256": reptile_zip_hash,
            },
            "multitask": {
                "filename": multitask_checkpoint.name,
                "policy_state_sha256": source["multitask_policy_state_sha256"],
                "zip_sha256": multitask_zip_hash,
            },
        },
        "adaptation_environment_count": args.meta_envs,
        "evaluation_episodes_per_task_checkpoint": args.eval_episodes,
        "adaptation_budgets": list(ADAPTATION_BUDGETS),
        "evaluation_mode": "deterministic=True (Protocol v4)",
        "novel_tasks": NOVEL_TASKS,
        "reward_config": REWARD_CONFIG,
        "ppo_adaptation_config": {
            "learning_rate": 3e-4,
            "n_steps": 256,
            "batch_size": 64,
            "n_epochs": 5,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": ADAPTATION_ENTROPY,
            "target_kl": ADAPTATION_TARGET_KL,
            "network": {"pi": [64, 64], "vf": [64, 64]},
            "optimizer_state_cleared_for_reptile_and_multitask": True,
        },
        "held_out_task_results": [],
    }

    for task_index, task in enumerate(NOVEL_TASKS):
        eval_seeds = [
            args.eval_seed_base + args.training_seed * 1000
            + task_index * args.eval_episodes + j
            for j in range(args.eval_episodes)
        ]
        curves = adapt_and_compare(
            reptile_checkpoint,
            multitask_checkpoint,
            args.training_seed,
            task_index,
            task,
            eval_seeds,
            args.output,
            args.meta_envs,
            dagger_checkpoint=dagger_checkpoint,
        )
        seed_record["held_out_task_results"].append(curves)

    seed_record["runtime"] = runtime_metadata()
    seed_record["training_performed"] = True
    seed_record["optimizer_steps_performed"] = True
    seed_record["planned_interactions_per_adaptation_model"] = 10240
    seed_record["planned_total_adaptation_interactions"] = (
        len(NOVEL_TASKS) * 3 * 10240
    )
    seed_record["source_checkpoints_modified"] = False
    seed_record["production_or_browser_simulation_changed"] = False
    seed_record["main_modified"] = False
    seed_record["interpretation"] = (
        "Novel-task extension of Reptile Protocol v4. A result is fast-adaptation "
        "evidence only within this environment family; the formal gate and fresh "
        "independent replication are evaluated by the aggregate job."
    )

    output_file = args.output / f"novel_task_adaptation_seed_{args.training_seed}.json"
    output_file.write_text(
        json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "training_seed": args.training_seed,
        "dagger_seed": dagger_seed,
        "runtime": seed_record["runtime"],
        "task_count": len(NOVEL_TASKS),
        "evaluation_episodes_per_task_checkpoint": args.eval_episodes,
        "evaluation_episode_details": "preserved in per-method curves",
        "output": output_file.name,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
