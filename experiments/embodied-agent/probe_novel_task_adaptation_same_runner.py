""""Same-process reproducibility probe for Run #416 seed101 / novel Task2.

Loads immutable Run357 and DAgger sources, then repeats the exact Protocol v4
Task2 adaptation twice on one runner. No source checkpoint is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import gymnasium
import numpy as np
import sb3_contrib
import stable_baselines3
import torch

from diagnose_maskable_novel_task_generalization import NOVEL_TASKS
from run_novel_task_adaptation_seed import (
    TRAIN_TO_DAGGER_SEED,
    runtime_metadata,
    sha256_file,
)
from train_maskable_reptile_v2 import (
    ADAPTATION_BUDGETS,
    adapt_and_compare,
    configure_determinism,
    load_dagger_round3_initialization,
    locate_artifact_file,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seed", type=int, default=101, choices=(101,))
    parser.add_argument("--task-index", type=int, default=2, choices=(2,))
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--dagger-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--source-dagger-artifact-id", type=int, required=True)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--meta-envs", type=int, default=4)
    parser.add_argument("--eval-seed-base", type=int, default=14000000)
    parser.add_argument("--disable-mkldnn", action="store_true",
                        help="disable oneDNN/MKLDNN CPU kernels for the isolated backend ablation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    configure_determinism()
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False
    if tuple(ADAPTATION_BUDGETS) != (0, 1024, 5120, 10240):
        raise RuntimeError(f"Protocol v4 budget mismatch: {ADAPTATION_BUDGETS}")
    if args.eval_episodes != 20 or args.meta_envs != 4:
        raise RuntimeError("Probe must preserve Protocol v4 evaluation and environment counts")

    seed = args.training_seed
    task_index = args.task_index
    task = NOVEL_TASKS[task_index]
    dagger_seed = TRAIN_TO_DAGGER_SEED[seed]

    reptile_summary = json.loads(locate_artifact_file(
        args.reptile_artifact_root, "maskable_reptile_summary.json"
    ).read_text(encoding="utf-8"))
    source_rows = [x for x in reptile_summary["seed_results"]
                   if int(x["training_seed"]) == seed]
    if len(source_rows) != 1:
        raise RuntimeError("Expected exactly one immutable Run357 seed101 source record")
    source = source_rows[0]
    reptile_checkpoint = locate_artifact_file(
        args.reptile_artifact_root, source["reptile_checkpoint"]
    )
    multitask_checkpoint = locate_artifact_file(
        args.reptile_artifact_root, source["multitask_checkpoint"]
    )
    if sha256_file(reptile_checkpoint) != source["reptile_checkpoint_sha256"]:
        raise RuntimeError("Run357 Reptile source checkpoint digest mismatch")
    if sha256_file(multitask_checkpoint) != source["multitask_checkpoint_sha256"]:
        raise RuntimeError("Run357 multitask source checkpoint digest mismatch")
    dagger_checkpoint, dagger_policy_hash, dagger_zip_hash = load_dagger_round3_initialization(
        args.dagger_artifact_root, dagger_seed
    )

    eval_seeds = [
        args.eval_seed_base + seed * 1000 + task_index * args.eval_episodes + j
        for j in range(args.eval_episodes)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    repeats = []
    for repeat_index in range(2):
        repeat_dir = args.output / f"repeat_{repeat_index + 1}"
        repeat_dir.mkdir(parents=True, exist_ok=True)
        result = adapt_and_compare(
            reptile_checkpoint, multitask_checkpoint, seed, task_index, task,
            eval_seeds, repeat_dir, args.meta_envs,
            dagger_checkpoint=dagger_checkpoint,
        )
        repeats.append(result)

    methods = ("reptile", "multitask", "scratch")
    checkpoint_comparison = {}
    for method in methods:
        left = repeats[0]["adapted_checkpoints"][method]
        right = repeats[1]["adapted_checkpoints"][method]
        checkpoint_comparison[method] = {
            "repeat1_policy_state_sha256": left["policy_state_sha256"],
            "repeat2_policy_state_sha256": right["policy_state_sha256"],
            "exact_policy_state_match": (
                left["policy_state_sha256"] == right["policy_state_sha256"]
            ),
            "repeat1_absolute_timesteps": left["actual_timesteps"],
            "repeat2_absolute_timesteps": right["actual_timesteps"],
        }

    metric_comparison = {}
    for method in ("reptile_frozen", "reptile_adapted", "multitask_frozen",
                   "multitask_adapted", "scratch", "dagger_frozen"):
        metric_comparison[method] = {}
        budgets = ("0",) if method.endswith("_frozen") else ("0", "1024", "5120", "10240")
        for budget in budgets:
            first = repeats[0]["curves"][method][budget]["metrics"]
            second = repeats[1]["curves"][method][budget]["metrics"]
            metric_comparison[method][budget] = {
                metric: {
                    "repeat1_mean": first[metric]["mean"],
                    "repeat2_mean": second[metric]["mean"],
                    "exact_match": first[metric]["mean"] == second[metric]["mean"],
                    "delta_repeat2_minus_repeat1": (
                        second[metric]["mean"] - first[metric]["mean"]
                    ),
                }
                for metric in ("survival_steps", "episode_return", "water_drunk",
                               "water_distance_final")
            }

    try:
        import threadpoolctl
        threadpools = threadpoolctl.threadpool_info()
    except Exception as exc:
        threadpools = {"unavailable": str(exc)}

    report = {
        "experiment": "Run416 seed101 Task2 same-runner repeated adaptation reproducibility",
        "source": {
            "reptile_multitask_artifact_id": args.source_reptile_artifact_id,
            "dagger_round3_artifact_id": args.source_dagger_artifact_id,
            "training_seed": seed,
            "dagger_initialization_seed": dagger_seed,
            "task_index": task_index,
            "reptile_checkpoint_sha256": sha256_file(reptile_checkpoint),
            "multitask_checkpoint_sha256": sha256_file(multitask_checkpoint),
            "dagger_policy_state_sha256": dagger_policy_hash,
            "dagger_zip_sha256": dagger_zip_hash,
        },
        "protocol": {
            "adaptation_budgets": list(ADAPTATION_BUDGETS),
            "adaptation_environment_count": args.meta_envs,
            "evaluation_episodes": args.eval_episodes,
            "evaluation_seeds": eval_seeds,
            "evaluation_mode": "deterministic=True",
            "repeats": 2,
            "same_process_same_runner": True,
        },
        "runtime": runtime_metadata(),
        "cpu_dispatch": {
            "torch_cpu_capability": (
                torch.backends.cpu.get_cpu_capability()
                if hasattr(torch.backends, "cpu") and hasattr(torch.backends.cpu, "get_cpu_capability")
                else "unavailable"
            ),
            "numpy_cpu_features": {
                key: bool(value)
                for key, value in sorted(
                    getattr(np._core._multiarray_umath, "__cpu_features__", {}).items()
                )
                if key.startswith(("AVX", "FMA"))
            },
            "numpy_cpu_baseline": list(
                getattr(np._core._multiarray_umath, "__cpu_baseline__", ())
            ),
            "numpy_cpu_dispatch": list(
                getattr(np._core._multiarray_umath, "__cpu_dispatch__", ())
            ),
            "ATEN_CPU_CAPABILITY": os.environ.get("ATEN_CPU_CAPABILITY"),
            "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
            "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
        "threadpools": threadpools,
        "checkpoint_comparison": checkpoint_comparison,
        "metric_comparison": metric_comparison,
        "all_adapted_policy_states_exact_match": all(
            row["exact_policy_state_match"] for row in checkpoint_comparison.values()
        ),
        "all_evaluation_metric_means_exact_match": all(
            cell["exact_match"]
            for method in metric_comparison.values()
            for budget in method.values()
            for cell in budget.values()
        ),
        "training_performed": True,
        "optimizer_steps_performed": True,
        "source_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "main_modified": False,
        "interpretation": (
            "This probe tests repeatability on one runner/CPU only. Cross-runner "
            "comparisons must be stratified by recorded CPU and threadpool runtime."
        ),
    }
    path = args.output / "same_runner_adaptation_reproducibility.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": path.name,
        "runtime": report["runtime"],
        "threadpools": threadpools,
        "all_adapted_policy_states_exact_match": report["all_adapted_policy_states_exact_match"],
        "all_evaluation_metric_means_exact_match": report["all_evaluation_metric_means_exact_match"],
        "checkpoint_comparison": checkpoint_comparison,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
