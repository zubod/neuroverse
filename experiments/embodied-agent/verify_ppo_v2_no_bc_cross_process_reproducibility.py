"""Repeat the strong no-BC PPO v2 training protocol in fresh Python processes.

The experiment distinguishes cross-runner numerical variation from RNG/process
state leakage. It compares policy tensor hashes, not ZIP archive hashes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def runner_hardware():
    cpuinfo = Path("/proc/cpuinfo")
    model_names = []
    if cpuinfo.exists():
        import re
        model_names = sorted(set(re.findall(
            r"^model name\\s*:\\s*(.+)$",
            cpuinfo.read_text(encoding="utf-8", errors="ignore"),
            re.MULTILINE,
        )))
    lscpu = subprocess.run(["lscpu", "-J"], capture_output=True, text=True, check=False)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_model_names": model_names,
        "lscpu_json": json.loads(lscpu.stdout) if lscpu.returncode == 0 else {"error": lscpu.stderr.strip()},
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=131072)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--survival-bonus", type=float, default=0.01)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--reward-clip-min", type=float, default=-10.0)
    parser.add_argument("--reward-clip-max", type=float, default=10.0)
    parser.add_argument("--run65-root", type=Path, default=Path("artifacts/run65"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/ppo_v2_no_bc_cross_process"))
    args = parser.parse_args()
    if args.timesteps <= 0 or args.eval_episodes <= 0 or args.n_envs <= 0 or len(args.train_seeds) < 3:
        raise SystemExit("positive budgets, n_envs and at least three seeds are required")

    script_dir = Path(__file__).resolve().parent
    trainer = script_dir / "train_ppo_v2_no_bc.py"
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"

    runs = []
    for replication in (1, 2):
        root = args.output_root / f"replication_{replication}"
        model_root = root / "models"
        root.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(trainer),
            "--timesteps", str(args.timesteps),
            "--eval-episodes", str(args.eval_episodes),
            "--train-seeds", *[str(x) for x in args.train_seeds],
            "--n-envs", str(args.n_envs),
            "--survival-bonus", str(args.survival_bonus),
            "--ent-coef", str(args.ent_coef),
            "--target-kl", str(args.target_kl),
            "--reward-clip-min", str(args.reward_clip_min),
            "--reward-clip-max", str(args.reward_clip_max),
            "--run65-root", str(args.run65_root),
            "--output", str(model_root),
        ]
        with (root / "trainer.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command, cwd=script_dir, env=env, stdout=log,
                stderr=subprocess.STDOUT, text=True, check=False,
            )
        record = {
            "replication": replication,
            "return_code": completed.returncode,
            "command": command,
            "summary_path": str(model_root / "ppo_v2_candidate_summary.json"),
        }
        summary_path = model_root / "ppo_v2_candidate_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            record["runtime"] = summary.get("runtime")
            record["seed_results"] = [
                {
                    "seed": row["training_seed"],
                    "policy_state_sha256": row["policy_state_sha256"],
                    "actual_timesteps": row["actual_timesteps"],
                }
                for row in summary.get("seed_results", [])
            ]
        runs.append(record)

    by_rep = [
        {row["seed"]: row["policy_state_sha256"] for row in run.get("seed_results", [])}
        for run in runs
    ]
    common_seeds = sorted(set(by_rep[0]) & set(by_rep[1])) if len(by_rep) == 2 else []
    comparisons = [
        {
            "seed": seed,
            "replication_1_hash": by_rep[0][seed],
            "replication_2_hash": by_rep[1][seed],
            "exact_policy_tensor_match": by_rep[0][seed] == by_rep[1][seed],
        }
        for seed in common_seeds
    ]
    report = {
        "experiment": "strong no-BC PPO v2 fresh-process same-runner reproducibility",
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_promoted": False,
        "run65_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "protocol": {
            "timesteps_per_seed": args.timesteps,
            "evaluation_episodes_per_task": args.eval_episodes,
            "training_seeds": args.train_seeds,
            "n_envs": args.n_envs,
            "survival_bonus": args.survival_bonus,
            "ent_coef": args.ent_coef,
            "target_kl": args.target_kl,
            "reward_clip": [args.reward_clip_min, args.reward_clip_max],
            "fresh_python_processes": 2,
        },
        "runner_hardware": runner_hardware(),
        "replications": runs,
        "comparisons": comparisons,
        "all_policy_tensors_match": bool(comparisons) and all(x["exact_policy_tensor_match"] for x in comparisons),
        "interpretation": (
            "Exact match supports deterministic fresh-process training on this runner. "
            "Mismatch despite identical runner metadata indicates remaining process/RNG or numerical nondeterminism."
        ),
    }
    output = args.output_root / "cross_process_reproducibility.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "experiment": report["experiment"],
        "all_policy_tensors_match": report["all_policy_tensors_match"],
        "comparisons": comparisons,
        "runner_hardware": report["runner_hardware"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
