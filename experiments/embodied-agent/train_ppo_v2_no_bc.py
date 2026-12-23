"""Train an isolated PPO v2 policy without teacher behavior cloning.

This reproduces the strong unclipped reward candidate as an independent run,
with tensor hashes and runner metadata. It is intentionally separate from the
BC-enabled trainer so the no-BC baseline remains directly comparable.
"""
from __future__ import annotations

import os
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_env] = "1"

import argparse
import hashlib
import json
import platform
import statistics
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed

from environment import EmbodiedSurvivalEnv
from environment_v2 import EmbodiedSurvivalEnvV2
from train_ppo_v2 import (
    HELD_OUT_TASKS, META_TRAIN_TASKS, baseline_action_v2,
    configure_determinism, evaluate, make_ppo, policy_state_sha256,
)


def locate_checkpoint(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {filename} under {root}; found {len(matches)}")
    return matches[0]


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
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_strong_replica"))
    args = parser.parse_args()
    configure_determinism()
    if args.timesteps <= 0 or args.eval_episodes <= 0 or len(args.train_seeds) < 3 or args.n_envs <= 0:
        raise SystemExit("positive budgets, n_envs and at least three training seeds are required")
    rollout_size = 256 * args.n_envs
    if args.timesteps % rollout_size:
        raise SystemExit(f"timesteps must be divisible by n_steps*n_envs={rollout_size}")
    if not np.isfinite(args.survival_bonus) or args.survival_bonus < 0:
        raise SystemExit("survival bonus must be finite and non-negative")
    if not np.isfinite(args.ent_coef) or args.ent_coef < 0:
        raise SystemExit("entropy coefficient must be finite and non-negative")
    if args.target_kl is not None and (not np.isfinite(args.target_kl) or args.target_kl <= 0):
        raise SystemExit("target KL must be positive when supplied")
    if not np.isfinite(args.reward_clip_min) or not np.isfinite(args.reward_clip_max) or args.reward_clip_min >= args.reward_clip_max:
        raise SystemExit("reward clip bounds must be finite and min < max")

    reward_config = {
        "survival_bonus": float(args.survival_bonus),
        "need_relief_mode": "sum",
        "potential_discount": 0.99,
        "reward_clip_min": float(args.reward_clip_min),
        "reward_clip_max": float(args.reward_clip_max),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    check_env(EmbodiedSurvivalEnvV2(reward_config=reward_config), warn=True)

    results = {
        "experiment": "NEURO CORE PPO v2 strong unclipped reward independent replication (no BC)",
        "protocol": "same strong Run51414445977 PPO configuration, no behavior cloning",
        "source_run65_artifact_id": 17614452869,
        "timesteps_per_seed": args.timesteps,
        "n_envs": args.n_envs,
        "rollout_transitions_per_update": 256 * args.n_envs,
        "training_seeds": args.train_seeds,
        "model_initialization_seed_offset": 50_000,
        "global_rng_seed_protocol": "Python/NumPy/PyTorch/SB3 reset to seed+50000 before each environment/model construction; VecEnv reset seed remains training seed",
        "evaluation_episodes_per_task": args.eval_episodes,
        "reward_config": reward_config,
        "behavior_cloning": {"enabled": False},
        "ppo": {
            "learning_rate": 3e-4, "n_steps": 256, "batch_size": 64,
            "n_epochs": 5, "gamma": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": args.ent_coef,
            "target_kl": args.target_kl,
            "network": {"pi": [64, 64], "vf": [64, 64]},
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "cpu_model_names": sorted(set(__import__("re").findall(r"^model name\\s*:\\s*(.+)$", Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore"), __import__("re").MULTILINE))),
            "lscpu_json": (lambda p: json.loads(p.stdout) if p.returncode == 0 else {"error": p.stderr.strip()})(__import__("subprocess").run(["lscpu", "-J"], capture_output=True, text=True, check=False)),
            "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "training_performed": True,
        "optimizer_steps_performed": True,
        "run65_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "seed_results": [],
    }

    for seed in args.train_seeds:
        # Reset every process-global RNG before constructing the vector environment.
        # SB3 also seeds during PPO construction; doing this earlier closes any
        # accidental RNG consumption during environment/model setup.
        set_random_seed(int(seed) + 50_000, using_cuda=False)
        train_env = DummyVecEnv([
            (lambda: EmbodiedSurvivalEnvV2(
                task_configs=META_TRAIN_TASKS, reward_config=reward_config
            ))
            for _ in range(args.n_envs)
        ])
        train_env.seed(seed)
        model = make_ppo(train_env, seed + 50_000, args.ent_coef, args.target_kl)
        model.learn(total_timesteps=args.timesteps)
        state_hash = policy_state_sha256(model)
        checkpoint = args.output / f"ppo_v2_seed_{seed}"
        model.save(checkpoint)
        actual_steps = int(model.num_timesteps)
        train_env.close()
        del model

        candidate = PPO.load(str(checkpoint), device="cpu")
        if int(candidate.num_timesteps) != actual_steps:
            raise RuntimeError(f"checkpoint reload mismatch for seed {seed}")
        old_checkpoint = locate_checkpoint(
            args.run65_root, f"multitask_ppo_baseline_seed_{seed}.zip"
        )
        old_v1 = PPO.load(str(old_checkpoint), device="cpu")
        seed_record = {
            "training_seed": seed,
            "model_initialization_seed": seed + 50_000,
            "actual_timesteps": actual_steps,
            "checkpoint": checkpoint.name + ".zip",
            "checkpoint_sha256": hashlib.sha256(checkpoint.with_suffix(".zip").read_bytes()).hexdigest(),
            "policy_state_sha256": state_hash,
            "checkpoint_reload_verified": True,
            "run65_v1_checkpoint": old_checkpoint.name,
            "run65_v1_checkpoint_sha256": hashlib.sha256(old_checkpoint.read_bytes()).hexdigest(),
            "held_out_task_results": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                900000 + seed * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            seed_record["held_out_task_results"].append({
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "baseline_v2": evaluate(
                    baseline_action_v2, EmbodiedSurvivalEnvV2, task, eval_seeds,
                    reward_config=reward_config
                ),
                "ppo_v1_run65_deterministic": evaluate(
                    old_v1, EmbodiedSurvivalEnv, task, eval_seeds, True,
                    reward_config=reward_config
                ),
                "ppo_v2_deterministic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, True,
                    reward_config=reward_config
                ),
                "ppo_v2_stochastic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, False,
                    reward_config=reward_config
                ),
            })
        results["seed_results"].append(seed_record)
        (args.output / f"seed_{seed}_results.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del candidate, old_v1

    (args.output / "ppo_v2_candidate_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "experiment": results["experiment"],
        "runtime": results["runtime"],
        "seed_results": [
            {
                "seed": row["training_seed"],
                "policy_state_sha256": row["policy_state_sha256"],
                "tasks": [
                    {
                        "task_index": task["task_index"],
                        "teacher_survival": task["baseline_v2"]["metrics"]["survival_steps"]["mean"],
                        "ppo_v2_deterministic_survival": task["ppo_v2_deterministic"]["metrics"]["survival_steps"]["mean"],
                        "ppo_v2_stochastic_survival": task["ppo_v2_stochastic"]["metrics"]["survival_steps"]["mean"],
                    }
                    for task in row["held_out_task_results"]
                ],
            }
            for row in results["seed_results"]
        ],
        "run65_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
