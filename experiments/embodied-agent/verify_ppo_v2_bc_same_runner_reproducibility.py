"""Verify exact same-process reproducibility of the PPO v2 BC+PPO pipeline.

Two complete BC warm-start + PPO training replications are run sequentially in
one process with identical seeds/configuration. No checkpoint is saved or promoted.
"""
from __future__ import annotations

import os
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_env] = "1"

import argparse
import json
import platform
import random
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from train_ppo_v2 import (
    META_TRAIN_TASKS,
    HELD_OUT_TASKS,
    behavior_clone_policy,
    collect_teacher_dataset,
    evaluate,
    make_ppo,
    policy_state_sha256,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--bc-episodes-per-task", type=int, default=1)
    parser.add_argument("--bc-epochs", type=int, default=8)
    parser.add_argument("--bc-batch-size", type=int, default=512)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_bc_repro"))
    args = parser.parse_args()
    if args.timesteps <= 0 or args.n_envs <= 0 or args.eval_episodes <= 0:
        raise SystemExit("timesteps, n_envs and evaluation episodes must be positive")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True

    reward_config = {
        "survival_bonus": 0.012,
        "need_relief_mode": "sum",
        "reward_clip_min": -10.0,
        "reward_clip_max": 10.0,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    replications = []

    for replication in range(2):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed + 50_000)

        train_env = DummyVecEnv([
            (lambda: EmbodiedSurvivalEnvV2(
                task_configs=META_TRAIN_TASKS, reward_config=reward_config
            ))
            for _ in range(args.n_envs)
        ])
        train_env.seed(args.seed)
        model = make_ppo(train_env, args.seed + 50_000, 0.015, None)

        teacher_obs, teacher_actions = collect_teacher_dataset(
            META_TRAIN_TASKS,
            episodes_per_task=args.bc_episodes_per_task,
            seed_offset=args.seed * 100_000 + 31,
        )
        bc_dataset_sha256 = __import__("hashlib").sha256(
            teacher_obs.tobytes() + teacher_actions.tobytes()
        ).hexdigest()
        bc_metrics = behavior_clone_policy(
            model, teacher_obs, teacher_actions,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            seed=args.seed + 700_000,
        )
        bc_state_hash = policy_state_sha256(model)
        model.learn(total_timesteps=args.timesteps)
        final_state_hash = policy_state_sha256(model)
        actual_steps = int(model.num_timesteps)
        train_env.close()

        eval_results = []
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                990000 + args.seed * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            eval_results.append({
                "task_index": task_index,
                "evaluation_seeds": eval_seeds,
                "deterministic": evaluate(
                    model, EmbodiedSurvivalEnvV2, task, eval_seeds, True, reward_config
                ),
                "stochastic": evaluate(
                    model, EmbodiedSurvivalEnvV2, task, eval_seeds, False, reward_config
                ),
            })

        replications.append({
            "replication": replication + 1,
            "actual_timesteps": actual_steps,
            "bc_dataset_sha256": bc_dataset_sha256,
            "bc_metrics": bc_metrics,
            "bc_policy_state_sha256": bc_state_hash,
            "final_policy_state_sha256": final_state_hash,
            "held_out_evaluation": eval_results,
        })
        del model, teacher_obs, teacher_actions

    first, second = replications
    report = {
        "experiment": "PPO v2 BC+PPO same-process reproducibility",
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "configuration": {
            "timesteps": args.timesteps,
            "seed": args.seed,
            "n_envs": args.n_envs,
            "bc_episodes_per_task": args.bc_episodes_per_task,
            "bc_epochs": args.bc_epochs,
            "bc_batch_size": args.bc_batch_size,
            "reward_config": reward_config,
            "ppo": {
                "learning_rate": 3e-4, "n_steps": 256, "batch_size": 64,
                "n_epochs": 5, "gamma": 0.99, "gae_lambda": 0.95,
                "clip_range": 0.2, "ent_coef": 0.015, "target_kl": None,
                "model_initialization_seed": args.seed + 50_000,
            },
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "replications": replications,
        "comparison": {
            "bc_dataset_hash_equal": first["bc_dataset_sha256"] == second["bc_dataset_sha256"],
            "bc_policy_state_hash_equal": first["bc_policy_state_sha256"] == second["bc_policy_state_sha256"],
            "final_policy_state_hash_equal": first["final_policy_state_sha256"] == second["final_policy_state_sha256"],
            "bc_cross_entropy_abs_delta": abs(
                first["bc_metrics"]["final_cross_entropy"] - second["bc_metrics"]["final_cross_entropy"]
            ),
            "held_out_stochastic_survival_abs_deltas_by_task": [
                abs(
                    first["held_out_evaluation"][i]["stochastic"]["metrics"]["survival_steps"]["mean"]
                    - second["held_out_evaluation"][i]["stochastic"]["metrics"]["survival_steps"]["mean"]
                )
                for i in range(len(HELD_OUT_TASKS))
            ],
        },
    }
    (args.output / "bc_reproducibility.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
