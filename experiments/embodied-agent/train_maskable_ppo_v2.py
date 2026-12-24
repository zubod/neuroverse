"""Train an isolated PPO v2 candidate with exact invalid-action masking.

This is a research comparison against the same Run65 v1 and standard PPO v2
checkpoints. It keeps the v2 transition/reward model and PPO hyperparameters,
while preventing illegal movement/eat/drink choices at sampling and update time.
"""
from __future__ import annotations

import os
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_env] = "1"

import argparse
import hashlib
import json
from importlib.metadata import version as package_version
import platform
import statistics
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed

from environment import EmbodiedSurvivalEnv
from environment_v2 import EmbodiedSurvivalEnvV2
from train_ppo_v2 import baseline_action_v2, behavior_clone_policy
from train_transfer import HELD_OUT_TASKS, META_TRAIN_TASKS


METRICS = (
    "survival_steps", "food_eaten", "water_drunk", "water_attempts",
    "water_distance_mean", "water_distance_final", "failed_drink_attempts",
    "failed_eat_attempts", "blocked_moves", "episode_return",
)
REPORT_METRICS = METRICS + ("final_hunger", "final_thirst", "final_energy")

STANDARD_V2_CHECKPOINT_SHA256 = {
    17694813771: {
        101: "4711d7d8428dbe5d89526a75cf9add43f209b2e47d3de7059961f6ca97fd01b8",
        202: "f2b8203f3798890f9aae2d7cad342c9e07ed14fc3d1717992c7917ca44d63611",
        303: "26f8bbf5b62031dddd552bb27d14c6a7b0a572f466739a917674eec624275683",
    },
    17697993838: {
        101: "d90a4b92278011703b68b1899460d6b0ffbea1b8c154b1948e9eabdd10c69217",
        202: "749b33ec9962c74f08987919b38018f8372f0fd7ea13c215ffc5a337e97696c3",
        303: "7c6a0cb8de149c32113f9aa7eafe3303291bec410b9db75211ac266218dd57a2",
    },
}


def policy_state_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def configure_determinism():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True


def make_maskable_ppo(env, seed, ent_coef=0.015, target_kl=None):
    return MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=float(ent_coef),
        target_kl=None if target_kl is None else float(target_kl),
        verbose=0,
        seed=seed,
        device="cpu",
    )


def evaluate(model_or_callable, env_class, task, seeds, deterministic=True,
             reward_config=None, use_masks=False):
    env = env_class(task_config=task, reward_config=reward_config)
    rows = []
    for seed in seeds:
        if not deterministic:
            torch.manual_seed(int(seed) * 100_003 + 17)
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            if callable(model_or_callable):
                action = int(model_or_callable(obs))
            elif use_masks:
                action, _ = model_or_callable.predict(
                    obs, deterministic=deterministic, action_masks=env.action_masks()
                )
                action = int(np.asarray(action).item())
            else:
                action, _ = model_or_callable.predict(obs, deterministic=deterministic)
                action = int(np.asarray(action).item())
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
        row = {key: float(info[key]) for key in METRICS}
        row["final_hunger"] = float(info["hunger"])
        row["final_thirst"] = float(info["thirst"])
        row["final_energy"] = float(info["energy"])
        row["action_counts"] = [int(x) for x in info["action_counts"]]
        row["termination_reason"] = info["termination_reason"]
        row["reward_components"] = {
            key: float(value) for key, value in info["reward_components"].items()
        }
        rows.append(row)
    env.close()
    return {
        "episodes": len(rows),
        "metrics": {
            metric: {
                "mean": statistics.fmean(row[metric] for row in rows),
                "median": statistics.median(row[metric] for row in rows),
                "population_sd": statistics.pstdev(row[metric] for row in rows),
                "min": min(row[metric] for row in rows),
                "max": max(row[metric] for row in rows),
            }
            for metric in REPORT_METRICS
        },
        "action_counts_total": [
            sum(row["action_counts"][i] for row in rows) for i in range(10)
        ],
        "termination_reasons": {
            reason: sum(row["termination_reason"] == reason for row in rows)
            for reason in sorted({row["termination_reason"] for row in rows})
        },
        "episodes_detail": rows,
    }


def locate_checkpoint(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {filename} under {root}; found {len(matches)}")
    return matches[0]


def collect_maskable_teacher_dataset(tasks, episodes_per_task, seed_offset, reward_config):
    """Collect teacher observations, legal labels and exact action masks for mask-aware BC."""
    observations, actions, action_masks = [], [], []
    for task_index, task in enumerate(tasks):
        env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=reward_config)
        for episode_index in range(episodes_per_task):
            obs, _ = env.reset(seed=int(seed_offset + task_index * episodes_per_task + episode_index))
            done = False
            while not done:
                mask = np.asarray(env.action_masks(), dtype=np.bool_)
                action = int(baseline_action_v2(obs))
                if action < 0 or action >= len(mask) or not bool(mask[action]):
                    raise RuntimeError(
                        f"teacher produced masked action {action} for task {task_index}, episode {episode_index}"
                    )
                observations.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append(action)
                action_masks.append(mask.copy())
                obs, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
        env.close()
    if not observations:
        raise RuntimeError("maskable teacher dataset is empty")
    return (
        np.stack(observations),
        np.asarray(actions, dtype=np.int64),
        np.stack(action_masks).astype(np.bool_, copy=False),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=131072)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--survival-bonus", type=float, default=0.012)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--bc-episodes-per-task", type=int, default=0)
    parser.add_argument("--bc-epochs", type=int, default=8)
    parser.add_argument("--bc-batch-size", type=int, default=512)
    parser.add_argument("--bc-only", action="store_true", help="evaluate the BC actor before any PPO updates")
    parser.add_argument("--reward-clip-min", type=float, default=-0.1)
    parser.add_argument("--reward-clip-max", type=float, default=0.1)
    parser.add_argument("--source-v2-artifact-id", type=int, default=17694813771)
    parser.add_argument("--run65-root", type=Path, default=Path("artifacts/run65"))
    parser.add_argument("--v2-root", type=Path, default=Path("artifacts/ppo_v2_survival"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_maskable"))
    args = parser.parse_args()
    configure_determinism()
    if args.timesteps < 0 or (args.timesteps == 0 and not args.bc_only) or args.eval_episodes <= 0 or len(args.train_seeds) < 3 or args.n_envs <= 0:
        raise SystemExit("valid budgets, n_envs and at least three training seeds are required")
    if args.bc_only and args.bc_episodes_per_task <= 0:
        raise SystemExit("--bc-only requires --bc-episodes-per-task > 0")
    rollout_size = 256 * args.n_envs
    if args.timesteps and args.timesteps % rollout_size:
        raise SystemExit(f"timesteps must be divisible by n_steps*n_envs={rollout_size}")

    if not np.isfinite(args.survival_bonus) or args.survival_bonus < 0:
        raise SystemExit("survival bonus must be finite and non-negative")
    if not np.isfinite(args.reward_clip_min) or not np.isfinite(args.reward_clip_max) or args.reward_clip_min >= args.reward_clip_max:
        raise SystemExit("reward clip bounds must be finite and min < max")
    if args.target_kl is not None and (not np.isfinite(args.target_kl) or args.target_kl <= 0):
        raise SystemExit("target KL must be positive when supplied")
    if args.bc_episodes_per_task < 0 or args.bc_epochs <= 0 or args.bc_batch_size <= 1:
        raise SystemExit("BC episodes must be non-negative, epochs positive and batch size > 1")
    if args.source_v2_artifact_id not in STANDARD_V2_CHECKPOINT_SHA256:
        raise SystemExit("unknown standard v2 source artifact ID")
    reward_config = {
        "survival_bonus": float(args.survival_bonus),
        "need_relief_mode": "sum",
        "reward_clip_min": float(args.reward_clip_min),
        "reward_clip_max": float(args.reward_clip_max),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    check_env(EmbodiedSurvivalEnvV2(reward_config=reward_config), warn=True)
    for task in META_TRAIN_TASKS + HELD_OUT_TASKS:
        env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=reward_config)
        env.reset(seed=1)
        if not env.action_masks().any():
            raise RuntimeError("empty action mask during task validation")
        env.close()

    results = {
        "experiment": "NEURO CORE PPO v2 invalid-action-masked candidate",
        "protocol": "same v2 observation, transition/reward dynamics, Run65 PPO hyperparameters and training budget; invalid movement/eat/drink actions masked",
        "source_run65_artifact_id": 17614452869,
        "source_standard_v2_survival_artifact_id": args.source_v2_artifact_id,
        "reward_config": reward_config,
        "timesteps_per_seed": args.timesteps,
        "n_envs": args.n_envs,
        "rollout_transitions_per_update": 256 * args.n_envs,
        "training_seeds": args.train_seeds,
        "model_initialization_seed_offset": 50_000,
        "global_rng_seed_protocol": "Python/NumPy/PyTorch/SB3 reset to seed+50000 before each environment/model construction; VecEnv reset seed remains training seed",
        "evaluation_episodes_per_task": args.eval_episodes,
        "behavior_cloning": {
            "enabled": args.bc_episodes_per_task > 0,
            "teacher": "observation-only baseline_action_v2 with action-mask legality verification",
            "episodes_per_meta_task": args.bc_episodes_per_task,
            "epochs": args.bc_epochs,
            "batch_size": args.bc_batch_size,
            "actor_only": True,
            "action_mask_aware": True,
        },
        "ppo": {
            "learning_rate": 3e-4, "n_steps": 256, "batch_size": 64,
            "n_epochs": 5, "gamma": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": args.ent_coef, "target_kl": args.target_kl,
            "network": {"pi": [64, 64], "vf": [64, 64]},
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "cpu_model_names": sorted(set(__import__("re").findall(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore"), __import__("re").MULTILINE))),
            "lscpu_json": (lambda p: json.loads(p.stdout) if p.returncode == 0 else {"error": p.stderr.strip()})(__import__("subprocess").run(["lscpu", "-J"], capture_output=True, text=True, check=False)),
            "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
            "mkldnn_deterministic": bool(torch.backends.mkldnn.deterministic),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": package_version("sb3-contrib"),
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "training_performed": not args.bc_only,
        "ppo_training_performed": not args.bc_only,
        "behavior_cloning_performed": args.bc_episodes_per_task > 0,
        "optimizer_steps_performed": args.bc_episodes_per_task > 0 or args.timesteps > 0,
        "run65_checkpoints_modified": False,
        "standard_v2_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "seed_results": [],
    }

    for seed in args.train_seeds:
        set_random_seed(int(seed) + 50_000, using_cuda=False)
        train_env = DummyVecEnv([
            (lambda: EmbodiedSurvivalEnvV2(task_configs=META_TRAIN_TASKS, reward_config=reward_config))
            for _ in range(args.n_envs)
        ])
        train_env.seed(seed)
        model = make_maskable_ppo(train_env, seed + 50_000, args.ent_coef, args.target_kl)
        bc_record = None
        if args.bc_episodes_per_task > 0:
            teacher_observations, teacher_actions, teacher_action_masks = collect_maskable_teacher_dataset(
                META_TRAIN_TASKS, args.bc_episodes_per_task,
                seed * 100_000 + 31, reward_config
            )
            dataset_sha256 = hashlib.sha256(
                teacher_observations.tobytes() + teacher_actions.tobytes() + teacher_action_masks.tobytes()
            ).hexdigest()
            initial_bc_policy_sha256 = policy_state_sha256(model)
            bc_record = behavior_clone_policy(
                model, teacher_observations, teacher_actions,
                args.bc_epochs, args.bc_batch_size, seed + 700_000,
                action_masks=teacher_action_masks,
            )
            bc_record.update({
                "dataset_sha256": dataset_sha256,
                "policy_state_sha256_before_bc": initial_bc_policy_sha256,
                "policy_state_sha256_after_bc": policy_state_sha256(model),
            })
            del teacher_observations, teacher_actions, teacher_action_masks
        if not args.bc_only:
            model.learn(total_timesteps=args.timesteps)
        policy_sha256 = policy_state_sha256(model)
        checkpoint = args.output / f"maskable_ppo_v2_seed_{seed}"
        model.save(checkpoint)
        actual_steps = int(model.num_timesteps)
        train_env.close()
        del model

        candidate = MaskablePPO.load(str(checkpoint), device="cpu")
        if int(candidate.num_timesteps) != actual_steps:
            raise RuntimeError(f"maskable checkpoint reload mismatch for seed {seed}")
        old_checkpoint = locate_checkpoint(
            args.run65_root, f"multitask_ppo_baseline_seed_{seed}.zip"
        )
        v2_checkpoint = locate_checkpoint(
            args.v2_root, f"ppo_v2_seed_{seed}.zip"
        )
        v2_sha256 = hashlib.sha256(v2_checkpoint.read_bytes()).hexdigest()
        if v2_sha256 != STANDARD_V2_CHECKPOINT_SHA256[args.source_v2_artifact_id][seed]:
            raise RuntimeError(f"standard v2 source checkpoint hash mismatch for seed {seed}")
        old_v1 = PPO.load(str(old_checkpoint), device="cpu")
        standard_v2 = PPO.load(str(v2_checkpoint), device="cpu")

        seed_record = {
            "training_seed": seed,
            "model_initialization_seed": seed + 50_000,
            "actual_timesteps": actual_steps,
            "checkpoint": checkpoint.name + ".zip",
            "checkpoint_sha256": hashlib.sha256(checkpoint.with_suffix(".zip").read_bytes()).hexdigest(),
            "policy_state_sha256": policy_sha256,
            "checkpoint_reload_verified": True,
            "behavior_cloning": bc_record,
            "run65_v1_checkpoint_sha256": hashlib.sha256(old_checkpoint.read_bytes()).hexdigest(),
            "standard_v2_checkpoint_sha256": v2_sha256,
            "held_out_task_results": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                950000 + seed * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            seed_record["held_out_task_results"].append({
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "teacher_rule": evaluate(
                    baseline_action_v2, EmbodiedSurvivalEnvV2, task, eval_seeds,
                    reward_config=reward_config
                ),
                "ppo_v1_run65": evaluate(
                    old_v1, EmbodiedSurvivalEnv, task, eval_seeds,
                    reward_config=reward_config
                ),
                "ppo_v2_standard": evaluate(
                    standard_v2, EmbodiedSurvivalEnvV2, task, eval_seeds,
                    reward_config=reward_config
                ),
                "ppo_v2_maskable_deterministic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, True,
                    reward_config, use_masks=True
                ),
                "ppo_v2_maskable_stochastic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, False,
                    reward_config, use_masks=True
                ),
            })
        results["seed_results"].append(seed_record)
        (args.output / f"maskable_seed_{seed}_results.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del candidate, old_v1, standard_v2

    (args.output / "maskable_ppo_v2_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "experiment": results["experiment"],
        "runtime": results["runtime"],
        "seed_results": [
            {
                "seed": row["training_seed"],
                "actual_timesteps": row["actual_timesteps"],
                "tasks": [
                    {
                        "task_index": task["task_index"],
                        "teacher_survival": task["teacher_rule"]["metrics"]["survival_steps"]["mean"],
                        "standard_v2_stochastic_survival": task["ppo_v2_standard"]["metrics"]["survival_steps"]["mean"],
                        "maskable_deterministic_survival": task["ppo_v2_maskable_deterministic"]["metrics"]["survival_steps"]["mean"],
                        "maskable_stochastic_survival": task["ppo_v2_maskable_stochastic"]["metrics"]["survival_steps"]["mean"],
                        "maskable_blocked_moves": task["ppo_v2_maskable_stochastic"]["metrics"]["blocked_moves"]["mean"],
                    }
                    for task in row["held_out_task_results"]
                ],
            }
            for row in results["seed_results"]
        ],
        "run65_checkpoints_modified": False,
        "standard_v2_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
