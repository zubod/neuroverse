"""Train and evaluate the isolated relational-observation PPO v2 candidate.

The original v1 environment and Run-65 checkpoints remain unchanged. V2 uses
identical transition/reward rules and PPO hyperparameters, but replaces absolute
x/y features with exact action-affordance features and an edible-plant target.
"""
from __future__ import annotations

import os
# Pin CPU math libraries to one thread before importing NumPy/PyTorch.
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
from train_transfer import HELD_OUT_TASKS, META_TRAIN_TASKS
from environment import MOVE_VECTORS, WORLD_SIZE


METRICS = (
    "survival_steps", "food_eaten", "water_drunk", "water_attempts",
    "water_distance_mean", "water_distance_final", "failed_drink_attempts",
    "failed_eat_attempts", "blocked_moves", "episode_return",
)
REPORT_METRICS = METRICS + ("final_hunger", "final_thirst", "final_energy")


def configure_determinism():
    """Reduce CPU scheduling/BLAS nondeterminism for reproducible PPO runs."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True


def policy_state_sha256(model):
    """Hash policy tensors independent of archive metadata and ZIP timestamps."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def make_ppo(env, seed, ent_coef=0.015, target_kl=None):
    return PPO(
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


def baseline_action_v2(obs):
    hunger = (float(obs[0]) + 1.0) * 50.0
    thirst = (float(obs[1]) + 1.0) * 50.0
    can_eat = obs[15] > 0.0
    can_drink = obs[16] > 0.0
    legal = np.asarray(obs[17:25]) > 0.0
    if thirst >= hunger and can_drink:
        return 9
    if hunger > thirst and can_eat:
        return 8

    if thirst >= hunger:
        dx, dy = float(obs[9]) * 31.0, float(obs[10]) * 31.0
    elif hunger > 34.0:
        dx, dy = float(obs[4]) * 31.0, float(obs[5]) * 31.0
    else:
        for preferred in (6, 7, 4, 2, 1, 5, 3, 0):
            if legal[preferred]:
                return preferred
        return 6

    candidates = []
    for action, (mx, my) in enumerate(MOVE_VECTORS):
        if not legal[action]:
            continue
        remaining = abs(dx - int(mx)) + abs(dy - int(my))
        candidates.append((remaining, action))
    return min(candidates)[1] if candidates else 6


def collect_teacher_dataset(tasks, episodes_per_task, seed_offset):
    """Collect state/action demonstrations from the observation-only survival rule."""
    observations, actions = [], []
    for task_index, task in enumerate(tasks):
        env = EmbodiedSurvivalEnvV2(task_config=task)
        for episode_index in range(episodes_per_task):
            obs, _ = env.reset(seed=int(seed_offset + task_index * episodes_per_task + episode_index))
            done = False
            while not done:
                action = baseline_action_v2(obs)
                observations.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append(int(action))
                obs, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
        env.close()
    if not observations:
        raise RuntimeError("teacher dataset is empty")
    return np.stack(observations), np.asarray(actions, dtype=np.int64)


def behavior_clone_policy(model, observations, actions, epochs, batch_size, seed, action_masks=None):
    """Warm-start only the actor; optionally train/evaluate under each sample's legal-action mask."""
    if len(observations) != len(actions) or len(actions) < 2:
        raise ValueError("teacher observations/actions must be aligned and contain at least two rows")
    if epochs <= 0 or batch_size <= 1:
        raise ValueError("BC epochs must be positive and batch size must exceed one")
    actor_parameters = list(model.policy.mlp_extractor.policy_net.parameters())
    actor_parameters += list(model.policy.action_net.parameters())
    if not actor_parameters:
        raise RuntimeError("could not locate PPO actor parameters")
    obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=model.device)
    action_tensor = torch.as_tensor(actions, dtype=torch.long, device=model.device)
    mask_tensor = None
    if action_masks is not None:
        mask_array = np.asarray(action_masks, dtype=np.bool_)
        if mask_array.ndim != 2 or mask_array.shape[0] != len(actions):
            raise ValueError("action_masks must be a 2D array aligned with teacher actions")
        if not bool(mask_array.any(axis=1).all()):
            raise ValueError("every teacher sample must allow at least one action")
        if not bool(mask_array[np.arange(len(actions)), np.asarray(actions, dtype=np.int64)].all()):
            raise ValueError("teacher dataset contains an action forbidden by its stored mask")
        mask_tensor = torch.as_tensor(mask_array, dtype=torch.bool, device=model.device)

    def actor_logits(indices=None):
        selected_obs = obs_tensor if indices is None else obs_tensor[indices]
        selected_masks = mask_tensor if indices is None or mask_tensor is None else mask_tensor[indices]
        if selected_masks is None:
            distribution = model.policy.get_distribution(selected_obs)
        else:
            distribution = model.policy.get_distribution(selected_obs, action_masks=selected_masks)
        return distribution.distribution.logits

    optimizer = torch.optim.Adam(actor_parameters, lr=1e-3)
    generator = np.random.default_rng(int(seed))
    with torch.no_grad():
        initial_logits = actor_logits()
        initial_loss = float(torch.nn.functional.cross_entropy(initial_logits, action_tensor).item())

    model.policy.set_training_mode(True)
    for _ in range(int(epochs)):
        order = generator.permutation(len(actions))
        for start in range(0, len(order), int(batch_size)):
            indices = torch.as_tensor(order[start:start + int(batch_size)], dtype=torch.long, device=model.device)
            logits = actor_logits(indices)
            labels = action_tensor[indices]
            loss = torch.nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_parameters, 1.0)
            optimizer.step()
    model.policy.set_training_mode(False)
    with torch.no_grad():
        final_logits = actor_logits()
        final_predictions = final_logits.argmax(dim=1)
        final_loss = float(torch.nn.functional.cross_entropy(final_logits, action_tensor).item())
        final_accuracy = float((final_predictions == action_tensor).float().mean().item())
        action_counts = torch.bincount(action_tensor, minlength=10)
        confusion = torch.zeros((10, 10), dtype=torch.int64, device=model.device)
        for label in range(10):
            selected = action_tensor == label
            if bool(selected.any()):
                confusion[label] = torch.bincount(final_predictions[selected], minlength=10)
        per_action_accuracy = {}
        for label in range(10):
            count = int(action_counts[label].item())
            per_action_accuracy[str(label)] = (
                float((final_predictions[action_tensor == label] == label).float().mean().item())
                if count else None
            )
    return {
        "samples": int(len(actions)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "action_mask_aware": mask_tensor is not None,
        "initial_cross_entropy": initial_loss,
        "final_cross_entropy": float(final_loss),
        "final_teacher_action_accuracy": float(final_accuracy),
        "teacher_action_counts": action_counts.cpu().tolist(),
        "per_action_teacher_accuracy": per_action_accuracy,
        "teacher_confusion_matrix": confusion.cpu().tolist(),
    }


def evaluate(model_or_callable, env_class, task, seeds, deterministic=True, reward_config=None):
    env = env_class(task_config=task, reward_config=reward_config)
    rows = []
    for seed in seeds:
        if not deterministic:
            # Pair stochastic action sampling across policies on the same eval seed.
            torch.manual_seed(int(seed) * 100_003 + 17)
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            if callable(model_or_callable):
                action = int(model_or_callable(obs))
            else:
                predicted, _ = model_or_callable.predict(obs, deterministic=deterministic)
                action = int(np.asarray(predicted).item())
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=131072)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--survival-bonus", type=float, default=0.002)
    parser.add_argument("--need-relief-mode", choices=("sum", "max", "potential_sum", "potential_max"), default="sum")
    parser.add_argument("--potential-discount", type=float, default=0.99)
    parser.add_argument("--reward-clip-min", type=float, default=-0.1)
    parser.add_argument("--reward-clip-max", type=float, default=0.1)
    parser.add_argument("--bc-episodes-per-task", type=int, default=1)
    parser.add_argument("--bc-epochs", type=int, default=8)
    parser.add_argument("--bc-batch-size", type=int, default=512)
    parser.add_argument("--run65-root", type=Path, default=Path("artifacts/run65"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_candidate"))
    args = parser.parse_args()
    configure_determinism()
    if args.timesteps <= 0 or args.eval_episodes <= 0 or len(args.train_seeds) < 3 or args.n_envs <= 0:
        raise SystemExit("positive budgets, n_envs and at least three training seeds are required")
    if args.bc_episodes_per_task <= 0 or args.bc_epochs <= 0 or args.bc_batch_size <= 1:
        raise SystemExit("BC episodes/epochs must be positive and BC batch size must exceed one")
    rollout_size = 256 * args.n_envs
    if args.timesteps % rollout_size:
        raise SystemExit(f"timesteps must be divisible by n_steps*n_envs={rollout_size}")
    if args.survival_bonus < 0:
        raise SystemExit("survival-bonus must be non-negative")
    if not np.isfinite(args.reward_clip_min) or not np.isfinite(args.reward_clip_max) or args.reward_clip_min >= args.reward_clip_max:
        raise SystemExit("reward clip bounds must be finite and min < max")
    if not np.isfinite(args.potential_discount) or not 0.0 < args.potential_discount <= 1.0:
        raise SystemExit("potential discount must be finite and in (0, 1]")
    reward_config = {
        "survival_bonus": float(args.survival_bonus),
        "need_relief_mode": args.need_relief_mode,
        "potential_discount": float(args.potential_discount),
        "reward_clip_min": float(args.reward_clip_min),
        "reward_clip_max": float(args.reward_clip_max),
    }
    args.output.mkdir(parents=True, exist_ok=True)

    check_env(EmbodiedSurvivalEnvV2(reward_config=reward_config), warn=True)
    for task in META_TRAIN_TASKS + HELD_OUT_TASKS:
        probe = EmbodiedSurvivalEnvV2(task_config=task, reward_config=reward_config)
        probe.reset(seed=1)
        probe.close()

    results = {
        "experiment": "NEURO CORE PPO v2 relational observation candidate",
        "source_run65_checkpoint_artifact_id": 17614452869,
        "protocol": "same world transitions and PPO hyperparameters as Run65; 25 relational/affordance observations instead of 17 features including absolute x/y; reward coefficients are explicit and configurable",
        "reward_config": reward_config,
        "timesteps_per_seed": args.timesteps,
        "n_envs": args.n_envs,
        "rollout_transitions_per_update": 256 * args.n_envs,
        "entropy_coefficient": args.ent_coef,
        "target_kl": args.target_kl,
        "training_seeds": args.train_seeds,
        "model_initialization_seed_offset": 50_000,
        "global_rng_seed_protocol": "Python/NumPy/PyTorch/SB3 reset to seed+50000 before each environment/model construction; VecEnv reset seed remains training seed",
        "evaluation_episodes_per_task": args.eval_episodes,
        "behavior_cloning": {
            "enabled": True,
            "teacher": "observation-only baseline_action_v2",
            "training_tasks_only": True,
            "episodes_per_meta_task": args.bc_episodes_per_task,
            "epochs": args.bc_epochs,
            "batch_size": args.bc_batch_size,
            "actor_only": True,
            "critic_pretraining": False,
        },
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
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
            "cpu_model_names": sorted(set(__import__("re").findall(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore"), __import__("re").MULTILINE))),
            "lscpu_json": (lambda p: json.loads(p.stdout) if p.returncode == 0 else {"error": p.stderr.strip()})(__import__("subprocess").run(["lscpu", "-J"], capture_output=True, text=True, check=False)),
            "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
            "mkldnn_deterministic": bool(torch.backends.mkldnn.deterministic),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cpu_math_thread_env": {key: os.environ.get(key) for key in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
            )},
        },
        "training_performed": True,
        "optimizer_steps_performed": True,
        "run65_checkpoints_modified": False,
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
        # Match the Run65 multi-task PPO baseline's model seed convention.
        model = make_ppo(train_env, seed + 50_000, args.ent_coef, args.target_kl)
        teacher_obs, teacher_actions = collect_teacher_dataset(
            META_TRAIN_TASKS,
            episodes_per_task=args.bc_episodes_per_task,
            seed_offset=seed * 100_000 + 31,
        )
        teacher_dataset_sha256 = hashlib.sha256(
            teacher_obs.tobytes() + teacher_actions.tobytes()
        ).hexdigest()
        bc_metrics = behavior_clone_policy(
            model, teacher_obs, teacher_actions,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            seed=seed + 700_000,
        )
        bc_state_sha256 = policy_state_sha256(model)
        bc_checkpoint = args.output / f"ppo_v2_bc_seed_{seed}"
        model.save(bc_checkpoint)
        model.learn(total_timesteps=args.timesteps)
        ppo_state_sha256 = policy_state_sha256(model)
        checkpoint = args.output / f"ppo_v2_seed_{seed}"
        model.save(checkpoint)
        actual_steps = int(model.num_timesteps)
        train_env.close()
        del model
        del teacher_obs, teacher_actions

        candidate = PPO.load(str(checkpoint), device="cpu")
        bc_candidate = PPO.load(str(bc_checkpoint), device="cpu")
        if int(candidate.num_timesteps) != actual_steps:
            raise RuntimeError(f"v2 checkpoint reload mismatch for seed {seed}")
        old_checkpoint = locate_checkpoint(
            args.run65_root, f"multitask_ppo_baseline_seed_{seed}.zip"
        )
        old_v1 = PPO.load(str(old_checkpoint), device="cpu")

        seed_record = {
            "training_seed": seed,
            "model_initialization_seed": seed + 50_000,
            "actual_timesteps": actual_steps,
            "behavior_cloning": {
                **bc_metrics,
                "dataset_sha256": teacher_dataset_sha256,
                "meta_training_task_count": len(META_TRAIN_TASKS),
                "episodes_per_task": args.bc_episodes_per_task,
            },
            "bc_checkpoint": bc_checkpoint.name + ".zip",
            "bc_checkpoint_sha256": hashlib.sha256(bc_checkpoint.with_suffix(".zip").read_bytes()).hexdigest(),
            "bc_policy_state_sha256": bc_state_sha256,
            "checkpoint": checkpoint.name + ".zip",
            "checkpoint_sha256": hashlib.sha256(checkpoint.with_suffix(".zip").read_bytes()).hexdigest(),
            "policy_state_sha256": ppo_state_sha256,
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
            row = {
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "baseline_v2": evaluate(
                    baseline_action_v2, EmbodiedSurvivalEnvV2, task, eval_seeds,
                    reward_config=reward_config
                ),
                "ppo_v1_run65_deterministic": evaluate(
                    old_v1, EmbodiedSurvivalEnv, task, eval_seeds, True, reward_config
                ),
                "ppo_v2_bc_deterministic": evaluate(
                    bc_candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, True, reward_config
                ),
                "ppo_v2_bc_stochastic": evaluate(
                    bc_candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, False, reward_config
                ),
                "ppo_v2_deterministic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, True, reward_config
                ),
                "ppo_v2_stochastic": evaluate(
                    candidate, EmbodiedSurvivalEnvV2, task, eval_seeds, False, reward_config
                ),
            }
            seed_record["held_out_task_results"].append(row)

        results["seed_results"].append(seed_record)
        (args.output / f"seed_{seed}_results.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del candidate, bc_candidate, old_v1

    (args.output / "ppo_v2_candidate_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "experiment": results["experiment"],
        "runtime": results["runtime"],
        "seed_results": [
            {
                "seed": row["training_seed"],
                "actual_timesteps": row["actual_timesteps"],
                "checkpoint_reload_verified": row["checkpoint_reload_verified"],
                "tasks": [
                    {
                        "task_index": task["task_index"],
                        "v1_survival": task["ppo_v1_run65_deterministic"]["metrics"]["survival_steps"]["mean"],
                        "v2_survival": task["ppo_v2_deterministic"]["metrics"]["survival_steps"]["mean"],
                        "v2_water": task["ppo_v2_deterministic"]["metrics"]["water_drunk"]["mean"],
                        "v2_food": task["ppo_v2_deterministic"]["metrics"]["food_eaten"]["mean"],
                        "v2_stochastic_survival": task["ppo_v2_stochastic"]["metrics"]["survival_steps"]["mean"],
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
