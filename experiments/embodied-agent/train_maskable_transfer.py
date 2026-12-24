"""Action-masked transfer and fast-adaptation benchmark for NEURO CORE v2.

Compares a MaskablePPO initialization trained across 32 task configurations
against a fresh MaskablePPO policy on four held-out configurations. Both
adaptive policies receive identical online interaction budgets and paired
environment/evaluation seeds. The optimizer state is cleared before transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import (
    METRICS,
    configure_determinism,
    evaluate,
    make_maskable_ppo,
    policy_state_sha256,
)
from train_transfer import ADAPTATION_BUDGETS, HELD_OUT_TASKS, META_TRAIN_TASKS


REWARD_CONFIG = {
    "survival_bonus": 0.01,
    "need_relief_mode": "sum",
    "reward_clip_min": -10.0,
    "reward_clip_max": 10.0,
}
TRAIN_SEEDS = (101, 202, 303)
META_TIMESTEPS_DEFAULT = 131072
META_ENVS_DEFAULT = 4
ADAPTATION_ENTROPY = 0.005
ADAPTATION_TARGET_KL = 0.03


def make_env(task_config=None, task_configs=None, n_envs=1):
    return DummyVecEnv([
        (lambda: EmbodiedSurvivalEnvV2(
            task_config=task_config,
            task_configs=task_configs,
            reward_config=REWARD_CONFIG,
        ))
        for _ in range(n_envs)
    ])


def clear_optimizer_state(model):
    """Keep learned policy/value weights, discard all Adam moments."""
    before = len(model.policy.optimizer.state)
    model.policy.optimizer.state.clear()
    if model.policy.optimizer.state:
        raise RuntimeError("optimizer state was not cleared")
    return before


def checkpoint_sha256(path: Path) -> str:
    return hashlib.sha256(path.with_suffix(".zip").read_bytes()).hexdigest()


def train_meta_policy(seed, timesteps, n_envs, output_dir):
    set_random_seed(int(seed) + 50_000, using_cuda=False)
    env = make_env(task_configs=META_TRAIN_TASKS, n_envs=n_envs)
    env.seed(int(seed))
    model = make_maskable_ppo(
        env, int(seed) + 50_000,
        ent_coef=ADAPTATION_ENTROPY,
        target_kl=ADAPTATION_TARGET_KL,
    )
    model.learn(total_timesteps=int(timesteps))
    checkpoint = output_dir / f"maskable_meta_policy_seed_{seed}"
    model.save(checkpoint)
    actual_timesteps = int(model.num_timesteps)
    policy_hash = policy_state_sha256(model)
    env.close()
    del model

    loaded = MaskablePPO.load(str(checkpoint), device="cpu")
    if int(loaded.num_timesteps) != actual_timesteps:
        raise RuntimeError(f"meta checkpoint timestep mismatch for seed {seed}")
    if policy_state_sha256(loaded) != policy_hash:
        raise RuntimeError(f"meta checkpoint policy hash mismatch for seed {seed}")
    return checkpoint, actual_timesteps, policy_hash


def adapt_and_measure(meta_checkpoint, seed, task_index, task, eval_seeds,
                      eval_episodes, output_dir, n_envs):
    meta_env = make_env(task_config=task, n_envs=n_envs)
    scratch_env = make_env(task_config=task, n_envs=n_envs)
    adaptation_seed = int(seed) * 1000 + int(task_index) + 1
    meta_env.seed(adaptation_seed)
    scratch_env.seed(adaptation_seed)

    meta = MaskablePPO.load(str(meta_checkpoint), env=meta_env, device="cpu")
    meta_optimizer_states_cleared = clear_optimizer_state(meta)
    scratch_seed = int(seed) * 10_000 + int(task_index) + 7000
    set_random_seed(scratch_seed, using_cuda=False)
    scratch = make_maskable_ppo(
        scratch_env, scratch_seed,
        ent_coef=ADAPTATION_ENTROPY,
        target_kl=ADAPTATION_TARGET_KL,
    )

    frozen = evaluate(
        meta, EmbodiedSurvivalEnvV2, task, eval_seeds,
        deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
    )
    scratch_initial = evaluate(
        scratch, EmbodiedSurvivalEnvV2, task, eval_seeds,
        deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
    )
    curves = {
        "frozen_meta_policy": {"0": frozen},
        "meta_initialization_adapted": {"0": frozen},
        "random_initialization_scratch": {"0": scratch_initial},
    }

    previous_budget = 0
    for budget in ADAPTATION_BUDGETS[1:]:
        increment = int(budget - previous_budget)
        paired_update_seed = (
            int(seed) * 1_000_000 + int(task_index) * 10_000 + int(budget)
        )
        set_random_seed(paired_update_seed, using_cuda=False)
        meta.learn(total_timesteps=increment, reset_num_timesteps=False)
        set_random_seed(paired_update_seed, using_cuda=False)
        scratch.learn(total_timesteps=increment, reset_num_timesteps=False)

        curves["meta_initialization_adapted"][str(budget)] = evaluate(
            meta, EmbodiedSurvivalEnvV2, task, eval_seeds,
            deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
        )
        curves["random_initialization_scratch"][str(budget)] = evaluate(
            scratch, EmbodiedSurvivalEnvV2, task, eval_seeds,
            deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
        )
        previous_budget = budget

    meta_path = output_dir / f"adapted_maskable_meta_seed_{seed}_task_{task_index}"
    scratch_path = output_dir / f"adapted_maskable_scratch_seed_{seed}_task_{task_index}"
    meta.save(meta_path)
    scratch.save(scratch_path)
    meta_steps = int(meta.num_timesteps)
    scratch_steps = int(scratch.num_timesteps)
    meta_hash = policy_state_sha256(meta)
    scratch_hash = policy_state_sha256(scratch)
    del meta, scratch
    meta_reloaded = MaskablePPO.load(str(meta_path), device="cpu")
    scratch_reloaded = MaskablePPO.load(str(scratch_path), device="cpu")
    if int(meta_reloaded.num_timesteps) != meta_steps or policy_state_sha256(meta_reloaded) != meta_hash:
        raise RuntimeError(f"adapted meta checkpoint reload mismatch for seed {seed}, task {task_index}")
    if int(scratch_reloaded.num_timesteps) != scratch_steps or policy_state_sha256(scratch_reloaded) != scratch_hash:
        raise RuntimeError(f"adapted scratch checkpoint reload mismatch for seed {seed}, task {task_index}")
    result = {
        "task_index": int(task_index),
        "task_config": task,
        "evaluation_seeds": [int(x) for x in eval_seeds],
        "adaptation_environment_seed": adaptation_seed,
        "scratch_initialization_seed": scratch_seed,
        "meta_optimizer_state_entries_cleared": meta_optimizer_states_cleared,
        "meta_actual_timesteps_including_meta_pretraining": meta_steps,
        "scratch_actual_timesteps": scratch_steps,
        "meta_checkpoint_reload_verified": True,
        "scratch_checkpoint_reload_verified": True,
        "meta_policy_hash_after_adaptation": meta_hash,
        "scratch_policy_hash_after_adaptation": scratch_hash,
        "curves": curves,
    }
    del meta_reloaded, scratch_reloaded
    meta_env.close()
    scratch_env.close()
    return result


def aggregate(seed_results):
    methods = (
        "frozen_meta_policy",
        "meta_initialization_adapted",
        "random_initialization_scratch",
    )
    metrics = ("survival_steps", "episode_return", "water_drunk", "water_distance_final")
    result = {}
    for budget in ADAPTATION_BUDGETS:
        key = str(budget)
        result[key] = {}
        for method in methods:
            result[key][method] = {}
            for metric in metrics:
                curve_key = "0" if method == "frozen_meta_policy" else key
                values = [
                    task["curves"][method][curve_key]["metrics"][metric]["mean"]
                    for seed in seed_results
                    for task in seed["held_out_task_results"]
                ]
                result[key][method][metric] = {
                    "mean_across_seed_task_groups": statistics.fmean(values),
                    "population_sd_across_seed_task_groups": statistics.pstdev(values),
                    "group_count": len(values),
                }
        if budget > 0:
            result[key]["paired_deltas"] = {}
            for comparator in ("random_initialization_scratch", "frozen_meta_policy"):
                result[key]["paired_deltas"][f"meta_minus_{comparator}"] = {}
                for metric in metrics:
                    deltas = []
                    for seed in seed_results:
                        for task in seed["held_out_task_results"]:
                            meta_value = task["curves"]["meta_initialization_adapted"][key]["metrics"][metric]["mean"]
                            base_key = "0" if comparator == "frozen_meta_policy" else key
                            base_value = task["curves"][comparator][base_key]["metrics"][metric]["mean"]
                            deltas.append(meta_value - base_value)
                    result[key]["paired_deltas"][f"meta_minus_{comparator}"][metric] = {
                        "mean": statistics.fmean(deltas),
                        "population_sd": statistics.pstdev(deltas),
                        "positive_group_count": sum(value > 0 for value in deltas),
                        "group_count": len(deltas),
                    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-timesteps", type=int, default=META_TIMESTEPS_DEFAULT)
    parser.add_argument("--meta-envs", type=int, default=META_ENVS_DEFAULT)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_transfer"))
    args = parser.parse_args()
    configure_determinism()
    if args.meta_timesteps <= 0 or args.meta_envs <= 0 or args.eval_episodes <= 0:
        raise SystemExit("meta timesteps, env count and evaluation episodes must be positive")
    if len(args.train_seeds) < 3 or len(set(args.train_seeds)) != len(args.train_seeds):
        raise SystemExit("at least three unique independent training seeds are required")
    if args.meta_timesteps % (256 * args.meta_envs):
        raise SystemExit("meta timesteps must be divisible by 256 * meta env count")
    if args.meta_envs != 4:
        raise SystemExit("the paired transfer protocol currently fixes both meta and adaptation to 4 envs")
    for budget in ADAPTATION_BUDGETS:
        if budget % (256 * args.meta_envs):
            raise SystemExit("all adaptation budgets must be divisible by 256 * the shared env count")

    train_signatures = {json.dumps(task, sort_keys=True) for task in META_TRAIN_TASKS}
    held_out_signatures = {json.dumps(task, sort_keys=True) for task in HELD_OUT_TASKS}
    if len(META_TRAIN_TASKS) != 32 or len(HELD_OUT_TASKS) != 4:
        raise RuntimeError("unexpected meta/held-out task distribution size")
    if train_signatures & held_out_signatures:
        raise RuntimeError("held-out task leakage detected")

    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "NEURO CORE v2 action-masked transfer and fast-adaptation benchmark",
        "policy_type": "SB3-Contrib MaskablePPO",
        "observation_environment": "EmbodiedSurvivalEnvV2 (25 relational/affordance features)",
        "action_masks_enabled_during_training_and_evaluation": True,
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "meta_timesteps_per_seed": int(args.meta_timesteps),
        "meta_parallel_environments": int(args.meta_envs),
        "evaluation_episodes_per_task_checkpoint": int(args.eval_episodes),
        "adaptation_budgets_environment_steps": list(ADAPTATION_BUDGETS),
        "training_seeds": [int(x) for x in args.train_seeds],
        "reward_config": REWARD_CONFIG,
        "ppo_config": {
            "learning_rate": 3e-4, "n_steps": 256, "batch_size": 64,
            "n_epochs": 5, "gamma": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": ADAPTATION_ENTROPY,
            "target_kl": ADAPTATION_TARGET_KL, "network": {"pi": [64, 64], "vf": [64, 64]},
        },
        "paired_protocol": {
            "meta_and_scratch_adaptation_use_same_environment_seed": True,
            "meta_and_scratch_use_same_evaluation_seeds": True,
            "paired_optimizer_rng_seed_reset_each_budget": True,
            "meta_optimizer_state_reset_before_adaptation": True,
            "meta_policy_and_scratch_receive_equal_interaction_budgets": True,
        },
        "training_performed": True,
        "optimizer_steps_performed": True,
        "run65_checkpoints_modified": False,
        "existing_maskable_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "seed_results": [],
    }

    for seed in args.train_seeds:
        checkpoint, actual_steps, meta_hash = train_meta_policy(
            int(seed), args.meta_timesteps, args.meta_envs, args.output
        )
        seed_record = {
            "training_seed": int(seed),
            "meta_checkpoint": checkpoint.name + ".zip",
            "meta_checkpoint_sha256": checkpoint_sha256(checkpoint),
            "meta_policy_state_sha256": meta_hash,
            "actual_meta_timesteps": actual_steps,
            "held_out_task_results": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                1_200_000 + int(seed) * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            seed_record["held_out_task_results"].append(adapt_and_measure(
                checkpoint, int(seed), task_index, task, eval_seeds,
                args.eval_episodes, args.output, args.meta_envs,
            ))
        results["seed_results"].append(seed_record)
        (args.output / f"maskable_transfer_seed_{seed}.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    results["aggregate_across_seeds_and_held_out_tasks"] = aggregate(results["seed_results"])
    (args.output / "maskable_transfer_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compact = {
        budget: {
            "meta_survival": row["meta_initialization_adapted"]["survival_steps"]["mean_across_seed_task_groups"],
            "scratch_survival": row["random_initialization_scratch"]["survival_steps"]["mean_across_seed_task_groups"],
            "meta_minus_scratch_survival": row.get("paired_deltas", {}).get("meta_minus_random_initialization_scratch", {}).get("survival_steps", {}).get("mean"),
            "meta_minus_frozen_survival": row.get("paired_deltas", {}).get("meta_minus_frozen_meta_policy", {}).get("survival_steps", {}).get("mean"),
        }
        for budget, row in results["aggregate_across_seeds_and_held_out_tasks"].items()
    }
    print(json.dumps({
        "experiment": results["experiment"],
        "training_seeds": args.train_seeds,
        "meta_timesteps_per_seed": args.meta_timesteps,
        "aggregate": compact,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
