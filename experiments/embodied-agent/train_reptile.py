"""Reptile outer-loop around task-specific PPO inner updates.

This is a genuine first-order meta-learning experiment: every task learner starts
from the same current initialization, performs PPO updates on one task, and the
outer loop moves the shared initialization toward the mean adapted parameters.
It is intentionally isolated from the browser simulation.
"""
import argparse
import copy
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_transfer import (
    ADAPTATION_BUDGETS,
    HELD_OUT_TASKS,
    META_TRAIN_TASKS,
    METRICS,
    evaluate,
    make_env,
    make_ppo,
)


def clone_policy_state(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.policy.named_parameters()
    }


def apply_policy_state(model, state):
    current = dict(model.policy.named_parameters())
    if current.keys() != state.keys():
        raise ValueError("policy parameter names do not match")
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))


def reptile_outer_update(meta_state, adapted_states, meta_step_size):
    """Apply theta <- theta + eps * mean_i(phi_i - theta)."""
    if not adapted_states:
        raise ValueError("at least one task-adapted state is required")
    if not 0.0 < meta_step_size <= 1.0:
        raise ValueError("meta_step_size must be in (0, 1]")
    names = set(meta_state)
    if any(set(state) != names for state in adapted_states):
        raise ValueError("all adapted policies must have identical parameter names")
    updated = {}
    for name, initial in meta_state.items():
        deltas = [state[name].to(initial.device, initial.dtype) - initial for state in adapted_states]
        mean_delta = torch.stack(deltas, dim=0).mean(dim=0)
        updated[name] = initial + meta_step_size * mean_delta
    return updated


def train_reptile_policy(seed, outer_iterations, tasks_per_iteration,
                         inner_steps, meta_step_size, output_dir):
    """Train a Reptile initialization using PPO as each task's inner learner."""
    rng = random.Random(seed)
    bootstrap_env = make_env(task_config=META_TRAIN_TASKS[0])
    meta_model = make_ppo(bootstrap_env, seed)
    meta_state = clone_policy_state(meta_model)
    bootstrap_env.close()
    del meta_model

    history = []
    total_interactions = 0
    for outer_index in range(outer_iterations):
        selected = rng.sample(range(len(META_TRAIN_TASKS)), tasks_per_iteration)
        adapted_states = []
        task_steps = []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            env = make_env(task_config=task)
            task_seed = seed * 1_000_000 + outer_index * 1000 + task_index
            env.seed(task_seed)
            learner = make_ppo(env, task_seed)
            apply_policy_state(learner, meta_state)
            learner.learn(total_timesteps=inner_steps)
            adapted_states.append(clone_policy_state(learner))
            actual = int(learner.num_timesteps)
            task_steps.append(actual)
            total_interactions += actual
            env.close()
            del learner
        meta_state = reptile_outer_update(meta_state, adapted_states, meta_step_size)
        history.append({
            "outer_iteration": outer_index + 1,
            "task_indices": selected,
            "task_inner_steps": task_steps,
            "meta_step_size": meta_step_size,
            "total_environment_steps": total_interactions,
        })

    final_env = make_env(task_config=META_TRAIN_TASKS[0])
    final_model = make_ppo(final_env, seed)
    apply_policy_state(final_model, meta_state)
    final_model.num_timesteps = total_interactions
    checkpoint = output_dir / f"reptile_ppo_seed_{seed}"
    final_model.save(checkpoint)
    final_env.close()
    del final_model

    reloaded = PPO.load(str(checkpoint), device="cpu")
    if int(reloaded.num_timesteps) != total_interactions:
        raise RuntimeError(f"Reptile checkpoint reload mismatch for seed {seed}")
    del reloaded
    return checkpoint, total_interactions, history


def train_multitask_baseline(seed, total_steps, output_dir):
    env = make_env(task_configs=META_TRAIN_TASKS)
    env.seed(seed)
    model = make_ppo(env, seed + 50_000)
    model.learn(total_timesteps=total_steps)
    checkpoint = output_dir / f"multitask_ppo_baseline_seed_{seed}"
    model.save(checkpoint)
    actual_steps = int(model.num_timesteps)
    env.close()
    del model
    loaded = PPO.load(str(checkpoint), device="cpu")
    if int(loaded.num_timesteps) != actual_steps:
        raise RuntimeError(f"multi-task PPO checkpoint reload mismatch for seed {seed}")
    del loaded
    return checkpoint, actual_steps


def adapt_and_compare(reptile_checkpoint, multitask_checkpoint, seed,
                      task_index, task, eval_seeds, output_dir):
    reptile_env = make_env(task_config=task)
    multitask_env = make_env(task_config=task)
    scratch_env = make_env(task_config=task)
    reptile_env.seed(seed * 1000 + task_index + 1)
    multitask_env.seed(seed * 1000 + task_index + 101)
    scratch_env.seed(seed * 1000 + task_index + 201)

    reptile = PPO.load(str(reptile_checkpoint), env=reptile_env, device="cpu")
    multitask = PPO.load(str(multitask_checkpoint), env=multitask_env, device="cpu")
    scratch = make_ppo(scratch_env, seed * 10000 + task_index + 9000)
    # Compare learned initialization only, not optimizer moments.
    reptile.policy.optimizer.state.clear()
    multitask.policy.optimizer.state.clear()

    methods = {
        "reptile_ppo_frozen": reptile,
        "reptile_ppo_adapted": reptile,
        "multitask_ppo_frozen": multitask,
        "multitask_ppo_adapted": multitask,
        "scratch_ppo": scratch,
    }
    curves = {
        "reptile_ppo_frozen": {"0": evaluate(reptile, task, eval_seeds)},
        "reptile_ppo_adapted": {"0": evaluate(reptile, task, eval_seeds)},
        "multitask_ppo_frozen": {"0": evaluate(multitask, task, eval_seeds)},
        "multitask_ppo_adapted": {"0": evaluate(multitask, task, eval_seeds)},
        "scratch_ppo": {"0": evaluate(scratch, task, eval_seeds)},
    }

    previous = 0
    for budget in ADAPTATION_BUDGETS[1:]:
        increment = budget - previous
        reptile.learn(total_timesteps=increment, reset_num_timesteps=False)
        multitask.learn(total_timesteps=increment, reset_num_timesteps=False)
        scratch.learn(total_timesteps=increment, reset_num_timesteps=False)
        curves["reptile_ppo_adapted"][str(budget)] = evaluate(reptile, task, eval_seeds)
        curves["multitask_ppo_adapted"][str(budget)] = evaluate(multitask, task, eval_seeds)
        curves["scratch_ppo"][str(budget)] = evaluate(scratch, task, eval_seeds)
        previous = budget

    reptile.save(output_dir / f"adapted_reptile_seed_{seed}_task_{task_index}")
    multitask.save(output_dir / f"adapted_multitask_seed_{seed}_task_{task_index}")
    for env in (reptile_env, multitask_env, scratch_env):
        env.close()
    del methods, reptile, multitask, scratch
    return curves


def summarize(results):
    aggregate = {}
    method_budget = {
        "reptile_ppo_frozen": lambda key: "0",
        "reptile_ppo_adapted": lambda key: key,
        "multitask_ppo_frozen": lambda key: "0",
        "multitask_ppo_adapted": lambda key: key,
        "scratch_ppo": lambda key: key,
    }
    for budget in ADAPTATION_BUDGETS:
        key = str(budget)
        aggregate[key] = {}
        for method, budget_fn in method_budget.items():
            source_key = budget_fn(key)
            aggregate[key][method] = {}
            for metric in METRICS:
                values = [
                    task_result["curves"][method][source_key]["metrics"][metric]["mean"]
                    for seed_result in results["seed_results"]
                    for task_result in seed_result["held_out_task_curves"]
                ]
                aggregate[key][method][metric] = {
                    "mean_across_seed_task_groups": statistics.fmean(values),
                    "population_sd_across_seed_task_groups": statistics.pstdev(values),
                    "groups": len(values),
                }
        for reference in ("multitask_ppo_frozen", "scratch_ppo"):
            aggregate[key][f"paired_reptile_minus_{reference}"] = {}
            for metric in METRICS:
                deltas = []
                for seed_result in results["seed_results"]:
                    for task_result in seed_result["held_out_task_curves"]:
                        reptile_budget = "0" if budget == 0 else key
                        reference_budget = "0" if reference.endswith("frozen") else key
                        rv = task_result["curves"]["reptile_ppo_adapted"][reptile_budget]["metrics"][metric]["mean"]
                        ref = task_result["curves"][reference][reference_budget]["metrics"][metric]["mean"]
                        deltas.append(rv - ref)
                aggregate[key][f"paired_reptile_minus_{reference}"][metric] = {
                    "mean_delta": statistics.fmean(deltas),
                    "population_sd_of_paired_deltas": statistics.pstdev(deltas),
                    "positive_groups": sum(value > 0 for value in deltas),
                    "negative_groups": sum(value < 0 for value in deltas),
                    "groups": len(deltas),
                }
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--output", type=Path, default=Path("artifacts/reptile_ppo"))
    args = parser.parse_args()
    if args.outer_iterations <= 0 or args.inner_steps <= 0:
        raise SystemExit("outer iterations and inner steps must be positive")
    if not 1 <= args.tasks_per_iteration <= len(META_TRAIN_TASKS):
        raise SystemExit("tasks per iteration must be within the meta-training task count")
    if args.eval_episodes <= 0 or len(args.train_seeds) < 3:
        raise SystemExit("positive evaluation episodes and at least three seeds are required")
    if not 0.0 < args.meta_step_size <= 1.0:
        raise SystemExit("meta step size must be in (0, 1]")

    args.output.mkdir(parents=True, exist_ok=True)
    total_planned_steps = args.outer_iterations * args.tasks_per_iteration * args.inner_steps
    results = {
        "experiment": "NEURO CORE Reptile outer-loop with PPO task-specific inner updates",
        "algorithm": "Reptile first-order meta-update: theta <- theta + epsilon * mean(phi_task - theta)",
        "protocol_version": 1,
        "outer_iterations": args.outer_iterations,
        "tasks_per_iteration": args.tasks_per_iteration,
        "inner_steps_per_task": args.inner_steps,
        "meta_step_size": args.meta_step_size,
        "planned_pretraining_interactions_per_seed": total_planned_steps,
        "evaluation_episodes_per_task_checkpoint": args.eval_episodes,
        "adaptation_budgets_environment_steps": list(ADAPTATION_BUDGETS),
        "training_seeds": args.train_seeds,
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "seed_results": [],
        "interpretation": "A first genuine Reptile+PPO experiment; passing requires reproducible held-out adaptation improvements over frozen Reptile, multi-task PPO, and scratch PPO under equal online budgets. No result alone proves general intelligence or consciousness.",
    }

    for seed in args.train_seeds:
        reptile_checkpoint, reptile_steps, history = train_reptile_policy(
            seed, args.outer_iterations, args.tasks_per_iteration,
            args.inner_steps, args.meta_step_size, args.output
        )
        baseline_checkpoint, baseline_steps = train_multitask_baseline(
            seed, reptile_steps, args.output
        )
        seed_record = {
            "training_seed": seed,
            "reptile_actual_pretraining_steps": reptile_steps,
            "multitask_baseline_actual_pretraining_steps": baseline_steps,
            "reptile_checkpoint": reptile_checkpoint.name + ".zip",
            "multitask_baseline_checkpoint": baseline_checkpoint.name + ".zip",
            "reptile_outer_history": history,
            "held_out_task_curves": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_start = 70_000 + task_index * 1000
            eval_seeds = list(range(eval_start, eval_start + args.eval_episodes))
            curves = adapt_and_compare(
                reptile_checkpoint, baseline_checkpoint, seed, task_index,
                task, eval_seeds, args.output
            )
            seed_record["held_out_task_curves"].append({
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "curves": curves,
            })
        results["seed_results"].append(seed_record)
        (args.output / f"reptile_ppo_seed_{seed}.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    results["aggregate_across_seeds_and_held_out_tasks"] = summarize(results)
    (args.output / "reptile_ppo_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
