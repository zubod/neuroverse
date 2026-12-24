"""True Reptile outer-loop with MaskablePPO v2 task-specific inner updates.

Uses the 25-feature relational environment and live action masks throughout
meta-training, adaptation, and held-out evaluation. Compares Reptile init,
multi-task MaskablePPO init, and scratch MaskablePPO under equal budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from stable_baselines3.common.utils import set_random_seed
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import (
    configure_determinism,
    evaluate,
    make_maskable_ppo,
    policy_state_sha256,
)
from train_maskable_transfer import (
    ADAPTATION_ENTROPY,
    ADAPTATION_TARGET_KL,
    REWARD_CONFIG,
    clear_optimizer_state,
    make_env,
)
from train_reptile import apply_policy_state, clone_policy_state, reptile_outer_update
from train_transfer import ADAPTATION_BUDGETS, HELD_OUT_TASKS, META_TRAIN_TASKS


TRAIN_SEEDS = (101, 202, 303)
META_ENVS_DEFAULT = 4


def checkpoint_sha256(path: Path) -> str:
    return hashlib.sha256(path.with_suffix(".zip").read_bytes()).hexdigest()





def locate_artifact_file(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename!r} under {root}; found {len(matches)}"
        )
    return matches[0]


def load_dagger_round3_initialization(artifact_root: Path, dagger_seed: int):
    summary_path = locate_artifact_file(artifact_root, "maskable_dagger_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [
        row for row in summary["seed_results"]
        if int(row["training_seed"]) == int(dagger_seed)
    ]
    if len(records) != 1:
        raise RuntimeError(f"expected one DAgger seed record for {dagger_seed}, found {len(records)}")
    stage = records[0]["stages"]["dagger_round_3"]
    checkpoint = locate_artifact_file(
        artifact_root, f"maskable_dagger_seed_{int(dagger_seed)}_round_3.zip"
    )
    model = MaskablePPO.load(str(checkpoint), device="cpu")
    state_hash = policy_state_sha256(model)
    del model
    if state_hash != stage["policy_state_sha256"]:
        raise RuntimeError(f"DAgger round3 policy-state SHA mismatch for seed {dagger_seed}")
    zip_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return checkpoint, state_hash, zip_hash


def train_reptile_policy(seed, outer_iterations, tasks_per_iteration,
                         inner_steps, meta_step_size, n_envs, output_dir,
                         balanced_task_sampling=False, initial_checkpoint=None):
    rng = random.Random(int(seed))
    set_random_seed(int(seed) + 50_000, using_cuda=False)
    if initial_checkpoint is None:
        bootstrap_env = make_env(task_config=META_TRAIN_TASKS[0], n_envs=n_envs)
        bootstrap = make_maskable_ppo(
            bootstrap_env, int(seed) + 50_000,
            ent_coef=ADAPTATION_ENTROPY, target_kl=ADAPTATION_TARGET_KL,
        )
        meta_state = clone_policy_state(bootstrap)
        bootstrap_env.close()
        del bootstrap
    else:
        bootstrap = MaskablePPO.load(str(initial_checkpoint), device="cpu")
        meta_state = clone_policy_state(bootstrap)
        del bootstrap

    history = []
    total_interactions = 0
    task_schedule = None
    if balanced_task_sampling:
        task_schedule = []
        while len(task_schedule) < outer_iterations * tasks_per_iteration:
            permutation = list(range(len(META_TRAIN_TASKS)))
            rng.shuffle(permutation)
            task_schedule.extend(permutation)
        visit_counts = [task_schedule.count(index) for index in range(len(META_TRAIN_TASKS))]
        if len(set(visit_counts)) != 1:
            raise RuntimeError(f"balanced task schedule is not uniform: {visit_counts}")
        for start in range(0, len(task_schedule), tasks_per_iteration):
            batch = task_schedule[start:start + tasks_per_iteration]
            if len(batch) != tasks_per_iteration or len(set(batch)) != tasks_per_iteration:
                raise RuntimeError(f"balanced task batch contains duplicates or is incomplete: {batch}")
    for outer_index in range(outer_iterations):
        if task_schedule is None:
            selected = rng.sample(range(len(META_TRAIN_TASKS)), tasks_per_iteration)
        else:
            start = outer_index * tasks_per_iteration
            selected = task_schedule[start:start + tasks_per_iteration]
        adapted_states = []
        task_records = []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            task_seed = int(seed) * 1_000_000 + outer_index * 1000 + task_index
            set_random_seed(task_seed + 50_000, using_cuda=False)
            env = make_env(task_config=task, n_envs=n_envs)
            env.seed(task_seed)
            learner = make_maskable_ppo(
                env, task_seed + 50_000,
                ent_coef=ADAPTATION_ENTROPY, target_kl=ADAPTATION_TARGET_KL,
            )
            apply_policy_state(learner, meta_state)
            learner.learn(total_timesteps=int(inner_steps))
            actual = int(learner.num_timesteps)
            if actual != inner_steps:
                raise RuntimeError(
                    f"inner update budget mismatch: expected {inner_steps}, got {actual}"
                )
            adapted_states.append(clone_policy_state(learner))
            total_interactions += actual
            task_records.append({
                "task_index": int(task_index),
                "task_seed": int(task_seed),
                "actual_inner_steps": actual,
                "adapted_policy_state_sha256": policy_state_sha256(learner),
            })
            env.close()
            del learner

        meta_state = reptile_outer_update(meta_state, adapted_states, meta_step_size)
        history.append({
            "outer_iteration": outer_index + 1,
            "task_indices": [int(x) for x in selected],
            "task_records": task_records,
            "meta_step_size": float(meta_step_size),
            "total_environment_steps": total_interactions,
            "meta_policy_state_sha256": hashlib.sha256(
                b"".join(
                    name.encode("utf-8") + value.detach().cpu().contiguous().numpy().tobytes()
                    for name, value in sorted(meta_state.items())
                )
            ).hexdigest(),
        })

    final_env = make_env(task_config=META_TRAIN_TASKS[0], n_envs=n_envs)
    final_model = make_maskable_ppo(
        final_env, int(seed) + 50_000,
        ent_coef=ADAPTATION_ENTROPY, target_kl=ADAPTATION_TARGET_KL,
    )
    apply_policy_state(final_model, meta_state)
    final_model.num_timesteps = total_interactions
    checkpoint = output_dir / f"maskable_reptile_seed_{seed}"
    final_model.save(checkpoint)
    final_hash = policy_state_sha256(final_model)
    final_env.close()
    del final_model

    reloaded = MaskablePPO.load(str(checkpoint), device="cpu")
    if int(reloaded.num_timesteps) != total_interactions:
        raise RuntimeError(f"Reptile checkpoint timestep mismatch for seed {seed}")
    if policy_state_sha256(reloaded) != final_hash:
        raise RuntimeError(f"Reptile checkpoint policy hash mismatch for seed {seed}")
    del reloaded
    return checkpoint, total_interactions, history, final_hash


def train_multitask_baseline(seed, total_steps, n_envs, output_dir):
    set_random_seed(int(seed) + 50_000, using_cuda=False)
    env = make_env(task_configs=META_TRAIN_TASKS, n_envs=n_envs)
    env.seed(int(seed))
    model = make_maskable_ppo(
        env, int(seed) + 50_000,
        ent_coef=ADAPTATION_ENTROPY, target_kl=ADAPTATION_TARGET_KL,
    )
    model.learn(total_timesteps=int(total_steps))
    checkpoint = output_dir / f"maskable_multitask_seed_{seed}"
    model.save(checkpoint)
    actual_steps = int(model.num_timesteps)
    if actual_steps != int(total_steps):
        raise RuntimeError(f"multi-task training budget mismatch: expected {total_steps}, got {actual_steps}")
    policy_hash = policy_state_sha256(model)
    env.close()
    del model
    loaded = MaskablePPO.load(str(checkpoint), device="cpu")
    if int(loaded.num_timesteps) != actual_steps or policy_state_sha256(loaded) != policy_hash:
        raise RuntimeError(f"multi-task checkpoint reload mismatch for seed {seed}")
    del loaded
    return checkpoint, actual_steps, policy_hash


def adapt_and_compare(reptile_checkpoint, multitask_checkpoint, seed,
                      task_index, task, eval_seeds, output_dir, n_envs,
                      dagger_checkpoint=None):
    reptile_env = make_env(task_config=task, n_envs=n_envs)
    multitask_env = make_env(task_config=task, n_envs=n_envs)
    scratch_env = make_env(task_config=task, n_envs=n_envs)
    adaptation_seed = int(seed) * 1000 + int(task_index) + 1
    for env in (reptile_env, multitask_env, scratch_env):
        env.seed(adaptation_seed)

    reptile = MaskablePPO.load(str(reptile_checkpoint), env=reptile_env, device="cpu")
    multitask = MaskablePPO.load(str(multitask_checkpoint), env=multitask_env, device="cpu")
    reptile_optimizer_entries = clear_optimizer_state(reptile)
    multitask_optimizer_entries = clear_optimizer_state(multitask)

    scratch_seed = int(seed) * 10_000 + int(task_index) + 9000
    set_random_seed(scratch_seed, using_cuda=False)
    scratch = make_maskable_ppo(
        scratch_env, scratch_seed,
        ent_coef=ADAPTATION_ENTROPY, target_kl=ADAPTATION_TARGET_KL,
    )

    frozen_reptile = evaluate(
        reptile, EmbodiedSurvivalEnvV2, task, eval_seeds,
        deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
    )
    frozen_multitask = evaluate(
        multitask, __import__("environment_v2").EmbodiedSurvivalEnvV2, task, eval_seeds,
        deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
    )
    scratch_initial = evaluate(
        scratch, __import__("environment_v2").EmbodiedSurvivalEnvV2, task, eval_seeds,
        deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
    )
    curves = {
        "reptile_frozen": {"0": frozen_reptile},
        "reptile_adapted": {"0": frozen_reptile},
        "multitask_frozen": {"0": frozen_multitask},
        "multitask_adapted": {"0": frozen_multitask},
        "scratch": {"0": scratch_initial},
    }
    if dagger_checkpoint is not None:
        dagger = MaskablePPO.load(str(dagger_checkpoint), device="cpu")
        curves["dagger_frozen"] = {
            "0": evaluate(
                dagger, EmbodiedSurvivalEnvV2, task, eval_seeds,
                deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
            )
        }
        del dagger

    previous_budget = 0
    for budget in ADAPTATION_BUDGETS[1:]:
        increment = int(budget - previous_budget)
        paired_seed = int(seed) * 1_000_000 + int(task_index) * 10_000 + int(budget)
        for model in (reptile, multitask, scratch):
            set_random_seed(paired_seed, using_cuda=False)
            model.learn(total_timesteps=increment, reset_num_timesteps=False)
        curves["reptile_adapted"][str(budget)] = evaluate(
            reptile, __import__("environment_v2").EmbodiedSurvivalEnvV2, task, eval_seeds,
            deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
        )
        curves["multitask_adapted"][str(budget)] = evaluate(
            multitask, __import__("environment_v2").EmbodiedSurvivalEnvV2, task, eval_seeds,
            deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
        )
        curves["scratch"][str(budget)] = evaluate(
            scratch, __import__("environment_v2").EmbodiedSurvivalEnvV2, task, eval_seeds,
            deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
        )
        previous_budget = budget

    model_paths = {
        "reptile": output_dir / f"adapted_maskable_reptile_seed_{seed}_task_{task_index}",
        "multitask": output_dir / f"adapted_maskable_multitask_seed_{seed}_task_{task_index}",
        "scratch": output_dir / f"adapted_maskable_scratch_seed_{seed}_task_{task_index}",
    }
    models = {"reptile": reptile, "multitask": multitask, "scratch": scratch}
    reload_records = {}
    for label, model in models.items():
        path = model_paths[label]
        model.save(path)
        steps = int(model.num_timesteps)
        state_hash = policy_state_sha256(model)
        reloaded = MaskablePPO.load(str(path), device="cpu")
        if int(reloaded.num_timesteps) != steps or policy_state_sha256(reloaded) != state_hash:
            raise RuntimeError(f"{label} adapted checkpoint reload mismatch for seed {seed}, task {task_index}")
        reload_records[label] = {
            "checkpoint": path.name + ".zip",
            "actual_timesteps": steps,
            "policy_state_sha256": state_hash,
            "reload_verified": True,
        }
        del reloaded

    result = {
        "task_index": int(task_index),
        "task_config": task,
        "evaluation_seeds": [int(x) for x in eval_seeds],
        "adaptation_environment_seed": adaptation_seed,
        "scratch_initialization_seed": scratch_seed,
        "reptile_optimizer_state_entries_cleared": reptile_optimizer_entries,
        "multitask_optimizer_state_entries_cleared": multitask_optimizer_entries,
        "adapted_checkpoints": reload_records,
        "curves": curves,
    }
    for env in (reptile_env, multitask_env, scratch_env):
        env.close()
    del reptile, multitask, scratch
    return result


def aggregate(seed_results):
    methods = {
        "reptile_frozen": "0",
        "reptile_adapted": None,
        "multitask_frozen": "0",
        "multitask_adapted": None,
        "scratch": None,
    }
    has_dagger_prior = bool(
        seed_results
        and seed_results[0]["held_out_task_results"]
        and "dagger_frozen" in seed_results[0]["held_out_task_results"][0]["curves"]
    )
    if has_dagger_prior:
        methods["dagger_frozen"] = "0"
    metrics = ("survival_steps", "episode_return", "water_drunk", "water_distance_final")
    result = {}
    for budget in ADAPTATION_BUDGETS:
        key = str(budget)
        result[key] = {}
        for method, fixed_key in methods.items():
            source_key = fixed_key if fixed_key is not None else key
            result[key][method] = {}
            for metric in metrics:
                values = [
                    task["curves"][method][source_key]["metrics"][metric]["mean"]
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
            for comparator in ("reptile_frozen", "multitask_frozen", "multitask_adapted", "scratch") + (("dagger_frozen",) if has_dagger_prior else ()):
                result[key]["paired_deltas"][f"reptile_minus_{comparator}"] = {}
                base_key = "0" if comparator.endswith("_frozen") else key
                for metric in metrics:
                    deltas = []
                    for seed in seed_results:
                        for task in seed["held_out_task_results"]:
                            reptile_value = task["curves"]["reptile_adapted"][key]["metrics"][metric]["mean"]
                            base_value = task["curves"][comparator][base_key]["metrics"][metric]["mean"]
                            deltas.append(reptile_value - base_value)
                    result[key]["paired_deltas"][f"reptile_minus_{comparator}"][metric] = {
                        "mean": statistics.fmean(deltas),
                        "population_sd": statistics.pstdev(deltas),
                        "positive_group_count": sum(value > 0 for value in deltas),
                        "group_count": len(deltas),
                    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--balanced-task-sampling", action="store_true", help="cycle shuffled task permutations so every meta task receives equal visits")
    parser.add_argument("--meta-envs", type=int, default=META_ENVS_DEFAULT)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    parser.add_argument("--dagger-init-artifact-root", type=Path, default=None)
    parser.add_argument("--dagger-init-seeds", type=int, nargs="+", default=None,
                        help="round-3 DAgger seeds aligned positionally with --train-seeds")
    parser.add_argument("--dagger-init-source-artifact-id", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile"))
    args = parser.parse_args()
    configure_determinism()
    if args.outer_iterations <= 0 or args.inner_steps <= 0 or args.tasks_per_iteration <= 0:
        raise SystemExit("outer iterations, tasks per iteration and inner steps must be positive")
    if args.meta_envs != 4:
        raise SystemExit("the paired Reptile v2 protocol fixes meta and adaptation to 4 envs")
    rollout = 256 * args.meta_envs
    if args.inner_steps % rollout:
        raise SystemExit("inner steps must be divisible by 256 * meta env count")
    if any(budget % rollout for budget in ADAPTATION_BUDGETS):
        raise SystemExit("adaptation budgets must be divisible by 256 * meta env count")
    if not 1 <= args.tasks_per_iteration <= len(META_TRAIN_TASKS):
        raise SystemExit("tasks per iteration must be within meta-training task count")
    if args.eval_episodes <= 0 or len(args.train_seeds) < 3 or len(set(args.train_seeds)) != len(args.train_seeds):
        raise SystemExit("positive evaluation episodes and at least three unique seeds are required")
    if not 0.0 < args.meta_step_size <= 1.0:
        raise SystemExit("meta step size must be in (0, 1]")
    if args.dagger_init_artifact_root is None:
        if args.dagger_init_seeds is not None or args.dagger_init_source_artifact_id is not None:
            raise SystemExit("DAgger init seeds and artifact ID require --dagger-init-artifact-root")
    else:
        if args.dagger_init_seeds is None or len(args.dagger_init_seeds) != len(args.train_seeds):
            raise SystemExit("--dagger-init-seeds must provide one seed per --train-seeds entry")
        if len(set(args.dagger_init_seeds)) != len(args.dagger_init_seeds):
            raise SystemExit("DAgger initialization seeds must be unique")
        if args.dagger_init_source_artifact_id is None or args.dagger_init_source_artifact_id <= 0:
            raise SystemExit("a positive --dagger-init-source-artifact-id is required")

    total_planned_steps = args.outer_iterations * args.tasks_per_iteration * args.inner_steps
    total_task_visits = args.outer_iterations * args.tasks_per_iteration
    if args.balanced_task_sampling and (len(META_TRAIN_TASKS) % args.tasks_per_iteration or total_task_visits % len(META_TRAIN_TASKS)):
        raise SystemExit("balanced task sampling requires task batches and total visits to divide the meta-task set exactly")
    if total_planned_steps % rollout:
        raise SystemExit("total Reptile interactions must align with vectorized rollout size")
    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "NEURO CORE v2 DAgger-initialized Reptile" if args.dagger_init_artifact_root else "NEURO CORE v2 Reptile outer-loop with MaskablePPO inner updates",
        "initialization_mode": "independent_dagger_round3" if args.dagger_init_artifact_root else "random_maskable_ppo",
        "dagger_init_source_artifact_id": args.dagger_init_source_artifact_id,
        "dagger_init_seed_mapping": dict(zip([int(x) for x in args.train_seeds], [int(x) for x in args.dagger_init_seeds])) if args.dagger_init_seeds else {},
        "algorithm": "Reptile first-order meta-update: theta <- theta + epsilon * mean(phi_task - theta)",
        "policy_type": "SB3-Contrib MaskablePPO",
        "environment": "EmbodiedSurvivalEnvV2 (25 relational/affordance observations)",
        "action_masks_enabled_during_training_adaptation_and_evaluation": True,
        "outer_iterations": args.outer_iterations,
        "tasks_per_iteration": args.tasks_per_iteration,
        "task_sampling_strategy": "balanced_permutation_cycles" if args.balanced_task_sampling else "independent_no_replacement_per_outer_iteration",
        "inner_steps_per_task": args.inner_steps,
        "meta_step_size": args.meta_step_size,
        "meta_parallel_environments": args.meta_envs,
        "planned_pretraining_interactions_per_seed": total_planned_steps,
        "evaluation_episodes_per_task_checkpoint": args.eval_episodes,
        "adaptation_budgets_environment_steps": list(ADAPTATION_BUDGETS),
        "training_seeds": [int(x) for x in args.train_seeds],
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "reward_config": REWARD_CONFIG,
        "ppo_config": {
            "learning_rate": 3e-4, "n_steps": 256, "batch_size": 64,
            "n_epochs": 5, "gamma": 0.99, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": ADAPTATION_ENTROPY,
            "target_kl": ADAPTATION_TARGET_KL, "network": {"pi": [64, 64], "vf": [64, 64]},
        },
        "optimizer_reset_before_adaptation": True,
        "paired_environment_and_evaluation_seeds": True,
        "training_performed": True,
        "optimizer_steps_performed": True,
        "run65_checkpoints_modified": False,
        "existing_maskable_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "interpretation": "True Reptile outer loop with MaskablePPO inner updates. Passing requires robust held-out adaptation improvements over frozen Reptile, multi-task MaskablePPO, scratch, and (when enabled) frozen DAgger prior under paired evaluation; this is not proof of consciousness or general intelligence.",
        "seed_results": [],
    }

    for seed_index, seed in enumerate(args.train_seeds):
        dagger_checkpoint = None
        dagger_init_seed = None
        dagger_init_state_hash = None
        dagger_init_zip_hash = None
        if args.dagger_init_artifact_root is not None:
            dagger_init_seed = int(args.dagger_init_seeds[seed_index])
            dagger_checkpoint, dagger_init_state_hash, dagger_init_zip_hash = load_dagger_round3_initialization(
                args.dagger_init_artifact_root, dagger_init_seed
            )
        reptile_checkpoint, reptile_steps, history, reptile_hash = train_reptile_policy(
            int(seed), args.outer_iterations, args.tasks_per_iteration,
            args.inner_steps, args.meta_step_size, args.meta_envs, args.output,
            balanced_task_sampling=args.balanced_task_sampling,
            initial_checkpoint=dagger_checkpoint,
        )
        if reptile_steps != total_planned_steps:
            raise RuntimeError("Reptile inner-loop interactions differ from planned budget")
        multitask_checkpoint, multitask_steps, multitask_hash = train_multitask_baseline(
            int(seed), reptile_steps, args.meta_envs, args.output
        )
        if multitask_steps != reptile_steps:
            raise RuntimeError("Reptile and multi-task baseline pretraining budgets differ")
        seed_record = {
            "training_seed": int(seed),
            "dagger_initialization_seed": dagger_init_seed,
            "dagger_initialization_checkpoint": dagger_checkpoint.name if dagger_checkpoint else None,
            "dagger_initialization_policy_state_sha256": dagger_init_state_hash,
            "dagger_initialization_checkpoint_sha256": dagger_init_zip_hash,
            "reptile_pretraining_steps": reptile_steps,
            "multitask_pretraining_steps": multitask_steps,
            "reptile_checkpoint": reptile_checkpoint.name + ".zip",
            "multitask_checkpoint": multitask_checkpoint.name + ".zip",
            "reptile_checkpoint_sha256": checkpoint_sha256(reptile_checkpoint),
            "multitask_checkpoint_sha256": checkpoint_sha256(multitask_checkpoint),
            "reptile_policy_state_sha256": reptile_hash,
            "multitask_policy_state_sha256": multitask_hash,
            "reptile_outer_history": history,
            "held_out_task_results": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_seeds = [
                1_700_000 + int(seed) * 1000 + task_index * args.eval_episodes + j
                for j in range(args.eval_episodes)
            ]
            curves = adapt_and_compare(
                reptile_checkpoint, multitask_checkpoint, int(seed),
                task_index, task, eval_seeds, args.output, args.meta_envs,
                dagger_checkpoint=dagger_checkpoint,
            )
            seed_record["held_out_task_results"].append(curves)
        results["seed_results"].append(seed_record)
        (args.output / f"maskable_reptile_seed_{seed}.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    results["aggregate_across_seeds_and_held_out_tasks"] = aggregate(results["seed_results"])
    (args.output / "maskable_reptile_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compact_methods = ["reptile_frozen", "reptile_adapted", "multitask_frozen", "multitask_adapted", "scratch"]
    if args.dagger_init_artifact_root is not None:
        compact_methods.append("dagger_frozen")
    compact = {
        budget: {
            method: row[method]["survival_steps"]["mean_across_seed_task_groups"]
            for method in compact_methods
        }
        for budget, row in results["aggregate_across_seeds_and_held_out_tasks"].items()
    }
    print(json.dumps({
        "experiment": results["experiment"],
        "training_seeds": args.train_seeds,
        "pretraining_steps_per_seed": total_planned_steps,
        "aggregate_survival": compact,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
