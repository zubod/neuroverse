"""DAgger-style learner-state relabeling for MaskablePPO v2.

The student policy generates its own states on meta-training tasks. The expert
labels each visited state, while the student still executes the transition.
Aggregated expert labels are then used for actor-only masked imitation. No PPO
fine-tuning is performed, so held-out survival isolates the imitation method.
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

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import (
    configure_determinism,
    collect_maskable_teacher_dataset,
    evaluate,
    make_maskable_ppo,
    policy_state_sha256,
)
from train_ppo_v2 import baseline_action_v2, behavior_clone_policy
from train_transfer import HELD_OUT_TASKS, META_TRAIN_TASKS


REWARD_CONFIG = {
    "survival_bonus": 0.01,
    "need_relief_mode": "sum",
    "reward_clip_min": -10.0,
    "reward_clip_max": 10.0,
}
TRAIN_SEEDS = (101, 202, 303)
DAGGER_ROUNDS_DEFAULT = 3
DAGGER_EPISODES_PER_TASK_DEFAULT = 4
BC_EPOCHS_DEFAULT = 2
BC_BATCH_SIZE_DEFAULT = 512


def collect_student_state_labels(model, tasks, episodes_per_task, seed_offset):
    """Collect learner-visited observations and legal expert labels."""
    observations, actions, action_masks = [], [], []
    episode_records = []
    student_action_counts = np.zeros(10, dtype=np.int64)
    teacher_action_counts = np.zeros(10, dtype=np.int64)

    for task_index, task in enumerate(tasks):
        for episode_index in range(episodes_per_task):
            env = EmbodiedSurvivalEnvV2(
                task_config=task, reward_config=REWARD_CONFIG
            )
            episode_seed = int(seed_offset + task_index * episodes_per_task + episode_index)
            obs, _ = env.reset(seed=episode_seed)
            done = False
            last_info = None
            while not done:
                mask = np.asarray(env.action_masks(), dtype=np.bool_)
                teacher_action = int(baseline_action_v2(obs))
                if not mask.any() or not mask[teacher_action]:
                    raise RuntimeError(
                        f"teacher produced illegal action {teacher_action} on task {task_index}"
                    )
                student_action, _ = model.predict(
                    obs, action_masks=mask, deterministic=True
                )
                student_action = int(np.asarray(student_action).item())
                if not mask[student_action]:
                    raise RuntimeError(
                        f"student selected masked action {student_action} on task {task_index}"
                    )

                observations.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append(teacher_action)
                action_masks.append(mask.copy())
                teacher_action_counts[teacher_action] += 1
                student_action_counts[student_action] += 1

                obs, _, terminated, truncated, last_info = env.step(student_action)
                done = bool(terminated or truncated)

            episode_records.append({
                "task_index": task_index,
                "episode_seed": episode_seed,
                "survival_steps": int(last_info["survival_steps"]),
                "termination_reason": str(last_info["termination_reason"]),
                "student_action_counts": [int(x) for x in last_info["action_counts"]],
            })
            env.close()

    if not observations:
        raise RuntimeError("DAgger collection produced no learner-state observations")
    return (
        np.stack(observations).astype(np.float32, copy=False),
        np.asarray(actions, dtype=np.int64),
        np.stack(action_masks).astype(np.bool_, copy=False),
        {
            "episodes": len(episode_records),
            "samples": len(actions),
            "episode_records": episode_records,
            "teacher_action_counts": teacher_action_counts.tolist(),
            "student_action_counts": student_action_counts.tolist(),
        },
    )


def evaluate_stage(model, eval_episodes, seed, stage_index, cached_teacher_results=None):
    task_results = []
    teacher_results = []
    for task_index, task in enumerate(HELD_OUT_TASKS):
        seeds = [
            1_500_000 + seed * 1000 + task_index * eval_episodes + j
            for j in range(eval_episodes)
        ]
        teacher_result = (
            cached_teacher_results[task_index]
            if cached_teacher_results is not None
            else evaluate(
                baseline_action_v2, EmbodiedSurvivalEnvV2, task, seeds,
                deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
            )
        )
        teacher_results.append(teacher_result)
        task_results.append({
            "task_index": task_index,
            "task_config": task,
            "evaluation_seeds": seeds,
            "teacher_rule": teacher_result,
            "student_maskable_deterministic": evaluate(
                model, EmbodiedSurvivalEnvV2, task, seeds,
                deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
            ),
            "student_maskable_stochastic": evaluate(
                model, EmbodiedSurvivalEnvV2, task, seeds,
                deterministic=False, reward_config=REWARD_CONFIG, use_masks=True,
            ),
        })
    return task_results, teacher_results


def summarize_stages(seed_results, dagger_rounds):
    metrics = ("survival_steps", "water_drunk", "episode_return", "water_distance_final")
    stage_names = ["initial_bc"] + [
        f"dagger_round_{i}" for i in range(1, dagger_rounds + 1)
    ]
    result = {}
    for stage in stage_names:
        result[stage] = {}
        for method in ("teacher_rule", "student_maskable_deterministic", "student_maskable_stochastic"):
            result[stage][method] = {}
            for metric in metrics:
                values = [
                    task["stages"][stage][method]["metrics"][metric]["mean"]
                    for seed in seed_results
                    for task in seed["held_out_task_results"]
                ]
                result[stage][method][metric] = {
                    "mean_across_seed_task_groups": statistics.fmean(values),
                    "population_sd_across_seed_task_groups": statistics.pstdev(values),
                    "group_count": len(values),
                }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    parser.add_argument("--dagger-rounds", type=int, default=DAGGER_ROUNDS_DEFAULT)
    parser.add_argument("--dagger-episodes-per-task", type=int, default=DAGGER_EPISODES_PER_TASK_DEFAULT)
    parser.add_argument("--bc-epochs", type=int, default=BC_EPOCHS_DEFAULT)
    parser.add_argument("--bc-batch-size", type=int, default=BC_BATCH_SIZE_DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_dagger"))
    args = parser.parse_args()
    configure_determinism()
    if args.eval_episodes <= 0 or args.dagger_rounds <= 0 or args.dagger_episodes_per_task <= 0:
        raise SystemExit("evaluation episodes, DAgger rounds and DAgger episodes must be positive")
    if len(args.train_seeds) < 3 or len(set(args.train_seeds)) != len(args.train_seeds):
        raise SystemExit("at least three unique independent training seeds are required")
    if args.bc_epochs <= 0 or args.bc_batch_size <= 1:
        raise SystemExit("BC epochs must be positive and batch size > 1")
    train_signatures = {json.dumps(task, sort_keys=True) for task in META_TRAIN_TASKS}
    held_out_signatures = {json.dumps(task, sort_keys=True) for task in HELD_OUT_TASKS}
    if train_signatures & held_out_signatures:
        raise RuntimeError("held-out task leakage detected")

    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": "NEURO CORE v2 DAgger learner-state relabeling",
        "policy_type": "SB3-Contrib MaskablePPO",
        "action_masks_enabled_during_collection_training_and_evaluation": True,
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "training_seeds": [int(x) for x in args.train_seeds],
        "initial_teacher_episodes_per_task": 1,
        "dagger_rounds": args.dagger_rounds,
        "dagger_episodes_per_task_per_round": args.dagger_episodes_per_task,
        "bc_epochs_per_stage": args.bc_epochs,
        "bc_batch_size": args.bc_batch_size,
        "evaluation_episodes_per_task": args.eval_episodes,
        "reward_config": REWARD_CONFIG,
        "expert_labeling": "baseline_action_v2 labels student-visited states; student action executes each transition",
        "ppo_training_performed": False,
        "behavior_cloning_performed": True,
        "production_or_browser_simulation_changed": False,
        "seed_results": [],
    }

    for seed in args.train_seeds:
        set_random_seed(int(seed) + 50_000, using_cuda=False)
        env = DummyVecEnv([
            lambda: EmbodiedSurvivalEnvV2(
                task_configs=META_TRAIN_TASKS, reward_config=REWARD_CONFIG
            )
        ])
        env.seed(int(seed))
        model = make_maskable_ppo(
            env, int(seed) + 50_000, ent_coef=0.005, target_kl=0.03
        )
        teacher_obs, teacher_actions, teacher_masks = collect_maskable_teacher_dataset(
            META_TRAIN_TASKS, episodes_per_task=1,
            seed_offset=int(seed) * 100_000 + 31,
            reward_config=REWARD_CONFIG,
        )
        all_obs = teacher_obs
        all_actions = teacher_actions
        all_masks = teacher_masks
        bc_metrics = behavior_clone_policy(
            model, all_obs, all_actions, args.bc_epochs, args.bc_batch_size,
            int(seed) + 700_000, action_masks=all_masks,
        )
        initial_checkpoint = args.output / f"maskable_dagger_seed_{seed}_initial_bc"
        model.save(initial_checkpoint)
        initial_policy_hash = policy_state_sha256(model)
        initial_steps = int(model.num_timesteps)
        initial_reloaded = type(model).load(str(initial_checkpoint), device="cpu")
        if int(initial_reloaded.num_timesteps) != initial_steps or policy_state_sha256(initial_reloaded) != initial_policy_hash:
            raise RuntimeError(f"initial BC checkpoint reload mismatch for seed {seed}")
        del initial_reloaded
        initial_task_results, cached_teacher_results = evaluate_stage(
            model, args.eval_episodes, int(seed), 0
        )
        stages = {
            "initial_bc": {
                "bc_metrics": bc_metrics,
                "dataset_samples": int(len(all_actions)),
                "checkpoint": initial_checkpoint.name + ".zip",
                "checkpoint_reload_verified": True,
                "policy_state_sha256": initial_policy_hash,
                "held_out_task_results": initial_task_results,
            }
        }

        for round_index in range(1, args.dagger_rounds + 1):
            dagger_obs, dagger_actions, dagger_masks, collection = collect_student_state_labels(
                model,
                META_TRAIN_TASKS,
                args.dagger_episodes_per_task,
                seed_offset=int(seed) * 1_000_000 + round_index * 100_000,
            )
            collection["dataset_sha256"] = hashlib.sha256(
                dagger_obs.tobytes() + dagger_actions.tobytes() + dagger_masks.tobytes()
            ).hexdigest()
            all_obs = np.concatenate((all_obs, dagger_obs), axis=0)
            all_actions = np.concatenate((all_actions, dagger_actions), axis=0)
            all_masks = np.concatenate((all_masks, dagger_masks), axis=0)
            accumulated_dataset_sha256 = hashlib.sha256(
                all_obs.tobytes() + all_actions.tobytes() + all_masks.tobytes()
            ).hexdigest()
            bc_metrics = behavior_clone_policy(
                model, all_obs, all_actions, args.bc_epochs, args.bc_batch_size,
                int(seed) + 700_000 + round_index,
                action_masks=all_masks,
            )
            checkpoint = args.output / f"maskable_dagger_seed_{seed}_round_{round_index}"
            model.save(checkpoint)
            state_hash = policy_state_sha256(model)
            actual_steps = int(model.num_timesteps)
            reloaded = type(model).load(str(checkpoint), device="cpu")
            if int(reloaded.num_timesteps) != actual_steps or policy_state_sha256(reloaded) != state_hash:
                raise RuntimeError(f"DAgger checkpoint reload mismatch for seed {seed}, round {round_index}")
            del reloaded
            stages[f"dagger_round_{round_index}"] = {
                "bc_metrics": bc_metrics,
                "new_learner_state_collection": collection,
                "dataset_samples": int(len(all_actions)),
                "new_dagger_samples": int(len(dagger_actions)),
                "accumulated_dataset_sha256": accumulated_dataset_sha256,
                "policy_state_sha256": state_hash,
                "checkpoint_reload_verified": True,
                "held_out_task_results": evaluate_stage(
                    model, args.eval_episodes, int(seed), round_index,
                    cached_teacher_results=cached_teacher_results,
                )[0],
            }

        seed_record = {
            "training_seed": int(seed),
            "ppo_timesteps": int(model.num_timesteps),
            "ppo_training_performed": False,
            "teacher_dataset_sha256": hashlib.sha256(
                teacher_obs.tobytes() + teacher_actions.tobytes() + teacher_masks.tobytes()
            ).hexdigest(),
            "stages": stages,
            "held_out_task_results": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            task_stages = {}
            for stage_name, stage in stages.items():
                task_stages[stage_name] = {
                    "teacher_rule": stage["held_out_task_results"][task_index]["teacher_rule"],
                    "student_maskable_deterministic": stage["held_out_task_results"][task_index]["student_maskable_deterministic"],
                    "student_maskable_stochastic": stage["held_out_task_results"][task_index]["student_maskable_stochastic"],
                }
            seed_record["held_out_task_results"].append({
                "task_index": task_index,
                "task_config": task,
                "stages": task_stages,
            })
        results["seed_results"].append(seed_record)
        (args.output / f"maskable_dagger_seed_{seed}.json").write_text(
            json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        env.close()
        del model

    results["aggregate_across_seeds_and_held_out_tasks"] = summarize_stages(results["seed_results"], args.dagger_rounds)
    (args.output / "maskable_dagger_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    compact = {
        stage: {
            "student_deterministic_survival": data["student_maskable_deterministic"]["survival_steps"]["mean_across_seed_task_groups"],
            "student_stochastic_survival": data["student_maskable_stochastic"]["survival_steps"]["mean_across_seed_task_groups"],
            "teacher_survival": data["teacher_rule"]["survival_steps"]["mean_across_seed_task_groups"],
            "student_deterministic_water": data["student_maskable_deterministic"]["water_drunk"]["mean_across_seed_task_groups"],
            "student_stochastic_water": data["student_maskable_stochastic"]["water_drunk"]["mean_across_seed_task_groups"],
        }
        for stage, data in results["aggregate_across_seeds_and_held_out_tasks"].items()
    }
    print(json.dumps({"experiment": results["experiment"], "aggregate": compact}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
