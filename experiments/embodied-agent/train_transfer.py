"""Transfer and fast-adaptation benchmark for NEURO CORE.

A PPO policy is meta-trained across a family of environment configurations.
On held-out configurations, compare:
  * frozen meta-policy (zero adaptation),
  * meta-initialized policy fine-tuned online,
  * random-initialized policy trained online from scratch.

All adaptive methods receive the same environment-interaction budgets.
"""
import argparse
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import EmbodiedSurvivalEnv


META_TRAIN_TASKS = [
    {
        "water_center": center,
        "plant_count": plant_count,
        "toxicity_max": toxicity,
        "hunger_rate": hunger,
        "thirst_rate": thirst,
    }
    for center, plant_count, toxicity, hunger, thirst in itertools.product(
        ((8, 8), (23, 23)),
        (45, 90),
        (0.30, 0.80),
        (0.35, 0.55),
        (0.40, 0.65),
    )
]

HELD_OUT_TASKS = [
    {"water_center": (8, 23), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (23, 8), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (8, 23), "plant_count": 110, "toxicity_max": 0.90,
     "hunger_rate": 0.58, "thirst_rate": 0.70},
    {"water_center": (23, 8), "plant_count": 110, "toxicity_max": 0.90,
     "hunger_rate": 0.58, "thirst_rate": 0.70},
]

ADAPTATION_BUDGETS = (0, 1024, 5120, 10240)
METRICS = (
    "survival_steps", "food_eaten", "water_drunk", "water_attempts",
    "water_distance", "water_distance_mean", "water_distance_final",
    "eat_attempts", "failed_eat_attempts", "failed_drink_attempts",
    "blocked_moves", "move_actions", "eat_actions", "drink_actions",
    "episode_return",
)


def make_env(task_config=None, task_configs=None):
    return DummyVecEnv([
        lambda: EmbodiedSurvivalEnv(
            task_config=task_config,
            task_configs=task_configs,
        )
    ])


def make_ppo(env, seed):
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
        ent_coef=0.015,
        verbose=0,
        seed=seed,
        device="cpu",
    )


def evaluate(model, task, seeds):
    rows = []
    env = EmbodiedSurvivalEnv(task_config=task)
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            done = terminated or truncated
        row = {key: float(info[key]) for key in METRICS}
        row["action_counts"] = list(info["action_counts"])
        row["termination_reason"] = info["termination_reason"]
        row["reward_components"] = dict(info["reward_components"])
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
            for metric in METRICS
        },
        "episodes_detail": rows,
    }


def train_meta_policy(seed, timesteps, output_dir):
    env = make_env(task_configs=META_TRAIN_TASKS)
    env.seed(seed)
    model = make_ppo(env, seed)
    model.learn(total_timesteps=timesteps)
    checkpoint = output_dir / f"meta_policy_seed_{seed}"
    model.save(checkpoint)
    actual_timesteps = int(model.num_timesteps)
    env.close()
    del model
    # Reload is part of the acceptance test, not just ZIP integrity.
    loaded = PPO.load(str(checkpoint), device="cpu")
    if int(loaded.num_timesteps) != actual_timesteps:
        raise RuntimeError(f"checkpoint timestep mismatch for seed {seed}")
    return checkpoint, actual_timesteps


def adapt_and_measure(meta_checkpoint, seed, task_index, task, eval_seeds, output_dir):
    train_env = make_env(task_config=task)
    train_env.seed(seed * 1000 + task_index + 1)

    meta = PPO.load(str(meta_checkpoint), env=train_env, device="cpu")
    # Transfer policy/value weights only. Reset Adam moments so the comparison
    # measures initialization quality rather than retained optimizer history.
    meta.policy.optimizer.state.clear()

    scratch_env = make_env(task_config=task)
    scratch_env.seed(seed * 1000 + task_index + 100)
    scratch = make_ppo(scratch_env, seed * 10000 + task_index + 7000)

    frozen = evaluate(meta, task, eval_seeds)
    scratch_initial = evaluate(scratch, task, eval_seeds)
    curves = {
        "frozen_meta_policy": {"0": frozen},
        "meta_initialization_adapted": {"0": frozen},
        "random_initialization_scratch": {"0": scratch_initial},
    }

    previous_budget = 0
    for budget in ADAPTATION_BUDGETS[1:]:
        increment = budget - previous_budget
        meta.learn(total_timesteps=increment, reset_num_timesteps=False)
        scratch.learn(total_timesteps=increment, reset_num_timesteps=False)
        curves["meta_initialization_adapted"][str(budget)] = evaluate(meta, task, eval_seeds)
        curves["random_initialization_scratch"][str(budget)] = evaluate(scratch, task, eval_seeds)
        previous_budget = budget

    meta.save(output_dir / f"adapted_meta_seed_{seed}_task_{task_index}")
    train_env.close()
    scratch_env.close()
    del meta, scratch
    return curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-timesteps", type=int, default=150_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--output", type=Path, default=Path("artifacts/transfer_adaptation"))
    args = parser.parse_args()
    if args.meta_timesteps <= 0 or args.eval_episodes <= 0 or len(args.train_seeds) < 3:
        raise SystemExit("positive timesteps/episodes and at least three training seeds are required")

    args.output.mkdir(parents=True, exist_ok=True)
    check_env(EmbodiedSurvivalEnv(), warn=True)
    for task in META_TRAIN_TASKS + HELD_OUT_TASKS:
        # Validate each task and ensure held-out parameter combinations do not
        # appear verbatim in the meta-training set.
        probe = EmbodiedSurvivalEnv(task_config=task)
        probe.reset(seed=1)
        probe.close()
    train_signatures = {json.dumps(task, sort_keys=True) for task in META_TRAIN_TASKS}
    if any(json.dumps(task, sort_keys=True) in train_signatures for task in HELD_OUT_TASKS):
        raise RuntimeError("held-out task leakage detected")

    results = {
        "experiment": "NEURO CORE transfer and fast-adaptation benchmark",
        "protocol_version": 2,
        "diagnostics": (
            "Episode reports include action histograms, failed interactions, mean/final "
            "water distance, termination reason, and cumulative reward components. "
            "These are diagnostic telemetry; the environment transition and reward "
            "formula are unchanged from protocol version 1."
        ),
        "meta_training_tasks": META_TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "training_seeds": args.train_seeds,
        "meta_training_timesteps_per_seed": args.meta_timesteps,
        "adaptation_budgets_environment_steps": list(ADAPTATION_BUDGETS),
        "evaluation_episodes_per_task_checkpoint": args.eval_episodes,
        "comparison": (
            "Frozen meta-policy at zero adaptation; meta-initialized PPO fine-tuned "
            "on the held-out task; random-initialized PPO trained on the same task. "
            "Both adaptive policies receive identical online interaction budgets. "
            "The meta policy's Adam optimizer state is reset before adaptation."
        ),
        "seed_results": [],
        "interpretation": (
            "A transfer/fast-adaptation test only. Passing requires the meta-initialized "
            "policy to adapt faster than scratch across held-out tasks and independent "
            "seeds with uncertainty reported; it does not establish consciousness."
        ),
    }

    for seed in args.train_seeds:
        checkpoint, actual_steps = train_meta_policy(seed, args.meta_timesteps, args.output)
        seed_record = {
            "training_seed": seed,
            "meta_training_actual_timesteps": actual_steps,
            "meta_checkpoint": checkpoint.name + ".zip",
            "checkpoint_reload_verified": True,
            "held_out_task_curves": [],
        }
        for task_index, task in enumerate(HELD_OUT_TASKS):
            eval_start = 50_000 + task_index * 1000
            eval_seeds = list(range(eval_start, eval_start + args.eval_episodes))
            curves = adapt_and_measure(
                checkpoint, seed, task_index, task, eval_seeds, args.output
            )
            seed_record["held_out_task_curves"].append({
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "curves": curves,
            })
        results["seed_results"].append(seed_record)
        report = args.output / f"transfer_seed_{seed}.json"
        report.write_text(json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8")

    # Paired aggregation over every independent training seed and held-out task.
    aggregate = {}
    for budget in ADAPTATION_BUDGETS:
        key = str(budget)
        aggregate[key] = {}
        for method in (
            "frozen_meta_policy",
            "meta_initialization_adapted",
            "random_initialization_scratch",
        ):
            metric_rows = {}
            for metric in METRICS:
                values = []
                for seed_result in results["seed_results"]:
                    for task_result in seed_result["held_out_task_curves"]:
                        curve_key = "0" if method == "frozen_meta_policy" else key
                        values.append(task_result["curves"][method][curve_key]["metrics"][metric]["mean"])
                metric_rows[metric] = {
                    "mean_across_seed_task_groups": statistics.fmean(values),
                    "population_sd_across_seed_task_groups": statistics.pstdev(values),
                    "groups": len(values),
                }
            aggregate[key][method] = metric_rows
        aggregate[key]["paired_meta_minus_scratch"] = {}
        aggregate[key]["paired_meta_minus_frozen"] = {}
        for metric in METRICS:
            deltas = []
            for seed_result in results["seed_results"]:
                for task_result in seed_result["held_out_task_curves"]:
                    meta_value = task_result["curves"]["meta_initialization_adapted"][key]["metrics"][metric]["mean"]
                    scratch_value = task_result["curves"]["random_initialization_scratch"][key]["metrics"][metric]["mean"]
                    deltas.append(meta_value - scratch_value)
            aggregate[key]["paired_meta_minus_scratch"][metric] = {
                "mean_delta": statistics.fmean(deltas),
                "population_sd_of_paired_deltas": statistics.pstdev(deltas),
                "groups": len(deltas),
            }
            frozen_deltas = []
            for seed_result in results["seed_results"]:
                for task_result in seed_result["held_out_task_curves"]:
                    meta_value = task_result["curves"]["meta_initialization_adapted"][key]["metrics"][metric]["mean"]
                    frozen_value = task_result["curves"]["frozen_meta_policy"]["0"]["metrics"][metric]["mean"]
                    frozen_deltas.append(meta_value - frozen_value)
            aggregate[key]["paired_meta_minus_frozen"][metric] = {
                "mean_delta": statistics.fmean(frozen_deltas),
                "population_sd_of_paired_deltas": statistics.pstdev(frozen_deltas),
                "positive_groups": sum(value > 0 for value in frozen_deltas),
                "negative_groups": sum(value < 0 for value in frozen_deltas),
                "groups": len(frozen_deltas),
            }
    results["aggregate_across_seeds_and_held_out_tasks"] = aggregate

    summary_path = args.output / "transfer_adaptation_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
