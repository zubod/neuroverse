"""Controlled Reptile reward-shaping experiment.

Compares the unchanged environment reward against two potential-based water
navigation shaping strengths. All conditions use identical task sampling,
seeds, PPO settings, and interaction budgets. Meta-weights are evaluated on
unshaped held-out environments; adaptation uses the corresponding training
reward. No production/browser files or immutable Run-65 checkpoints are read
or modified.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import EmbodiedSurvivalEnv, WORLD_SIZE
from train_reptile import (
    META_TRAIN_TASKS, HELD_OUT_TASKS, ADAPTATION_BUDGETS,
    apply_policy_state, clone_policy_state, make_ppo, reptile_outer_update,
)
from train_transfer import evaluate

GAMMA = 0.99
VARIANTS = {
    "baseline": 0.0,
    "water_potential_020": 0.20,
    "water_potential_040": 0.40,
}


class WaterPotentialReward(gym.Wrapper):
    """Add gamma*Phi(s')-Phi(s), Phi=-nearest-water-distance/62."""
    def __init__(self, env, coefficient, gamma=GAMMA):
        super().__init__(env)
        self.coefficient = float(coefficient)
        self.gamma = float(gamma)
        self.last_shaping = 0.0

    def _potential(self):
        base = self.env.unwrapped
        distance = min(
            abs(wx - base.x) + abs(wy - base.y)
            for wx, wy in base._water_cells()
        )
        return -float(distance) / float(2 * (WORLD_SIZE - 1))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_shaping = 0.0
        return obs, info

    def step(self, action):
        phi_before = self._potential()
        obs, reward, terminated, truncated, info = self.env.step(action)
        # True terminal states use zero potential. Time-limit truncations retain
        # their state potential so the bootstrap semantics are not changed.
        phi_after = 0.0 if terminated else self._potential()
        shaping = self.coefficient * (self.gamma * phi_after - phi_before)
        self.last_shaping = float(shaping)
        info = dict(info)
        info["water_potential_shaping"] = float(shaping)
        return obs, float(reward + shaping), terminated, truncated, info


def make_wrapped_vec_env(task, coefficient):
    return DummyVecEnv([
        lambda: WaterPotentialReward(
            EmbodiedSurvivalEnv(task_config=task), coefficient, GAMMA
        )
    ])


def train_one_variant(variant, coefficient, seed, args):
    rng = random.Random(seed)
    bootstrap = make_wrapped_vec_env(META_TRAIN_TASKS[0], coefficient)
    model0 = make_ppo(bootstrap, seed)
    meta_state = clone_policy_state(model0)
    bootstrap.close()
    del model0

    total_steps = 0
    outer_task_indices = []
    for outer in range(args.outer_iterations):
        selected = rng.sample(range(len(META_TRAIN_TASKS)), args.tasks_per_iteration)
        outer_task_indices.append(selected)
        adapted_states = []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            task_seed = seed * 1_000_000 + outer * 1000 + task_index
            env = make_wrapped_vec_env(task, coefficient)
            env.seed(task_seed)
            learner = make_ppo(env, task_seed)
            apply_policy_state(learner, meta_state)
            learner.learn(total_timesteps=args.inner_steps)
            total_steps += int(learner.num_timesteps)
            adapted_states.append(clone_policy_state(learner))
            env.close()
            del learner
        meta_state = reptile_outer_update(meta_state, adapted_states, args.meta_step_size)

    # Evaluate each meta-initialization in the original, unshaped environment.
    eval_seed_base = 400000 + seed * 100
    frozen = []
    adapted = []
    for task_index, task in enumerate(HELD_OUT_TASKS):
        eval_seeds = [eval_seed_base + task_index * 100 + j for j in range(args.eval_episodes)]
        eval_env = make_wrapped_vec_env(task, 0.0)
        model = make_ppo(eval_env, seed * 10_000 + task_index + 7000)
        apply_policy_state(model, meta_state)
        model.policy.optimizer.state.clear()
        frozen_result = evaluate(model, task, eval_seeds)
        frozen.append({"task_index": task_index, "evaluation": frozen_result})

        adapt_env = make_wrapped_vec_env(task, coefficient)
        adapt_env.seed(seed * 1000 + task_index + 1)
        adapted_model = make_ppo(adapt_env, seed * 10_000 + task_index + 7000)
        apply_policy_state(adapted_model, meta_state)
        adapted_model.policy.optimizer.state.clear()
        adapted_model.learn(total_timesteps=args.adaptation_steps)
        adapted_result = evaluate(adapted_model, task, eval_seeds)
        adapted.append({"task_index": task_index, "evaluation": adapted_result})
        eval_env.close()
        adapt_env.close()
        del model, adapted_model

    return {
        "variant": variant,
        "coefficient": coefficient,
        "seed": seed,
        "outer_task_indices": outer_task_indices,
        "environment_interactions_meta_training": total_steps,
        "frozen_unshaped_held_out": frozen,
        "adapted_unshaped_held_out": adapted,
        "adaptation_steps_per_task": args.adaptation_steps,
        "checkpoints_saved": False,
    }


def metric_mean(rows, metric):
    vals = [row["evaluation"]["metrics"][metric]["mean"] for row in rows]
    return statistics.fmean(vals) if vals else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--adaptation-steps", type=int, default=10240)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--output", type=Path, default=Path("artifacts/reward_shaping_experiment"))
    args = parser.parse_args()
    if args.outer_iterations <= 0 or args.inner_steps <= 0 or args.adaptation_steps <= 0:
        raise SystemExit("training budgets must be positive")
    if len(args.train_seeds) < 3 or args.eval_episodes <= 0:
        raise SystemExit("at least three seeds and positive eval episodes are required")
    if not 1 <= args.tasks_per_iteration <= len(META_TRAIN_TASKS):
        raise SystemExit("invalid tasks_per_iteration")
    args.output.mkdir(parents=True, exist_ok=True)

    results = []
    for variant, coefficient in VARIANTS.items():
        for seed in args.train_seeds:
            row = train_one_variant(variant, coefficient, seed, args)
            results.append(row)
            path = args.output / f"{variant}_seed_{seed}.json"
            path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")

    aggregate = {}
    for variant in VARIANTS:
        group = [r for r in results if r["variant"] == variant]
        frozen_rows = [x for r in group for x in r["frozen_unshaped_held_out"]]
        adapted_rows = [x for r in group for x in r["adapted_unshaped_held_out"]]
        aggregate[variant] = {
            "coefficient": VARIANTS[variant],
            "seeds": len(group),
            "meta_training_interactions": sum(r["environment_interactions_meta_training"] for r in group),
            "frozen_held_out": {
                key: metric_mean(frozen_rows, key)
                for key in ("survival_steps", "water_drunk", "failed_drink_attempts",
                            "water_distance_mean", "episode_return")
            },
            "adapted_held_out": {
                key: metric_mean(adapted_rows, key)
                for key in ("survival_steps", "water_drunk", "failed_drink_attempts",
                            "water_distance_mean", "episode_return")
            },
        }

    report = {
        "experiment": "Reptile PPO controlled potential-based water reward shaping",
        "protocol": "Run-65 meta-training schedule, fresh replay; same seeds/task schedule across variants",
        "configuration": vars(args) | {"output": str(args.output)},
        "variants": VARIANTS,
        "potential": "Phi(s)=-nearest-water-cell Manhattan distance/62; F=coefficient*(0.99*Phi(s')-Phi(s)); terminal Phi=0, truncation retains state potential",
        "evaluation": "All frozen and adapted held-out evaluations use the original unshaped environment; adaptation training uses its assigned variant",
        "aggregate": aggregate,
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
    }
    (args.output / "reward_shaping_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "variants": aggregate,
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

# [reptile-reward-shaping] controlled experiment trigger; no runtime behavior change.
