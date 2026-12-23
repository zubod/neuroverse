"""Instrument actual SB3 PPO minibatch normalization, action-state sampling,
and reward-component attribution during a fresh Run-65-protocol Reptile replay.

The callback runs before each PPO train() call. It snapshots the exact NumPy
permutations SB3 will consume for minibatches, restoring RNG state afterward,
so diagnostic sampling does not perturb training. Gradient estimates use the
pre-update policy snapshot and are explicitly not exact optimizer gradients.
No checkpoints are written.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from train_reptile import (
    META_TRAIN_TASKS,
    apply_policy_state,
    clone_policy_state,
    make_env,
    make_ppo,
    reptile_outer_update,
)
from environment import WORLD_SIZE

DRINK = 9
COMPONENTS = (
    "need_relief", "survival_bonus", "exploration",
    "invalid_action", "clipped_reward", "terminal_penalty",
)


def thirst_bin(x):
    # Thirst is continuous; tolerate only float32 decode noise at exact cut points.
    value = float(x)
    epsilon = 1e-4
    return "low_lt35" if value < 35.0 - epsilon else ("mid_35_70" if value < 70.0 - epsilon else "high_ge70")


def distance_bin(x):
    # Water distance is an integer Manhattan metric encoded in float32 observations.
    # Decode noise can turn exactly 1 into 1.0000009; round only after verifying
    # the value is within float32 tolerance of an integer.
    distance = float(x)
    nearest = int(round(distance))
    if not math.isfinite(distance) or abs(distance - nearest) > 1e-4:
        raise ValueError(f"Expected integer Manhattan water distance, got {distance!r}")
    return "adjacent_le1" if nearest <= 1 else ("near_2_4" if nearest <= 4 else ("mid_5_10" if nearest <= 10 else "far_gt10"))


def cell_key(t, d):
    return thirst_bin(t) + "__" + distance_bin(d)


def empty():
    return {
        "states": 0, "drink_actions": 0, "successful_drinks": 0,
        "failed_drinks": 0, "action_counts": [0] * 10,
        "sum_drink_gae": 0.0, "positive_drink_gae": 0,
        "sum_drink_probability": 0.0,
        "sum_reward": 0.0,
        "reward_components": {k: 0.0 for k in COMPONENTS},
        "sum_counterfactual_reward_without_invalid": 0.0,
        "sum_raw_descent": 0.0, "sum_minibatch_norm_descent": 0.0,
        "minibatch_samples": 0, "minibatch_positive_advantage": 0,
        "drink_minibatch_samples": 0, "drink_minibatch_positive_advantage": 0,
        "sum_drink_minibatch_advantage": 0.0,
        "sum_drink_minibatch_norm_advantage": 0.0,
    }


def summarize(acc):
    out = {}
    for key, a in sorted(acc.items()):
        n = a["states"]
        d = a["drink_actions"]
        m = a["minibatch_samples"]
        md = a["drink_minibatch_samples"]
        out[key] = {
            "state_transitions": n,
            "action_counts": a["action_counts"],
            "drink_actions": d,
            "drink_action_rate": d / n if n else None,
            "successful_drinks": a["successful_drinks"],
            "failed_drinks": a["failed_drinks"],
            "mean_drink_gae_raw": a["sum_drink_gae"] / d if d else None,
            "positive_drink_gae_raw_fraction": a["positive_drink_gae"] / d if d else None,
            "mean_drink_probability": a["sum_drink_probability"] / n if n else None,
            "mean_drink_reward": a["sum_reward"] / d if d else None,
            "mean_drink_reward_components": {
                k: v / d if d else None for k, v in a["reward_components"].items()
            },
            "mean_drink_reward_without_invalid_penalty_counterfactual":
                a["sum_counterfactual_reward_without_invalid"] / d if d else None,
            "raw_advantage_descent_sum_all_actions": a["sum_raw_descent"],
            "minibatch_normalized_advantage_descent_sum_all_actions": a["sum_minibatch_norm_descent"],
            "minibatch_transition_samples_across_epochs": m,
            "positive_minibatch_normalized_advantage_fraction_all_actions":
                a["minibatch_positive_advantage"] / m if m else None,
            "drink_samples_across_minibatch_epochs": md,
            "positive_minibatch_normalized_advantage_fraction_drink_samples":
                a["drink_minibatch_positive_advantage"] / md if md else None,
            "mean_drink_advantage_repeated_in_minibatches":
                a["sum_drink_minibatch_advantage"] / md if md else None,
            "mean_drink_minibatch_normalized_advantage":
                a["sum_drink_minibatch_norm_advantage"] / md if md else None,
        }
    return out


class MechanicsCallback(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.rollouts = []
        self._step_components = []
        self._step_success = []
        self._step_actions = []
        self._step_rewards = []
        # Per-environment cumulative episode counters. Preserve these across
        # rollout boundaries; reset only when the environment ends an episode.
        self._component_previous = {}

    def _on_step(self):
        infos = self.locals["infos"]
        actions = np.asarray(self.locals["actions"]).reshape(-1)
        # BaseCallback locals do not expose the algorithm's _last_obs.
        # During collect_rollouts, model._last_obs is the raw pre-action
        # VecEnv observation and is inserted into RolloutBuffer for this action.
        raw_obs = np.asarray(self.model._last_obs, dtype=np.float32).reshape(len(actions), -1)
        rewards = np.asarray(self.locals["rewards"]).reshape(-1)
        dones = np.asarray(self.locals["dones"]).reshape(-1)
        for i, info in enumerate(infos):
            current = info.get("reward_components", {})
            previous = self._component_previous.get(i, {k: 0.0 for k in COMPONENTS})
            delta = {k: float(current.get(k, 0.0)) - float(previous.get(k, 0.0)) for k in COMPONENTS}
            # Reconstruct the reward with the invalid-action penalty removed,
            # retaining the original clipping and terminal penalty.
            raw_without_invalid = (
                delta["need_relief"] + delta["survival_bonus"] + delta["exploration"]
            )
            cf_reward = float(np.clip(raw_without_invalid, -0.1, 0.1)) + delta["terminal_penalty"]
            current_water = float(info.get("water_drunk", 0))
            previous_water = float(previous.get("_water_drunk", 0))
            water_delta = current_water - previous_water
            if water_delta < -1e-8:
                raise RuntimeError("cumulative water counter decreased without an episode reset")
            success = int(water_delta > 1e-8)
            # The observation's water-distance channel points to _water_target(),
            # while the environment accepts drinking at ANY water cell. These
            # are different quantities. Validate success against true nearest
            # water-cell distance reconstructed from the same raw pre-action obs.
            x = int(round((float(raw_obs[i, 3]) + 1.0) * 0.5 * (WORLD_SIZE - 1)))
            y = int(round((float(raw_obs[i, 4]) + 1.0) * 0.5 * (WORLD_SIZE - 1)))
            env = self.training_env.envs[i].unwrapped
            true_water_distance = min(
                abs(wx - x) + abs(wy - y) for wx, wy in env._water_cells()
            )
            # The observation channel is encoded from the same nearest-cell
            # metric. Assert the invariant before assigning a state bin later.
            observed_water_distance = (float(raw_obs[i, 12]) + 1.0) * (WORLD_SIZE - 1)
            if abs(observed_water_distance - true_water_distance) > 1e-4:
                raise RuntimeError(
                    "water-distance observation disagrees with nearest-cell geometry: "
                    f"observed={observed_water_distance:.6f}, true={true_water_distance}, "
                    f"position={(x, y)}"
                )
            if success and (int(actions[i]) != DRINK or true_water_distance > 1):
                raise RuntimeError(
                    "water-counter increment did not match a valid adjacent drink action: "
                    f"action={int(actions[i])}, true_distance={true_water_distance}"
                )
            self._step_components.append(delta)
            self._step_success.append(success)
            self._step_actions.append(int(actions[i]))
            self._step_rewards.append({
                "reward": float(rewards[i]),
                "counterfactual_reward_without_invalid": cf_reward,
                "obs": raw_obs[i].astype(np.float32).tolist(),
                "true_water_distance": int(true_water_distance),
                "action": int(actions[i]),
            })
            if dones[i]:
                self._component_previous[i] = {**{k: 0.0 for k in COMPONENTS}, "_water_drunk": 0.0}
            else:
                self._component_previous[i] = {
                    **{k: float(current.get(k, 0.0)) for k in COMPONENTS},
                    "_water_drunk": float(info.get("water_drunk", 0)),
                }
        return True

    def _on_rollout_end(self):
        rb = self.model.rollout_buffer
        n = int(rb.buffer_size * rb.n_envs)
        buffer_obs = np.asarray(rb.observations).reshape((n,) + rb.observations.shape[2:]).astype(np.float32)
        obs = np.asarray([step["obs"] for step in self._step_rewards], dtype=np.float32)
        if obs.shape != buffer_obs.shape or not np.allclose(obs, buffer_obs, rtol=0.0, atol=1e-7):
            max_error = float(np.max(np.abs(obs - buffer_obs))) if obs.shape == buffer_obs.shape else None
            raise RuntimeError(
                f"raw callback observations do not align with RolloutBuffer: "
                f"callback_shape={obs.shape}, buffer_shape={buffer_obs.shape}, max_abs_error={max_error}"
            )
        actions = np.asarray(rb.actions).reshape(n, -1)[:, 0].astype(np.int64)
        callback_actions = np.asarray(self._step_actions, dtype=np.int64)
        if callback_actions.shape != actions.shape or not np.array_equal(callback_actions, actions):
            mismatch = np.flatnonzero(callback_actions != actions) if callback_actions.shape == actions.shape else []
            raise RuntimeError(
                "callback actions do not align with RolloutBuffer actions: "
                f"callback_shape={callback_actions.shape}, buffer_shape={actions.shape}, "
                f"first_mismatches={mismatch[:10].tolist() if len(mismatch) else 'shape mismatch'}"
            )
        advantages = np.asarray(rb.advantages).reshape(-1).astype(np.float64)
        old_logp = np.asarray(rb.log_probs).reshape(-1).astype(np.float64)
        if len(self._step_components) != n or len(self._step_rewards) != n:
            raise RuntimeError(f"callback/rollout alignment mismatch: {len(self._step_components)} vs {n}")

        thirst = (obs[:, 1].astype(np.float64) + 1.0) * 50.0
        distance = (obs[:, 12].astype(np.float64) + 1.0) * 31.0
        keys = [cell_key(t, d) for t, d in zip(thirst, distance)]
        successful_indices = np.flatnonzero(np.asarray(self._step_success, dtype=np.int64))
        for index in successful_indices:
            if not keys[int(index)].endswith("__adjacent_le1"):
                raise RuntimeError(
                    "a validated successful drink was assigned to a non-adjacent state bin: "
                    f"key={keys[int(index)]}, decoded_distance={distance[int(index)]}, "
                    f"true_distance={self._step_rewards[int(index)]['true_water_distance']}"
                )
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.model.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.model.device)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(obs_t).distribution
            probs = dist.probs.detach().cpu().numpy().astype(np.float64)
            logp = dist.log_prob(actions_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
        ratios = np.exp(np.clip(logp - old_logp, -30, 30))
        if not np.all(np.isfinite(ratios)):
            raise RuntimeError("non-finite PPO ratios in pre-update snapshot")

        acc = defaultdict(empty)
        for i, key in enumerate(keys):
            a = acc[key]
            action = int(actions[i])
            step = self._step_rewards[i]
            comp = self._step_components[i]
            a["states"] += 1
            a["action_counts"][action] += 1
            a["sum_drink_probability"] += float(probs[i, DRINK])
            if action == DRINK:
                a["drink_actions"] += 1
                a["successful_drinks"] += self._step_success[i]
                a["failed_drinks"] += 1 - self._step_success[i]
                a["sum_drink_gae"] += float(advantages[i])
                a["positive_drink_gae"] += int(advantages[i] > 0)
                a["sum_reward"] += step["reward"]
                a["sum_counterfactual_reward_without_invalid"] += step["counterfactual_reward_without_invalid"]
                for name in COMPONENTS:
                    a["reward_components"][name] += comp[name]

        # SB3 PPO uses np.random.permutation once per epoch in RolloutBuffer.get.
        # Reproduce those exact minibatch partitions, then restore RNG so train()
        # consumes the same permutations. Normalization uses torch.std's
        # unbiased sample standard deviation (ddof=1).
        rng_state = np.random.get_state()
        minibatch_rows = []
        try:
            batch_size = int(self.model.batch_size)
            epochs = int(self.model.n_epochs)
            for epoch in range(epochs):
                permutation = np.random.permutation(n)
                for start in range(0, n, batch_size):
                    idx = permutation[start:start + batch_size]
                    adv_batch = advantages[idx]
                    if self.model.normalize_advantage and len(idx) > 1:
                        norm_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std(ddof=1) + 1e-8)
                    else:
                        norm_batch = adv_batch.copy()
                    # At rollout-end, policy parameters are still the collection
                    # snapshot, so ratio is approximately one. This is a
                    # pre-update analytical descent-direction estimate.
                    onehot = (actions[idx] == DRINK).astype(np.float64)
                    p = probs[idx, DRINK]
                    raw_descent = advantages[idx] * (onehot - p)
                    norm_descent = norm_batch * (onehot - p)
                    for j, index in enumerate(idx):
                        a = acc[keys[int(index)]]
                        a["sum_raw_descent"] += float(raw_descent[j])
                        a["sum_minibatch_norm_descent"] += float(norm_descent[j])
                        a["minibatch_samples"] += 1
                        a["minibatch_positive_advantage"] += int(norm_batch[j] > 0)
                        if actions[index] == DRINK:
                            a["drink_minibatch_samples"] += 1
                            a["drink_minibatch_positive_advantage"] += int(norm_batch[j] > 0)
                            a["sum_drink_minibatch_advantage"] += float(advantages[index])
                            a["sum_drink_minibatch_norm_advantage"] += float(norm_batch[j])
                    minibatch_rows.append({
                        "epoch": epoch + 1, "batch_index": start // batch_size,
                        "batch_size": len(idx), "advantage_mean": float(adv_batch.mean()),
                        "advantage_std": float(adv_batch.std(ddof=1)) if len(idx) > 1 else 0.0,
                        "normalized_advantage_mean": float(norm_batch.mean()),
                        "normalized_advantage_std": float(norm_batch.std(ddof=1)) if len(idx) > 1 else 0.0,
                    })
        finally:
            np.random.set_state(rng_state)

        self.rollouts.append({
            "rollout_index": len(self.rollouts) + 1,
            "transitions": n,
            "drink_actions": int((actions == DRINK).sum()),
            "policy_ratio_max_abs_error_from_one": float(np.max(np.abs(ratios - 1.0))),
            "minibatches": minibatch_rows,
            "state_cells": summarize(acc),
        })
        # Do not clear _component_previous here: episodes routinely span
        # multiple rollouts. _on_step resets each environment's counters only
        # after dones[i] is true, so the next auto-reset episode starts at zero.
        self._step_components = []
        self._step_success = []
        self._step_actions = []
        self._step_rewards = []


def run_seed(seed, args):
    rng = random.Random(seed)
    env0 = make_env(task_config=META_TRAIN_TASKS[0])
    model0 = make_ppo(env0, seed)
    meta_state = clone_policy_state(model0)
    env0.close()
    del model0
    outer_rows = []
    total_steps = 0

    for outer_index in range(args.outer_iterations):
        selected = rng.sample(range(len(META_TRAIN_TASKS)), args.tasks_per_iteration)
        adapted_states, task_rows = [], []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            env = make_env(task_config=task)
            task_seed = seed * 1_000_000 + outer_index * 1000 + task_index
            env.seed(task_seed)
            learner = make_ppo(env, task_seed)
            apply_policy_state(learner, meta_state)
            initial_state = clone_policy_state(learner)
            callback = MechanicsCallback()
            learner.learn(total_timesteps=args.inner_steps, callback=callback)
            adapted_state = clone_policy_state(learner)
            actual_steps = int(learner.num_timesteps)
            total_steps += actual_steps
            task_rows.append({
                "task_index": int(task_index),
                "task_seed": int(task_seed),
                "actual_environment_steps": actual_steps,
                "rollouts": callback.rollouts,
            })
            adapted_states.append(adapted_state)
            env.close()
            del learner
        meta_state = reptile_outer_update(meta_state, adapted_states, args.meta_step_size)
        outer_rows.append({
            "outer_iteration": outer_index + 1,
            "selected_task_indices": selected,
            "tasks": task_rows,
            "total_environment_steps": total_steps,
        })
    return {
        "seed": seed,
        "outer_iterations": args.outer_iterations,
        "tasks_per_iteration": args.tasks_per_iteration,
        "inner_steps_per_task": args.inner_steps,
        "actual_pretraining_interactions": total_steps,
        "outer_iterations_detail": outer_rows,
        "checkpoints_saved": False,
    }


def aggregate_seed(seed_result):
    acc = defaultdict(empty)
    rollouts = 0
    transitions = 0
    drink_actions = 0
    max_ratio_error = 0.0
    for outer in seed_result["outer_iterations_detail"]:
        for task in outer["tasks"]:
            for rollout in task["rollouts"]:
                rollouts += 1
                transitions += rollout["transitions"]
                drink_actions += rollout["drink_actions"]
                max_ratio_error = max(max_ratio_error, rollout["policy_ratio_max_abs_error_from_one"])
                for key, row in rollout["state_cells"].items():
                    a = acc[key]
                    for name in (
                        "states", "drink_actions", "successful_drinks", "failed_drinks",
                        "sum_drink_gae", "positive_drink_gae", "sum_drink_probability",
                        "sum_reward", "sum_counterfactual_reward_without_invalid",
                        "sum_raw_descent", "sum_minibatch_norm_descent", "minibatch_samples",
                        "minibatch_positive_advantage", "drink_minibatch_samples",
                        "drink_minibatch_positive_advantage", "sum_drink_minibatch_advantage",
                        "sum_drink_minibatch_norm_advantage",
                    ):
                        # Convert summarized means back to totals where required.
                        if name == "sum_drink_gae":
                            value = (row["mean_drink_gae_raw"] or 0.0) * row["drink_actions"]
                        elif name == "positive_drink_gae":
                            value = (row["positive_drink_gae_raw_fraction"] or 0.0) * row["drink_actions"]
                        elif name == "sum_drink_probability":
                            value = (row["mean_drink_probability"] or 0.0) * row["state_transitions"]
                        elif name == "sum_reward":
                            value = (row["mean_drink_reward"] or 0.0) * row["drink_actions"]
                        elif name == "sum_counterfactual_reward_without_invalid":
                            value = (row["mean_drink_reward_without_invalid_penalty_counterfactual"] or 0.0) * row["drink_actions"]
                        elif name == "sum_raw_descent":
                            value = row["raw_advantage_descent_sum_all_actions"]
                        elif name == "sum_minibatch_norm_descent":
                            value = row["minibatch_normalized_advantage_descent_sum_all_actions"]
                        elif name == "minibatch_samples":
                            value = row["minibatch_transition_samples_across_epochs"]
                        elif name == "minibatch_positive_advantage":
                            value = (row["positive_minibatch_normalized_advantage_fraction_all_actions"] or 0.0) * row["minibatch_transition_samples_across_epochs"]
                        elif name == "drink_minibatch_samples":
                            value = row["drink_samples_across_minibatch_epochs"]
                        elif name == "drink_minibatch_positive_advantage":
                            value = (row["positive_minibatch_normalized_advantage_fraction_drink_samples"] or 0.0) * row["drink_samples_across_minibatch_epochs"]
                        elif name == "sum_drink_minibatch_advantage":
                            value = (row["mean_drink_advantage_repeated_in_minibatches"] or 0.0) * row["drink_samples_across_minibatch_epochs"]
                        elif name == "sum_drink_minibatch_norm_advantage":
                            value = (row["mean_drink_minibatch_normalized_advantage"] or 0.0) * row["drink_samples_across_minibatch_epochs"]
                        elif name == "states":
                            value = row["state_transitions"]
                        else:
                            value = row[name]
                        a[name] += value
                    for i, count in enumerate(row["action_counts"]):
                        a["action_counts"][i] += count
                    for name, value in row["mean_drink_reward_components"].items():
                        if value is not None:
                            a["reward_components"][name] += value * row["drink_actions"]
    return {
        "seed": seed_result["seed"],
        "rollouts": rollouts,
        "transitions": transitions,
        "drink_actions": drink_actions,
        "max_policy_ratio_abs_error_from_one": max_ratio_error,
        "state_cells": summarize(acc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--output", type=Path, default=Path("artifacts/run65_ppo_mechanics_audit"))
    args = parser.parse_args()
    if args.outer_iterations <= 0 or args.inner_steps <= 0:
        raise SystemExit("outer iterations and inner steps must be positive")
    if not 1 <= args.tasks_per_iteration <= len(META_TRAIN_TASKS):
        raise SystemExit("invalid tasks_per_iteration")
    if len(args.train_seeds) < 3 or not 0 < args.meta_step_size <= 1:
        raise SystemExit("at least three seeds and valid meta step size are required")
    args.output.mkdir(parents=True, exist_ok=True)

    seed_results = []
    aggregate = []
    for seed in args.train_seeds:
        result = run_seed(seed, args)
        seed_results.append(result)
        summary = aggregate_seed(result)
        aggregate.append(summary)
        (args.output / f"ppo_mechanics_seed_{seed}.json").write_text(
            json.dumps({"seed_result": result, "aggregate": summary}, ensure_ascii=False), encoding="utf-8"
        )
    report = {
        "experiment": "Reptile PPO minibatch normalization, action-state distribution, and reward-component audit",
        "source_protocol": "Fresh instrumented replay of Run 65 train_reptile.py protocol; not bit-identical replay",
        "configuration": {
            "outer_iterations": args.outer_iterations,
            "tasks_per_iteration": args.tasks_per_iteration,
            "inner_steps_per_task": args.inner_steps,
            "meta_step_size": args.meta_step_size,
            "seeds": args.train_seeds,
            "ppo_batch_size": 64,
            "ppo_epochs": 5,
            "ppo_normalize_advantage": True,
        },
        "minibatch_method": (
            "Reproduces the exact NumPy minibatch permutations SB3 RolloutBuffer.get will consume, "
            "restoring RNG state before PPO train(). Advantage normalization is calculated per "
            "minibatch with sample standard deviation. Gradient direction is analytical on the "
            "pre-update rollout policy snapshot, not an exact post-update minibatch optimizer trace."
        ),
        "distance_semantics": (
            "State-cell distance is the policy-observed distance to _water_target(). "
            "Drink-success validation independently uses true Manhattan distance to the nearest "
            "water cell reconstructed from the raw pre-action observation and environment water cells. "
            "Raw callback observations are asserted equal to RolloutBuffer observations."
        ),
        "reward_method": (
            "Per-step cumulative reward-component deltas are attributed to the pre-action state/action. "
            "Counterfactual removes only invalid_action before reward clipping; value estimates are not "
            "retrained, so this is immediate reward attribution, not a counterfactual PPO training run."
        ),
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "total_environment_steps": sum(x["actual_pretraining_interactions"] for x in seed_results),
        "seed_aggregates": aggregate,
    }
    (args.output / "ppo_mechanics_audit_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "total_environment_steps": report["total_environment_steps"],
        "seeds": {str(x["seed"]): x["actual_pretraining_interactions"] for x in seed_results},
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

# Authorized full Run 65 protocol replay: strict geometry and action-buffer alignment assertions are enabled.
