"""State-conditioned Reptile inner-PPO signal audit.

Fresh protocol-matched replay of Run 65. Records state-binned GAE and signed
PPO clipped-surrogate gradients w.r.t. the drink logit, then compares drink
probabilities on identical rollout states before/after inner and outer updates.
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

DRINK = 9


def thirst_bin(x):
    return "low_lt35" if x < 35 else ("mid_35_70" if x < 70 else "high_ge70")


def distance_bin(x):
    return "adjacent_le1" if x <= 1 else ("near_2_4" if x <= 4 else ("mid_5_10" if x <= 10 else "far_gt10"))


def key_for(t, d):
    return thirst_bin(t) + "__" + distance_bin(d)


def empty():
    return {
        "states": 0, "drink_actions": 0, "sum_drink_gae": 0.0,
        "positive_drink_gae": 0, "sum_drink_probability": 0.0,
        "sum_grad_all": 0.0, "sum_descent_all": 0.0,
        "sum_grad_drink": 0.0, "sum_descent_drink": 0.0,
        "probe_pairs": 0, "sum_p_before": 0.0, "sum_p_after": 0.0,
        "sum_logodds_delta": 0.0,
    }


def add_gradient(accs, thirst, distance, actions, advantages, probs, ratios, clip):
    keys = [key_for(t, d) for t, d in zip(thirst, distance)]
    active = np.where(advantages >= 0, ratios <= 1.0 + clip, ratios >= 1.0 - clip)
    onehot = (actions == DRINK).astype(np.float64)
    # d(PPO clipped loss)/d(drink logit); negative is the gradient-descent direction.
    grad = -advantages * ratios * active.astype(np.float64) * (onehot - probs)
    for i, key in enumerate(keys):
        a = accs[key]
        a["states"] += 1
        a["sum_drink_probability"] += float(probs[i])
        a["sum_grad_all"] += float(grad[i])
        a["sum_descent_all"] -= float(grad[i])
        if actions[i] == DRINK:
            a["drink_actions"] += 1
            a["sum_drink_gae"] += float(advantages[i])
            a["positive_drink_gae"] += int(advantages[i] > 0)
            a["sum_grad_drink"] += float(grad[i])
            a["sum_descent_drink"] -= float(grad[i])


def add_probe(accs, thirst, distance, before, after):
    eps = 1e-8
    for t, d, p0, p1 in zip(thirst, distance, before, after):
        a = accs[key_for(t, d)]
        p0 = float(np.clip(p0, eps, 1 - eps))
        p1 = float(np.clip(p1, eps, 1 - eps))
        a["probe_pairs"] += 1
        a["sum_p_before"] += p0
        a["sum_p_after"] += p1
        a["sum_logodds_delta"] += math.log(p1 / (1 - p1)) - math.log(p0 / (1 - p0))


def summarize(accs):
    out = {}
    for key, a in sorted(accs.items()):
        n, d, p = a["states"], a["drink_actions"], a["probe_pairs"]
        out[key] = {
            "state_count": n,
            "drink_action_count": d,
            "mean_drink_gae": a["sum_drink_gae"] / d if d else None,
            "positive_drink_gae_fraction": a["positive_drink_gae"] / d if d else None,
            "mean_drink_probability_on_rollout_states": a["sum_drink_probability"] / n if n else None,
            "mean_surrogate_gradient_wrt_drink_logit_all_actions": a["sum_grad_all"] / n if n else None,
            "mean_descent_direction_on_drink_logit_all_actions": a["sum_descent_all"] / n if n else None,
            "mean_surrogate_gradient_wrt_drink_logit_drink_samples": a["sum_grad_drink"] / d if d else None,
            "mean_descent_direction_on_drink_logit_drink_samples": a["sum_descent_drink"] / d if d else None,
            "probe_state_pairs": p,
            "mean_probability_before": a["sum_p_before"] / p if p else None,
            "mean_probability_after": a["sum_p_after"] / p if p else None,
            "mean_logodds_delta": a["sum_logodds_delta"] / p if p else None,
        }
    return out


class AuditCallback(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.rollouts = []
        self.observations = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        rb = self.model.rollout_buffer
        n = int(rb.buffer_size * rb.n_envs)
        obs = np.asarray(rb.observations).reshape((n,) + rb.observations.shape[2:]).astype(np.float32)
        actions = np.asarray(rb.actions).reshape(n, -1)[:, 0].astype(np.int64)
        adv = np.asarray(rb.advantages).reshape(-1).astype(np.float64)
        old_logp = np.asarray(rb.log_probs).reshape(-1).astype(np.float64)
        thirst = (obs[:, 1].astype(np.float64) + 1.0) * 50.0
        distance = (obs[:, 12].astype(np.float64) + 1.0) * 31.0
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.model.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.model.device)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(obs_t).distribution
            probs = dist.probs[:, DRINK].detach().cpu().numpy().astype(np.float64)
            new_logp = dist.log_prob(actions_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
        ratios = np.exp(np.clip(new_logp - old_logp, -30, 30))
        clip = float(self.model.clip_range(self.model._current_progress_remaining))
        raw = defaultdict(empty)
        add_gradient(raw, thirst, distance, actions, adv, probs, ratios, clip)
        normalized = (adv - adv.mean()) / (adv.std() + 1e-8)
        norm = defaultdict(empty)
        add_gradient(norm, thirst, distance, actions, normalized, probs, ratios, clip)
        self.rollouts.append({
            "rollout_index": len(self.rollouts) + 1,
            "transitions": n,
            "drink_actions": int((actions == DRINK).sum()),
            "raw_state_cells": summarize(raw),
            "normalized_state_cells": summarize(norm),
        })
        self.observations.append(obs.copy())


def eval_probs(model, observations, batch_size=512):
    values = []
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            batch = torch.as_tensor(observations[start:start + batch_size], dtype=torch.float32, device=model.device)
            p = model.policy.get_distribution(batch).distribution.probs[:, DRINK]
            values.extend(p.detach().cpu().numpy().astype(float).tolist())
    return np.asarray(values, dtype=np.float64)


def delta_metrics(before, after):
    result = {}
    for name in before:
        delta = (after[name].detach().cpu() - before[name].detach().cpu()).float()
        entry = {"l2": float(torch.linalg.vector_norm(delta).item())}
        if name.endswith("action_net.weight") and delta.ndim >= 2 and delta.shape[0] > DRINK:
            entry["drink_row_l2"] = float(torch.linalg.vector_norm(delta[DRINK]).item())
        if name.endswith("action_net.bias") and delta.numel() > DRINK:
            entry["drink_bias_delta_signed"] = float(delta.reshape(-1)[DRINK].item())
        result[name] = entry
    return result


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
        adapted_states, probe_items, task_rows = [], [], []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            env = make_env(task_config=task)
            task_seed = seed * 1_000_000 + outer_index * 1000 + task_index
            env.seed(task_seed)
            learner = make_ppo(env, task_seed)
            apply_policy_state(learner, meta_state)
            initial_state = clone_policy_state(learner)
            callback = AuditCallback()
            learner.learn(total_timesteps=args.inner_steps, callback=callback)
            adapted_state = clone_policy_state(learner)
            actual_steps = int(learner.num_timesteps)
            total_steps += actual_steps

            observations = np.concatenate(callback.observations, axis=0)
            thirst = (observations[:, 1].astype(np.float64) + 1.0) * 50.0
            distance = (observations[:, 12].astype(np.float64) + 1.0) * 31.0
            apply_policy_state(learner, initial_state)
            p_before = eval_probs(learner, observations)
            apply_policy_state(learner, adapted_state)
            p_after = eval_probs(learner, observations)
            probe = defaultdict(empty)
            add_probe(probe, thirst, distance, p_before, p_after)

            probe_items.append({
                "task_index": int(task_index), "observations": observations,
                "thirst": thirst, "distance": distance,
            })
            adapted_states.append(adapted_state)
            task_rows.append({
                "task_index": int(task_index),
                "task_config": task,
                "task_seed": int(task_seed),
                "actual_environment_steps": actual_steps,
                "rollouts": callback.rollouts,
                "adaptation_parameter_delta": delta_metrics(initial_state, adapted_state),
                "adaptation_state_conditioned_probe": summarize(probe),
            })
            env.close()
            del learner

        next_meta_state = reptile_outer_update(meta_state, adapted_states, args.meta_step_size)
        env_probe = make_env(task_config=META_TRAIN_TASKS[0])
        probe_model = make_ppo(env_probe, seed + outer_index + 700000)
        outer_probe_rows = []
        for item in probe_items:
            apply_policy_state(probe_model, meta_state)
            before = eval_probs(probe_model, item["observations"])
            apply_policy_state(probe_model, next_meta_state)
            after = eval_probs(probe_model, item["observations"])
            acc = defaultdict(empty)
            add_probe(acc, item["thirst"], item["distance"], before, after)
            outer_probe_rows.append({
                "task_index": item["task_index"],
                "outer_update_state_conditioned_effect": summarize(acc),
            })
        env_probe.close()
        del probe_model

        outer_rows.append({
            "outer_iteration": outer_index + 1,
            "selected_task_indices": selected,
            "tasks": task_rows,
            "meta_step_size": args.meta_step_size,
            "outer_meta_parameter_delta": delta_metrics(meta_state, next_meta_state),
            "outer_update_probe_effects": outer_probe_rows,
            "total_environment_steps": total_steps,
        })
        meta_state = next_meta_state

    return {
        "seed": seed,
        "outer_iterations": args.outer_iterations,
        "tasks_per_iteration": args.tasks_per_iteration,
        "inner_steps_per_task": args.inner_steps,
        "actual_pretraining_interactions": total_steps,
        "outer_iterations_detail": outer_rows,
        "checkpoints_saved": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--output", type=Path, default=Path("artifacts/run65_state_conditioned_inner_audit"))
    args = parser.parse_args()
    if args.outer_iterations <= 0 or args.inner_steps <= 0:
        raise SystemExit("outer iterations and inner steps must be positive")
    if not 1 <= args.tasks_per_iteration <= len(META_TRAIN_TASKS):
        raise SystemExit("invalid tasks_per_iteration")
    if len(args.train_seeds) < 3 or not 0 < args.meta_step_size <= 1:
        raise SystemExit("at least three seeds and valid meta step size are required")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "State-conditioned Reptile inner PPO signal and signed drink-logit effect",
        "source_protocol": "Run 65 train_reptile.py protocol; fresh instrumented replay",
        "meta_training_tasks": META_TRAIN_TASKS,
        "configuration": {
            "outer_iterations": args.outer_iterations,
            "tasks_per_iteration": args.tasks_per_iteration,
            "inner_steps_per_task": args.inner_steps,
            "meta_step_size": args.meta_step_size,
            "seeds": args.train_seeds,
        },
        "state_bins": {
            "thirst": ["low_lt35", "mid_35_70", "high_ge70"],
            "water_distance": ["adjacent_le1", "near_2_4", "mid_5_10", "far_gt10"],
        },
        "gradient_definition": (
            "Analytical per-transition derivative of the PPO clipped surrogate w.r.t. "
            "drink logit on rollout data before optimizer update; descent direction is "
            "the negative derivative. This is a rollout diagnostic, not exact minibatch traces."
        ),
        "probe_definition": (
            "Identical rollout observations compared before/after each inner adaptation, "
            "and before/after the actual Reptile outer update."
        ),
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "seed_results": [],
    }
    for seed in args.train_seeds:
        result = run_seed(seed, args)
        report["seed_results"].append(result)
        (args.output / f"state_conditioned_seed_{seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    report["total_environment_steps"] = sum(
        item["actual_pretraining_interactions"] for item in report["seed_results"]
    )
    (args.output / "state_conditioned_inner_audit_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "total_environment_steps": report["total_environment_steps"],
        "seed_steps": {str(x["seed"]): x["actual_pretraining_interactions"] for x in report["seed_results"]},
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
