"""Instrumented replay of the Run 65 Reptile inner loop.

Replays the original 16 x 4 x 2048 protocol for seeds 101/202/303.
No model checkpoints are saved or modified. The callback observes each completed
PPO rollout after GAE calculation and before the PPO optimizer update.
"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from train_reptile import (
    META_TRAIN_TASKS,
    apply_policy_state,
    clone_policy_state,
    make_env,
    make_ppo,
    reptile_outer_update,
)


def tensor_stats(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "positive_fraction": float((values > 0).mean()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def grad_metrics(loss, action_net):
    params = tuple(action_net.parameters())
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    weight_grad = grads[0] if grads else None
    bias_grad = grads[1] if len(grads) > 1 else None
    result = {
        "global_l2": float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads if g is not None)).item()) if any(g is not None for g in grads) else 0.0,
        "drink_logit_row_l2": None,
        "drink_bias_l2": None,
    }
    if weight_grad is not None and weight_grad.ndim >= 2 and weight_grad.shape[0] > 9:
        result["drink_logit_row_l2"] = float(torch.linalg.vector_norm(weight_grad[9]).item())
    if bias_grad is not None and bias_grad.numel() > 9:
        result["drink_bias_l2"] = float(torch.abs(bias_grad.reshape(-1)[9]).item())
    return result


class RolloutAuditCallback(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.rows = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        rb = self.model.rollout_buffer
        n = int(rb.buffer_size * rb.n_envs)
        obs_np = np.asarray(rb.observations).reshape((n,) + rb.observations.shape[2:])
        actions_np = np.asarray(rb.actions).reshape(n, -1)[:, 0].astype(np.int64)
        advantages_np = np.asarray(rb.advantages).reshape(-1).astype(np.float32)
        old_log_prob_np = np.asarray(rb.log_probs).reshape(-1).astype(np.float32)
        drink_mask_np = actions_np == 9
        row = {
            "rollout_index": len(self.rows) + 1,
            "transitions": n,
            "action_counts": {str(int(a)): int(c) for a, c in zip(*np.unique(actions_np, return_counts=True))},
            "drink_actions": int(drink_mask_np.sum()),
            "drink_gae_raw": tensor_stats(advantages_np[drink_mask_np]),
            "all_gae_raw": tensor_stats(advantages_np),
            "drink_gradient_raw_advantage": None,
            "drink_gradient_normalized_advantage": None,
            "mean_drink_probability_on_rollout_states": None,
        }
        if drink_mask_np.any():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.model.device)
            actions_t = torch.as_tensor(actions_np, dtype=torch.long, device=self.model.device)
            old_logp_t = torch.as_tensor(old_log_prob_np, dtype=torch.float32, device=self.model.device)
            adv_t = torch.as_tensor(advantages_np, dtype=torch.float32, device=self.model.device)
            mask_t = torch.as_tensor(drink_mask_np, dtype=torch.bool, device=self.model.device)
            with torch.enable_grad():
                _, log_prob_t, _ = self.model.policy.evaluate_actions(obs_t, actions_t)
                log_prob_t = log_prob_t.reshape(-1)
                ratio = torch.exp(log_prob_t - old_logp_t)
                clip_range = float(self.model.clip_range(self.model._current_progress_remaining))
                raw_selected = adv_t[mask_t]
                ratio_selected = ratio[mask_t]
                loss_raw = -torch.minimum(
                    raw_selected * ratio_selected,
                    raw_selected * torch.clamp(ratio_selected, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                row["drink_gradient_raw_advantage"] = grad_metrics(loss_raw, self.model.policy.action_net)
                normalized = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
                norm_selected = normalized[mask_t]
                loss_norm = -torch.minimum(
                    norm_selected * ratio_selected,
                    norm_selected * torch.clamp(ratio_selected, 1.0 - clip_range, 1.0 + clip_range),
                ).mean()
                row["drink_gradient_normalized_advantage"] = grad_metrics(loss_norm, self.model.policy.action_net)
                with torch.no_grad():
                    probs = self.model.policy.get_distribution(obs_t).distribution.probs
                    row["mean_drink_probability_on_rollout_states"] = float(probs[:, 9].mean().item())
        self.rows.append(row)


def state_delta_metrics(before, after):
    result = {}
    for name in before:
        delta = (after[name].detach().cpu() - before[name].detach().cpu()).float()
        entry = {"l2": float(torch.linalg.vector_norm(delta).item())}
        if name.endswith("action_net.weight") and delta.ndim >= 2 and delta.shape[0] > 9:
            entry["drink_row_l2"] = float(torch.linalg.vector_norm(delta[9]).item())
        if name.endswith("action_net.bias") and delta.numel() > 9:
            entry["drink_bias_abs"] = float(torch.abs(delta.reshape(-1)[9]).item())
        result[name] = entry
    return result


def run_seed(seed, args):
    rng = random.Random(seed)
    bootstrap_env = make_env(task_config=META_TRAIN_TASKS[0])
    bootstrap = make_ppo(bootstrap_env, seed)
    meta_state = clone_policy_state(bootstrap)
    bootstrap_env.close()
    del bootstrap

    outer_rows = []
    total_steps = 0
    for outer_index in range(args.outer_iterations):
        selected = rng.sample(range(len(META_TRAIN_TASKS)), args.tasks_per_iteration)
        task_states = []
        task_rows = []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            env = make_env(task_config=task)
            task_seed = seed * 1_000_000 + outer_index * 1000 + task_index
            env.seed(task_seed)
            learner = make_ppo(env, task_seed)
            apply_policy_state(learner, meta_state)
            initial_state = clone_policy_state(learner)
            callback = RolloutAuditCallback()
            learner.learn(total_timesteps=args.inner_steps, callback=callback)
            adapted_state = clone_policy_state(learner)
            actual_steps = int(learner.num_timesteps)
            total_steps += actual_steps
            task_states.append(adapted_state)
            task_rows.append({
                "task_index": int(task_index),
                "task_config": task,
                "task_seed": int(task_seed),
                "actual_environment_steps": actual_steps,
                "rollouts": callback.rows,
                "task_parameter_delta": state_delta_metrics(initial_state, adapted_state),
            })
            env.close()
            del learner
        next_meta_state = reptile_outer_update(meta_state, task_states, args.meta_step_size)
        meta_delta = state_delta_metrics(meta_state, next_meta_state)
        outer_rows.append({
            "outer_iteration": outer_index + 1,
            "selected_task_indices": selected,
            "tasks": task_rows,
            "meta_step_size": args.meta_step_size,
            "meta_parameter_delta": meta_delta,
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
    parser.add_argument("--output", type=Path, default=Path("artifacts/run65_inner_update_audit"))
    args = parser.parse_args()
    if args.outer_iterations <= 0 or args.inner_steps <= 0:
        raise SystemExit("outer iterations and inner steps must be positive")
    if args.tasks_per_iteration < 1 or args.tasks_per_iteration > len(META_TRAIN_TASKS):
        raise SystemExit("invalid tasks_per_iteration")
    if len(args.train_seeds) < 3 or not 0.0 < args.meta_step_size <= 1.0:
        raise SystemExit("at least three seeds and valid meta step size are required")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "Instrumented Reptile inner PPO updates and task contributions",
        "source_protocol": "Run 65 train_reptile.py protocol; fresh instrumented replay",
        "meta_training_tasks": META_TRAIN_TASKS,
        "configuration": {
            "outer_iterations": args.outer_iterations,
            "tasks_per_iteration": args.tasks_per_iteration,
            "inner_steps_per_task": args.inner_steps,
            "meta_step_size": args.meta_step_size,
            "seeds": args.train_seeds,
        },
        "instrumentation": {
            "action_9_is_drink": True,
            "rollout_callback_timing": "after GAE computation, before PPO optimizer update",
            "gradient": "PPO clipped policy surrogate restricted to sampled action-9 transitions; raw and rollout-normalized advantages; action-head gradient norms",
            "outer_contribution": "per-task adapted-minus-meta parameter deltas and exact Reptile mean meta delta",
        },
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
        (args.output / f"inner_update_seed_{seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    report["total_environment_steps"] = sum(x["actual_pretraining_interactions"] for x in report["seed_results"])
    (args.output / "inner_update_audit_summary.json").write_text(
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
