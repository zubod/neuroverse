"""Exact deterministic replay of DAgger-initialized MaskablePPO Reptile.

Replays the Run #357 outer loop in memory, verifies each task-adapted policy
and each outer meta-state against the immutable source artifact hashes, and
records task-specific parameter/action-preference changes. No checkpoints are
written or modified and no model is promoted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from stable_baselines3.common.utils import set_random_seed
from sb3_contrib import MaskablePPO

from diagnose_maskable_ppo_v2_action_preferences import build_probes, audit_model
from train_maskable_reptile_v2 import (
    META_ENVS_DEFAULT,
    load_dagger_round3_initialization,
)
from train_maskable_ppo_v2 import (
    configure_determinism,
    make_maskable_ppo,
    policy_state_sha256,
)
from train_maskable_transfer import make_env
from train_maskable_reptile_v2 import (
    apply_policy_state,
    clone_policy_state,
    reptile_outer_update,
)
from train_transfer import META_TRAIN_TASKS


def state_hash(state):
    return hashlib.sha256(
        b"".join(
            name.encode("utf-8") + value.detach().cpu().contiguous().numpy().tobytes()
            for name, value in sorted(state.items())
        )
    ).hexdigest()


def parameter_metrics(before, after):
    actor_prefixes = ("mlp_extractor.policy_net.", "action_net.")
    critic_prefixes = ("mlp_extractor.value_net.", "value_net.")
    def group(prefixes):
        names = [n for n in before if n.startswith(prefixes)]
        delta = torch.cat([(after[n].detach().cpu().float() - before[n].detach().cpu().float()).reshape(-1) for n in names])
        base = torch.cat([before[n].detach().cpu().float().reshape(-1) for n in names])
        return {
            "parameter_count": int(base.numel()),
            "delta_l2": float(torch.linalg.vector_norm(delta).item()),
            "base_l2": float(torch.linalg.vector_norm(base).item()),
            "relative_delta_l2": float((torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(base) + 1e-12)).item()),
        }
    drink_weight = after["action_net.weight"].detach().cpu().float()[9] - before["action_net.weight"].detach().cpu().float()[9]
    move_rows = after["action_net.weight"].detach().cpu().float()[:8] - before["action_net.weight"].detach().cpu().float()[:8]
    drink_bias = after["action_net.bias"].detach().cpu().float()[9] - before["action_net.bias"].detach().cpu().float()[9]
    return {
        "actor": group(actor_prefixes),
        "critic": group(critic_prefixes),
        "drink_action_head_weight_delta_l2": float(torch.linalg.vector_norm(drink_weight).item()),
        "drink_action_head_bias_delta": float(drink_bias.item()),
        "mean_movement_action_head_weight_delta_l2": float(torch.linalg.vector_norm(move_rows, dim=1).mean().item()),
        "policy_first_layer_weight_delta_l2": float(torch.linalg.vector_norm(
            after["mlp_extractor.policy_net.0.weight"].detach().cpu().float()
            - before["mlp_extractor.policy_net.0.weight"].detach().cpu().float()
        ).item()),
    }


def preference_metrics(row):
    return {
        "high_thirst_drink_p": row["mean_p_drink_when_thirst_high"]["mean"],
        "low_thirst_drink_p": row["mean_p_drink_when_thirst_low"]["mean"],
        "high_minus_low_thirst_drink_contrast": (
            row["mean_p_drink_when_thirst_high"]["mean"]
            - row["mean_p_drink_when_thirst_low"]["mean"]
        ),
        "high_hunger_eat_p": row["mean_p_eat_when_hunger_high"]["mean"],
        "teacher_argmax_agreement": row["teacher_argmax_agreement"]["mean"],
        "mean_entropy": row["mean_entropy"]["mean"],
        "argmax_action_counts": row["argmax_action_counts"],
        "drink_by_thirst_and_water_distance": row["p_drink_by_thirst_and_water_distance"],
    }


def run_seed(seed, dagger_seed, expected_seed, dagger_root, probes, args):
    rng = random.Random(int(seed))
    set_random_seed(int(seed) + 50_000, using_cuda=False)
    dagger_checkpoint, dagger_state_hash, dagger_zip_hash = load_dagger_round3_initialization(
        dagger_root, int(dagger_seed)
    )
    if dagger_state_hash != expected_seed["dagger_initialization_policy_state_sha256"]:
        raise RuntimeError(f"DAgger policy hash mismatch for Reptile seed {seed}")
    if dagger_zip_hash != expected_seed["dagger_initialization_checkpoint_sha256"]:
        raise RuntimeError(f"DAgger checkpoint hash mismatch for Reptile seed {seed}")
    bootstrap = MaskablePPO.load(str(dagger_checkpoint), device="cpu")
    meta_state = clone_policy_state(bootstrap)
    del bootstrap

    task_schedule = []
    while len(task_schedule) < args.outer_iterations * args.tasks_per_iteration:
        permutation = list(range(len(META_TRAIN_TASKS)))
        rng.shuffle(permutation)
        task_schedule.extend(permutation)
    visit_counts = [task_schedule.count(index) for index in range(len(META_TRAIN_TASKS))]
    if len(set(visit_counts)) != 1:
        raise RuntimeError(f"balanced task schedule mismatch: {visit_counts}")
    for start in range(0, len(task_schedule), args.tasks_per_iteration):
        batch = task_schedule[start:start + args.tasks_per_iteration]
        if len(batch) != args.tasks_per_iteration or len(set(batch)) != len(batch):
            raise RuntimeError(f"invalid balanced task batch: {batch}")

    expected_history = expected_seed["reptile_outer_history"]
    if len(expected_history) != args.outer_iterations:
        raise RuntimeError("source artifact outer-history length does not match replay protocol")

    outer_rows = []
    total_steps = 0
    exact_task_hashes = 0
    task_hash_checks = 0
    exact_meta_hashes = 0
    meta_hash_checks = 0

    for outer_index in range(args.outer_iterations):
        start = outer_index * args.tasks_per_iteration
        selected = task_schedule[start:start + args.tasks_per_iteration]
        expected_outer = expected_history[outer_index]
        if selected != expected_outer["task_indices"]:
            raise RuntimeError(
                f"task schedule mismatch for seed {seed}, outer {outer_index + 1}: "
                f"{selected} != {expected_outer['task_indices']}"
            )
        adapted_states = []
        task_rows = []
        for task_index in selected:
            task = META_TRAIN_TASKS[task_index]
            task_seed = int(seed) * 1_000_000 + outer_index * 1000 + task_index
            set_random_seed(task_seed + 50_000, using_cuda=False)
            env = make_env(task_config=task, n_envs=args.meta_envs)
            env.seed(task_seed)
            learner = make_maskable_ppo(
                env, task_seed + 50_000,
                ent_coef=0.005, target_kl=0.03,
            )
            apply_policy_state(learner, meta_state)
            initial_state = clone_policy_state(learner)
            before_preferences = preference_metrics(audit_model(learner, probes))
            learner.learn(total_timesteps=args.inner_steps)
            actual_steps = int(learner.num_timesteps)
            if actual_steps != args.inner_steps:
                raise RuntimeError(
                    f"inner-step mismatch seed={seed} outer={outer_index + 1} "
                    f"task={task_index}: {actual_steps}"
                )
            adapted_state = clone_policy_state(learner)
            adapted_hash = policy_state_sha256(learner)
            expected_task = next(
                row for row in expected_outer["task_records"]
                if int(row["task_index"]) == int(task_index)
            )
            task_hash_checks += 1
            task_hash_match = adapted_hash == expected_task["adapted_policy_state_sha256"]
            exact_task_hashes += int(task_hash_match)
            after_preferences = preference_metrics(audit_model(learner, probes))
            task_rows.append({
                "task_index": int(task_index),
                "task_config": task,
                "task_seed": int(task_seed),
                "actual_inner_steps": actual_steps,
                "adapted_policy_state_sha256": adapted_hash,
                "expected_policy_state_sha256": expected_task["adapted_policy_state_sha256"],
                "task_policy_hash_match": task_hash_match,
                "parameter_delta_from_outer_initialization": parameter_metrics(initial_state, adapted_state),
                "fixed_probe_preferences_before": before_preferences,
                "fixed_probe_preferences_after": after_preferences,
                "fixed_probe_preference_delta": {
                    "high_thirst_drink_p": after_preferences["high_thirst_drink_p"] - before_preferences["high_thirst_drink_p"],
                    "low_thirst_drink_p": after_preferences["low_thirst_drink_p"] - before_preferences["low_thirst_drink_p"],
                    "thirst_contrast": after_preferences["high_minus_low_thirst_drink_contrast"] - before_preferences["high_minus_low_thirst_drink_contrast"],
                    "high_hunger_eat_p": after_preferences["high_hunger_eat_p"] - before_preferences["high_hunger_eat_p"],
                    "teacher_argmax_agreement": after_preferences["teacher_argmax_agreement"] - before_preferences["teacher_argmax_agreement"],
                    "mean_entropy": after_preferences["mean_entropy"] - before_preferences["mean_entropy"],
                },
            })
            adapted_states.append(adapted_state)
            total_steps += actual_steps
            env.close()
            del learner

        meta_state = reptile_outer_update(meta_state, adapted_states, args.meta_step_size)
        meta_hash = state_hash(meta_state)
        expected_meta_hash = expected_outer["meta_policy_state_sha256"]
        meta_hash_checks += 1
        meta_match = meta_hash == expected_meta_hash
        exact_meta_hashes += int(meta_match)
        outer_rows.append({
            "outer_iteration": outer_index + 1,
            "task_indices": [int(x) for x in selected],
            "tasks": task_rows,
            "meta_step_size": args.meta_step_size,
            "meta_policy_state_sha256": meta_hash,
            "expected_meta_policy_state_sha256": expected_meta_hash,
            "meta_policy_hash_match": meta_match,
            "total_environment_steps": total_steps,
        })

    return {
        "seed": int(seed),
        "dagger_initialization_seed": int(dagger_seed),
        "dagger_checkpoint_sha256": dagger_zip_hash,
        "dagger_policy_state_sha256": dagger_state_hash,
        "task_visits_by_meta_task": {str(i): int(n) for i, n in enumerate(visit_counts)},
        "actual_pretraining_interactions": total_steps,
        "task_policy_hash_matches": exact_task_hashes,
        "task_policy_hash_checks": task_hash_checks,
        "meta_policy_hash_matches": exact_meta_hashes,
        "meta_policy_hash_checks": meta_hash_checks,
        "exact_replay_verified": (
            exact_task_hashes == task_hash_checks and exact_meta_hashes == meta_hash_checks
        ),
        "outer_iterations_detail": outer_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--dagger-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--source-dagger-artifact-id", type=int, required=True)
    parser.add_argument("--outer-iterations", type=int, default=16)
    parser.add_argument("--tasks-per-iteration", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=2048)
    parser.add_argument("--meta-step-size", type=float, default=0.1)
    parser.add_argument("--meta-envs", type=int, default=META_ENVS_DEFAULT)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--dagger-init-seeds", type=int, nargs="+", default=[404, 505, 606])
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_inner_audit"))
    args = parser.parse_args()
    configure_determinism()
    if len(args.train_seeds) != len(args.dagger_init_seeds):
        raise SystemExit("one DAgger source seed is required for every Reptile seed")
    if args.meta_envs != 4 or args.inner_steps % (256 * args.meta_envs):
        raise SystemExit("replay requires the original 4-env, 256-step rollout-aligned protocol")
    if args.meta_step_size != 0.1:
        raise SystemExit("this exact replay is defined for Run #357 meta_step_size=0.1")

    reptile_summary_path = next(args.reptile_artifact_root.rglob("maskable_reptile_summary.json"))
    reptile_summary = json.loads(reptile_summary_path.read_text(encoding="utf-8"))
    dagger_summary_path = next(args.dagger_artifact_root.rglob("maskable_dagger_summary.json"))
    dagger_summary = json.loads(dagger_summary_path.read_text(encoding="utf-8"))
    if reptile_summary.get("initialization_mode") != "independent_dagger_round3":
        raise RuntimeError("source Reptile artifact is not DAgger round-3 initialized")
    if int(reptile_summary.get("dagger_init_source_artifact_id", -1)) != args.source_dagger_artifact_id:
        raise RuntimeError("source DAgger artifact ID mismatch")
    if int(reptile_summary["meta_step_size"] * 1000) != int(args.meta_step_size * 1000):
        raise RuntimeError("source Reptile meta step size mismatch")
    if int(reptile_summary["outer_iterations"]) != args.outer_iterations:
        raise RuntimeError("source Reptile outer-iteration count mismatch")
    if int(reptile_summary["tasks_per_iteration"]) != args.tasks_per_iteration:
        raise RuntimeError("source Reptile tasks-per-iteration mismatch")
    if int(reptile_summary["inner_steps_per_task"]) != args.inner_steps:
        raise RuntimeError("source Reptile inner-step budget mismatch")
    if reptile_summary.get("task_sampling_strategy") != "balanced_permutation_cycles":
        raise RuntimeError("source Reptile did not use balanced task sampling")

    dagger_seed_map = {int(k): int(v) for k, v in reptile_summary["dagger_init_seed_mapping"].items()}
    dagger_seed_records = {int(x["training_seed"]): x for x in dagger_summary["seed_results"]}
    probes = build_probes()
    report = {
        "experiment": "Run #357 exact DAgger-initialized MaskablePPO Reptile inner-loop replay",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "source_dagger_artifact_id": args.source_dagger_artifact_id,
        "configuration": {
            "outer_iterations": args.outer_iterations,
            "tasks_per_iteration": args.tasks_per_iteration,
            "inner_steps_per_task": args.inner_steps,
            "meta_step_size": args.meta_step_size,
            "meta_envs": args.meta_envs,
            "train_seeds": args.train_seeds,
            "dagger_init_seeds": args.dagger_init_seeds,
            "fixed_probe_count": len(probes),
        },
        "training_performed": True,
        "optimizer_steps_performed": True,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "seed_results": [],
    }
    for seed, dagger_seed in zip(args.train_seeds, args.dagger_init_seeds):
        if dagger_seed_map.get(int(seed)) != int(dagger_seed):
            raise RuntimeError(f"DAgger seed mapping mismatch for Reptile seed {seed}")
        expected_seed = next(x for x in reptile_summary["seed_results"] if int(x["training_seed"]) == int(seed))
        source_seed = dagger_seed_records.get(int(dagger_seed))
        if source_seed is None or "dagger_round_3" not in source_seed["stages"]:
            raise RuntimeError(f"missing DAgger round-3 source for seed {dagger_seed}")
        result = run_seed(seed, dagger_seed, expected_seed, args.dagger_artifact_root, probes, args)
        report["seed_results"].append(result)

    report["all_seeds_exact_replay_verified"] = all(x["exact_replay_verified"] for x in report["seed_results"])
    report["total_environment_steps"] = sum(x["actual_pretraining_interactions"] for x in report["seed_results"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_inner_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "all_seeds_exact_replay_verified": report["all_seeds_exact_replay_verified"],
        "total_environment_steps": report["total_environment_steps"],
        "seed_checks": {
            str(x["seed"]): {
                "task_hash_matches": f'{x["task_policy_hash_matches"]}/{x["task_policy_hash_checks"]}',
                "meta_hash_matches": f'{x["meta_policy_hash_matches"]}/{x["meta_policy_hash_checks"]}',
                "exact_replay_verified": x["exact_replay_verified"],
            }
            for x in report["seed_results"]
        },
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
