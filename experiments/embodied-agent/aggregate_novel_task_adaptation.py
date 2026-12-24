"""Aggregate novel-task adaptation seed reports and apply Protocol v4 gate."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from train_maskable_reptile_v2 import ADAPTATION_BUDGETS, aggregate


SEEDS = (101, 202, 303)
REQUIRED_COMPARATORS = (
    "reptile_frozen",
    "multitask_frozen",
    "multitask_adapted",
    "scratch",
)
ALL_COMPARATORS = REQUIRED_COMPARATORS + ("dagger_frozen",)


def bootstrap_ci(values, seed, replicates=10000):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (12,):
        raise ValueError(f"bootstrap requires 12 paired seed-task groups, got {values.shape}")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    means = values[indices].mean(axis=1)
    return {
        "lower_95": float(np.quantile(means, 0.025)),
        "upper_95": float(np.quantile(means, 0.975)),
        "replicates": int(replicates),
        "resampling_unit": "12 paired seed-task group means",
    }


def comparator_key(comparator, budget):
    return "0" if comparator.endswith("_frozen") else str(budget)


def group_deltas(seed_results, budget, comparator, metric):
    key = str(budget)
    deltas = []
    by_seed = {}
    by_task = {}
    reptile_values = []
    comparator_values = []
    for seed in seed_results:
        seed_id = int(seed["training_seed"])
        by_seed[seed_id] = []
        for task in seed["held_out_task_results"]:
            task_id = int(task["task_index"])
            reptile = float(
                task["curves"]["reptile_adapted"][key]["metrics"][metric]["mean"]
            )
            base = float(
                task["curves"][comparator][comparator_key(comparator, budget)]
                ["metrics"][metric]["mean"]
            )
            delta = reptile - base
            deltas.append(delta)
            by_seed[seed_id].append(delta)
            by_task.setdefault(task_id, []).append(delta)
            reptile_values.append(reptile)
            comparator_values.append(base)
    return {
        "deltas": deltas,
        "by_seed": {str(k): statistics.fmean(v) for k, v in by_seed.items()},
        "by_task": {str(k): statistics.fmean(v) for k, v in by_task.items()},
        "mean_delta": statistics.fmean(deltas),
        "positive_group_count": sum(x > 0 for x in deltas),
        "equal_group_count": sum(x == 0 for x in deltas),
        "negative_group_count": sum(x < 0 for x in deltas),
        "group_count": len(deltas),
        "reptile_mean": statistics.fmean(reptile_values),
        "comparator_mean": statistics.fmean(comparator_values),
        "relative_improvement": (
            statistics.fmean(reptile_values) / statistics.fmean(comparator_values) - 1.0
            if statistics.fmean(comparator_values) != 0 else None
        ),
    }


def acceptance_for_budget(seed_results, budget):
    comparisons = {}
    for index, comparator in enumerate(ALL_COMPARATORS):
        survival = group_deltas(seed_results, budget, comparator, "survival_steps")
        survival["bootstrap_95"] = bootstrap_ci(
            survival["deltas"], seed=20261224 + budget * 100 + index
        )
        return_metric = group_deltas(seed_results, budget, comparator, "episode_return")
        comparisons[comparator] = {
            "survival": {k: v for k, v in survival.items() if k != "deltas"},
            "episode_return": {k: v for k, v in return_metric.items() if k != "deltas"},
        }

    required = [comparisons[c]["survival"] for c in REQUIRED_COMPARATORS]
    five_percent_vs_all = all(
        item["relative_improvement"] is not None and item["relative_improvement"] >= 0.05
        for item in required
    )
    positive_groups_vs_all = all(item["positive_group_count"] >= 9 for item in required)
    positive_each_seed_vs_all = all(
        all(value > 0 for value in item["by_seed"].values())
        for item in required
    )
    ci_excludes_zero_vs_all = all(
        item["bootstrap_95"]["lower_95"] > 0 for item in required
    )

    frozen_reptile_survival = comparisons["reptile_frozen"]["survival"]
    no_negative_task_vs_frozen_reptile = all(
        value >= 0 for value in frozen_reptile_survival["by_task"].values()
    )
    return_delta = comparisons["reptile_frozen"]["episode_return"]
    episode_return_no_regression = (
        return_delta["relative_improvement"] is not None
        and return_delta["relative_improvement"] >= -0.05
    )

    formal_pass = all((
        five_percent_vs_all,
        positive_groups_vs_all,
        positive_each_seed_vs_all,
        ci_excludes_zero_vs_all,
        no_negative_task_vs_frozen_reptile,
        episode_return_no_regression,
    ))
    return {
        "budget": int(budget),
        "comparisons": comparisons,
        "formal_protocol_v4_extension_checks": {
            "at_least_5_percent_survival_gain_vs_all_required_comparators": five_percent_vs_all,
            "positive_paired_delta_in_at_least_9_of_12_groups_vs_all": positive_groups_vs_all,
            "positive_aggregate_delta_separately_for_each_training_seed_vs_all": positive_each_seed_vs_all,
            "95_percent_bootstrap_ci_excludes_zero_vs_all": ci_excludes_zero_vs_all,
            "no_task_negative_mean_reptile_minus_frozen_reptile": no_negative_task_vs_frozen_reptile,
            "episode_return_not_more_than_5_percent_below_frozen_reptile": episode_return_no_regression,
        },
        "formal_provisional_pass": formal_pass,
        "fresh_independent_training_seed_replication_required": True,
        "integration_authorized": False,
        "dagger_frozen_is_reported_as_an_additional_strong_prior_not_a_substitute_for_the_v4_gate": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("novel_task_adaptation_seed_*.json"))
    if len(files) != 3:
        raise RuntimeError(f"expected exactly three seed reports, found {len(files)}")
    seed_results = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    actual_seeds = tuple(sorted(int(x["training_seed"]) for x in seed_results))
    if actual_seeds != SEEDS:
        raise RuntimeError(f"seed report mismatch: expected {SEEDS}, got {actual_seeds}")
    if any(tuple(x["adaptation_budgets"]) != tuple(ADAPTATION_BUDGETS) for x in seed_results):
        raise RuntimeError("adaptation budget mismatch across seed reports")
    if any(len(x["held_out_task_results"]) != 4 for x in seed_results):
        raise RuntimeError("each seed must contain all four novel task results")
    if any(x.get("adaptation_environment_count") != 4 for x in seed_results):
        raise RuntimeError("all seed reports must use four adaptation environments")
    if any("runtime" not in x for x in seed_results):
        raise RuntimeError("CPU/runtime metadata missing from a seed report")

    reload_checks = []
    for seed in seed_results:
        source_steps = seed["source_pretraining_steps"]
        expected_absolute_steps = {
            "reptile": int(source_steps["reptile"]) + 10240,
            "multitask": int(source_steps["multitask"]) + 10240,
            "scratch": 10240,
        }
        for task in seed["held_out_task_results"]:
            checkpoints = task["adapted_checkpoints"]
            for method in ("reptile", "multitask", "scratch"):
                record = checkpoints[method]
                actual = int(record["actual_timesteps"])
                expected = expected_absolute_steps[method]
                adaptation_interactions = (
                    actual - int(source_steps[method])
                    if method in ("reptile", "multitask") else actual
                )
                if actual != expected or adaptation_interactions != 10240 or not record["reload_verified"]:
                    raise RuntimeError(
                        f"adapted checkpoint reload/timestep verification failed: "
                        f"seed={seed['training_seed']} task={task['task_index']} method={method} "
                        f"expected_absolute={expected} actual={actual} "
                        f"adaptation_interactions={adaptation_interactions}"
                    )
                reload_checks.append({
                    "training_seed": int(seed["training_seed"]),
                    "task_index": int(task["task_index"]),
                    "method": method,
                    "source_pretraining_steps": int(source_steps.get(method, 0)),
                    "actual_absolute_timesteps": actual,
                    "adaptation_interactions": adaptation_interactions,
                    "reload_verified": bool(record["reload_verified"]),
                })

    aggregate_results = aggregate(seed_results)
    acceptance = {
        str(budget): acceptance_for_budget(seed_results, budget)
        for budget in (5120, 10240)
    }
    runtime_by_seed = {
        str(x["training_seed"]): x["runtime"] for x in seed_results
    }
    output = {
        "experiment": "Novel-task adaptation extension of Reptile Protocol v4",
        "training_seeds": list(SEEDS),
        "source_artifact_ids": seed_results[0]["source_artifact_ids"],
        "adaptation_budgets": list(ADAPTATION_BUDGETS),
        "evaluation_episodes_per_task_checkpoint": 20,
        "adaptation_environments": 4,
        "evaluation_mode": "deterministic=True",
        "seed_task_group_count": 12,
        "evaluation_episode_count": 3120,
        "runtime_by_seed": runtime_by_seed,
        "adapted_checkpoint_reload_checks": reload_checks,
        "adapted_checkpoint_reload_check_count": len(reload_checks),
        "aggregate_across_seeds_and_novel_tasks": aggregate_results,
        "acceptance": acceptance,
        "full_gate_pass": False,
        "full_gate_note": (
            "Even if a provisional budget check passes, a fresh independent training-seed "
            "replication is required before any integration decision."
        ),
        "source_checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "main_modified": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "novel_task_adaptation_aggregate.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": path.name,
        "provisional_pass_by_budget": {
            budget: row["formal_provisional_pass"] for budget, row in acceptance.items()
        },
        "dagger_frozen_mean_survival_by_budget": {
            budget: aggregate_results[str(budget)]["dagger_frozen"]["survival_steps"]["mean_across_seed_task_groups"]
            for budget in ADAPTATION_BUDGETS
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
