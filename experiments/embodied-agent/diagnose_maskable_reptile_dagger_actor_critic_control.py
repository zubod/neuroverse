"""Actor-only vs critic-only PPO adaptation controls for Run #357.

Uses the exact Run #357 Reptile initialization, adaptation seeds, budget stages,
and held-out evaluation seeds. Compares actor-only and critic-only adaptation
against immutable frozen/full-PPO source outcomes. In-memory training only:
no checkpoints saved or modified, no promotion, no Production changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import set_random_seed

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import configure_determinism, evaluate, policy_state_sha256
from train_maskable_transfer import ADAPTATION_ENTROPY, ADAPTATION_TARGET_KL, REWARD_CONFIG, clear_optimizer_state, make_env
from train_transfer import ADAPTATION_BUDGETS


ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.")
CRITIC_PREFIXES = ("mlp_extractor.value_net.", "value_net.")


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def group_state(model, prefixes):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.policy.state_dict().items()
        if name.startswith(prefixes)
    }


def group_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode("utf-8"))
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def group_delta(before, after):
    import numpy as np
    names = sorted(before)
    delta = torch.cat([
        (after[name].detach().cpu().float() - before[name].detach().cpu().float()).reshape(-1)
        for name in names
    ])
    base = torch.cat([before[name].detach().cpu().float().reshape(-1) for name in names])
    return {
        "parameter_count": int(base.numel()),
        "delta_l2": float(torch.linalg.vector_norm(delta).item()),
        "base_l2": float(torch.linalg.vector_norm(base).item()),
        "relative_delta_l2": float((
            torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(base) + 1e-12)
        ).item()),
        "before_sha256": group_hash(before),
        "after_sha256": group_hash(after),
        "unchanged": group_hash(before) == group_hash(after),
    }


def adapt_control(checkpoint, task, seed, task_index, mode):
    env = make_env(task_config=task, n_envs=4)
    adaptation_seed = int(seed) * 1000 + int(task_index) + 1
    env.seed(adaptation_seed)
    model = MaskablePPO.load(str(checkpoint), env=env, device="cpu")
    optimizer_entries = clear_optimizer_state(model)
    actor_before = group_state(model, ACTOR_PREFIXES)
    critic_before = group_state(model, CRITIC_PREFIXES)

    if mode == "actor_only":
        frozen_prefixes = CRITIC_PREFIXES
    elif mode == "critic_only":
        frozen_prefixes = ACTOR_PREFIXES
    else:
        raise ValueError(mode)
    frozen_parameters = []
    trainable_parameters = []
    for name, parameter in model.policy.named_parameters():
        if name.startswith(frozen_prefixes):
            parameter.requires_grad_(False)
            frozen_parameters.append(name)
        else:
            trainable_parameters.append(name)

    initial_timesteps = int(model.num_timesteps)
    previous = 0
    for budget in ADAPTATION_BUDGETS[1:]:
        increment = int(budget - previous)
        paired_seed = int(seed) * 1_000_000 + int(task_index) * 10_000 + int(budget)
        set_random_seed(paired_seed, using_cuda=False)
        model.learn(total_timesteps=increment, reset_num_timesteps=False)
        previous += increment

    actor_after = group_state(model, ACTOR_PREFIXES)
    critic_after = group_state(model, CRITIC_PREFIXES)
    metrics = {
        "actor": group_delta(actor_before, actor_after),
        "critic": group_delta(critic_before, critic_after),
    }
    if mode == "actor_only" and not metrics["critic"]["unchanged"]:
        raise RuntimeError("critic parameters changed during actor-only adaptation")
    if mode == "critic_only" and not metrics["actor"]["unchanged"]:
        raise RuntimeError("actor parameters changed during critic-only adaptation")
    return model, env, {
        "adaptation_seed": adaptation_seed,
        "optimizer_state_entries_cleared": optimizer_entries,
        "actual_training_steps": int(model.num_timesteps) - initial_timesteps,
        "frozen_parameter_names": frozen_parameters,
        "trainable_parameter_names": trainable_parameters,
        "parameter_deltas": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_actor_critic_control"))
    args = parser.parse_args()
    configure_determinism()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 actor-only vs critic-only PPO adaptation controls",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "configuration": {
            "adaptation_budgets": list(ADAPTATION_BUDGETS),
            "adaptation_entropy": ADAPTATION_ENTROPY,
            "adaptation_target_kl": ADAPTATION_TARGET_KL,
            "learning_rate": 3e-4,
            "n_envs": 4,
            "training_seeds": [int(x["training_seed"]) for x in summary["seed_results"]],
            "held_out_task_count": 4,
            "evaluation_episodes_per_group": int(summary["evaluation_episodes_per_task_checkpoint"]),
            "controls": ["actor_only", "critic_only"],
        },
        "training_performed": True,
        "optimizer_steps_performed": True,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "groups": [],
    }

    for seed_record in summary["seed_results"]:
        seed = int(seed_record["training_seed"])
        frozen_checkpoint = locate(args.reptile_artifact_root, seed_record["reptile_checkpoint"])
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            task = task_record["task_config"]
            eval_seeds = [int(x) for x in task_record["evaluation_seeds"]]
            source_frozen = task_record["curves"]["reptile_frozen"]["0"]
            source_full = task_record["curves"]["reptile_adapted"]["10240"]
            group = {
                "training_seed": seed,
                "task_index": task_index,
                "task_config": task,
                "evaluation_seeds": eval_seeds,
                "source_frozen_metrics": source_frozen["metrics"],
                "source_full_ppo_metrics": source_full["metrics"],
                "source_full_ppo_paired_survival_delta": {
                    "mean": statistics.fmean(
                        a["survival_steps"] - f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], source_full["episodes_detail"])
                    ),
                    "positive_groups": sum(
                        a["survival_steps"] > f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], source_full["episodes_detail"])
                    ),
                    "negative_groups": sum(
                        a["survival_steps"] < f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], source_full["episodes_detail"])
                    ),
                },
                "controls": {},
            }
            for mode in ("actor_only", "critic_only"):
                model, env, train_record = adapt_control(
                    frozen_checkpoint, task, seed, task_index, mode
                )
                evaluated = evaluate(
                    model, EmbodiedSurvivalEnvV2, task, eval_seeds,
                    deterministic=True, reward_config=REWARD_CONFIG, use_masks=True,
                )
                train_record["evaluation"] = evaluated
                train_record["paired_vs_frozen"] = {
                    "survival_delta_mean": statistics.fmean(
                        a["survival_steps"] - f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                    "water_delta_mean": statistics.fmean(
                        a["water_drunk"] - f["water_drunk"]
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                    "food_delta_mean": statistics.fmean(
                        a["food_eaten"] - f["food_eaten"]
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                    "survival_worse_episode_count": sum(
                        a["survival_steps"] < f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                    "survival_better_episode_count": sum(
                        a["survival_steps"] > f["survival_steps"]
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                    "catastrophic_episode_count": sum(
                        a["survival_steps"] < 500 and f["survival_steps"] >= 3000
                        for f, a in zip(source_frozen["episodes_detail"], evaluated["episodes_detail"])
                    ),
                }
                group["controls"][mode] = train_record
                env.close()
                del model
            report["groups"].append(group)

    aggregate = {}
    for mode in ("actor_only", "critic_only"):
        deltas = [
            group["controls"][mode]["paired_vs_frozen"]["survival_delta_mean"]
            for group in report["groups"]
        ]
        catastrophic = sum(
            group["controls"][mode]["paired_vs_frozen"]["catastrophic_episode_count"]
            for group in report["groups"]
        )
        aggregate[mode] = {
            "mean_group_survival_delta_vs_frozen": statistics.fmean(deltas),
            "population_sd_group_survival_delta_vs_frozen": statistics.pstdev(deltas),
            "positive_groups": sum(x > 0 for x in deltas),
            "negative_groups": sum(x < 0 for x in deltas),
            "equal_groups": sum(x == 0 for x in deltas),
            "catastrophic_episode_count": catastrophic,
        }
    report["aggregate"] = aggregate
    report["group_count"] = len(report["groups"])
    report["total_training_environment_steps"] = sum(
        group["controls"][mode]["actual_training_steps"]
        for group in report["groups"] for mode in ("actor_only", "critic_only")
    )
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_actor_critic_control.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "group_count": report["group_count"],
        "aggregate": aggregate,
        "total_training_environment_steps": report["total_training_environment_steps"],
        "checkpoints_saved": False,
        "models_promoted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
