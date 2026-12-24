"""Check stochastic inference on the exact 12 Run #357 regression seeds.

Runs immutable frozen/adapted checkpoints on the original evaluation seeds
where deterministic survival differed. Compares deterministic replay to source
and stochastic masked inference with matched torch sampling seeds. Inference
only; no training or checkpoint writes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def run_episode(model, task, eval_seed, mode, sampling_seed):
    torch.manual_seed(int(sampling_seed))
    np.random.seed(int(sampling_seed) % (2**32 - 1))
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    done = False
    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        action, _ = model.predict(
            obs, deterministic=(mode == "deterministic"), action_masks=mask
        )
        obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        done = bool(terminated or truncated)
    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "action_counts": [int(x) for x in info["action_counts"]],
    }
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_regression_stochastic_audit"))
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 exact regression-seed stochastic inference check",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "episodes": [],
    }

    for seed_record in summary["seed_results"]:
        seed = int(seed_record["training_seed"])
        frozen = MaskablePPO.load(str(locate(args.reptile_artifact_root, seed_record["reptile_checkpoint"])), device="cpu")
        for task_record in seed_record["held_out_task_results"]:
            task_index = int(task_record["task_index"])
            task = task_record["task_config"]
            frozen_rows = task_record["curves"]["reptile_frozen"]["0"]["episodes_detail"]
            adapted_rows = task_record["curves"]["reptile_adapted"]["10240"]["episodes_detail"]
            eval_seeds = task_record["evaluation_seeds"]
            changed = [
                i for i, (f, a) in enumerate(zip(frozen_rows, adapted_rows))
                if float(f["survival_steps"]) != float(a["survival_steps"])
            ]
            if not changed:
                continue
            adapted = MaskablePPO.load(
                str(locate(args.reptile_artifact_root, task_record["adapted_checkpoints"]["reptile"]["checkpoint"])),
                device="cpu",
            )
            for i in changed:
                eval_seed = int(eval_seeds[i])
                pair = {
                    "training_seed": seed,
                    "task_index": task_index,
                    "episode_index": i,
                    "evaluation_seed": eval_seed,
                    "frozen": {},
                    "adapted": {},
                }
                for label, model, expected in (
                    ("frozen", frozen, frozen_rows[i]),
                    ("adapted", adapted, adapted_rows[i]),
                ):
                    for mode in ("deterministic", "stochastic"):
                        sampling_seed = eval_seed + 1_000_000_000
                        actual = run_episode(model, task, eval_seed, mode, sampling_seed)
                        pair[label][mode] = actual
                        if mode == "deterministic":
                            pair[label]["deterministic_matches_source"] = (
                                abs(actual["survival_steps"] - float(expected["survival_steps"])) < 1e-8
                                and actual["termination_reason"] == str(expected["termination_reason"])
                                and actual["action_counts"] == [int(x) for x in expected["action_counts"]]
                            )
                pair["stochastic_survival_delta_adapted_minus_frozen"] = (
                    pair["adapted"]["stochastic"]["survival_steps"]
                    - pair["frozen"]["stochastic"]["survival_steps"]
                )
                report["episodes"].append(pair)
            del adapted
        del frozen

    report["episode_count"] = len(report["episodes"])
    report["all_deterministic_replays_match_source"] = all(
        pair[label]["deterministic_matches_source"]
        for pair in report["episodes"] for label in ("frozen", "adapted")
    )
    report["stochastic_adapted_catastrophic_count"] = sum(
        pair["adapted"]["stochastic"]["survival_steps"] < 500
        for pair in report["episodes"]
    )
    report["stochastic_frozen_catastrophic_count"] = sum(
        pair["frozen"]["stochastic"]["survival_steps"] < 500
        for pair in report["episodes"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_regression_stochastic_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "episode_count": report["episode_count"],
        "all_deterministic_replays_match_source": report["all_deterministic_replays_match_source"],
        "stochastic_adapted_catastrophic_count": report["stochastic_adapted_catastrophic_count"],
        "stochastic_frozen_catastrophic_count": report["stochastic_frozen_catastrophic_count"],
        "checkpoints_saved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
