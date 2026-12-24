"""Test a minimal two-cycle escape at inference on Run #357 regression episodes.

Compares vanilla deterministic masked argmax with the same policy plus a
one-step anti-backtracking rule: after A->B->A, avoid immediately returning to
B when another legal action exists. This is an inference-only diagnostic, not
a model/environment modification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environment import MOVE_VECTORS, WORLD_SIZE
from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def policy_probs(model, obs, mask):
    tensor, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=tensor.device).reshape(1, -1)
    with torch.no_grad():
        probs = model.policy.get_distribution(
            tensor, action_masks=mask_tensor
        ).distribution.probs[0]
    return probs.detach().cpu().numpy()


def next_position(env, action):
    dx, dy = MOVE_VECTORS[action]
    return (
        int(np.clip(env.x + int(dx), 0, WORLD_SIZE - 1)),
        int(np.clip(env.y + int(dy), 0, WORLD_SIZE - 1)),
    )


def run_episode(model, task, seed, mode, expected):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(seed))
    positions = [(int(env.x), int(env.y))]
    action_counts = [0] * 10
    overrides = []
    cycle_detections = 0
    done = False

    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        if mode == "vanilla":
            action_value, _ = model.predict(obs, deterministic=True, action_masks=mask)
            action = int(np.asarray(action_value).item())
        else:
            probs = policy_probs(model, obs, mask)
            action = int(np.argmax(probs))
            # A->B->A indicates the next argmax may return immediately to B.
            if len(positions) >= 3 and positions[-1] == positions[-3] and positions[-2] != positions[-1]:
                cycle_detections += 1
                blocked_return = positions[-2]
                for candidate in np.argsort(probs)[::-1]:
                    candidate = int(candidate)
                    if not mask[candidate]:
                        continue
                    if candidate >= 8:
                        action = candidate
                        break
                    if next_position(env, candidate) != blocked_return:
                        action = candidate
                        break
                if action != int(np.argmax(probs)):
                    overrides.append({
                        "step": int(info_steps),
                        "position": [int(env.x), int(env.y)],
                        "blocked_return_position": [int(blocked_return[0]), int(blocked_return[1])],
                        "original_argmax": int(np.argmax(probs)),
                        "selected_action": int(action),
                    })
        action_counts[action] += 1
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))
        info_steps = len(positions) - 1

    actual = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "water_distance_final": float(info["water_distance_final"]),
        "final_hunger": float(info["hunger"]),
        "final_thirst": float(info["thirst"]),
        "action_counts": [int(x) for x in info["action_counts"]],
        "unique_positions": len(set(positions)),
        "position_revisit_rate": (
            (len(positions) - len(set(positions))) / max(1, len(positions) - 1)
        ),
    }
    source_match = (
        abs(actual["survival_steps"] - float(expected["survival_steps"])) < 1e-8
        and actual["termination_reason"] == str(expected["termination_reason"])
        and actual["action_counts"] == [int(x) for x in expected["action_counts"]]
    ) if mode == "vanilla" else None
    env.close()
    return {
        "mode": mode,
        "actual": actual,
        "source_episode_match": source_match,
        "cycle_detections": cycle_detections,
        "override_count": len(overrides),
        "overrides": overrides[:50],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/maskable_reptile_dagger_cycle_escape_audit"))
    args = parser.parse_args()
    summary = json.loads(locate(args.reptile_artifact_root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    report = {
        "experiment": "Run #357 two-cycle escape inference audit",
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
                seed_eval = int(eval_seeds[i])
                pair = {
                    "training_seed": seed,
                    "task_index": task_index,
                    "episode_index": i,
                    "evaluation_seed": seed_eval,
                    "task_config": task,
                    "frozen": {},
                    "adapted": {},
                }
                for label, model, expected in (
                    ("frozen", frozen, frozen_rows[i]),
                    ("adapted", adapted, adapted_rows[i]),
                ):
                    vanilla = run_episode(model, task, seed_eval, "vanilla", expected)
                    cycle_escape = run_episode(model, task, seed_eval, "cycle_escape", expected)
                    pair[label] = {
                        "vanilla": vanilla,
                        "cycle_escape": cycle_escape,
                        "survival_delta_cycle_escape_minus_vanilla": (
                            cycle_escape["actual"]["survival_steps"] - vanilla["actual"]["survival_steps"]
                        ),
                        "water_delta_cycle_escape_minus_vanilla": (
                            cycle_escape["actual"]["water_drunk"] - vanilla["actual"]["water_drunk"]
                        ),
                    }
                report["episodes"].append(pair)
            del adapted
        del frozen

    report["episode_count"] = len(report["episodes"])
    report["all_vanilla_replays_match_source"] = all(
        pair[label]["vanilla"]["source_episode_match"]
        for pair in report["episodes"] for label in ("frozen", "adapted")
    )
    report["adapted_catastrophic_rescues"] = sum(
        pair["adapted"]["vanilla"]["actual"]["survival_steps"] < 500
        and pair["adapted"]["cycle_escape"]["actual"]["survival_steps"] >= 3000
        for pair in report["episodes"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "maskable_reptile_dagger_cycle_escape_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "episode_count": report["episode_count"],
        "all_vanilla_replays_match_source": report["all_vanilla_replays_match_source"],
        "adapted_catastrophic_rescues": report["adapted_catastrophic_rescues"],
        "training_performed": False,
        "checkpoints_saved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
