"""Trace the remaining Run #382 two-cycle-escape counterexample.

Inference-only replay of one immutable Run #357 checkpoint. No training or checkpoint writes.
"""
from __future__ import annotations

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
        probs = model.policy.get_distribution(tensor, action_masks=mask_tensor).distribution.probs[0]
    return probs.detach().cpu().numpy()


def next_position(env, action):
    dx, dy = MOVE_VECTORS[action]
    return (int(np.clip(env.x + int(dx), 0, WORLD_SIZE - 1)),
            int(np.clip(env.y + int(dy), 0, WORLD_SIZE - 1)))


def run_episode(model, task, eval_seed, mode):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    rng = np.random.default_rng(int(eval_seed) + 700000003)
    positions = [(int(env.x), int(env.y))]
    trace = []
    detections = overrides = 0
    done = False
    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        probs = policy_probs(model, obs, mask)
        original = int(np.argmax(probs))
        action = original
        detected = len(positions) >= 3 and positions[-1] == positions[-3] and positions[-2] != positions[-1]
        blocked_return = positions[-2] if detected else None
        if mode in ("cycle_escape", "cycle_escape_sample") and detected:
            detections += 1
            candidates = [
                int(a) for a in np.argsort(probs)[::-1]
                if mask[int(a)] and (int(a) >= 8 or next_position(env, int(a)) != blocked_return)
            ]
            if candidates:
                if mode == "cycle_escape":
                    action = candidates[0]
                else:
                    weights = np.asarray([probs[a] for a in candidates], dtype=np.float64)
                    weights /= weights.sum()
                    action = int(rng.choice(candidates, p=weights))
            if action != original:
                overrides += 1
        elif mode == "stochastic":
            action = int(rng.choice(len(probs), p=probs))
        water = env._water_target()
        water_distance = abs(int(water[0]) - int(env.x)) + abs(int(water[1]) - int(env.y))
        trace.append({
            "step": int(env.steps), "position": [int(env.x), int(env.y)],
            "hunger": round(float(env.hunger), 4), "thirst": round(float(env.thirst), 4),
            "energy": round(float(env.energy), 4), "water_target": [int(water[0]), int(water[1])],
            "water_distance": int(water_distance), "legal_mask": mask.astype(int).tolist(),
            "probabilities": [round(float(x), 7) for x in probs],
            "greedy_action": original, "chosen_action": action,
            "cycle_detected": bool(detected), "blocked_return": list(blocked_return) if blocked_return else None,
        })
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))
    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]), "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "cycle_detections": detections, "overrides": overrides,
        "unique_positions": len(set(positions)), "final_position": list(positions[-1]),
        "trace": trace,
    }
    env.close()
    return result


def main():
    root = Path("artifacts/reptile")
    summary = json.loads(locate(root, "maskable_reptile_summary.json").read_text(encoding="utf-8"))
    training_seed, task_index, eval_seed = 202, 3, 11123012
    seed_record = next(x for x in summary["seed_results"] if int(x["training_seed"]) == training_seed)
    task_record = next(x for x in seed_record["held_out_task_results"] if int(x["task_index"]) == task_index)
    checkpoint = locate(root, task_record["adapted_checkpoints"]["reptile"]["checkpoint"])
    model = MaskablePPO.load(str(checkpoint), device="cpu")
    task = task_record["task_config"]
    modes = ("greedy", "stochastic", "cycle_escape", "cycle_escape_sample")
    results = {mode: run_episode(model, task, eval_seed, mode) for mode in modes}
    report = {
        "experiment": "Run #382 remaining cycle-escape counterexample trace",
        "source_reptile_artifact_id": 17753145193,
        "training_seed": training_seed, "task_index": task_index, "evaluation_seed": eval_seed,
        "training_performed": False, "optimizer_steps_performed": False,
        "environment_steps_performed": True, "checkpoints_saved": False,
        "checkpoints_modified": False, "models_promoted": False,
        "production_or_browser_simulation_changed": False, "results": results,
    }
    out = Path("artifacts/maskable_reptile_dagger_cycle_failure_trace")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "cycle_escape_failure_trace.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {x: v for x, v in value.items() if x != "trace"} for k, value in results.items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
