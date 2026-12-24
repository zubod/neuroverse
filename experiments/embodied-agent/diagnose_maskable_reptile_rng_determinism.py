"""Repeatability probe for two Run #388/#389 telemetry divergences.

Inference-only: loads immutable Run #357 adapted checkpoints, repeats the exact
same stochastic and sampled-cycle episodes three times, and hashes per-step
observations, masks, policy probabilities, environment state and actions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
from pathlib import Path

import numpy as np
import torch
import gymnasium
import stable_baselines3
import sb3_contrib
from sb3_contrib import MaskablePPO

from environment import MOVE_VECTORS, WORLD_SIZE
from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


TARGETS = (
    {"training_seed": 303, "task_index": 1, "episode_index": 8,
     "evaluation_seed": 12531008, "mode": "stochastic"},
    {"training_seed": 303, "task_index": 0, "episode_index": 6,
     "evaluation_seed": 12530006, "mode": "cycle_escape_sample"},
)


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_json_hash(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def policy_probs(model, obs, mask):
    tensor, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    tensor = tensor.to(dtype=next(model.policy.parameters()).dtype)
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=tensor.device).reshape(1, -1)
    with torch.no_grad():
        if tensor.dtype == torch.float64:
            # SB3 preprocesses Box observations back to float32 inside
            # get_distribution; bypass that cast for this isolated precision probe.
            features = model.policy.pi_features_extractor(tensor)
            latent_pi = model.policy.mlp_extractor.forward_actor(features)
            distribution = model.policy._get_action_dist_from_latent(latent_pi)
            distribution.apply_masking(mask_tensor)
        else:
            distribution = model.policy.get_distribution(
                tensor, action_masks=mask_tensor
            )
        probs = distribution.distribution.probs[0]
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
        cycle_detected = (
            len(positions) >= 3
            and positions[-1] == positions[-3]
            and positions[-2] != positions[-1]
        )
        if mode == "stochastic":
            action = int(rng.choice(len(probs), p=probs))
        elif mode == "cycle_escape_sample" and cycle_detected:
            detections += 1
            blocked_return = positions[-2]
            candidates = [
                int(candidate) for candidate in np.argsort(probs)[::-1]
                if mask[int(candidate)]
                and (int(candidate) >= 8 or next_position(env, int(candidate)) != blocked_return)
            ]
            if candidates:
                weights = np.asarray([probs[candidate] for candidate in candidates], dtype=np.float64)
                weight_sum = float(weights.sum())
                if weight_sum > 0.0:
                    weights /= weight_sum
                else:
                    weights.fill(1.0 / len(candidates))
                action = int(rng.choice(candidates, p=weights))
            if action != original:
                overrides += 1

        env_state = {
            "xy": [int(env.x), int(env.y)],
            "needs": [float(env.hunger), float(env.thirst), float(env.energy)],
            "age": int(env.age),
            "plants": [[int(p["x"]), int(p["y"]), float(p["biomass"]),
                        float(p["nutrition"]), float(p["toxicity"])] for p in env.plants],
        }
        trace.append({
            "observation": sha(np.asarray(obs, dtype=np.float32).tobytes()),
            "mask": sha(mask.tobytes()),
            "probabilities": sha(np.asarray(probs, dtype=np.float64).tobytes()),
            "probability_values": [float(value) for value in probs],
            "environment_state": stable_json_hash(env_state),
            "action": int(action),
            "original_action": int(original),
        })
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))

    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "cycle_detections": detections,
        "overrides": overrides,
        "unique_positions": len(set(positions)),
        "trace_sha256": stable_json_hash(trace),
        "action_trace_sha256": stable_json_hash([x["action"] for x in trace]),
        "step_count": len(trace),
        "trace": trace,
    }
    env.close()
    return result


def compare(first, other):
    left, right = first["trace"], other["trace"]
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            fields = [key for key in a if a[key] != b[key]]
            return {"first_divergent_step": index + 1, "fields": fields,
                    "first": a, "repeat": b}
    if len(left) != len(right):
        return {"first_divergent_step": min(len(left), len(right)) + 1,
                "fields": ["trace_length"], "first_length": len(left),
                "repeat_length": len(right)}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/rng_determinism_probe"))
    parser.add_argument("--torch-threads", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--inference-precision", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False

    summary = json.loads(locate(
        args.reptile_artifact_root, "maskable_reptile_summary.json"
    ).read_text(encoding="utf-8"))
    results = []
    for target in TARGETS:
        seed_record = next(x for x in summary["seed_results"]
                           if int(x["training_seed"]) == target["training_seed"])
        task_record = next(x for x in seed_record["held_out_task_results"]
                           if int(x["task_index"]) == target["task_index"])
        checkpoint = locate(
            args.reptile_artifact_root,
            task_record["adapted_checkpoints"]["reptile"]["checkpoint"],
        )
        model = MaskablePPO.load(str(checkpoint), device="cpu")
        if args.inference_precision == "float64":
            model.policy.double()
        model.policy.set_training_mode(False)
        repeats = []
        for repeat_index in range(3):
            fixed_seed = int(target["evaluation_seed"])
            if args.torch_threads > 0:
                random.seed(fixed_seed)
                np.random.seed(fixed_seed)
                torch.manual_seed(fixed_seed)
            repeats.append(run_episode(
                model, task_record["task_config"], fixed_seed, target["mode"]
            ))
        comparisons = [compare(repeats[0], repeats[i]) for i in range(1, len(repeats))]
        compact = []
        for repeat_index, item in enumerate(repeats):
            copy = {k: v for k, v in item.items() if k != "trace"}
            copy["repeat_index"] = repeat_index
            compact.append(copy)
        results.append({
            **target,
            "checkpoint": str(checkpoint.name),
            "repeats": compact,
            "reference_trace": repeats[0]["trace"],
            "repeat_comparisons": comparisons,
            "repeat_exact_match": all(x is None for x in comparisons),
        })
        del model

    try:
        import threadpoolctl
        threadpools = threadpoolctl.threadpool_info()
    except Exception as exc:
        threadpools = {"unavailable": str(exc)}

    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[-1].strip()
                break

    report = {
        "experiment": "Run #388/#389 telemetry divergence repeatability probe",
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "inference_precision": args.inference_precision,
        "torch_threads_requested": args.torch_threads,
        "torch_threads_actual": torch.get_num_threads(),
        "torch_interop_threads_actual": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "global_rng_seeded_for_repeat": args.torch_threads > 0,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": cpu_model,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__,
            "threadpools": threadpools,
        },
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
        "targets": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target_path = args.output / f"rng_determinism_probe_{args.inference_precision}_torch_threads_{args.torch_threads}.json"
    target_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "torch_threads": args.torch_threads,
        "runtime": report["runtime"],
        "targets": [{
            "evaluation_seed": x["evaluation_seed"],
            "mode": x["mode"],
            "repeat_exact_match": x["repeat_exact_match"],
            "repeat_comparisons": x["repeat_comparisons"],
            "metrics": [{k: v for k, v in r.items() if k not in ("trace", "trace_sha256", "action_trace_sha256")}
                        for r in x["repeats"]],
        } for x in results],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
