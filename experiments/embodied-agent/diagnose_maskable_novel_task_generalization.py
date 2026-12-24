"""Zero-shot generalization baseline on unseen task configurations.

Uses immutable Run #357 DAgger initialization, Reptile meta-checkpoints and
multitask checkpoints. No adaptation, training, optimizer steps or checkpoint
writes. Compares greedy and masked-stochastic inference on four task settings
outside the 32-task meta-training grid and the four prior held-out tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
from pathlib import Path

import gymnasium
import numpy as np
import sb3_contrib
import stable_baselines3
import torch
from sb3_contrib import MaskablePPO

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_transfer import REWARD_CONFIG


NOVEL_TASKS = [
    {"water_center": (16, 8), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (16, 23), "plant_count": 65, "toxicity_max": 0.55,
     "hunger_rate": 0.45, "thirst_rate": 0.53},
    {"water_center": (12, 18), "plant_count": 35, "toxicity_max": 0.95,
     "hunger_rate": 0.62, "thirst_rate": 0.74},
    {"water_center": (20, 13), "plant_count": 125, "toxicity_max": 0.20,
     "hunger_rate": 0.30, "thirst_rate": 0.36},
]


def locate(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def policy_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def policy_probs(model, obs, mask):
    tensor, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=tensor.device).reshape(1, -1)
    with torch.no_grad():
        probs = model.policy.get_distribution(
            tensor, action_masks=mask_tensor
        ).distribution.probs[0]
    return probs.detach().cpu().numpy()


def run_episode(model, task, eval_seed, mode):
    env = EmbodiedSurvivalEnvV2(task_config=task, reward_config=REWARD_CONFIG)
    obs, _ = env.reset(seed=int(eval_seed))
    rng = np.random.default_rng(int(eval_seed) + 700000003)
    positions = [(int(env.x), int(env.y))]
    done = False
    while not done:
        mask = np.asarray(env.action_masks(), dtype=bool)
        probs = policy_probs(model, obs, mask)
        if mode == "greedy":
            action = int(np.argmax(probs))
        elif mode == "stochastic":
            action = int(rng.choice(len(probs), p=probs))
        else:
            raise ValueError(f"unknown inference mode: {mode}")
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        positions.append((int(env.x), int(env.y)))
    result = {
        "survival_steps": float(info["survival_steps"]),
        "termination_reason": str(info["termination_reason"]),
        "food_eaten": float(info["food_eaten"]),
        "water_drunk": float(info["water_drunk"]),
        "water_distance_mean": float(info["water_distance_mean"]),
        "unique_positions": len(set(positions)),
    }
    env.close()
    return result


def summarize(values):
    values = [float(x) for x in values]
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "population_sd": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "below_3000": sum(x < 3000 for x in values),
        "below_500": sum(x < 500 for x in values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reptile-artifact-root", type=Path, required=True)
    parser.add_argument("--dagger-artifact-root", type=Path, required=True)
    parser.add_argument("--source-reptile-artifact-id", type=int, required=True)
    parser.add_argument("--source-dagger-artifact-id", type=int, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=13000000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/novel_task_generalization"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False

    summary = json.loads(locate(
        args.reptile_artifact_root, "maskable_reptile_summary.json"
    ).read_text(encoding="utf-8"))

    policies = []
    for seed_record in summary["seed_results"]:
        training_seed = int(seed_record["training_seed"])
        policies.append({
            "family": "dagger_initialization",
            "training_seed": training_seed,
            "checkpoint": seed_record["dagger_initialization_checkpoint"],
        })
        for family, field in (
            ("reptile_meta", "reptile_checkpoint"),
            ("multitask_meta", "multitask_checkpoint"),
        ):
            policies.append({
                "family": family,
                "training_seed": training_seed,
                "checkpoint": seed_record[field],
            })

    rows = []
    policy_hashes = {}
    for policy in policies:
        checkpoint_root = args.dagger_artifact_root if policy["family"] == "dagger_initialization" else args.reptile_artifact_root
        checkpoint = locate(checkpoint_root, policy["checkpoint"])
        model = MaskablePPO.load(str(checkpoint), device="cpu")
        model.policy.set_training_mode(False)
        digest = policy_hash(model)
        policy_hashes[f"{policy['family']}:{policy['training_seed']}"] = digest
        for task_index, task in enumerate(NOVEL_TASKS):
            for episode_index in range(args.episodes_per_task):
                eval_seed = args.seed_base + task_index * 1000 + episode_index
                for mode in ("greedy", "stochastic"):
                    result = run_episode(model, task, eval_seed, mode)
                    rows.append({
                        **policy,
                        "task_index": task_index,
                        "episode_index": episode_index,
                        "evaluation_seed": eval_seed,
                        "mode": mode,
                        **result,
                    })
        del model

    aggregates = {}
    for family in ("dagger_initialization", "reptile_meta", "multitask_meta"):
        aggregates[family] = {}
        for mode in ("greedy", "stochastic"):
            subset = [r for r in rows if r["family"] == family and r["mode"] == mode]
            aggregates[family][mode] = summarize([r["survival_steps"] for r in subset])
            aggregates[family][mode]["episode_count"] = len(subset)
            aggregates[family][mode]["mean_food_eaten"] = statistics.fmean(r["food_eaten"] for r in subset)
            aggregates[family][mode]["mean_water_drunk"] = statistics.fmean(r["water_drunk"] for r in subset)
            aggregates[family][mode]["mean_unique_positions"] = statistics.fmean(r["unique_positions"] for r in subset)

    by_task = {}
    for task_index in range(len(NOVEL_TASKS)):
        by_task[str(task_index)] = {}
        for family in ("dagger_initialization", "reptile_meta", "multitask_meta"):
            by_task[str(task_index)][family] = {}
            for mode in ("greedy", "stochastic"):
                subset = [r for r in rows if r["task_index"] == task_index
                          and r["family"] == family and r["mode"] == mode]
                by_task[str(task_index)][family][mode] = summarize(
                    [r["survival_steps"] for r in subset]
                )

    # Pair stochastic outcomes to the shared DAgger baseline by task and evaluation seed.
    dagger = {(r["training_seed"], r["task_index"], r["evaluation_seed"]): r["survival_steps"]
              for r in rows if r["family"] == "dagger_initialization" and r["mode"] == "stochastic"}
    expected_dagger_pairs = len(summary["seed_results"]) * len(NOVEL_TASKS) * args.episodes_per_task
    if len(dagger) != expected_dagger_pairs:
        raise RuntimeError(f"DAgger paired baseline key mismatch: expected {expected_dagger_pairs}, got {len(dagger)}")
    paired = {}
    for family in ("reptile_meta", "multitask_meta"):
        comparisons = []
        for r in rows:
            if r["family"] == family and r["mode"] == "stochastic":
                base = dagger[(r["training_seed"], r["task_index"], r["evaluation_seed"])]
                comparisons.append(r["survival_steps"] - base)
        paired[family] = {
            "mean_delta_vs_dagger": statistics.fmean(comparisons),
            "positive": sum(x > 0 for x in comparisons),
            "equal": sum(x == 0 for x in comparisons),
            "negative": sum(x < 0 for x in comparisons),
            "paired_episode_count": len(comparisons),
        }

    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[-1].strip()
                break
    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "sb3_contrib": sb3_contrib.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
    }

    report = {
        "experiment": "Run #357 zero-shot generalization to novel task configurations",
        "runtime": runtime,
        "episode_count": len(rows),
        "source_reptile_artifact_id": args.source_reptile_artifact_id,
        "source_dagger_artifact_id": args.source_dagger_artifact_id,
        "evaluation_seed_base": args.seed_base,
        "episodes_per_task": args.episodes_per_task,
        "novel_tasks": NOVEL_TASKS,
        "novelty_scope": [
            "water centers at unseen mid-edge/interior coordinates",
            "parameter combinations not present in the 32-task meta-training grid or four prior held-out tasks",
            "plant_count and need-rate extrapolations beyond meta-training ranges",
        ],
        "policy_hashes": policy_hashes,
        "aggregates": aggregates,
        "by_task": by_task,
        "paired_stochastic_vs_dagger": paired,
        "episode_rows": rows,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "production_or_browser_simulation_changed": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "novel_task_generalization.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "aggregates": aggregates,
        "paired_stochastic_vs_dagger": paired,
        "by_task": by_task,
        "episode_rows": len(rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
