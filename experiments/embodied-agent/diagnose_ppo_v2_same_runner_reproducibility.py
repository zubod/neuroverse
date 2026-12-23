"""Same-runner reproducibility check for PPO v2.

Trains the same seed twice sequentially in one process on the same runner, resetting
Python/NumPy/PyTorch/SB3 seeds before each model. Compares in-memory policy tensors.
No checkpoints are saved or promoted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from environment_v2 import EmbodiedSurvivalEnvV2
from train_transfer import META_TRAIN_TASKS
from train_ppo_v2 import configure_determinism, make_ppo


def train_once(seed: int, steps: int, n_envs: int):
    set_random_seed(seed + 50_000, using_cuda=False)
    reward_config = {"survival_bonus": 0.002, "need_relief_mode": "sum"}
    env = DummyVecEnv([
        (lambda task_configs=META_TRAIN_TASKS: EmbodiedSurvivalEnvV2(
            task_configs=task_configs, reward_config=reward_config
        ))
        for _ in range(n_envs)
    ])
    env.seed(seed)
    model = make_ppo(env, seed + 50_000, ent_coef=0.015, target_kl=None)
    model.learn(total_timesteps=steps)
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.policy.state_dict().items()
    }
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(state[key].contiguous().numpy().tobytes())
    env.close()
    del model
    return state, digest.hexdigest()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=131072)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo_v2_reproducibility"))
    args = parser.parse_args()
    if args.steps <= 0 or args.n_envs <= 0:
        raise SystemExit("steps and n-envs must be positive")

    configure_determinism()
    state_a, hash_a = train_once(args.seed, args.steps, args.n_envs)
    state_b, hash_b = train_once(args.seed, args.steps, args.n_envs)
    squared_delta = 0.0
    squared_norm = 0.0
    max_abs = 0.0
    tensor_equal = True
    for key in state_a:
        delta = state_a[key].float() - state_b[key].float()
        squared_delta += float(torch.sum(delta * delta))
        squared_norm += float(torch.sum(state_a[key].float() ** 2))
        if delta.numel():
            max_abs = max(max_abs, float(delta.abs().max()))
        tensor_equal = tensor_equal and torch.equal(state_a[key], state_b[key])
    report = {
        "experiment": "same-runner PPO v2 exact-seed reproducibility",
        "training_performed": True,
        "optimizer_steps_performed": True,
        "checkpoints_saved": False,
        "checkpoints_modified": False,
        "models_promoted": False,
        "seed": args.seed,
        "model_initialization_seed": args.seed + 50_000,
        "steps_per_replication": args.steps,
        "n_envs": args.n_envs,
        "replications": 2,
        "policy_state_sha256": [hash_a, hash_b],
        "exact_tensor_equality": tensor_equal,
        "relative_policy_l2_delta": (squared_delta ** 0.5) / max(squared_norm ** 0.5, 1e-12),
        "max_absolute_parameter_delta": max_abs,
        "runtime": {
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "same_runner_reproducibility.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
