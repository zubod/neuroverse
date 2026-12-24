#!/usr/bin/env python3
"""Read-only fixed-input CPU forward/backward audit for NEURO CORE.

Loads the immutable Run357 Reptile policy, runs a deterministic synthetic batch
through the policy and one backward pass, and writes tensor snapshots for
cross-runner comparison. No environment steps, optimizer steps, training, or
checkpoint writes are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_info


class FixedBatchPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp_extractor = nn.Module()
        self.mlp_extractor.policy_net = nn.Sequential(
            nn.Linear(25, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.mlp_extractor.value_net = nn.Sequential(
            nn.Linear(25, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.action_net = nn.Linear(64, 10)
        self.value_net = nn.Linear(64, 1)

    def forward(self, observations: torch.Tensor):
        latent_pi = self.mlp_extractor.policy_net(observations)
        latent_vf = self.mlp_extractor.value_net(observations)
        return self.action_net(latent_pi), self.value_net(latent_vf).squeeze(-1)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().cpu().contiguous().numpy().tobytes()


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def build_batch(batch_size: int = 128):
    # Pure integer arithmetic in Python creates the exact same float32 inputs
    # without relying on CPU-specific NumPy/Torch random or vector kernels.
    obs_values = [
        ((i * 37 + 17) % 997) / 997.0 - 0.5
        for i in range(batch_size * 25)
    ]
    advantages = [((i * 13 + 7) % 101) / 50.0 - 1.0 for i in range(batch_size)]
    returns = [((i * 17 + 3) % 137) / 68.0 - 1.0 for i in range(batch_size)]
    actions = [(i * 7 + 3) % 10 for i in range(batch_size)]
    observations = torch.tensor(obs_values, dtype=torch.float32).reshape(batch_size, 25)
    action_tensor = torch.tensor(actions, dtype=torch.int64)
    advantage_tensor = torch.tensor(advantages, dtype=torch.float32)
    return_tensor = torch.tensor(returns, dtype=torch.float32)
    return observations, action_tensor, advantage_tensor, return_tensor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    checkpoint_path = args.checkpoint
    if checkpoint_path.is_dir():
        matches = list(checkpoint_path.rglob("maskable_reptile_seed_101.zip"))
        if len(matches) != 1:
            raise RuntimeError(
                f"expected exactly one maskable_reptile_seed_101.zip under {checkpoint_path}, "
                f"found {len(matches)}"
            )
        checkpoint_path = matches[0]
    checkpoint_bytes = checkpoint_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(checkpoint_bytes)) as archive:
        state = torch.load(
            io.BytesIO(archive.read("policy.pth")),
            map_location="cpu",
            weights_only=True,
        )

    model = FixedBatchPolicy().cpu()
    model.load_state_dict(state, strict=True)
    model.train()
    model.zero_grad(set_to_none=True)

    observations, actions, advantages, returns = build_batch()
    logits, values = model(observations)
    log_probabilities = torch.log_softmax(logits, dim=-1)
    selected_log_probabilities = log_probabilities.gather(1, actions[:, None]).squeeze(1)
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * log_probabilities).sum(dim=-1)
    policy_loss = -(advantages * selected_log_probabilities).mean()
    value_loss = F.mse_loss(values, returns)
    total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
    total_loss.backward()

    tensors = {
        "observations": observations,
        "logits": logits,
        "values": values,
        "selected_log_probabilities": selected_log_probabilities,
        "entropy": entropy,
        "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(),
        "total_loss": total_loss.detach(),
    }
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        tensors[f"gradient__{name}"] = parameter.grad

    tensor_report = {}
    for name, value in tensors.items():
        raw = tensor_bytes(value)
        arr = value.detach().cpu().contiguous().numpy()
        tensor_report[name] = {
            "sha256": sha256_bytes(raw),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "min": float(arr.min()) if arr.size else 0.0,
            "max": float(arr.max()) if arr.size else 0.0,
            "mean": float(arr.mean()) if arr.size else 0.0,
            "l2": float(np.linalg.norm(arr.astype(np.float64).ravel())),
        }

    np.savez_compressed(
        args.output / "fixed_input_tensors.npz",
        **{name: value.detach().cpu().contiguous().numpy() for name, value in tensors.items()},
    )

    report = {
        "audit": "fixed-input CPU forward/backward only; no optimizer step",
        "cpu_model": cpu_model(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "checkpoint_sha256": sha256_bytes(checkpoint_bytes),
        "source_policy_state_sha256": sha256_bytes(
            b"".join(tensor_bytes(state[k]) for k in sorted(state))
        ),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "ATEN_CPU_CAPABILITY",
                "OPENBLAS_CORETYPE",
                "NPY_DISABLE_CPU_FEATURES",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        "runtime": {
            "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "threadpools": threadpool_info(),
        },
        "batch": {
            "size": int(observations.shape[0]),
            "observation_width": int(observations.shape[1]),
            "action_count": 10,
            "loss": float(total_loss.detach()),
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "mean_entropy": float(entropy.mean().detach()),
        },
        "tensors": tensor_report,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_modified": False,
    }
    (args.output / "fixed_input_cpu_gradient_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({
        "cpu_model": report["cpu_model"],
        "torch_cpu_capability": report["runtime"]["torch_cpu_capability"],
        "loss": report["batch"]["loss"],
        "tensor_count": len(tensor_report),
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
