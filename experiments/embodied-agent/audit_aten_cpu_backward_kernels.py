#!/usr/bin/env python3
"""Read-only fixed-input CPU forward/backward audit with per-operation snapshots.

This isolates PyTorch/ATen arithmetic from checkpoint loading and the simulation.
All inputs and initial parameters are generated from integer arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def fixed(count: int, mul: int, add: int, mod: int, scale: float) -> torch.Tensor:
    values = [(((i * mul + add) % mod) - mod // 2) / scale for i in range(count)]
    return torch.tensor(values, dtype=torch.float32)


def raw(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().tobytes()


def summarize(t: torch.Tensor) -> dict:
    a = t.detach().cpu().contiguous().numpy()
    return {
        "sha256": hashlib.sha256(raw(t)).hexdigest(),
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "min": float(a.min()) if a.size else 0.0,
        "max": float(a.max()) if a.size else 0.0,
        "mean": float(a.mean()) if a.size else 0.0,
        "l2": float(np.linalg.norm(a.astype(np.float64).ravel())),
    }


def main() -> None:
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    batch = 128
    obs = fixed(batch * 25, 37, 17, 997, 997.0).reshape(batch, 25).requires_grad_(True)
    p1w = fixed(64 * 25, 23, 5, 983, 983.0).reshape(64, 25).requires_grad_(True)
    p1b = fixed(64, 7, 2, 127, 127.0).requires_grad_(True)
    p2w = fixed(64 * 64, 31, 3, 971, 971.0).reshape(64, 64).requires_grad_(True)
    p2b = fixed(64, 11, 9, 131, 131.0).requires_grad_(True)
    aw = fixed(10 * 64, 17, 4, 967, 967.0).reshape(10, 64).requires_grad_(True)
    ab = fixed(10, 13, 1, 97, 97.0).requires_grad_(True)
    v1w = fixed(64 * 25, 29, 7, 977, 977.0).reshape(64, 25).requires_grad_(True)
    v1b = fixed(64, 5, 3, 113, 113.0).requires_grad_(True)
    v2w = fixed(64 * 64, 19, 2, 991, 991.0).reshape(64, 64).requires_grad_(True)
    v2b = fixed(64, 3, 8, 109, 109.0).requires_grad_(True)
    vw = fixed(64, 31, 6, 101, 101.0).reshape(1, 64).requires_grad_(True)
    vb = fixed(1, 7, 4, 17, 17.0).requires_grad_(True)

    # Policy and value branches mirror the 25->64->64 architecture of the
    # immutable policy audit, but use deterministic synthetic parameters.
    p1_linear = F.linear(obs, p1w, p1b)
    p1 = torch.tanh(p1_linear)
    p1_numpy_tanh = torch.from_numpy(np.tanh(p1_linear.detach().cpu().numpy()).copy())
    p1_scalar_tanh = torch.tensor([math.tanh(float(x)) for x in p1_linear.detach().reshape(-1)], dtype=torch.float32).reshape_as(p1_linear)
    p2_linear = F.linear(p1, p2w, p2b)
    p2 = torch.tanh(p2_linear)
    logits = F.linear(p2, aw, ab)
    v1_linear = F.linear(obs, v1w, v1b)
    v1 = torch.tanh(v1_linear)
    v1_numpy_tanh = torch.from_numpy(np.tanh(v1_linear.detach().cpu().numpy()).copy())
    v1_scalar_tanh = torch.tensor([math.tanh(float(x)) for x in v1_linear.detach().reshape(-1)], dtype=torch.float32).reshape_as(v1_linear)
    v2_linear = F.linear(v1, v2w, v2b)
    v2 = torch.tanh(v2_linear)
    values_linear = F.linear(v2, vw, vb)
    values = values_linear.squeeze(-1)

    actions = torch.tensor([(i * 7 + 3) % 10 for i in range(batch)], dtype=torch.int64)
    advantages = fixed(batch, 13, 7, 101, 50.0)
    returns = fixed(batch, 17, 3, 137, 68.0)
    logp = torch.log_softmax(logits, dim=-1)
    selected = logp.gather(1, actions[:, None]).squeeze(1)
    probs = torch.softmax(logits, dim=-1)
    entropy = -(probs * logp).sum(dim=-1)
    policy_loss = -(advantages * selected).mean()
    value_loss = F.mse_loss(values, returns)
    entropy_mean = entropy.mean()
    total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_mean
    total_loss.backward()

    tensors = {
        "observations": obs, "policy_linear_1": p1_linear, "policy_hidden_1": p1,
        "policy_numpy_tanh_1": p1_numpy_tanh, "policy_scalar_math_tanh_1": p1_scalar_tanh,
        "policy_linear_2": p2_linear, "policy_hidden_2": p2, "logits": logits,
        "value_linear_1": v1_linear, "value_hidden_1": v1,
        "value_numpy_tanh_1": v1_numpy_tanh, "value_scalar_math_tanh_1": v1_scalar_tanh,
        "value_linear_2": v2_linear, "value_hidden_2": v2,
        "value_linear_out": values_linear, "values": values, "log_probabilities": logp,
        "selected_log_probabilities": selected, "probabilities": probs,
        "entropy": entropy, "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(), "entropy_mean": entropy_mean.detach(),
        "total_loss": total_loss.detach(),
        "gradient__observations": obs.grad,
    }
    parameters = {
        "policy_1_weight": p1w, "policy_1_bias": p1b,
        "policy_2_weight": p2w, "policy_2_bias": p2b,
        "action_weight": aw, "action_bias": ab,
        "value_1_weight": v1w, "value_1_bias": v1b,
        "value_2_weight": v2w, "value_2_bias": v2b,
        "value_weight": vw, "value_bias": vb,
    }
    for name, parameter in parameters.items():
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient: {name}")
        tensors[f"gradient__{name}"] = parameter.grad

    np.savez_compressed(out / "aten_cpu_backward_tensors.npz",
                        **{k: v.detach().cpu().contiguous().numpy() for k, v in tensors.items()})
    report = {
        "audit": "read-only synthetic policy/value forward and backward; no checkpoint, optimizer, or environment",
        "cpu_model": next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "operations": {k: summarize(v) for k, v in tensors.items()},
        "batch_size": batch,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_cpu_backward_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cpu_model": report["cpu_model"], "operation_count": len(tensors),
                      "total_loss": float(total_loss.detach()), "training_performed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
