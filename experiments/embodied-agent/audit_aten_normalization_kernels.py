#!/usr/bin/env python3
"""Read-only fixed-input ATen softmax/log-softmax/reduction audit."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import torch


def fixed(count: int, mul: int, add: int, mod: int, scale: float) -> torch.Tensor:
    values = [(((i * mul + add) % mod) - mod // 2) / scale for i in range(count)]
    return torch.tensor(values, dtype=torch.float32)


def summary(t: torch.Tensor) -> dict:
    a = t.detach().cpu().contiguous().numpy()
    return {
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        "shape": list(a.shape),
        "min": float(a.min()) if a.size else 0.0,
        "max": float(a.max()) if a.size else 0.0,
        "mean": float(a.mean()) if a.size else 0.0,
    }


def main() -> None:
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    logits = fixed(128 * 10, 37, 17, 997, 503.0).reshape(128, 10)
    logp = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    exp_shifted = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
    exp_sum = exp_shifted.sum(dim=-1, keepdim=True)
    manual_logp = logits - logits.max(dim=-1, keepdim=True).values - torch.log(exp_sum)
    manual_probs = exp_shifted / exp_sum
    entropy = -(probs * logp).sum(dim=-1)

    x = logits.numpy().astype(np.float64)
    xmax = np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x - xmax)
    np_sum = np.sum(ex, axis=-1, keepdims=True)
    np_logp = (x - xmax - np.log(np_sum)).astype(np.float32)
    np_probs = (ex / np_sum).astype(np.float32)
    np_entropy = (-(np_probs.astype(np.float64) * np_logp.astype(np.float64)).sum(axis=-1)).astype(np.float32)
    fixed_entropy_products_np = (np_probs * np_logp).astype(np.float32)
    fixed_entropy_products = torch.from_numpy(fixed_entropy_products_np.copy())
    torch_sum_fixed_entropy_products = fixed_entropy_products.sum(dim=-1)
    numpy_sum_fixed_entropy_products = np.sum(
        fixed_entropy_products_np.astype(np.float64), axis=-1
    ).astype(np.float32)
    scalar_sum_fixed_entropy_products = np.asarray(
        [sum(float(v) for v in row) for row in fixed_entropy_products_np.astype(np.float64)],
        dtype=np.float32,
    )

    scalar_logp = []
    scalar_probs = []
    reduction_values = [((((i * 73 + 19) % 2003) - 1001) / 10007.0) for i in range(128 * 10)]
    reduction_input = torch.tensor(reduction_values, dtype=torch.float32).reshape(128, 10)
    torch_sum_fixed = reduction_input.sum(dim=-1)
    reduction_np = reduction_input.numpy().astype(np.float64)
    numpy_sum_fixed = np.sum(reduction_np, axis=-1).astype(np.float32)
    scalar_sum_fixed = np.asarray(
        [sum(float(v) for v in row) for row in reduction_np], dtype=np.float32
    )

    scalar_entropy = []
    for row in x:
        m = max(float(v) for v in row)
        exps = [math.exp(float(v) - m) for v in row]
        total = 0.0
        for value in exps:
            total += value
        lp = [float(v) - m - math.log(total) for v in row]
        pr = [v / total for v in exps]
        en = 0.0
        for p, l in zip(pr, lp):
            en -= p * l
        scalar_logp.append(lp)
        scalar_probs.append(pr)
        scalar_entropy.append(en)

    outputs = {
        "fixed_logits": logits,
        "torch_log_softmax": logp,
        "torch_softmax": probs,
        "torch_exp_shifted": exp_shifted,
        "torch_exp_sum": exp_sum,
        "torch_manual_log_softmax": manual_logp,
        "torch_manual_softmax": manual_probs,
        "torch_entropy": entropy,
        "numpy_log_softmax_reference": torch.from_numpy(np_logp.copy()),
        "numpy_softmax_reference": torch.from_numpy(np_probs.copy()),
        "numpy_entropy_reference": torch.from_numpy(np_entropy.copy()),
        "scalar_log_softmax_reference": torch.tensor(scalar_logp, dtype=torch.float32),
        "scalar_softmax_reference": torch.tensor(scalar_probs, dtype=torch.float32),
        "scalar_entropy_reference": torch.tensor(scalar_entropy, dtype=torch.float32),
        "fixed_reduction_input": reduction_input,
        "torch_sum_fixed_reduction": torch_sum_fixed,
        "numpy_sum_fixed_reduction_reference": torch.from_numpy(numpy_sum_fixed.copy()),
        "scalar_sum_fixed_reduction_reference": torch.from_numpy(scalar_sum_fixed.copy()),
        "fixed_entropy_products": fixed_entropy_products,
        "torch_sum_fixed_entropy_products": torch_sum_fixed_entropy_products,
        "numpy_sum_fixed_entropy_products_reference": torch.from_numpy(numpy_sum_fixed_entropy_products.copy()),
        "scalar_sum_fixed_entropy_products_reference": torch.from_numpy(scalar_sum_fixed_entropy_products.copy()),
    }
    np.savez_compressed(out / "aten_normalization_tensors.npz",
                        **{k: v.detach().cpu().contiguous().numpy() for k, v in outputs.items()})
    report = {
        "audit": "read-only fixed-input ATen softmax/log-softmax/reduction; no checkpoint or training",
        "cpu_model": next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "operations": {k: summary(v) for k, v in outputs.items()},
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_normalization_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cpu_model": report["cpu_model"], "capability": report["cpu_capability"],
                      "operation_count": len(outputs), "training_performed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
