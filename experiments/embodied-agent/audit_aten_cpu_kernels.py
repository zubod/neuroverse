#!/usr/bin/env python3
"""Read-only ATen/PyTorch CPU kernel and build/runtime fingerprint audit.

No project checkpoint is loaded. No optimizer, environment, training, or
checkpoint-writing operation is performed. Fixed tensors are generated from
Python integer arithmetic so every runner receives identical inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_info


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().tobytes()


def fixed_tensor(count: int, mul: int, add: int, mod: int, scale: float) -> torch.Tensor:
    values = [(((i * mul + add) % mod) - (mod // 2)) / scale for i in range(count)]
    return torch.tensor(values, dtype=torch.float32)


def cpu_info() -> dict:
    result = {"model": platform.processor() or platform.machine(), "flags": []}
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        for line in lines:
            if line.lower().startswith("model name"):
                result["model"] = line.split(":", 1)[1].strip()
                break
        for line in lines:
            if line.lower().startswith("flags"):
                result["flags"] = line.split(":", 1)[1].strip().split()
                break
    except OSError:
        pass
    return result


def mapped_numeric_libraries() -> list[str]:
    needles = ("libtorch", "libc10", "openblas", "libblas", "libmkl", "onednn", "dnnl", "gomp", "iomp", "omp")
    found = set()
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            lower = line.lower()
            if any(token in lower for token in needles) and "/" in line:
                found.add(line.split()[-1])
    except OSError:
        pass
    return sorted(found)


def summarize(name: str, tensor: torch.Tensor) -> dict:
    raw = tensor_bytes(tensor)
    arr = tensor.detach().cpu().contiguous().numpy()
    return {
        "sha256": sha256(raw),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "mean": float(arr.mean()) if arr.size else 0.0,
        "max_abs": float(np.max(np.abs(arr))) if arr.size else 0.0,
    }


def main() -> None:
    output = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    # Matrix shapes deliberately cover both a compact GEMM and the policy
    # network's 25->64 and 64->64 linear dimensions.
    a1 = fixed_tensor(32 * 64, 37, 11, 997, 997.0).reshape(32, 64)
    b1 = fixed_tensor(64 * 48, 19, 7, 991, 991.0).reshape(64, 48)
    a2 = fixed_tensor(128 * 25, 37, 17, 997, 997.0).reshape(128, 25)
    b2 = fixed_tensor(25 * 64, 23, 5, 983, 983.0).reshape(25, 64)
    a3 = fixed_tensor(128 * 64, 29, 13, 977, 977.0).reshape(128, 64)
    b3 = fixed_tensor(64 * 64, 31, 3, 971, 971.0).reshape(64, 64)
    bias = fixed_tensor(64, 7, 2, 127, 127.0)

    outputs = {
        "mm_compact": torch.mm(a1, b1),
        "matmul_compact": torch.matmul(a1, b1),
        "addmm_compact": torch.addmm(torch.zeros((32, 48)), a1, b1),
        "linear_25_to_64": F.linear(a2, b2.T.contiguous(), bias),
        "mm_policy_64_to_64": torch.mm(a3, b3),
        "linear_policy_64_to_64": F.linear(a3, b3.T.contiguous(), bias),
    }

    # A portable, deliberately slow Python-float reference for a small slice.
    # This is not treated as a bitwise oracle: it localizes numerical behavior
    # relative to a straightforward scalar accumulation order.
    ref_rows = 4
    ref_cols = 8
    ref_k = 64
    scalar = []
    for i in range(ref_rows):
        row = []
        for j in range(ref_cols):
            acc = 0.0
            for k in range(ref_k):
                acc += float(a1[i, k]) * float(b1[k, j])
            row.append(acc)
        scalar.append(row)
    outputs["scalar_reference_slice"] = torch.tensor(scalar, dtype=torch.float64)
    outputs["torch_mm_reference_slice"] = outputs["mm_compact"][:ref_rows, :ref_cols].to(torch.float64)
    outputs["scalar_reference_abs_error"] = (
        outputs["torch_mm_reference_slice"] - outputs["scalar_reference_slice"]
    ).abs()

    summaries = {name: summarize(name, tensor) for name, tensor in outputs.items()}
    np.savez_compressed(
        output / "aten_cpu_kernel_tensors.npz",
        **{name: tensor.detach().cpu().contiguous().numpy() for name, tensor in outputs.items()},
    )

    config_show = torch.__config__.show()
    parallel_info = torch.__config__.parallel_info()
    (output / "torch_build_config.txt").write_text(config_show + "\n\n--- parallel_info ---\n" + parallel_info + "\n")
    report = {
        "audit": "read-only ATen/PyTorch CPU kernel fingerprint; no project checkpoint loaded",
        "cpu": cpu_info(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "torch_build_config_sha256": sha256(config_show.encode()),
        "torch_parallel_info_sha256": sha256(parallel_info.encode()),
        "torch_build_config": config_show,
        "torch_parallel_info": parallel_info,
        "runtime": {
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "threadpools": threadpool_info(),
            "mapped_numeric_libraries": mapped_numeric_libraries(),
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "ATEN_CPU_CAPABILITY", "OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NPY_DISABLE_CPU_FEATURES",
            )
        },
        "operations": summaries,
        "scalar_reference": {
            "method": "Python float accumulation in ascending k order; small 4x8x64 slice",
            "max_abs_error": float(outputs["scalar_reference_abs_error"].max()),
            "mean_abs_error": float(outputs["scalar_reference_abs_error"].mean()),
            "warning": "reference is a diagnostic comparison, not a claim of correctly-rounded exact arithmetic",
        },
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (output / "aten_cpu_kernel_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cpu_model": report["cpu"]["model"],
        "torch_cpu_capability": report["runtime"]["cpu_capability"],
        "torch_build_config_sha256": report["torch_build_config_sha256"],
        "operation_count": len(summaries),
        "checkpoint_loaded": False,
        "training_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
