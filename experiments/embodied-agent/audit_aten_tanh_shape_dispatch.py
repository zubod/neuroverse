#!/usr/bin/env python3
"""Read-only ATen Tanh shape/layout dispatch audit."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import torch


def fixed(n: int) -> torch.Tensor:
    values = [(((i * 37 + 17) % 997) - 498) / 503.0 for i in range(n)]
    return torch.tensor(values, dtype=torch.float32)


def summary(t: torch.Tensor) -> dict:
    a = t.detach().cpu().contiguous().numpy()
    return {
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        "shape": list(a.shape),
        "stride": list(t.stride()),
        "contiguous": bool(t.is_contiguous()),
        "min": float(a.min()) if a.size else 0.0,
        "max": float(a.max()) if a.size else 0.0,
    }


def main() -> None:
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    outputs = {}
    sizes = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 1024]
    for n in sizes:
        x = fixed(n)
        outputs[f"torch_tanh_n{n}"] = torch.tanh(x)
        outputs[f"numpy_tanh_n{n}"] = torch.from_numpy(np.tanh(x.numpy()).copy())
        outputs[f"scalar_tanh_n{n}"] = torch.tensor([math.tanh(float(v)) for v in x], dtype=torch.float32)

    probe = fixed(128)
    libm = ctypes.CDLL("libm.so.6")
    libm_tanhf = libm.tanhf
    libm_tanhf.argtypes = [ctypes.c_float]
    libm_tanhf.restype = ctypes.c_float
    libm_tanh = libm.tanh
    libm_tanh.argtypes = [ctypes.c_double]
    libm_tanh.restype = ctypes.c_double
    outputs["torch_tanh_batch_128"] = torch.tanh(probe)
    outputs["torch_tanh_scalar_loop_128"] = torch.cat([torch.tanh(probe[i:i+1]) for i in range(128)])
    outputs["numpy_tanh_batch_128"] = torch.from_numpy(np.tanh(probe.numpy()).copy())
    outputs["scalar_math_tanh_batch_128"] = torch.tensor([math.tanh(float(v)) for v in probe], dtype=torch.float32)
    outputs["libm_tanhf_batch_128"] = torch.tensor([libm_tanhf(ctypes.c_float(float(v))) for v in probe], dtype=torch.float32)
    outputs["libm_tanh_double_cast_batch_128"] = torch.tensor([libm_tanh(float(v)) for v in probe], dtype=torch.float32)

    base = fixed(16 * 8).reshape(16, 8)
    outputs["torch_tanh_matrix_contiguous"] = torch.tanh(base)
    outputs["numpy_tanh_matrix_contiguous"] = torch.from_numpy(np.tanh(base.numpy()).copy())
    transposed = base.T
    outputs["torch_tanh_matrix_transposed"] = torch.tanh(transposed)
    outputs["numpy_tanh_matrix_transposed"] = torch.from_numpy(np.tanh(transposed.numpy()).copy())

    np.savez_compressed(out / "aten_tanh_shape_tensors.npz",
                        **{k: v.detach().cpu().contiguous().numpy() for k, v in outputs.items()})
    report = {
        "audit": "read-only ATen Tanh shape/layout dispatch; fixed inputs, no checkpoint or training",
        "cpu_model": next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "sizes": sizes,
        "operations": {k: summary(v) for k, v in outputs.items()},
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_tanh_shape_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cpu_model": report["cpu_model"], "capability": report["cpu_capability"],
                      "operation_count": len(outputs), "training_performed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
