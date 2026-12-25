#!/usr/bin/env python3
"""Read-only source-faithful probe of PyTorch's DEFAULT and AVX2 vector softmax paths."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


CPP = r"""
#include <ATen/cpu/vec/vec.h>
#include <ATen/cpu/vec/functional.h>
#include <algorithm>
#include <cstdint>

using Vec = at::vec::Vectorized<float>;

extern "C" void softmax_probe(
    const float* input, float* exp_out, float* sum_out,
    float* probs_out, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* row = input + r * dim;
    float* exp_row = exp_out + r * dim;
    float* prob_row = probs_out + r * dim;
    const float max_value = at::vec::reduce_all<float>(
        [](Vec& a, Vec& b) { return at::vec::maximum(a, b); }, row, dim);
    at::vec::map(
        [max_value](Vec x) { return (x - Vec(max_value)).exp(); },
        exp_row, row, dim);
    const float sum_value = at::vec::reduce_all<float>(
        [](Vec a, Vec b) { return a + b; }, exp_row, dim);
    sum_out[r] = sum_value;
    const float reciprocal = 1.0f / sum_value;
    at::vec::map(
        [reciprocal](Vec x) { return x * Vec(reciprocal); },
        prob_row, exp_row, dim);
  }
}

extern "C" void logsoftmax_probe(
    const float* input, float* sum_out, float* logsum_out,
    float* output, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* row = input + r * dim;
    float* out = output + r * dim;
    const float max_value = at::vec::reduce_all<float>(
        [](Vec& a, Vec& b) { return at::vec::maximum(a, b); }, row, dim);
    const float sum_value = at::vec::map_reduce_all<float>(
        [max_value](Vec x) { return (x - Vec(max_value)).exp(); },
        [](Vec a, Vec b) { return a + b; }, row, dim);
    sum_out[r] = sum_value;
    Vec log_vec = Vec(sum_value).log();
    float log_value = 0.0f;
    log_vec.store(&log_value, 1);
    logsum_out[r] = log_value;
    at::vec::map(
        [max_value, log_value](Vec x) {
          return x - Vec(max_value) - Vec(log_value);
        }, out, row, dim);
  }
}

extern "C" void entropy_probe(
    const float* probs, const float* logp, float* entropy,
    int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* p = probs + r * dim;
    const float* l = logp + r * dim;
    const float sum = at::vec::map2_reduce_all<float>(
        [](Vec a, Vec b) { return a * b; },
        [](Vec a, Vec b) { return a + b; }, p, l, dim);
    entropy[r] = -sum;
  }
}
"""


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "different_values": int(np.count_nonzero(a != b)),
        "max_abs_difference": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
    }


def compile_variant(source: Path, output: Path, capability: str, torch_root: Path) -> dict:
    compiler = shutil.which("g++")
    if compiler is None:
        return {"ok": False, "error": "g++ unavailable"}
    include = torch_root / "include"
    api_include = include / "torch" / "csrc" / "api" / "include"
    lib = torch_root / "lib"
    flags = ["-mavx2", "-mfma"] if capability == "AVX2" else []
    cmd = [
        compiler, "-shared", "-fPIC", "-O2", "-std=c++17",
        f"-DCPU_CAPABILITY={capability}", f"-DCPU_CAPABILITY_{capability}",
        *flags, "-I", str(include), "-I", str(api_include),
        str(source), "-L", str(lib), f"-Wl,-rpath,{lib}",
        "-Wl,--no-as-needed", "-ltorch_cpu", "-lc10", "-o", str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "ok": result.returncode == 0,
        "returncode": result.returncode,
        "command": cmd,
        "stdout": result.stdout[-3000:],
        "stderr": result.stderr[-6000:],
    }


def load_variant(path: Path):
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.POINTER(ctypes.c_float)
    for name in ("softmax_probe", "logsoftmax_probe", "entropy_probe"):
        fn = getattr(lib, name)
        fn.restype = None
    lib.softmax_probe.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    lib.logsoftmax_probe.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    lib.entropy_probe.argtypes = [ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    return lib


def run_variant(lib, x: np.ndarray) -> dict:
    rows, dim = x.shape
    exp_out = np.empty_like(x)
    sums = np.empty((rows,), dtype=np.float32)
    probs = np.empty_like(x)
    logsoftmax_sums = np.empty((rows,), dtype=np.float32)
    log_sums = np.empty((rows,), dtype=np.float32)
    logp = np.empty_like(x)
    entropy = np.empty((rows,), dtype=np.float32)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_probe(ptr(x), ptr(exp_out), ptr(sums), ptr(probs), rows, dim)
    lib.logsoftmax_probe(ptr(x), ptr(logsoftmax_sums), ptr(log_sums), ptr(logp), rows, dim)
    lib.entropy_probe(ptr(probs), ptr(logp), ptr(entropy), rows, dim)
    return {"vec_exp": exp_out, "softmax_sum": sums, "softmax": probs,
            "logsoftmax_sum": logsoftmax_sums, "logsum": log_sums,
            "logsoftmax": logp, "entropy": entropy}


def main():
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(128 * 10)]
    logits = torch.tensor(vals, dtype=torch.float32).reshape(128, 10)
    x = logits.numpy().copy()
    current_cap = torch.backends.cpu.get_cpu_capability()
    torch_probs = torch.softmax(logits, dim=-1).numpy()
    torch_logp = torch.log_softmax(logits, dim=-1).numpy()
    torch_entropy = (-(torch.softmax(logits, dim=-1) * torch.log_softmax(logits, dim=-1)).sum(dim=-1)).numpy()

    torch_root = Path(torch.__file__).parent
    variants = {}
    compile_reports = {}
    with tempfile.TemporaryDirectory(prefix="aten-vec-softmax-") as td:
        tmp = Path(td)
        source = tmp / "vec_softmax_probe.cpp"
        source.write_text(CPP)
        for capability in ("DEFAULT", "AVX2"):
            so = tmp / f"vec_probe_{capability.lower()}.so"
            compile_reports[capability] = compile_variant(source, so, capability, torch_root)
            if compile_reports[capability]["ok"]:
                variants[capability] = run_variant(load_variant(so), x)

    arrays = {}
    for cap, values in variants.items():
        for name, a in values.items():
            arrays[f"{cap.lower()}_{name}"] = a
    arrays.update({
        "torch_softmax_current": torch_probs,
        "torch_logsoftmax_current": torch_logp,
        "torch_entropy_current": torch_entropy,
        "fixed_logits": x,
    })
    np.savez_compressed(out / "aten_vec_softmax_dispatch_tensors.npz", **arrays)

    comparisons = {}
    for cap, values in variants.items():
        comparisons[cap] = {
            "softmax_equals_current_torch_when_selected": bool(
                current_cap != cap or np.array_equal(values["softmax"], torch_probs)),
            "logsoftmax_equals_current_torch_when_selected": bool(
                current_cap != cap or np.array_equal(values["logsoftmax"], torch_logp)),
            "softmax_vs_current_torch": stats(values["softmax"], torch_probs),
            "logsoftmax_vs_current_torch": stats(values["logsoftmax"], torch_logp),
            "entropy_vs_current_torch": stats(values["entropy"], torch_entropy),
            "vec_exp_sha256": digest(values["vec_exp"]),
            "softmax_sha256": digest(values["softmax"]),
            "logsoftmax_sha256": digest(values["logsoftmax"]),
            "entropy_sha256": digest(values["entropy"]),
        }
    cross = {}
    if "DEFAULT" in variants and "AVX2" in variants:
        for name in ("vec_exp", "softmax_sum", "softmax", "logsum", "logsoftmax", "entropy"):
            cross[name] = stats(variants["DEFAULT"][name], variants["AVX2"][name])
    report = {
        "audit": "read-only C++ reproduction of PyTorch Vec softmax/log-softmax and entropy paths",
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "current_cpu_capability": current_cap,
        "input_shape": list(x.shape),
        "compiler": shutil.which("g++"),
        "compile": compile_reports,
        "compiled_variants": sorted(variants),
        "comparisons": comparisons,
        "default_vs_avx2": cross,
        "training_performed": False,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_vec_softmax_dispatch_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cpu_model": report["cpu_model"],
        "current_cpu_capability": current_cap,
        "compiled_variants": report["compiled_variants"],
        "default_vs_avx2": cross,
        "training_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
