#!/usr/bin/env python3
# [cpu-aten-kernel-audit] action-vector batch and intra-op thread matrix
# [cpu-aten-kernel-audit] dimension and non-contiguous layout matrix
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
    if capability == "AVX2":
        flags = ["-mavx2", "-mfma"]
    elif capability == "AVX512":
        flags = ["-mavx512f", "-mavx512cd", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mfma"]
    else:
        flags = []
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
    for name in ("softmax_probe", "logsoftmax_probe"):
        fn = getattr(lib, name)
        fn.restype = None
    lib.softmax_probe.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    lib.logsoftmax_probe.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    return lib


def run_variant(lib, x: np.ndarray) -> dict:
    rows, dim = x.shape
    exp_out = np.empty_like(x)
    sums = np.empty((rows,), dtype=np.float32)
    probs = np.empty_like(x)
    logsoftmax_sums = np.empty((rows,), dtype=np.float32)
    log_sums = np.empty((rows,), dtype=np.float32)
    logp = np.empty_like(x)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_probe(ptr(x), ptr(exp_out), ptr(sums), ptr(probs), rows, dim)
    lib.logsoftmax_probe(ptr(x), ptr(logsoftmax_sums), ptr(log_sums), ptr(logp), rows, dim)
    return {"vec_exp": exp_out, "softmax_sum": sums, "softmax": probs,
            "logsoftmax_sum": logsoftmax_sums, "logsum": log_sums,
            "logsoftmax": logp}


def main():
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    current_cap = torch.backends.cpu.get_cpu_capability()
    requested_cap = os.environ.get("ATEN_CPU_CAPABILITY", "").strip().upper()
    if requested_cap == "AVX512" and current_cap != "AVX512":
        raise RuntimeError(
            f"AVX-512 was requested but PyTorch selected {current_cap}; refusing an unsafe or mislabeled probe"
        )
    torch_root = Path(torch.__file__).parent
    compile_reports = {}
    arrays = {}
    shapes_report = {}
    # Cover tails around both AVX2 (8-wide) and AVX-512 (16-wide) float vectors.
    dims = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65)
    rows = 128
    layout_specs = {
        "contiguous": lambda d: (d, 1),
        "row_padded": lambda d: (d + 3, 1),
        "transposed_storage": lambda d: (1, rows),
        "column_stride_2": lambda d: (d * 2, 2),
    }

    with tempfile.TemporaryDirectory(prefix="aten-vec-softmax-") as td:
        tmp = Path(td)
        source = tmp / "vec_softmax_probe.cpp"
        source.write_text(CPP)
        libraries = {}
        capabilities = ["DEFAULT", "AVX2"]
        if current_cap == "AVX512":
            capabilities.append("AVX512")
        for capability in capabilities:
            so = tmp / f"vec_probe_{capability.lower()}.so"
            compile_reports[capability] = compile_variant(source, so, capability, torch_root)
            if compile_reports[capability]["ok"]:
                libraries[capability] = load_variant(so)

        for dim in dims:
            vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
            base = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
            x = base.numpy().copy()
            contiguous_torch_probs = torch.softmax(base, dim=-1).numpy().copy()
            contiguous_torch_logp = torch.log_softmax(base, dim=-1).numpy().copy()
            variants = {cap: run_variant(lib, x) for cap, lib in libraries.items()}

            for name, value in {
                "fixed_logits": x,
                "torch_softmax_contiguous": contiguous_torch_probs,
                "torch_logsoftmax_contiguous": contiguous_torch_logp,
            }.items():
                arrays[f"dim{dim}_{name}"] = value

            layout_report = {}
            for layout_name, stride_fn in layout_specs.items():
                strides = stride_fn(dim)
                layout_tensor = torch.empty_strided((rows, dim), strides, dtype=torch.float32)
                layout_tensor.copy_(base)
                layout_probs = torch.softmax(layout_tensor, dim=-1)
                layout_logp = torch.log_softmax(layout_tensor, dim=-1)
                probs_np = layout_probs.contiguous().numpy().copy()
                logp_np = layout_logp.contiguous().numpy().copy()
                layout_report[layout_name] = {
                    "input_strides": list(layout_tensor.stride()),
                    "input_is_contiguous": bool(layout_tensor.is_contiguous()),
                    "softmax_vs_contiguous": stats(probs_np, contiguous_torch_probs),
                    "logsoftmax_vs_contiguous": stats(logp_np, contiguous_torch_logp),
                    "softmax_equals_contiguous": bool(np.array_equal(probs_np, contiguous_torch_probs)),
                    "logsoftmax_equals_contiguous": bool(np.array_equal(logp_np, contiguous_torch_logp)),
                }
                arrays[f"dim{dim}_{layout_name}_torch_softmax"] = probs_np
                arrays[f"dim{dim}_{layout_name}_torch_logsoftmax"] = logp_np

            comparisons = {}
            for cap, values in variants.items():
                comparisons[cap] = {
                    "softmax_equals_current_torch_when_selected": bool(
                        current_cap != cap or np.array_equal(values["softmax"], contiguous_torch_probs)),
                    "logsoftmax_equals_current_torch_when_selected": bool(
                        current_cap != cap or np.array_equal(values["logsoftmax"], contiguous_torch_logp)),
                    "softmax_vs_current_torch": stats(values["softmax"], contiguous_torch_probs),
                    "logsoftmax_vs_current_torch": stats(values["logsoftmax"], contiguous_torch_logp),
                    "vec_exp_sha256": digest(values["vec_exp"]),
                    "softmax_sha256": digest(values["softmax"]),
                    "logsoftmax_sha256": digest(values["logsoftmax"]),
                }
                for name, value in values.items():
                    arrays[f"dim{dim}_{cap.lower()}_{name}"] = value

            cross = {}
            if "DEFAULT" in variants and "AVX2" in variants:
                for name in ("vec_exp", "softmax_sum", "logsoftmax_sum", "softmax", "logsum", "logsoftmax"):
                    cross[name] = stats(variants["DEFAULT"][name], variants["AVX2"][name])
            cross_avx512 = {}
            if "DEFAULT" in variants and "AVX512" in variants:
                for name in ("vec_exp", "softmax_sum", "logsoftmax_sum", "softmax", "logsum", "logsoftmax"):
                    cross_avx512[name] = stats(variants["DEFAULT"][name], variants["AVX512"][name])
            avx2_vs_avx512 = {}
            if "AVX2" in variants and "AVX512" in variants:
                for name in ("vec_exp", "softmax_sum", "logsoftmax_sum", "softmax", "logsum", "logsoftmax"):
                    avx2_vs_avx512[name] = stats(variants["AVX2"][name], variants["AVX512"][name])
            shapes_report[str(dim)] = {
                "input_shape": [rows, dim],
                "comparisons_to_native_torch": comparisons,
                "default_vs_avx2": cross,
                "default_vs_avx512": cross_avx512,
                "avx2_vs_avx512": avx2_vs_avx512,
                "input_layouts": layout_report,
            }

    # Batch-size sweep for policy-like action vectors. Rows are independent in
    # the last-dimension kernel; compare every small batch with the same prefix
    # of a 128-row fixed input and compare native threading configurations.
    batch_dims = (2, 3, 4, 6, 7, 8, 9, 10, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65)
    batch_sizes = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128)
    batch_report = {}
    for dim in batch_dims:
        vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
        full = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
        full_probs = torch.softmax(full, dim=-1).numpy().copy()
        full_logp = torch.log_softmax(full, dim=-1).numpy().copy()
        dim_report = {}
        for batch_size in batch_sizes:
            logits = full[:batch_size].contiguous()
            x_batch = logits.numpy().copy()
            native_probs = torch.softmax(logits, dim=-1).numpy().copy()
            native_logp = torch.log_softmax(logits, dim=-1).numpy().copy()
            variants = {cap: run_variant(lib, x_batch) for cap, lib in libraries.items()}
            cap_comparisons = {}
            for cap, values in variants.items():
                cap_comparisons[cap] = {
                    "softmax_vs_native": stats(values["softmax"], native_probs),
                    "logsoftmax_vs_native": stats(values["logsoftmax"], native_logp),
                    "matches_native_when_selected": bool(
                        current_cap != cap or (
                            np.array_equal(values["softmax"], native_probs)
                            and np.array_equal(values["logsoftmax"], native_logp)
                        )
                    ),
                }
            cross = {}
            if "DEFAULT" in variants and "AVX2" in variants:
                cross = {
                    name: stats(variants["DEFAULT"][name], variants["AVX2"][name])
                    for name in ("vec_exp", "softmax_sum", "logsoftmax_sum", "logsum", "softmax", "logsoftmax")
                }
            key = f"dim{dim}_rows{batch_size}"
            arrays[f"{key}_input"] = x_batch
            arrays[f"{key}_native_softmax"] = native_probs
            arrays[f"{key}_native_logsoftmax"] = native_logp
            for cap, values in variants.items():
                for name, value in values.items():
                    arrays[f"{key}_{cap.lower()}_{name}"] = value
            dim_report[str(batch_size)] = {
                "input_shape": [batch_size, dim],
                "native_softmax_vs_128_row_prefix": stats(native_probs, full_probs[:batch_size]),
                "native_logsoftmax_vs_128_row_prefix": stats(native_logp, full_logp[:batch_size]),
                "matches_128_row_prefix": bool(
                    np.array_equal(native_probs, full_probs[:batch_size])
                    and np.array_equal(native_logp, full_logp[:batch_size])
                ),
                "comparisons_to_native_torch": cap_comparisons,
                "default_vs_avx2": cross,
            }
        batch_report[str(dim)] = dim_report

    thread_dims = (7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65)
    thread_batches = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128)
    thread_counts = (1, 2, 4)
    thread_report = {}
    for dim in thread_dims:
        vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
        full = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
        dim_report = {}
        reference_probs = {}
        reference_logp = {}
        for thread_count in thread_counts:
            torch.set_num_threads(thread_count)
            count_report = {}
            for batch_size in thread_batches:
                logits = full[:batch_size]
                probs = torch.softmax(logits, dim=-1).numpy().copy()
                logp = torch.log_softmax(logits, dim=-1).numpy().copy()
                if thread_count == 1:
                    reference_probs[batch_size] = probs
                    reference_logp[batch_size] = logp
                count_report[str(batch_size)] = {
                    "softmax_vs_single_thread": stats(probs, reference_probs[batch_size]),
                    "logsoftmax_vs_single_thread": stats(logp, reference_logp[batch_size]),
                    "matches_single_thread": bool(
                        np.array_equal(probs, reference_probs[batch_size])
                        and np.array_equal(logp, reference_logp[batch_size])
                    ),
                }
                arrays[f"thread{thread_count}_dim{dim}_rows{batch_size}_softmax"] = probs
                arrays[f"thread{thread_count}_dim{dim}_rows{batch_size}_logsoftmax"] = logp
            dim_report[str(thread_count)] = count_report
        thread_report[str(dim)] = dim_report
    torch.set_num_threads(1)

    np.savez_compressed(out / "aten_vec_softmax_dispatch_tensors.npz", **arrays)
    report = {
        "audit": "read-only C++ reproduction of PyTorch Vec softmax/log-softmax across dimensions and input layouts",
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "current_cpu_capability": current_cap,
        "tested_last_dimensions": list(dims),
        "tested_input_layouts": list(layout_specs),
        "tested_batch_dimensions": list(batch_dims),
        "tested_batch_sizes": list(batch_sizes),
        "tested_thread_counts": list(thread_counts),
        "tested_thread_dimensions": list(thread_dims),
        "tested_thread_batch_sizes": list(thread_batches),
        "batch_size_sweep": batch_report,
        "thread_count_sweep": thread_report,
        "compiler": shutil.which("g++"),
        "compile": compile_reports,
        "compiled_variants": sorted(libraries),
        "shapes": shapes_report,
        "training_performed": False,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_vec_softmax_dispatch_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    summary = {
        dim: {
            "softmax": data["default_vs_avx2"].get("softmax", {}).get("different_values"),
            "logsoftmax": data["default_vs_avx2"].get("logsoftmax", {}).get("different_values"),
            "noncontiguous_layouts_bitwise_equal": all(
                item["softmax_equals_contiguous"] and item["logsoftmax_equals_contiguous"]
                for name, item in data["input_layouts"].items() if name != "contiguous"
            ),
        }
        for dim, data in shapes_report.items()
    }
    print(json.dumps({
        "cpu_model": report["cpu_model"],
        "current_cpu_capability": current_cap,
        "compiled_variants": report["compiled_variants"],
        "shape_layout_summary": summary,
        "batch_prefix_all_equal": all(
            item["matches_128_row_prefix"]
            for dim in batch_report.values() for item in dim.values()
        ),
        "thread_count_all_equal": all(
            item["matches_single_thread"]
            for dim in thread_report.values() for count in dim.values() for item in count.values()
        ),
        "training_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
