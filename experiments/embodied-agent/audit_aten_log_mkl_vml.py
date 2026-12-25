#!/usr/bin/env python3
"""Read-only direct oneMKL VML natural-log reproduction for ATen log."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
from pathlib import Path

import numpy as np
import torch


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def bits(value: np.float32) -> str:
    return f"0x{int(np.asarray(value, dtype=np.float32).view(np.uint32)):08x}"


def mkl_metadata():
    dist = importlib.metadata.distribution("mkl-include")
    candidates = [dist.locate_file(f) for f in (dist.files or [])
                  if Path(str(f)).name == "mkl_vml_defines.h"]
    candidates += [Path(sys.prefix) / "include" / "mkl_vml_defines.h",
                   Path("/usr/include/mkl_vml_defines.h"),
                   Path("/opt/intel/oneapi/mkl/latest/include/mkl_vml_defines.h")]
    header = next((p for p in candidates if p.is_file()), None)
    if header is None:
        return dist.version, None, {}
    vh = header.parent / "mkl_version.h"
    source = header.read_text(errors="replace") + "\n" + (vh.read_text(errors="replace") if vh.exists() else "")
    constants = {}
    for name in ("VML_HA", "VML_LA", "VML_EP", "VML_FTZDAZ_OFF", "VML_ERRMODE_IGNORE"):
        m = re.search(r"^\s*#\s*define\s+" + name + r"\s+(0x[0-9A-Fa-f]+|[0-9]+)\b", source, re.M)
        if m:
            constants[name] = int(m.group(1), 0)
    return dist.version, header, constants


def torch_mkl_version():
    config = torch.__config__.show()
    m = re.search(r"oneAPI Math Kernel Library Version\s+([0-9.]+)", config)
    return m.group(1) if m else None


def normalize(v):
    if not v:
        return None
    parts = v.split(".")
    while len(parts) > 2 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts)


def find_vmsln():
    paths = set()
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            p = line.split()[-1]
            if p.startswith("/") and any(t in p.lower() for t in ("libtorch", "libmkl")):
                paths.add(p)
    except OSError:
        pass
    handles = [(ctypes.CDLL(None), "process-global")]
    for p in sorted(paths):
        try:
            handles.append((ctypes.CDLL(p), p))
        except OSError:
            pass
    for lib, path in handles:
        try:
            return getattr(lib, "vmsLn"), path
        except AttributeError:
            pass
    return None, None


def call_vml(x, fn, mode):
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
                   ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn.restype = None
    src = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    dst = np.empty_like(src)
    fn(ctypes.c_int32(src.size),
       src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       ctypes.c_int64(mode))
    return dst.reshape(x.shape)


def main():
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(128 * 10)]
    logits = torch.tensor(vals, dtype=torch.float32).reshape(128, 10)
    xmax = logits.max(dim=-1, keepdim=True).values
    exp_shifted = torch.exp(logits - xmax)
    exp_sum = exp_shifted.sum(dim=-1, keepdim=True)
    exp_sum_np = exp_sum.detach().numpy().copy()
    torch_ln = torch.log(exp_sum).detach().numpy()

    package_version, header, constants = mkl_metadata()
    runtime_version = torch_mkl_version()
    version_match = bool(runtime_version and package_version and
                         normalize(runtime_version) == normalize(package_version))
    fn, symbol_path = find_vmsln()
    required = ("VML_HA", "VML_LA", "VML_EP", "VML_FTZDAZ_OFF", "VML_ERRMODE_IGNORE")
    constants_ok = all(k in constants for k in required)

    vml = {}
    status = "not_run"
    if fn is not None and header is not None and version_match and constants_ok:
        base = constants["VML_HA"] | constants["VML_FTZDAZ_OFF"] | constants["VML_ERRMODE_IGNORE"]
        vml["vml_ha_exact_mode"] = call_vml(exp_sum_np, fn, base)
        status = "executed"
        if np.array_equal(vml["vml_ha_exact_mode"], torch_ln):
            for mode_name in ("LA", "EP"):
                mode = constants[f"VML_{mode_name}"] | constants["VML_FTZDAZ_OFF"] | constants["VML_ERRMODE_IGNORE"]
                vml[f"vml_{mode_name.lower()}_same_other_modes"] = call_vml(exp_sum_np, fn, mode)

    np_ln = np.log(exp_sum_np.astype(np.float64)).astype(np.float32)
    scalar_ln = np.asarray([np.float32(math.log(float(v))) for v in exp_sum_np.reshape(-1)], dtype=np.float32).reshape(exp_sum_np.shape)
    logits_np = logits.numpy()
    xmax_np = xmax.numpy()
    manual_torch = (logits - xmax - torch.log(exp_sum)).numpy()
    manual_numpy = logits_np - xmax_np - np_ln
    manual_scalar = logits_np - xmax_np - scalar_ln
    manual_vml = {}
    for name, ln in vml.items():
        manual_vml[f"manual_log_softmax_{name}"] = (logits - xmax - torch.from_numpy(ln)).numpy()

    arrays = {
        "exp_sum": exp_sum_np,
        "torch_log_exp_sum": torch_ln,
        "numpy_log_exp_sum": np_ln,
        "scalar_log_exp_sum": scalar_ln,
        "manual_log_softmax_torch": manual_torch,
        "manual_log_softmax_numpy": manual_numpy,
        "manual_log_softmax_scalar": manual_scalar,
        **vml,
        **manual_vml,
    }
    np.savez_compressed(out / "aten_log_mkl_vml_tensors.npz", **arrays)

    comparisons = {}
    for name, a in arrays.items():
        if name == "exp_sum":
            continue
        ref = torch_ln if name.startswith("vml_") or name == "torch_log_exp_sum" else None
        entry = {"sha256": sha(a), "shape": list(a.shape)}
        if ref is not None:
            entry["differs_from_torch_log_count"] = int(np.count_nonzero(a != ref))
            entry["max_abs_diff_from_torch_log"] = float(np.max(np.abs(a.astype(np.float64) - ref.astype(np.float64))))
            entry["index_0_bits"] = bits(a.reshape(-1)[0])
        comparisons[name] = entry

    skip = None
    if status != "executed":
        skip = ("symbol_unavailable" if fn is None else
                "matching_mkl_headers_unavailable" if header is None else
                "header_runtime_release_mismatch" if not version_match else
                "required_vml_constants_unavailable")
    report = {
        "audit": "read-only direct oneMKL VML natural-log reproduction for ATen log",
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_version": torch.__version__,
        "torch_mkl_version": runtime_version,
        "mkl_include_package_version": package_version,
        "header_path": str(header) if header else None,
        "header_runtime_release_match": version_match,
        "header_constants": constants,
        "vmsLn_symbol_found": fn is not None,
        "vmsLn_symbol_library": symbol_path,
        "direct_vml_status": status,
        "direct_vml_skip_reason": skip,
        "input_shape": list(exp_sum_np.shape),
        "comparisons": comparisons,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_log_mkl_vml_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("cpu_model", "cpu_capability", "torch_mkl_version",
        "mkl_include_package_version", "vmsLn_symbol_found", "direct_vml_status",
        "direct_vml_skip_reason", "training_performed")}, sort_keys=True))


if __name__ == "__main__":
    import math
    main()
