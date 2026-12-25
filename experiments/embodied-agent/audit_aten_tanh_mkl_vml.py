#!/usr/bin/env python3
"""Read-only direct oneMKL VML Tanh reproduction and isolated local backward audit.

No optimizer, environment, training, checkpoint, or simulation operations occur.
Direct VML is called only when the header package release matches the PyTorch
oneMKL release reported by the build configuration.
"""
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


def fixed_inputs() -> np.ndarray:
    values = [((((i * 37 + 17) % 997) - 498) / 503.0) for i in range(128)]
    return np.asarray(values, dtype=np.float32)


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def bit_pattern(value: np.float32) -> str:
    return f"0x{int(np.asarray(value, dtype=np.float32).view(np.uint32)):08x}"


def mapped_libraries() -> list[str]:
    found = set()
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            path = line.split()[-1]
            low = path.lower()
            if path.startswith("/") and any(x in low for x in ("libtorch", "libmkl", "libiomp", "libomp")):
                found.add(path)
    except OSError:
        pass
    return sorted(found)


def find_headers() -> tuple[Path | None, dict]:
    candidates = []
    package_version = None
    try:
        dist = importlib.metadata.distribution("mkl-include")
        package_version = dist.version
        candidates.extend(
            dist.locate_file(item) for item in (dist.files or [])
            if Path(str(item)).name == "mkl_vml_defines.h"
        )
    except importlib.metadata.PackageNotFoundError:
        pass
    candidates.extend([
        Path(sys.prefix) / "include" / "mkl_vml_defines.h",
        Path("/usr/include/mkl_vml_defines.h"),
        Path("/opt/intel/oneapi/mkl/latest/include/mkl_vml_defines.h"),
    ])
    for header in candidates:
        if not header.is_file():
            continue
        version_header = header.parent / "mkl_version.h"
        if not version_header.exists():
            continue
        source = header.read_text(errors="replace") + "\n" + version_header.read_text(errors="replace")
        constants = {}
        for name in ("VML_HA", "VML_LA", "VML_EP", "VML_FTZDAZ_OFF", "VML_ERRMODE_IGNORE"):
            match = re.search(r"^\s*#\s*define\s+" + name + r"\s+(0x[0-9A-Fa-f]+|[0-9]+)\b", source, re.M)
            if match:
                constants[name] = int(match.group(1), 0)
        macros = {}
        for name in ("__INTEL_MKL__", "__INTEL_MKL_MINOR__", "__INTEL_MKL_UPDATE__"):
            match = re.search(r"^\s*#\s*define\s+" + name + r"\s+([0-9]+)\b", source, re.M)
            if match:
                macros[name] = int(match.group(1))
        macro_version = None
        if len(macros) == 3:
            macro_version = f'{macros["__INTEL_MKL__"]}.{macros["__INTEL_MKL_MINOR__"]}.{macros["__INTEL_MKL_UPDATE__"]}'
        return header, {
            "package_version": package_version,
            "macro_version": macro_version,
            "constants": constants,
            "version_macros": macros,
        }
    return None, {"package_version": package_version, "macro_version": None,
                  "constants": {}, "version_macros": {}}


def normalize_release(value: str | None) -> str | None:
    if value is None:
        return None
    parts = value.split(".")
    while len(parts) > 2 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts)


def torch_mkl_version() -> str | None:
    config = torch.__config__.show()
    match = re.search(r"oneAPI Math Kernel Library Version\s+([0-9.]+)", config)
    if not match:
        match = re.search(r"Intel\(R\) oneAPI Math Kernel Library Version\s+([0-9.]+)", config)
    return match.group(1) if match else None


def locate_vms_tanh() -> tuple[object | None, str | None]:
    handles = []
    try:
        handles.append((ctypes.CDLL(None), "process-global"))
    except OSError:
        pass
    for path in mapped_libraries():
        try:
            handles.append((ctypes.CDLL(path), path))
        except OSError:
            pass
    for handle, path in handles:
        try:
            return getattr(handle, "vmsTanh"), path
        except AttributeError:
            continue
    return None, None


def direct_vml(x: np.ndarray, symbol: object, mode: int) -> np.ndarray:
    fn = symbol
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
                   ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn.restype = None
    src = np.ascontiguousarray(x, dtype=np.float32)
    dst = np.empty_like(src)
    fn(ctypes.c_int32(src.size),
       src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       ctypes.c_int64(mode))
    return dst


def main() -> None:
    out = Path(os.environ.get("ATEN_KERNEL_AUDIT_OUTPUT", "artifacts/aten_cpu_kernel_audit"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    x_np = fixed_inputs()
    x = torch.from_numpy(x_np.copy())
    torch_y = torch.tanh(x).detach().numpy()
    numpy_y = np.tanh(x_np).astype(np.float32)

    libm = ctypes.CDLL("libm.so.6")
    tanhf = libm.tanhf
    tanhf.argtypes = [ctypes.c_float]
    tanhf.restype = ctypes.c_float
    tanh = libm.tanh
    tanh.argtypes = [ctypes.c_double]
    tanh.restype = ctypes.c_double
    libm_float_y = np.asarray([tanhf(float(v)) for v in x_np], dtype=np.float32)
    libm_double_y = np.asarray([tanh(float(v)) for v in x_np], dtype=np.float64).astype(np.float32)

    header, header_info = find_headers()
    runtime_version = torch_mkl_version()
    package_version = header_info["package_version"]
    version_match = bool(runtime_version and package_version and
                         normalize_release(runtime_version) == normalize_release(package_version))
    constants = header_info["constants"]
    required = ("VML_HA", "VML_LA", "VML_EP", "VML_FTZDAZ_OFF", "VML_ERRMODE_IGNORE")
    constants_complete = all(k in constants for k in required)
    symbol, symbol_path = locate_vms_tanh()

    vml_outputs = {}
    vml_status = "not_run"
    if symbol is not None and header is not None and version_match and constants_complete:
        base_mode = constants["VML_HA"] | constants["VML_FTZDAZ_OFF"] | constants["VML_ERRMODE_IGNORE"]
        vml_outputs["vml_ha_exact_mode"] = direct_vml(x_np, symbol, base_mode)
        vml_status = "executed"
        if np.array_equal(vml_outputs["vml_ha_exact_mode"], torch_y):
            for label in ("LA", "EP"):
                mode = constants[f"VML_{label}"] | constants["VML_FTZDAZ_OFF"] | constants["VML_ERRMODE_IGNORE"]
                vml_outputs[f"vml_{label.lower()}_same_other_modes"] = direct_vml(x_np, symbol, mode)

    # Isolate the actual ATen backward kernel (one TensorIterator call).
    # Separate eager tensor arithmetic is not an equivalent kernel-level oracle:
    # compiler/vectorization may round differently across fused operations.
    x_grad = x.detach().clone().requires_grad_(True)
    y_grad = torch.tanh(x_grad)
    dy = torch.full_like(y_grad, 0.7)
    (y_grad * dy).sum().backward()
    autograd_dx = x_grad.grad.detach().numpy()

    def aten_backward_for(output: np.ndarray) -> np.ndarray:
        output_tensor = torch.from_numpy(np.ascontiguousarray(output, dtype=np.float32))
        return torch.ops.aten.tanh_backward(dy, output_tensor).detach().numpy()

    backward_outputs = {
        "autograd_dx": autograd_dx,
        "aten_backward_torch_forward": aten_backward_for(torch_y),
        "aten_backward_numpy_forward": aten_backward_for(numpy_y),
        "aten_backward_libm_tanhf_forward": aten_backward_for(libm_float_y),
    }
    for name, y in vml_outputs.items():
        backward_outputs[f"aten_backward_{name}"] = aten_backward_for(y)

    forward_outputs = {
        "input_float32": x_np,
        "torch_tanh": torch_y,
        "numpy_tanh": numpy_y,
        "libm_tanhf": libm_float_y,
        "libm_tanh_double_cast": libm_double_y,
        **vml_outputs,
    }
    np.savez_compressed(out / "aten_tanh_mkl_vml_tensors.npz",
                        **forward_outputs, **backward_outputs)

    idx = 125
    comparisons = {}
    for name, values in forward_outputs.items():
        if name == "input_float32":
            continue
        comparisons[name] = {
            "index_125_value": float(values[idx]),
            "index_125_bits": bit_pattern(values[idx]),
            "sha256": sha(values),
            "differs_from_torch_count": int(np.count_nonzero(values != torch_y)),
            "max_abs_diff_from_torch": float(np.max(np.abs(values.astype(np.float64) - torch_y.astype(np.float64)))),
        }
    backward_comparisons = {}
    for name, values in backward_outputs.items():
        backward_comparisons[name] = {
            "index_125_value": float(values[idx]),
            "index_125_bits": bit_pattern(values[idx]),
            "sha256": sha(values),
            "differs_from_autograd_count": int(np.count_nonzero(values != autograd_dx)),
            "max_abs_diff_from_autograd": float(np.max(np.abs(values.astype(np.float64) - autograd_dx.astype(np.float64)))),
        }

    skip_reason = None
    if vml_status != "executed":
        skip_reason = ("symbol_unavailable" if symbol is None else
                       "matching_mkl_headers_unavailable" if header is None else
                       "header_runtime_release_mismatch" if not version_match else
                       "required_vml_constants_unavailable")
    report = {
        "audit": "read-only direct oneMKL VML Tanh reproduction and isolated local backward",
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "torch_mkl_version_from_build_config": runtime_version,
        "mkl_include_package_version": package_version,
        "header_path": str(header) if header else None,
        "header_macro_version": header_info.get("macro_version"),
        "header_constants": constants,
        "header_runtime_release_match": version_match,
        "vmsTanh_symbol_found": symbol is not None,
        "vmsTanh_symbol_library": symbol_path,
        "direct_vml_status": vml_status,
        "direct_vml_skip_reason": skip_reason,
        "probe_index": idx,
        "probe_input_float32": float(x_np[idx]),
        "probe_input_bits": bit_pattern(x_np[idx]),
        "probe_dy_float32": 0.7,
        "comparisons": comparisons,
        "backward_comparisons": backward_comparisons,
        "backward_autograd_equals_aten_backward": bool(np.array_equal(autograd_dx, backward_outputs["aten_backward_torch_forward"])),
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "training_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_tanh_mkl_vml_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cpu_model": report["cpu_model"],
        "torch_mkl_version": runtime_version,
        "mkl_include_package_version": package_version,
        "vmsTanh_symbol_found": symbol is not None,
        "direct_vml_status": vml_status,
        "direct_vml_skip_reason": skip_reason,
        "probe_input_bits": report["probe_input_bits"],
        "torch_output_bits": comparisons["torch_tanh"]["index_125_bits"],
        "backward_autograd_equals_aten_backward": report["backward_autograd_equals_aten_backward"],
        "training_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
