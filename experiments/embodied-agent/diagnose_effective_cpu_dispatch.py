"""Diagnostics-only audit of effective NumPy, OpenBLAS, and ATen CPU dispatch.

No checkpoints are loaded, no environment is stepped, and no training occurs.
All dispatch controls must be supplied by the calling process before imports.
"""
from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import platform
import warnings
from pathlib import Path


def _openblas_runtime_symbols(threadpools):
    candidates = (
        "openblas_get_corename",
        "openblas_get_corename64_",
        "scipy_openblas_get_corename",
        "scipy_openblas_get_corename64_",
        "openblas_get_config",
        "openblas_get_config64_",
        "scipy_openblas_get_config",
        "scipy_openblas_get_config64_",
    )
    results = []
    for pool in threadpools:
        if pool.get("internal_api") != "openblas":
            continue
        library_path = pool.get("filepath")
        row = {"filepath": library_path, "threadpoolctl_architecture": pool.get("architecture")}
        try:
            library = ctypes.CDLL(library_path)
            found = []
            for symbol in candidates:
                try:
                    function = getattr(library, symbol)
                    function.restype = ctypes.c_char_p
                    function.argtypes = []
                    raw = function()
                    value = raw.decode("utf-8", errors="replace") if raw else None
                    found.append({"symbol": symbol, "value": value})
                except AttributeError:
                    continue
                except Exception as exc:  # diagnostic only; keep probing other symbols
                    found.append({"symbol": symbol, "error": repr(exc)})
            row["exported_runtime_values"] = found
        except Exception as exc:
            row["load_error"] = repr(exc)
        results.append(row)
    return results


def _cpu_model_name():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unavailable"


def main():
    output = Path(os.environ.get("CPU_DISPATCH_AUDIT_OUTPUT", "effective_cpu_dispatch.json"))
    output.parent.mkdir(parents=True, exist_ok=True)

    import_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import numpy as np
        import torch
        import threadpoolctl
    import_warnings = [
        {"category": item.category.__name__, "message": str(item.message)}
        for item in caught
    ]

    threadpools = threadpoolctl.threadpool_info()
    dispatch_info = None
    dispatch_error = None
    try:
        dispatch_info = np.lib.introspect.opt_func_info(
            func_name="add|subtract|multiply|divide|absolute|sqrt|maximum|minimum",
            signature="float32|float64",
        )
    except Exception as exc:
        dispatch_error = repr(exc)

    runtime_stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(runtime_stream):
            np.show_runtime()
        numpy_show_runtime = runtime_stream.getvalue()
    except Exception as exc:
        numpy_show_runtime = "unavailable: " + repr(exc)

    numpy_umath = np._core._multiarray_umath
    cpu_features = getattr(numpy_umath, "__cpu_features__", {})
    report = {
        "experiment": "effective CPU dispatch diagnostics only; no training or checkpoint access",
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model_name(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_cpu_capability": (
                torch.backends.cpu.get_cpu_capability()
                if hasattr(torch.backends, "cpu") and hasattr(torch.backends.cpu, "get_cpu_capability")
                else "unavailable"
            ),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "ATEN_CPU_CAPABILITY",
                "OPENBLAS_CORETYPE",
                "OPENBLAS_VERBOSE",
                "NPY_DISABLE_CPU_FEATURES",
                "NPY_ENABLE_CPU_FEATURES",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        "numpy_dispatch": {
            "baseline": list(getattr(numpy_umath, "__cpu_baseline__", ())),
            "compiled_dispatch_targets": list(getattr(numpy_umath, "__cpu_dispatch__", ())),
            "hardware_cpu_feature_flags": {
                key: bool(value)
                for key, value in sorted(cpu_features.items())
                if key.startswith(("AVX", "FMA"))
            },
            "selected_function_implementations": dispatch_info,
            "selected_function_implementations_error": dispatch_error,
            "show_runtime": numpy_show_runtime,
        },
        "openblas": {
            "threadpoolctl": threadpools,
            "runtime_api": _openblas_runtime_symbols(threadpools),
        },
        "import_warnings": import_warnings,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": False,
        "checkpoints_loaded": False,
        "checkpoints_modified": False,
        "production_or_browser_simulation_changed": False,
        "main_modified": False,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
