#!/usr/bin/env python3
"""Read-only direct oneMKL VML Tanh reproduction and isolated local backward audit.

No optimizer, environment, training, checkpoint, or simulation operations occur.
Direct VML is called only when its headers and runtime version can be verified.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import math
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
    try:
        dist = importlib.metadata.distribution("mkl-include")
        candidates.extend(dist.locate_file(item) for item in (dist.files or [])
                          if Path(str(item)).name == "mkl_vml_defines.h")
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
        text = header.read_text(errors="replace") + "\\n" + version_header.read_text(errors="replace")
        constants = {}
        for name in ("VML_HA", "VML_LA", "VML_EP", "VML_FTZDAZ_OFF", "VML_ERRMODE_IGNORE"):
            match = re.search(r"^\\s*#\\s*define\\s+" + name + r"\\s+(0x[0-9A-Fa-f]+|[0-9]+)\\b", text, re.M)
            if match:
                constants[name] = int(match.group(1), 0)
        macros = {}
        for name in ("__INTEL_MKL__", "__INTEL_MKL_MINOR__", "__INTEL_MKL_UPDATE__"):
            match = re.search(r"^\\s*#\\s*define\\s+" + name + r"\\s+([0-9]+)\\b", text, re.M)
            if match:
                macros[name] = int(match.group(1))
        version = None
        if len(macros) == 3:
            version = f'{macros["__INTEL_MKL__"]}.{macros["__INTEL_MKL_MINOR__"]}.{macros["__INTEL_MKL_UPDATE__"]}'
        return header, {"constants": constants, "header_version": version, "version_macros": macros}
    return None, {"constants": {}, "header_version": None, "version_macros": {}}
