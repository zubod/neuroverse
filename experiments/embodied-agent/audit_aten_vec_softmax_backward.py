#!/usr/bin/env python3
# [cpu-aten-kernel-audit] capture full native kernel branch context
# [cpu-aten-kernel-audit] map in_parallel_region branches to exact arithmetic paths
# [cpu-aten-kernel-audit] execute serial-versus-worker arithmetic branch matrix
# [cpu-aten-kernel-audit] disassemble sized kernel/vector symbols
# [cpu-aten-kernel-audit] disassemble exact AVX2/default backward kernel symbols
# [cpu-aten-kernel-audit] verify JSON-parseable binary inspection artifact
# [cpu-aten-kernel-audit] inspect shipped libtorch_cpu backward symbols
# [cpu-aten-kernel-audit] exact template clone with c10::irange
# [cpu-aten-kernel-audit] compare exact ATen parallel_for helper behavior
# [cpu-aten-kernel-audit] compare ATen parallel_for with OpenMP helper
# [cpu-aten-kernel-audit] backward intra-op thread-count sweep
# [cpu-aten-kernel-audit] backward input stride normalization matrix
# [cpu-aten-kernel-audit] isolate backward reductions from elementwise arithmetic
# [cpu-aten-kernel-audit] compare compiler FP contraction modes in backward kernels
# [cpu-aten-kernel-audit] source-faithful softmax/log-softmax backward audit
"""Read-only source-faithful audit of ATen last-dimension softmax backward."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


CPP = r"""
#include <ATen/cpu/vec/vec.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/functional_bfloat16.h>
#include <algorithm>
#include <c10/util/irange.h>
#include <cstdint>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using Vec = at::vec::Vectorized<float>;
using VecD = at::vec::Vectorized<double>;

extern "C" void softmax_backward_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* grad_row = grad + r * dim;
    const float* output_row = output + r * dim;
    float* grad_input_row = grad_input + r * dim;
    const float sum = at::vec::map2_reduce_all<float>(
        [](Vec x, Vec y) { return x * y; },
        [](Vec x, Vec y) { return x + y; },
        grad_row, output_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

inline Vec explicit_tail_fmadd(Vec a, Vec b, Vec c) {
#if defined(CPU_CAPABILITY_AVX512)
  return Vec(_mm512_fmadd_ps(static_cast<__m512>(a), static_cast<__m512>(b), static_cast<__m512>(c)));
#elif defined(CPU_CAPABILITY_AVX2)
  return Vec(_mm256_fmadd_ps(static_cast<__m256>(a), static_cast<__m256>(b), static_cast<__m256>(c)));
#else
  return a * b + c;
#endif
}

extern "C" void softmax_backward_tail_fma_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* grad_row = grad + r * dim;
    const float* output_row = output + r * dim;
    float* grad_input_row = grad_input + r * dim;
    float sum;
    if (dim < Vec::size()) {
      Vec mapped = Vec::loadu(grad_row, dim) * Vec::loadu(output_row, dim);
      sum = at::vec::vec_reduce_all<float>(
          [](Vec x, Vec y) { return x + y; }, mapped, dim);
    } else {
      int64_t d = Vec::size();
      Vec acc_vec = Vec::loadu(grad_row) * Vec::loadu(output_row);
      for (; d < dim - (dim % Vec::size()); d += Vec::size()) {
        Vec product = Vec::loadu(grad_row + d) * Vec::loadu(output_row + d);
        acc_vec = acc_vec + product;
      }
      if (dim - d > 0) {
        Vec tail_grad = Vec::loadu(grad_row + d, dim - d);
        Vec tail_output = Vec::loadu(output_row + d, dim - d);
        Vec fused = explicit_tail_fmadd(tail_grad, tail_output, acc_vec);
        acc_vec = Vec::set(acc_vec, fused, dim - d);
      }
      sum = at::vec::vec_reduce_all<float>(
          [](Vec x, Vec y) { return x + y; }, acc_vec);
    }
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

inline VecD explicit_tail_fmadd_double(VecD a, VecD b, VecD c) {
#if defined(CPU_CAPABILITY_AVX512)
  return VecD(_mm512_fmadd_pd(static_cast<__m512d>(a), static_cast<__m512d>(b), static_cast<__m512d>(c)));
#elif defined(CPU_CAPABILITY_AVX2)
  return VecD(_mm256_fmadd_pd(static_cast<__m256d>(a), static_cast<__m256d>(b), static_cast<__m256d>(c)));
#else
  return a * b + c;
#endif
}

extern "C" void softmax_backward_double_probe(
    const double* grad, const double* output, double* sum_out,
    double* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const double* grad_row = grad + r * dim;
    const double* output_row = output + r * dim;
    double* grad_input_row = grad_input + r * dim;
    const double sum = at::vec::map2_reduce_all<double>(
        [](VecD x, VecD y) { return x * y; },
        [](VecD x, VecD y) { return x + y; },
        grad_row, output_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](VecD x, VecD y) { return (x - VecD(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

extern "C" void softmax_backward_double_tail_fma_probe(
    const double* grad, const double* output, double* sum_out,
    double* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const double* grad_row = grad + r * dim;
    const double* output_row = output + r * dim;
    double* grad_input_row = grad_input + r * dim;
    double sum;
    if (dim < VecD::size()) {
      VecD mapped = VecD::loadu(grad_row, dim) * VecD::loadu(output_row, dim);
      sum = at::vec::vec_reduce_all<double>(
          [](VecD x, VecD y) { return x + y; }, mapped, dim);
    } else {
      int64_t d = VecD::size();
      VecD acc_vec = VecD::loadu(grad_row) * VecD::loadu(output_row);
      for (; d < dim - (dim % VecD::size()); d += VecD::size()) {
        VecD product = VecD::loadu(grad_row + d) * VecD::loadu(output_row + d);
        acc_vec = acc_vec + product;
      }
      if (dim - d > 0) {
        VecD tail_grad = VecD::loadu(grad_row + d, dim - d);
        VecD tail_output = VecD::loadu(output_row + d, dim - d);
        VecD fused = explicit_tail_fmadd_double(tail_grad, tail_output, acc_vec);
        acc_vec = VecD::set(acc_vec, fused, dim - d);
      }
      sum = at::vec::vec_reduce_all<double>(
          [](VecD x, VecD y) { return x + y; }, acc_vec);
    }
    sum_out[r] = sum;
    at::vec::map2(
        [sum](VecD x, VecD y) { return (x - VecD(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

extern "C" void softmax_backward_half_probe(
    const at::Half* grad, const at::Half* output, float* sum_out,
    at::Half* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const at::Half* grad_row = grad + r * dim;
    const at::Half* output_row = output + r * dim;
    at::Half* grad_input_row = grad_input + r * dim;
    const float sum = at::vec::map2_reduce_all<at::Half>(
        [](Vec x, Vec y) { return x * y; },
        [](Vec x, Vec y) { return x + y; },
        grad_row, output_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

extern "C" void softmax_backward_bfloat16_probe(
    const c10::BFloat16* grad, const c10::BFloat16* output, float* sum_out,
    c10::BFloat16* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const c10::BFloat16* grad_row = grad + r * dim;
    const c10::BFloat16* output_row = output + r * dim;
    c10::BFloat16* grad_input_row = grad_input + r * dim;
    const float sum = at::vec::map2_reduce_all<c10::BFloat16>(
        [](Vec x, Vec y) { return x * y; },
        [](Vec x, Vec y) { return x + y; },
        grad_row, output_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
  }
}

extern "C" int32_t bfloat16_vector_width() {
  return static_cast<int32_t>(at::vec::Vectorized<c10::BFloat16>::size());
}

extern "C" void logsoftmax_backward_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* grad_row = grad + r * dim;
    const float* output_row = output + r * dim;
    float* grad_input_row = grad_input + r * dim;
    const float sum = at::vec::reduce_all<float>(
        [](Vec& x, Vec& y) { return x + y; }, grad_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return x - (y.exp() * Vec(sum)); },
        grad_input_row, grad_row, output_row, dim);
  }
}

extern "C" void softmax_backward_elementwise_probe(
    const float* grad, const float* output, const float* sum,
    float* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    at::vec::map2(
        [value = sum[r]](Vec x, Vec y) { return (x - Vec(value)) * y; },
        grad_input + r * dim, grad + r * dim, output + r * dim, dim);
  }
}

extern "C" void logsoftmax_backward_elementwise_probe(
    const float* grad, const float* output, const float* sum,
    float* grad_input, int32_t rows, int32_t dim) {
  for (int32_t r = 0; r < rows; ++r) {
    at::vec::map2(
        [value = sum[r]](Vec x, Vec y) { return x - (y.exp() * Vec(value)); },
        grad_input + r * dim, grad + r * dim, output + r * dim, dim);
  }
}

extern "C" void softmax_backward_aten_parallel_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim) {
  at::parallel_for(0, rows, 0, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* grad_row = grad + r * dim;
      const float* output_row = output + r * dim;
      float* grad_input_row = grad_input + r * dim;
      const float sum = at::vec::map2_reduce_all<float>(
          [](Vec x, Vec y) { return x * y; },
          [](Vec x, Vec y) { return x + y; },
          grad_row, output_row, dim);
      sum_out[r] = sum;
      at::vec::map2(
          [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
          grad_input_row, grad_row, output_row, dim);
    }
  });
}
template <typename scalar_t, bool log_softmax>
inline void exact_softmax_backward_lastdim(
    scalar_t* grad_input_data_base,
    const scalar_t* grad_data_base,
    const scalar_t* output_data_base,
    int64_t outer_size,
    int64_t dim_size) {
  using Vec = at::vec::Vectorized<at::opmath_type<scalar_t>>;
  at::parallel_for(
      0, outer_size, 0, [&](int64_t begin, int64_t end) {
        for (const auto i : c10::irange(begin, end)) {
          scalar_t* grad_input_data = grad_input_data_base + i * dim_size;
          const scalar_t* grad_data = grad_data_base + i * dim_size;
          const scalar_t* output_data = output_data_base + i * dim_size;
          if constexpr (log_softmax) {
            auto sum = at::vec::reduce_all<scalar_t>(
                [](Vec& x, Vec& y) { return x + y; }, grad_data, dim_size);
            at::vec::map2(
                [sum](Vec x, Vec y) { return x - ((y.exp()) * Vec(sum)); },
                grad_input_data, grad_data, output_data, dim_size);
          } else {
            auto sum = at::vec::map2_reduce_all<scalar_t>(
                [](Vec x, Vec y) { return x * y; },
                [](Vec x, Vec y) { return x + y; },
                grad_data, output_data, dim_size);
            at::vec::map2(
                [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
                grad_input_data, grad_data, output_data, dim_size);
          }
        }
      });
}

extern "C" void softmax_backward_exact_parallel_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim) {
  // The template body is intentionally source-shaped like ATen's v2.16.0
  // _vec_host_softmax_backward_lastdim<scalar_t, false>.
  exact_softmax_backward_lastdim<float, false>(
      grad_input, grad, output, rows, dim);
  for (int32_t r = 0; r < rows; ++r) {
    sum_out[r] = at::vec::map2_reduce_all<float>(
        [](Vec x, Vec y) { return x * y; },
        [](Vec x, Vec y) { return x + y; },
        grad + r * dim, output + r * dim, dim);
  }
}

extern "C" void softmax_backward_openmp_probe(
    const float* grad, const float* output, float* sum_out,
    float* grad_input, int32_t rows, int32_t dim, int32_t threads) {
#ifdef _OPENMP
  if (rows > 1 && threads > 1) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#pragma omp parallel
    {
      const int64_t nthreads = omp_get_num_threads();
      const int64_t tid = omp_get_thread_num();
      const int64_t chunk_size = (rows + nthreads - 1) / nthreads;
      const int64_t begin = tid * chunk_size;
      const int64_t end = std::min<int64_t>(rows, begin + chunk_size);
      for (int64_t r = begin; r < end; ++r) {
        const float* grad_row = grad + r * dim;
        const float* output_row = output + r * dim;
        float* grad_input_row = grad_input + r * dim;
        const float sum = at::vec::map2_reduce_all<float>(
            [](Vec x, Vec y) { return x * y; },
            [](Vec x, Vec y) { return x + y; },
            grad_row, output_row, dim);
        sum_out[r] = sum;
        at::vec::map2(
            [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
            grad_input_row, grad_row, output_row, dim);
      }
    }
    return;
  }
#endif
  for (int32_t r = 0; r < rows; ++r) {
    const float* grad_row = grad + r * dim;
    const float* output_row = output + r * dim;
    float* grad_input_row = grad_input + r * dim;
    const float sum = at::vec::map2_reduce_all<float>(
        [](Vec x, Vec y) { return x * y; },
        [](Vec x, Vec y) { return x + y; },
        grad_row, output_row, dim);
    sum_out[r] = sum;
    at::vec::map2(
        [sum](Vec x, Vec y) { return (x - Vec(sum)) * y; },
        grad_input_row, grad_row, output_row, dim);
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


def compile_variant(source: Path, output: Path, capability: str, torch_root: Path, no_fma_contract: bool = False, openmp: bool = False) -> dict:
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
    if no_fma_contract:
        flags.append("-ffp-contract=off")
    if openmp:
        flags.append("-fopenmp")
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
    for name in (
        "softmax_backward_probe", "softmax_backward_tail_fma_probe",
        "softmax_backward_double_probe", "softmax_backward_double_tail_fma_probe",
        "softmax_backward_half_probe", "softmax_backward_bfloat16_probe",
        "bfloat16_vector_width",
        "logsoftmax_backward_probe", "softmax_backward_elementwise_probe",
        "logsoftmax_backward_elementwise_probe", "softmax_backward_openmp_probe",
        "softmax_backward_aten_parallel_probe", "softmax_backward_exact_parallel_probe",
    ):
        fn = getattr(lib, name)
        if name == "bfloat16_vector_width":
            fn.restype = ctypes.c_int32
            fn.argtypes = []
            continue
        fn.restype = None
        if "double" in name:
            scalar_ptr = ctypes.POINTER(ctypes.c_double)
            fn.argtypes = [scalar_ptr, scalar_ptr, scalar_ptr, scalar_ptr, ctypes.c_int32, ctypes.c_int32]
        elif "half" in name or "bfloat16" in name:
            lowp_ptr = ctypes.POINTER(ctypes.c_uint16)
            fn.argtypes = [lowp_ptr, lowp_ptr, ptr, lowp_ptr, ctypes.c_int32, ctypes.c_int32]
        else:
            fn.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32]
    lib.softmax_backward_openmp_probe.argtypes = [
        ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
    ]
    lib.softmax_backward_aten_parallel_probe.argtypes = [
        ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32
    ]
    lib.softmax_backward_exact_parallel_probe.argtypes = [
        ptr, ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32
    ]
    return lib


def run_variant(lib, grad: np.ndarray, output: np.ndarray) -> dict:
    rows, dim = grad.shape
    soft_sum = np.empty((rows,), dtype=np.float32)
    soft_grad = np.empty_like(grad)
    log_sum = np.empty((rows,), dtype=np.float32)
    log_grad = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_probe(ptr(grad), ptr(output), ptr(soft_sum), ptr(soft_grad), rows, dim)
    lib.logsoftmax_backward_probe(ptr(grad), ptr(output), ptr(log_sum), ptr(log_grad), rows, dim)
    return {
        "softmax_backward_sum": soft_sum,
        "softmax_backward": soft_grad,
        "logsoftmax_backward_sum": log_sum,
        "logsoftmax_backward": log_grad,
    }


def run_tail_fma_variant(lib, grad: np.ndarray, output: np.ndarray):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float32)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_tail_fma_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim)
    return {"sum": sums, "grad_input": grad_input}



def run_double_variant(lib, grad: np.ndarray, output: np.ndarray):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float64)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.softmax_backward_double_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim)
    return {"sum": sums, "grad_input": grad_input}


def run_double_tail_fma_variant(lib, grad: np.ndarray, output: np.ndarray):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float64)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.softmax_backward_double_tail_fma_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim)
    return {"sum": sums, "grad_input": grad_input}



def run_lowp_variant(lib, dtype_name: str, grad_bits: np.ndarray, output_bits: np.ndarray):
    rows, dim = grad_bits.shape
    sums = np.empty((rows,), dtype=np.float32)
    grad_input_bits = np.empty_like(grad_bits)
    ptr16 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    ptr32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    fn_name = "softmax_backward_half_probe" if dtype_name == "float16" else "softmax_backward_bfloat16_probe"
    getattr(lib, fn_name)(
        ptr16(grad_bits), ptr16(output_bits), ptr32(sums), ptr16(grad_input_bits), rows, dim)
    return {"sum": sums, "grad_input_bits": grad_input_bits}


def lowp_bits_to_float32(bits: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "float16":
        return bits.view(np.float16).astype(np.float32)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def lowp_input_pattern(pattern_id: int, rows: int, dim: int):
    count = rows * dim
    idx = np.arange(count, dtype=np.int64)
    if pattern_id == 0:
        logits = ((((idx * 37 + 17) % 997) - 997 // 2) / 503.0).astype(np.float32)
        grad = ((((idx * 53 + 29) % 991) - 495) / 997.0).astype(np.float32)
    elif pattern_id == 1:
        logits = ((((idx * 97 + 53) % 2003) - 1001) / 257.0).astype(np.float32)
        grad = ((((idx * 31 + 71) % 1999) - 999) / 211.0).astype(np.float32)
    elif pattern_id == 2:
        rng = np.random.default_rng(20261225 + pattern_id * 100000 + dim * 100 + rows)
        logits = rng.normal(0.0, 1.5, size=count).astype(np.float32)
        grad = rng.normal(0.0, 1.5, size=count).astype(np.float32)
    elif pattern_id == 3:
        signs = np.where(idx % 2 == 0, 1.0, -1.0).astype(np.float32)
        logits = signs * (6.0 + ((idx * 7) % 29).astype(np.float32) / 13.0)
        grad = -signs * (((idx * 23 + 11) % 113).astype(np.float32) / 37.0)
    else:
        raise ValueError(f"Unknown low-precision input pattern: {pattern_id}")
    return logits.reshape(rows, dim), grad.reshape(rows, dim)


def run_exact_parallel_softmax_variant(lib, grad: np.ndarray, output: np.ndarray):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float32)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_exact_parallel_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim)
    return {"sum": sums, "grad_input": grad_input}


def run_aten_parallel_softmax_variant(lib, grad: np.ndarray, output: np.ndarray):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float32)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_aten_parallel_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim)
    return {"sum": sums, "grad_input": grad_input}


def run_openmp_softmax_variant(lib, grad: np.ndarray, output: np.ndarray, threads: int):
    rows, dim = grad.shape
    sums = np.empty((rows,), dtype=np.float32)
    grad_input = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_openmp_probe(
        ptr(grad), ptr(output), ptr(sums), ptr(grad_input), rows, dim, threads)
    return {"sum": sums, "grad_input": grad_input}


def run_elementwise_variant(lib, grad: np.ndarray, soft_output: np.ndarray,
                            log_output: np.ndarray, soft_sum: np.ndarray,
                            log_sum: np.ndarray) -> dict:
    rows, dim = grad.shape
    soft_grad = np.empty_like(grad)
    log_grad = np.empty_like(grad)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.softmax_backward_elementwise_probe(
        ptr(grad), ptr(soft_output), ptr(soft_sum), ptr(soft_grad), rows, dim)
    lib.logsoftmax_backward_elementwise_probe(
        ptr(grad), ptr(log_output), ptr(log_sum), ptr(log_grad), rows, dim)
    return {"softmax_backward": soft_grad, "logsoftmax_backward": log_grad}


def make_strided_copy(source: torch.Tensor, strides: tuple[int, int]) -> torch.Tensor:
    result = torch.empty_strided(source.shape, strides, dtype=source.dtype)
    result.copy_(source)
    return result


def native_backward(logits: torch.Tensor, grad: torch.Tensor, log_mode: bool):
    x = logits.detach().clone().requires_grad_(True)
    output = torch.log_softmax(x, dim=-1) if log_mode else torch.softmax(x, dim=-1)
    grad_input, = torch.autograd.grad(output, x, grad, retain_graph=False, create_graph=False)
    return output.detach().numpy().copy(), grad_input.detach().numpy().copy()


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
    # Cover tails around both AVX2 (8-wide) and AVX-512 (16-wide) float vectors.
    dims = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65)
    double_dims = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65)
    lowp_dims = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65)
    lowp_input_patterns = (
        {"id": 0, "name": "modular-baseline"},
        {"id": 1, "name": "alternate-modular"},
        {"id": 2, "name": "seeded-normal"},
        {"id": 3, "name": "alternating-high-range"},
    )
    batches = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128)
    compile_reports = {}
    arrays = {}
    report_shapes = {}
    layout_specs = {
        "contiguous": (lambda d, n: (d, 1), lambda d, n: (d, 1)),
        "grad_row_padded": (lambda d, n: (d + 3, 1), lambda d, n: (d, 1)),
        "output_transposed": (lambda d, n: (d, 1), lambda d, n: (1, n)),
        "grad_column_stride": (lambda d, n: (d * 2, 2), lambda d, n: (d + 3, 1)),
        "grad_transposed_output_column_stride": (lambda d, n: (1, n), lambda d, n: (d * 2, 2)),
    }
    layout_report = {}
    thread_counts = (1, 2, 4)
    thread_report = {}

    with tempfile.TemporaryDirectory(prefix="aten-vec-softmax-backward-") as td:
        tmp = Path(td)
        cpp = tmp / "softmax_backward_probe.cpp"
        cpp.write_text(CPP)
        libraries = {}
        openmp_libraries = {}
        capabilities = ["DEFAULT", "AVX2"]
        if current_cap == "AVX512":
            capabilities.append("AVX512")
        for capability in capabilities:
            for no_fma_contract in (False, True):
                suffix = "_NO_FMA" if no_fma_contract else ""
                variant = capability + suffix
                so = tmp / f"softmax_backward_{variant.lower()}.so"
                compile_reports[variant] = compile_variant(
                    cpp, so, capability, torch_root, no_fma_contract=no_fma_contract
                )
                if compile_reports[variant]["ok"]:
                    libraries[variant] = load_variant(so)
                openmp_variant = variant + "_OPENMP"
                openmp_so = tmp / f"softmax_backward_{openmp_variant.lower()}.so"
                compile_reports[openmp_variant] = compile_variant(
                    cpp, openmp_so, capability, torch_root,
                    no_fma_contract=no_fma_contract, openmp=True
                )
                if compile_reports[openmp_variant]["ok"]:
                    openmp_libraries[variant] = load_variant(openmp_so)

        for dim in dims:
            dim_report = {}
            for rows in batches:
                vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
                grad_vals = [((((i * 53 + 29) % 991) - 495) / 997.0) for i in range(rows * dim)]
                logits = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
                grad = torch.tensor(grad_vals, dtype=torch.float32).reshape(rows, dim)
                soft_output, native_soft_grad = native_backward(logits, grad, False)
                log_output, native_log_grad = native_backward(logits, grad, True)
                grad_np = grad.numpy().copy()
                variants_soft = {cap: run_variant(lib, grad_np, soft_output) for cap, lib in libraries.items()}
                variants_log = {cap: run_variant(lib, grad_np, log_output) for cap, lib in libraries.items()}
                soft_sum_reference = np.sum(
                    grad_np.astype(np.float64) * soft_output.astype(np.float64), axis=-1
                ).astype(np.float32)
                log_sum_reference = np.sum(
                    grad_np.astype(np.float64), axis=-1
                ).astype(np.float32)
                elementwise_contract = {}
                for base_cap in ("DEFAULT", "AVX2", "AVX512"):
                    no_fma_key = base_cap + "_NO_FMA"
                    if base_cap in libraries and no_fma_key in libraries:
                        fixed_soft_sum = variants_soft[no_fma_key]["softmax_backward_sum"]
                        fixed_log_sum = variants_log[no_fma_key]["logsoftmax_backward_sum"]
                        fma_elementwise = run_elementwise_variant(
                            libraries[base_cap], grad_np, soft_output, log_output,
                            fixed_soft_sum, fixed_log_sum)
                        no_fma_elementwise = run_elementwise_variant(
                            libraries[no_fma_key], grad_np, soft_output, log_output,
                            fixed_soft_sum, fixed_log_sum)
                        elementwise_contract[base_cap] = {
                            "softmax_same_sum_fma_vs_no_fma": stats(
                                fma_elementwise["softmax_backward"],
                                no_fma_elementwise["softmax_backward"]),
                            "logsoftmax_same_sum_fma_vs_no_fma": stats(
                                fma_elementwise["logsoftmax_backward"],
                                no_fma_elementwise["logsoftmax_backward"]),
                        }
                cap_results = {}
                for cap in libraries:
                    soft = variants_soft[cap]
                    log = variants_log[cap]
                    base_cap = cap.removesuffix("_NO_FMA")
                    cap_results[cap] = {
                        "base_capability": base_cap,
                        "fp_contract_disabled": cap.endswith("_NO_FMA"),
                        "softmax_backward_vs_native": stats(soft["softmax_backward"], native_soft_grad),
                        "logsoftmax_backward_vs_native": stats(log["logsoftmax_backward"], native_log_grad),
                        "softmax_backward_matches_native_when_selected": bool(
                            current_cap != base_cap or np.array_equal(soft["softmax_backward"], native_soft_grad)),
                        "logsoftmax_backward_matches_native_when_selected": bool(
                            current_cap != base_cap or np.array_equal(log["logsoftmax_backward"], native_log_grad)),
                        "softmax_backward_sum_sha256": digest(soft["softmax_backward_sum"]),
                        "logsoftmax_backward_sum_sha256": digest(log["logsoftmax_backward_sum"]),
                        "softmax_backward_sum_vs_float64_reference": stats(
                            soft["softmax_backward_sum"], soft_sum_reference),
                        "logsoftmax_backward_sum_vs_float64_reference": stats(
                            log["logsoftmax_backward_sum"], log_sum_reference),
                        "softmax_backward_sha256": digest(soft["softmax_backward"]),
                        "logsoftmax_backward_sha256": digest(log["logsoftmax_backward"]),
                    }
                    arrays[f"dim{dim}_rows{rows}_{cap.lower()}_softmax_backward_sum"] = soft["softmax_backward_sum"]
                    arrays[f"dim{dim}_rows{rows}_{cap.lower()}_softmax_backward"] = soft["softmax_backward"]
                    arrays[f"dim{dim}_rows{rows}_{cap.lower()}_logsoftmax_backward_sum"] = log["logsoftmax_backward_sum"]
                    arrays[f"dim{dim}_rows{rows}_{cap.lower()}_logsoftmax_backward"] = log["logsoftmax_backward"]

                cross = {}
                for default_key, avx_key, label in (
                    ("DEFAULT", "AVX2", "DEFAULT_vs_AVX2"),
                    ("DEFAULT_NO_FMA", "AVX2_NO_FMA", "DEFAULT_NO_FMA_vs_AVX2_NO_FMA"),
                    ("DEFAULT", "DEFAULT_NO_FMA", "DEFAULT_fma_contract_effect"),
                    ("AVX2", "AVX2_NO_FMA", "AVX2_fma_contract_effect"),
                ):
                    if default_key in libraries and avx_key in libraries:
                        for name in ("softmax_backward_sum", "softmax_backward"):
                            cross[f"{label}_softmax_{name}"] = stats(
                                variants_soft[default_key][name], variants_soft[avx_key][name])
                        for name in ("logsoftmax_backward_sum", "logsoftmax_backward"):
                            cross[f"{label}_logsoftmax_{name}"] = stats(
                                variants_log[default_key][name], variants_log[avx_key][name])

                key = f"dim{dim}_rows{rows}"
                arrays[f"{key}_grad"] = grad_np
                arrays[f"{key}_softmax_output"] = soft_output
                arrays[f"{key}_logsoftmax_output"] = log_output
                arrays[f"{key}_softmax_backward_sum_float64_reference"] = soft_sum_reference
                arrays[f"{key}_logsoftmax_backward_sum_float64_reference"] = log_sum_reference
                arrays[f"{key}_native_softmax_backward"] = native_soft_grad
                arrays[f"{key}_native_softmax_backward"] = native_soft_grad
                arrays[f"{key}_native_logsoftmax_backward"] = native_log_grad

                # Call the same low-level ATen backward operators with independently
                # strided grad/output tensors; the CPU wrapper should make each contiguous.
                per_shape_layouts = {}
                for layout_name, (grad_stride_fn, output_stride_fn) in layout_specs.items():
                    grad_view = make_strided_copy(grad, grad_stride_fn(dim, rows))
                    soft_output_view = make_strided_copy(
                        torch.from_numpy(soft_output), output_stride_fn(dim, rows))
                    log_output_view = make_strided_copy(
                        torch.from_numpy(log_output), output_stride_fn(dim, rows))
                    soft_layout_grad = torch.ops.aten._softmax_backward_data(
                        grad_view, soft_output_view, -1, torch.float32)
                    log_layout_grad = torch.ops.aten._log_softmax_backward_data(
                        grad_view, log_output_view, -1, torch.float32)
                    soft_layout_np = soft_layout_grad.contiguous().numpy().copy()
                    log_layout_np = log_layout_grad.contiguous().numpy().copy()
                    per_shape_layouts[layout_name] = {
                        "grad_strides": list(grad_view.stride()),
                        "softmax_output_strides": list(soft_output_view.stride()),
                        "logsoftmax_output_strides": list(log_output_view.stride()),
                        "grad_is_contiguous": bool(grad_view.is_contiguous()),
                        "output_is_contiguous": bool(soft_output_view.is_contiguous()),
                        "softmax_backward_vs_contiguous": stats(soft_layout_np, native_soft_grad),
                        "logsoftmax_backward_vs_contiguous": stats(log_layout_np, native_log_grad),
                        "softmax_backward_matches_contiguous": bool(
                            np.array_equal(soft_layout_np, native_soft_grad)),
                        "logsoftmax_backward_matches_contiguous": bool(
                            np.array_equal(log_layout_np, native_log_grad)),
                    }
                    arrays[f"{key}_{layout_name}_softmax_backward"] = soft_layout_np
                    arrays[f"{key}_{layout_name}_logsoftmax_backward"] = log_layout_np
                layout_report.setdefault(str(dim), {})[str(rows)] = per_shape_layouts

                dim_report[str(rows)] = {

                    "shape": [rows, dim],
                    "selected_capability": current_cap,
                    "comparisons": cap_results,
                    "same_sum_elementwise_contraction_effect": elementwise_contract,
                    "default_vs_avx2": cross,
                }
            report_shapes[str(dim)] = dim_report

    # Compare PyTorch's OpenMP parallel_for execution context with a
    # source-equivalent OpenMP helper using the same ATen Vec operations.
    openmp_report = {}
    aten_parallel_report = {}
    torch.set_num_threads(1)
    for dim in dims:
        dim_openmp = {}
        for rows in batches:
            vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
            grad_vals = [((((i * 53 + 29) % 991) - 495) / 997.0) for i in range(rows * dim)]
            logits = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
            grad = torch.tensor(grad_vals, dtype=torch.float32).reshape(rows, dim)
            soft_output = torch.softmax(logits, dim=-1).numpy().copy()
            grad_np = grad.numpy().copy()
            per_batch = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad, torch.from_numpy(soft_output), -1, torch.float32
                ).contiguous().numpy().copy()
                helper_results = {}
                for variant, lib in openmp_libraries.items():
                    helper = run_openmp_softmax_variant(lib, grad_np, soft_output, thread_count)
                    helper_results[variant] = {
                        "native_vs_openmp_helper": stats(native, helper["grad_input"]),
                        "matches_native": bool(np.array_equal(native, helper["grad_input"])),
                        "sum_sha256": digest(helper["sum"]),
                        "grad_sha256": digest(helper["grad_input"]),
                    }
                    arrays[f"openmp_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_sum"] = helper["sum"]
                    arrays[f"openmp_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_grad"] = helper["grad_input"]
                per_batch[str(thread_count)] = helper_results
            dim_openmp[str(rows)] = per_batch
        openmp_report[str(dim)] = dim_openmp
    torch.set_num_threads(1)

    # Reuse ATen's actual parallel_for template in the C++ helper. This
    # distinguishes a generic OpenMP runtime effect from PyTorch's exact
    # serial-vs-parallel template/inlining path.
    for dim in dims:
        dim_parallel = {}
        for rows in batches:
            vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
            grad_vals = [((((i * 53 + 29) % 991) - 495) / 997.0) for i in range(rows * dim)]
            logits = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
            grad = torch.tensor(grad_vals, dtype=torch.float32).reshape(rows, dim)
            soft_output = torch.softmax(logits, dim=-1).numpy().copy()
            grad_np = grad.numpy().copy()
            per_batch = {}
            tail_fma_helpers = {}
            if current_cap in ("AVX2", "AVX512"):
                no_fma_key = current_cap + "_NO_FMA"
                if no_fma_key in libraries:
                    tail_fma_helpers[current_cap + "_TAIL_FMA"] = run_tail_fma_variant(
                        libraries[no_fma_key], grad_np, soft_output)
                    tail = tail_fma_helpers[current_cap + "_TAIL_FMA"]
                    arrays[f"tailfma_{current_cap.lower()}_dim{dim}_rows{rows}_sum"] = tail["sum"]
                    arrays[f"tailfma_{current_cap.lower()}_dim{dim}_rows{rows}_grad"] = tail["grad_input"]
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad, torch.from_numpy(soft_output), -1, torch.float32
                ).contiguous().numpy().copy()
                helper_results = {}
                for variant, lib in openmp_libraries.items():
                    helper = run_aten_parallel_softmax_variant(lib, grad_np, soft_output)
                    exact_helper = run_exact_parallel_softmax_variant(
                        lib, grad_np, soft_output)
                    helper_results[variant] = {
                        "native_vs_aten_parallel_helper": stats(native, helper["grad_input"]),
                        "matches_native": bool(np.array_equal(native, helper["grad_input"])),
                        "native_vs_exact_source_clone": stats(native, exact_helper["grad_input"]),
                        "exact_source_clone_matches_native": bool(
                            np.array_equal(native, exact_helper["grad_input"])),
                        "sum_sha256": digest(helper["sum"]),
                        "grad_sha256": digest(helper["grad_input"]),
                        "exact_sum_sha256": digest(exact_helper["sum"]),
                        "exact_grad_sha256": digest(exact_helper["grad_input"]),
                    }
                    arrays[f"atenparallel_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_sum"] = helper["sum"]
                    arrays[f"atenparallel_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_grad"] = helper["grad_input"]
                    arrays[f"atenparallel_exact_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_sum"] = exact_helper["sum"]
                    arrays[f"atenparallel_exact_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_grad"] = exact_helper["grad_input"]
                for variant, helper in tail_fma_helpers.items():
                    helper_results[variant] = {
                        "native_vs_tail_fma_helper": stats(native, helper["grad_input"]),
                        "matches_native": bool(np.array_equal(native, helper["grad_input"])),
                        "sum_sha256": digest(helper["sum"]),
                        "grad_sha256": digest(helper["grad_input"]),
                    }
                per_batch[str(thread_count)] = helper_results
            dim_parallel[str(rows)] = per_batch
        aten_parallel_report[str(dim)] = dim_parallel
    torch.set_num_threads(1)

    path_reproduction_summary = None
    if current_cap in ("AVX2", "AVX512"):
        tail_key = current_cap + "_TAIL_FMA"
        no_fma_key = current_cap + "_NO_FMA"
        path_reproduction_summary = {
            "capability": current_cap,
            "serial_tail_fma_cases": 0,
            "serial_tail_fma_mismatches": 0,
            "native_either_path_cases": 0,
            "native_either_path_mismatches": 0,
            "tail_fma_matches_by_thread": {"1": 0, "2": 0, "4": 0},
            "no_fma_matches_by_thread": {"1": 0, "2": 0, "4": 0},
            "path_classification_by_shape": {},
        }
        for dim, rows_map in aten_parallel_report.items():
            dim_paths = path_reproduction_summary["path_classification_by_shape"].setdefault(dim, {})
            for rows, threads_map in rows_map.items():
                row_paths = dim_paths.setdefault(rows, {})
                for thread_count, results in threads_map.items():
                    tail_matches = results[tail_key]["matches_native"]
                    no_fma_matches = results[no_fma_key]["matches_native"]
                    if tail_matches and no_fma_matches:
                        path_label = "both_exact"
                    elif tail_matches:
                        path_label = "tail_fma_only"
                    elif no_fma_matches:
                        path_label = "no_fma_only"
                    else:
                        path_label = "unmatched"
                    row_paths[thread_count] = path_label
                    path_reproduction_summary["native_either_path_cases"] += 1
                    path_reproduction_summary["tail_fma_matches_by_thread"][thread_count] += int(tail_matches)
                    path_reproduction_summary["no_fma_matches_by_thread"][thread_count] += int(no_fma_matches)
                    if not (tail_matches or no_fma_matches):
                        path_reproduction_summary["native_either_path_mismatches"] += 1
                        raise RuntimeError(
                            f"Native {current_cap} path matched neither tail-FMA nor no-FMA helper: "
                            f"dim={dim}, rows={rows}, threads={thread_count}"
                        )
                    if thread_count == "1":
                        path_reproduction_summary["serial_tail_fma_cases"] += 1
                        if not tail_matches:
                            path_reproduction_summary["serial_tail_fma_mismatches"] += 1
                            raise RuntimeError(
                                f"Serial {current_cap} path diverged from tail-FMA helper: "
                                f"dim={dim}, rows={rows}"
                            )

    double_parallel_report = {}
    double_path_reproduction_summary = None
    double_dims = tuple(double_dims)
    for dim in double_dims:
        dim_report = {}
        for rows in batches:
            logits_values = np.array(
                [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)],
                dtype=np.float64,
            ).reshape(rows, dim)
            grad_values = np.array(
                [((((i * 53 + 29) % 991) - 495) / 997.0) for i in range(rows * dim)],
                dtype=np.float64,
            ).reshape(rows, dim)
            logits64 = torch.from_numpy(logits_values)
            grad64 = torch.from_numpy(grad_values)
            soft_output64 = torch.softmax(logits64, dim=-1).numpy().copy()
            grad_np64 = grad64.numpy().copy()
            no_fma_key = current_cap + "_NO_FMA"
            tail_fma_result = None
            if current_cap in ("AVX2", "AVX512") and no_fma_key in libraries:
                tail_fma_result = run_double_tail_fma_variant(
                    libraries[no_fma_key], grad_np64, soft_output64
                )
                arrays[f"double_tailfma_{current_cap.lower()}_dim{dim}_rows{rows}_sum"] = tail_fma_result["sum"]
                arrays[f"double_tailfma_{current_cap.lower()}_dim{dim}_rows{rows}_grad"] = tail_fma_result["grad_input"]
            per_batch = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad64, torch.from_numpy(soft_output64), -1, torch.float64
                ).contiguous().numpy().copy()
                helper_results = {}
                for variant in (current_cap, no_fma_key):
                    if variant not in libraries:
                        continue
                    helper = run_double_variant(libraries[variant], grad_np64, soft_output64)
                    helper_results[variant] = {
                        "native_vs_double_helper": stats(native, helper["grad_input"]),
                        "matches_native": bool(np.array_equal(native, helper["grad_input"])),
                        "sum_sha256": digest(helper["sum"]),
                        "grad_sha256": digest(helper["grad_input"]),
                    }
                    arrays[f"double_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_sum"] = helper["sum"]
                    arrays[f"double_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}_grad"] = helper["grad_input"]
                if tail_fma_result is not None:
                    helper_results[current_cap + "_TAIL_FMA"] = {
                        "native_vs_tail_fma_helper": stats(native, tail_fma_result["grad_input"]),
                        "matches_native": bool(np.array_equal(native, tail_fma_result["grad_input"])),
                        "sum_sha256": digest(tail_fma_result["sum"]),
                        "grad_sha256": digest(tail_fma_result["grad_input"]),
                    }
                arrays[f"double_native_dim{dim}_rows{rows}_threads{thread_count}"] = native
                per_batch[str(thread_count)] = helper_results
            dim_report[str(rows)] = per_batch
        double_parallel_report[str(dim)] = dim_report
    torch.set_num_threads(1)

    if current_cap in ("AVX2", "AVX512"):
        tail_key = current_cap + "_TAIL_FMA"
        no_fma_key = current_cap + "_NO_FMA"
        double_path_reproduction_summary = {
            "capability": current_cap,
            "tail_fma_helper_cases_at_one_thread": 0,
            "tail_fma_helper_mismatches_at_one_thread": 0,
            "native_either_path_cases": 0,
            "native_either_path_mismatches": 0,
            "tail_fma_matches_by_thread": {"1": 0, "2": 0, "4": 0},
            "no_fma_matches_by_thread": {"1": 0, "2": 0, "4": 0},
            "path_classification_by_shape": {},
        }
        for dim, rows_map in double_parallel_report.items():
            dim_paths = double_path_reproduction_summary["path_classification_by_shape"].setdefault(dim, {})
            for rows, threads_map in rows_map.items():
                row_paths = dim_paths.setdefault(rows, {})
                for thread_count, results in threads_map.items():
                    tail_matches = results[tail_key]["matches_native"]
                    no_fma_matches = results[no_fma_key]["matches_native"]
                    if tail_matches and no_fma_matches:
                        path_label = "both_exact"
                    elif tail_matches:
                        path_label = "tail_fma_only"
                    elif no_fma_matches:
                        path_label = "no_fma_only"
                    else:
                        path_label = "unmatched"
                    row_paths[thread_count] = path_label
                    double_path_reproduction_summary["native_either_path_cases"] += 1
                    double_path_reproduction_summary["tail_fma_matches_by_thread"][thread_count] += int(tail_matches)
                    double_path_reproduction_summary["no_fma_matches_by_thread"][thread_count] += int(no_fma_matches)
                    if not (tail_matches or no_fma_matches):
                        double_path_reproduction_summary["native_either_path_mismatches"] += 1
                    if thread_count == "1":
                        double_path_reproduction_summary["tail_fma_helper_cases_at_one_thread"] += 1
                        if not tail_matches:
                            double_path_reproduction_summary["tail_fma_helper_mismatches_at_one_thread"] += 1

    # Float64 native arithmetic is expected to remain no-FMA across serial and worker paths.
    double_no_fma_key = current_cap + "_NO_FMA"
    double_no_fma_summary = {
        "capability": current_cap,
        "cases": 0,
        "mismatches": 0,
        "matches_by_thread": {"1": 0, "2": 0, "4": 0},
    }
    for dim, rows_map in double_parallel_report.items():
        for rows, threads_map in rows_map.items():
            for thread_count, results in threads_map.items():
                matches = results[double_no_fma_key]["matches_native"]
                double_no_fma_summary["cases"] += 1
                double_no_fma_summary["matches_by_thread"][thread_count] += int(matches)
                if not matches:
                    double_no_fma_summary["mismatches"] += 1
                    raise RuntimeError(
                        f"Float64 native {current_cap} path diverged from no-FMA helper: "
                        f"dim={dim}, rows={rows}, threads={thread_count}"
                    )

    lowp_parallel_report = {}
    lowp_no_fma_summary = {}
    lowp_fma_no_fma_agreement_summary = {}
    for dtype_name, torch_dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        dtype_report = {}
        lowp_no_fma_summary[dtype_name] = {
            "capability": current_cap,
            "cases": 0,
            "mismatches": 0,
            "matches_by_thread": {"1": 0, "2": 0, "4": 0},
        }
        lowp_fma_no_fma_agreement_summary[dtype_name] = {
            "capability": current_cap,
            "cases": 0,
            "mismatches": 0,
            "matches_by_thread": {"1": 0, "2": 0, "4": 0},
            "sum_cases": 0,
            "sum_mismatches": 0,
            "sum_matches_by_thread": {"1": 0, "2": 0, "4": 0},
        }
        no_fma_key = current_cap + "_NO_FMA"
        for pattern in lowp_input_patterns:
            pattern_id = pattern["id"]
            pattern_report = {}
            for dim in lowp_dims:
                dim_report = {}
                for rows in batches:
                    logits_values, grad_values = lowp_input_pattern(pattern_id, rows, dim)
                    logits_lowp = torch.tensor(logits_values, dtype=torch_dtype)
                    grad_lowp = torch.tensor(grad_values, dtype=torch_dtype)
                    output_lowp = torch.softmax(logits_lowp, dim=-1)
                    grad_bits = grad_lowp.view(torch.uint16).numpy().copy()
                    output_bits = output_lowp.view(torch.uint16).numpy().copy()
                    per_batch = {}
                    for thread_count in thread_counts:
                        torch.set_num_threads(thread_count)
                        native = torch.ops.aten._softmax_backward_data(
                            grad_lowp, output_lowp, -1, torch_dtype
                        ).contiguous()
                        native_bits = native.view(torch.uint16).numpy().copy()
                        native_float = lowp_bits_to_float32(native_bits, dtype_name)
                        helper_results = {}
                        helper_bits_by_variant = {}
                        helper_sums_by_variant = {}
                        for variant in (current_cap, no_fma_key):
                            helper = run_lowp_variant(libraries[variant], dtype_name, grad_bits, output_bits)
                            helper_bits = helper["grad_input_bits"]
                            helper_bits_by_variant[variant] = helper_bits
                            helper_sums_by_variant[variant] = helper["sum"]
                            helper_float = lowp_bits_to_float32(helper_bits, dtype_name)
                            matches = bool(np.array_equal(native_bits, helper_bits))
                            helper_results[variant] = {
                                "native_vs_lowp_helper": stats(native_float, helper_float),
                                "matches_native_bitwise": matches,
                                "native_sha256": digest(native_bits),
                                "helper_sha256": digest(helper_bits),
                                "sum_sha256": digest(helper["sum"]),
                            }
                            arrays[f"lowp_{dtype_name}_p{pattern_id}_{variant.lower()}_dim{dim}_rows{rows}_threads{thread_count}"] = helper_bits
                        no_fma_matches = helper_results[no_fma_key]["matches_native_bitwise"]
                        lowp_no_fma_summary[dtype_name]["cases"] += 1
                        lowp_no_fma_summary[dtype_name]["matches_by_thread"][str(thread_count)] += int(no_fma_matches)
                        if not no_fma_matches:
                            lowp_no_fma_summary[dtype_name]["mismatches"] += 1
                            raise RuntimeError(
                                f"{dtype_name} native {current_cap} path diverged from no-FMA helper: "
                                f"pattern={pattern_id}, dim={dim}, rows={rows}, threads={thread_count}"
                            )
                        fma_no_fma_equal = bool(
                            np.array_equal(helper_bits_by_variant[current_cap], helper_bits_by_variant[no_fma_key])
                        )
                        lowp_fma_no_fma_agreement_summary[dtype_name]["cases"] += 1
                        lowp_fma_no_fma_agreement_summary[dtype_name]["matches_by_thread"][str(thread_count)] += int(fma_no_fma_equal)
                        if not fma_no_fma_equal:
                            lowp_fma_no_fma_agreement_summary[dtype_name]["mismatches"] += 1
                            raise RuntimeError(
                                f"{dtype_name} FMA/no-FMA helpers diverged bitwise: "
                                f"pattern={pattern_id}, dim={dim}, rows={rows}, threads={thread_count}"
                            )
                        fma_no_fma_sum_equal = bool(
                            np.array_equal(helper_sums_by_variant[current_cap], helper_sums_by_variant[no_fma_key])
                        )
                        lowp_fma_no_fma_agreement_summary[dtype_name]["sum_cases"] += 1
                        lowp_fma_no_fma_agreement_summary[dtype_name]["sum_matches_by_thread"][str(thread_count)] += int(fma_no_fma_sum_equal)
                        if not fma_no_fma_sum_equal:
                            lowp_fma_no_fma_agreement_summary[dtype_name]["sum_mismatches"] += 1
                            raise RuntimeError(
                                f"{dtype_name} FMA/no-FMA helper sums diverged: "
                                f"pattern={pattern_id}, dim={dim}, rows={rows}, threads={thread_count}"
                            )
                        arrays[f"lowp_{dtype_name}_p{pattern_id}_native_dim{dim}_rows{rows}_threads{thread_count}"] = native_bits
                        per_batch[str(thread_count)] = helper_results
                    dim_report[str(rows)] = per_batch
                pattern_report[str(dim)] = dim_report
            dtype_report[str(pattern_id)] = pattern_report
        lowp_parallel_report[dtype_name] = dtype_report
    torch.set_num_threads(1)

    bf16_vector_width = int(libraries[current_cap].bfloat16_vector_width())
    bf16_no_fma_key = current_cap + "_NO_FMA"
    bf16_extreme_cases = (
        ("tail_one", bf16_vector_width + 1, bf16_vector_width),
        ("full_second_vector", 2 * bf16_vector_width, bf16_vector_width),
        ("tail_after_two_vectors", 2 * bf16_vector_width + 1, 2 * bf16_vector_width),
        ("full_third_vector", 3 * bf16_vector_width, 2 * bf16_vector_width),
    )
    bf16_extreme_report = {}
    bf16_extreme_summary = {
        "capability": current_cap,
        "vector_width": bf16_vector_width,
        "output_is_normalized": False,
        "synthetic_case": "BF16 max-value product overflow with cancellation across vector chunks",
        "cases": 0,
        "native_matches_fma": 0,
        "native_matches_no_fma": 0,
        "fma_no_fma_different": 0,
    }
    bf16_max = torch.finfo(torch.bfloat16).max
    for case_name, dim, placement in bf16_extreme_cases:
        case_report = {}
        for rows in (1, 128):
            grad_extreme = torch.zeros((rows, dim), dtype=torch.bfloat16)
            output_extreme = torch.zeros_like(grad_extreme)
            grad_extreme[:, 0] = -bf16_max
            output_extreme[:, 0] = 1.0
            grad_extreme[:, placement] = bf16_max
            output_extreme[:, placement] = 2.0
            grad_bits = grad_extreme.view(torch.uint16).numpy().copy()
            output_bits = output_extreme.view(torch.uint16).numpy().copy()
            rows_report = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad_extreme, output_extreme, -1, torch.bfloat16
                ).contiguous()
                native_bits = native.view(torch.uint16).numpy().copy()
                fma_helper = run_lowp_variant(
                    libraries[current_cap], "bfloat16", grad_bits, output_bits
                )
                no_fma_helper = run_lowp_variant(
                    libraries[bf16_no_fma_key], "bfloat16", grad_bits, output_bits
                )
                native_matches_fma = bool(
                    np.array_equal(native_bits, fma_helper["grad_input_bits"])
                )
                native_matches_no_fma = bool(
                    np.array_equal(native_bits, no_fma_helper["grad_input_bits"])
                )
                fma_no_fma_different = not np.array_equal(
                    fma_helper["grad_input_bits"], no_fma_helper["grad_input_bits"]
                )
                bf16_extreme_summary["cases"] += 1
                bf16_extreme_summary["native_matches_fma"] += int(native_matches_fma)
                bf16_extreme_summary["native_matches_no_fma"] += int(native_matches_no_fma)
                bf16_extreme_summary["fma_no_fma_different"] += int(fma_no_fma_different)
                if current_cap in ("AVX2", "AVX512"):
                    if not native_matches_fma or native_matches_no_fma or not fma_no_fma_different:
                        raise RuntimeError(
                            f"BF16 extreme FMA-path expectation failed: capability={current_cap}, "
                            f"case={case_name}, rows={rows}, threads={thread_count}, "
                            f"native_fma={native_matches_fma}, native_no_fma={native_matches_no_fma}, "
                            f"helpers_differ={fma_no_fma_different}"
                        )
                else:
                    if not native_matches_no_fma or native_matches_fma or not fma_no_fma_different:
                        raise RuntimeError(
                            f"BF16 extreme DEFAULT no-FMA expectation failed: case={case_name}, "
                            f"rows={rows}, threads={thread_count}, "
                            f"native_fma={native_matches_fma}, native_no_fma={native_matches_no_fma}, "
                            f"helpers_differ={fma_no_fma_different}"
                        )
                arrays[f"bf16_extreme_{case_name}_native_rows{rows}_threads{thread_count}"] = native_bits
                arrays[f"bf16_extreme_{case_name}_fma_rows{rows}_threads{thread_count}"] = fma_helper["grad_input_bits"]
                arrays[f"bf16_extreme_{case_name}_nofma_rows{rows}_threads{thread_count}"] = no_fma_helper["grad_input_bits"]
                rows_report[str(thread_count)] = {
                    "native_matches_fma": native_matches_fma,
                    "native_matches_no_fma": native_matches_no_fma,
                    "fma_no_fma_different": fma_no_fma_different,
                    "fma_sum_first_row": str(float(fma_helper["sum"][0])),
                    "no_fma_sum_first_row": str(float(no_fma_helper["sum"][0])),
                    "native_sha256": digest(native_bits),
                    "fma_helper_sha256": digest(fma_helper["grad_input_bits"]),
                    "no_fma_helper_sha256": digest(no_fma_helper["grad_input_bits"]),
                }
            case_report[str(rows)] = rows_report
        bf16_extreme_report[case_name] = case_report
    torch.set_num_threads(1)

    # Diagnostic-only BF16 subnormal-product cancellation probe. The two
    # products are exactly -1.0 * 2^-149 and +1.5 * 2^-149 before float32
    # rounding. A separate multiply rounds the second product at the subnormal
    # boundary before cancellation; FMA can retain the exact product until add.
    # No pass/fail expectation is imposed: this also detects FTZ/DAZ behavior.
    bf16_underflow_cases = (
        ("tail_one", bf16_vector_width + 1, bf16_vector_width),
        ("full_second_vector", 2 * bf16_vector_width, bf16_vector_width),
        ("tail_after_two_vectors", 2 * bf16_vector_width + 1, 2 * bf16_vector_width),
        ("full_third_vector", 3 * bf16_vector_width, 2 * bf16_vector_width),
    )
    bf16_underflow_report = {}
    bf16_underflow_summary = {
        "capability": current_cap,
        "vector_width": bf16_vector_width,
        "cases": 0,
        "native_matches_fma": 0,
        "native_matches_no_fma": 0,
        "fma_no_fma_different": 0,
        "synthetic_products": "-1.0 * 2^-149 and +1.5 * 2^-149; cancellation at float32 subnormal boundary",
        "pass_fail_assertions": False,
    }
    bf16_underflow_grad_first = -(2.0 ** -126)
    bf16_underflow_grad_second = 1.5 * (2.0 ** -126)
    bf16_underflow_output = 2.0 ** -23
    for case_name, dim, placement in bf16_underflow_cases:
        case_report = {}
        for rows in (1, 128):
            grad_underflow = torch.zeros((rows, dim), dtype=torch.bfloat16)
            output_underflow = torch.zeros_like(grad_underflow)
            grad_underflow[:, 0] = bf16_underflow_grad_first
            output_underflow[:, 0] = bf16_underflow_output
            grad_underflow[:, placement] = bf16_underflow_grad_second
            output_underflow[:, placement] = bf16_underflow_output
            grad_bits = grad_underflow.view(torch.uint16).numpy().copy()
            output_bits = output_underflow.view(torch.uint16).numpy().copy()
            rows_report = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad_underflow, output_underflow, -1, torch.bfloat16
                ).contiguous()
                native_bits = native.view(torch.uint16).numpy().copy()
                fma_helper = run_lowp_variant(
                    libraries[current_cap], "bfloat16", grad_bits, output_bits
                )
                no_fma_helper = run_lowp_variant(
                    libraries[bf16_no_fma_key], "bfloat16", grad_bits, output_bits
                )
                native_matches_fma = bool(np.array_equal(native_bits, fma_helper["grad_input_bits"]))
                native_matches_no_fma = bool(np.array_equal(native_bits, no_fma_helper["grad_input_bits"]))
                fma_no_fma_different = not np.array_equal(
                    fma_helper["grad_input_bits"], no_fma_helper["grad_input_bits"]
                )
                bf16_underflow_summary["cases"] += 1
                bf16_underflow_summary["native_matches_fma"] += int(native_matches_fma)
                bf16_underflow_summary["native_matches_no_fma"] += int(native_matches_no_fma)
                bf16_underflow_summary["fma_no_fma_different"] += int(fma_no_fma_different)
                arrays[f"bf16_underflow_{case_name}_native_rows{rows}_threads{thread_count}"] = native_bits
                arrays[f"bf16_underflow_{case_name}_fma_rows{rows}_threads{thread_count}"] = fma_helper["grad_input_bits"]
                arrays[f"bf16_underflow_{case_name}_nofma_rows{rows}_threads{thread_count}"] = no_fma_helper["grad_input_bits"]
                rows_report[str(thread_count)] = {
                    "native_matches_fma": native_matches_fma,
                    "native_matches_no_fma": native_matches_no_fma,
                    "fma_no_fma_different": fma_no_fma_different,
                    "fma_sum_first_row": str(float(fma_helper["sum"][0])),
                    "no_fma_sum_first_row": str(float(no_fma_helper["sum"][0])),
                    "native_sha256": digest(native_bits),
                    "fma_helper_sha256": digest(fma_helper["grad_input_bits"]),
                    "no_fma_helper_sha256": digest(no_fma_helper["grad_input_bits"]),
                }
            case_report[str(rows)] = rows_report
        bf16_underflow_report[case_name] = case_report
    torch.set_num_threads(1)

    # Diagnostic-only BF16 subnormal-input probe. Unlike the preceding
    # case, the BF16 gradient operands themselves are minimum subnormals.
    # Multipliers are normal BF16 values chosen so the exact products again
    # straddle the float32 subnormal cancellation boundary. This exposes
    # input-conversion/DAZ behavior without assuming a platform-specific mode.
    bf16_input_subnormal_cases = (
        ("tail_one", bf16_vector_width + 1, bf16_vector_width),
        ("full_second_vector", 2 * bf16_vector_width, bf16_vector_width),
        ("tail_after_two_vectors", 2 * bf16_vector_width + 1, 2 * bf16_vector_width),
        ("full_third_vector", 3 * bf16_vector_width, 2 * bf16_vector_width),
    )
    bf16_input_subnormal_report = {}
    bf16_input_subnormal_summary = {
        "capability": current_cap,
        "vector_width": bf16_vector_width,
        "cases": 0,
        "native_matches_fma": 0,
        "native_matches_no_fma": 0,
        "fma_no_fma_different": 0,
        "bf16_input_min_subnormal": "2^-133",
        "normal_multipliers": "2^-16 and 1.5 * 2^-16",
        "pass_fail_assertions": False,
    }
    bf16_input_min_subnormal = 2.0 ** -133
    bf16_input_multiplier_first = 2.0 ** -16
    bf16_input_multiplier_second = 1.5 * (2.0 ** -16)
    for case_name, dim, placement in bf16_input_subnormal_cases:
        case_report = {}
        for rows in (1, 128):
            grad_input_subnormal = torch.zeros((rows, dim), dtype=torch.bfloat16)
            output_input_subnormal = torch.zeros_like(grad_input_subnormal)
            grad_input_subnormal[:, 0] = -bf16_input_min_subnormal
            output_input_subnormal[:, 0] = bf16_input_multiplier_first
            grad_input_subnormal[:, placement] = bf16_input_min_subnormal
            output_input_subnormal[:, placement] = bf16_input_multiplier_second
            grad_bits = grad_input_subnormal.view(torch.uint16).numpy().copy()
            output_bits = output_input_subnormal.view(torch.uint16).numpy().copy()
            rows_report = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                native = torch.ops.aten._softmax_backward_data(
                    grad_input_subnormal, output_input_subnormal, -1, torch.bfloat16
                ).contiguous()
                native_bits = native.view(torch.uint16).numpy().copy()
                fma_helper = run_lowp_variant(
                    libraries[current_cap], "bfloat16", grad_bits, output_bits
                )
                no_fma_helper = run_lowp_variant(
                    libraries[bf16_no_fma_key], "bfloat16", grad_bits, output_bits
                )
                native_matches_fma = bool(np.array_equal(native_bits, fma_helper["grad_input_bits"]))
                native_matches_no_fma = bool(np.array_equal(native_bits, no_fma_helper["grad_input_bits"]))
                fma_no_fma_different = not np.array_equal(
                    fma_helper["grad_input_bits"], no_fma_helper["grad_input_bits"]
                )
                bf16_input_subnormal_summary["cases"] += 1
                bf16_input_subnormal_summary["native_matches_fma"] += int(native_matches_fma)
                bf16_input_subnormal_summary["native_matches_no_fma"] += int(native_matches_no_fma)
                bf16_input_subnormal_summary["fma_no_fma_different"] += int(fma_no_fma_different)
                arrays[f"bf16_input_subnormal_{case_name}_native_rows{rows}_threads{thread_count}"] = native_bits
                arrays[f"bf16_input_subnormal_{case_name}_fma_rows{rows}_threads{thread_count}"] = fma_helper["grad_input_bits"]
                arrays[f"bf16_input_subnormal_{case_name}_nofma_rows{rows}_threads{thread_count}"] = no_fma_helper["grad_input_bits"]
                rows_report[str(thread_count)] = {
                    "native_matches_fma": native_matches_fma,
                    "native_matches_no_fma": native_matches_no_fma,
                    "fma_no_fma_different": fma_no_fma_different,
                    "fma_sum_first_row": str(float(fma_helper["sum"][0])),
                    "no_fma_sum_first_row": str(float(no_fma_helper["sum"][0])),
                    "native_sha256": digest(native_bits),
                    "fma_helper_sha256": digest(fma_helper["grad_input_bits"]),
                    "no_fma_helper_sha256": digest(no_fma_helper["grad_input_bits"]),
                }
            case_report[str(rows)] = rows_report
        bf16_input_subnormal_report[case_name] = case_report
    torch.set_num_threads(1)

    # Thread-count sweep uses identical contiguous grad/output values and
    # changes only the native ATen worker count for the backward operator.
    torch.set_num_threads(1)
    for dim in dims:
        dim_threads = {}
        for rows in batches:
            vals = [(((i * 37 + 17) % 997) - 997 // 2) / 503.0 for i in range(rows * dim)]
            grad_vals = [((((i * 53 + 29) % 991) - 495) / 997.0) for i in range(rows * dim)]
            logits = torch.tensor(vals, dtype=torch.float32).reshape(rows, dim)
            grad = torch.tensor(grad_vals, dtype=torch.float32).reshape(rows, dim)
            soft_output = torch.softmax(logits, dim=-1)
            log_output = torch.log_softmax(logits, dim=-1)
            torch.set_num_threads(1)
            reference_soft = torch.ops.aten._softmax_backward_data(
                grad, soft_output, -1, torch.float32).contiguous().numpy().copy()
            reference_log = torch.ops.aten._log_softmax_backward_data(
                grad, log_output, -1, torch.float32).contiguous().numpy().copy()
            per_batch = {}
            for thread_count in thread_counts:
                torch.set_num_threads(thread_count)
                soft_result = torch.ops.aten._softmax_backward_data(
                    grad, soft_output, -1, torch.float32).contiguous().numpy().copy()
                log_result = torch.ops.aten._log_softmax_backward_data(
                    grad, log_output, -1, torch.float32).contiguous().numpy().copy()
                per_batch[str(thread_count)] = {
                    "softmax_backward_vs_single_thread": stats(soft_result, reference_soft),
                    "logsoftmax_backward_vs_single_thread": stats(log_result, reference_log),
                    "softmax_backward_matches_single_thread": bool(
                        np.array_equal(soft_result, reference_soft)),
                    "logsoftmax_backward_matches_single_thread": bool(
                        np.array_equal(log_result, reference_log)),
                }
                arrays[f"thread{thread_count}_dim{dim}_rows{rows}_softmax_backward"] = soft_result
                arrays[f"thread{thread_count}_dim{dim}_rows{rows}_logsoftmax_backward"] = log_result
            dim_threads[str(rows)] = per_batch
        thread_report[str(dim)] = dim_threads
    torch.set_num_threads(1)

    np.savez_compressed(out / "aten_vec_softmax_backward_tensors.npz", **arrays)

    # Read-only inspection of the shipped CPU binary and its compiled backward symbols.
    native_binary_inspection = {
        "torch_build_config": torch.__config__.show(),
        "nm_path": shutil.which("nm"),
        "objdump_path": shutil.which("objdump"),
        "compiler_version": None,
        "library_path": str(torch_root / "lib" / "libtorch_cpu.so"),
        "library_sha256": None,
        "matching_symbols": [],
        "disassembly": {},
    }
    compiler = shutil.which("g++")
    if compiler:
        cv = subprocess.run([compiler, "--version"], capture_output=True, text=True)
        native_binary_inspection["compiler_version"] = cv.stdout.splitlines()[0] if cv.stdout else cv.stderr[:500]
    native_library = torch_root / "lib" / "libtorch_cpu.so"
    if native_library.exists():
        library_hasher = hashlib.sha256()
        with native_library.open("rb") as library_stream:
            for chunk in iter(lambda: library_stream.read(1024 * 1024), b""):
                library_hasher.update(chunk)
        native_binary_inspection["library_sha256"] = library_hasher.hexdigest()
        nm = shutil.which("nm")
        objdump = shutil.which("objdump")
        if nm:
            proc = subprocess.Popen(
                [nm, "-S", "--defined-only", str(native_library)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            symbol_records = []
            for line in proc.stdout:
                if any(term in line for term in (
                    "softmax_backward_lastdim_kernel_impl",
                    "map2_reduce_allIf",
                    "map2INf",
                    "vec_host_softmax_backward_lastdim",
                )):
                    fields = line.split()
                    if len(fields) >= 4:
                        try:
                            address = int(fields[0], 16)
                            size = int(fields[1], 16)
                        except ValueError:
                            continue
                        symbol_records.append({
                            "address": address,
                            "size": size,
                            "type": fields[2],
                            "symbol": fields[3],
                            "line": line.strip(),
                        })
            _, nm_stderr = proc.communicate()
            native_binary_inspection["nm_returncode"] = proc.returncode
            native_binary_inspection["nm_stderr"] = nm_stderr[-1000:]
            native_binary_inspection["matching_symbols"] = [x["line"] for x in symbol_records[:60]]
            if objdump:
                kernel_records = [
                    x for x in symbol_records
                    if "softmax_backward_lastdim_kernel_impl" in x["symbol"]
                    and ".cold" not in x["symbol"]
                ]
                float_vec_records = [
                    x for x in symbol_records
                    if "map2_reduce_allIf" in x["symbol"] or "map2INf" in x["symbol"]
                ]
                lowp_vec_records = [
                    x for x in symbol_records
                    if "map2_reduce_all" in x["symbol"]
                    and ("Half" in x["symbol"] or "BFloat16" in x["symbol"])
                    and ".cold" not in x["symbol"]
                ]
                native_binary_inspection["lowp_vec_symbols"] = [
                    x["line"] for x in lowp_vec_records
                ]
                # The OpenMP worker body is emitted as a separate outlined
                # invoke_parallel lambda. Disassemble those symbols explicitly
                # so its arithmetic can be compared with the inline serial body
                # in softmax_backward_lastdim_kernel_impl.
                parallel_lambda_records = [
                    x for x in symbol_records
                    if "invoke_parallel" in x["symbol"]
                    and "vec_host_softmax_backward_lastdim" in x["symbol"]
                    and "_omp_fn.0" in x["symbol"]
                    and ".cold" not in x["symbol"]
                ]
                native_binary_inspection["parallel_lambda_symbols"] = [
                    x["line"] for x in parallel_lambda_records
                ]
                selected_records = (
                    kernel_records + parallel_lambda_records + lowp_vec_records + float_vec_records
                )[:48]
                native_binary_inspection["selected_disassembly_symbols"] = [
                    x["line"] for x in selected_records
                ]
                for record in selected_records:
                    start = record["address"]
                    stop = start + record["size"]
                    key = f'{record["symbol"]}@0x{start:x}'
                    dis = subprocess.run(
                        [
                            objdump, "-dC", f"--start-address=0x{start:x}",
                            f"--stop-address=0x{stop:x}", str(native_library)
                        ],
                        capture_output=True, text=True
                    )
                    text_dis = dis.stdout
                    dis_lines = text_dis.splitlines()
                    instruction_lines = [
                        x for x in dis_lines
                        if any(op in x.lower() for op in (
                            "vfmadd", "vfnmadd", "vmulps", "vmulss",
                            "vaddps", "vaddss", "vsubps", "vsubss", "call", "jmp"
                        ))
                    ]

                    # Capture both sides of each runtime in_parallel_region()
                    # branch. In the native last-dimension kernel, this branch
                    # can route serial execution and worker-thread execution
                    # through separately laid-out copies of the vector loop.
                    parallel_region_branches = []
                    for call_index, call_line in enumerate(dis_lines):
                        if "at::in_parallel_region()" not in call_line:
                            continue
                        branch_index = None
                        branch_match = None
                        for candidate_index in range(call_index + 1, min(call_index + 8, len(dis_lines))):
                            candidate = dis_lines[candidate_index]
                            match = re.search(r"\b(j[a-z]+)\s+([0-9a-f]+)\b", candidate)
                            if match:
                                branch_index = candidate_index
                                branch_match = match
                                break
                        if branch_index is None:
                            continue
                        target_address = int(branch_match.group(2), 16)
                        target_index = next((
                            j for j, candidate in enumerate(dis_lines)
                            if re.match(r"\s*([0-9a-f]+):", candidate)
                            and int(re.match(r"\s*([0-9a-f]+):", candidate).group(1), 16) == target_address
                        ), None)
                        fallthrough_index = branch_index + 1
                        branch_target_window = (
                            dis_lines[max(0, target_index - 8):min(len(dis_lines), target_index + 72)]
                            if target_index is not None else []
                        )
                        fallthrough_window = dis_lines[
                            max(0, fallthrough_index - 8):min(len(dis_lines), fallthrough_index + 72)
                        ]
                        parallel_region_branches.append({
                            "call_site": call_line.strip(),
                            "conditional_branch": dis_lines[branch_index].strip(),
                            "branch_mnemonic": branch_match.group(1),
                            "taken_target": f"0x{target_address:x}",
                            "fallthrough_address": (
                                re.match(r"\s*([0-9a-f]+):", dis_lines[fallthrough_index]).group(1)
                                if fallthrough_index < len(dis_lines)
                                and re.match(r"\s*([0-9a-f]+):", dis_lines[fallthrough_index])
                                else None
                            ),
                            "branch_target_window": branch_target_window,
                            "fallthrough_window": fallthrough_window,
                            "target_window_fp_instructions": [
                                x for x in branch_target_window
                                if any(op in x.lower() for op in (
                                    "vfmadd", "vfnmadd", "vmulps", "vmulss",
                                    "vaddps", "vaddss", "vsubps", "vsubss"
                                ))
                            ],
                            "fallthrough_window_fp_instructions": [
                                x for x in fallthrough_window
                                if any(op in x.lower() for op in (
                                    "vfmadd", "vfnmadd", "vmulps", "vmulss",
                                    "vaddps", "vaddss", "vsubps", "vsubss"
                                ))
                            ],
                        })
                    native_binary_inspection["disassembly"][key] = {
                        "address": start,
                        "size": record["size"],
                        "returncode": dis.returncode,
                        "instruction_counts": {
                            op: sum(op in x.lower() for x in text_dis.splitlines())
                            for op in (
                                "vfmadd", "vfnmadd", "vmulps", "vmulss",
                                "vaddps", "vaddss", "vsubps", "vsubss"
                            )
                        },
                        "matching_instruction_lines": instruction_lines[:160],
                        "parallel_region_branches": parallel_region_branches,
                        "disassembly_excerpt": (
                            dis_lines
                            if "softmax_backward_lastdim_kernel_impl" in record["symbol"]
                            and "log_softmax" not in record["symbol"]
                            else dis_lines[:700]
                        ),
                        "stderr": dis.stderr[-1000:],
                    }

        (out / "aten_softmax_backward_binary_inspection.json").write_text(
            json.dumps(native_binary_inspection, indent=2, sort_keys=True) + "\n"
        )

    report = {
        "audit": "read-only source-faithful float32/float64/float16/bfloat16 DEFAULT/AVX2/AVX512 last-dimension softmax and log-softmax backward",
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), platform.processor()),
        "torch_version": torch.__version__,
        "current_cpu_capability": current_cap,
        "tested_last_dimensions": list(dims),
        "tested_batch_sizes": list(batches),
        "tested_backward_input_layouts": list(layout_specs),
        "backward_input_layout_sweep": layout_report,
        "tested_backward_thread_counts": list(thread_counts),
        "backward_thread_count_sweep": thread_report,
        "openmp_helper_compiled_variants": sorted(openmp_libraries),
        "openmp_helper_compile": {
            key: value for key, value in compile_reports.items() if key.endswith("_OPENMP")
        },
        "openmp_helper_thread_sweep": openmp_report,
        "aten_parallel_helper_thread_sweep": aten_parallel_report,
        "path_reproduction_summary": path_reproduction_summary,
        "double_tested_last_dimensions": list(double_dims),
        "double_aten_parallel_helper_thread_sweep": double_parallel_report,
        "double_path_reproduction_summary": double_path_reproduction_summary,
        "double_no_fma_summary": double_no_fma_summary,
        "lowp_tested_last_dimensions": list(lowp_dims),
        "lowp_input_patterns": list(lowp_input_patterns),
        "lowp_aten_parallel_helper_thread_sweep": lowp_parallel_report,
        "lowp_no_fma_summary": lowp_no_fma_summary,
        "lowp_fma_no_fma_agreement_summary": lowp_fma_no_fma_agreement_summary,
        "bf16_extreme_report": bf16_extreme_report,
        "bf16_extreme_summary": bf16_extreme_summary,
        "bf16_underflow_report": bf16_underflow_report,
        "bf16_underflow_summary": bf16_underflow_summary,
        "bf16_input_subnormal_report": bf16_input_subnormal_report,
        "bf16_input_subnormal_summary": bf16_input_subnormal_summary,
        "native_binary_inspection": native_binary_inspection,
        "compiler": shutil.which("g++"),
        "compile": compile_reports,
        "compiled_variants": sorted(libraries),
        "shapes": report_shapes,
        "training_performed": False,
        "optimizer_steps_performed": 0,
        "environment_steps_performed": 0,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
    }
    (out / "aten_vec_softmax_backward_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cpu_model": report["cpu_model"],
        "current_cpu_capability": current_cap,
        "compiled_variants": report["compiled_variants"],
        "tested_last_dimensions": list(dims),
        "tested_batch_sizes": list(batches),
        "backward_layouts_all_equal": all(
            layout["softmax_backward_matches_contiguous"]
            and layout["logsoftmax_backward_matches_contiguous"]
            for dim in layout_report.values()
            for batch in dim.values()
            for layout in batch.values()
        ),
        "backward_thread_counts_all_equal": all(
            item["softmax_backward_matches_single_thread"]
            and item["logsoftmax_backward_matches_single_thread"]
            for dim in thread_report.values()
            for batch in dim.values()
            for item in batch.values()
        ),
        "path_reproduction_summary": path_reproduction_summary,
        "double_tested_last_dimensions": list(double_dims),
        "double_path_reproduction_summary": double_path_reproduction_summary,
        "double_no_fma_summary": double_no_fma_summary,
        "lowp_tested_last_dimensions": list(lowp_dims),
        "lowp_input_patterns": list(lowp_input_patterns),
        "lowp_no_fma_summary": lowp_no_fma_summary,
        "lowp_fma_no_fma_agreement_summary": lowp_fma_no_fma_agreement_summary,
        "bf16_extreme_summary": bf16_extreme_summary,
        "bf16_underflow_summary": bf16_underflow_summary,
        "bf16_input_subnormal_summary": bf16_input_subnormal_summary,
        "training_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
