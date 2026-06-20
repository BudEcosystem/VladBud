"""
crosskernel.backends.cpu -- the universal CPU backend (C++ / OpenMP / SIMD).

This is the cornerstone of "create + validate + qualitatively analyse a kernel
locally, with no accelerator". It mirrors AutoKernel's existing CUDA-C++ path
(`load_inline`) but for the host CPU, which every machine has. So even on a box
whose only accelerator is, say, one NVIDIA card, the agent can fully close the
generate -> compile -> validate -> statically-rank loop for a CPU kernel, and use
the same machinery to cross-analyze kernels for hardware it does not own.

Correctness uses a relative-Frobenius-norm metric (robust to the near-zero-element
brittleness that makes AutoKernel's elementwise allclose mis-FAIL correct matmuls).
"""

from __future__ import annotations

import hashlib
import time as _time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .base import BuildResult, Correctness
from ..analysis import compiler_vec_report, llvm_mca


class CpuCppBackend:
    name = "cpu-cpp"
    device_string = "cpu"
    languages = ("cpp-simd",)

    def available(self) -> bool:
        import shutil
        return bool(shutil.which("g++") or shutil.which("clang++"))

    # -- build -----------------------------------------------------------
    def build(self, source: str, func_name: str,
              extra_cflags: Optional[List[str]] = None,
              extra_ldflags: Optional[List[str]] = None) -> BuildResult:
        t0 = _time.time()
        try:
            from torch.utils.cpp_extension import load_inline
        except Exception as e:  # torch missing
            return BuildResult(ok=False, error=f"torch.cpp_extension unavailable: {e}")
        cflags = extra_cflags or ["-O3", "-march=native", "-fopenmp", "-funroll-loops"]
        ldflags = extra_ldflags or ["-fopenmp"]
        try:
            mod = load_inline(
                # stable content hash (NOT the per-process-salted builtin hash) so torch's
                # load_inline build cache hits across runs instead of recompiling every time.
                name=f"ck_{func_name}_{hashlib.sha1(source.encode()).hexdigest()[:16]}",
                cpp_sources=[source], functions=[func_name],
                extra_cflags=cflags, extra_ldflags=ldflags, verbose=False,
            )
            fn = getattr(mod, func_name)
            return BuildResult(ok=True, callable=fn, build_seconds=_time.time() - t0)
        except Exception as e:
            return BuildResult(ok=False, error=str(e)[:600], build_seconds=_time.time() - t0)

    # -- validate (robust) ----------------------------------------------
    def validate(self, fn: Callable, ref_fn: Callable, gen_inputs: Callable,
                 trials: int = 5, atol: float = 1e-2, rtol: float = 1e-2) -> Correctness:
        import torch
        worst_abs, worst_rel, passed = 0.0, 0.0, True
        detail = ""
        for t in range(trials):
            inputs = gen_inputs(seed=1000 + t)
            ref = ref_fn(**inputs)
            try:
                out = fn(*inputs.values())
            except Exception as e:
                return Correctness(False, t, detail=f"runtime error: {e}")
            out_f, ref_f = out.float(), ref.float()
            if out_f.shape != ref_f.shape:
                return Correctness(False, t, detail=f"shape {tuple(out_f.shape)} vs {tuple(ref_f.shape)}")
            if torch.isnan(out_f).any() or torch.isinf(out_f).any():
                return Correctness(False, t, detail="NaN/Inf in output")
            abs_err = (out_f - ref_f).abs().max().item()
            rel = ((out_f - ref_f).norm() / (ref_f.norm() + 1e-12)).item()
            worst_abs = max(worst_abs, abs_err)
            worst_rel = max(worst_rel, rel)
            # robust gate: relative Frobenius within a dtype-scaled bound
            if rel > max(rtol * 5, 1e-3):
                passed = False
                detail = f"rel_fro_err={rel:.2e} at trial {t}"
        return Correctness(passed, trials, worst_abs, worst_rel, detail)

    # -- time (local only) ----------------------------------------------
    def time(self, fn: Callable, gen_inputs: Callable,
             warmup: int = 10, rep: int = 50) -> Optional[float]:
        import torch
        inputs = list(gen_inputs(seed=0).values())
        for _ in range(warmup):
            fn(*inputs)
        ts = []
        for _ in range(rep):
            t0 = _time.perf_counter()
            fn(*inputs)
            ts.append((_time.perf_counter() - t0) * 1e3)  # ms
        ts.sort()
        return ts[len(ts) // 2]

    # -- static analysis (hardware-free) --------------------------------
    def static_analyze(self, compute_snippet: str,
                        cross_mcpu: Optional[List[str]] = None) -> Dict[str, Any]:
        """Vectorization report + llvm-mca static throughput for the hot loop.
        `cross_mcpu` lets you also analyze for CPUs you do NOT own (e.g. an x86
        AVX-512 part from this ARM host, or vice-versa) -- the cross-platform case.
        """
        res: Dict[str, Any] = {}
        res["vectorization"] = compiler_vec_report(compute_snippet)
        res["mca_native"] = llvm_mca(compute_snippet, is_source=True, mcpu="native")
        if cross_mcpu:
            res["mca_cross"] = {}
            for mcpu in cross_mcpu:
                # Cross-uarch: ask "how would this code schedule on <mcpu>?"
                triple = "x86_64-linux-gnu" if mcpu in (
                    "skylake-avx512", "sapphirerapids", "znver4", "znver5", "icelake-server"
                ) else "aarch64-linux-gnu"
                flags = ["-O3"]
                # choose an ISA flag compatible with the cross target
                if triple.startswith("x86"):
                    flags.append("-mavx2" if mcpu == "znver1" else "-mavx512f")
                else:
                    flags.append("-march=armv9-a+sve2")
                res["mca_cross"][mcpu] = llvm_mca(
                    compute_snippet, is_source=True, mcpu=mcpu,
                    mtriple=triple, src_flags=flags)
        return res


# ---------------------------------------------------------------------------
# A ready example: a tiled, OpenMP-parallel CPU matmul the "agent" produced.
# Returns (torch_binding_source, hot_compute_snippet, func_name).
# ---------------------------------------------------------------------------

def generate_matmul_cpu() -> Dict[str, str]:
    """Produce a CPU matmul kernel: a torch-bound version for validation/timing,
    and a pure-C hot snippet for static analysis."""
    hot = r"""
#include <stddef.h>
// C = A(MxK) * B(KxN), row-major, fp32. The compute the agent wants analyzed.
void matmul_hot(float* __restrict__ C, const float* __restrict__ A,
                const float* __restrict__ B, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) C[i*N + j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float a = A[i*K + k];
            const float* __restrict__ brow = B + k*N;
            float* __restrict__ crow = C + i*N;
            #pragma omp simd
            for (int j = 0; j < N; ++j) crow[j] += a * brow[j];  // ikj order -> stride-1, vectorizable
        }
    }
}
"""
    binding = r"""
#include <torch/extension.h>
#include <vector>
// Same ikj-ordered, SIMD-friendly matmul, wrapped for PyTorch validation/timing.
torch::Tensor matmul_cpu(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim()==2 && B.dim()==2 && A.size(1)==B.size(0), "shape");
    A = A.contiguous().to(torch::kFloat32);
    B = B.contiguous().to(torch::kFloat32);
    int64_t M=A.size(0), K=A.size(1), N=B.size(1);
    auto C = torch::zeros({M, N}, torch::kFloat32);
    const float* a=A.data_ptr<float>(); const float* b=B.data_ptr<float>();
    float* c=C.data_ptr<float>();
    #pragma omp parallel for
    for (int64_t i=0;i<M;++i){
        for (int64_t k=0;k<K;++k){
            float av=a[i*K+k]; const float* br=b+k*N; float* cr=c+i*N;
            #pragma omp simd
            for (int64_t j=0;j<N;++j) cr[j]+=av*br[j];
        }
    }
    return C;
}
"""
    return {"binding": binding, "hot": hot, "func": "matmul_cpu"}
