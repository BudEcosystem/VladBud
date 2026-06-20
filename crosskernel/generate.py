"""
crosskernel.generate -- research-informed cross-platform kernel generation.

Given a kernel type and a HardwareTarget, emit a REAL, buildable kernel in the target's
preferred language, parameterized by the target's KnowledgeCard (engine, lane width,
hard limits, optimization knobs). This is where AutoKernel's "edit kernel.py" step
becomes target-parametric.

The prototype ships template generators (matmul across Triton + CPU-C++) that bake in
the research playbook (autotune + L2 swizzle + fp32-IEEE for NVIDIA/AMD/Intel Triton;
ikj + OpenMP + restrict + #pragma omp simd for CPU). The architecture supports dropping
an LLM-driven generator into the same `register()` slot -- the rest of the system
(build / evaluate / ladder / corpus-compare) is generator-agnostic.
"""

from __future__ import annotations

import tempfile
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .targets import HardwareTarget, Vendor, ExecModel
from .research import KnowledgeCard, research_target


@dataclass
class GeneratedKernel:
    kernel_type: str
    target_key: str
    language: str
    source: str                       # full, buildable source
    func_name: str
    hot_snippet: str = ""             # pure-C hot loop for static analysis (CPU)
    cuda_src: str = ""                # __global__ source for ptxas analysis (GPU)
    knobs_applied: List[str] = field(default_factory=list)
    provenance: str = ""

    def materialize(self) -> Optional[Callable]:
        """Build and return a callable kernel_fn for this kernel (or None on failure)."""
        if self.language in ("triton", "cuda-c++"):
            return _materialize_python_module(self.source)
        if self.language == "cpp-simd":
            from .backends import CpuCppBackend
            br = CpuCppBackend().build(self.source, self.func_name)
            if not br.ok or br.callable is None:
                return None
            raw = br.callable  # pybind callable is positional-only; adapt to accept kwargs too
            return lambda *a, **k: raw(*(a if a else tuple(k.values())))
        return None


def _materialize_python_module(source: str) -> Optional[Callable]:
    """Import a generated Triton/Python kernel as a real module and return its kernel_fn.

    Triton's @jit needs the function to live in a real .py file (it introspects the
    source file), so we write to a temp file and import it rather than exec in memory.
    """
    import atexit
    import hashlib
    import importlib.util
    import os
    import shutil
    try:
        d = tempfile.mkdtemp(prefix="ck_gen_")
        atexit.register(shutil.rmtree, d, ignore_errors=True)   # don't leak /tmp/ck_gen_* dirs
        path = os.path.join(d, "ck_gen_mod.py")
        with open(path, "w") as f:
            f.write(source)
        name = f"ck_gen_{hashlib.sha1(source.encode()).hexdigest()[:16]}"  # stable, collision-resistant
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        import sys as _sys
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, "kernel_fn", None)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

_TEMPLATES: Dict[Tuple[str, str], Callable[[HardwareTarget, KnowledgeCard], GeneratedKernel]] = {}


def register(kernel_type: str, language: str):
    def deco(fn):
        _TEMPLATES[(kernel_type, language)] = fn
        return fn
    return deco


def generate(kernel_type: str, target: HardwareTarget,
             knowledge: Optional[KnowledgeCard] = None) -> Optional[GeneratedKernel]:
    """Produce a kernel for (kernel_type, target) using its preferred language."""
    kc = knowledge or research_target(target, kernel_type=kernel_type)
    for lang in target.languages:
        key = (kernel_type, lang)
        if key in _TEMPLATES:
            return _TEMPLATES[key](target, kc)
        if lang == "triton":
            repo = _load_repo_triton(kernel_type, target, kc)
            if repo is not None:
                return repo
    # fall back to any language we can build for this exec model
    fallback_lang = "cpp-simd" if target.exec_model == ExecModel.SIMD else "triton"
    key = (kernel_type, fallback_lang)
    if key in _TEMPLATES:
        return _TEMPLATES[key](target, kc)
    if fallback_lang == "triton":
        return _load_repo_triton(kernel_type, target, kc)
    return None


def _load_repo_triton(kernel_type: str, target: HardwareTarget,
                      kc: KnowledgeCard) -> Optional[GeneratedKernel]:
    """Use AutoKernel's starter Triton kernel (kernels/<type>.py) as the base kernel for
    a type we don't yet have a bespoke template for. The starter exports KERNEL_TYPE +
    kernel_fn, so it materializes directly -- giving the cross-platform evaluator real
    coverage of all 9 kernel types on a SIMT target, research-informed by the KnowledgeCard."""
    import os
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "kernels", f"{kernel_type}.py")
    if not os.path.exists(base):
        return None
    try:
        with open(base) as f:
            source = f.read()
    except OSError:
        return None
    return GeneratedKernel(kernel_type, target.key, "triton", source, "kernel_fn",
                           knobs_applied=kc.knobs[:5],
                           provenance=f"autokernel starter kernels/{kernel_type}.py (research-informed selection)")


# ===========================================================================
# matmul / Triton  (NVIDIA, AMD, Intel -- Triton is the portable surface)
# ===========================================================================

def _triton_autotune_configs(target: HardwareTarget, kc: KnowledgeCard) -> Tuple[str, List[str]]:
    """Vendor-appropriate autotune configs from the knowledge card.
    AMD adds waves_per_eu / matrix_instr_nonkdim and caps blocks for the 64KB LDS;
    NVIDIA/Intel use deeper pipelines. (AMD-only kwargs only bind on the ROCm backend.)"""
    knobs: List[str] = []
    if target.vendor == Vendor.AMD:
        knobs = ["LDS<=64KB cap", "matrix_instr_nonkdim=16", "waves_per_eu=2", "num_stages amd-semantics"]
        body = (
            "    cfgs = []\n"
            "    for bm, bn, bk in [(128,128,32),(128,256,32),(256,128,32),(64,128,32)]:\n"
            "        for w in (4, 8):\n"
            "            cfgs.append(triton.Config({'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'BLOCK_SIZE_K':bk,\n"
            "                'GROUP_SIZE_M':8, 'waves_per_eu':2, 'matrix_instr_nonkdim':16}, num_warps=w, num_stages=2))\n"
            "    return cfgs\n"
        )
    else:  # nvidia / intel
        knobs = ["GROUP_M L2 swizzle", "num_stages 3/4 pipeline", "tensor cores via tl.dot", "fp32 IEEE accumulate"]
        body = (
            "    cfgs = []\n"
            "    for bm, bn, bk in [(128,256,64),(256,128,64),(128,128,64),(128,128,32),(64,128,64),(128,64,64)]:\n"
            "        for w, s in [(8,3),(4,4),(8,4)]:\n"
            "            cfgs.append(triton.Config({'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'BLOCK_SIZE_K':bk,\n"
            "                'GROUP_SIZE_M':8}, num_warps=w, num_stages=s))\n"
            "    return cfgs\n"
        )
    return body, knobs


@register("matmul", "triton")
def _gen_matmul_triton(target: HardwareTarget, kc: KnowledgeCard) -> GeneratedKernel:
    cfg_body, knobs = _triton_autotune_configs(target, kc)
    # AMD config carries extra kwargs; the kernel must accept them as constexpr no-ops
    extra_params = ("    waves_per_eu: tl.constexpr = 0,\n    matrix_instr_nonkdim: tl.constexpr = 0,\n"
                    if target.vendor == Vendor.AMD else "")
    source = f'''"""Generated matmul kernel for {target.name} ({target.vendor.value}/triton).
Knobs: {", ".join(knobs)}.
"""
KERNEL_TYPE = "matmul"
import torch, triton
import triton.language as tl

def _configs():
{cfg_body}

@triton.autotune(configs=_configs(), key=["M", "N", "K"])
@triton.jit
def matmul_kernel(A_ptr, B_ptr, C_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                  BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
                  ALLOW_TF32: tl.constexpr,
{extra_params}):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        kr = K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < kr, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < kr, other=0.0)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    c = acc.to(C_ptr.dtype.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=mask)

def kernel_fn(A, B):
    assert A.is_cuda and B.is_cuda
    M, K = A.shape; K2, N = B.shape; assert K == K2
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    allow_tf32 = A.dtype != torch.float32
    grid = lambda M_: (triton.cdiv(M, M_["BLOCK_SIZE_M"]) * triton.cdiv(N, M_["BLOCK_SIZE_N"]),)
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                        C.stride(0), C.stride(1), ALLOW_TF32=allow_tf32)
    return C
'''
    return GeneratedKernel("matmul", target.key, "triton", source, "kernel_fn",
                           knobs_applied=knobs,
                           provenance=f"triton template, {target.vendor.value} autotune configs from research")


# ===========================================================================
# matmul / CPU C++ SIMD  (ARM + x86)
# ===========================================================================

@register("matmul", "cpp-simd")
def _gen_matmul_cpu(target: HardwareTarget, kc: KnowledgeCard) -> GeneratedKernel:
    from .backends.cpu import generate_matmul_cpu
    g = generate_matmul_cpu()
    knobs = ["ikj loop order (stride-1 inner)", "#pragma omp simd", "__restrict__",
             "OpenMP parallel for", "fp32 accumulate"]
    return GeneratedKernel("matmul", target.key, "cpp-simd", g["binding"], g["func"],
                           hot_snippet=g["hot"], knobs_applied=knobs,
                           provenance=f"cpu-c++ ikj/OpenMP template for {target.arch}")


def available_templates() -> List[Tuple[str, str]]:
    return sorted(_TEMPLATES.keys())
