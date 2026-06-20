"""
crosskernel.research -- autokernel researches hardware / ISA / architecture.

To produce an *optimal* kernel for a target, the agent needs more than peak FLOPS:
it needs the target's execution model, its matrix/vector instruction set, its memory
hierarchy limits, and the per-platform optimization playbook + anti-patterns. This
module assembles that into a `KnowledgeCard`, from three sources, cheapest first:

  1. the structured spec DB (`crosskernel.targets`)            -- always
  2. a curated, cited knowledge base distilled from research   -- always
  3. the reference corpus (`crosskernel.corpus`), if built     -- per kernel type
  4. LIVE web research (WebSearch/WebFetch), optional           -- for unknown targets

The curated KB encodes the load-bearing facts an agent must respect to not generate
a wrong-or-slow kernel (wavefront=64 on AMD, LDS<=64KB, fp32 accumulation, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .targets import HardwareTarget, Vendor, ExecModel, get_target, TARGETS


# ---------------------------------------------------------------------------
# Curated knowledge base  (vendor / exec-model playbooks, from the research briefs)
# ---------------------------------------------------------------------------
# Each entry: the authoring language, the matrix/vector engine, the hard limits an
# agent MUST respect, the optimization knobs (ordered by typical impact), the
# anti-patterns, and how to compile + validate + perf-estimate WITHOUT the hardware.

_PLAYBOOK: Dict[str, Dict[str, Any]] = {
    "nvidia/simt": {
        "engine": "Tensor Cores (wmma/wgmma; Blackwell tcgen05/MXFP)",
        "lane_width": 32,
        "hard_limits": ["shared mem <= 228KB/SM (Hopper/Blackwell)", "1024 threads/block"],
        "knobs": ["block tiling BLOCK_M/N/K", "num_warps, num_stages (literal pipeline depth)",
                  "tensor cores via tl.dot / mma", "cp.async (Ampere+) / TMA (Hopper+)",
                  "GROUP_M L2 swizzle", "@triton.autotune", "register tiling"],
        "anti_patterns": ["fp32 tl.dot defaults to TF32 -> fails 1e-4 (set allow_tf32=False)",
                          "uncoalesced global access", "shared-mem bank conflicts",
                          "register spills (check ptxas -v)",
                          "tcgen05/TMEM MMA on CONSUMER Blackwell SM12x (sm_120/sm_121) -- NOT present; "
                          "TMEM+tcgen05 are datacenter SM100 only -> targeting them on GB10 fails"],
        "compile": "nvrtc / load_inline(cuda_sources) / @triton.jit",
        "validate_no_hw": "TRITON_INTERPRET=1 (correctness); ptxas -v (static perf proxy)",
        "perf_no_hw": "ptxas regs/smem/spills, ttgir/ptx (mma? cp.async?), roofline",
        "notes": "GB10=sm_121 (consumer Blackwell SM12x): NO TMEM, NO tcgen05 (those are datacenter SM100); "
                 "build as sm_120 (runs on sm_121 natively). Triton tl.dot fp8/fp16 GEMM is strong out-of-box; "
                 "FA ~1.5x over Hopper. cuBLAS lags new silicon so Triton autotune can win. [researched: arxiv 2604.23466, NVIDIA Triton-Blackwell blog]",
    },
    "amd/simt": {
        "engine": "MFMA matrix cores (CDNA) / WMMA (RDNA)",
        "lane_width": 64,
        "hard_limits": ["LDS <= 64KB/CU (all CDNA)", "wavefront = 64 (CDNA) -> num_warps doubles thread count"],
        "knobs": ["matrix_instr_nonkdim (16 usually > 32)", "waves_per_eu",
                  "num_stages (0 single-GEMM, 1 fused-FA -- DIFFERENT meaning vs NVIDIA)",
                  "kpack (gfx<950)", "block tiling capped so LDS<=64KB"],
        "anti_patterns": ["reusing NVIDIA configs (never port)", "32-bit warp masks (use 64-bit ull)",
                          "FP8 fnuz(CDNA3) vs OCP(CDNA4) mismatch -> silent 2x error",
                          "num_stages>1 overflowing 64KB LDS"],
        "compile": "hiprtc / load_inline(cuda_sources -> AUTO-HIPIFY) / @triton.jit(auto HIPBackend)",
        "validate_no_hw": "Triton interpreter; CPU reference",
        "perf_no_hw": "roofline from gcnArchName spec; re-autotune required",
        "notes": "ROCm reuses torch.cuda namespace; gate on torch.version.hip. CUDA-C++ path ports for free via hipify.",
    },
    "intel/simt": {
        "engine": "XMX / DPAS systolic matrix",
        "lane_width": 16,
        "hard_limits": ["no SMEM analog (dot operands in registers) -> watch register pressure",
                        "sub-group 8/16/32 (16 on Max)"],
        "knobs": ["reqd_sub_group_size(16)", "2D block load (triton_gen.2Dblockload)",
                  "DPAS tile 8x16x16 / 16x16x16", "register-pressure passes"],
        "anti_patterns": ["assuming shared memory", "get_device_capability() returns dict not tuple",
                          "FP8 not in joint_matrix table"],
        "compile": "icpx -fsycl / load_inline(sycl_sources) (PyTorch>=2.8) / pytorch-triton-xpu",
        "validate_no_hw": "Triton interpreter; CPU reference",
        "perf_no_hw": "roofline from Xe spec; IGC reports",
        "notes": "device='xpu' not 'cuda'; torch.xpu.* mirrors torch.cuda.*.",
    },
    "arm/simd": {
        "engine": "NEON (128b) / SVE2 (VLA) + BF16 + I8MM matrix (SMMLA/BFMMLA)",
        "lane_width": 4,
        "hard_limits": ["peak = cores * freq * (DLEN/32) * 2 * FMA_units", "memory-bandwidth bound for big tensors"],
        "knobs": ["-O3 -march=native (or armv9-a+sve2)", "#pragma omp simd", "__restrict__",
                  "ikj loop order (stride-1 inner) for matmul", "BF16/I8MM dot for ML",
                  "OpenMP parallel for over rows", "cache blocking"],
        "anti_patterns": ["aliasing without restrict (blocks vectorization)",
                          "strided inner loop (kills coalescing/vectorization)",
                          "fp reduction in scalar (use #pragma omp simd reduction)"],
        "compile": "torch.utils.cpp_extension.load_inline (host C++); g++/clang -O3 -march=native -fopenmp",
        "validate_no_hw": "RUN NATIVELY (CPU is always present) vs torch reference",
        "perf_no_hw": "llvm-mca / OSACA (AArch64) + compiler vec report + roofline",
        "notes": "This is the GB10 Grace CPU side AND the universal fallback target.",
    },
    "x86/simd": {
        "engine": "AVX-512 (+VNNI/BF16) or AMX tile matmul",
        "lane_width": 16,
        "hard_limits": ["peak fp32 = cores*freq*lanes*2*FMA_units (1 vs 2 FMA units = 2x error)",
                        "AVX-512 turbo down-clock"],
        "knobs": ["-O3 -march=native (or -mavx512f -mavx512bf16)", "#pragma omp simd", "__restrict__",
                  "AMX tile (TDPBF16PS) for matmul", "oneDNN/libxsmm microkernels", "cache blocking"],
        "anti_patterns": ["assuming 2 FMA units on client/entry parts", "unaligned loads",
                          "ignoring AVX-512 frequency throttling"],
        "compile": "load_inline (host C++); g++/clang -O3 -march=native -fopenmp",
        "validate_no_hw": "RUN NATIVELY vs torch reference",
        "perf_no_hw": "llvm-mca / uiCA (Intel ~1% err) / OSACA + vec report + roofline",
        "notes": "Universal fallback target alongside ARM.",
    },
    "google/systolic": {
        "engine": "MXU systolic (256x256 Trillium) + VPU vector",
        "lane_width": 0,
        "hard_limits": ["VMEM ~16MB working set", "grid runs SEQUENTIALLY (lexicographic)"],
        "knobs": ["BlockSpec tiling over grid", "dimension_semantics parallel/arbitrary (megacore)",
                  "keep working set in VMEM", "matmul-shaped to MXU"],
        "anti_patterns": ["assuming parallel grid", "HBM round-trips in inner loop"],
        "compile": "Pallas -> Mosaic (jax) / PyTorch-XLA make_kernel_from_pallas",
        "validate_no_hw": "Pallas interpret=True on CPU (+ detect_races=True)",
        "perf_no_hw": "Timeloop/MAESTRO/SCALE-Sim analytical; XLA cost model",
        "notes": "Functional correctness off-HW is real; perf ranking needs Cloud TPU or analytical model.",
    },
    "cerebras/dataflow": {
        "engine": "900k PEs, wavelet dataflow, 48KB SRAM/PE",
        "lane_width": 0,
        "hard_limits": ["48KB SRAM per PE", "fabric routing by color (24 virtual channels)"],
        "knobs": ["--fabric-dims sized to kernel footprint", "color/route planning", "DSD tensor descriptors"],
        "anti_patterns": ["sizing fabric to full 900k wafer", "preemptive task assumptions"],
        "compile": "cslc --arch=wse3 --fabric-dims=...",
        "validate_no_hw": "fabric simulator (CYCLE-ACCURATE, x86, free SDK) -- correctness AND perf",
        "perf_no_hw": "same cycle-accurate fabric sim (~5% of real CS-3)",
        "notes": "Best no-HW story: trustworthy perf without a wafer.",
    },
    "qualcomm/systolic": {
        "engine": "HVX 1024-bit vectors + HMX matrix, 4-wide VLIW DSP",
        "lane_width": 0,
        "hard_limits": ["int8/int16/fp16 (HTP; no fp32)", "L2 as HVX first cache level"],
        "knobs": ["HVX intrinsics / hexagon-mlir(Triton)", "HMX matrix tiles", "VTCM scratch"],
        "anti_patterns": ["fp32 on HTP", "ignoring 128-byte alignment"],
        "compile": "Hexagon SDK / upstream LLVM (clang -target hexagon -mhvx)",
        "validate_no_hw": "hexagon-sim ISS (x86); QNN x86 HTP emulator",
        "perf_no_hw": "hexagon-sim cycle-approx PMU stats",
        "notes": "SDK is license-gated; first-class LLVM backend.",
    },
    "huawei/systolic": {
        "engine": "DaVinci Cube (16x16x16) + Vector + MTE",
        "lane_width": 0,
        "hard_limits": ["Cube/Vector cores exchange via L2/HBM (910B)", "32-byte alignment"],
        "knobs": ["Ascend C TPipe/TQue/TBuf double-buffer", "CopyIn->Compute->CopyOut", "Cube-shaped matmul"],
        "anti_patterns": ["thread-centric thinking (it's pipeline/queue-centric)", "ignoring pipe choreography"],
        "compile": "CANN ccec (g++ for CPU-twin under __CCE_KT_TEST__)",
        "validate_no_hw": "CPU-twin ICPU_RUN_KF (functional, x86)",
        "perf_no_hw": "CAModel ISS (no NPU, ~1000x slow) / analytical",
        "notes": "Direct LLM gen lands <5% correct; needs heavy exemplar scaffolding.",
    },
    "aws/systolic": {
        "engine": "128x128 systolic Tensor Engine + SBUF/PSUM",
        "lane_width": 0,
        "hard_limits": ["SBUF 28MB (128 partitions x 224KB)", "PSUM 2MB banked accumulator"],
        "knobs": ["nki.language tile ops", "nki.isa.nc_matmul", "explicit SBUF/PSUM staging"],
        "anti_patterns": ["ignoring partition layout", "PSUM bank conflicts"],
        "compile": "neuronx-cc",
        "validate_no_hw": "nki.simulate_kernel (CPU functional, NumPy I/O)",
        "perf_no_hw": "analytical (128x128 array) / on-instance profiler",
        "notes": "NKI ~ Triton/Pallas analog.",
    },
    "tenstorrent/dataflow": {
        "engine": "Tensix cores (5 RISC-V + FPU/SFPU), 1.5MB L1",
        "lane_width": 0,
        "hard_limits": ["1.5MB L1 per Tensix", "circular-buffer dataflow"],
        "knobs": ["reader/compute/writer kernel split", "circular buffer sizing", "tile-based"],
        "anti_patterns": ["monolithic kernels (must split reader/compute/writer)"],
        "compile": "TT-Metalium / TT-Forge (MLIR)",
        "validate_no_hw": "ttsim full-system sim (executes kernels, bit-exact goal)",
        "perf_no_hw": "ttsim + analytical",
        "notes": "Fully open-source stack; clone-installable.",
    },
}


@dataclass
class KnowledgeCard:
    """Everything the generator needs to author an optimal kernel for a target."""
    target: HardwareTarget
    exec_model: str
    engine: str = ""
    lane_width: int = 0
    hard_limits: List[str] = field(default_factory=list)
    knobs: List[str] = field(default_factory=list)
    anti_patterns: List[str] = field(default_factory=list)
    compile_how: str = ""
    validate_no_hw: str = ""
    perf_no_hw: str = ""
    reference_kernels: List[Dict[str, Any]] = field(default_factory=list)  # from corpus
    notes: str = ""
    source: str = "curated-kb"

    def brief(self) -> str:
        L = [f"# Knowledge: {self.target.name}  [{self.exec_model}]  engine={self.engine}"]
        L.append(f"peak={self.target.best_dense_tflops():.0f} TFLOPS, bw={self.target.peak_bandwidth_gb_s:.0f} GB/s, "
                 f"lane_width={self.lane_width}")
        if self.hard_limits:
            L.append("HARD LIMITS (must respect): " + "; ".join(self.hard_limits))
        if self.knobs:
            L.append("KNOBS (impact order): " + "; ".join(self.knobs[:6]))
        if self.anti_patterns:
            L.append("ANTI-PATTERNS: " + "; ".join(self.anti_patterns[:4]))
        L.append(f"COMPILE: {self.compile_how}")
        L.append(f"VALIDATE w/o HW: {self.validate_no_hw}")
        L.append(f"PERF w/o HW: {self.perf_no_hw}")
        if self.reference_kernels:
            L.append("REFERENCES: " + "; ".join(f"{r.get('source')}({r.get('platform')})"
                                                 for r in self.reference_kernels[:4]))
        if self.notes:
            L.append("NOTE: " + self.notes)
        return "\n".join(L)


def research_target(target: HardwareTarget, kernel_type: Optional[str] = None,
                    use_corpus: bool = True, live: bool = False) -> KnowledgeCard:
    """Assemble a KnowledgeCard for a target (and optionally a specific kernel type)."""
    key = f"{target.vendor.value}/{target.exec_model.value}"
    pb = _PLAYBOOK.get(key, {})
    card = KnowledgeCard(
        target=target, exec_model=key,
        engine=pb.get("engine", ""), lane_width=pb.get("lane_width", target.lane_width),
        hard_limits=list(pb.get("hard_limits", [])), knobs=list(pb.get("knobs", [])),
        anti_patterns=list(pb.get("anti_patterns", [])), compile_how=pb.get("compile", target.runtime_compile or ""),
        validate_no_hw=pb.get("validate_no_hw", ""), perf_no_hw=pb.get("perf_no_hw", ""),
        notes=pb.get("notes", target.notes),
    )
    if use_corpus and kernel_type:
        try:
            from . import corpus
            ref = corpus.lookup(kernel_type)
            if ref:
                # keep references relevant to this vendor/platform
                vend = target.vendor.value
                impls = ref.get("reference_impls", [])
                card.reference_kernels = [r for r in impls if r.get("platform", "").lower() in
                                          (vend, "portable", "cpu" if target.exec_model == ExecModel.SIMD else vend)] or impls[:3]
                card.source = "curated-kb + corpus"
        except Exception:
            pass
    if live:
        _augment_live(card, kernel_type)
    return card


def _augment_live(card: KnowledgeCard, kernel_type: Optional[str]) -> None:
    """Best-effort LIVE web research to fill gaps for an unfamiliar target.
    Uses WebSearch if reachable (no-op in environments without it)."""
    try:
        # ToolSearch-loaded WebSearch is only available to the agent loop, not as an
        # importable function; so live research is wired through an injectable hook.
        hook = _LIVE_HOOK
        if hook is None:
            return
        q = f"{card.target.name} {kernel_type or ''} kernel optimization ISA matrix engine peak TFLOPS"
        info = hook(q)
        if info:
            card.notes += f"  [live: {info[:300]}]"
            card.source += " + live-web"
    except Exception:
        pass


# Injectable live-research hook: the orchestrator can set this to a function that
# performs a real web search (e.g. wrapping WebSearch). Keeps this module importable
# in headless contexts while enabling true autonomous hardware research when wired.
_LIVE_HOOK: Optional[Callable[[str], str]] = None


def set_live_research_hook(fn: Callable[[str], str]) -> None:
    global _LIVE_HOOK
    _LIVE_HOOK = fn


def _main() -> None:
    from .targets import detect_local_targets
    print("=" * 70)
    print("crosskernel.research -- hardware/ISA knowledge cards")
    print("=" * 70)
    for t in detect_local_targets():
        print("\n" + research_target(t, kernel_type="matmul").brief())
    print("\n--- a target we do NOT own (researched from KB) ---")
    print(research_target(get_target("mi300x"), kernel_type="matmul").brief())


if __name__ == "__main__":
    _main()
