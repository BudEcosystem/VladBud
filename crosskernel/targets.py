"""
crosskernel.targets -- vendor-neutral hardware target model + spec database.

This generalizes AutoKernel's single NVIDIA-only `GPUSpec` / `_KNOWN_GPUS` dict
(hard-coded in bench.py) into:

  * `HardwareTarget`  -- a uniform description of any compute target: its vendor,
    execution model, the language you write kernels in, its peak throughput per
    dtype, memory system, and -- crucially -- HOW you validate and HOW you estimate
    performance on it WITHOUT necessarily owning it.
  * `TARGETS`         -- a data-driven registry (not code) covering NVIDIA / AMD /
    Intel GPUs, x86 + ARM CPUs, and named accelerators (TPU, Hexagon, Ascend,
    Cerebras, Trainium, ...). Adding hardware = adding a row, not editing detection
    logic. (AutoKernel's gap: a brand-new card like GB10 is simply absent, so its
    roofline silently falls back to a wrong clock-rate heuristic.)
  * `detect_local_targets()` -- what is physically present on THIS host, and what
    is therefore *runnable* vs *only analyzable*.

Pure-Python and torch-optional: importing this module never requires a GPU.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

class Vendor(str, Enum):
    NVIDIA = "nvidia"
    AMD = "amd"
    INTEL = "intel"
    ARM = "arm"
    X86 = "x86"          # generic x86 CPU (Intel/AMD host)
    APPLE = "apple"
    GOOGLE = "google"
    QUALCOMM = "qualcomm"
    HUAWEI = "huawei"
    CEREBRAS = "cerebras"
    AWS = "aws"
    GRAPHCORE = "graphcore"
    TENSTORRENT = "tenstorrent"
    GROQ = "groq"


class ExecModel(str, Enum):
    """The parallel-execution paradigm. Determines which optimization playbook and
    which performance model apply."""
    SIMT = "simt"            # GPU warps/wavefronts/sub-groups (NVIDIA/AMD/Intel)
    SIMD = "simd"            # CPU vector lanes (AVX/NEON/SVE/RVV)
    SYSTOLIC = "systolic"    # matrix array + VLIW vector (TPU, Ascend, Trainium, Hexagon HMX)
    DATAFLOW = "dataflow"    # spatial fabric of PEs (Cerebras, Groq, Graphcore, Tenstorrent)


class ValidationMethod(str, Enum):
    """How a kernel's CORRECTNESS can be checked for this target."""
    RUN_NATIVE = "run_native"          # execute on the real device (present locally)
    INTERPRET = "interpret"            # functional interpreter on CPU (Triton interp, Pallas interpret)
    FUNCTIONAL_SIM = "functional_sim"  # functional simulator, no HW (NKI sim, ttsim, IPUModel, Ascend CPU-twin)
    CROSS_COMPILE = "cross_compile"    # compiles for the arch but cannot execute here
    REVIEW_ONLY = "review_only"        # only static review / LLM judge available (closed stacks)


class PerfMethod(str, Enum):
    """The strongest HARDWARE-FREE performance signal available for this target.
    (Real on-device timing is always best when the device is present.)"""
    CYCLE_SIM = "cycle_sim"            # cycle-accurate sim w/o HW (Cerebras fabric sim, SCALE-Sim, Accel-Sim)
    STATIC_MACHINE = "static_machine"  # static machine-code analysis (llvm-mca / uiCA / OSACA) -- CPUs
    ANALYTICAL = "analytical"          # analytical cost model from a mapping (Timeloop/MAESTRO, roofline)
    STATIC_PROXY = "static_proxy"      # compile-only proxies (ptxas -v regs/smem/spills, IR inspection)
    LEARNED = "learned"                # learned cost model (needs calibration data)
    REVIEW_ONLY = "review_only"        # only qualitative LLM/static review


# ---------------------------------------------------------------------------
# HardwareTarget
# ---------------------------------------------------------------------------

@dataclass
class HardwareTarget:
    """Uniform description of a compute target.

    `peak_tflops` is keyed by dtype string ("fp16","bf16","fp32","fp8","int8","fp4")
    and holds DENSE tensor/matrix-engine throughput in TFLOP/s (TOPS for int). For
    CPUs the relevant entry is the vector-FMA fp32/bf16 number.
    """
    key: str                                   # registry key, e.g. "gb10"
    name: str                                  # human / torch device name fragment
    vendor: Vendor
    exec_model: ExecModel

    # how you author + build kernels for it (most-preferred first)
    languages: Tuple[str, ...] = ()            # e.g. ("triton","cuda-c++") / ("cpp-simd",) / ("pallas",)
    device_string: Optional[str] = None        # torch device: "cuda"/"xpu"/"cpu"/None(not in torch)
    runtime_compile: Optional[str] = None       # how to JIT-build from Python: "nvrtc/load_inline", "hiprtc/load_inline(auto-hipify)", "icpx/load_inline(sycl)", "cpp_extension(host)", ...

    # performance model inputs (roofline)
    peak_tflops: Dict[str, float] = field(default_factory=dict)
    peak_bandwidth_gb_s: float = 0.0           # off-chip (HBM/LPDDR/DDR) bandwidth
    on_chip_kb: float = 0.0                    # shared mem / LDS / SLM / SRAM per compute unit (KB)
    compute_units: int = 0                     # SMs / CUs / Xe-cores / cores / PEs
    lane_width: int = 0                        # warp(32)/wavefront(64)/sub-group(16)/SIMD lanes
    memory_gb: float = 0.0

    # identity hooks used by detection
    arch: str = ""                             # "sm_121"/"gfx942"/"pvc"/"armv9-a+sve2"/...
    name_match: Tuple[str, ...] = ()           # substrings to match against device name
    arch_match: Tuple[str, ...] = ()           # substrings to match against gcnArchName/etc.

    # hardware-free workflow
    validation: Tuple[ValidationMethod, ...] = ()
    perf_method: PerfMethod = PerfMethod.REVIEW_ONLY
    simulator: Optional[str] = None            # name of an off-HW simulator if one exists
    notes: str = ""

    # filled by detection
    present_locally: bool = False
    detected_name: str = ""

    # -- derived helpers -------------------------------------------------
    def best_dense_tflops(self) -> float:
        """Headline dense throughput (prefers fp16/bf16; falls back to fp32)."""
        for dt in ("fp16", "bf16", "tf32", "fp32"):
            if dt in self.peak_tflops:
                return self.peak_tflops[dt]
        return max(self.peak_tflops.values(), default=0.0)

    def ridge_point(self, dtype: str = "fp16") -> float:
        """Arithmetic intensity (FLOP/byte) where the roofline knee sits."""
        peak = self.peak_tflops.get(dtype, self.best_dense_tflops())
        if self.peak_bandwidth_gb_s <= 0:
            return 0.0
        return (peak * 1e12) / (self.peak_bandwidth_gb_s * 1e9)

    def can_run_here(self) -> bool:
        return self.present_locally

    def short(self) -> str:
        tf = self.best_dense_tflops()
        return (f"{self.name} [{self.vendor.value}/{self.exec_model.value}] "
                f"{tf:.0f} TFLOPS, {self.peak_bandwidth_gb_s:.0f} GB/s, "
                f"lang={'/'.join(self.languages) or '-'}, "
                f"{'LOCAL' if self.present_locally else 'remote/analyze-only'}")


# ---------------------------------------------------------------------------
# Spec database  (data, not code -- this is the extension point)
# ---------------------------------------------------------------------------
# Numbers are dense peaks from vendor datasheets/specs (June 2026). Where a value
# is an estimate it is flagged in `notes`. Sparsity-doubled marketing numbers are
# intentionally NOT used.

def _t(**kw) -> HardwareTarget:
    return HardwareTarget(**kw)


TARGETS: Dict[str, HardwareTarget] = {

    # ===================== NVIDIA GPUs (SIMT) =========================
    "gb10": _t(
        key="gb10", name="NVIDIA GB10", vendor=Vendor.NVIDIA, exec_model=ExecModel.SIMT,
        languages=("triton", "cuda-c++"), device_string="cuda",
        runtime_compile="nvrtc/load_inline",
        peak_tflops={"fp4": 500.0, "fp8": 250.0, "bf16": 125.0, "fp16": 125.0,
                     "tf32": 62.0, "fp32": 31.0},
        peak_bandwidth_gb_s=273.0, on_chip_kb=228.0, compute_units=48, lane_width=32,
        memory_gb=128.0, arch="sm_121", name_match=("GB10",), arch_match=("sm_121", "12.1"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_PROXY,
        notes="Grace-Blackwell superchip (DGX Spark). Unified 128GB LPDDR5X @273GB/s. "
              "FP16 dense tensor ~125 TFLOPS derived from 1 PFLOP FP4(sparse). "
              "NOT in AutoKernel's _KNOWN_GPUS -> roofline would mis-fall-back to clock heuristic.",
    ),
    "h100_sxm": _t(
        key="h100_sxm", name="NVIDIA H100 SXM", vendor=Vendor.NVIDIA, exec_model=ExecModel.SIMT,
        languages=("triton", "cuda-c++"), device_string="cuda", runtime_compile="nvrtc/load_inline",
        peak_tflops={"fp8": 1979.0, "fp16": 989.5, "bf16": 989.5, "tf32": 494.7, "fp32": 67.0},
        peak_bandwidth_gb_s=3352.0, on_chip_kb=228.0, compute_units=132, lane_width=32,
        memory_gb=80.0, arch="sm_90", name_match=("H100 SXM", "H100"), arch_match=("sm_90", "9.0"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_PROXY,
        notes="Hopper. TMA + WGMMA.",
    ),
    "a100_sxm": _t(
        key="a100_sxm", name="NVIDIA A100-SXM", vendor=Vendor.NVIDIA, exec_model=ExecModel.SIMT,
        languages=("triton", "cuda-c++"), device_string="cuda", runtime_compile="nvrtc/load_inline",
        peak_tflops={"fp16": 312.0, "bf16": 312.0, "tf32": 156.0, "fp32": 19.5},
        peak_bandwidth_gb_s=2039.0, on_chip_kb=164.0, compute_units=108, lane_width=32,
        memory_gb=80.0, arch="sm_80", name_match=("A100",), arch_match=("sm_80", "8.0"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_PROXY,
        notes="Ampere. cp.async, TF32.",
    ),
    "rtx4090": _t(
        key="rtx4090", name="NVIDIA RTX 4090", vendor=Vendor.NVIDIA, exec_model=ExecModel.SIMT,
        languages=("triton", "cuda-c++"), device_string="cuda", runtime_compile="nvrtc/load_inline",
        peak_tflops={"fp8": 660.0, "fp16": 330.0, "bf16": 330.0, "tf32": 82.6, "fp32": 82.6},
        peak_bandwidth_gb_s=1008.0, on_chip_kb=100.0, compute_units=128, lane_width=32,
        memory_gb=24.0, arch="sm_89", name_match=("4090",), arch_match=("sm_89", "8.9"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_PROXY,
        notes="Ada Lovelace. FP8 tensor cores, consumer bandwidth.",
    ),

    # ===================== AMD GPUs (SIMT, wavefront=64) ==============
    "mi300x": _t(
        key="mi300x", name="AMD Instinct MI300X", vendor=Vendor.AMD, exec_model=ExecModel.SIMT,
        languages=("triton", "hip-c++"), device_string="cuda",  # ROCm reuses the "cuda" string
        runtime_compile="hiprtc/load_inline(auto-hipify)",
        peak_tflops={"fp8": 2615.0, "fp16": 1307.0, "bf16": 1307.0, "tf32": 653.0, "fp32": 163.0},
        peak_bandwidth_gb_s=5300.0, on_chip_kb=64.0, compute_units=304, lane_width=64,
        memory_gb=192.0, arch="gfx942", name_match=("MI300X",), arch_match=("gfx942",),
        validation=(ValidationMethod.RUN_NATIVE, ValidationMethod.INTERPRET),
        perf_method=PerfMethod.STATIC_PROXY,
        notes="CDNA3. MFMA matrix cores, 64KB LDS/CU, FP8=fnuz. torch.version.hip!=None. "
              "load_inline(cuda_sources=...) auto-hipifies -> AutoKernel CUDA path ports for free.",
    ),
    "mi350x": _t(
        key="mi350x", name="AMD Instinct MI350X", vendor=Vendor.AMD, exec_model=ExecModel.SIMT,
        languages=("triton", "hip-c++"), device_string="cuda",
        runtime_compile="hiprtc/load_inline(auto-hipify)",
        peak_tflops={"fp4": 9230.0, "fp8": 4610.0, "fp16": 2310.0, "bf16": 2310.0, "fp32": 144.0},
        peak_bandwidth_gb_s=8000.0, on_chip_kb=64.0, compute_units=256, lane_width=64,
        memory_gb=288.0, arch="gfx950", name_match=("MI350X", "MI355X"), arch_match=("gfx950",),
        validation=(ValidationMethod.RUN_NATIVE, ValidationMethod.INTERPRET),
        perf_method=PerfMethod.STATIC_PROXY,
        notes="CDNA4. Block-scaled MFMA (MXFP4/6/8), FP8=OCP. Dense FP4 ~9.2 PFLOPS (NOT sparse 18).",
    ),

    # ===================== Intel GPU (SIMT, sub-group) ===============
    "intel_max1550": _t(
        key="intel_max1550", name="Intel Data Center GPU Max 1550", vendor=Vendor.INTEL,
        exec_model=ExecModel.SIMT, languages=("triton", "sycl"), device_string="xpu",
        runtime_compile="icpx/load_inline(sycl_sources)",
        peak_tflops={"bf16": 839.0, "fp16": 839.0, "tf32": 419.0, "fp32": 52.0, "int8": 1678.0},
        peak_bandwidth_gb_s=3277.0, on_chip_kb=128.0, compute_units=128, lane_width=16,
        memory_gb=128.0, arch="pvc", name_match=("Max 1550", "Data Center GPU Max"),
        arch_match=("pvc", "xe-hpc"),
        validation=(ValidationMethod.RUN_NATIVE, ValidationMethod.INTERPRET),
        perf_method=PerfMethod.STATIC_PROXY,
        notes="Ponte Vecchio, Xe-HPC. XMX/DPAS matrix engines. torch.xpu, no SMEM analog (regs). "
              "get_device_capability() returns a dict, not (major,minor).",
    ),

    # ===================== CPUs (SIMD -- the universal local target) ==
    "cpu_arm_sve2": _t(
        key="cpu_arm_sve2", name="ARM Neoverse/Grace (SVE2)", vendor=Vendor.ARM,
        exec_model=ExecModel.SIMD, languages=("cpp-simd", "triton-cpu"), device_string="cpu",
        runtime_compile="cpp_extension(host) g++/clang -O3 -march=native",
        peak_tflops={"fp32": 0.0, "bf16": 0.0},  # filled per-host by detect (cores*freq*lanes)
        peak_bandwidth_gb_s=0.0, on_chip_kb=0.0, compute_units=0, lane_width=0,
        arch="armv9-a+sve2", name_match=("Neoverse", "Cortex", "Grace", "Ampere", "Graviton"),
        arch_match=("aarch64", "arm"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_MACHINE,
        simulator="llvm-mca / OSACA (AArch64)",
        notes="Universal fallback target -- present on every host. SVE2/NEON + BF16 + I8MM. "
              "Hardware-free perf via OSACA (supports AArch64) + compiler vec reports.",
    ),
    "cpu_x86_avx512": _t(
        key="cpu_x86_avx512", name="x86 CPU (AVX-512/AMX)", vendor=Vendor.X86,
        exec_model=ExecModel.SIMD, languages=("cpp-simd", "triton-cpu"), device_string="cpu",
        runtime_compile="cpp_extension(host) g++/clang -O3 -march=native",
        peak_tflops={"fp32": 0.0, "bf16": 0.0},
        peak_bandwidth_gb_s=0.0, on_chip_kb=0.0, compute_units=0, lane_width=0,
        arch="x86-64-v4", name_match=("Xeon", "Core", "EPYC", "Ryzen"),
        arch_match=("x86_64", "amd64"),
        validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_MACHINE,
        simulator="llvm-mca / uiCA / OSACA (x86)",
        notes="Universal fallback target. AVX-512 (+VNNI/BF16) or AMX tile matmul. "
              "Hardware-free perf via llvm-mca/uiCA + compiler vec reports.",
    ),

    # ===================== Named accelerators (analyze-only here) =====
    # These have no torch device on a typical host; we reason about them via their
    # kernel DSL + (often) an off-hardware simulator. See `simulator`/`validation`.
    "tpu_v6e": _t(
        key="tpu_v6e", name="Google TPU v6e (Trillium)", vendor=Vendor.GOOGLE,
        exec_model=ExecModel.SYSTOLIC, languages=("pallas", "jax"), device_string=None,
        runtime_compile="jax/Mosaic (neuronx-cc analog)",
        peak_tflops={"bf16": 918.0, "int8": 1836.0}, peak_bandwidth_gb_s=1640.0,
        on_chip_kb=16384.0, compute_units=2, lane_width=0, memory_gb=32.0, arch="tpuv6e",
        validation=(ValidationMethod.INTERPRET, ValidationMethod.FUNCTIONAL_SIM),
        perf_method=PerfMethod.ANALYTICAL, simulator="Pallas interpret=True (functional + race detector)",
        notes="256x256 MXU systolic + VPU. Pallas interpret mode validates correctness on CPU "
              "(detect_races=True). No off-HW cycle model -> rank via Timeloop/MAESTRO analytical.",
    ),
    "trainium2": _t(
        key="trainium2", name="AWS Trainium2 (NeuronCore-v3)", vendor=Vendor.AWS,
        exec_model=ExecModel.SYSTOLIC, languages=("nki",), device_string=None,
        runtime_compile="neuronx-cc",
        peak_tflops={"bf16": 667.0, "fp8": 1299.0}, peak_bandwidth_gb_s=2900.0,
        on_chip_kb=28672.0, compute_units=1, lane_width=0, arch="trn2",
        validation=(ValidationMethod.FUNCTIONAL_SIM,), perf_method=PerfMethod.ANALYTICAL,
        simulator="nki.simulate_kernel (CPU functional, NumPy I/O)",
        notes="128x128 systolic Tensor Engine + SBUF/PSUM. NKI ~ Triton/Pallas analog.",
    ),
    "hexagon_v79": _t(
        key="hexagon_v79", name="Qualcomm Hexagon (HVX+HMX)", vendor=Vendor.QUALCOMM,
        exec_model=ExecModel.SYSTOLIC, languages=("hvx-intrinsics", "triton(hexagon-mlir)"),
        device_string=None, runtime_compile="Hexagon SDK / upstream LLVM (clang -target hexagon)",
        peak_tflops={"int8": 0.0}, peak_bandwidth_gb_s=0.0, on_chip_kb=0.0, arch="hexagon-v79",
        validation=(ValidationMethod.FUNCTIONAL_SIM,), perf_method=PerfMethod.CYCLE_SIM,
        simulator="hexagon-sim (cycle-approx ISS, x86 host) + QNN x86 HTP emulator",
        notes="4-wide VLIW DSP, HVX 1024-bit vectors + HMX matrix. First-class LLVM backend. "
              "hexagon-sim gives cycle-approx PMU stats with no device (SDK is license-gated).",
    ),
    "ascend_910b": _t(
        key="ascend_910b", name="Huawei Ascend 910B (DaVinci)", vendor=Vendor.HUAWEI,
        exec_model=ExecModel.SYSTOLIC, languages=("ascend-c",), device_string=None,
        runtime_compile="CANN ccec (g++ for CPU-twin)",
        peak_tflops={"fp16": 320.0}, peak_bandwidth_gb_s=1600.0, on_chip_kb=0.0, arch="davinci",
        validation=(ValidationMethod.FUNCTIONAL_SIM,), perf_method=PerfMethod.CYCLE_SIM,
        simulator="CPU-twin (ICPU_RUN_KF, g++) functional + CAModel ISS (no NPU, ~1000x slow)",
        notes="Cube (16x16x16) + Vector + MTE. Ascend C is pipeline/queue-centric (TPipe/TQue). "
              "Functional validation on x86 via __CCE_KT_TEST__; perf needs slow CAModel or HW.",
    ),
    "cerebras_wse3": _t(
        key="cerebras_wse3", name="Cerebras WSE-3", vendor=Vendor.CEREBRAS,
        exec_model=ExecModel.DATAFLOW, languages=("csl",), device_string=None,
        runtime_compile="cslc (--arch=wse3 --fabric-dims=...)",
        peak_tflops={"fp16": 125000.0}, peak_bandwidth_gb_s=21000000.0, on_chip_kb=48.0,
        compute_units=900000, arch="wse3",
        validation=(ValidationMethod.FUNCTIONAL_SIM, ValidationMethod.RUN_NATIVE),
        perf_method=PerfMethod.CYCLE_SIM,
        simulator="Cerebras fabric simulator (CYCLE-ACCURATE, x86, free SDK) ~5% of real CS-3",
        notes="900k PEs, 48KB SRAM/PE, wavelet dataflow. Best no-HW story: cycle-accurate sim "
              "gives BOTH correctness and trustworthy perf without a wafer.",
    ),
    "tenstorrent_bh": _t(
        key="tenstorrent_bh", name="Tenstorrent Blackhole", vendor=Vendor.TENSTORRENT,
        exec_model=ExecModel.DATAFLOW, languages=("tt-metalium",), device_string=None,
        runtime_compile="TT-Forge (MLIR) / TT-Metalium",
        peak_tflops={"fp8": 774.0, "bf16": 387.0}, peak_bandwidth_gb_s=512.0, on_chip_kb=1536.0,
        arch="blackhole",
        validation=(ValidationMethod.FUNCTIONAL_SIM,), perf_method=PerfMethod.STATIC_PROXY,
        simulator="ttsim (open-source full-system, executes kernels, bit-exact goal)",
        notes="Tensix cores (5 RISC-V + FPU/SFPU). Fully open-source stack. reader/compute/writer "
              "kernels + circular buffers. ttsim runs unmodified kernels on x86/ARM.",
    ),
}


# ---------------------------------------------------------------------------
# CPU peak-FLOPS + capability  (the universal local target gets filled at runtime)
# ---------------------------------------------------------------------------

# fp32 SIMD lanes per FMA pipe, keyed by an ISA token we can detect.
_CPU_FP32_LANES = {
    # x86
    "avx512f": 16, "avx2": 8, "avx": 8, "sse2": 4,
    # arm (NEON 'asimd'; SVE width is queried separately, default 128b => 4 lanes)
    "sve2": 4, "sve": 4, "asimd": 4, "neon": 4,
}


def _read_cpu_flags() -> List[str]:
    """ISA feature flags for this host (Linux /proc/cpuinfo; falls back to empty)."""
    flags: List[str] = []
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith(("flags", "Features")):
                    flags = line.split(":", 1)[1].split()
                    break
    except OSError:
        pass
    return flags


def _cpu_core_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _cpu_max_ghz() -> float:
    # Best-effort: sysfs cpufreq max, else /proc/cpuinfo "cpu MHz", else 2.5 GHz.
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") as f:
            return int(f.read().strip()) / 1e6  # kHz -> GHz
    except OSError:
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "cpu MHz" in line:
                    return float(line.split(":", 1)[1]) / 1e3
    except OSError:
        pass
    return 2.5


def cpu_peak_gflops_fp32(fma_units: int = 2) -> Tuple[float, dict]:
    """Theoretical fp32 peak for THIS CPU + the evidence used.

    peak = cores * freq * fp32_lanes * 2(FMA) * fma_units
    Caveat: fma_units (1 vs 2) is the dominant unknown; default 2 (server class).
    """
    flags = set(_read_cpu_flags())
    lanes = 4
    isa = "scalar"
    for tok, l in _CPU_FP32_LANES.items():
        if tok in flags:
            lanes, isa = l, tok
            break
    cores = _cpu_core_count()
    ghz = _cpu_max_ghz()
    gflops = cores * ghz * 1e9 * lanes * 2 * fma_units / 1e9
    evidence = {
        "cores": cores, "ghz": round(ghz, 2), "isa": isa, "fp32_lanes": lanes,
        "fma_units_assumed": fma_units,
        "has_bf16": ("bf16" in flags or "avx512_bf16" in flags),
        "has_i8mm": ("i8mm" in flags or "svei8mm" in flags or "amx_int8" in flags),
        "matrix_ext": ("amx" if any("amx" in f for f in flags)
                       else "i8mm/sme" if ("i8mm" in flags or "sme" in flags) else "none"),
    }
    return gflops, evidence


# ---------------------------------------------------------------------------
# Detection -- what is physically present on THIS host
# ---------------------------------------------------------------------------

def _match_target(name: str, arch: str) -> Optional[HardwareTarget]:
    """Find the registry entry whose name/arch fragments match a detected device."""
    name_l, arch_l = (name or "").lower(), (arch or "").lower()
    for tgt in TARGETS.values():
        if any(m.lower() in name_l for m in tgt.name_match):
            return tgt
        if arch_l and any(m.lower() in arch_l for m in tgt.arch_match):
            return tgt
    return None


def detect_local_targets() -> List[HardwareTarget]:
    """Return the targets actually present on this host (always includes the CPU).

    Probes torch.cuda (NVIDIA *and* AMD-ROCm, since ROCm reuses the cuda namespace)
    and torch.xpu (Intel). The CPU is always present and is the universal target.
    """
    found: List[HardwareTarget] = []

    # --- GPU via torch (optional import) ---
    try:
        import torch  # noqa
        # NVIDIA or AMD (ROCm) -- both surface through torch.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = getattr(props, "name", "") or ""
            gcn = getattr(props, "gcnArchName", "") or ""
            is_rocm = getattr(getattr(torch, "version", None), "hip", None) is not None
            cc = f"sm_{props.major}{props.minor}" if not is_rocm else gcn
            matched = _match_target(name, gcn or cc)
            if matched is not None:
                tgt = replace(matched, present_locally=True, detected_name=name,
                              memory_gb=round(props.total_memory / 1024**3, 1),
                              compute_units=props.multi_processor_count)
            else:
                # Unknown card: build a provisional target rather than silently mis-modelling.
                vendor = Vendor.AMD if is_rocm else Vendor.NVIDIA
                tgt = HardwareTarget(
                    key="detected_gpu", name=name or "Unknown GPU", vendor=vendor,
                    exec_model=ExecModel.SIMT, languages=("triton", "cuda-c++"),
                    device_string="cuda", runtime_compile="nvrtc/load_inline",
                    compute_units=props.multi_processor_count,
                    memory_gb=round(props.total_memory / 1024**3, 1),
                    lane_width=64 if is_rocm else 32, arch=cc,
                    validation=(ValidationMethod.RUN_NATIVE,), perf_method=PerfMethod.STATIC_PROXY,
                    present_locally=True, detected_name=name,
                    notes="NOT in spec DB -- peak TFLOPS/bandwidth unknown; roofline unreliable. "
                          "Add a TARGETS row to model it correctly.",
                )
            found.append(tgt)
    except Exception:
        pass

    # --- Intel GPU via torch.xpu ---
    try:
        import torch  # noqa
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            p = torch.xpu.get_device_properties(0)
            name = getattr(p, "name", "Intel XPU")
            matched = _match_target(name, "pvc")
            tgt = (replace(matched, present_locally=True, detected_name=name)
                   if matched else TARGETS["intel_max1550"])
            if matched is None:
                tgt = replace(tgt, present_locally=True, detected_name=name)
            found.append(tgt)
    except Exception:
        pass

    # --- CPU (always present) ---
    found.append(_detect_cpu_target())
    return found


def _detect_cpu_target() -> HardwareTarget:
    machine = (os.uname().machine if hasattr(os, "uname") else "").lower()
    base_key = "cpu_arm_sve2" if machine in ("aarch64", "arm64") else "cpu_x86_avx512"
    base = TARGETS[base_key]
    gflops, ev = cpu_peak_gflops_fp32()
    model = "CPU"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith(("model name", "Model name")):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    peak = {"fp32": round(gflops / 1000.0, 2)}
    if ev["has_bf16"]:
        peak["bf16"] = round(gflops / 1000.0 * 2, 2)  # bf16 ~2x fp32 throughput (dot/MMLA) -- ESTIMATE
    # This peak is THEORETICAL, not measured: it assumes `fma_units` (defaulted to 2 -- wrong
    # on client/entry parts -> up to 2x error) and the nominal clock, and the bf16 figure is a
    # 2x-fp32 estimate. Carried in notes so any %-of-peak is read with that uncertainty.
    uncertainty = (f"  PEAK IS THEORETICAL (±~2x: assumed {ev['fma_units_assumed']} FMA units, "
                   f"{ev['fp32_lanes']} fp32 lanes/pipe, nominal {ev['ghz']}GHz; bf16=2x-fp32 est)")
    return replace(
        base, present_locally=True, detected_name=model,
        compute_units=ev["cores"], lane_width=ev["fp32_lanes"], peak_tflops=peak,
        notes=base.notes + f"  [detected: {model}, {ev['cores']} cores @ {ev['ghz']}GHz, "
              f"isa={ev['isa']}, matrix={ev['matrix_ext']}]" + uncertainty,
    )


def get_target(key: str) -> Optional[HardwareTarget]:
    return TARGETS.get(key)


# ---------------------------------------------------------------------------
# Roofline  (vendor-neutral; replaces the NVIDIA-only math in bench.py)
# ---------------------------------------------------------------------------

@dataclass
class Roofline:
    arithmetic_intensity: float
    ridge_point: float
    bottleneck: str               # "compute_bound" | "memory_bound"
    attainable_tflops: float      # roofline ceiling at this AI
    pct_of_peak_if_compute: float
    headroom_note: str


def roofline(target: HardwareTarget, flops: float, bytes_moved: float,
             dtype: str = "fp16", achieved_tflops: Optional[float] = None) -> Roofline:
    """Analytical roofline for any target -- needs only the spec sheet, no hardware."""
    ai = flops / bytes_moved if bytes_moved > 0 else 0.0
    rp = target.ridge_point(dtype)
    peak = target.peak_tflops.get(dtype, target.best_dense_tflops())
    bw = target.peak_bandwidth_gb_s
    # attainable = min(peak_compute, bandwidth * AI)
    attainable = min(peak, (bw * 1e9 * ai) / 1e12) if bw > 0 else peak
    bound = "compute_bound" if ai >= rp else "memory_bound"
    pct = (achieved_tflops / peak * 100.0) if (achieved_tflops and peak > 0) else 0.0
    if pct > 102.0:  # honesty: above spec peak is impossible -> the spec is wrong, don't present it as efficiency
        note_pct = f" [IMPOSSIBLE {pct:.0f}% of peak -> spec for {target.name} is wrong]"
    else:
        note_pct = ""
    if bound == "memory_bound":
        note = (f"memory-bound (AI={ai:.1f} < ridge {rp:.1f}); raise arithmetic intensity "
                f"via fusion/tiling, or accept BW ceiling {attainable:.1f} TFLOPS")
    else:
        note = (f"compute-bound (AI={ai:.1f} >= ridge {rp:.1f}); use matrix engine "
                f"({'/'.join(k for k in target.peak_tflops if k in ('fp16','bf16','fp8','int8'))}) "
                f"toward {peak:.0f} TFLOPS")
    return Roofline(ai, rp, bound, attainable, pct, note + note_pct)


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

def _main() -> None:
    print("=" * 74)
    print("crosskernel.targets -- hardware target model")
    print("=" * 74)
    local = detect_local_targets()
    print("\nLOCAL (runnable on this host):")
    for t in local:
        print("  *", t.short())
        if t.detected_name:
            print("      detected:", t.detected_name)

    print(f"\nSPEC DATABASE ({len(TARGETS)} targets across "
          f"{len(set(t.vendor for t in TARGETS.values()))} vendors):")
    by_model: Dict[str, List[str]] = {}
    for t in TARGETS.values():
        by_model.setdefault(t.exec_model.value, []).append(t.key)
    for m, keys in by_model.items():
        print(f"  [{m}] {', '.join(keys)}")

    # Example: matmul roofline on the local GPU if present, else CPU.
    gpu = next((t for t in local if t.exec_model == ExecModel.SIMT), None)
    tgt = gpu or local[-1]
    M = N = K = 4096
    flops = 2 * M * N * K
    bytes_moved = (M * K + K * N + M * N) * 2
    rl = roofline(tgt, flops, bytes_moved, "fp16")
    print(f"\nExample roofline ({tgt.name}, {M}x{N}x{K} fp16 matmul):")
    print(f"  arithmetic_intensity={rl.arithmetic_intensity:.1f} FLOP/byte, "
          f"ridge={rl.ridge_point:.1f}, {rl.bottleneck}")
    print(f"  {rl.headroom_note}")


if __name__ == "__main__":
    _main()
