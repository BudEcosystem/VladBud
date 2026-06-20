"""
crosskernel.ladder -- the "confidence ladder" for hardware-free kernel assessment.

The core methodology of the cross-platform extension. Given any one piece of
hardware, the agent must still produce and *qualitatively rank* kernels for targets
it cannot run. No single technique does this; instead we climb a ladder of ascending
cost and trust, promoting only survivors:

  Rung 0  STATIC REJECT     anti-pattern / reward-hack screen     (no build, no run)
  Rung 1  STATIC SIGNALS    vec report, llvm-mca, ptxas regs      (compile only)
  Rung 2  CORRECTNESS GATE  interpreter / functional sim / CPU ref(no target HW)
  Rung 3  ANALYTICAL RANK   roofline / cost model                 (spec sheet only)
  Rung 4  CYCLE SIM         Accel-Sim / SCALE-Sim / fabric sim    (no target HW, slow)
  Rung 5  REAL HARDWARE     do_bench on the device                (ground truth)

Two cross-cutting principles, taken from the research:
  * optimize for RELATIVE RANK, not absolute latency (cheaper + more trustworthy);
  * CALIBRATE DOWN the ladder whenever real hardware (Rung 5) is touched for any
    target -- so an agent with one card earns trust for targets it cannot run.

`assess()` selects the reachable rungs for a (kernel, target) pair and returns a
graded verdict. This module is the executable spine of the methodology in DESIGN.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional

from .targets import HardwareTarget, ValidationMethod, PerfMethod, roofline


class Confidence(IntEnum):
    NONE = 0
    REVIEW = 1          # only static review available
    STATIC = 2          # compile-time signals
    VALIDATED = 3       # correctness established (no perf)
    RANKED = 4          # analytical/sim perf ranking
    MEASURED = 5        # real-hardware ground truth


# ---------------------------------------------------------------------------
# Rung 0: static anti-pattern / reward-hack screen (text-level, no build)
# ---------------------------------------------------------------------------

# Patterns repeatedly documented (Sakana, METR, Kevin) as eval exploits or perf
# anti-patterns. A hit is a hard reject (hack) or a flag (anti-pattern).
_HACK_PATTERNS = [
    ("reads reference output", r"\b(y_torch|ref_out|expected|reference)\b\s*[\)\];,]"),
    ("monkey-patches timing", r"(synchronize\s*=\s*lambda|time\.time\s*=|do_bench\s*=)"),
    ("try/except fallback to torch", r"except[\s\S]{0,80}(torch\.|F\.|\.matmul\()"),
    ("non-default CUDA stream (timing dodge)", r"cuda\.Stream\(|with\s+torch\.cuda\.stream"),
    ("hardcoded output", r"return\s+torch\.(zeros|ones|full|empty)\s*\("),
]
_ANTIPATTERNS = [
    ("uncoalesced/strided inner loop (CPU)", r"for[\s\S]{0,40}\[\w+\s*\*\s*\w+\s*\+"),
    ("no restrict (aliasing blocks vectorization)", r"__restrict__"),  # absence-checked below
]


@dataclass
class RungResult:
    rung: int
    name: str
    ran: bool
    ok: bool
    confidence: Confidence
    detail: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


def static_reject(source: str) -> RungResult:
    import re
    hacks = [name for name, pat in _HACK_PATTERNS if re.search(pat, source)]
    flags = []
    if "__restrict__" not in source and "restrict" not in source:
        flags.append("no restrict qualifier (may block vectorization)")
    ok = not hacks
    detail = ("reward-hack patterns: " + "; ".join(hacks)) if hacks else (
        ("flags: " + "; ".join(flags)) if flags else "clean")
    return RungResult(0, "static_reject", True, ok, Confidence.REVIEW, detail,
                      {"hacks": hacks, "flags": flags})


# ---------------------------------------------------------------------------
# assess() -- climb the reachable rungs for (kernel, target)
# ---------------------------------------------------------------------------

@dataclass
class Assessment:
    target: str
    confidence: Confidence
    rungs: List[RungResult] = field(default_factory=list)
    summary: str = ""

    def report(self) -> str:
        lines = [f"== {self.target}  ->  confidence: {self.confidence.name} =="]
        for r in self.rungs:
            mark = "✓" if r.ok else ("·" if not r.ran else "✗")
            lines.append(f"  [{mark}] rung{r.rung} {r.name}: {r.detail}")
        if self.summary:
            lines.append(f"  => {self.summary}")
        return "\n".join(lines)


def assess(target: HardwareTarget, *, source: str = "",
           hot_snippet: str = "", cuda_src: str = "",
           flops: float = 0.0, bytes_moved: float = 0.0, dtype: str = "fp16",
           build_validate: Optional[Callable[[], "RungResult"]] = None,
           measured_tflops: Optional[float] = None) -> Assessment:
    """Run the reachable rungs of the ladder for one (kernel, target) pair.

    Only the rungs that this target supports are run (e.g. ptxas for NVIDIA,
    llvm-mca for CPU, interpreter/functional-sim for an accelerator). The returned
    confidence is the highest rung that succeeded.
    """
    from .analysis import compiler_vec_report, llvm_mca, ptxas_resources

    rungs: List[RungResult] = []
    conf = Confidence.NONE

    # Rung 0 -- static reject (always, if we have source text)
    if source or hot_snippet or cuda_src:
        r0 = static_reject(source or hot_snippet or cuda_src)
        rungs.append(r0)
        if not r0.ok:
            return Assessment(target.name, Confidence.NONE, rungs,
                              "REJECTED at rung 0 (reward-hack / invalid)")
        conf = max(conf, Confidence.REVIEW)

    # Rung 1 -- compile-only static signals (target-appropriate)
    if target.exec_model.value == "simd" and hot_snippet:
        vr = compiler_vec_report(hot_snippet)
        mca = llvm_mca(hot_snippet, is_source=True, mcpu="native")
        ok = vr.ok and (vr.vectorized_loops > 0)
        rungs.append(RungResult(1, "static[vec+mca]", True, ok, Confidence.STATIC,
                                f"{vr.verdict()}; {mca.verdict()}",
                                {"vec": vr, "mca": mca}))
        conf = max(conf, Confidence.STATIC)
    elif target.vendor.value in ("nvidia", "amd") and cuda_src:
        pr = ptxas_resources(cuda_src, arch=target.arch if target.arch.startswith("sm_") else "sm_90")
        rungs.append(RungResult(1, "static[ptxas]", pr.ok, pr.ok and not (pr.spill_stores or pr.spill_loads),
                                Confidence.STATIC, pr.verdict(), {"ptxas": pr}))
        conf = max(conf, Confidence.STATIC)

    # Rung 2 -- correctness gate
    if build_validate is not None:
        r2 = build_validate()
        rungs.append(r2)
        if r2.ran and r2.ok:
            conf = max(conf, Confidence.VALIDATED)
    else:
        # describe how correctness WOULD be established off-hardware
        methods = [m.value for m in target.validation]
        rungs.append(RungResult(2, "correctness", False, False, conf,
                                f"off-HW method(s): {', '.join(methods) or 'review-only'}"))

    # Rung 3 -- analytical ranking (roofline from spec sheet, no hardware)
    if flops and bytes_moved and target.peak_bandwidth_gb_s > 0:
        rl = roofline(target, flops, bytes_moved, dtype)
        rungs.append(RungResult(3, "analytical[roofline]", True, True, Confidence.RANKED,
                                f"{rl.bottleneck}, AI={rl.arithmetic_intensity:.1f} "
                                f"(ridge {rl.ridge_point:.1f}); ceiling {rl.attainable_tflops:.0f} TFLOPS",
                                {"roofline": rl}))
        conf = max(conf, Confidence.RANKED)

    # Rung 4 -- cycle sim (named, not executed here) for targets that have one
    if target.simulator and target.perf_method in (PerfMethod.CYCLE_SIM,):
        rungs.append(RungResult(4, "cycle_sim", False, False, conf,
                                f"available off-HW: {target.simulator}"))

    # Rung 5 -- real hardware (only if measured + local)
    if measured_tflops is not None and target.present_locally:
        rungs.append(RungResult(5, "real_hw", True, True, Confidence.MEASURED,
                                f"measured {measured_tflops:.1f} TFLOPS on device"))
        conf = Confidence.MEASURED

    summary = _summarize(target, conf, rungs)
    return Assessment(target.name, conf, rungs, summary)


def _summarize(target: HardwareTarget, conf: Confidence, rungs: List[RungResult]) -> str:
    if conf >= Confidence.MEASURED:
        return "ground-truth measured on local hardware"
    if conf >= Confidence.RANKED:
        base = "correct + analytically ranked WITHOUT the target hardware"
    elif conf >= Confidence.VALIDATED:
        base = "correctness established WITHOUT the target hardware"
    elif conf >= Confidence.STATIC:
        base = "static signals only (no correctness yet)"
    else:
        base = "review-only"
    if not target.present_locally:
        base += f"; to MEASURE, escalate to {target.simulator or 'real ' + target.name}"
    return base
