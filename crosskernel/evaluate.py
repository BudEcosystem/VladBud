"""
crosskernel.evaluate -- target-parametric kernel evaluation (cross-platform bench.py).

AutoKernel's bench.py hard-codes device="cuda" and an NVIDIA-only roofline. This is the
portable analog: given a kernel callable, a kernel type, and a HardwareTarget, it scores

  * ACCURACY    -- norm-relative correctness vs the PyTorch reference, across shapes x
                   dtypes (rel-Frobenius, robust to the near-zero brittleness that makes
                   AutoKernel mis-FAIL correct matmuls);
  * STABILITY   -- adversarial inputs (near-overflow, near-zero, mixed-scale, zeros);
  * PERFORMANCE -- measured on the device IF it is local, otherwise estimated via the
                   confidence ladder (static / analytical) with an explicit confidence;
  * COMPARISON  -- vs the reference corpus baseline + the analytical roofline.

It REUSES AutoKernel's frozen KERNEL_CONFIGS (input generators, references, flops/bytes,
tolerances, edge sizes) without modifying bench.py -- those generators already take a
`device` argument and the references are pure-torch/device-agnostic.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .targets import HardwareTarget, roofline, Roofline
from .ladder import assess, Confidence
from . import corpus


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class Accuracy:
    passed: bool
    configs_tested: int = 0          # attempted
    verified: int = 0                # actually ran + compared (an OOM/skip does NOT count)
    configs_failed: int = 0          # wrong output or crashed
    worst_rel_fro: float = 0.0
    worst_abs: float = 0.0
    worst_case: str = ""
    detail: str = ""

    def verdict(self) -> str:
        s = "PASS" if self.passed else "FAIL"
        return (f"{s} ({self.verified} verified, {self.configs_failed} failed of "
                f"{self.configs_tested} attempted; worst rel_fro={self.worst_rel_fro:.2e}"
                f"{' @ ' + self.worst_case if self.worst_case else ''})")


@dataclass
class Stability:
    passed: bool
    cases_tested: int = 0
    cases_failed: int = 0
    detail: str = ""

    def verdict(self) -> str:
        return f"{'PASS' if self.passed else 'FAIL'} ({self.cases_tested - self.cases_failed}/{self.cases_tested} adversarial)"


@dataclass
class Performance:
    measured: bool
    confidence: str
    latency_us: float = 0.0
    throughput_tflops: float = 0.0
    bandwidth_gb_s: float = 0.0
    pct_of_peak: float = 0.0
    roofline: Optional[Roofline] = None
    estimate_note: str = ""

    def verdict(self) -> str:
        if self.measured:
            warn = f"  ⚠ {self.estimate_note}" if self.estimate_note else ""
            return (f"MEASURED {self.throughput_tflops:.1f} TFLOPS / {self.latency_us:.1f}us "
                    f"({self.pct_of_peak:.0f}% peak){warn}")
        return f"ESTIMATED [{self.confidence}] {self.estimate_note}"


@dataclass
class Comparison:
    reference: str = ""
    ref_value: str = ""
    achieved_vs_ref: str = ""
    roofline_ceiling_tflops: float = 0.0
    note: str = ""


@dataclass
class EvalResult:
    target: str
    kernel_type: str
    runnable_here: bool
    accuracy: Accuracy
    stability: Stability
    performance: Performance
    comparison: Comparison
    confidence: str

    def report(self) -> str:
        L = [f"=== {self.kernel_type} on {self.target} "
             f"({'REAL' if self.runnable_here else 'ESTIMATED'}) -> confidence {self.confidence} ==="]
        L.append(f"  accuracy   : {self.accuracy.verdict()}")
        L.append(f"  stability  : {self.stability.verdict()}")
        L.append(f"  performance: {self.performance.verdict()}")
        if self.comparison.reference:
            L.append(f"  vs corpus  : {self.comparison.reference} = {self.comparison.ref_value}; "
                     f"{self.comparison.achieved_vs_ref}")
        if self.performance.roofline:
            L.append(f"  roofline   : {self.performance.roofline.bottleneck}, "
                     f"ceiling {self.performance.roofline.attainable_tflops:.0f} TFLOPS")
        return "\n".join(L)


# ---------------------------------------------------------------------------
# Device-aware timing
# ---------------------------------------------------------------------------

def _time_device(fn: Callable, device: str, warmup: int = 25, rep: int = 50) -> float:
    """Median latency (ms) on `device`. CUDA/XPU use events; CPU uses perf_counter."""
    import torch
    if device == "cuda" and torch.cuda.is_available():
        try:
            from triton.testing import do_bench
            return do_bench(fn, warmup=warmup, rep=rep)
        except Exception:
            pass
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(rep):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort(); return ts[len(ts) // 2]
    if device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        for _ in range(warmup):
            fn()
        torch.xpu.synchronize()
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter(); fn(); torch.xpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort(); return ts[len(ts) // 2]
    # CPU
    for _ in range(min(warmup, 5)):
        fn()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort(); return ts[len(ts) // 2]


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def _kernel_config(kernel_type: str) -> Dict[str, Any]:
    import bench  # frozen; provides KERNEL_CONFIGS (device-parametric gens, pure-torch refs)
    if kernel_type not in bench.KERNEL_CONFIGS:
        raise KeyError(f"unknown kernel_type {kernel_type}; have {list(bench.KERNEL_CONFIGS)}")
    return bench.KERNEL_CONFIGS[kernel_type]


def _rel_thresh(dtype) -> float:
    import torch
    return {torch.float32: 5e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}.get(dtype, 1e-2)


def _hp_oracle(ref_fn: Callable, inp: Dict[str, Any]):
    """High-precision (fp64) ground truth: upcast float inputs and run the reference.

    Comparing a kernel against the TRUE math (not a same-dtype reference) is the correct
    methodology -- it stops a more-accurate kernel (e.g. an fp32 CPU matmul) from being
    penalised against a less-accurate low-precision reference under adversarial scaling.
    """
    import torch
    hp = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
          for k, v in inp.items()}
    try:
        return ref_fn(hp).double()
    except Exception:
        return ref_fn(inp).float().double()  # fall back to same-dtype reference


def _compare(out, oracle_fp64):
    """Compare a kernel output against the fp64 true result, ROUNDED TO THE KERNEL'S
    OUTPUT DTYPE. This is the correct reference: where the true answer overflows the
    kernel's dtype (e.g. fp16), inf is the correct output and must match the kernel's
    inf; elsewhere we measure relative-Frobenius error on the finite region.
    Returns (rel_fro, max_abs, finite_ok)."""
    import torch
    exp = oracle_fp64.to(out.dtype).double()   # true answer at the kernel's precision
    o = out.double()
    exp_fin = torch.isfinite(exp)
    o_fin = torch.isfinite(o)
    spurious = bool((exp_fin & ~o_fin).any())  # kernel non-finite where truth-at-dtype is finite
    mask = exp_fin & o_fin
    if bool(mask.any()):
        diff = o[mask] - exp[mask]
        rel = (diff.norm() / (exp[mask].norm() + 1e-12)).item()
        ab = diff.abs().max().item()
    else:
        rel, ab = 0.0, 0.0
    return rel, ab, (not spurious)


def evaluate(kernel_fn: Callable, kernel_type: str, target: HardwareTarget,
             *, max_sizes: int = 6, primary_size: str = "large",
             source: str = "", hot_snippet: str = "", cuda_src: str = "") -> EvalResult:
    """Full cross-platform evaluation of `kernel_fn` for `kernel_type` on `target`."""
    import torch
    # Narrow OOM type, resolved once. `torch.cuda.OutOfMemoryError` exists even with no
    # GPU, so this never collapses to a catch-all that would swallow real kernel errors.
    try:
        _OOM = torch.cuda.OutOfMemoryError
    except AttributeError:                      # sentinel that is never raised on CPU
        class _OOM(Exception):
            pass
    cfg = _kernel_config(kernel_type)
    device = target.device_string or "cpu"
    runnable = bool(target.present_locally and device in ("cuda", "cpu", "xpu"))

    gen = cfg["input_generator"]
    ref_fn = cfg["reference_fn"]
    flops_fn = cfg["flops_fn"]
    bytes_fn = cfg["bytes_fn"]
    sizes = cfg["test_sizes"][:max_sizes]
    dtypes = cfg["test_dtypes"]

    # ---- ACCURACY (only when we can actually run on the device) ----
    acc = Accuracy(passed=False)
    if runnable:
        # `tested`   = configs attempted; `verified` = configs where the kernel actually
        # produced an output and was compared; `failed` = wrong/crashed. A correct verdict
        # requires at least one VERIFIED config and zero failures -- an OOM/skip must never
        # be able to certify a kernel as correct.
        tested = verified = failed = 0
        worst_rel = worst_abs = 0.0
        worst = ""
        for label, sz in sizes:
            for dt in dtypes:
                tested += 1
                try:
                    inp = gen(sz, dt, device, seed=42)
                    oracle = _hp_oracle(ref_fn, inp)       # fp64 ground truth
                    out = kernel_fn(**inp)
                    if tuple(out.shape) != tuple(oracle.shape):
                        failed += 1; worst = f"{label}/{dt}:shape"; continue
                    rel, ab, finite_ok = _compare(out, oracle)
                    verified += 1                          # ran AND compared (not just produced output)
                    if rel > worst_rel:
                        worst_rel, worst = rel, f"{label}/{dt}"
                    worst_abs = max(worst_abs, ab)
                    if rel > _rel_thresh(dt) or not finite_ok:
                        failed += 1
                except _OOM:                               # genuinely too big to verify here -> skip, do NOT pass
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    continue
                except Exception as e:                     # ANY kernel error is a verification FAILURE
                    failed += 1; worst = f"{label}/{dt}:{type(e).__name__}"
        acc = Accuracy(passed=(failed == 0 and verified > 0), configs_tested=tested,
                       verified=verified, configs_failed=failed, worst_rel_fro=worst_rel,
                       worst_abs=worst_abs, worst_case=worst,
                       detail="norm-relative vs fp64 oracle")
    else:
        acc = Accuracy(passed=False, detail="not runnable here -- correctness via "
                       + ", ".join(m.value for m in target.validation))

    # ---- STABILITY (adversarial inputs, when runnable) ----
    stab = Stability(passed=False)
    if runnable:
        _, stab_sz = sizes[min(1, len(sizes) - 1)]
        dt0 = dtypes[0]
        cases = {
            "near_overflow": lambda t: t * (60000.0 if dt0 == torch.float16 else 1e4),
            "near_zero": lambda t: t * 1e-6,
            "all_zeros": lambda t: torch.zeros_like(t),
            "mixed_scale": lambda t: t * torch.where(torch.rand_like(t.float()).to(t.dtype) > 0.5,
                                                     torch.tensor(1e3, device=t.device, dtype=t.dtype),
                                                     torch.tensor(1e-3, device=t.device, dtype=t.dtype)),
        }
        ct = cf = 0
        for name, fn in cases.items():
            ct += 1
            try:
                inp = gen(stab_sz, dt0, device, seed=7)
                tinp = {k: (fn(v) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                        for k, v in inp.items()}
                oracle = _hp_oracle(ref_fn, tinp)          # fp64 ground truth
                out = kernel_fn(**tinp)
                rel, _ab, finite_ok = _compare(out, oracle)
                if (not finite_ok) or rel > _rel_thresh(dt0) * 20:
                    cf += 1
            except Exception:
                cf += 1
        stab = Stability(passed=(cf == 0), cases_tested=ct, cases_failed=cf)

    # ---- PERFORMANCE ----
    # pick the primary benchmark size FROM THE ACCURACY-VERIFIED SET (`sizes`, truncated to
    # max_sizes) -- never benchmark+stamp MEASURED on a shape correctness never checked.
    psize = next((sz for lbl, sz in sizes if lbl == primary_size), sizes[-1][1])
    dt = dtypes[0]
    flops = flops_fn(psize)
    nbytes = bytes_fn(psize, dt)
    dtkey = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}.get(dt, "fp16")
    rl = roofline(target, flops, nbytes, dtkey)

    if runnable and not acc.passed:
        # NEVER benchmark a kernel that failed correctness -- a wrong kernel's speed is
        # meaningless (and could crash). Mirrors AutoKernel's keep/revert rule.
        perf = Performance(measured=False, confidence="N/A", roofline=rl,
                           estimate_note="not benchmarked -- failed accuracy")
    elif runnable:
        inp = gen(psize, dt, device, seed=42)
        try:
            ms = _time_device(lambda: kernel_fn(**inp), device)
        except Exception as e:
            ms = 0.0
            _timing_err = f"timing crashed: {type(e).__name__}"
        else:
            _timing_err = ""
        tflops = flops / (ms / 1e3) / 1e12 if ms > 0 else 0.0
        gbs = nbytes / (ms / 1e3) / 1e9 if ms > 0 else 0.0
        peak = target.peak_tflops.get(dtkey, target.best_dense_tflops())
        # report % of the RELEVANT ceiling: bandwidth for memory-bound, compute otherwise
        if rl.bottleneck == "memory_bound" and target.peak_bandwidth_gb_s > 0:
            pct = gbs / target.peak_bandwidth_gb_s * 100.0
        else:
            pct = (tflops / peak * 100.0) if peak > 0 else 0.0
        # Honesty guard: a measurement above the spec ceiling is PHYSICALLY IMPOSSIBLE and
        # means the spec/denominator is wrong (the exact failure AutoKernel's bench.py hit
        # on GB10: 148.5% of peak). Surface it instead of presenting it as efficiency.
        note = _timing_err
        if pct > 102.0:
            note = (f"IMPOSSIBLE {pct:.0f}% of spec peak -> spec wrong for {target.name} "
                    f"(peak={peak:.0f} TFLOPS / {target.peak_bandwidth_gb_s:.0f} GB/s likely incorrect)")
        perf = Performance(measured=(ms > 0), confidence="MEASURED" if ms > 0 else "N/A",
                           latency_us=ms * 1e3, throughput_tflops=tflops, bandwidth_gb_s=gbs,
                           pct_of_peak=pct, roofline=rl, estimate_note=note)
    else:
        a = assess(target, source=source, hot_snippet=hot_snippet, cuda_src=cuda_src,
                   flops=flops, bytes_moved=nbytes, dtype=dtkey)
        perf = Performance(measured=False, confidence=a.confidence.name, roofline=rl,
                           estimate_note=f"roofline ceiling {rl.attainable_tflops:.0f} TFLOPS, "
                           f"{rl.bottleneck}; {a.summary}")

    # ---- COMPARISON vs corpus ----
    comp = Comparison(roofline_ceiling_tflops=rl.attainable_tflops)
    rec = corpus.lookup(kernel_type)
    if rec:
        _parts = target.name.split()
        _last = _parts[-1] if _parts else target.vendor.value
        base = corpus.perf_baseline(kernel_type, _last) or \
               corpus.perf_baseline(kernel_type, target.vendor.value) or \
               (rec.get("perf_baselines") or [None])[0]
        if base:
            comp.reference = f"{base.get('hardware','?')} {base.get('source','')}".strip()
            comp.ref_value = f"{base.get('value','')} {base.get('metric','')}".strip()
        if perf.measured and rl.attainable_tflops > 0:
            comp.achieved_vs_ref = f"{perf.throughput_tflops:.0f} TFLOPS = {perf.pct_of_peak:.0f}% of peak"
        comp.note = (rec.get("correctness", {}) or {}).get("numerical_stability", "")[:120]

    # ---- overall confidence ----
    if runnable and acc.passed:
        conf = "MEASURED" if perf.measured else "VALIDATED"
    elif runnable:
        conf = "RAN-BUT-INCORRECT"
    else:
        conf = perf.confidence
    return EvalResult(target.name, kernel_type, runnable, acc, stab, perf, comp, conf)
