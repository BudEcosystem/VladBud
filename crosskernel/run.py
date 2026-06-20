"""
crosskernel.run -- end-to-end cross-platform kernel optimization + comparison.

For a kernel type, across a set of hardware targets, this:
  1. RESEARCHES each target (specs/ISA/playbook -> KnowledgeCard);
  2. GENERATES a research-informed kernel for it;
  3. BUILDS + EVALUATES it for real if the hardware is local (GB10, CPU);
     otherwise ESTIMATES via the confidence ladder (static / analytical), no device;
  4. COMPARES to the reference corpus (accuracy / stability / performance);
  5. prints a single cross-platform report -- GB10 measured, others ranked-without-HW.

This is the executable "full system": one available card (GB10) + the universal CPU,
producing and qualitatively ranking kernels for hardware not in the box.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

from .targets import (HardwareTarget, ExecModel, detect_local_targets, get_target, TARGETS)
from .research import research_target
from .generate import generate, GeneratedKernel
from .evaluate import evaluate, EvalResult
from . import corpus


# per-exec-model primary benchmark size + correctness breadth (CPU matmul is O(n^3) slow)
def _eval_params(target: HardwareTarget) -> Dict[str, object]:
    if target.exec_model == ExecModel.SIMD:
        return {"primary_size": "small", "max_sizes": 3}
    return {"primary_size": "large", "max_sizes": 5}


@dataclass
class TargetRun:
    target: HardwareTarget
    generated: Optional[GeneratedKernel]
    result: Optional[EvalResult]
    error: str = ""


def run_target(kernel_type: str, target: HardwareTarget) -> TargetRun:
    kc = research_target(target, kernel_type=kernel_type)
    gen = generate(kernel_type, target, kc)
    if gen is None:
        return TargetRun(target, None, None, "no generator/template for this (kernel, target)")
    runnable = bool(target.present_locally and target.device_string in ("cuda", "cpu", "xpu"))
    try:
        if runnable:
            fn = gen.materialize()
            if fn is None:
                return TargetRun(target, gen, None, "materialize/build failed")
            res = evaluate(fn, kernel_type, target, source=gen.source,
                           hot_snippet=gen.hot_snippet, cuda_src=gen.cuda_src,
                           **_eval_params(target))
        else:
            # not local: evaluate() will take the ladder/analytical path (no callable needed)
            res = evaluate(lambda **kw: None, kernel_type, target, source=gen.source,
                           hot_snippet=gen.hot_snippet, cuda_src=gen.cuda_src,
                           **_eval_params(target))
        return TargetRun(target, gen, res)
    except Exception as e:
        return TargetRun(target, gen, None, f"{type(e).__name__}: {e}")


DEFAULT_REMOTE = ["mi300x", "intel_max1550", "tpu_v6e"]


def run_cross_platform(kernel_type: str = "matmul",
                       include_remote: Optional[List[str]] = None) -> List[TargetRun]:
    local = detect_local_targets()
    targets: List[HardwareTarget] = list(local)
    local_keys = {t.key for t in local}
    for k in (include_remote if include_remote is not None else DEFAULT_REMOTE):
        if k not in local_keys:
            t = get_target(k)
            if t:
                targets.append(t)
    runs = [run_target(kernel_type, t) for t in targets]
    _print_report(kernel_type, runs)
    return runs


def _print_report(kernel_type: str, runs: List[TargetRun]) -> None:
    print("\n" + "=" * 96)
    print(f"CROSS-PLATFORM KERNEL REPORT -- {kernel_type}")
    print("=" * 96)
    hdr = f"{'target':26s} {'mode':9s} {'accuracy':10s} {'stability':10s} {'performance':26s} {'confidence':12s}"
    print(hdr); print("-" * 96)
    for r in runs:
        if r.result is None:
            print(f"{r.target.name[:25]:26s} {'-':9s} {'-':10s} {'-':10s} {r.error[:26]:26s} {'ERROR':12s}")
            continue
        res = r.result
        mode = "REAL" if res.runnable_here else "ESTIMATE"
        acc = "PASS" if res.accuracy.passed else ("FAIL" if res.runnable_here else "n/a")
        stab = "PASS" if res.stability.passed else ("FAIL" if res.runnable_here else "n/a")
        if res.performance.measured:
            perf = f"{res.performance.throughput_tflops:7.1f} TFLOPS {res.performance.pct_of_peak:3.0f}%peak"
        else:
            perf = f"~{res.performance.roofline.attainable_tflops:6.0f} TFLOPS ceiling"
        print(f"{r.target.name[:25]:26s} {mode:9s} {acc:10s} {stab:10s} {perf:26s} {res.confidence:12s}")
    print("-" * 96)
    print("legend: REAL = measured on local hardware; ESTIMATE = confidence-ladder ranking with NO target hardware.")

    # corpus comparison (the researched ground truth)
    rec = corpus.lookup(kernel_type)
    if not rec:
        print("corpus: not yet built (run the kernel-reference-corpus workflow) -- using roofline/peak only.")
        return
    print("\n" + "-" * 96)
    print(f"CORPUS COMPARISON ({len(corpus.available())} researched references loaded)")
    # show the corpus perf baselines (ground-truth references) for context
    for b in (rec.get("perf_baselines") or [])[:4]:
        print(f"  ref baseline  {str(b.get('hardware',''))[:24]:24s} {str(b.get('value',''))[:40]:40s} [{str(b.get('metric',''))[:24]}]")
    # for each REAL run, place the measured result against the corpus + roofline
    for r in runs:
        if r.result and r.result.performance.measured:
            c = r.result.comparison
            line = f"  MEASURED here {r.target.name[:22]:22s} {r.result.performance.throughput_tflops:6.1f} TFLOPS"
            if c.reference:
                line += f"  vs corpus[{c.reference[:26]}]={c.ref_value[:24]}"
            print(line)
    # the corpus's own GB10 estimate for this kernel, if present
    gb10_t = rec.get("gb10_target")
    if gb10_t:
        print(f"  corpus GB10 target: {str(gb10_t)[:150]}")


ALL_KERNELS = ["matmul", "softmax", "layernorm", "rmsnorm", "reduce",
               "rotary_embedding", "cross_entropy", "fused_mlp", "flash_attention"]


def verify_all_local(targets_filter=("simt", "simd"), max_sizes: int = 4) -> Dict[str, List]:
    """Real device verification: generate + evaluate ALL kernel types on every LOCAL
    target (e.g. GB10 + Grace CPU), comparing to the corpus. This is the reproducible
    end-to-end GB10 verification artifact."""
    from .evaluate import evaluate
    local = [t for t in detect_local_targets() if t.exec_model.value in targets_filter]
    out: Dict[str, List] = {}
    for tgt in local:
        params = _eval_params(tgt)
        params["max_sizes"] = min(max_sizes, params.get("max_sizes", max_sizes))
        print("\n" + "=" * 96)
        print(f"REAL VERIFICATION on {tgt.name}  [{tgt.vendor.value}/{tgt.exec_model.value}]  "
              f"peak={tgt.best_dense_tflops():.0f} TFLOPS, bw={tgt.peak_bandwidth_gb_s:.0f} GB/s")
        print("=" * 96)
        print(f"{'kernel':18s} {'acc':5s} {'stab':5s} {'performance':24s} {'bound':9s} {'%peak':6s} {'corpus reference'}")
        print("-" * 96)
        rows = []
        for kt in ALL_KERNELS:
            try:
                g = generate(kt, tgt)
                if g is None:
                    print(f"{kt:18s} {'-':5s} {'-':5s} {'no template for ' + tgt.exec_model.value:24s}")
                    rows.append((kt, None)); continue
                fn = g.materialize()
                if fn is None:
                    print(f"{kt:18s} {'-':5s} {'-':5s} {'build/materialize failed':24s}")
                    rows.append((kt, None)); continue
                r = evaluate(fn, kt, tgt, **params)
                p = r.performance
                if p.measured:
                    perf = (f"{p.throughput_tflops:6.1f} TFLOPS" if p.throughput_tflops >= 1
                            else f"{p.bandwidth_gb_s:6.0f} GB/s")
                else:
                    perf = f"~{p.roofline.attainable_tflops:.0f} TF ceiling"
                bound = (p.roofline.bottleneck.replace("_bound", "") if p.roofline else "?")
                base = (corpus.lookup(kt) or {}).get("perf_baselines") or [{}]
                cb = f"{str(base[0].get('hardware',''))[:12]}:{str(base[0].get('value',''))[:20]}"
                print(f"{kt:18s} {('PASS' if r.accuracy.passed else 'FAIL'):5s} "
                      f"{('PASS' if r.stability.passed else 'FAIL'):5s} {perf:24s} {bound:9s} "
                      f"{p.pct_of_peak:5.0f}% {cb}")
                rows.append((kt, r))
            except Exception as e:
                print(f"{kt:18s} ERROR {type(e).__name__}: {str(e)[:48]}")
                rows.append((kt, None))
        npass = sum(1 for _, r in rows if r and r.accuracy.passed)
        print("-" * 96)
        print(f"  {npass}/{len(ALL_KERNELS)} kernels pass accuracy on {tgt.name} (real device); "
              f"FAILs are flagged precision/correctness issues the evaluator caught.")
        out[tgt.key] = rows
    return out


def _main() -> None:
    if "--all" in sys.argv:
        verify_all_local()
    else:
        kt = sys.argv[1] if len(sys.argv) > 1 else "matmul"
        run_cross_platform(kt)


if __name__ == "__main__":
    _main()
