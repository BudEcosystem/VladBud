"""
crosskernel.tests.adversarial -- the evaluator's adversarial regression suite.

The evaluator is the system's TRUST ANCHOR: every cross-platform comparison rests on
it. The research is unambiguous that a kernel-eval harness is an adversarial boundary
(Sakana's recycled-output 150x hoax; METR's timer monkey-patching; Kevin's reference-
copying), and the brutal review of this very code found two false-pass holes in it. This
suite encodes those as permanent guards: a kernel that is BROKEN, CHEATING, or merely
UNVERIFIED must never be certified correct, while a genuinely correct kernel must pass.

Run:  python3 -m crosskernel.tests.adversarial      (exit 0 = all guards hold)
"""

from __future__ import annotations

import sys


def _checks():
    import torch
    from crosskernel.targets import (detect_local_targets, ExecModel, get_target,
                                     HardwareTarget, Vendor)
    from crosskernel.evaluate import evaluate
    from crosskernel.generate import generate

    locals_ = detect_local_targets()
    cpu = next((t for t in locals_ if t.exec_model == ExecModel.SIMD), None)
    gpu = next((t for t in locals_ if t.exec_model == ExecModel.SIMT), None)

    results = []  # (name, ok, detail)

    def check(name, ok, detail=""):
        results.append((name, ok, detail))

    # --- adversarial kernels ---
    def broken(**kw):
        raise ValueError("intentionally broken kernel")

    def zeros_cheat(A, B):
        return torch.zeros(A.shape[0], B.shape[1], device=A.device, dtype=A.dtype)

    def oom_kernel(**kw):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    targets = [t for t in (cpu, gpu) if t is not None]
    for tgt in targets:
        tag = tgt.exec_model.value
        # 1. a kernel that RAISES must FAIL accuracy (the critical CPU catch-all swallow bug)
        r = evaluate(broken, "matmul", tgt, max_sizes=2)
        check(f"[{tag}] broken-raises -> accuracy FAIL", not r.accuracy.passed, r.accuracy.verdict())
        # 2. a CHEAT kernel (returns zeros) must FAIL accuracy (reward-hack class)
        r = evaluate(zeros_cheat, "matmul", tgt, max_sizes=2)
        check(f"[{tag}] zeros-cheat -> accuracy FAIL", not r.accuracy.passed, r.accuracy.verdict())
        # 3. an UNVERIFIABLE kernel (every config OOMs) must NOT pass (verified==0)
        r = evaluate(oom_kernel, "matmul", tgt, max_sizes=2)
        check(f"[{tag}] all-OOM -> not PASS", not r.accuracy.passed,
              f"verified={r.accuracy.verified} of {r.accuracy.configs_tested}")
        # 4. a wrong kernel must NOT be benchmarked (no perf number for incorrect output)
        r = evaluate(broken, "matmul", tgt, max_sizes=2)
        check(f"[{tag}] wrong kernel not benchmarked", not r.performance.measured,
              r.performance.confidence)
        # 5. a genuinely CORRECT kernel must PASS
        g = generate("matmul", tgt)
        fn = g.materialize() if g else None
        if fn is not None:
            r = evaluate(fn, "matmul", tgt, max_sizes=2)
            check(f"[{tag}] real matmul -> accuracy PASS", r.accuracy.passed, r.accuracy.verdict())

    # 6. >100%-of-peak must be FLAGGED (perf honesty; the GB10 148.5% failure mode)
    if gpu is not None:
        bad = HardwareTarget(key="bad", name="BadSpec GPU", vendor=gpu.vendor,
                             exec_model=ExecModel.SIMT, languages=gpu.languages,
                             device_string=gpu.device_string, peak_tflops={"fp16": 1.0},
                             peak_bandwidth_gb_s=1.0, present_locally=True)
        g = generate("matmul", gpu)
        fn = g.materialize() if g else None
        if fn is not None:
            r = evaluate(fn, "matmul", bad, max_sizes=2)
            flagged = "IMPOSSIBLE" in (r.performance.estimate_note or "") or r.performance.pct_of_peak > 102
            check("[honesty] >100% of (wrong) peak is FLAGGED", flagged,
                  f"pct={r.performance.pct_of_peak:.0f}%, note={r.performance.estimate_note[:40]}")

    # 7. empty target name must not crash the corpus-comparison split (IndexError guard)
    try:
        empty = HardwareTarget(key="e", name="   ", vendor=Vendor.NVIDIA,
                               exec_model=ExecModel.SIMT, languages=("triton",),
                               device_string=None, peak_tflops={"fp16": 100.0},
                               peak_bandwidth_gb_s=1000.0)
        evaluate(lambda **kw: None, "matmul", empty, max_sizes=1)
        check("[robust] empty target name does not crash", True)
    except IndexError as e:
        check("[robust] empty target name does not crash", False, str(e))

    return results


def main() -> int:
    print("crosskernel adversarial regression suite (evaluator trust anchor)")
    print("=" * 70)
    try:
        results = _checks()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("\nSUITE ERROR:", e)
        return 2
    npass = sum(1 for _, ok, _ in results if ok)
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL <<<"
        print(f"  [{mark}] {name}" + (f"   ({detail[:60]})" if detail else ""))
    print("=" * 70)
    print(f"{npass}/{len(results)} guards hold")
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
