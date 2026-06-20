# crosskernel

A working cross-platform kernel-optimization system built on **AutoKernel** — additive
(it never modifies AutoKernel's frozen harness, so the existing NVIDIA+Triton flow is
untouched). It turns AutoKernel into a vendor-neutral agent that **researches hardware,
generates kernels, validates and benchmarks them on the one available card (GB10), and
qualitatively ranks the same kernels for hardware it does not physically have.**

Architecture & methodology: **[`../CROSSKERNEL_DESIGN.md`](../CROSSKERNEL_DESIGN.md)** ·
Real-device evidence: **[`VERIFICATION.md`](VERIFICATION.md)**.

## Modules

| Module | Role |
|---|---|
| `targets.py` | `HardwareTarget` + data-driven spec DB (NVIDIA incl. **GB10**, AMD, Intel, CPU, TPU, Hexagon, Ascend, Cerebras, …) + local detection + roofline |
| `research.py` | autokernel **researches hardware/ISA/architecture** → a `KnowledgeCard` (curated playbook + corpus + live-web hook) that steers generation |
| `corpus/` | the **reference-kernel corpus**: 9 researched, cited cross-platform references + per-hardware accuracy/stability/perf baselines (the comparison ground truth) |
| `generate.py` | research-informed **kernel generation** per (kernel_type, target): Triton (NVIDIA/AMD/Intel) + C++/SIMD (CPU); `materialize()` → callable |
| `evaluate.py` | target-parametric **evaluator** (cross-platform bench.py): accuracy (fp64 oracle) + stability (adversarial) + performance (measured or ladder-estimated) vs corpus |
| `ladder.py` | the **confidence ladder**: Rung0 reject → 1 static → 2 correctness → 3 analytical → 4 sim → 5 real-HW |
| `analysis/static.py` | hardware-free signals: compiler vectorization report, **llvm-mca**, **ptxas -v** |
| `backends/` | `Backend` registry (build·validate·time·static_analyze); **`cpu-cpp`** universal local backend |
| `run.py` | end-to-end **orchestration**: research→generate→evaluate→compare across local + remote targets |
| `tests/adversarial.py` | the evaluator's **adversarial regression suite** (12 guards against false-pass / reward-hacks) |
| `demo.py` | foundational thesis demo: create+validate+rank, including for unowned hardware |

## Quick start

```bash
# from the autokernel repo root, with a torch matching your hardware (GB10 → cu130);
# ninja on PATH for the CPU load_inline build:  export PATH=$HOME/.local/bin:$PATH
python3 -m crosskernel.run --all          # REAL verification: all 9 kernels on every local target
python3 -m crosskernel.run matmul         # one kernel across local (real) + remote (ladder-estimated)
python3 -m crosskernel.tests.adversarial  # evaluator trust-anchor regression suite (12 guards)
python3 -m crosskernel.research           # hardware/ISA knowledge cards (incl. unowned targets)
python3 -m crosskernel.demo               # foundational thesis demo
python3 crosskernel/targets.py            # hardware model + detection + roofline
```

## Verified on an NVIDIA GB10 (DGX Spark)

- **8/9 kernel types** generated + measured PASS on real GB10 (the 1 FAIL is a true
  positive — fused_mlp's fp32 path uses TF32, which the strict gate correctly flags);
- memory-bound kernels at **74–83% of GB10's 273 GB/s**; matmul template **beats cuBLAS
  by up to 1.43×** on the brand-new Blackwell;
- the **same kernels ranked for AMD MI300X / Intel Max / TPU v6e with no vendor hardware**
  (confidence-ladder RANKED), and for unowned NVIDIA archs via compile-only ptxas;
- the evaluator survived a **brutal multi-agent code review** (9 confirmed findings,
  including two false-pass holes, all fixed) and now passes **12/12 adversarial guards**.

The corpus's independently-derived methodology recommendation — *"add the fp64 accuracy
axis bench.py lacks"* — matches the evaluator's design; its GB10 matmul target (~125
TFLOPS dense fp16) matches the spec DB.

Requirements: a C/C++ compiler (g++/clang); optionally `llvm-mca`, `ptxas`, `ninja`. All
degrade gracefully when a tool is absent.
