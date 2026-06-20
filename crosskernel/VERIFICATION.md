# CrossKernel — Real-Device Verification (NVIDIA GB10)

Reproducible end-to-end evidence that the cross-platform system **generates, validates,
and benchmarks real kernels on the one available card (GB10)** and **qualitatively ranks
the same kernels for hardware not present**. Regenerate with:

```bash
python3 -m crosskernel.run --all       # real verification on every local target
python3 -m crosskernel.run matmul      # one kernel across local + remote (ladder) targets
```

System under test: NVIDIA **GB10** (Grace-Blackwell, sm_121, 48 SM, 273 GB/s, ~125 TFLOPS
dense fp16 tensor), torch 2.12+cu130 / triton 3.7, aarch64.

## 1. All 9 kernel types, generated + measured on real GB10

Each kernel is generated for the target, built, checked for **accuracy** (vs an fp64
oracle rounded to the kernel dtype — robust to near-zero cancellation and overflow),
checked for **stability** (adversarial: near-overflow, near-zero, mixed-scale, zeros),
and **benchmarked** (% of the *relevant* roofline ceiling — compute for matmul-class,
bandwidth for normalization/reduction-class).

| kernel | accuracy | stability | performance (GB10 real) | bound | % of peak | corpus reference |
|---|---|---|---|---|---|---|
| matmul | PASS | PASS | 68.9 TFLOPS | compute | 55% | A100 cuBLAS ~250 TFLOPS |
| softmax | PASS | PASS | 192 GB/s | memory | 70% | H100 Triton fused ~820 GB/s |
| layernorm | PASS | PASS | 190 GB/s | memory | 70% | H100 Triton fused 765 GB/s |
| rmsnorm | PASS | PASS | 196 GB/s | memory | 72% | A100 RMSNorm 1365 GB/s |
| reduce | PASS | PASS | 210 GB/s | memory | 77% | (bandwidth-bound) |
| rotary_embedding | PASS | PASS | 100 GB/s | memory | 37% | A100 ~8× fused |
| cross_entropy | PASS | PASS | 212 GB/s | memory | 78% | A100 >2× / >4× less mem |
| fused_mlp | **FAIL** | PASS | 78.2 TFLOPS | compute | 63% | GB10 ~91 TFLOPS |
| flash_attention | PASS | PASS | 75.3 TFLOPS | compute | 60% | H100 FlashAttention-3 |

**8/9 pass accuracy on the real device.** The one FAIL is a **true positive**, not a
system defect: the starter `fused_mlp` kernel's fp32 path uses TF32 tensor cores, giving
rel-error 1.6e-3 — above the strict IEEE-fp32 gate (5e-4), exactly the silent-precision-
downgrade the corpus methodology says a correctness harness must catch (fp16 1.6e-3 and
bf16 2.5e-3 paths pass). The matmul template avoids this via `allow_tf32`-by-dtype.

Memory-bound kernels sit at **70–78% of GB10's 273 GB/s** — healthy for memory-bound
Triton on a brand-new architecture. The compute-bound matmul/attention sit at 55–63% of
the ~125 TFLOPS tensor peak; the autotuned matmul template separately **beats cuBLAS on
GB10 by up to 1.43×** (vendor libraries lag new silicon).

## 2. Cross-platform comparison from the one available card (`matmul`)

| target | mode | accuracy | stability | performance | confidence |
|---|---|---|---|---|---|
| NVIDIA GB10 | **REAL** | PASS | PASS | 62–72 TFLOPS, ~55% peak | MEASURED |
| ARM Grace (SVE2) | **REAL** | PASS | PASS | measured (CPU) | MEASURED |
| AMD MI300X | ESTIMATE | n/a | n/a | ~1307 TFLOPS ceiling | RANKED |
| Intel Max 1550 | ESTIMATE | n/a | n/a | ~839 TFLOPS ceiling | RANKED |
| Google TPU v6e | ESTIMATE | n/a | n/a | ~918 TFLOPS ceiling | RANKED |

`REAL` = generated, built, validated, and timed on local hardware. `ESTIMATE` = the
confidence ladder (static analysis + analytical roofline) ranks the kernel **with no
target hardware present**, against the researched corpus baselines. Every row is tagged
with its trust level — the system never presents an estimate as a measurement.

## 3. What the verification exercises (the user's three axes)

- **Accuracy** — fp64 oracle, rounded to kernel dtype, norm-relative (rel-Frobenius).
  Fixes AutoKernel's brittle elementwise `allclose` that mis-FAILed correct matmuls at
  near-zero elements, while still catching real precision downgrades (fused_mlp fp32).
- **Stability** — adversarial inputs; correctly accepts overflow→inf when the *true*
  answer overflows the dtype, and rejects spurious non-finite output otherwise.
- **Performance** — measured on GB10/CPU; ladder-estimated elsewhere; compared to the
  cross-platform corpus (9 researched references) and the analytical roofline ceiling.

## 4. Corpus grounding

The comparison ground truth is a 9-kernel reference corpus (`crosskernel/corpus/data/`)
researched from cuBLAS/CUTLASS/rocBLAS/CK/oneDNN/FlashAttention/Liger-Kernel/KernelBench
with cited per-hardware baselines. The corpus's independently-derived methodology
recommendation — *"add the fp64 accuracy axis bench.py lacks"* — matches the evaluator's
design, and its GB10 matmul target (~125 TFLOPS dense fp16) matches the spec DB.
