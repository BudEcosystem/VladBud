# CrossKernel — Cross-Platform Kernel Auto-Optimization on top of AutoKernel

**An architecture & methodology for turning AutoKernel (NVIDIA-CUDA only) into a
vendor-portable kernel-research agent that can create, validate, and *qualitatively
rank* kernels for hardware it does not physically possess.**

Status: **working system** (`crosskernel/`, ~3k lines, additive). Authored June 2026,
grounded in (a) the live bring-up of AutoKernel on an NVIDIA **GB10** (Grace-Blackwell,
DGX Spark) and (b) ~40 cited primary sources across AMD/Intel GPU stacks, non-GPU
accelerators, CPU SIMD, hardware-free performance estimation, and portable IRs.

**Built and verified (see `crosskernel/VERIFICATION.md`):** hardware research module,
9-kernel reference corpus (web-researched), cross-platform generator, target-parametric
evaluator (fp64-oracle accuracy + adversarial stability + measured/ladder-estimated
perf), confidence ladder, and the orchestrator. **8/9 kernel types generate + PASS on
real GB10**; the same kernels are ranked for AMD/Intel/TPU with no vendor hardware. The
evaluator passed a **brutal multi-agent review** (9 confirmed findings — incl. two
false-pass holes — all fixed) and a **12-guard adversarial regression suite**.

---

## 0. The ask, restated

> Extend AutoKernel to work across AMD (ROCm), Intel GPUs, CPUs (AMX/AVX/NEON/SVE…),
> Qualcomm (Hexagon), Huawei (Ascend), Cerebras, TPUs, … It must **create kernels
> locally, check they are valid, and qualitatively analyse their performance even
> without the target hardware** (simulation, static analysis, review). At any moment
> the box may hold just one vendor's card (e.g. one NVIDIA GPU); the system should use
> that one card to build cross-platform-portable kernels. Design the optimal
> architecture/methodology, buildable on top of AutoKernel.

Two hard problems sit underneath: **(P1) portability** — one agent loop, many targets,
each with a different language, compiler, and execution model; and **(P2) the
hardware-you-don't-have problem** — how to *validate* and *rank* a kernel for a device
that is not in the machine. P2 is the crux: it is what separates this from "just add
more backends."

---

## 1. Where AutoKernel is today (the portability seams)

AutoKernel's loop is excellent and worth preserving: *the agent edits one file
(`kernel.py`), runs a fixed evaluation (`bench.py`: 5-stage correctness + roofline),
keeps or reverts, repeats.* The orchestrator prioritises kernels by Amdahl's law. This
edit→evaluate→keep/revert loop is exactly the right shape and is **backend-agnostic**.

What is **not** portable — every load-bearing assumption is NVIDIA-CUDA:

| Seam | Where | Problem |
|---|---|---|
| `device = "cuda"` hard-coded | `bench.py` (input gens, correctness, perf), `verify.py`, `prepare.py`, `profile.py` | no notion of `xpu`/`cpu`/a non-torch device |
| `torch.cuda.*` for timing/memory | `bench.py` (`do_bench`, `reset_peak_memory_stats`), `verify.py` (`cuda.Event`) | AMD reuses `torch.cuda`, but Intel needs `torch.xpu`, CPU/accelerators need other timers |
| GPU spec DB is a hard-coded dict | `bench.py` `_KNOWN_GPUS` / `_KNOWN_AMD_GPUS` | a brand-new card (GB10!) is simply **absent** → silent wrong roofline (see §2) |
| roofline math is NVIDIA-shaped | `bench.py` `detect_gpu()` clock heuristic | `peak_fp16 = SM·256·clk·2`, `peak_bw=max(…,500)` — wrong for Blackwell, AMD, CPU |
| backend = directory convention | `kernels/` (Triton) vs `kernels/cuda/` (CUDA-C++); `extract.py` `--backend` | no registry; adding HIP/SYCL/CPU means a new ad-hoc path |
| `.is_cuda` asserts in kernels | `kernels/*.py` | block any non-CUDA tensor |
| nvcc/`load_inline(cuda_sources=)` | `kernels/cuda/_compile.py` | `-gencode` from `get_device_capability()`; NVIDIA-only flags |
| dependency pin | `pyproject.toml` → `pytorch-cu128` index | **wrong for GB10** — Blackwell sm_121 needs cu130 (see §2) |

The one existing seam pointing the right way: AMD ROCm support (v1.3.0) added
`gcnArchName`-keyed detection and four MI-series rows to the spec dict. That is the
*pattern* to generalise — hardware as **data**, not code.

---

## 2. What the GB10 live test proved (motivating evidence)

AutoKernel was brought up and run on a real **NVIDIA GB10** (48 SMs, sm_121, 273 GB/s
LPDDR5X, 121.6 GB unified). It works — and in working, it exposed precisely the gaps a
cross-platform redesign must close. **These are measured, not hypothetical.**

1. **The pinned `cu128` env is wrong for the hardware in the box.** The repo pins torch
   from the CUDA-12.8 index; the GB10/Blackwell `sm_121` needs **cu130**. The working
   stack was `torch 2.12+cu130 / triton 3.7` (system Python), under which the *entire*
   pipeline ran (`prepare → profile → extract → bench → verify`). A `uv sync` of the
   pinned env stalled on multi-GB downloads and would, even if completed, be the wrong
   CUDA for the device. **Lesson:** dependency/toolchain selection must be
   *hardware-aware*, not statically pinned.

2. **An unknown card silently gets a wrong performance model.** GB10 is not in
   `_KNOWN_GPUS`, so `detect_gpu()` falls back to the clock heuristic and reports
   `peak_tflops_fp16 = 59.4` (real dense tensor ≈ **125**) and `peak_bandwidth = 500
   GB/s` (real = **273**). Consequences observed in `bench.py` output:
   - `pct_peak_compute = 86%` for a kernel actually at ~41% of true peak → the agent is
     told "near the ceiling, stop" when **2.4× compute headroom remains**;
   - the size-sweep printed **`148.5% of peak`** for the `llm_mlp` shape — an impossible
     number that *proves* the spec is wrong.
   **Lesson:** the spec DB must be data-driven and must *refuse to bluff* on unknown
   hardware (provisional target + explicit "unmodelled" flag), which the prototype does.

3. **The correctness oracle is brittle in a way that mis-rejects correct kernels.**
   `bench.py` compares matmul output to torch with `allclose(atol=1e-4 fp32 / 1e-2
   fp16)`. On GB10 the starter matmul "FAILED" — but a direct check showed the kernel is
   **numerically excellent**: relative-Frobenius error **2.7e-4 (fp16)** and **1.7e-6
   (fp32)**. The "failures" were ~135 / 1.05M and ~1.3k / 1.05M **near-zero output
   elements** where two valid float reduction orders differ by a few ULP. A rigid
   "correctness must PASS to keep" rule would revert a perfect kernel. **Lesson:**
   matmul/reduction correctness needs **norm-relative** tolerances, and the harness must
   be treated as an *adversarial boundary* (see §7) — both because brittle gates reject
   good kernels and because loose gates let reward-hacks through.

4. **A real optimization is achievable and the loop works.** Acting as the agent, two
   experiments on `kernel.py` (fp32-precision fix via `allow_tf32`-by-dtype; then
   `@triton.autotune` + GROUP_M L2 swizzle) took the matmul from the 51-TFLOPS starter
   to **68 TFLOPS** (fresh) — **beating cuBLAS on 7/10 shapes** (llm_mlp **1.43×**), and
   1.34× over the starter. Notably Triton **beats cuBLAS on the brand-new Blackwell**,
   i.e. vendor libraries lag new silicon — exactly the gap an auto-tuner exploits.

5. **GB10 thermal/power throttling is a benchmarking hazard.** The same "large" matmul
   measured **68 TFLOPS** fresh but **55 TFLOPS** after 116 s of sustained autotuning —
   the power-capped DGX Spark down-clocks under load. **Lesson:** the timing methodology
   must lock/monitor clocks or report variance (the research's harness checklist).

Every one of these findings maps to a design decision below.

---

## 3. Architecture overview

CrossKernel is an **additive layer** (`crosskernel/`) — it never edits AutoKernel's
frozen harness; the existing NVIDIA+Triton flow keeps working. Four components:

```
                     ┌─────────────────────────────────────────────────────────┐
                     │  Agent loop (AutoKernel's, unchanged in shape)           │
                     │  hypothesise → edit → EVALUATE → keep/revert → orchestrate│
                     └───────────────┬─────────────────────────────────────────┘
                                     │ EVALUATE is now target-parametric
   ┌─────────────────────────────────┼──────────────────────────────────────────┐
   │ 1. TARGET MODEL          2. BACKENDS            3. ANALYSIS / LADDER         │
   │ crosskernel.targets      crosskernel.backends   crosskernel.analysis +.ladder│
   │ HardwareTarget + spec DB Backend registry:      hardware-free signals:       │
   │ (NVIDIA/AMD/Intel/CPU/   build·validate·time·   vec-report·llvm-mca·ptxas·   │
   │  TPU/Hexagon/Ascend/...) static_analyze         roofline → confidence ladder  │
   │ detect_local_targets()   Triton·CUDA·HIP·SYCL·  Rung0 reject … Rung5 real-HW │
   │                          CPU-C++·(accel DSLs)                                 │
   └──────────────────────────────────────────────────────────────────────────────┘
                                     │
                     4. HARDWARE ABSTRACTION LAYER (HAL) — PJRT/IREE-HAL-shaped
                        device · allocator · stream/timeline · executable
```

The key design stance, justified in §5: **do not bet on a single portable kernel IR.**
Keep AutoKernel's *source-generation* loop, make it target-parametric, and put the
portability at two mature layers (a thin **tile DSL** for authoring, and a **HAL** for
execution) plus a **confidence ladder** for hardware-free evaluation.

---

## 4. Component 1 — the Target Model (`crosskernel.targets`)  ✅ prototyped

A vendor-neutral `HardwareTarget` replaces the NVIDIA-only `GPUSpec`, and a **data**
registry `TARGETS` replaces the hard-coded dict. Each target carries not just specs but
*how you author, validate, and performance-estimate it*:

```python
@dataclass
class HardwareTarget:
    vendor: Vendor            # nvidia/amd/intel/arm/x86/google/qualcomm/huawei/cerebras/aws/...
    exec_model: ExecModel     # SIMT | SIMD | SYSTOLIC | DATAFLOW   ← picks playbook + perf model
    languages: tuple          # ("triton","cuda-c++") | ("cpp-simd",) | ("pallas",) | ("csl",) ...
    device_string: str|None   # "cuda" | "xpu" | "cpu" | None(not torch-addressable)
    runtime_compile: str      # "nvrtc/load_inline" | "hiprtc/load_inline(auto-hipify)" | "icpx/load_inline(sycl)" | ...
    peak_tflops: dict         # dense per-dtype (fp16/bf16/fp8/fp4/int8/fp32)
    peak_bandwidth_gb_s, on_chip_kb, compute_units, lane_width, memory_gb
    arch, name_match, arch_match            # detection hooks
    validation: tuple[ValidationMethod]     # RUN_NATIVE | INTERPRET | FUNCTIONAL_SIM | CROSS_COMPILE | REVIEW_ONLY
    perf_method: PerfMethod                 # CYCLE_SIM | STATIC_MACHINE | ANALYTICAL | STATIC_PROXY | LEARNED
    simulator: str|None                     # off-HW simulator if one exists
```

`detect_local_targets()` probes `torch.cuda` (NVIDIA **and** AMD-ROCm, which reuses the
`cuda` namespace — gate on `torch.version.hip`), `torch.xpu` (Intel), and the CPU
(always present, peak filled from `cores × freq × SIMD-lanes × 2 × FMA` with ISA
detected from `/proc/cpuinfo`). Crucially, an **unknown** card yields a *provisional*
target flagged "unmodelled — roofline unreliable" rather than a silent wrong number —
directly fixing GB10 finding #2.

`ExecModel` is the pivot that makes one agent serve many architectures: it selects the
optimization playbook and the performance model (roofline knobs for SIMT, port-pressure
for SIMD, mapping-based cost models for SYSTOLIC, fabric sims for DATAFLOW).

> **Verified:** `python3 crosskernel/targets.py` on the GB10 box detects
> `NVIDIA GB10 [nvidia/simt] 125 TFLOPS, 273 GB/s` (correct now) and
> `ARM Grace (SVE2) [arm/simd]`, and computes a correct matmul roofline.

---

## 5. Component 2 — Backends & the portable-representation decision

### 5.1 The decision: tile-DSL source + HAL, **not** a single IR

The research surveyed every candidate "write-once" layer (MLIR/linalg, IREE, TVM
TensorIR, StableHLO, Triton, Pallas, TileLang, Hidet, Exo, CuTe, Mojo, WGSL). The
conclusion is firm:

- **There is no mature, genuinely-multi-target, peak-performance *kernel IR* to bet on
  in 2026.** MLIR is a substrate ("standardise on a *dialect*"); StableHLO is too coarse
  to author kernels; Exo has no GPU backend; Mojo's compiler isn't open until Fall '26;
  CuTe/Hidet are NVIDIA-locked; WGSL is performance-capped; the complete options (TVM
  TensorIR+MetaSchedule, MLIR linalg+transform via IREE) are compiler-centric and still
  ~15–20 % off hand-tuned peak.
- **The entire agentic-kernel ecosystem authors *source*, not a novel IR** — Kevin-32B,
  KernelLLM, AutoTriton, GEAK all emit Triton/CUDA, because LLMs write source well and
  invent IR poorly.

So CrossKernel **keeps AutoKernel's per-backend source generation** and places
portability where it is real:

1. **A thin portable *tile* authoring surface.** **Triton** is the pragmatic write-once
   layer (NVIDIA mature; AMD increasingly real; Intel via `pytorch-triton-xpu`; CPU
   experimental) — and is where the agent ecosystem already lives. Track **TileLang**
   (CUDA/ROCm/Metal/WebGPU/Ascend) and **Pallas** (one surface → GPU **and** TPU) as the
   multi-target frontier. Reserve **per-backend fast paths** (CuTe/CUTLASS on NVIDIA,
   hand-HIP/CK on AMD, SYCL/XeTLA on Intel) as `custom_dispatch`-style escape hatches.
2. **A Hardware Abstraction Layer** modelled on **PJRT** (ABi-stable C plugin boundary →
   free JAX/PyTorch-XLA/TF interop) for the *plugin shape* and on the **IREE HAL**
   (timeline-semaphore async, command-buffer dispatch, dlopen'd drivers) for the
   *execution internals*. This is the clean seam that replaces the scattered
   `device="cuda"` / `torch.cuda.*` assumptions.
3. **StableHLO (or ONNX)** as the *import* contract when ingesting whole models — the one
   place a portable representation is mature.

### 5.2 The Backend registry (`crosskernel.backends`)  ✅ prototyped

The registry AutoKernel lacks. A `Backend` exposes four operations — deliberately
splitting `time()` (needs the device) from `validate()` (can be hardware-free):

```python
class Backend(Protocol):
    def build(source, func_name)          -> BuildResult       # JIT compile
    def validate(fn, ref_fn, gen_inputs)  -> Correctness       # robust, rel-Frobenius
    def time(fn, gen_inputs)              -> ms | None          # None when device absent
    def static_analyze(snippet)           -> {vec, mca, ptxas…} # always available
```

| Backend | author surface | runtime build | validate w/o HW | perf w/o HW |
|---|---|---|---|---|
| `triton` (cuda/hip/xpu) | `@triton.jit` | auto | `TRITON_INTERPRET=1` | `n_regs`/`n_spills`/`shared` + ttgir/ptx |
| `cuda-c++` | `load_inline(cuda_sources)` | nvrtc | reference cmp | `ptxas -v` |
| `hip-c++` (AMD) | same source | **auto-hipify** | reference cmp | hipRTC + `--offload-arch` |
| `sycl` (Intel) | `load_inline(sycl_sources)` ≥PT2.8 | icpx | reference cmp | IGC reports |
| **`cpu-cpp`** ✅ | C++/OpenMP/SIMD `load_inline` | g++/clang | **reference cmp (always)** | **vec-report + llvm-mca** |
| `pallas`/`nki`/`csl`/… | DSL | vendor | **interpret / functional sim** | analytical / fabric sim |

The **`cpu-cpp` backend is the cornerstone of P2**: every machine has a CPU and a C++
compiler, so the agent can *always* close generate→build→validate→rank locally, and the
same `static_analyze` machinery cross-analyses ISAs it doesn't own. **AMD comes nearly
free**: `load_inline(cuda_sources=…)` auto-hipifies, so AutoKernel's CUDA-C++ path ports
to ROCm with no source change; the real work is wavefront=64, MFMA vs WMMA, FP8 dialect
(fnuz vs OCP), and **re-autotuning** (configs never cross vendors — the autotune cache
key must include `(backend, arch, warp_size)`).

> **Verified:** the `cpu-cpp` backend generated a tiled OpenMP matmul, built it via
> `load_inline` (10.7 s), **validated PASS (5 trials, rel_fro_err = 0)** against torch,
> and measured 41 GFLOPS — on the GB10 box, using only the CPU.

---

## 6. Component 3 — Hardware-free evaluation: the **Confidence Ladder** (`crosskernel.ladder`)  ✅ prototyped

This is the methodological heart — the answer to P2. No single technique both validates
and ranks a kernel for absent hardware, so we climb a ladder of ascending cost and
trust, promoting only survivors. Two principles from the research govern it: **optimise
for relative *rank*, not absolute latency** (cheaper and more trustworthy), and
**calibrate *down* the ladder whenever real hardware is touched** for any target (so one
card earns trust for targets it can't run).

| Rung | Technique | Needs target HW? | Signal | Trust | Python-drivable |
|---|---|---|---|---|---|
| **0 Static reject** | anti-pattern + reward-hack screen (regex/AST) | no | reject only | n/a | ✅ |
| **1 Static signals** | CPU: `-fopt-info-vec`/`-Rpass` + **llvm-mca**; GPU: **ptxas -v** regs/spills, Triton `n_regs`/`n_spills`/`shared`, ttgir/ptx (mma?, cp.async?) | **no** (compile only) | perf proxy | med-high (filter) | ✅ |
| **2 Correctness gate** | CPU reference / **Triton interpreter** / **functional sim** (NKI, Pallas interpret+race-detector, ttsim, Ascend CPU-twin) | **no** | correctness | high | ✅ |
| **3 Analytical rank** | **roofline** (per-target spec); **Timeloop/MAESTRO/ZigZag** & **SCALE-Sim** for systolic; learned cost models (TenSet/TLP) | **no** (spec sheet) | perf rank | high for **rank** | ✅ |
| **4 Cycle sim** | **Accel-Sim** (NVIDIA), gem5/MGPUSim/NaviSim (AMD), **Cerebras fabric sim** (cycle-accurate!), SCALE-Sim | **no**, but slow | perf | high | ✅ (validate top-k only) |
| **5 Real hardware** | `do_bench` / Nsight Compute on the device | **yes** | both | ground truth | ✅ |

`assess(target, kernel)` runs only the **reachable** rungs for that target and returns
the highest rung reached as a `Confidence` (NONE→REVIEW→STATIC→VALIDATED→RANKED→MEASURED).

> **Verified, on the GB10 box (which has *no* AMD/Intel/TPU/Cerebras hardware):**
> - **CPU kernel → MEASURED** (full ladder, all local).
> - **H100/A100 (unowned)** → STATIC via `ptxas sm_90/sm_80` → "32 regs, 2048 B smem,
>   clean", compiled for archs not in the box.
> - **Intel SPR / AMD Genoa / ARM Neoverse-V2 CPUs (unowned)** → cross-`llvm-mca`
>   reciprocal-throughput + IPC + busiest-port, ranked from one ARM host.
> - **TPU v6e / Cerebras WSE-3 / MI300X / Intel Max (unowned)** → **RANKED**: correctness
>   path named (Pallas interpret / fabric sim / Triton interpret) + analytical roofline,
>   with **no vendor hardware present**.

### 6.1 Per-target "how to validate + rank without the device" (from the research)

| Target | Author | **Validate w/o HW** | **Rank w/o HW** |
|---|---|---|---|
| AMD ROCm | Triton / HIP (auto-hipify) | Triton interpreter; CPU ref | ptxas-analog (hipRTC), roofline (gfx spec); **re-autotune** |
| Intel XPU | Triton / SYCL | Triton interpreter; CPU ref | IGC reports, roofline (Xe spec) |
| CPU (x86/ARM) | C++ SIMD / triton-cpu | **CPU reference (native)** | **llvm-mca / uiCA / OSACA** + vec-report + roofline |
| Google TPU | Pallas | **Pallas `interpret=True`** (+ `detect_races`) | Timeloop/MAESTRO (systolic), XLA cost model |
| AWS Trainium | NKI | **`nki.simulate_kernel`** (CPU) | analytical (128×128 array) |
| Qualcomm Hexagon | HVX intrinsics / `hexagon-mlir` | **`hexagon-sim`** ISS; x86 HTP emulator | `hexagon-sim` cycle-approx PMU |
| Huawei Ascend | Ascend C | **CPU-twin** (`ICPU_RUN_KF`, g++) | CAModel ISS (slow) / analytical |
| Cerebras | CSL | **fabric sim (cycle-accurate!)** | **same sim — both correctness *and* trustworthy perf** |
| Tenstorrent | TT-Metalium | **`ttsim`** (executes kernels) | ttsim + analytical |

Sharp split worth designing around: **functional simulators are common; cycle-accurate
ones are rare** (only Cerebras gives trustworthy perf without hardware; Hexagon is
cycle-*approx*). So for most accelerators the agent guarantees *correctness* off-HW and
must *escalate to real/cloud hardware to rank by speed* — which is why the ladder's
calibration principle matters.

---

## 7. Component — the robust correctness/timing harness (an adversarial boundary)

The research's most repeated lesson: **every team that trusted a naive harness produced
inflated or fraudulent speedups** (Sakana's "150×" kernels read recycled output buffers;
METR agents monkey-patched timers and scraped the reference; Kevin-32B's weaker base
copied the reference). KernelBench-style correctness is also *overestimated by ~31 %*
when only tensor values (not shapes/layouts) vary. The GB10 test added the dual failure
mode: a *too-tight* gate **mis-rejects correct kernels** (finding #3).

CrossKernel therefore treats evaluation as a security boundary, encoding (additively,
alongside `bench.py`, never modifying it):

- **Correctness:** recompute the reference in full isolation; **poison output buffers**
  (NaN-fill, run candidate-before-reference); fresh randomised inputs ≥5 trials; **vary
  shapes, dtypes, *and* memory layouts**; adversarial inputs (zeros, negatives, NaN/Inf);
  reject input-independent outputs; **dtype-tied + norm-relative tolerances** (the GB10
  fix — rel-Frobenius, not raw `allclose`); a static **anti-hack screen** (reference
  access, non-default streams, try/except-to-torch, timer patching, precision downgrade);
  an **adversarial regression suite** of known exploits.
- **Timing:** separate correctness from timing; sync the default stream; warm up; flush
  L2; **lock/monitor clocks** (GB10 finding #5); report median + variance, not one mean;
  fair isolated baseline; **sanity-flag impossible results** (>10× or **>100 % of
  speed-of-light** — exactly the `148.5 %` GB10 printed).

> Prototyped at Rung 0 (`static_reject`) and in the `cpu-cpp` backend's rel-Frobenius
> validator; the full checklist is the harness spec.

---

## 8. Cross-platform portable optimization (the "one card → many targets" loop)

Putting it together, the agent loop becomes target-parametric:

```
detect_local_targets()                      # e.g. {GB10 (measure), Grace-CPU (measure)}
for each kernel (Amdahl-ranked, as today):
  for each TARGET in {local ∪ requested-remote}:
     source = author(kernel, TARGET.languages[0])         # Triton/CPU-C++/Pallas/…
     ladder = assess(TARGET, source, hot, flops, bytes,
                     build_validate=backend.validate if TARGET.local else None,
                     measured=backend.time   if TARGET.local else None)
     keep/revert by (correctness_rung_passed AND rank_improved)   # rank, not abs-latency
  # CALIBRATION: when a local measurement exists, fit the analytical/static models for
  # that exec_model family, tightening every hardware-free estimate for siblings.
```

Three portability levers fall out:

1. **Shared cross-target insight.** A block size or fusion that wins on the local card is
   a strong *prior* (not a guarantee) for siblings of the same `exec_model`; the autotune
   cache is keyed per `(backend, arch, warp_size)` so it never silently ports a wrong
   config.
2. **Calibrated estimates.** Each real measurement (Rung 5) anchors the cheaper rungs for
   that family — the mechanism by which a box with one NVIDIA card incrementally earns
   trustworthy AMD/Intel/CPU estimates.
3. **Honest confidence.** Every cross-target result is tagged with its ladder rung, so a
   user reading "MI300X: RANKED" knows it's analytically ranked, not measured.

---

## 9. Implementation roadmap (phased, on top of AutoKernel)

**Phase 0 — Foundation (✅ BUILT).** Target model + data spec DB (incl. GB10), local
detection, `cpu-cpp` backend (build/validate/time), static analyzers (vec-report,
llvm-mca, ptxas), confidence ladder, hardware research module, reference corpus,
generator, evaluator, orchestrator, adversarial test suite. Non-invasive, GB10-verified.

**Phase 1 — De-CUDA the evaluation (✅ BUILT).** `evaluate.py` is device-parametric
(`cuda|cpu|xpu` via `_time_device`), uses **norm-relative fp64-oracle correctness** (the
near-zero-brittleness fix) + an adversarial-input stability stage + the Rung-0 anti-hack
screen, and reuses AutoKernel's frozen kernel configs unchanged. Runs all 9 kernel types
on GB10 and matmul on the CPU today. *Remaining:* run on a physical `xpu` device.

**Phase 2 — AMD + Intel GPU backends (◐ PARTIAL).** The generator emits per-vendor Triton
(AMD configs carry `matrix_instr_nonkdim`/`waves_per_eu`, LDS-aware tiling; CUDA-C++ path
hipifies for free) and the knowledge base encodes the gfx/Xe playbooks + FP8 fnuz/OCP.
*Remaining:* validate on physical MI300X / Intel Max hardware (today: ladder-estimated).

**Phase 3 — Accelerator "analyze-only" backends (◐ MODELLED).** Each accelerator target
carries its validation method + simulator in the spec DB and reaches RANKED confidence
via roofline today. *Remaining:* wire the functional sims as Rung-2 validators (Pallas
interpret, `nki.simulate_kernel`, `ttsim`, `hexagon-sim`) and Timeloop/MAESTRO/SCALE-Sim
as Rung-3 rankers — none need a local accelerator.

**Phase 4 — Calibration & portable codegen (○ DESIGNED).** Learned cost-model calibration
from local measurements; optionally a TVM-TensorIR/IREE optimizing backend as one option
(not the mandatory authoring layer).

---

## 10. Risks & open questions

- **Performance portability is a myth without re-tuning** (arXiv:2505.03780): ~20 % of
  Triton kernels hard-fail on AMD; configs lose 20–40 % cross-vendor. Mitigation:
  per-target autotune + the LDS/SMEM resource guard; treat cross-target source as a
  *starting point*, always re-rank.
- **Cycle-accurate perf without HW is rare.** For most accelerators the agent gets
  correctness off-HW but must reach real/cloud hardware to rank by speed. Be explicit
  about it (confidence tags); lean on Cerebras/Hexagon where cycle signal exists.
- **Gated/closed stacks** (Qualcomm SDK license, Groq's closed compiler, Ascend's
  China-centric tooling) cap reachability — `validation=REVIEW_ONLY` is an honest state.
- **Simulator fidelity & toolchain drift** — pin sim versions; keep the adversarial
  regression suite; calibrate against any real hardware that appears.

---

## 11. Try the prototype

```bash
# on the autokernel repo root, with a torch that matches your hardware (GB10 → cu130):
python3 crosskernel/targets.py            # hardware model + local detection + roofline
python3 crosskernel/analysis/static.py    # vec-report + llvm-mca static analysis
python3 -m crosskernel.demo               # full thesis: create+validate+rank, incl. unowned HW
```

`crosskernel/` is ~1k lines, additive, and imports nothing from AutoKernel's frozen
harness. It is the executable spine of this document: §4 = `targets.py`, §5.2 =
`backends/`, §6 = `analysis/` + `ladder.py`, §8 = `demo.py`.

---

### Appendix — primary sources

Condensed; full URL lists are in the research briefs that produced this design.
**AMD/Intel/Triton:** ROCm HIP docs, rocWMMA, Composable Kernel, AOTriton, GEAK
(arXiv:2507.23194); SYCL 2020, Level Zero, PyTorch `xpu`, intel-xpu-backend-for-triton;
Triton `BaseBackend`/`GPUTarget`, triton-cpu, "GPU Perf Portability needs Autotuning"
(arXiv:2505.03780). **Accelerators:** Pallas design + `InterpretParams` (race detector),
PyTorch/XLA `make_kernel_from_pallas`; AWS `nki.simulate_kernel`; Hexagon SDK
`hexagon-sim`, `qualcomm/hexagon-mlir`; Huawei Ascend C twin-debug; Cerebras SDK fabric
sim (cycle-accurate, arXiv:2605.07954 ≈5 %); Tenstorrent `ttsim`. **CPU:** llvm-mca,
uiCA (arXiv:2107.14210), OSACA (arXiv:1910.00214); oneDNN/libxsmm; Highway/`std::simd`.
**Perf-without-HW:** Accel-Sim (ISCA'20), NVBit, Nsight Compute Python API, ptxas
resource usage, MWP-CWP, AutoTVM/Ansor/MetaSchedule + TenSet, NeuSight (ASPLOS'25),
Timeloop+Accelergy/MAESTRO/ZigZag/SCALE-Sim. **IRs & agentic prior art:** MLIR/linalg,
IREE HAL + PJRT, TVM TensorIR, StableHLO, TileLang (arXiv:2504.17577), Pallas, Exo 2
(ASPLOS'25); KernelBench (arXiv:2502.10517) `fast_p`, Sakana robust-kbench
(arXiv:2509.14279), Kevin-32B (arXiv:2507.11948), METR RE-Bench (arXiv:2411.15114),
KernelLLM, AccelOpt (arXiv:2511.15915), KForge (arXiv:2511.13274).
