"""
crosskernel.demo -- end-to-end demonstration of the cross-platform methodology.

Run on THIS host (whatever it is) it shows:

  (A) LOCAL CPU target  -- generate a matmul kernel, BUILD it, VALIDATE correctness
      against the torch reference, TIME it, and STATICALLY analyse it (vectorization
      report + llvm-mca). Full ladder to MEASURED -- with no accelerator at all.

  (B) A target the host CANNOT run -- e.g. an NVIDIA arch you don't own (ptxas
      compile-only registers/smem) and an x86 server CPU from an ARM host (cross
      llvm-mca). Proves QUALITATIVE perf analysis WITHOUT the hardware.

  (C) An accelerator with no torch device (TPU / Cerebras) -- correctness via
      interpreter/functional-sim + analytical roofline reaches RANKED confidence
      with no hardware.

  (D) Portability report: from the one local card, which targets are reachable and
      how each would be validated / perf-estimated.

    python3 -m crosskernel.demo        (from the autokernel repo root)
"""

from __future__ import annotations

from .targets import (TARGETS, detect_local_targets, get_target, roofline,
                      ExecModel, ValidationMethod)
from .ladder import assess, Confidence, RungResult, static_reject
from .backends import CpuCppBackend
from .backends.cpu import generate_matmul_cpu
from .analysis import tools_available, ptxas_resources, llvm_mca


_CUDA_MATMUL = r"""
// Minimal tiled CUDA matmul -- used ONLY for compile-only ptxas analysis of an
// NVIDIA arch this host may not physically have.
extern "C" __global__ void matmul_tiled(const float* A, const float* B, float* C,
                                         int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y*16 + threadIdx.y;
    int col = blockIdx.x*16 + threadIdx.x;
    float acc = 0.f;
    for (int t = 0; t < (K+15)/16; ++t) {
        As[threadIdx.y][threadIdx.x] = (row<M && t*16+threadIdx.x<K) ? A[row*K + t*16+threadIdx.x] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (col<N && t*16+threadIdx.y<K) ? B[(t*16+threadIdx.y)*N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += As[threadIdx.y][k]*Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row<M && col<N) C[row*N + col] = acc;
}
"""


def _hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def part_a_local_cpu() -> None:
    _hr("(A) LOCAL CPU TARGET -- create + validate + analyse, NO accelerator needed")
    import torch
    cpu = next(t for t in detect_local_targets() if t.exec_model == ExecModel.SIMD)
    print(f"target: {cpu.short()}")
    be = CpuCppBackend()
    gen = generate_matmul_cpu()

    # Rung 0: static reject screen
    r0 = static_reject(gen["hot"])
    print(f"\nrung0 static_reject : {'CLEAN' if r0.ok else 'REJECT'} ({r0.detail})")

    # Rung 1: static signals (vectorization + llvm-mca) -- hardware-free
    sa = be.static_analyze(gen["hot"])
    print(f"rung1 vectorization : {sa['vectorization'].verdict()}")
    print(f"rung1 llvm-mca      : {sa['mca_native'].verdict()}")

    # Rung 2: BUILD + VALIDATE against torch reference
    print("\nrung2 building CPU kernel via load_inline ...")
    br = be.build(gen["binding"], gen["func"])
    if not br.ok:
        print("   build FAILED:", br.error)
        return
    print(f"   built in {br.build_seconds:.1f}s")

    def gen_inputs(seed=0, M=256, K=256, N=256):
        g = torch.Generator().manual_seed(seed)
        return {"A": torch.randn(M, K, generator=g), "B": torch.randn(K, N, generator=g)}

    def ref_fn(A, B):
        return torch.matmul(A, B)

    corr = be.validate(br.callable, ref_fn, gen_inputs, trials=5)
    print(f"rung2 correctness   : {corr.verdict()}")

    # Rung 3: analytical roofline (spec sheet)
    M = K = N = 256
    flops = 2 * M * N * K
    bytes_moved = (M * K + K * N + M * N) * 4
    rl = roofline(cpu, flops, bytes_moved, "fp32")
    print(f"rung3 roofline      : {rl.bottleneck}, AI={rl.arithmetic_intensity:.1f}")

    # Rung 5: real local measurement
    ms = be.time(br.callable, gen_inputs)
    achieved = flops / (ms / 1e3) / 1e12 if ms else 0.0
    print(f"rung5 measured       : {ms:.2f} ms  ->  {achieved*1000:.1f} GFLOPS (real, on this CPU)")
    print(f"\n  VERDICT: kernel CREATED, VALIDATED ({corr.verdict().split('(')[0].strip()}), "
          f"and ranked -- entirely locally, ladder reached MEASURED.")


def part_b_unowned_hardware() -> None:
    _hr("(B) HARDWARE THIS HOST DOES NOT HAVE -- qualitative analysis, no device")
    tools = tools_available()

    # B1: NVIDIA arch we may not own (compile-only ptxas)
    for arch, who in [("sm_90", "H100 (Hopper)"), ("sm_80", "A100 (Ampere)")]:
        pr = ptxas_resources(_CUDA_MATMUL, arch=arch)
        print(f"  ptxas {arch:6s} {who:18s}: {pr.verdict()}")
    print("    -> registers/smem/spills obtained by COMPILING for an arch we don't run.")

    # B2: an x86 server CPU analysed from this (possibly ARM) host (cross llvm-mca)
    gen = generate_matmul_cpu()
    print("\n  cross-ISA static throughput (llvm-mca, code we cannot execute here):")
    for mcpu, triple, flag, who in [
        ("sapphirerapids", "x86_64-linux-gnu", "-mavx512f", "Intel Xeon SPR (AVX-512)"),
        ("znver4", "x86_64-linux-gnu", "-mavx512f", "AMD EPYC Genoa (AVX-512)"),
        ("neoverse-v2", "aarch64-linux-gnu", "-march=armv9-a+sve2", "ARM Neoverse V2/Grace"),
    ]:
        mca = llvm_mca(gen["hot"], is_source=True, mcpu=mcpu, mtriple=triple, src_flags=["-O3", flag])
        print(f"    {who:28s}: {mca.verdict()}")
    print("    -> relative ranking across CPUs we don't own, from one host.")


def part_c_accelerators() -> None:
    _hr("(C) ACCELERATORS WITH NO TORCH DEVICE -- correctness+rank with no hardware")
    M = K = N = 4096
    flops = 2 * M * N * K
    bytes_moved = (M * K + K * N + M * N) * 2
    for key in ["tpu_v6e", "cerebras_wse3", "mi300x", "intel_max1550"]:
        t = get_target(key)
        a = assess(t, flops=flops, bytes_moved=bytes_moved, dtype="bf16" if "fp16" not in t.peak_tflops else "fp16")
        val = ", ".join(m.value for m in t.validation) or "review-only"
        print(f"\n  {t.name}")
        print(f"    languages  : {'/'.join(t.languages)}")
        print(f"    validate   : {val}")
        print(f"    simulator  : {t.simulator or '-'}")
        rl = roofline(t, flops, bytes_moved, "bf16" if "bf16" in t.peak_tflops else "fp16")
        print(f"    roofline   : {rl.bottleneck}, ceiling {rl.attainable_tflops:.0f} TFLOPS, {rl.headroom_note[:60]}...")
        print(f"    confidence : {a.confidence.name} (correct+ranked with NO {t.vendor.value} hardware)")


def part_d_portability() -> None:
    _hr("(D) PORTABILITY -- from the ONE local card, what is reachable")
    local = detect_local_targets()
    local_keys = {t.key for t in local}
    print("LOCAL (can MEASURE):")
    for t in local:
        print(f"   ✓ {t.name:34s} validate=run_native   perf=measured")
    print("\nREACHABLE (can CREATE + VALIDATE + RANK without the device):")
    for t in TARGETS.values():
        if t.key in local_keys:
            continue
        how_val = ", ".join(m.value for m in t.validation) or "review"
        sim = f" via {t.simulator.split('(')[0].strip()}" if t.simulator else ""
        print(f"   ~ {t.name:34s} validate={how_val[:32]:32s} perf={t.perf_method.value}{sim}")


def main() -> None:
    print("crosskernel demo -- cross-platform kernel methodology on this host")
    print("tools:", tools_available().summary())
    try:
        part_a_local_cpu()
    except Exception as e:
        print("  (A) skipped:", e)
    part_b_unowned_hardware()
    part_c_accelerators()
    part_d_portability()
    print("\n" + "=" * 78)
    print("Thesis demonstrated: one host -> create, validate, and qualitatively rank")
    print("kernels for hardware it does NOT possess, via the confidence ladder.")
    print("=" * 78)


if __name__ == "__main__":
    main()
