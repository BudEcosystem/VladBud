"""
crosskernel.analysis.static -- hardware-free static analysis of kernels.

Every function here produces a performance/quality signal WITHOUT executing the
kernel on the target device. These are the cheap, trustworthy rungs of the
confidence ladder:

  * compiler_vec_report() -- did the compiler actually vectorize the hot loop, and
    at what width?  (gcc -fopt-info-vec / clang -Rpass=loop-vectorize)  [CPU]
  * llvm_mca()           -- static reciprocal-throughput + port pressure of the
    emitted machine code, for a microarchitecture you may not own (-mcpu / -mtriple
    cross-target).  [CPU, any LLVM backend]
  * ptxas_resources()    -- registers / shared-mem / spills from compile-only ptxas,
    a strong occupancy/pressure proxy for an NVIDIA arch.  [GPU, compile-only]

All degrade gracefully when a tool is missing.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------

def _which(*names: str) -> Optional[str]:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


@dataclass
class ToolAvailability:
    gcc: Optional[str] = None
    clang: Optional[str] = None
    llvm_mca: Optional[str] = None
    osaca: bool = False
    ptxas: Optional[str] = None
    nvcc: Optional[str] = None
    hipcc: Optional[str] = None
    icpx: Optional[str] = None

    def summary(self) -> str:
        have = [k for k, v in self.__dict__.items() if v]
        miss = [k for k, v in self.__dict__.items() if not v]
        return f"available: {', '.join(have) or '-'} | missing: {', '.join(miss) or '-'}"


def tools_available() -> ToolAvailability:
    osaca = False
    try:
        import osaca  # noqa
        osaca = True
    except Exception:
        pass
    return ToolAvailability(
        gcc=_which("g++", "gcc"),
        clang=_which("clang++", "clang"),
        llvm_mca=_which("llvm-mca", "llvm-mca-18", "llvm-mca-17", "llvm-mca-16"),
        osaca=osaca,
        ptxas=_which("ptxas"),
        nvcc=_which("nvcc"),
        hipcc=_which("hipcc", "amdclang++"),
        icpx=_which("icpx"),
    )


# ---------------------------------------------------------------------------
# 1. Compiler vectorization report  (CPU, source-level, no execution)
# ---------------------------------------------------------------------------

@dataclass
class VecReport:
    ok: bool
    compiler: str
    vectorized_loops: int = 0
    missed_loops: int = 0
    widths: List[int] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    missed_reasons: List[str] = field(default_factory=list)
    error: str = ""

    def verdict(self) -> str:
        if not self.ok:
            return f"FAIL ({self.error})"
        if self.vectorized_loops == 0:
            top = self.missed_reasons[0] if self.missed_reasons else "no loop vectorized"
            return f"NOT VECTORIZED -- {top}"
        w = f", width {max(self.widths)}" if self.widths else ""
        return f"VECTORIZED ({self.vectorized_loops} loop(s){w})"


def compiler_vec_report(src: str, extra_flags: Optional[List[str]] = None,
                        prefer: str = "gcc", lang: str = "c++") -> VecReport:
    """Compile `src` and report whether the compiler auto-vectorized its loops.

    This is the agent's primary HARDWARE-FREE signal that a CPU kernel will use SIMD:
    a "not vectorized: <reason>" line is an actionable instruction to restructure the
    loop (add restrict, split it, remove a recurrence) and recompile.
    """
    tools = tools_available()
    flags = extra_flags or ["-O3", "-march=native"]
    suffix = ".cpp" if lang == "c++" else ".c"

    use_clang = (prefer == "clang" and tools.clang) or (not tools.gcc)
    comp = tools.clang if use_clang else tools.gcc
    if comp is None:
        return VecReport(ok=False, compiler="none", error="no C/C++ compiler found")

    with tempfile.TemporaryDirectory() as d:
        srcf = os.path.join(d, "k" + suffix)
        with open(srcf, "w") as f:
            f.write(src)
        if use_clang:
            report_flags = ["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize",
                            "-Rpass-analysis=loop-vectorize"]
        else:
            report_flags = ["-fopt-info-vec-optimized", "-fopt-info-vec-missed"]
        cmd = [comp, *flags, *report_flags, "-S", srcf, "-o", os.path.join(d, "k.s")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return VecReport(ok=False, compiler=os.path.basename(comp), error="compile timed out (>120s)")
        out = proc.stderr + "\n" + proc.stdout
        if proc.returncode != 0 and "error:" in out.lower():
            return VecReport(ok=False, compiler=os.path.basename(comp),
                             error=_first(out, "error:"), messages=out.splitlines()[:20])

    vec, missed, widths, msgs, reasons = 0, 0, [], [], []
    for line in out.splitlines():
        l = line.strip()
        if not l:
            continue
        low = l.lower()
        if use_clang:
            if "remark:" in low and "vectorized loop" in low:
                vec += 1
                msgs.append(l)
                m = re.search(r"vectorization width[: ]+(\d+)", low)
                if m:
                    widths.append(int(m.group(1)))
            elif "remark:" in low and ("loop not vectorized" in low or "not been vectorized" in low):
                missed += 1
                reasons.append(l.split("remark:")[-1].strip())
        else:  # gcc
            if "loop vectorized using" in low or "loop vectorized" in low:
                vec += 1
                msgs.append(l)
                m = re.search(r"using (\d+) byte vectors", low)
                if m:
                    widths.append(int(m.group(1)))
            elif "not vectorized" in low:
                missed += 1
                reasons.append(l.split(":", 3)[-1].strip() if ":" in l else l)
    return VecReport(ok=True, compiler=os.path.basename(comp), vectorized_loops=vec,
                     missed_loops=missed, widths=widths, messages=msgs[:12],
                     missed_reasons=reasons[:12])


# ---------------------------------------------------------------------------
# 2. llvm-mca static throughput  (CPU / any LLVM target, no execution)
# ---------------------------------------------------------------------------

@dataclass
class McaReport:
    ok: bool
    mcpu: str
    block_rthroughput: float = 0.0     # cycles per loop iteration (lower is better)
    ipc: float = 0.0
    total_cycles: int = 0
    iterations: int = 0
    port_pressure: Dict[str, float] = field(default_factory=dict)
    bottleneck_port: str = ""
    error: str = ""

    def verdict(self) -> str:
        if not self.ok:
            return f"n/a ({self.error})"
        bp = f", busiest resource {self.bottleneck_port} ({self.port_pressure.get(self.bottleneck_port,0):.2f}/iter)" if self.bottleneck_port else ""
        return (f"Block RThroughput={self.block_rthroughput:.2f} cyc/iter, "
                f"IPC={self.ipc:.2f}{bp}")


def llvm_mca(asm_or_src: str, mcpu: str = "native", mtriple: Optional[str] = None,
             is_source: bool = False, src_flags: Optional[List[str]] = None) -> McaReport:
    """Static throughput/port-pressure of machine code via llvm-mca.

    `mcpu`/`mtriple` choose the simulated microarchitecture -- you can analyze code
    for a CPU you do NOT own (e.g. -mtriple aarch64 on an x86 host, or a specific
    -mcpu). Answers: given an L1-resident, well-fed pipeline, what's the resource-
    limited cycles/iteration ceiling, and which execution port saturates?
    """
    tools = tools_available()
    if tools.llvm_mca is None:
        return McaReport(ok=False, mcpu=mcpu, error="llvm-mca not found")

    with tempfile.TemporaryDirectory() as d:
        if is_source:
            if tools.clang is None:
                return McaReport(ok=False, mcpu=mcpu, error="clang needed to lower source")
            srcf = os.path.join(d, "k.cpp")
            asmf = os.path.join(d, "k.s")
            with open(srcf, "w") as f:
                f.write(asm_or_src)
            flags = src_flags or ["-O3", "-march=native"]
            cc = [tools.clang, *flags, "-S", srcf, "-o", asmf]
            if mtriple:
                cc += ["-target", mtriple]
            try:
                p = subprocess.run(cc, capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                return McaReport(ok=False, mcpu=mcpu, error="compile timed out (>120s)")
            if p.returncode != 0:
                return McaReport(ok=False, mcpu=mcpu, error=_first(p.stderr, "error:") or "compile failed")
            with open(asmf) as f:
                asm = f.read()
        else:
            asm = asm_or_src

        cmd = [tools.llvm_mca]
        if mcpu:
            cmd.append(f"-mcpu={mcpu}")
        if mtriple:
            cmd.append(f"-mtriple={mtriple}")
        try:
            proc = subprocess.run(cmd, input=asm, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return McaReport(ok=False, mcpu=mcpu, error="llvm-mca timed out (>120s)")
        if proc.returncode != 0:
            return McaReport(ok=False, mcpu=mcpu, error=_first(proc.stderr, "error") or "mca failed")
        return _parse_mca(proc.stdout, mcpu)


def _parse_mca(text: str, mcpu: str) -> McaReport:
    r = McaReport(ok=True, mcpu=mcpu)
    for line in text.splitlines():
        l = line.strip()
        if l.startswith("Iterations:"):
            r.iterations = _int(l)
        elif l.startswith("Total Cycles:"):
            r.total_cycles = _int(l)
        elif l.startswith("IPC:"):
            r.ipc = _float(l)
        elif l.startswith("Block RThroughput:"):
            r.block_rthroughput = _float(l)
    # Resource pressure per iteration block
    m = re.search(r"Resource pressure per iteration:\s*\n(.*?)(?:\n\s*\n|\Z)", text, re.S)
    if m:
        block = m.group(1).splitlines()
        if len(block) >= 2:
            names = block[0].split()
            vals = block[1].split()
            for n, v in zip(names, vals):
                try:
                    fv = float(v)
                except ValueError:
                    continue
                if fv > 0:
                    r.port_pressure[n] = fv
            if r.port_pressure:
                r.bottleneck_port = max(r.port_pressure, key=r.port_pressure.get)
    return r


# ---------------------------------------------------------------------------
# 3. ptxas resource usage  (NVIDIA, compile-only -- no kernel launch)
# ---------------------------------------------------------------------------

@dataclass
class PtxasReport:
    ok: bool
    arch: str
    registers: int = 0
    shared_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    stack_frame: int = 0
    error: str = ""

    def verdict(self) -> str:
        if not self.ok:
            return f"n/a ({self.error})"
        flags = []
        if self.spill_stores or self.spill_loads:
            flags.append(f"SPILLS({self.spill_stores}st/{self.spill_loads}ld) -- negative signal")
        if self.registers > 128:
            flags.append("high reg pressure")
        warn = (" | " + ", ".join(flags)) if flags else " | clean"
        return f"{self.registers} regs, {self.shared_bytes}B smem{warn}"


def ptxas_resources(cuda_src: str, arch: str = "sm_90") -> PtxasReport:
    """Compile a __global__ CUDA source for `arch` and read ptxas -v resource usage.

    Compile-only: this works for an NVIDIA arch you do not own (cross-target static
    proxy). Registers/spills/smem bound occupancy without ever launching the kernel.
    """
    tools = tools_available()
    if tools.nvcc is None:
        return PtxasReport(ok=False, arch=arch, error="nvcc not found")
    with tempfile.TemporaryDirectory() as d:
        srcf = os.path.join(d, "k.cu")
        with open(srcf, "w") as f:
            f.write(cuda_src)
        cmd = [tools.nvcc, "-arch", arch, "-cubin", "-Xptxas", "-v",
               srcf, "-o", os.path.join(d, "k.cubin")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return PtxasReport(ok=False, arch=arch, error="nvcc/ptxas timed out (>120s)")
        out = proc.stderr + "\n" + proc.stdout
        if "error" in out.lower() and "registers" not in out.lower():
            return PtxasReport(ok=False, arch=arch, error=_first(out, "error"))
        r = PtxasReport(ok=True, arch=arch)
        mr = re.search(r"Used (\d+) registers", out)
        if mr:
            r.registers = int(mr.group(1))
        ms = re.search(r"(\d+) bytes smem", out)
        if ms:
            r.shared_bytes = int(ms.group(1))
        msp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", out)
        if msp:
            r.spill_stores, r.spill_loads = int(msp.group(1)), int(msp.group(2))
        mst = re.search(r"(\d+) bytes stack frame", out)
        if mst:
            r.stack_frame = int(mst.group(1))
        if r.registers == 0 and not mr:
            r.ok = False
            r.error = "could not parse ptxas output"
        return r


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _int(line: str) -> int:
    m = re.search(r"(\d+)", line)
    return int(m.group(1)) if m else 0


def _float(line: str) -> float:
    m = re.search(r"([\d.]+)", line.split(":")[-1])
    return float(m.group(1)) if m else 0.0


def _first(text: str, needle: str) -> str:
    for line in text.splitlines():
        if needle.lower() in line.lower():
            return line.strip()[:200]
    return ""


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

_DEMO_SRC = r"""
#include <stddef.h>
// A simple SAXPY-like kernel; the agent wants to know if it vectorizes + its
// static throughput, WITHOUT running it.
void axpy(float* __restrict__ y, const float* __restrict__ x, float a, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
"""


def _main() -> None:
    print("tools:", tools_available().summary())
    print("\n[1] compiler vectorization report (gcc):")
    vr = compiler_vec_report(_DEMO_SRC)
    print("   ", vr.verdict())
    for m in vr.messages[:3]:
        print("    ·", m[:120])
    print("\n[2] llvm-mca static throughput (native uarch):")
    mr = llvm_mca(_DEMO_SRC, is_source=True)
    print("   ", mr.verdict())


if __name__ == "__main__":
    _main()
