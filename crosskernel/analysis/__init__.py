"""
crosskernel.analysis -- hardware-free correctness + performance estimation.

The central problem this layer solves: AutoKernel can only judge a kernel by RUNNING
it on the NVIDIA GPU in the box. To optimize for AMD / Intel / TPU / a CPU ISA you
do not physically own, you need signals that do NOT require the target device.

`static` collects those signals (compiler vectorization reports, llvm-mca static
machine-code throughput, ptxas register/spill/occupancy proxies, Triton compiled-
artifact introspection). `ladder` combines them into a "confidence ladder" verdict.
"""

from .static import (
    ToolAvailability,
    tools_available,
    compiler_vec_report,
    llvm_mca,
    ptxas_resources,
    VecReport,
    McaReport,
    PtxasReport,
)

__all__ = [
    "ToolAvailability", "tools_available",
    "compiler_vec_report", "llvm_mca", "ptxas_resources",
    "VecReport", "McaReport", "PtxasReport",
]
