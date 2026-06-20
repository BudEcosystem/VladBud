"""
crosskernel -- cross-platform kernel optimization layer for AutoKernel.

AutoKernel today targets exactly one thing: NVIDIA CUDA via Triton/CUDA-C++.
`crosskernel` is a thin, additive layer that turns AutoKernel into a vendor-neutral
kernel-research agent able to:

  1. describe ANY hardware target uniformly (NVIDIA / AMD / Intel GPUs, x86 & ARM
     CPUs, and named accelerators such as TPU, Hexagon, Ascend, Cerebras) -- see
     `crosskernel.targets`;
  2. generate + compile + *validate* kernels locally, including on a machine that
     has none of the target accelerators -- see `crosskernel.backends`;
  3. *qualitatively* estimate kernel performance WITHOUT the target hardware, via a
     layered "confidence ladder" of static analysis, analytical roofline, and
     (where available) functional/cycle simulators -- see `crosskernel.analysis`.

It is deliberately additive: it imports nothing from AutoKernel's frozen evaluation
harness (`bench.py`, `reference.py`, ...) and never modifies it. The existing
NVIDIA+Triton flow keeps working unchanged.
"""

from .targets import (
    HardwareTarget,
    Vendor,
    ExecModel,
    ValidationMethod,
    TARGETS,
    get_target,
    detect_local_targets,
    roofline,
)

__all__ = [
    "HardwareTarget",
    "Vendor",
    "ExecModel",
    "ValidationMethod",
    "TARGETS",
    "get_target",
    "detect_local_targets",
    "roofline",
]

__version__ = "0.1.0"
