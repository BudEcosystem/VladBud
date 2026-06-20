"""
crosskernel.backends -- pluggable kernel backends (the registry AutoKernel lacks).

AutoKernel dispatches backends by directory convention (`kernels/` = Triton,
`kernels/cuda/` = CUDA C++) with no registry and a hard `device="cuda"` assumption.
This package introduces a small `Backend` protocol -- build / validate / time /
static_analyze -- and a registry, so new targets plug in uniformly.

Backends included:
  * CpuCppBackend  -- C++/OpenMP/SIMD via torch.utils.cpp_extension.load_inline.
    The UNIVERSAL local backend: present on every machine, so it is how the agent
    "creates a kernel locally, checks it is valid, and qualitatively analyses its
    performance even without accelerator hardware".

The existing Triton/CUDA-C++ paths are described by `triton`/`cuda` registry stubs
(they delegate to AutoKernel's frozen harness rather than re-implement it).
"""

from .base import Backend, BuildResult, Correctness, registry, get_backend
from .cpu import CpuCppBackend

# register the concrete backend(s)
registry.register(CpuCppBackend())

__all__ = ["Backend", "BuildResult", "Correctness", "registry", "get_backend",
           "CpuCppBackend"]
