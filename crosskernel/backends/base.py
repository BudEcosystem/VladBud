"""
crosskernel.backends.base -- the Backend protocol + registry.

A Backend abstracts the four things AutoKernel currently does only for CUDA:
  build()          compile a kernel from source (JIT)
  validate()       check correctness against a reference (the oracle)
  time()           measure latency  -- ONLY meaningful when the device is local
  static_analyze() hardware-free performance signal  -- always available

`time()` is deliberately separated from `validate()` so a backend can be VALIDATE-
only when its hardware is absent (the cross-platform case): you can still prove a
kernel correct (via interpreter / functional sim / CPU reference) and estimate its
speed statically, without ever running it on the target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol


@dataclass
class BuildResult:
    ok: bool
    callable: Optional[Callable] = None
    log: str = ""
    error: str = ""
    build_seconds: float = 0.0


@dataclass
class Correctness:
    passed: bool
    trials: int = 0
    max_abs_err: float = 0.0
    rel_fro_err: float = 0.0          # ||out-ref||_F / ||ref||_F  -- robust to near-zero elements
    detail: str = ""

    def verdict(self) -> str:
        if self.passed:
            return f"PASS ({self.trials} trials, rel_fro_err={self.rel_fro_err:.2e})"
        return f"FAIL ({self.detail})"


class Backend(Protocol):
    name: str
    device_string: Optional[str]      # torch device, or None if not torch-addressable
    languages: tuple

    def available(self) -> bool: ...
    def build(self, source: str, func_name: str, **kw) -> BuildResult: ...
    def validate(self, fn: Callable, ref_fn: Callable,
                 gen_inputs: Callable, trials: int = 5,
                 atol: float = 1e-2, rtol: float = 1e-2) -> Correctness: ...
    def time(self, fn: Callable, gen_inputs: Callable,
             warmup: int = 10, rep: int = 50) -> Optional[float]: ...
    def static_analyze(self, compute_snippet: str, **kw) -> Dict[str, Any]: ...


class _Registry:
    def __init__(self) -> None:
        self._b: Dict[str, Backend] = {}

    def register(self, backend: Backend) -> None:
        self._b[backend.name] = backend

    def get(self, name: str) -> Optional[Backend]:
        return self._b.get(name)

    def all(self) -> List[Backend]:
        return list(self._b.values())

    def available(self) -> List[Backend]:
        return [b for b in self._b.values() if b.available()]


registry = _Registry()


def get_backend(name: str) -> Optional[Backend]:
    return registry.get(name)
