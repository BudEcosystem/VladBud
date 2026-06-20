"""
crosskernel.corpus -- the cross-platform reference-kernel corpus.

A data directory of researched, cited reference implementations + accuracy/stability/
performance baselines per kernel type, used as the GROUND TRUTH the evaluator compares
generated kernels against. Populated by the `kernel-reference-corpus` workflow
(crosskernel/corpus/data/<kernel_type>.json) and a manifest.json.

Loaders degrade gracefully (return None / empty) before the corpus is built, so the
rest of the system imports and runs without it.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

_DATA = os.path.join(os.path.dirname(__file__), "data")


@lru_cache(maxsize=1)
def _index() -> Dict[str, Any]:
    idx: Dict[str, Any] = {}
    if not os.path.isdir(_DATA):
        return idx
    for fn in os.listdir(_DATA):
        if fn.endswith(".json") and fn != "manifest.json":
            try:
                with open(os.path.join(_DATA, fn)) as f:
                    d = json.load(f)
                kt = d.get("kernel_type") or os.path.splitext(fn)[0]
                idx[kt] = d
            except Exception:
                continue
    return idx


def lookup(kernel_type: str) -> Optional[Dict[str, Any]]:
    """Return the reference record for a kernel type, or None if not in the corpus."""
    return _index().get(kernel_type)


def manifest() -> Optional[Dict[str, Any]]:
    p = os.path.join(_DATA, "manifest.json")
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return None
    return None


def available() -> List[str]:
    return sorted(_index().keys())


def perf_baseline(kernel_type: str, hardware_substr: str) -> Optional[Dict[str, Any]]:
    """Find a performance baseline for a kernel on hardware matching `hardware_substr`."""
    rec = lookup(kernel_type)
    if not rec:
        return None
    for b in rec.get("perf_baselines", []):
        if hardware_substr.lower() in str(b.get("hardware", "")).lower():
            return b
    return None
