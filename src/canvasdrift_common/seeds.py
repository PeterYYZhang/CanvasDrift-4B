"""Deterministic seed derivation (spec 4.3.5).

All randomness in CanvasDrift V3 flows through explicit ``torch.Generator`` objects
whose seeds are derived from a single ``global_seed`` plus a stable tag/args
tuple, so every run is bit-reproducible.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

_MASK63 = (1 << 63) - 1


def hash64(*parts: Any) -> int:
    """Stable 63-bit hash of an arbitrary tuple of (int|str|float) parts.

    Uses blake2b over the ``repr`` of the parts so it is independent of Python's
    per-process ``hash`` randomization.
    """
    payload = "\x1f".join(repr(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK63


def derive(global_seed: int, *parts: Any) -> int:
    """Derive a child seed in ``[0, 2**63)`` from ``global_seed`` and ``parts``."""
    return hash64(global_seed, *parts)


def derive_gen(
    global_seed: int, *parts: Any, device: str | torch.device = "cuda"
) -> torch.Generator:
    """Derive a seeded ``torch.Generator`` on ``device``."""
    gen = torch.Generator(device=device)
    gen.manual_seed(derive(global_seed, *parts))
    return gen


def base_seed(global_seed: int) -> int:
    return derive(global_seed, "base")
