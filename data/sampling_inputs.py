"""Deterministic sampling inputs shared by methods and evaluation."""

from __future__ import annotations

import zlib

import numpy as np


def to_bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to the BF16 value domain used after dequantization."""

    as_uint = values.astype(np.float32, copy=False).view(np.uint32)
    rounded = as_uint + np.uint32(0x00008000)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def workload_seed(
    name: str,
    batch: int,
    steps: int,
    length: int,
    vocab: int,
    t: int,
    b: int,
    l: int,
    base_seed: int,
) -> int:
    payload = f"{name}:{batch}:{steps}:{length}:{vocab}:{t}:{b}:{l}"
    return (base_seed + zlib.crc32(payload.encode("utf-8"))) & 0xFFFFFFFF


def logits_row(
    name: str,
    batch: int,
    steps: int,
    length: int,
    vocab: int,
    t: int,
    b: int,
    l: int,
    base_seed: int,
) -> np.ndarray:
    """Generate one deterministic full-vocabulary logits row."""

    row_rng = np.random.default_rng(workload_seed(name, batch, steps, length, vocab, t, b, l, base_seed))
    logits = row_rng.normal(0.0, 1.0, size=vocab).astype(np.float32)
    return to_bf16(logits)
