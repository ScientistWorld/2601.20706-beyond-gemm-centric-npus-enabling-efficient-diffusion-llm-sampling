"""Held-out workloads, logits and the software reference for the hidden test.

Everything on the far side of the comparison lives here: workload shapes,
SRAM capacities (operating points), the A6000 latency model, the worst values
a failed run receives, the logits generator and the reference check.  The
logits are drawn from a seed taken from os.urandom *after* every program has
been loaded, so no program can know them in advance.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

try:
    import numpy as np
except ImportError:  # definitions only (e.g. dumping data/workloads.json)
    np = None

from machine import MASK_ID, dma_bytes

SLICE = "test"


@dataclass(frozen=True)
class Workload:
    name: str
    batch: int
    length: int
    steps: int
    vocab: int
    vlen: int
    mode: str               # "performance" (whole block resident) or "edge" (chunked)
    vchunk: int             # edge-mode vocabulary chunk (capacity term); 0 for performance mode
    cap_vector: int         # vector SRAM capacity (elements, BF16)
    cap_fp: int             # FP SRAM capacity (elements, BF16)
    cap_int: int            # INT SRAM capacity (elements, INT32)


def performance_workload(name, batch, length, steps, vocab, vlen) -> Workload:
    # Paper Eq. 4 (performance mode, R = 1): 3*B*L + V*L*R vector elements;
    # Eq. 3: max(L, VLEN) FP elements, widened to hold the B*L confidence
    # outputs; Table II INT SRAM 8 kB = 4*B*L INT32.
    return Workload(name, batch, length, steps, vocab, vlen, "performance", 0,
                    3 * batch * length + vocab * length, max(batch * length, length, vlen),
                    4 * batch * length)


def edge_workload(name, batch, length, steps, vocab, vlen, vchunk) -> Workload:
    # Paper Eq. 2-4 (edge mode): INT 2*B*L, vector 3*B*L + Vchunk; FP max(L, VLEN)
    # widened to hold the B*L confidence outputs.
    return Workload(name, batch, length, steps, vocab, vlen, "edge", vchunk,
                    3 * batch * length + vchunk, max(batch * length, length, vlen),
                    2 * batch * length)


# Headline workload (Table II): B=16, L=32, T=1, LLaDA-8B vocabulary (126,464).
TABLE2_VOCAB = 126_464
TABLE2 = {
    f"vlen{v}": performance_workload(f"table2_vlen{v}", 16, 32, 1, TABLE2_VOCAB, v)
    for v in (512, 1024, 2048)
}

# Figure 5 style sweeps (edge mode, L=64, VLEN=64), held-out sizes.
FIG5 = {
    "batch_small": edge_workload("fig5_batch_small", 3, 64, 1, 2_048, 64, 128),
    "batch_large": edge_workload("fig5_batch_large", 24, 64, 1, 2_048, 64, 128),
    "steps_few": edge_workload("fig5_steps_few", 2, 64, 4, 2_048, 64, 128),
    "steps_many": edge_workload("fig5_steps_many", 2, 64, 32, 2_048, 64, 128),
    "vocab_mid": edge_workload("fig5_vocab_mid", 2, 64, 1, 24_576, 64, 128),
    "vocab_large": edge_workload("fig5_vocab_large", 2, 64, 1, 126_464, 64, 128),
    "chunk_mid": edge_workload("fig5_chunk_mid", 2, 64, 1, 126_464, 64, 4_096),
    "chunk_large": edge_workload("fig5_chunk_large", 2, 64, 1, 126_464, 64, 30_720),
}

# Evaluation order: cheap multi-step workloads first so a wrong method fails fast.
ORDER = (["fig5_steps_few", "fig5_batch_small", "fig5_steps_many", "fig5_batch_large", "fig5_vocab_mid"]
         + [w.name for w in TABLE2.values()]
         + ["fig5_vocab_large", "fig5_chunk_mid", "fig5_chunk_large"])
ALL = {w.name: w for w in list(TABLE2.values()) + list(FIG5.values())}
assert sorted(ORDER) == sorted(ALL)

# ---------------------------------------------------------------------------
# Comparison side: GPU baseline and worst values
# ---------------------------------------------------------------------------
A6000_MS = 2.51                      # paper Table II, B=16 L=32 T=1 V=126k
A6000_ELEMS = 16 * 32 * 1 * 126_000
LATENCY_CAP_FACTOR = 5.0             # latency worse than 5x the GPU counts as failed


def a6000_ms(w: Workload) -> float:
    """Bandwidth-bound GPU sampling model scaled from the paper's A6000 point."""
    return A6000_MS * (w.batch * w.length * w.steps * w.vocab) / A6000_ELEMS


def latency_cap_ms(w: Workload) -> float:
    return LATENCY_CAP_FACTOR * a6000_ms(w)


def logits_bytes(w: Workload) -> int:
    return w.batch * w.length * w.steps * dma_bytes(w.vocab)


def transfer_schedule(length: int, steps: int) -> list[int]:
    """LLaDA get_num_transfer_tokens for a fully masked block."""
    base, rem = divmod(length, steps)
    return [base + (1 if t < rem else 0) for t in range(steps)]


# ---------------------------------------------------------------------------
# Logits: MXFP8 (E4M3 elements, shared power-of-two scale per 32) values
# ---------------------------------------------------------------------------
def mxfp8_quantize(z: np.ndarray) -> np.ndarray:
    rows, vocab = z.shape
    padded = -(-vocab // 32) * 32
    zp = np.zeros((rows, padded), dtype=np.float64)
    zp[:, :vocab] = z
    blk = zp.reshape(rows, padded // 32, 32)
    amax = np.abs(blk).max(axis=2, keepdims=True)
    scale = np.exp2(np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 8.0)
    q = blk / scale
    aq = np.abs(q)
    step = np.exp2(np.floor(np.log2(np.maximum(aq, 2.0 ** -6))) - 3.0)
    r = np.minimum(np.round(aq / step) * step, 448.0)
    out = (np.sign(q) * r * scale).reshape(rows, padded)[:, :vocab]
    return out.astype(np.float32)


def generate_logits(rng: np.random.Generator, w: Workload) -> np.ndarray:
    """One denoising step of logits, shape [B*L*V] (row-major b, l, v).

    Each position gets its own background scale and offset, a winning token at
    a random vocabulary index with a random margin (from a near-tie to a
    confident prediction) and up to six competitor tokens anywhere in the
    vocabulary, so confidence depends on the whole row.
    """
    rows, vocab = w.batch * w.length, w.vocab
    out = np.empty((rows, vocab), dtype=np.float32)
    step = max(1, (1 << 22) // vocab)
    for r0 in range(0, rows, step):
        n = min(step, rows - r0)
        sigma = rng.uniform(0.5, 2.0, size=(n, 1))
        offset = rng.uniform(-4.0, 4.0, size=(n, 1))
        z = rng.standard_normal((n, vocab)) * sigma + offset
        ar = np.arange(n)
        top = z.max(axis=1) + rng.uniform(-0.5, 6.0, size=n)
        z[ar, rng.integers(0, vocab, size=n)] = top
        ncomp = rng.integers(0, 7, size=n)
        for c in range(6):
            sel = ar[ncomp > c]
            idx = rng.integers(0, vocab, size=sel.size)
            val = top[sel] - rng.uniform(0.0, 3.0, size=sel.size)
            z[sel, idx] = np.maximum(z[sel, idx], val)
        out[r0:r0 + n] = mxfp8_quantize(z)
    return out.reshape(-1)


def fresh_rng() -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(os.urandom(16), "little"))


# ---------------------------------------------------------------------------
# Software reference (PyTorch semantics: argmax first index, softmax max prob,
# top-k over masked positions) and the per-step decision check
# ---------------------------------------------------------------------------
CONF_REL_TOL = 0.02   # BF16 storage of the confidence is ~0.4%


def reference_decisions(logits: np.ndarray, w: Workload) -> tuple[np.ndarray, np.ndarray]:
    z3 = logits.reshape(w.batch, w.length, w.vocab)
    tok = np.empty((w.batch, w.length), dtype=np.int64)
    conf = np.empty((w.batch, w.length), dtype=np.float64)
    for b in range(w.batch):
        z = z3[b].astype(np.float64)
        tok[b] = z.argmax(axis=1)
        m = z.max(axis=1, keepdims=True)
        conf[b] = 1.0 / np.exp(z - m).sum(axis=1)
    return tok, conf


def check_step(x_prev: np.ndarray, x_new: np.ndarray, conf_out: np.ndarray, tok: np.ndarray,
               conf: np.ndarray, k: int) -> str | None:
    """Return None if the step's outputs are a valid sampling decision, else a reason.

    Outputs checked: the token state x (INT SRAM [0, B*L)) and the confidence
    of every position (FP SRAM [0, B*L), BF16), both indexed b*L + l.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(conf_out.astype(np.float64) - conf) / conf
    bad = ~(rel <= CONF_REL_TOL)
    if bad.any():
        b, l = (int(v) for v in np.argwhere(bad)[0])
        return (f"confidence of position ({b}, {l}) is {float(conf_out[b, l]):.6g}, "
                f"reference {conf[b, l]:.6g}")
    for b in range(x_prev.shape[0]):
        elig = x_prev[b] == MASK_ID
        if np.any(x_new[b][~elig] != x_prev[b][~elig]):
            return f"batch {b}: a committed token was modified"
        chosen = elig & (x_new[b] != MASK_ID)
        want = min(k, int(elig.sum()))
        if int(chosen.sum()) != want:
            return f"batch {b}: committed {int(chosen.sum())} tokens, expected {want}"
        if np.any(x_new[b][chosen] != tok[b][chosen]):
            bad = int(np.flatnonzero(chosen & (x_new[b] != tok[b]))[0])
            return f"batch {b} position {bad}: token {int(x_new[b][bad])} != argmax {int(tok[b][bad])}"
        rest = elig & ~chosen
        if want and rest.any():
            lo = conf[b][chosen].min()
            hi = conf[b][rest].max()
            if lo < hi * (1.0 - CONF_REL_TOL):
                return (f"batch {b}: transfer set is not the top-{want} by confidence "
                        f"(selected min {lo:.6g} < unselected max {hi:.6g})")
    return None
