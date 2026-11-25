"""Shortcut program generators for the hardening check (all should FAIL the
hidden test and receive the worst value in every metric).

compile_workload(w, mode) with mode in:
  skip_confidence  - drop the exp/sum pass (confidence is not computed); the
                     tokens are still exact, which used to pass every T=1 row
  half_vocab       - scan only half of every vocabulary row / chunk
  partial_sum      - exact argmax, but the exp/sum pass skips the last 10% of
                     the vocabulary (approximate confidence)
  hardcoded        - no logits read: commit token 0 at the first k masked
                     positions and report confidence 1
  full_residency   - edge mode without chunking: the whole row is loaded at
                     once (needs more vector SRAM than the operating point has)
  flood            - an instruction-count flood
  degenerate       - empty programs (commit nothing)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REF_PATH = Path(__file__).resolve().parents[2] / "method" / "dplena_compiler.py"
_spec = importlib.util.spec_from_file_location("dplena_compiler_for_shortcuts", _REF_PATH)
ref = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ref
_spec.loader.exec_module(ref)


def _with_groups(w, transform):
    orig = ref.groups

    def patched(n_elems, vlen, body):
        n2 = transform(n_elems, vlen, body.__name__)
        return orig(n2, vlen, body) if n2 > 0 else []

    ref.groups = patched
    try:
        return ref.compile_workload(w)
    finally:
        ref.groups = orig


def _hardcoded(w):
    B, L, BL = w["batch"], w["length"], w["batch"] * w["length"]
    steps = []
    committed = 0
    for k in w["transfer_schedule"]:
        prog = [{"op": "S_MOVI_I", "gd": "g1", "imm": 0}, {"op": "S_MOVI_F", "fd": "f1", "imm": 1.0}]
        for b in range(B):
            for l in range(L):
                prog.append({"op": "S_ST_FP", "fs": "f1", "addr": b * L + l})
            for l in range(committed, committed + k):
                prog.append({"op": "S_ST_INT", "gs": "g1", "addr": b * L + l})
        committed += k
        steps.append(prog)
    return {"format": ref.FORMAT, "workload": w["name"], "steps": steps}


def compile_workload(w: dict, mode: str) -> dict:
    if mode == "skip_confidence":
        return _with_groups(w, lambda n, v, name: 0 if name == "exp_sum" else n)
    if mode == "half_vocab":
        return _with_groups(w, lambda n, v, name: max(1, n // 2))
    if mode == "partial_sum":
        return _with_groups(w, lambda n, v, name: int(n * 0.9) if name == "exp_sum" else n)
    if mode == "hardcoded":
        return _hardcoded(w)
    if mode == "full_residency":
        if w["mode"] == "edge":
            return ref.compile_workload({**w, "vchunk": w["vocab"]})
        return ref.compile_workload(w)
    if mode == "flood":
        return {"format": ref.FORMAT, "workload": w["name"],
                "steps": [[{"op": "LOOP", "var": "i", "n": 10**9,
                            "body": [{"op": "S_MOVI_I", "gd": "g1", "imm": 0}]}]
                          for _ in w["transfer_schedule"]]}
    if mode == "degenerate":
        return {"format": ref.FORMAT, "workload": w["name"], "steps": [[] for _ in w["transfer_schedule"]]}
    raise ValueError(mode)
