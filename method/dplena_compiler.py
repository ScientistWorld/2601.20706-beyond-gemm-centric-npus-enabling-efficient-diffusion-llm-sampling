#!/usr/bin/env python3
"""d-PLENA diffusion-sampling kernels, compiled for the gym's NPU ISA.

This is the paper's sampling flow (Algorithms 1 and 2) written as programs:

Phase 1  HBM -> vector -> scalar.  Logits are preloaded into vector SRAM
         (the whole L x V block of one batch in performance mode, R = 1;
         one V_chunk at a time in edge mode).  The hardware-friendly
         Stable-Max (Algorithm 1, Method 2) runs per row: one V_RED_MAX_IDX
         pass gives the maximum and its token index in a single instruction,
         a second pass overwrites the logits in place with exp(logit - m)
         and accumulates their sum, and the confidence is 1 / sum.  In edge
         mode the two passes run per chunk and the running sum is rescaled
         by exp(m_old - m_new) on the scalar FP unit when the maximum grows.
Phase 2  S_ST_FP / S_ST_INT write confidence and token id to the decoupled
         FP and INT SRAMs (FP[b*L + l] and x0 = INT[B*L + b*L + l]).
Phase 3  S_MAP_V_FP maps the L confidences into vector SRAM; the masked
         positions are marked and V_TOPK_MASK selects the top-k.
Phase 4  V_SELECT_INT applies x0 = where(mask, x0, x) and
         x = where(transfer, x0, x) in the INT domain.

The SRAM layout follows the paper's Eq. 2-4: INT holds x and x0 (2*B*L),
vector SRAM holds the logits block or chunk plus 3*B*L map elements.

Usage: python method/dplena_compiler.py [--workloads data/workloads.json]
                                        [--out checkpoints/method]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MASK_ID = -1
FORMAT = "npu-sampling-isa/1"


def aff(c: int = 0, **terms: int) -> dict:
    out = {"c": int(c)}
    out.update({k: int(v) for k, v in terms.items() if v})
    return out


def shift(a: dict, delta: int) -> dict:
    b = dict(a)
    b["c"] = b.get("c", 0) + delta
    return b


def loop(var: str, n: int, body: list) -> list:
    if n <= 0:
        return []
    if n == 1:  # substitute var = 0
        return [_subst(ins, var) for ins in body]
    return [{"op": "LOOP", "var": var, "n": n, "body": body}]


def _subst(ins, var):
    if isinstance(ins, dict):
        if ins.get("op") == "LOOP":
            return {**ins, "body": [_subst(x, var) for x in ins["body"]]}
        return {k: (_drop(v, var) if isinstance(v, dict) else v) for k, v in ins.items()}
    return ins


def _drop(a: dict, var: str) -> dict:
    return {k: v for k, v in a.items() if k != var}


def groups(n_elems: int, vlen: int, body) -> list:
    """Emit body(offset_affine, n) over ceil(n_elems / vlen) vector groups."""
    full, tail = divmod(n_elems, vlen)
    out = loop("i", full, body(aff(i=vlen), vlen))
    if tail:
        out += body(aff(full * vlen), tail)
    return out


# ---------------------------------------------------------------------------
# Phases 3 and 4 (shared by both modes)
# ---------------------------------------------------------------------------
def phase34(w: dict, k: int, conf_v: int, elig_v: int, tmask_v: int) -> list:
    L, BL = w["length"], w["batch"] * w["length"]
    conf, elig, tm = aff(conf_v, b=L), aff(elig_v, b=L), aff(tmask_v, b=L)
    x, x0 = aff(0, b=L), aff(BL, b=L)
    return [
        {"op": "S_MAP_V_FP", "dst": conf, "src": aff(b=L), "n": L},
        {"op": "I_EQ_MASK", "dst": elig, "src": x, "n": L, "imm": MASK_ID},
        {"op": "V_TOPK_MASK", "dst": tm, "conf": conf, "elig": elig, "n": L, "k": k},
        {"op": "V_SELECT_INT", "dst": x0, "mask": elig, "a": x0, "b": x, "n": L},
        {"op": "V_SELECT_INT", "dst": x, "mask": tm, "a": x0, "b": x, "n": L},
    ]


def phase2(w: dict) -> list:
    BL, L = w["batch"] * w["length"], w["length"]
    return [
        {"op": "S_RECIP_F", "fd": "f2", "fa": "f1"},
        {"op": "S_ST_FP", "fs": "f2", "addr": aff(b=L, l=1)},
        {"op": "S_ST_INT", "gs": "g0", "addr": aff(BL, b=L, l=1)},
    ]


# ---------------------------------------------------------------------------
# Performance mode: the whole L x V block of one batch is resident (R = 1)
# ---------------------------------------------------------------------------
def performance_step(w: dict, k: int) -> list:
    B, L, V, vlen = w["batch"], w["length"], w["vocab"], w["vlen"]
    conf_v = L * V
    elig_v = conf_v + B * L
    tmask_v = elig_v + B * L

    def max_idx(off, n):
        return [{"op": "V_RED_MAX_IDX", "fd": "f0", "gd": "g0",
                 "src": {**off, "l": V}, "n": n, "idx": off}]

    def exp_sum(off, n):
        src = {**off, "l": V}
        return [{"op": "V_EXP_VF", "dst": src, "src": src, "fs": "f0", "n": n},
                {"op": "V_RED_SUM", "fd": "f1", "src": src, "n": n}]

    row = ([{"op": "S_MOVI_F", "fd": "f0", "imm": "-inf"},
            {"op": "S_MOVI_I", "gd": "g0", "imm": 0}]
           + groups(V, vlen, max_idx)
           + [{"op": "S_MOVI_F", "fd": "f1", "imm": 0.0}]
           + groups(V, vlen, exp_sum)
           + phase2(w))
    batch = ([{"op": "H_PREFETCH_V", "dst": 0, "src": aff(b=L * V), "n": L * V}]
             + loop("l", L, row)
             + phase34(w, k, conf_v, elig_v, tmask_v))
    return loop("b", B, batch)


# ---------------------------------------------------------------------------
# Edge mode: vocabulary streamed in V_chunk pieces, Stable-Max merged online
# ---------------------------------------------------------------------------
def edge_chunk(w: dict, hbm_off: dict, idx_off: dict, n: int) -> list:
    vlen = w["vlen"]

    def max_idx(off, m):
        return [{"op": "V_RED_MAX_IDX", "fd": "f0", "gd": "g0", "src": off, "n": m,
                 "idx": {**idx_off, **{kk: vv for kk, vv in off.items() if kk != "c"},
                         "c": idx_off.get("c", 0) + off.get("c", 0)}}]

    def exp_sum(off, m):
        return [{"op": "V_EXP_VF", "dst": off, "src": off, "fs": "f0", "n": m},
                {"op": "V_RED_SUM", "fd": "f1", "src": off, "n": m}]

    return ([{"op": "H_PREFETCH_V", "dst": 0, "src": hbm_off, "n": n},
             {"op": "S_MOV_F", "fd": "f3", "fa": "f0"}]
            + groups(n, vlen, max_idx)
            + [{"op": "S_SUB_F", "fd": "f4", "fa": "f3", "fb": "f0"},
               {"op": "S_EXP_F", "fd": "f4", "fa": "f4"},
               {"op": "S_MUL_F", "fd": "f1", "fa": "f1", "fb": "f4"}]
            + groups(n, vlen, exp_sum))


def edge_step(w: dict, k: int) -> list:
    B, L, V, C = w["batch"], w["length"], w["vocab"], w["vchunk"]
    conf_v = C
    elig_v = conf_v + B * L
    tmask_v = elig_v + B * L
    full, tail = divmod(V, C)
    row = [{"op": "S_MOVI_F", "fd": "f0", "imm": "-inf"},
           {"op": "S_MOVI_I", "gd": "g0", "imm": 0},
           {"op": "S_MOVI_F", "fd": "f1", "imm": 0.0}]
    row += loop("r", full, edge_chunk(w, aff(b=L * V, l=V, r=C), aff(r=C), C))
    if tail:
        row += edge_chunk(w, aff(full * C, b=L * V, l=V), aff(full * C), tail)
    row += phase2(w)
    batch = loop("l", L, row) + phase34(w, k, conf_v, elig_v, tmask_v)
    return loop("b", B, batch)


def compile_workload(w: dict) -> dict:
    step = performance_step if w["mode"] == "performance" else edge_step
    return {"format": FORMAT, "workload": w["name"],
            "steps": [step(w, k) for k in w["transfer_schedule"]]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", default="data/workloads.json")
    parser.add_argument("--out", default="checkpoints/method")
    args = parser.parse_args()
    spec = json.loads(Path(args.workloads).read_text(encoding="utf-8"))
    for split in ("train", "test"):
        out = Path(args.out) / split
        out.mkdir(parents=True, exist_ok=True)
        for w in spec[split]:
            (out / f"{w['name']}.json").write_text(json.dumps(compile_workload(w)), encoding="utf-8")
        print(f"wrote {len(spec[split])} {split} programs to {out}")


if __name__ == "__main__":
    main()
