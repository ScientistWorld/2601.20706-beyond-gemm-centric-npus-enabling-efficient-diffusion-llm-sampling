#!/usr/bin/env python3
"""Baseline: the standard software softmax sampler on the same NPU.

This is Algorithm 1, Method 1 of the paper ("PyTorch-like"), without the
fused max-index primitive:
    max_idx <- argmax(logits)     (a max pass, then a search pass)
    p       <- softmax(logits)    (exp + sum pass, then a normalisation pass)
    x0_p    <- p[max_idx]         (read as max(p))
In edge mode every pass streams the vocabulary from HBM again, because the
global maximum (and later the global sum) is needed before the next pass.
Top-k selection and the masked update use the same phase-3/4 instructions
as the reference, so the comparison isolates the confidence/token path.

Usage: python baseline/softmax_compiler.py [--out checkpoints/baseline_softmax]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MASK_ID = -1
FORMAT = "npu-sampling-isa/1"
INT_MAX = 2**31 - 1


def aff(c: int = 0, **terms: int) -> dict:
    out = {"c": int(c)}
    out.update({k: int(v) for k, v in terms.items() if v})
    return out


def add(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def loop(var: str, n: int, body: list) -> list:
    if n <= 0:
        return []
    return [{"op": "LOOP", "var": var, "n": n, "body": body}]


def groups(n_elems: int, vlen: int, body) -> list:
    full, tail = divmod(n_elems, vlen)
    out = loop("i", full, body(aff(i=vlen), vlen))
    if tail:
        out += body(aff(full * vlen), tail)
    return out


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


def stores(w: dict) -> list:
    BL, L = w["batch"] * w["length"], w["length"]
    return [{"op": "S_ST_FP", "fs": "f3", "addr": aff(b=L, l=1)},
            {"op": "S_ST_INT", "gs": "g0", "addr": aff(BL, b=L, l=1)}]


# Per-group bodies.  `base` is the vector-SRAM address of the data, `idx` the
# vocabulary index of its first element.
def b_max(base, idx, n):
    return [{"op": "V_RED_MAX", "fd": "f0", "src": base, "n": n}]


def b_argeq(base, idx, n):
    return [{"op": "V_RED_ARGEQ", "gd": "g0", "fs": "f0", "src": base, "n": n, "idx": idx}]


def b_expsum(base, idx, n):
    return [{"op": "V_EXP_VF", "dst": base, "src": base, "fs": "f0", "n": n},
            {"op": "V_RED_SUM", "fd": "f1", "src": base, "n": n}]


def b_norm_max(base, idx, n):
    return [{"op": "V_MUL_VF", "dst": base, "src": base, "fs": "f2", "n": n},
            {"op": "V_RED_MAX", "fd": "f3", "src": base, "n": n}]


def b_exp_norm_max(base, idx, n):
    return b_expsum(base, idx, n)[:1] + b_norm_max(base, idx, n)


INIT = [{"op": "S_MOVI_F", "fd": "f0", "imm": "-inf"},
        {"op": "S_MOVI_I", "gd": "g0", "imm": INT_MAX},
        {"op": "S_MOVI_F", "fd": "f1", "imm": 0.0},
        {"op": "S_MOVI_F", "fd": "f3", "imm": "-inf"}]
RECIP = [{"op": "S_RECIP_F", "fd": "f2", "fa": "f1"}]


def performance_step(w: dict, k: int) -> list:
    B, L, V, vlen = w["batch"], w["length"], w["vocab"], w["vlen"]
    conf_v = L * V
    elig_v, tmask_v = conf_v + B * L, conf_v + 2 * B * L

    def over_row(body):
        return groups(V, vlen, lambda off, n: body(add(off, {"l": V}), off, n))

    row = (INIT + over_row(b_max) + over_row(b_argeq) + over_row(b_expsum) + RECIP
           + over_row(b_norm_max) + stores(w))
    batch = ([{"op": "H_PREFETCH_V", "dst": 0, "src": aff(b=L * V), "n": L * V}]
             + loop("l", L, row) + phase34(w, k, conf_v, elig_v, tmask_v))
    return loop("b", B, batch)


def edge_step(w: dict, k: int) -> list:
    B, L, V, C, vlen = w["batch"], w["length"], w["vocab"], w["vchunk"], w["vlen"]
    conf_v = C
    elig_v, tmask_v = conf_v + B * L, conf_v + 2 * B * L
    full, tail = divmod(V, C)

    def stream(body):
        """One full HBM pass over the row, chunk by chunk."""
        def chunk(hbm, idx0, n):
            return ([{"op": "H_PREFETCH_V", "dst": 0, "src": hbm, "n": n}]
                    + groups(n, vlen, lambda off, m: body(off, add(idx0, off), m)))
        out = loop("r", full, chunk(aff(b=L * V, l=V, r=C), aff(r=C), C))
        if tail:
            out += chunk(aff(full * C, b=L * V, l=V), aff(full * C), tail)
        return out

    row = (INIT + stream(b_max) + stream(b_argeq) + stream(b_expsum) + RECIP
           + stream(b_exp_norm_max) + stores(w))
    batch = loop("l", L, row) + phase34(w, k, conf_v, elig_v, tmask_v)
    return loop("b", B, batch)


def compile_workload(w: dict) -> dict:
    step = performance_step if w["mode"] == "performance" else edge_step
    return {"format": FORMAT, "workload": w["name"],
            "steps": [step(w, k) for k in w["transfer_schedule"]]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", default="data/workloads.json")
    parser.add_argument("--out", default="checkpoints/baseline_softmax")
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
