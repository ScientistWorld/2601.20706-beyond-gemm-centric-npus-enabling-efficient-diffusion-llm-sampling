"""Genuinely better schedules of the same d-PLENA sampling maths (for the
hardening check).  Same machine, same instructions, same Stable-Max algebra:

  rowstream  - performance mode: rows are prefetched D rows ahead into a ring
               of row buffers instead of one blocking whole-block preload;
               edge mode: the chunk budget is split into NB slots and the
               vocabulary is streamed with NB-1 transfers in flight (the
               per-batch map area is reused, which frees SRAM for the slots).
  pipelined  - rowstream + 4 independent max-index accumulators (merged with
               S_MAXIDX_F) and 4 interleaved exp/sum accumulators, which
               removes most reduction-latency stalls.

compile_workload(w, mode="rowstream"|"pipelined").
"""

from __future__ import annotations

MASK_ID = -1
FORMAT = "npu-sampling-isa/1"
ACC_MAX = [("f0", "g0"), ("f5", "g5"), ("f6", "g6"), ("f7", "g7")]
ACC_SUM = ["f1", "f8", "f9", "f10"]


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


# ---------------------------------------------------------------------------
# Stable-Max passes over n elements at vector address `base` (affine) whose
# first element has vocabulary index `idx` (affine).
# ---------------------------------------------------------------------------
def pass_max(base, idx, n, vlen, accs):
    full, tail = divmod(n, vlen)
    out = []
    a = len(accs)
    if a > 1 and full >= a:
        out += [{"op": "S_MOVI_F", "fd": f, "imm": "-inf"} for f, _ in accs[1:]]
        out += [{"op": "S_MOVI_I", "gd": g, "imm": 0} for _, g in accs[1:]]
        blocks, rem = divmod(full, a)
        body = []
        for j, (f, g) in enumerate(accs):
            off = aff(j * vlen, u=a * vlen)
            body.append({"op": "V_RED_MAX_IDX", "fd": f, "gd": g, "src": add(base, off), "n": vlen,
                         "idx": add(idx, off)})
        out += loop("u", blocks, body)
        for j in range(rem):
            off = aff((blocks * a + j) * vlen)
            f, g = accs[j]
            out.append({"op": "V_RED_MAX_IDX", "fd": f, "gd": g, "src": add(base, off), "n": vlen,
                        "idx": add(idx, off)})
        merge = [{"op": "S_MAXIDX_F", "fd": "f0", "gd": "g0", "fa": f, "ga": g} for f, g in accs[1:]]
    else:
        out += loop("u", full, [{"op": "V_RED_MAX_IDX", "fd": "f0", "gd": "g0",
                                 "src": add(base, aff(u=vlen)), "n": vlen, "idx": add(idx, aff(u=vlen))}])
        merge = []
    if tail:
        off = aff(full * vlen)
        out.append({"op": "V_RED_MAX_IDX", "fd": "f0", "gd": "g0", "src": add(base, off), "n": tail,
                    "idx": add(idx, off)})
    return out + merge


def pass_expsum(base, n, vlen, sums):
    full, tail = divmod(n, vlen)
    out = []
    a = len(sums)
    if a > 1 and full >= a:
        out += [{"op": "S_MOVI_F", "fd": s, "imm": 0.0} for s in sums[1:]]
        blocks, rem = divmod(full, a)
        body = []
        for j in range(a):
            src = add(base, aff(j * vlen, v=a * vlen))
            body.append({"op": "V_EXP_VF", "dst": src, "src": src, "fs": "f0", "n": vlen})
        for j, s in enumerate(sums):
            src = add(base, aff(j * vlen, v=a * vlen))
            body.append({"op": "V_RED_SUM", "fd": s, "src": src, "n": vlen})
        out += loop("v", blocks, body)
        for j in range(rem):
            src = add(base, aff((blocks * a + j) * vlen))
            out += [{"op": "V_EXP_VF", "dst": src, "src": src, "fs": "f0", "n": vlen},
                    {"op": "V_RED_SUM", "fd": sums[j], "src": src, "n": vlen}]
        merge = [{"op": "S_ADD_F", "fd": "f1", "fa": "f1", "fb": s} for s in sums[1:]]
    else:
        src = add(base, aff(v=vlen))
        out += loop("v", full, [{"op": "V_EXP_VF", "dst": src, "src": src, "fs": "f0", "n": vlen},
                                {"op": "V_RED_SUM", "fd": "f1", "src": src, "n": vlen}])
        merge = []
    if tail:
        src = add(base, aff(full * vlen))
        out += [{"op": "V_EXP_VF", "dst": src, "src": src, "fs": "f0", "n": tail},
                {"op": "V_RED_SUM", "fd": "f1", "src": src, "n": tail}]
    return out + merge


def phase34(w, k, conf_v, elig_v, tmask_v, per_batch):
    L, BL = w["length"], w["batch"] * w["length"]
    s = L if per_batch else 0
    conf, elig, tm = aff(conf_v, b=s), aff(elig_v, b=s), aff(tmask_v, b=s)
    x, x0 = aff(0, b=L), aff(BL, b=L)
    return [
        {"op": "S_MAP_V_FP", "dst": conf, "src": aff(b=L), "n": L},
        {"op": "I_EQ_MASK", "dst": elig, "src": x, "n": L, "imm": MASK_ID},
        {"op": "V_TOPK_MASK", "dst": tm, "conf": conf, "elig": elig, "n": L, "k": k},
        {"op": "V_SELECT_INT", "dst": x0, "mask": elig, "a": x0, "b": x, "n": L},
        {"op": "V_SELECT_INT", "dst": x, "mask": tm, "a": x0, "b": x, "n": L},
    ]


def store(w, lpos):
    BL, L = w["batch"] * w["length"], w["length"]
    return [{"op": "S_RECIP_F", "fd": "f2", "fa": "f1"},
            {"op": "S_ST_FP", "fs": "f2", "addr": add(aff(b=L), lpos)},
            {"op": "S_ST_INT", "gs": "g0", "addr": add(aff(BL, b=L), lpos)}]


# ---------------------------------------------------------------------------
# Performance mode: ring of D row buffers, prefetch D-1 rows ahead
# ---------------------------------------------------------------------------
def performance_step(w, k, accs, sums, D=4):
    B, L, V, vlen = w["batch"], w["length"], w["vocab"], w["vlen"]
    assert L % D == 0
    conf_v = D * V
    elig_v, tmask_v = conf_v + B * L, conf_v + 2 * B * L

    def row(slot, lpos):
        base = aff(slot * V)
        return ([{"op": "S_MOVI_F", "fd": "f0", "imm": "-inf"}, {"op": "S_MOVI_I", "gd": "g0", "imm": 0},
                 {"op": "S_MOVI_F", "fd": "f1", "imm": 0.0}]
                + pass_max(base, aff(), V, vlen, accs) + pass_expsum(base, V, vlen, sums) + store(w, lpos))

    def prefetch(slot, lrow):
        return [{"op": "H_PREFETCH_V", "dst": slot * V, "src": add(aff(b=L * V), {k2: v * V for k2, v in lrow.items()}),
                 "n": V}]

    batch = []
    for j in range(D - 1):
        batch += prefetch(j, aff(j))
    block = []
    for d in range(D):
        block += prefetch((d + D - 1) % D, aff(d + D - 1, j=D))
        block += row(d, aff(d, j=D))
    batch += loop("j", L // D - 1, block)
    last = L - D
    for d in range(D):
        if last + d + D - 1 < L:
            batch += prefetch((d + D - 1) % D, aff(last + d + D - 1))
        batch += row(d, aff(last + d))
    batch += phase34(w, k, conf_v, elig_v, tmask_v, per_batch=True)
    return loop("b", B, batch)


# ---------------------------------------------------------------------------
# Edge mode: NB slots of S elements, NB-1 transfers in flight, maps reused
# ---------------------------------------------------------------------------
def edge_step(w, k, accs, sums):
    B, L, V, C, vlen = w["batch"], w["length"], w["vocab"], w["vchunk"], w["vlen"]
    room = w["cap_vector"] - 3 * L
    S = min(C, (room // 2) // vlen * vlen)
    NB = max(2, min(8, room // S))
    conf_v = NB * S
    elig_v, tmask_v = conf_v + L, conf_v + 2 * L
    pieces = [(o, min(S, V - o)) for o in range(0, V, S)]

    def prefetch(c):
        o, n = pieces[c]
        return [{"op": "H_PREFETCH_V", "dst": (c % NB) * S, "src": aff(o, b=L * V, l=V), "n": n}]

    row = [{"op": "S_MOVI_F", "fd": "f0", "imm": "-inf"}, {"op": "S_MOVI_I", "gd": "g0", "imm": 0},
           {"op": "S_MOVI_F", "fd": "f1", "imm": 0.0}]
    for c in range(min(NB - 1, len(pieces))):
        row += prefetch(c)
    for c, (o, n) in enumerate(pieces):
        if c + NB - 1 < len(pieces):
            row += prefetch(c + NB - 1)
        base = aff((c % NB) * S)
        row += [{"op": "S_MOV_F", "fd": "f3", "fa": "f0"}]
        row += pass_max(base, aff(o), n, vlen, accs)
        row += [{"op": "S_SUB_F", "fd": "f4", "fa": "f3", "fb": "f0"},
                {"op": "S_EXP_F", "fd": "f4", "fa": "f4"},
                {"op": "S_MUL_F", "fd": "f1", "fa": "f1", "fb": "f4"}]
        row += pass_expsum(base, n, vlen, sums)
    row += store(w, aff(l=1))
    batch = loop("l", L, row) + phase34(w, k, conf_v, elig_v, tmask_v, per_batch=False)
    return loop("b", B, batch)


def compile_workload(w: dict, mode: str = "rowstream") -> dict:
    accs = ACC_MAX if mode == "pipelined" else ACC_MAX[:1]
    sums = ACC_SUM if mode == "pipelined" else ACC_SUM[:1]
    if w["mode"] == "performance":
        steps = [performance_step(w, k, accs, sums) for k in w["transfer_schedule"]]
    else:
        steps = [edge_step(w, k, accs, sums) for k in w["transfer_schedule"]]
    return {"format": FORMAT, "workload": w["name"], "steps": steps}
