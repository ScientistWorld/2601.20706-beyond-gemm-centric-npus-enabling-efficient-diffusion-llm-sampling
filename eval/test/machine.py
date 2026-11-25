"""Gym-owned NPU machine model for diffusion-LLM sampling kernels.

A submission is a *program* for this machine (see data/ISA.md).  This module
validates the program, executes it functionally on logits the evaluator
supplies, and computes every timing, footprint and hardware-cost number
itself.  Nothing a method writes besides its program is read.

Execution model
---------------
* 1 GHz clock.  In-order, single-issue front end: at most one instruction
  issues per cycle and an instruction issues only after every earlier one.
* Functional units: VEC (vector reductions/elementwise, pipelined, one
  instruction per cycle), SFP / SINT / LSU (scalar, pipelined), MAP, IVEC,
  TOPK (non-pipelined), DMA (HBM -> vector SRAM; occupancy = setup +
  bytes / bandwidth, data lands HBM_LATENCY cycles later).
* Scoreboard: an instruction waits until its unit is free and until every
  register and SRAM line it reads or writes has been produced (RAW/WAW).
  Reads happen at issue, so in-order issue makes WAR hazards impossible.
* Timing is a function of the instruction stream only: there are no
  data-dependent branches or addresses.
* Latency of a denoising step is its makespan; a workload's latency is the
  sum over its steps (the transformer runs between steps and is excluded).
* Cycle stack (Table III style): every cycle of the makespan is attributed
  to one category (vector / memory / scalar / other).  The gap between two
  issues goes to the producer that blocked the instruction (or to the
  instruction itself when its unit was busy); the drain after the last
  issue goes to the last instruction to finish.  Categories sum to total.
"""

from __future__ import annotations

import math
import struct

try:  # numpy is used for every real run; the fallback is for tiny local checks
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

# ---------------------------------------------------------------------------
# Machine constants (fixed by the gym)
# ---------------------------------------------------------------------------
CLOCK_HZ = 1_000_000_000
HBM_BYTES_PER_CYCLE = 170.0      # effective HBM2e streaming bandwidth (B/cycle)
HBM_LATENCY = 100                # cycles from DMA issue-complete to data in SRAM
DMA_SETUP = 8                    # DMA descriptor cost per H_PREFETCH_V
MX_BLOCK = 32                    # MXFP8: 32 one-byte elements + 1 shared scale byte
MASK_ID = -1
LOOP_SETUP = 2                   # front-end cycles per loop entry (iterations are free)
K_MAX = 64                       # comparators in the top-k unit
INT_LANES = 64                   # lanes of the integer vector path
MAX_DMA_ELEMS = 1 << 24
MAX_DYN_INSTR = 12_000_000       # per workload (all steps); ~5x the slowest baseline
MAX_STATIC_NODES = 2_000_000     # per workload (all steps)
MAX_LOOP_DEPTH = 8
NUM_FREGS = 32
NUM_GREGS = 32
VLINE = 32                       # hazard-tracking granularity of vector SRAM
SLINE = 8                        # ... of FP / INT SRAM

VECTOR, MEMORY, SCALAR, OTHER = 0, 1, 2, 3
CATEGORY_NAMES = ("vector", "memory", "scalar", "other")


def reduction_latency(vlen: int) -> int:
    """Reduction-tree latency: two tree levels per cycle plus read/write."""
    return 2 + math.ceil(math.log2(vlen) / 2)


ELEMWISE_LATENCY = {"V_EXP_VF": 6, "V_SUB_VF": 3, "V_MUL_VF": 3}
SCALAR_LATENCY = {
    "S_MOVI_F": 1, "S_MOV_F": 1, "S_ADD_F": 3, "S_SUB_F": 3, "S_MUL_F": 3,
    "S_MAX_F": 3, "S_MAXIDX_F": 2, "S_EXP_F": 8, "S_RECIP_F": 8,
    "S_MOVI_I": 1, "S_ADDI_I": 1,
    "S_ST_FP": 2, "S_LD_FP": 2, "S_ST_INT": 2, "S_LD_INT": 2,
}


def dma_bytes(n: int) -> int:
    """HBM bytes for n MXFP8 logits (element bytes + one scale byte per block)."""
    return n + -(-n // MX_BLOCK)


def dma_occupancy(n: int) -> int:
    return DMA_SETUP + math.ceil(dma_bytes(n) / HBM_BYTES_PER_CYCLE)


# ---------------------------------------------------------------------------
# Hardware-cost model (post-synthesis style, 7 nm, 1 GHz).  A unit is
# instantiated when the Table II program uses any instruction that needs it.
# ---------------------------------------------------------------------------
LANE_AREA_MM2 = {            # per vector lane
    "max_idx_tree": 0.000300,
    "max_tree": 0.000180,
    "argeq_tree": 0.000200,
    "sum_tree": 0.000408,
    "exp_lanes": 0.000720,
    "fma_lanes": 0.000250,
}
FIXED_AREA_MM2 = {"topk_unit": 0.0015, "int_lanes": 0.0008, "map_path": 0.0004}
SCALAR_AREA_UM2 = {"sfp_alu": 260.0, "sfp_transcendental": 290.0, "sint_alu": 111.0}
POWER_MW_PER_MM2 = 520.6

OP_UNIT_HW = {
    "V_RED_MAX_IDX": "max_idx_tree", "V_RED_MAX": "max_tree", "V_RED_ARGEQ": "argeq_tree",
    "V_RED_SUM": "sum_tree", "V_EXP_VF": "exp_lanes", "V_SUB_VF": "fma_lanes",
    "V_MUL_VF": "fma_lanes", "V_TOPK_MASK": "topk_unit", "I_EQ_MASK": "int_lanes",
    "V_SELECT_INT": "int_lanes", "S_MAP_V_FP": "map_path",
    "S_MOVI_F": "sfp_alu", "S_MOV_F": "sfp_alu", "S_ADD_F": "sfp_alu", "S_SUB_F": "sfp_alu",
    "S_MUL_F": "sfp_alu", "S_MAX_F": "sfp_alu", "S_MAXIDX_F": "sfp_alu",
    "S_ST_FP": "sfp_alu", "S_LD_FP": "sfp_alu",
    "S_EXP_F": "sfp_transcendental", "S_RECIP_F": "sfp_transcendental",
    "S_MOVI_I": "sint_alu", "S_ADDI_I": "sint_alu", "S_ST_INT": "sint_alu", "S_LD_INT": "sint_alu",
}


def hardware_cost(ops_used: set[str], vlen: int) -> dict[str, float]:
    hw = {OP_UNIT_HW[op] for op in ops_used if op in OP_UNIT_HW}
    if "max_idx_tree" in hw:
        hw.discard("max_tree")  # the max-index tree also serves plain max
    vector = sum(LANE_AREA_MM2[u] for u in hw if u in LANE_AREA_MM2) * vlen
    vector += sum(FIXED_AREA_MM2[u] for u in hw if u in FIXED_AREA_MM2)
    scalar = sum(SCALAR_AREA_UM2[u] for u in hw if u in SCALAR_AREA_UM2)
    power = POWER_MW_PER_MM2 * (vector + scalar * 1e-6)
    return {"vector_area_mm2": vector, "scalar_area_um2": scalar, "total_power_mW": power}


def worst_hardware_cost(vlen: int) -> dict[str, float]:
    every = set(OP_UNIT_HW)
    every.discard("V_RED_MAX_IDX")
    worst = hardware_cost(every | {"V_RED_MAX_IDX"}, vlen)
    worst["vector_area_mm2"] += LANE_AREA_MM2["max_tree"] * vlen
    worst["total_power_mW"] = POWER_MW_PER_MM2 * (worst["vector_area_mm2"] + worst["scalar_area_um2"] * 1e-6)
    return worst


# ---------------------------------------------------------------------------
# Numerics helpers
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    if np is not None:
        return float(np.float32(x))
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def bf16_scalar(x: float) -> float:
    x = f32(x)
    if math.isnan(x) or math.isinf(x):
        return x
    u = struct.unpack("I", struct.pack("f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("f", struct.pack("I", u & 0xFFFFFFFF))[0]


def bf16_array(a):
    """Round a float32 numpy array to BF16 (round-to-nearest-even)."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    out = r.view(np.float32)
    special = ~np.isfinite(a)
    if special.any():
        out = out.copy()
        out[special] = a[special]
    return out


def _wrap_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


class MachineError(Exception):
    """The program is malformed or violates a machine constraint."""


# ---------------------------------------------------------------------------
# Hazard tracking
# ---------------------------------------------------------------------------
class _Lines:
    def __init__(self, n_elems: int, line: int):
        self.line = line
        n = n_elems // line + 2
        if np is not None:
            self.ready = np.zeros(n, dtype=np.int64)
            self.cat = np.zeros(n, dtype=np.int8)
        else:
            self.ready = [0] * n
            self.cat = [0] * n

    def reset(self):
        if np is not None:
            self.ready[:] = 0
        else:
            self.ready = [0] * len(self.ready)

    def max_ready(self, a: int, b: int) -> tuple[int, int]:
        la = a // self.line
        lb = (b - 1) // self.line + 1
        if lb - la == 1:
            return int(self.ready[la]), int(self.cat[la])
        if np is not None:
            seg = self.ready[la:lb]
            i = int(seg.argmax())
            return int(seg[i]), int(self.cat[la + i])
        best, bi = -1, la
        for i in range(la, lb):
            if self.ready[i] > best:
                best, bi = self.ready[i], i
        return best, self.cat[bi]

    def set(self, a: int, b: int, t: int, c: int):
        la = a // self.line
        lb = (b - 1) // self.line + 1
        if np is not None:
            self.ready[la:lb] = t
            self.cat[la:lb] = c
        else:
            for i in range(la, lb):
                self.ready[i] = t
                self.cat[i] = c


# ---------------------------------------------------------------------------
# Program compilation (validation + conversion to tuples)
# ---------------------------------------------------------------------------
_FREG = {f"f{i}": i for i in range(NUM_FREGS)}
_GREG = {f"g{i}": i for i in range(NUM_GREGS)}

SCHEMA = {
    "S_MOVI_F": (("fd", "F"), ("imm", "fimm")),
    "S_MOV_F": (("fd", "F"), ("fa", "F")),
    "S_ADD_F": (("fd", "F"), ("fa", "F"), ("fb", "F")),
    "S_SUB_F": (("fd", "F"), ("fa", "F"), ("fb", "F")),
    "S_MUL_F": (("fd", "F"), ("fa", "F"), ("fb", "F")),
    "S_MAX_F": (("fd", "F"), ("fa", "F"), ("fb", "F")),
    "S_EXP_F": (("fd", "F"), ("fa", "F")),
    "S_RECIP_F": (("fd", "F"), ("fa", "F")),
    "S_MAXIDX_F": (("fd", "F"), ("gd", "G"), ("fa", "F"), ("ga", "G")),
    "S_MOVI_I": (("gd", "G"), ("imm", "iimm")),
    "S_ADDI_I": (("gd", "G"), ("ga", "G"), ("imm", "iimm")),
    "S_ST_FP": (("fs", "F"), ("addr", "aff")),
    "S_LD_FP": (("fd", "F"), ("addr", "aff")),
    "S_ST_INT": (("gs", "G"), ("addr", "aff")),
    "S_LD_INT": (("gd", "G"), ("addr", "aff")),
    "V_RED_MAX": (("fd", "F"), ("src", "aff"), ("n", "vn")),
    "V_RED_MAX_IDX": (("fd", "F"), ("gd", "G"), ("src", "aff"), ("n", "vn"), ("idx", "aff")),
    "V_RED_ARGEQ": (("gd", "G"), ("fs", "F"), ("src", "aff"), ("n", "vn"), ("idx", "aff")),
    "V_RED_SUM": (("fd", "F"), ("src", "aff"), ("n", "vn")),
    "V_EXP_VF": (("dst", "aff"), ("src", "aff"), ("fs", "F"), ("n", "vn")),
    "V_SUB_VF": (("dst", "aff"), ("src", "aff"), ("fs", "F"), ("n", "vn")),
    "V_MUL_VF": (("dst", "aff"), ("src", "aff"), ("fs", "F"), ("n", "vn")),
    "S_MAP_V_FP": (("dst", "aff"), ("src", "aff"), ("n", "vn")),
    "I_EQ_MASK": (("dst", "aff"), ("src", "aff"), ("n", "vn"), ("imm", "iimm")),
    "V_SELECT_INT": (("dst", "aff"), ("mask", "aff"), ("a", "aff"), ("b", "aff"), ("n", "vn")),
    "V_TOPK_MASK": (("dst", "aff"), ("conf", "aff"), ("elig", "aff"), ("n", "vn"), ("k", "kint")),
    "H_PREFETCH_V": (("dst", "aff"), ("src", "aff"), ("n", "dman")),
    "FENCE": (),
}
_VAR_OK = set("abcdefghijklmnopqrstuvwxyz0123456789_")
_INT_TYPES = (int,)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class _Compiler:
    def __init__(self, vlen: int):
        self.vlen = vlen
        self.nodes = 0
        self.ops_used: set[str] = set()

    def affine(self, e, scope: dict[str, int], where: str):
        if _is_int(e):
            return (int(e), ())
        if not isinstance(e, dict):
            raise MachineError(f"{where}: address/index must be an int or an affine dict")
        c = 0
        terms = []
        for key, coef in e.items():
            if not _is_int(coef):
                raise MachineError(f"{where}: affine coefficient for {key!r} must be an int")
            if key == "c":
                c += int(coef)
            elif key in scope:
                if coef:
                    terms.append((scope[key], int(coef)))
            else:
                raise MachineError(f"{where}: unknown loop variable {key!r}")
        return (c, tuple(terms))

    def block(self, instrs, scope: dict[str, int], depth: int, where: str):
        if not isinstance(instrs, list):
            raise MachineError(f"{where}: a block must be a list of instructions")
        out = []
        for j, ins in enumerate(instrs):
            w = f"{where}[{j}]"
            self.nodes += 1
            if self.nodes > MAX_STATIC_NODES:
                raise MachineError("program too large (static instruction count)")
            if not isinstance(ins, dict) or "op" not in ins:
                raise MachineError(f"{w}: instruction must be a dict with 'op'")
            op = ins["op"]
            if op == "LOOP":
                extra = set(ins) - {"op", "var", "n", "body"}
                if extra:
                    raise MachineError(f"{w}: unknown LOOP fields {sorted(extra)}")
                var = ins.get("var")
                n = ins.get("n")
                if not isinstance(var, str) or not var or not set(var) <= _VAR_OK or var == "c":
                    raise MachineError(f"{w}: bad loop variable name {var!r}")
                if var in scope:
                    raise MachineError(f"{w}: loop variable {var!r} shadows an outer loop")
                if not _is_int(n) or n < 0:
                    raise MachineError(f"{w}: loop count must be a non-negative int")
                if depth + 1 > MAX_LOOP_DEPTH:
                    raise MachineError(f"{w}: loops nested too deeply")
                inner = dict(scope)
                inner[var] = depth
                body = self.block(ins.get("body"), inner, depth + 1, f"{w}.body")
                out.append(("LOOP", depth, int(n), body))
                continue
            if op not in SCHEMA:
                raise MachineError(f"{w}: unknown op {op!r}")
            spec = SCHEMA[op]
            names = {name for name, _ in spec}
            extra = set(ins) - names - {"op"}
            if extra:
                raise MachineError(f"{w}: unknown fields {sorted(extra)} for {op}")
            args = []
            for name, kind in spec:
                if name not in ins:
                    raise MachineError(f"{w}: {op} needs field {name!r}")
                v = ins[name]
                if kind == "F":
                    if v not in _FREG:
                        raise MachineError(f"{w}: {name} must be an FP register f0..f{NUM_FREGS - 1}")
                    args.append(_FREG[v])
                elif kind == "G":
                    if v not in _GREG:
                        raise MachineError(f"{w}: {name} must be an INT register g0..g{NUM_GREGS - 1}")
                    args.append(_GREG[v])
                elif kind == "fimm":
                    if v in ("inf", "+inf"):
                        v = math.inf
                    elif v == "-inf":
                        v = -math.inf
                    if not isinstance(v, (int, float)) or isinstance(v, bool) or math.isnan(float(v)):
                        raise MachineError(f"{w}: {name} must be a number or '+inf'/'-inf'")
                    args.append(f32(float(v)))
                elif kind == "iimm":
                    if not _is_int(v) or not (-(1 << 31) <= v < (1 << 31)):
                        raise MachineError(f"{w}: {name} must be a 32-bit int")
                    args.append(int(v))
                elif kind == "aff":
                    args.append(self.affine(v, scope, f"{w}.{name}"))
                elif kind == "vn":
                    if not _is_int(v) or not (1 <= v <= self.vlen):
                        raise MachineError(f"{w}: {name} must be an int in [1, VLEN={self.vlen}]")
                    args.append(int(v))
                elif kind == "dman":
                    if not _is_int(v) or not (1 <= v <= MAX_DMA_ELEMS):
                        raise MachineError(f"{w}: {name} must be an int in [1, {MAX_DMA_ELEMS}]")
                    args.append(int(v))
                elif kind == "kint":
                    if not _is_int(v) or not (0 <= v <= K_MAX):
                        raise MachineError(f"{w}: {name} must be an int in [0, {K_MAX}]")
                    args.append(int(v))
                else:  # pragma: no cover
                    raise AssertionError(kind)
            if op == "V_TOPK_MASK" and args[4] > args[3]:
                raise MachineError(f"{w}: k must not exceed n")
            self.ops_used.add(op)
            out.append((op, tuple(args)))
        return out


def compile_program(program: dict, workload) -> tuple[list, set[str]]:
    """Validate a program for `workload`; return (compiled steps, ops used)."""
    if not isinstance(program, dict):
        raise MachineError("program must be a JSON object")
    steps = program.get("steps")
    if not isinstance(steps, list) or len(steps) != workload.steps:
        raise MachineError(f"program must have exactly {workload.steps} step programs under 'steps'")
    comp = _Compiler(workload.vlen)
    compiled = [comp.block(s, {}, 0, f"steps[{t}]") for t, s in enumerate(steps)]
    if sum(dynamic_count(c) for c in compiled) > MAX_DYN_INSTR:
        raise MachineError(f"program would execute more than {MAX_DYN_INSTR} instructions")
    return compiled, comp.ops_used


def dynamic_count(block) -> int:
    """Instructions a compiled block executes (loops have static trip counts)."""
    total = 0
    for node in block:
        if node[0] == "LOOP":
            total += node[2] * dynamic_count(node[3])
            if total > MAX_DYN_INSTR:
                return total
        else:
            total += 1
    return total


# ---------------------------------------------------------------------------
# The machine
# ---------------------------------------------------------------------------
_UNITS = ("VEC", "SFP", "SINT", "LSU", "MAP", "IVEC", "TOPK", "DMA")
_U = {u: i for i, u in enumerate(_UNITS)}


class Machine:
    """One workload's machine: memories, registers, and the timing model."""

    def __init__(self, workload):
        self.w = workload
        self.vlen = workload.vlen
        self.cap_v = workload.cap_vector
        self.cap_f = workload.cap_fp
        self.cap_i = workload.cap_int
        self.hbm_len = workload.batch * workload.length * workload.vocab
        self.red_lat = reduction_latency(self.vlen)
        if np is not None:
            self.V = np.zeros(self.cap_v, dtype=np.float32)
            self.F = np.zeros(self.cap_f, dtype=np.float32)
            self.I = np.zeros(self.cap_i, dtype=np.int64)
        else:
            self.V = [0.0] * self.cap_v
            self.F = [0.0] * self.cap_f
            self.I = [0] * self.cap_i
        self.H = None
        self.f = [0.0] * NUM_FREGS
        self.g = [0] * NUM_GREGS
        self.lines_v = _Lines(self.cap_v, VLINE)
        self.lines_f = _Lines(self.cap_f, SLINE)
        self.lines_i = _Lines(self.cap_i, SLINE)
        self.hw_v = 0
        self.hw_f = 0
        self.hw_i = 0
        self.dyn = 0
        self.total_cycles = 0
        self.stack_total = [0, 0, 0, 0]
        self.busy_total = [0] * len(_UNITS)
        self.hbm_bytes = 0
        self.vals = [0] * MAX_LOOP_DEPTH
        self._dispatch = {op: getattr(self, "_op_" + op) for op in SCHEMA}

    # -- state shared with the evaluator ---------------------------------
    def init_tokens(self, n: int):
        if n > self.cap_i:
            raise MachineError("INT SRAM too small for the token state")
        for i in range(n):
            self.I[i] = MASK_ID
        self.hw_i = max(self.hw_i, n)

    def read_tokens(self, n: int):
        if np is not None:
            return self.I[:n].copy()
        return list(self.I[:n])

    def read_conf(self, n: int):
        if n > self.cap_f:
            raise MachineError("FP SRAM too small for the confidence outputs")
        if np is not None:
            return self.F[:n].copy()
        return list(self.F[:n])

    # -- per-step timing state -------------------------------------------
    def _reset_timing(self):
        self.t_prev = -1
        self.t_end = 0
        self.end_cat = OTHER
        self.unit_free = [0] * len(_UNITS)
        self.rready = [0] * (NUM_FREGS + NUM_GREGS)
        self.rcat = [OTHER] * (NUM_FREGS + NUM_GREGS)
        self.lines_v.reset()
        self.lines_f.reset()
        self.lines_i.reset()
        self.stack = [0, 0, 0, 0]

    def run_step(self, compiled_step, hbm):
        self.H = hbm
        self._reset_timing()
        self._block(compiled_step)
        last = self.t_prev + 1
        makespan = max(self.t_end, last)
        self.stack[self.end_cat] += makespan - last
        self.total_cycles += makespan
        for i in range(4):
            self.stack_total[i] += self.stack[i]
        return makespan

    # -- interpreter -----------------------------------------------------
    def _block(self, block):
        vals = self.vals
        dispatch = self._dispatch
        for node in block:
            if node[0] == "LOOP":
                _, depth, n, body = node
                self.t_prev += LOOP_SETUP
                self.stack[OTHER] += LOOP_SETUP
                for it in range(n):
                    vals[depth] = it
                    self._block(body)
                continue
            self.dyn += 1
            if self.dyn > MAX_DYN_INSTR:
                raise MachineError("dynamic instruction budget exceeded")
            dispatch[node[0]](node[1])

    def _a(self, e):
        c, terms = e
        vals = self.vals
        for d, k in terms:
            c += k * vals[d]
        return c

    # -- bounds / footprint ----------------------------------------------
    def _rv(self, a, n):
        if a < 0 or a + n > self.cap_v:
            raise MachineError(f"vector SRAM access [{a}, {a + n}) outside capacity {self.cap_v}")
        if a + n > self.hw_v:
            self.hw_v = a + n

    def _rf(self, a, n):
        if a < 0 or a + n > self.cap_f:
            raise MachineError(f"FP SRAM access [{a}, {a + n}) outside capacity {self.cap_f}")
        if a + n > self.hw_f:
            self.hw_f = a + n

    def _ri(self, a, n):
        if a < 0 or a + n > self.cap_i:
            raise MachineError(f"INT SRAM access [{a}, {a + n}) outside capacity {self.cap_i}")
        if a + n > self.hw_i:
            self.hw_i = a + n

    # -- timing core -----------------------------------------------------
    def _issue(self, unit, cat, occ, lat, regs, mem_r, mem_w, wregs):
        """Schedule one instruction.  regs: all register ids read or written;
        wregs: register ids written; mem_r/mem_w: (lines, a, b) tuples."""
        t = self.t_prev + 1
        bind = -1
        uf = self.unit_free[unit]
        if uf > t:
            t = uf
        rready = self.rready
        for r in regs:
            rt = rready[r]
            if rt > t:
                t = rt
                bind = self.rcat[r]
        for trk, a, b in mem_r:
            rt, rc = trk.max_ready(a, b)
            if rt > t:
                t = rt
                bind = rc
        for trk, a, b in mem_w:
            rt, rc = trk.max_ready(a, b)
            if rt > t:
                t = rt
                bind = rc
        stall = t - self.t_prev
        if bind < 0:
            self.stack[cat] += stall
        else:
            self.stack[cat] += 1
            self.stack[bind] += stall - 1
        self.t_prev = t
        self.unit_free[unit] = t + occ
        self.busy_total[unit] += occ
        done = t + lat
        for r in wregs:
            rready[r] = done
            self.rcat[r] = cat
        for trk, a, b in mem_w:
            trk.set(a, b, done, cat)
        if done > self.t_end:
            self.t_end = done
            self.end_cat = cat
        return done

    # -- scalar FP -------------------------------------------------------
    def _sfp(self, op, regs, wregs):
        self._issue(_U["SFP"], SCALAR, 1, SCALAR_LATENCY[op], regs, (), (), wregs)

    def _op_S_MOVI_F(self, a):
        fd, imm = a
        self._sfp("S_MOVI_F", (fd,), (fd,))
        self.f[fd] = imm

    def _op_S_MOV_F(self, a):
        fd, fa = a
        self._sfp("S_MOV_F", (fd, fa), (fd,))
        self.f[fd] = self.f[fa]

    def _op_S_ADD_F(self, a):
        fd, fa, fb = a
        self._sfp("S_ADD_F", (fd, fa, fb), (fd,))
        self.f[fd] = f32(self.f[fa] + self.f[fb])

    def _op_S_SUB_F(self, a):
        fd, fa, fb = a
        self._sfp("S_SUB_F", (fd, fa, fb), (fd,))
        x, y = self.f[fa], self.f[fb]
        self.f[fd] = math.nan if (math.isinf(x) and math.isinf(y) and x == y) else f32(x - y)

    def _op_S_MUL_F(self, a):
        fd, fa, fb = a
        self._sfp("S_MUL_F", (fd, fa, fb), (fd,))
        x, y = self.f[fa], self.f[fb]
        if (x == 0.0 and math.isinf(y)) or (y == 0.0 and math.isinf(x)):
            self.f[fd] = math.nan
        else:
            self.f[fd] = f32(x * y)

    def _op_S_MAX_F(self, a):
        fd, fa, fb = a
        self._sfp("S_MAX_F", (fd, fa, fb), (fd,))
        self.f[fd] = max(self.f[fa], self.f[fb])

    def _op_S_EXP_F(self, a):
        fd, fa = a
        self._sfp("S_EXP_F", (fd, fa), (fd,))
        x = self.f[fa]
        try:
            self.f[fd] = f32(math.exp(x)) if not math.isnan(x) else math.nan
        except OverflowError:
            self.f[fd] = math.inf

    def _op_S_RECIP_F(self, a):
        fd, fa = a
        self._sfp("S_RECIP_F", (fd, fa), (fd,))
        x = self.f[fa]
        self.f[fd] = math.copysign(math.inf, x) if x == 0.0 else f32(1.0 / x)

    def _op_S_MAXIDX_F(self, a):
        fd, gd, fa, ga = a
        G = NUM_FREGS
        self._sfp("S_MAXIDX_F", (fd, fa, G + gd, G + ga), (fd, G + gd))
        va, ia = self.f[fa], self.g[ga]
        if va > self.f[fd] or (va == self.f[fd] and ia < self.g[gd]):
            self.f[fd] = va
            self.g[gd] = ia

    # -- scalar INT ------------------------------------------------------
    def _op_S_MOVI_I(self, a):
        gd, imm = a
        r = NUM_FREGS + gd
        self._issue(_U["SINT"], SCALAR, 1, 1, (r,), (), (), (r,))
        self.g[gd] = imm

    def _op_S_ADDI_I(self, a):
        gd, ga, imm = a
        r, s = NUM_FREGS + gd, NUM_FREGS + ga
        self._issue(_U["SINT"], SCALAR, 1, 1, (r, s), (), (), (r,))
        self.g[gd] = _wrap_i32(self.g[ga] + imm)

    # -- scalar memory ---------------------------------------------------
    def _op_S_ST_FP(self, a):
        fs, addr = a
        p = self._a(addr)
        self._rf(p, 1)
        self._issue(_U["LSU"], SCALAR, 1, 2, (fs,), (), ((self.lines_f, p, p + 1),), ())
        self.F[p] = bf16_scalar(self.f[fs])

    def _op_S_LD_FP(self, a):
        fd, addr = a
        p = self._a(addr)
        self._rf(p, 1)
        self._issue(_U["LSU"], SCALAR, 1, 2, (fd,), ((self.lines_f, p, p + 1),), (), (fd,))
        self.f[fd] = float(self.F[p])

    def _op_S_ST_INT(self, a):
        gs, addr = a
        p = self._a(addr)
        self._ri(p, 1)
        r = NUM_FREGS + gs
        self._issue(_U["LSU"], SCALAR, 1, 2, (r,), (), ((self.lines_i, p, p + 1),), ())
        self.I[p] = self.g[gs]

    def _op_S_LD_INT(self, a):
        gd, addr = a
        p = self._a(addr)
        self._ri(p, 1)
        r = NUM_FREGS + gd
        self._issue(_U["LSU"], SCALAR, 1, 2, (r,), ((self.lines_i, p, p + 1),), (), (r,))
        self.g[gd] = int(self.I[p])

    # -- vector reductions -----------------------------------------------
    def _op_V_RED_MAX(self, a):
        fd, src, n = a
        p = self._a(src)
        self._rv(p, n)
        self._issue(_U["VEC"], VECTOR, 1, self.red_lat, (fd,), ((self.lines_v, p, p + n),), (), (fd,))
        if np is not None:
            m = float(self.V[p:p + n].max())
        else:
            m = max(self.V[p:p + n])
        if m > self.f[fd]:
            self.f[fd] = m

    def _op_V_RED_MAX_IDX(self, a):
        fd, gd, src, n, idx = a
        p = self._a(src)
        base = self._a(idx)
        self._rv(p, n)
        G = NUM_FREGS + gd
        self._issue(_U["VEC"], VECTOR, 1, self.red_lat, (fd, G), ((self.lines_v, p, p + n),), (), (fd, G))
        if np is not None:
            seg = self.V[p:p + n]
            i = int(seg.argmax())
            m = float(seg[i])
        else:
            seg = self.V[p:p + n]
            m = max(seg)
            i = seg.index(m)
        j = _wrap_i32(base + i)
        if m > self.f[fd] or (m == self.f[fd] and j < self.g[gd]):
            self.f[fd] = m
            self.g[gd] = j

    def _op_V_RED_ARGEQ(self, a):
        gd, fs, src, n, idx = a
        p = self._a(src)
        base = self._a(idx)
        self._rv(p, n)
        G = NUM_FREGS + gd
        self._issue(_U["VEC"], VECTOR, 1, self.red_lat, (fs, G), ((self.lines_v, p, p + n),), (), (G,))
        target = self.f[fs]
        if np is not None:
            hit = self.V[p:p + n] == np.float32(target)
            i = int(hit.argmax())
            found = bool(hit[i])
        else:
            seg = self.V[p:p + n]
            found = target in seg
            i = seg.index(target) if found else 0
        if found:
            j = _wrap_i32(base + i)
            if j < self.g[gd]:
                self.g[gd] = j

    def _op_V_RED_SUM(self, a):
        fd, src, n = a
        p = self._a(src)
        self._rv(p, n)
        self._issue(_U["VEC"], VECTOR, 1, self.red_lat, (fd,), ((self.lines_v, p, p + n),), (), (fd,))
        if np is not None:
            s = float(np.float32(self.f[fd]) + self.V[p:p + n].sum(dtype=np.float32))
        else:
            s = f32(self.f[fd] + f32(sum(self.V[p:p + n])))
        self.f[fd] = s

    # -- vector elementwise ----------------------------------------------
    def _elementwise(self, op, a):
        dst, src, fs, n = a
        d = self._a(dst)
        s = self._a(src)
        self._rv(d, n)
        self._rv(s, n)
        self._issue(_U["VEC"], VECTOR, 1, ELEMWISE_LATENCY[op], (fs,),
                    ((self.lines_v, s, s + n),), ((self.lines_v, d, d + n),), ())
        return d, s, n, self.f[fs]

    def _op_V_EXP_VF(self, a):
        d, s, n, x = self._elementwise("V_EXP_VF", a)
        if np is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                self.V[d:d + n] = bf16_array(np.exp(self.V[s:s + n] - np.float32(x)))
        else:
            out = []
            for v in self.V[s:s + n]:
                try:
                    out.append(bf16_scalar(math.exp(f32(v - x))))
                except OverflowError:
                    out.append(math.inf)
            self.V[d:d + n] = out

    def _op_V_SUB_VF(self, a):
        d, s, n, x = self._elementwise("V_SUB_VF", a)
        if np is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                self.V[d:d + n] = bf16_array(self.V[s:s + n] - np.float32(x))
        else:
            self.V[d:d + n] = [bf16_scalar(v - x) for v in self.V[s:s + n]]

    def _op_V_MUL_VF(self, a):
        d, s, n, x = self._elementwise("V_MUL_VF", a)
        if np is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                self.V[d:d + n] = bf16_array(self.V[s:s + n] * np.float32(x))
        else:
            self.V[d:d + n] = [bf16_scalar(v * x) for v in self.V[s:s + n]]

    # -- scalar <-> vector, integer lanes, top-k -------------------------
    def _op_S_MAP_V_FP(self, a):
        dst, src, n = a
        d = self._a(dst)
        s = self._a(src)
        self._rv(d, n)
        self._rf(s, n)
        lat = 2 + -(-n // INT_LANES)
        self._issue(_U["MAP"], SCALAR, lat, lat, (), ((self.lines_f, s, s + n),),
                    ((self.lines_v, d, d + n),), ())
        self.V[d:d + n] = self.F[s:s + n]

    def _op_I_EQ_MASK(self, a):
        dst, src, n, imm = a
        d = self._a(dst)
        s = self._a(src)
        self._rv(d, n)
        self._ri(s, n)
        lat = 2 + -(-n // INT_LANES)
        self._issue(_U["IVEC"], VECTOR, lat, lat, (), ((self.lines_i, s, s + n),),
                    ((self.lines_v, d, d + n),), ())
        if np is not None:
            self.V[d:d + n] = (self.I[s:s + n] == imm).astype(np.float32)
        else:
            self.V[d:d + n] = [1.0 if v == imm else 0.0 for v in self.I[s:s + n]]

    def _op_V_SELECT_INT(self, a):
        dst, mask, xa, xb, n = a
        d, m, pa, pb = self._a(dst), self._a(mask), self._a(xa), self._a(xb)
        self._ri(d, n)
        self._rv(m, n)
        self._ri(pa, n)
        self._ri(pb, n)
        lat = 2 + -(-n // INT_LANES)
        self._issue(_U["IVEC"], VECTOR, lat, lat, (),
                    ((self.lines_v, m, m + n), (self.lines_i, pa, pa + n), (self.lines_i, pb, pb + n)),
                    ((self.lines_i, d, d + n),), ())
        if np is not None:
            self.I[d:d + n] = np.where(self.V[m:m + n] != 0, self.I[pa:pa + n], self.I[pb:pb + n])
        else:
            mk, va, vb = self.V[m:m + n], self.I[pa:pa + n], self.I[pb:pb + n]
            self.I[d:d + n] = [x if c != 0 else y for c, x, y in zip(mk, va, vb)]

    def _op_V_TOPK_MASK(self, a):
        dst, conf, elig, n, k = a
        d, c, e = self._a(dst), self._a(conf), self._a(elig)
        self._rv(d, n)
        self._rv(c, n)
        self._rv(e, n)
        lat = n + k + 2
        self._issue(_U["TOPK"], VECTOR, lat, lat, (),
                    ((self.lines_v, c, c + n), (self.lines_v, e, e + n)), ((self.lines_v, d, d + n),), ())
        if np is not None:
            cv = self.V[c:c + n].astype(np.float64)
            idx = np.flatnonzero(self.V[e:e + n] != 0)
            out = np.zeros(n, dtype=np.float32)
            if idx.size and k:
                order = np.lexsort((idx, -cv[idx]))
                out[idx[order[:k]]] = 1.0
            self.V[d:d + n] = out
        else:
            cv = self.V[c:c + n]
            idx = [i for i, v in enumerate(self.V[e:e + n]) if v != 0]
            idx.sort(key=lambda i: (-cv[i], i))
            out = [0.0] * n
            for i in idx[:k]:
                out[i] = 1.0
            self.V[d:d + n] = out

    # -- DMA ---------------------------------------------------------------
    def _op_H_PREFETCH_V(self, a):
        dst, src, n = a
        d = self._a(dst)
        s = self._a(src)
        self._rv(d, n)
        if s < 0 or s + n > self.hbm_len:
            raise MachineError(f"HBM read [{s}, {s + n}) outside the logits tensor ({self.hbm_len})")
        occ = dma_occupancy(n)
        self._issue(_U["DMA"], MEMORY, occ, occ + HBM_LATENCY, (), (), ((self.lines_v, d, d + n),), ())
        self.hbm_bytes += dma_bytes(n)
        self.V[d:d + n] = self.H[s:s + n]

    # -- control -----------------------------------------------------------
    def _op_FENCE(self, a):
        t = self.t_prev + 1
        bind = -1
        busy = max(self.unit_free)
        if busy > t:
            t = busy
            bind = self.end_cat
        if self.t_end > t:
            t = self.t_end
            bind = self.end_cat
        stall = t - self.t_prev
        if bind < 0:
            self.stack[OTHER] += stall
        else:
            self.stack[OTHER] += 1
            self.stack[bind] += stall - 1
        self.t_prev = t

    # -- results -----------------------------------------------------------
    def summary(self) -> dict:
        return {
            "cycles": int(self.total_cycles),
            "cycle_stack": {CATEGORY_NAMES[i]: int(self.stack_total[i]) for i in range(4)},
            "unit_busy_cycles": {u: int(self.busy_total[i]) for i, u in enumerate(_UNITS)},
            "vector_sram_elems": int(self.hw_v),
            "fp_sram_elems": int(self.hw_f),
            "int_sram_elems": int(self.hw_i),
            "hbm_bytes": int(self.hbm_bytes),
            "dynamic_instructions": int(self.dyn),
        }
