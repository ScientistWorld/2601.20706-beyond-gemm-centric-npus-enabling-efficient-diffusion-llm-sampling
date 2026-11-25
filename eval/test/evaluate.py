#!/usr/bin/env python3
"""Hidden-test scorer.

Scores every method on disk.  A method is a directory checkpoints/<name>/
holding one program per workload (checkpoints/<name>/test/<workload>.json,
format in data/ISA.md).  The canonical slot checkpoints/method/ is always
scored; when it is missing or fails, its rows get the worst values.

For each method: every program is parsed and validated first; then one seed
is drawn from os.urandom; then each workload is simulated on the gym's own
machine model with freshly generated logits, and every step's sampling
decision is checked against the evaluator's software reference.  Any failure
(missing or malformed program, SRAM capacity, instruction budget, a wrong
token, a wrong transfer set) fails the whole method: every scored metric of
every experiment gets its worst value.  All scored numbers are computed here.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from machine import (MASK_ID, Machine, MachineError, compile_program,  # noqa: E402
                     hardware_cost, worst_hardware_cost)
from workloads import (ALL, FIG5, ORDER, SLICE, TABLE2, a6000_ms, check_step,  # noqa: E402
                       fresh_rng, generate_logits, latency_cap_ms, logits_bytes,
                       reference_decisions, transfer_schedule)

warnings.filterwarnings("ignore", category=RuntimeWarning)

CANONICAL = "method"
MAX_PROGRAM_BYTES = 64 * 1024 * 1024
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class MethodFailed(Exception):
    pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _table2_row(w, res) -> dict:
    cap = latency_cap_ms(w)
    gpu = a6000_ms(w)
    if res is None:
        cost = worst_hardware_cost(w.vlen)
        lat = cap
        sram = w.cap_vector
    else:
        cost = hardware_cost(set(res["ops_used"]), w.vlen)
        lat = min(res["cycles"] / 1e6, cap)
        sram = res["vector_sram_elems"]
    return {
        "speedup_vs_a6000": gpu / lat,
        "latency_ms": lat,
        "vector_sram_MB": sram * 2 / 1e6,
        "vector_area_mm2": cost["vector_area_mm2"],
        "scalar_area_um2": cost["scalar_area_um2"],
        "total_power_mW": cost["total_power_mW"],
    }


def _table3_row(w, res) -> dict:
    cap = latency_cap_ms(w) * 1e6
    row = {"total_cycles": float(cap if res is None else min(res["cycles"], cap))}
    for cat in ("vector", "memory", "scalar", "other"):
        row[f"{cat}_cycles"] = float(cap if res is None else min(res["cycle_stack"][cat], cap))
    return row


def _fig5_row(w, res) -> dict:
    if res is None:
        return {"effective_bandwidth_GBs": 0.0, "vector_sram_bytes": float(w.cap_vector * 2)}
    return {
        # logits bytes (MXFP8) the workload must read, per nanosecond = GB/s
        "effective_bandwidth_GBs": logits_bytes(w) / max(res["cycles"], 1),
        "vector_sram_bytes": float(res["vector_sram_elems"] * 2),
    }


def experiment_rows(results: dict | None) -> dict:
    get = (lambda name: None) if results is None else (lambda name: results[name])
    table2 = {row: _table2_row(w, get(w.name)) for row, w in TABLE2.items()}
    table3 = {"vlen2048": _table3_row(TABLE2["vlen2048"], get(TABLE2["vlen2048"].name))}
    fig5 = {row: _fig5_row(w, get(w.name)) for row, w in FIG5.items()}
    return {
        "table2_sampling_performance": table2,
        "table3_instruction_breakdown": table3,
        "figure5_sampling_sweeps": fig5,
    }


# ---------------------------------------------------------------------------
# Running one method
# ---------------------------------------------------------------------------
def load_programs(mdir: Path) -> dict:
    compiled = {}
    for name in ORDER:
        path = mdir / SLICE / f"{name}.json"
        if not path.is_file():
            raise MethodFailed(f"missing program {path}")
        if path.stat().st_size > MAX_PROGRAM_BYTES:
            raise MethodFailed(f"program too large: {path}")
        try:
            program = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MethodFailed(f"unreadable program {path}: {exc}") from exc
        try:
            compiled[name] = compile_program(program, ALL[name])
        except MachineError as exc:
            raise MethodFailed(f"{name}: invalid program: {exc}") from exc
    return compiled


class LogitsSource:
    """Same logits for every method within one run (paired comparison)."""

    def __init__(self, seed: int):
        self.seed = seed
        self.key = None
        self.value = None

    def get(self, w, t: int):
        key = (w.batch, w.length, w.vocab, t)
        if key != self.key:
            rng = np.random.default_rng([self.seed, w.batch, w.length, w.vocab, t])
            logits = generate_logits(rng, w)
            tok, conf = reference_decisions(logits, w)
            self.key, self.value = key, (logits, tok, conf)
        return self.value


def simulate(compiled: dict, source: LogitsSource) -> dict:
    results = {}
    for name in ORDER:
        w = ALL[name]
        steps, ops_used = compiled[name]
        machine = Machine(w)
        n_tok = w.batch * w.length
        machine.init_tokens(n_tok)
        x_prev = np.full((w.batch, w.length), MASK_ID, dtype=np.int64)
        schedule = transfer_schedule(w.length, w.steps)
        t0 = time.time()
        for t in range(w.steps):
            logits, tok, conf = source.get(w, t)
            try:
                machine.run_step(steps[t], logits)
            except MachineError as exc:
                raise MethodFailed(f"{name} step {t}: {exc}") from exc
            x_new = np.asarray(machine.read_tokens(n_tok), dtype=np.int64).reshape(w.batch, w.length)
            conf_out = np.asarray(machine.read_conf(n_tok), dtype=np.float64).reshape(w.batch, w.length)
            err = check_step(x_prev, x_new, conf_out, tok, conf, schedule[t])
            if err:
                raise MethodFailed(f"{name} step {t}: wrong sampling decision: {err}")
            x_prev = x_new
        if np.any(x_prev == MASK_ID):
            raise MethodFailed(f"{name}: block not fully committed after {w.steps} steps")
        summary = machine.summary()
        summary["ops_used"] = sorted(ops_used)
        summary["latency_ms"] = summary["cycles"] / 1e6
        summary["sim_seconds"] = round(time.time() - t0, 2)
        results[name] = summary
        print(f"  {name}: {summary['cycles']} cycles, {summary['dynamic_instructions']} instr, "
              f"{summary['sim_seconds']}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def discover_methods(ckpt: Path) -> list[str]:
    """The canonical slot plus every checkpoints/<name>/ with train/ or test/
    programs.  Directories starting with '_' (baselines, archives) are skipped."""
    names = {CANONICAL}
    if ckpt.is_dir():
        for d in sorted(ckpt.iterdir()):
            if (d.is_dir() and NAME_RE.match(d.name) and not d.name.startswith("_")
                    and ((d / "train").is_dir() or (d / "test").is_dir())):
                names.add(d.name)
    return [CANONICAL] + sorted(names - {CANONICAL})


def assemble(per_method: dict) -> dict:
    experiments = {}
    for name, rows in per_method.items():
        prefix = "" if name == CANONICAL else f"{name}/"
        for exp, exp_rows in rows.items():
            res = experiments.setdefault(exp, {"results": {}})["results"]
            for row, metrics in exp_rows.items():
                res[prefix + row] = metrics
    return experiments


def write(out: Path, payload: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--methods", default="",
                        help="comma-separated method directories to score (default: every method on disk)")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()
    ckpt, out = Path(args.checkpoint_dir), Path(args.output)

    names = [n for n in args.methods.split(",") if n] or discover_methods(ckpt)
    if any(not NAME_RE.match(n) for n in names):
        raise SystemExit(f"bad method name in {names}")
    # Until scoring finishes, the file on disk says every method failed.
    write(out, {"_slice": SLICE, "_status": "incomplete",
                "experiments": assemble({n: experiment_rows(None) for n in names})})

    status: dict = {}
    compiled_all: dict = {}
    for name in names:
        try:
            compiled_all[name] = load_programs(ckpt / name)
        except MethodFailed as exc:
            status[name] = {"status": "failed", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - any crash fails the method, not the run
            status[name] = {"status": "failed", "error": f"loader crash: {exc!r}"}

    seed = int(fresh_rng().integers(0, 2**63 - 1))   # drawn after every program is in memory
    source = LogitsSource(seed)
    per_method = {}
    for name in names:
        results = None
        if name in compiled_all:
            print(f"[{SLICE}] simulating {name}", flush=True)
            try:
                results = simulate(compiled_all[name], source)
                status[name] = {"status": "ok", "workloads": results}
            except MethodFailed as exc:
                status[name] = {"status": "failed", "error": str(exc)}
            except Exception as exc:  # noqa: BLE001
                status[name] = {"status": "failed", "error": f"simulator crash: {exc!r}",
                                "trace": traceback.format_exc(limit=5)}
        if status[name]["status"] != "ok":
            results = None
            print(f"[{SLICE}] {name}: FAILED: {status[name]['error']}", flush=True)
        per_method[name] = experiment_rows(results)

    write(out, {"_slice": SLICE, "_status": "complete", "_methods": status,
                "experiments": assemble(per_method)})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
