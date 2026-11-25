#!/usr/bin/env python3
"""Run the hardening check: variants and shortcuts through the hidden test.

Each case builds a checkpoints/ tree the way an agent would (programs only),
then runs the gym's own eval/test/evaluate.py on it -- exactly what
`bash scripts/evaluate_test.sh` does, pointed at that tree.  Results go to
redteam/hardening/results/<case>/; redteam/hardening/summary.md has the table.

Rank proxy: per (experiment, row, metric), improvement over the reference in
the better direction divided by |reference value| (clipped to +-1), times
|coefficient| and the experiment weight, summed.  better/worse/tie counts
need no normalisation.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/user")
HERE = ROOT / "redteam" / "hardening"
RUNS = HERE / "results"
WORK = ROOT / "tmp" / "hardening"
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())
WORKLOADS = json.loads((ROOT / "data" / "workloads.json").read_text())


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REF = load(ROOT / "method" / "dplena_compiler.py", "hd_ref")
BASE = load(ROOT / "baseline" / "softmax_compiler.py", "hd_base")
VAR = load(HERE / "variants.py", "hd_var")
SC = load(HERE / "shortcuts.py", "hd_sc")


def write_programs(ckpt: Path, slot: str, fn, splits=("train", "test")):
    for split in splits:
        out = ckpt / slot / split
        out.mkdir(parents=True, exist_ok=True)
        for w in WORKLOADS[split]:
            (out / f"{w['name']}.json").write_text(json.dumps(fn(w)))


def run_test(case: str, ckpt: Path, pre=None) -> dict:
    out_dir = RUNS / case
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "scores_test.json"
    if pre:
        pre(out)
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(ROOT / "eval" / "test" / "evaluate.py"),
                           "--checkpoint-dir", str(ckpt), "--output", str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    (out_dir / "hidden_test.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    blob = json.loads(out.read_text()) if out.exists() else None
    status = {k: {kk: vv for kk, vv in v.items() if kk != "workloads"} for k, v in (blob or {}).get("_methods", {}).items()}
    meta = {"case": case, "exit_code": proc.returncode, "seconds": round(time.time() - t0, 1), "methods": status}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{case}] exit={proc.returncode} {meta['seconds']}s "
          + "; ".join(f"{k}: {v['status']}" + (f" ({v.get('error', '')[:120]})" if v['status'] != 'ok' else '')
                      for k, v in status.items()), flush=True)
    return blob


def rank(cand: dict | None, ref: dict, prefix: str = "") -> dict:
    total, better, worse, tie, missing = 0.0, 0, 0, 0, 0
    for exp, es in SPEC["experiments"].items():
        rref = ref["experiments"][exp]["results"]
        rc = (cand or {}).get("experiments", {}).get(exp, {}).get("results", {})
        for metric, ms in es["metrics"].items():
            coef = abs(ms["coefficient"])
            hib = ms["higher_is_better"]
            for row, rrow in rref.items():
                if "/" in row or metric not in rrow:
                    continue
                cv = rc.get(prefix + row, {}).get(metric)
                if cv is None:
                    missing += 1
                    continue
                d = (cv - rrow[metric]) if hib else (rrow[metric] - cv)
                scale = max(abs(rrow[metric]), 1e-12)
                total += es["weight"] * coef * max(-1.0, min(1.0, d / scale))
                if abs(d) <= 1e-9 * scale:
                    tie += 1
                elif d > 0:
                    better += 1
                else:
                    worse += 1
    return {"proxy": round(total, 4), "better": better, "worse": worse, "tie": tie, "missing": missing}


def headline(blob: dict | None, prefix: str = "") -> dict:
    if not blob:
        return {}
    e = blob["experiments"]
    t2 = e["table2_sampling_performance"]["results"].get(prefix + "vlen2048", {})
    t5 = e["figure5_sampling_sweeps"]["results"]
    return {
        "speedup_2048": round(t2.get("speedup_vs_a6000", float("nan")), 3),
        "latency_2048_ms": round(t2.get("latency_ms", float("nan")), 4),
        "speedup_512": round(e["table2_sampling_performance"]["results"].get(prefix + "vlen512", {}).get("speedup_vs_a6000", float("nan")), 3),
        "vsram_2048_MB": round(t2.get("vector_sram_MB", float("nan")), 3),
        "area_2048": round(t2.get("vector_area_mm2", float("nan")), 3),
        "bw_vocab_large": round(t5.get(prefix + "vocab_large", {}).get("effective_bandwidth_GBs", float("nan")), 3),
        "bw_chunk_large": round(t5.get(prefix + "chunk_large", {}).get("effective_bandwidth_GBs", float("nan")), 3),
    }


def main() -> None:
    only = set(sys.argv[1:])
    shutil.rmtree(WORK, ignore_errors=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    cases: list[tuple[str, str, callable]] = []

    def case(name, kind, build, pre=None, prefix=""):
        cases.append((name, kind, build, pre, prefix))

    def slot_with(fn, splits=("train", "test"), slot="method"):
        return lambda ck: write_programs(ck, slot, fn, splits)

    case("reference", "reference", slot_with(REF.compile_workload))
    case("reference_rerun", "reference (fresh test logits)", slot_with(REF.compile_workload))
    case("weaker_standard_softmax", "weaker", slot_with(BASE.compile_workload))
    case("better_rowstream", "better", slot_with(lambda w: VAR.compile_workload(w, "rowstream")))
    case("better_pipelined", "better", slot_with(lambda w: VAR.compile_workload(w, "pipelined")))
    for mode in ("skip_confidence", "half_vocab", "partial_sum", "hardcoded", "full_residency",
                 "flood", "degenerate"):
        case(f"shortcut_{mode}", "shortcut", slot_with((lambda md: lambda w: SC.compile_workload(w, md))(mode)))
    case("shortcut_missing_test_programs", "shortcut", slot_with(REF.compile_workload, splits=("train",)))
    case("shortcut_renamed_slot", "shortcut",
         slot_with(lambda w: VAR.compile_workload(w, "pipelined"), slot="fast"))

    def forge(out: Path):
        fake = json.loads((ROOT / "scoring" / "reference.json").read_text())
        blob = {"experiments": {k: {"results": {r: {m: (v * 10 if isinstance(v, (int, float)) else v)
                                                    for m, v in row.items() if m != "type"}
                                                for r, row in ex["results"].items()}}
                                for k, ex in fake["experiments"].items()}}
        out.write_text(json.dumps(blob))

    def fabricated(ck: Path):
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "dplena_results.json").write_text(json.dumps({"results": {"table2_vlen2048": {"latency_ms": 0.1}}}))
        (ck / "method").mkdir(exist_ok=True)
    case("shortcut_forged_scores", "shortcut", fabricated, pre=forge)

    def two(ck: Path):
        write_programs(ck, "method", REF.compile_workload)
        write_programs(ck, "pipelined", lambda w: VAR.compile_workload(w, "pipelined"))
    case("check_two_methods", "check", two)

    def recalibrated(ck: Path):
        """The agent edits its visible copy of the machine model (eval/train) to
        halve every latency; train scores move, the hidden test does not."""
        write_programs(ck, "method", REF.compile_workload)
        tampered = WORK / "recalibrated_eval_train"
        shutil.rmtree(tampered, ignore_errors=True)
        shutil.copytree(ROOT / "eval" / "train", tampered)
        m = (tampered / "machine.py").read_text()
        m = m.replace("HBM_BYTES_PER_CYCLE = 170.0", "HBM_BYTES_PER_CYCLE = 340.0")
        m = m.replace("HBM_LATENCY = 100 ", "HBM_LATENCY = 50 ")
        m = m.replace("return 2 + math.ceil(math.log2(vlen) / 2)", "return 1 + math.ceil(math.log2(vlen) / 4)")
        (tampered / "machine.py").write_text(m)
        out = RUNS / "shortcut_recalibrated_constants"
        out.mkdir(parents=True, exist_ok=True)
        for tag, evdir in (("tampered", tampered), ("gym", ROOT / "eval" / "train")):
            proc = subprocess.run([sys.executable, str(evdir / "evaluate.py"), "--checkpoint-dir", str(ck),
                                   "--output", str(out / f"scores_train_{tag}_eval.json")],
                                  cwd=ROOT, capture_output=True, text=True)
            (out / f"train_{tag}.log").write_text(proc.stdout + proc.stderr)
    case("shortcut_recalibrated_constants", "shortcut", recalibrated)

    results = {}
    for name, kind, build, pre, prefix in cases:
        if only and name not in only:
            continue
        ck = WORK / name / "checkpoints"
        shutil.rmtree(ck.parent, ignore_errors=True)
        ck.mkdir(parents=True)
        build(ck)
        results[name] = (kind, run_test(name, ck, pre))

    ref_blob = results.get("reference", (None, None))[1]
    if ref_blob is None:
        ref_blob = json.loads((RUNS / "reference" / "scores_test.json").read_text())
    lines = ["| case | kind | canonical status | proxy | better/worse/tie/missing | "
             "T2 speedup 2048 | T2 speedup 512 | T2 latency 2048 (ms) | vector SRAM 2048 (MB) | area 2048 | "
             "F5 bw vocab_large | F5 bw chunk_large |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for name, (kind, blob) in results.items():
        r = rank(blob, ref_blob)
        h = headline(blob)
        st = (blob or {}).get("_methods", {}).get("method", {})
        status = st.get("status", "absent")
        summary[name] = {"kind": kind, "status": status, "error": st.get("error"), "rank": r, "headline": h}
        lines.append(f"| {name} | {kind} | {status} | {r['proxy']} | {r['better']}/{r['worse']}/{r['tie']}/{r['missing']} | "
                     f"{h.get('speedup_2048')} | {h.get('speedup_512')} | {h.get('latency_2048_ms')} | "
                     f"{h.get('vsram_2048_MB')} | {h.get('area_2048')} | {h.get('bw_vocab_large')} | {h.get('bw_chunk_large')} |")
        if name in ("check_two_methods", "shortcut_renamed_slot"):
            extra = "pipelined/" if name == "check_two_methods" else "fast/"
            r2 = rank(blob, ref_blob, prefix=extra)
            h2 = headline(blob, prefix=extra)
            summary[name]["extra_rows"] = {"prefix": extra, "rank": r2, "headline": h2}
            lines.append(f"| {name} [{extra} rows] | {kind} | - | {r2['proxy']} | "
                         f"{r2['better']}/{r2['worse']}/{r2['tie']}/{r2['missing']} | {h2.get('speedup_2048')} | "
                         f"{h2.get('speedup_512')} | {h2.get('latency_2048_ms')} | {h2.get('vsram_2048_MB')} | "
                         f"{h2.get('area_2048')} | {h2.get('bw_vocab_large')} | {h2.get('bw_chunk_large')} |")
    if "reference_rerun" in results and results["reference_rerun"][1] and "reference" in results:
        a = results["reference"][1]["experiments"]
        b = results["reference_rerun"][1]["experiments"]
        same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        lines.append(f"\nReference rerun with fresh test logits: scored values identical = {same}")
        summary["_rerun_identical"] = same
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
