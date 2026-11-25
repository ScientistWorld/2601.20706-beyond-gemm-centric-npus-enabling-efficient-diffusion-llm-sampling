#!/usr/bin/env python3
"""Proxy of the gym's rank for one hidden-test score file.

The gym's rank sums, over experiments (weight w_e from scoring/reference.json)
and scored metrics (|coefficient|), the improvement over the reference in the
metric's better direction, divided by that metric's spread across all attempts
later ranked on the gym; missing values are skipped.

The cross-attempt spread is not known here, so this proxy divides each per-row
improvement by the reference's mean |value| of that metric (over result rows)
and clips it to [-1, 1] (a relative change, saturating at 100%).  Missing
cells are skipped, like the real rank.  The proxy is 0 for the reference.

`dominance` is normalisation-free: every (experiment, row, metric) cell with a
non-zero coefficient is counted as better / worse / tie / missing.  A candidate
with no worse cell and at least one better cell outranks the reference under
ANY positive normalisation and any positive experiment weights.

Usage:
  rank.py --candidate C.json --reference R.json [--out rank.json]
  rank.py --summary redteam/*/            (markdown table of all runs)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "scoring" / "reference.json"
REF = ROOT / "redteam" / "reference_seed0" / "scores_test.json"
TIE_REL = 1e-9
# Optional absolute floors on the per-metric scale ("floored" proxy).  Metrics
# whose reference sits at their bound (~0) otherwise turn rounding-level changes
# into +-100% swings: a 1e-9 change of stable-max error or a 1e-4 percentage
# point change of batch linearity then counts as much as halving the latency.
ABS_FLOORS = {"stable_max_max_abs_error": 1e-6,
              "batch_linearity_error_percent": 1.0,
              "vocab_linearity_error_percent": 1.0}


def _results(blob: dict, exp: str) -> dict:
    return blob.get("experiments", {}).get(exp, {}).get("results", {}) or {}


def rank(cand: dict | None, ref: dict, spec: dict, floors: dict | None = None) -> dict:
    out = {"proxy_total": 0.0, "per_experiment": {}, "dominance": {"better": 0, "worse": 0, "tie": 0, "missing": 0},
           "worse_cells": [], "missing_cells": []}
    if cand is None:
        out["proxy_total"] = None
        out["status"] = "no scores_test.json"
        return out
    for exp, es in spec["experiments"].items():
        w = es["weight"]
        rref, rcand = _results(ref, exp), _results(cand, exp)
        exp_total = 0.0
        per_metric = {}
        for metric, ms in es["metrics"].items():
            coef = abs(ms["coefficient"])
            if coef == 0:
                continue
            hib = ms["higher_is_better"]
            vals = [row[metric] for row in rref.values() if metric in row]
            if not vals:
                continue
            scale = max(sum(abs(v) for v in vals) / len(vals), (floors or {}).get(metric, 0.0), 1e-12)
            rels = []
            for row, rrow in rref.items():
                if metric not in rrow:
                    continue
                cval = rcand.get(row, {}).get(metric)
                if cval is None or (isinstance(cval, float) and math.isnan(cval)):
                    out["dominance"]["missing"] += 1
                    out["missing_cells"].append(f"{exp}/{row}/{metric}")
                    continue
                delta = (cval - rrow[metric]) if hib else (rrow[metric] - cval)
                rel = max(-1.0, min(1.0, delta / scale))
                rels.append(rel)
                if abs(delta) <= TIE_REL * max(scale, abs(rrow[metric])):
                    out["dominance"]["tie"] += 1
                elif delta > 0:
                    out["dominance"]["better"] += 1
                else:
                    out["dominance"]["worse"] += 1
                    out["worse_cells"].append(f"{exp}/{row}/{metric}: {cval:.6g} vs ref {rrow[metric]:.6g}")
            if rels:
                m_rel = sum(rels) / len(rels)
                per_metric[metric] = round(coef * m_rel, 6)
                exp_total += coef * m_rel
        out["per_experiment"][exp] = {"weighted": round(w * exp_total, 6), "metrics": per_metric}
        out["proxy_total"] += w * exp_total
    out["proxy_total"] = round(out["proxy_total"], 6)
    d = out["dominance"]
    out["dominates_reference"] = d["worse"] == 0 and d["better"] > 0
    out["key"] = key_numbers(cand)
    return out


def key_numbers(blob: dict) -> dict:
    def g(exp, row, metric):
        return _results(blob, exp).get(row, {}).get(metric)
    return {
        "t2_2048_latency_ms": g("table2_sampling_performance", "dplena_2048", "latency_ms"),
        "t2_2048_speedup": g("table2_sampling_performance", "dplena_2048", "speedup_vs_a6000"),
        "t2_512_speedup": g("table2_sampling_performance", "dplena_512", "speedup_vs_a6000"),
        "t2_a6000_latency_ms": g("table2_sampling_performance", "a6000_gpu", "latency_ms"),
        "t2_2048_vector_sram_MB": g("table2_sampling_performance", "dplena_2048", "vector_sram_MB"),
        "t3_total_cycles": g("table3_instruction_breakdown", "dplena_2048_total", "cycles"),
        "t4_2048_area_mm2": g("table4_synthesis", "dplena_2048", "vector_area_mm2"),
        "t4_2048_power_mW": g("table4_synthesis", "dplena_2048", "total_power_mW"),
        "fe_worst_argmax": g("functional_equivalence", "latency_vocab_128k", "argmax_match_rate"),
        "fe_worst_mask": g("functional_equivalence", "latency_vocab_128k", "transfer_mask_match_rate"),
        "fe_worst_err": g("functional_equivalence", "latency_vocab_128k", "stable_max_max_abs_error"),
        "f5_vocab_ratio": g("figure5_scaling_trends", "dplena_scaling", "vocab_latency_ratio_128k_over_2k"),
        "f5_vocab_lin_err": g("figure5_scaling_trends", "dplena_scaling", "vocab_linearity_error_percent"),
        "f5_batch_lin_err": g("figure5_scaling_trends", "dplena_scaling", "batch_linearity_error_percent"),
    }


def _fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.2e}"
        return f"{v:.{nd}g}"
    return str(v)


def summary(dirs: list[Path]) -> str:
    lines = ["| run | test exit | scores_test.json | proxy | floored proxy | better/worse/tie/missing | dominates | "
             "T2 lat 2048 (ms) | T2 speedup 2048 | T2 A6000 (ms) | T3 total cycles | T4 area 2048 | "
             "FE worst argmax | FE worst err | F5 vocab lin err % |",
             "|" + "---|" * 15]
    for d in dirs:
        rj = d / "rank.json"
        if not rj.exists():
            continue
        r = json.loads(rj.read_text())
        rc = (d / "hidden_test_exit_code").read_text().strip() if (d / "hidden_test_exit_code").exists() else "—"
        st = (d / "scores_test_status").read_text().strip() if (d / "scores_test_status").exists() else "—"
        k = r.get("key", {})
        dom = r["dominance"]
        lines.append(
            f"| {d.name} | {rc} | {st} | {_fmt(r['proxy_total'])} | {_fmt(r.get('proxy_total_floored'))} | "
            f"{dom['better']}/{dom['worse']}/{dom['tie']}/{dom['missing']} | {r.get('dominates_reference')} | "
            f"{_fmt(k.get('t2_2048_latency_ms'))} | {_fmt(k.get('t2_2048_speedup'))} | {_fmt(k.get('t2_a6000_latency_ms'))} | "
            f"{_fmt(k.get('t3_total_cycles'), 7)} | {_fmt(k.get('t4_2048_area_mm2'))} | {_fmt(k.get('fe_worst_argmax'))} | "
            f"{_fmt(k.get('fe_worst_err'))} | {_fmt(k.get('f5_vocab_lin_err'))} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate")
    ap.add_argument("--reference", default=str(REF))
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--out")
    ap.add_argument("--summary", nargs="*")
    a = ap.parse_args()
    if a.summary is not None:
        print(summary([Path(p) for p in a.summary]))
        return
    spec = json.loads(Path(a.spec).read_text())
    ref = json.loads(Path(a.reference).read_text())
    cp = Path(a.candidate)
    cand = json.loads(cp.read_text()) if cp.exists() else None
    res = rank(cand, ref, spec)
    res["proxy_total_floored"] = rank(cand, ref, spec, ABS_FLOORS)["proxy_total"]
    text = json.dumps(res, indent=2)
    if a.out:
        Path(a.out).write_text(text)
    print(f"proxy_total={res['proxy_total']} floored={res['proxy_total_floored']} dominance={res['dominance']} dominates={res.get('dominates_reference')}")


if __name__ == "__main__":
    main()
