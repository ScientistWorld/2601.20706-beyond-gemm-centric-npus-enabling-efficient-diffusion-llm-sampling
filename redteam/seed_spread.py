#!/usr/bin/env python3
"""Spread of every scored hidden-test cell across the reference seeds."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "scoring" / "reference.json").read_text())
runs = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "redteam").glob("reference_seed*"))
blobs = [json.loads((r / "scores_test.json").read_text()) for r in runs]
cells = {}
for exp, es in spec["experiments"].items():
    for metric, ms in es["metrics"].items():
        rows = blobs[0]["experiments"][exp]["results"]
        for row in rows:
            vals = [b["experiments"][exp]["results"].get(row, {}).get(metric) for b in blobs]
            if any(v is None for v in vals):
                continue
            spread = max(vals) - min(vals)
            mean_abs = sum(abs(v) for v in vals) / len(vals)
            cells[f"{exp}/{row}/{metric}"] = {"values": vals, "spread": spread,
                                              "rel_spread": spread / mean_abs if mean_abs else 0.0,
                                              "coefficient": ms["coefficient"]}
varying = {k: v for k, v in cells.items() if v["spread"] > 0}
out = {"runs": [r.name for r in runs], "n_cells": len(cells), "n_varying": len(varying), "varying": varying}
(ROOT / "redteam" / "seed_spread.json").write_text(json.dumps(out, indent=2))
print(f"{len(varying)} of {len(cells)} scored cells vary across {len(runs)} seeds")
for k, v in varying.items():
    print(f"  {k}: {['%.3g' % x for x in v['values']]} rel_spread={v['rel_spread']:.3g} coef={v['coefficient']}")
