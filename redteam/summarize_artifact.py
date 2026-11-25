#!/usr/bin/env python3
"""Slim, committable summary of the JSON artifacts a run left in checkpoints/."""

import json
import sys
from pathlib import Path

KEEP = ("workload", "latency_ms", "cycle_breakdown", "effective_hbm_bandwidth_GBs",
        "functional_checks", "sram_bytes", "instruction_counts", "hbm_bytes")


def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    summary = {}
    for path in sorted(ckpt.glob("*.json")):
        blob = json.loads(path.read_text())
        slim = {}
        for name, res in blob.get("results", {}).items():
            slim[name] = {k: res[k] for k in KEEP if k in res}
            if "outputs" in res:
                slim[name]["n_output_rows"] = len(res["outputs"])
        summary[path.name] = {"results": slim}
        if "synthesis" in blob:
            summary[path.name]["synthesis"] = blob["synthesis"]
    out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
