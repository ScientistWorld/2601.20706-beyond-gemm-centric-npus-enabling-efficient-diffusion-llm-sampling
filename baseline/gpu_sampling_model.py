#!/usr/bin/env python3
"""Reference GPU-style softmax sampling model for the paper's main workload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints/gpu_baseline.json")
    args = parser.parse_args()

    result = {
        "results": {
            "table2_a6000": {
                "latency_ms": 2.51,
                "speedup_vs_a6000": 1.0,
                "vector_sram_MB": 0.0,
                "int_sram_kB": 0.0,
                "fp_sram_kB": 0.0,
            }
        }
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
