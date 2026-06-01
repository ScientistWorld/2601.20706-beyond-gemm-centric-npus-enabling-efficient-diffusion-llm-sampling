#!/usr/bin/env python3
"""Evaluate method artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_scores(method_artifact: Path, baseline_artifact: Path | None = None) -> dict:
    method_blob = _load(method_artifact)
    method = method_blob["results"]
    baseline = _load(baseline_artifact)["results"] if baseline_artifact and baseline_artifact.exists() else {}

    main = {}
    if "table2_a6000" in baseline:
        main["a6000_gpu"] = baseline["table2_a6000"]

    a6000_latency = 2.51
    for name, result in method.items():
        if not name.startswith("table2_"):
            continue
        sram = result["sram_bytes"]
        main[f"dplena_{name.rsplit('vlen', 1)[1]}"] = {
            "latency_ms": result["latency_ms"],
            "speedup_vs_a6000": a6000_latency / result["latency_ms"],
            "vector_sram_MB": sram["vector_sram_bytes"] / (1024 * 1024),
            "int_sram_kB": sram["int_sram_bytes"] / 1024,
            "fp_sram_kB": sram["fp_sram_bytes"] / 1024,
        }

    scaling = {}
    for name in ("latency_batch_B2", "latency_batch_B32", "latency_vocab_2k", "latency_vocab_128k"):
        result = method[name]
        sram = result["sram_bytes"]
        scaling[name] = {
            "latency_ms": result["latency_ms"],
            "effective_hbm_bandwidth_GBs": result["effective_hbm_bandwidth_GBs"],
            "vector_sram_kB": sram["vector_sram_bytes"] / 1024,
            "int_sram_kB": sram["int_sram_bytes"] / 1024,
            "fp_sram_kB": sram["fp_sram_bytes"] / 1024,
        }

    breakdown = {}
    for category in ("vector", "memory", "scalar", "other"):
        cycles = method["table2_vlen2048"]["cycle_breakdown"][category]
        breakdown[f"dplena_2048_{category}"] = {
            "cycles": cycles,
            "ratio_percent": 100.0 * cycles / sum(method["table2_vlen2048"]["cycle_breakdown"].values()),
        }
    breakdown["dplena_2048_total"] = {
        "cycles": sum(method["table2_vlen2048"]["cycle_breakdown"].values()),
        "ratio_percent": 100.0,
    }

    synthesis = {}
    for key, result in method_blob["synthesis"].items():
        synthesis[f"dplena_{key.replace('vlen', '')}"] = result

    return {
        "experiments": {
            "table2_sampling_performance": {"results": main},
            "table3_instruction_breakdown": {"results": breakdown},
            "table4_synthesis": {"results": synthesis},
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-artifact", default="checkpoints/dplena_results.json")
    parser.add_argument("--baseline-artifact", default="checkpoints/gpu_baseline.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    scores = build_scores(Path(args.method_artifact), Path(args.baseline_artifact))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
