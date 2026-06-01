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
        main["a6000_gpu"] = {
            key: baseline["table2_a6000"][key]
            for key in ("latency_ms", "speedup_vs_a6000", "vector_sram_MB", "int_sram_kB", "fp_sram_kB")
        }
    else:
        raise FileNotFoundError("baseline artifact must contain results.table2_a6000 for speedup scoring")

    a6000_latency = baseline["table2_a6000"]["latency_ms"]
    for name, result in method.items():
        if not name.startswith("table2_"):
            continue
        sram = result["sram_bytes"]
        main[f"dplena_{name.rsplit('vlen', 1)[1]}"] = {
            "latency_ms": result["latency_ms"],
            "speedup_vs_a6000": a6000_latency / result["latency_ms"],
            "vector_sram_MB": sram["vector_sram_bytes"] / 1_000_000,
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

    functional = {}
    for name in ("table2_vlen2048", "latency_vocab_128k"):
        checks = method[name]["functional_checks"]
        functional[name] = {
            "argmax_match_rate": checks["argmax_match_rate"],
            "transfer_mask_match_rate": checks["transfer_mask_match_rate"],
            "stable_max_max_abs_error": checks["stable_max_max_abs_error"],
            "committed_fraction": checks["committed_fraction"],
        }

    batch_b2 = method["latency_batch_B2"]
    batch_b32 = method["latency_batch_B32"]
    vocab_2k = method["latency_vocab_2k"]
    vocab_128k = method["latency_vocab_128k"]
    vchunk_128 = method["latency_vocab_128k"]
    vchunk_30k = method["latency_vchunk_30k"]
    batch_ratio = batch_b32["latency_ms"] / batch_b2["latency_ms"]
    vocab_ratio = vocab_128k["latency_ms"] / vocab_2k["latency_ms"]
    batch_bandwidth_ratio = (
        batch_b32["effective_hbm_bandwidth_GBs"] / batch_b2["effective_hbm_bandwidth_GBs"]
    )
    vocab_bandwidth_ratio = (
        vocab_128k["effective_hbm_bandwidth_GBs"] / vocab_2k["effective_hbm_bandwidth_GBs"]
    )
    vchunk_latency_reduction = vchunk_128["latency_ms"] / vchunk_30k["latency_ms"]
    vchunk_bandwidth_gain = (
        vchunk_30k["effective_hbm_bandwidth_GBs"] / vchunk_128["effective_hbm_bandwidth_GBs"]
    )
    scaling = {
        "dplena_scaling": {
            "batch_latency_ratio_B32_over_B2": batch_ratio,
            "batch_linearity_error_percent": abs(batch_ratio - 16.0) / 16.0 * 100.0,
            "vocab_latency_ratio_128k_over_2k": vocab_ratio,
            "vocab_linearity_error_percent": abs(vocab_ratio - 64.0) / 64.0 * 100.0,
            "batch_bandwidth_ratio_B32_over_B2": batch_bandwidth_ratio,
            "vocab_bandwidth_ratio_128k_over_2k": vocab_bandwidth_ratio,
            "vchunk_latency_reduction_128_over_30k": vchunk_latency_reduction,
            "vchunk_bandwidth_gain_30k_over_128": vchunk_bandwidth_gain,
        }
    }

    return {
        "experiments": {
            "table2_sampling_performance": {"results": main},
            "table3_instruction_breakdown": {"results": breakdown},
            "table4_synthesis": {"results": synthesis},
            "functional_equivalence": {"results": functional},
            "figure5_scaling_trends": {"results": scaling},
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
