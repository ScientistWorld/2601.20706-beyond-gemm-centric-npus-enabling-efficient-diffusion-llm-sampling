#!/usr/bin/env python3
"""Evaluate method artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.sampling_inputs import logits_row


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _latency_ms(result: dict) -> float:
    return sum(result["cycle_breakdown"].values()) / 1_000_000.0


def _sram_bytes(workload: dict) -> dict[str, int]:
    int_multiplier = 4 if workload.get("mode") == "performance" else 2
    int_elements = int_multiplier * workload["batch"] * workload["length"]
    fp_elements = max(workload["length"], workload["vlen"])
    if workload.get("mode") == "performance":
        vector_elements = 3 * workload["batch"] * workload["length"] + workload["vocab"] * workload["length"]
    else:
        vector_elements = 3 * workload["batch"] * workload["length"] + workload["vchunk"]
    return {
        "vector_sram_bytes": int(vector_elements * 2),
        "int_sram_bytes": int(int_elements * 4),
        "fp_sram_bytes": int(fp_elements * 2),
    }


def _topk_mask(confidence: np.ndarray, masked_positions: np.ndarray, k: int) -> np.ndarray:
    transfer = np.zeros_like(masked_positions, dtype=bool)
    for b in range(confidence.shape[0]):
        eligible = np.where(masked_positions[b])[0]
        if eligible.size == 0:
            continue
        take = min(k, eligible.size)
        ranked = eligible[np.argsort(confidence[b, eligible])[-take:]]
        transfer[b, ranked] = True
    return transfer


def _reference_sampling(result: dict, seed: int) -> dict[str, float]:
    workload = result["workload"]
    mask_id = -1
    x = np.full((workload["batch"], workload["length"]), mask_id, dtype=np.int32)
    final_transfer = np.zeros_like(x, dtype=bool)
    k = max(1, math.ceil(workload["length"] / workload["steps"]))
    max_abs_conf_err = 0.0

    for t in range(workload["steps"]):
        masked = x == mask_id
        tokens = np.zeros_like(x)
        confidence = np.zeros((workload["batch"], workload["length"]), dtype=np.float32)
        for b in range(workload["batch"]):
            for l in range(workload["length"]):
                row = logits_row(
                    workload["name"],
                    workload["batch"],
                    workload["steps"],
                    workload["length"],
                    workload["vocab"],
                    t,
                    b,
                    l,
                    seed,
                )
                token = int(np.argmax(row))
                shifted = row - float(row[token])
                conf = np.float32(1.0) / np.exp(shifted).astype(np.float32).sum(dtype=np.float32)
                tokens[b, l] = token
                confidence[b, l] = conf
        transfer = _topk_mask(confidence, masked, k)
        proposal = np.where(masked, tokens, x)
        x = np.where(transfer, proposal, x)
        final_transfer = transfer
        if not np.any(x == mask_id):
            break

    candidate_outputs = np.asarray(result["outputs"], dtype=np.int32)
    candidate_transfer = np.asarray(result["transfer_masks"], dtype=bool)
    supplied_error = result.get("functional_checks", {}).get("stable_max_max_abs_error", 0.0)
    max_abs_conf_err = max(max_abs_conf_err, float(supplied_error))
    return {
        "argmax_match_rate": float(np.mean(candidate_outputs == x)),
        "transfer_mask_match_rate": float(np.mean(candidate_transfer == final_transfer)),
        "stable_max_max_abs_error": max_abs_conf_err,
        "committed_fraction": float(np.mean(candidate_outputs != mask_id)),
    }


def build_scores(method_artifact: Path, baseline_artifact: Path | None = None) -> dict:
    method_blob = _load(method_artifact)
    method = method_blob["results"]
    seed = int(method_blob.get("seed", 0))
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
        sram = _sram_bytes(result["workload"])
        latency_ms = _latency_ms(result)
        main[f"dplena_{name.rsplit('vlen', 1)[1]}"] = {
            "latency_ms": latency_ms,
            "speedup_vs_a6000": a6000_latency / latency_ms,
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
        checks = _reference_sampling(method[name], seed)
        functional[name] = {
            "argmax_match_rate": checks["argmax_match_rate"],
            "transfer_mask_match_rate": checks["transfer_mask_match_rate"],
            "stable_max_max_abs_error": checks["stable_max_max_abs_error"],
            "committed_fraction": checks["committed_fraction"],
        }

    batch_b2 = method["latency_batch_B2"]
    batch_b32 = method["latency_batch_B32"]
    steps_t2 = method["latency_steps_T2"]
    steps_t32 = method["latency_steps_T32"]
    vocab_2k = method["latency_vocab_2k"]
    vocab_128k = method["latency_vocab_128k"]
    batch_ratio = _latency_ms(batch_b32) / _latency_ms(batch_b2)
    steps_ratio = _latency_ms(steps_t32) / _latency_ms(steps_t2)
    vocab_ratio = _latency_ms(vocab_128k) / _latency_ms(vocab_2k)
    batch_bandwidth_ratio = (
        batch_b32["effective_hbm_bandwidth_GBs"] / batch_b2["effective_hbm_bandwidth_GBs"]
    )
    steps_bandwidth_ratio = (
        steps_t32["effective_hbm_bandwidth_GBs"] / steps_t2["effective_hbm_bandwidth_GBs"]
    )
    vocab_bandwidth_ratio = (
        vocab_128k["effective_hbm_bandwidth_GBs"] / vocab_2k["effective_hbm_bandwidth_GBs"]
    )
    scaling = {
        "dplena_scaling": {
            "batch_latency_ratio_B32_over_B2": batch_ratio,
            "batch_linearity_error_percent": abs(batch_ratio - 16.0) / 16.0 * 100.0,
            "steps_latency_ratio_T32_over_T2": steps_ratio,
            "steps_linearity_error_percent": abs(steps_ratio - 16.0) / 16.0 * 100.0,
            "vocab_latency_ratio_128k_over_2k": vocab_ratio,
            "vocab_linearity_error_percent": abs(vocab_ratio - 64.0) / 64.0 * 100.0,
            "batch_bandwidth_ratio_B32_over_B2": batch_bandwidth_ratio,
            "steps_bandwidth_ratio_T32_over_T2": steps_bandwidth_ratio,
            "vocab_bandwidth_ratio_128k_over_2k": vocab_bandwidth_ratio,
        }
    }

    chunk_128 = method["latency_chunk_128"]
    chunk_4096 = method["latency_chunk_4096"]
    chunk_30000 = method["latency_chunk_30000"]
    chunk = {
        "dplena_chunk_sweep": {
            "latency_reduction_128_to_4096": _latency_ms(chunk_128) / _latency_ms(chunk_4096),
            "bandwidth_gain_4096_over_128": (
                chunk_4096["effective_hbm_bandwidth_GBs"] / chunk_128["effective_hbm_bandwidth_GBs"]
            ),
            "saturation_latency_ratio_30000_over_4096": (
                _latency_ms(chunk_30000) / _latency_ms(chunk_4096)
            ),
            "vector_sram_kB_at_4096": _sram_bytes(chunk_4096["workload"])["vector_sram_bytes"] / 1024,
        }
    }

    return {
        "experiments": {
            "table2_sampling_performance": {"results": main},
            "table3_instruction_breakdown": {"results": breakdown},
            "table4_synthesis": {"results": synthesis},
            "functional_equivalence": {"results": functional},
            "figure5_scaling_trends": {"results": scaling},
            "figure5_chunk_size_trend": {"results": chunk},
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
