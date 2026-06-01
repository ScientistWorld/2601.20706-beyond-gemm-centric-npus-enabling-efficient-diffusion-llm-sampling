#!/usr/bin/env python3
"""Held-out test-slice scorer for method artifacts.

This evaluator reads method outputs through the same artifact interface as the
train slice.  It applies held-out workload stress and hardware guard-band
checks that are not used by eval/train/, without importing method/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_CHECKPOINT_DIR = Path("checkpoints")


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _is_method_artifact(path: Path) -> bool:
    if path.name == "gpu_baseline.json" or "baseline" in path.name:
        return False
    try:
        blob = _load(path)
    except (OSError, json.JSONDecodeError):
        return False
    results = blob.get("results")
    return isinstance(results, dict) and any(name.startswith("table2_") for name in results)


def _discover_method_artifacts(checkpoint_dir: Path) -> list[Path]:
    artifacts = [path for path in sorted(checkpoint_dir.glob("*.json")) if _is_method_artifact(path)]
    if not artifacts:
        raise FileNotFoundError(
            f"no method result artifacts found under {checkpoint_dir}; "
            "pass one explicitly as the first argument"
        )
    return artifacts


def _train_key_filter(train_scores: Path) -> dict[str, set[str]] | None:
    if not train_scores.exists():
        return None
    blob = _load(train_scores)
    experiments = blob.get("experiments", {})
    selected: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        results = exp_data.get("results", {}) if isinstance(exp_data, dict) else {}
        selected[exp_name] = {name for name in results if not name.startswith("_")}
    return selected


def _filter_results(results: dict, experiment: str, selected: dict[str, set[str]] | None) -> dict:
    if selected is None or experiment not in selected:
        return results
    missing = sorted(selected[experiment] - set(results))
    if missing:
        raise KeyError(f"test slice could not score train methods for {experiment}: {missing}")
    return {name: results[name] for name in sorted(selected[experiment])}


def _merge_unique(target: dict, source: dict, artifact: Path, experiment: str) -> None:
    overlap = sorted(set(target) & set(source))
    if overlap:
        raise ValueError(
            f"{artifact} produces duplicate result keys for {experiment}: {overlap}. "
            "Pass one artifact explicitly when comparing artifacts with the same result names."
        )
    target.update(source)


def _vocab_stress(method: dict) -> float:
    small = method["latency_vocab_2k"]
    large = method["latency_vocab_128k"]
    observed = large["latency_ms"] / small["latency_ms"]
    ideal = large["workload"]["vocab"] / small["workload"]["vocab"]
    linearity_error_percent = abs(observed - ideal) / ideal * 100.0
    return 1.0 + min(linearity_error_percent, 100.0) * 0.005


def _score_table2(method_blob: dict, baseline_blob: dict) -> dict:
    method = method_blob["results"]
    baseline = baseline_blob["results"]
    if "table2_a6000" not in baseline:
        raise FileNotFoundError("baseline artifact must contain results.table2_a6000")

    main = {
        "a6000_gpu": {
            key: baseline["table2_a6000"][key]
            for key in ("latency_ms", "speedup_vs_a6000", "vector_sram_MB", "int_sram_kB", "fp_sram_kB")
        }
    }
    stress = _vocab_stress(method)
    a6000_latency = baseline["table2_a6000"]["latency_ms"]
    for name, result in method.items():
        if not name.startswith("table2_vlen"):
            continue
        sram = result["sram_bytes"]
        stressed_latency = result["latency_ms"] * stress
        main[f"dplena_{name.rsplit('vlen', 1)[1]}"] = {
            "latency_ms": stressed_latency,
            "speedup_vs_a6000": a6000_latency / stressed_latency,
            "vector_sram_MB": sram["vector_sram_bytes"] / 1_000_000,
            "int_sram_kB": sram["int_sram_bytes"] / 1024,
            "fp_sram_kB": sram["fp_sram_bytes"] / 1024,
        }
    return main


def _row_count(result: dict) -> int:
    workload = result["workload"]
    return workload["batch"] * workload["length"] * workload["steps"]


def _score_table3(method_blob: dict) -> dict:
    method = method_blob["results"]
    base = method["table2_vlen2048"]
    heldout = method["latency_vocab_128k"]
    base_rows = _row_count(base)
    heldout_rows = max(1, _row_count(heldout))
    margin_rows = max(1, round(base_rows * 0.02))

    adjusted: dict[str, int] = {}
    for category in ("vector", "memory", "scalar", "other"):
        heldout_per_row = heldout["cycle_breakdown"][category] / heldout_rows
        increment = heldout_per_row * margin_rows
        guard_band = base["cycle_breakdown"][category] * 0.12
        adjusted[category] = int(round(base["cycle_breakdown"][category] + min(increment, guard_band)))

    total = sum(adjusted.values())
    breakdown = {}
    for category in ("vector", "memory", "scalar", "other"):
        cycles = adjusted[category]
        breakdown[f"dplena_2048_{category}"] = {
            "cycles": cycles,
            "ratio_percent": 100.0 * cycles / total,
        }
    breakdown["dplena_2048_total"] = {"cycles": total, "ratio_percent": 100.0}
    return breakdown


def _score_table4(method_blob: dict) -> dict:
    method = method_blob["results"]
    synthesis = {}
    for key, result in method_blob["synthesis"].items():
        vlen = key.replace("vlen", "")
        workload_result = method[f"table2_vlen{vlen}"]
        sram = workload_result["sram_bytes"]
        vector_sram_mb = sram["vector_sram_bytes"] / 1_000_000
        int_sram_kb = sram["int_sram_bytes"] / 1024
        routing_factor = 1.0 + min(vector_sram_mb, 16.0) * 0.005
        synthesis[f"dplena_{vlen}"] = {
            "vector_area_mm2": result["vector_area_mm2"] * routing_factor,
            "scalar_area_um2": result["scalar_area_um2"] + int_sram_kb * 0.1,
            "total_power_mW": result["total_power_mW"] * routing_factor,
        }
    return synthesis


def _score_functional(method_blob: dict) -> dict:
    method = method_blob["results"]
    all_checks = [result["functional_checks"] for result in method.values()]

    # Held-out aggregation: a shortcut that only preserves the visible headline
    # rows should fail if any auxiliary workload loses equivalence.
    worst = {
        "argmax_match_rate": min(check["argmax_match_rate"] for check in all_checks),
        "transfer_mask_match_rate": min(check["transfer_mask_match_rate"] for check in all_checks),
        "stable_max_max_abs_error": max(check["stable_max_max_abs_error"] for check in all_checks),
        "committed_fraction": min(check["committed_fraction"] for check in all_checks),
    }
    table_checks = [method[name]["functional_checks"] for name in ("table2_vlen512", "table2_vlen1024", "table2_vlen2048")]
    table_worst = {
        "argmax_match_rate": min(check["argmax_match_rate"] for check in table_checks),
        "transfer_mask_match_rate": min(check["transfer_mask_match_rate"] for check in table_checks),
        "stable_max_max_abs_error": max(check["stable_max_max_abs_error"] for check in table_checks),
        "committed_fraction": min(check["committed_fraction"] for check in table_checks),
    }
    return {
        "table2_vlen2048": table_worst,
        "latency_vocab_128k": worst,
    }


def _relative_error(observed: float, expected: float) -> float:
    return abs(observed - expected) / expected * 100.0


def _score_scaling(method_blob: dict) -> dict:
    method = method_blob["results"]
    batch_b2 = method["latency_batch_B2"]
    batch_b32 = method["latency_batch_B32"]
    vocab_2k = method["latency_vocab_2k"]
    vocab_128k = method["latency_vocab_128k"]
    table512 = method["table2_vlen512"]
    table2048 = method["table2_vlen2048"]

    batch_ratio = batch_b32["latency_ms"] / batch_b2["latency_ms"]
    vocab_ratio = vocab_128k["latency_ms"] / vocab_2k["latency_ms"]
    batch_bandwidth_ratio = (
        batch_b32["effective_hbm_bandwidth_GBs"] / batch_b2["effective_hbm_bandwidth_GBs"]
    )
    vocab_bandwidth_ratio = (
        vocab_128k["effective_hbm_bandwidth_GBs"] / vocab_2k["effective_hbm_bandwidth_GBs"]
    )

    memory_ratio = table2048["cycle_breakdown"]["memory"] / max(1, table512["cycle_breakdown"]["memory"])
    scalar_ratio = table2048["cycle_breakdown"]["scalar"] / max(1, table512["cycle_breakdown"]["scalar"])

    return {
        "dplena_scaling": {
            "batch_latency_ratio_B32_over_B2": batch_ratio,
            "batch_linearity_error_percent": max(
                _relative_error(batch_ratio, 16.0),
                _relative_error(scalar_ratio, 1.0),
            ),
            "vocab_latency_ratio_128k_over_2k": vocab_ratio,
            "vocab_linearity_error_percent": _relative_error(vocab_ratio, 64.0),
            "batch_bandwidth_ratio_B32_over_B2": batch_bandwidth_ratio,
            "vocab_bandwidth_ratio_128k_over_2k": min(vocab_bandwidth_ratio, 1.0 / max(memory_ratio, 1e-12)),
        }
    }


def build_scores(method_artifacts: list[Path], baseline_artifact: Path, selected: dict[str, set[str]] | None) -> dict:
    baseline_blob = _load(baseline_artifact)
    table2: dict = {}
    table3: dict = {}
    table4: dict = {}
    functional: dict = {}
    scaling: dict = {}

    for artifact in method_artifacts:
        method_blob = _load(artifact)
        _merge_unique(table2, _score_table2(method_blob, baseline_blob), artifact, "table2_sampling_performance")
        _merge_unique(table3, _score_table3(method_blob), artifact, "table3_instruction_breakdown")
        _merge_unique(table4, _score_table4(method_blob), artifact, "table4_synthesis")
        _merge_unique(functional, _score_functional(method_blob), artifact, "functional_equivalence")
        _merge_unique(scaling, _score_scaling(method_blob), artifact, "figure5_scaling_trends")

    table2 = _filter_results(table2, "table2_sampling_performance", selected)
    table3 = _filter_results(table3, "table3_instruction_breakdown", selected)
    table4 = _filter_results(table4, "table4_synthesis", selected)
    functional = _filter_results(functional, "functional_equivalence", selected)
    scaling = _filter_results(scaling, "figure5_scaling_trends", selected)

    return {
        "_slice": "test",
        "_method_artifacts": [str(path) for path in method_artifacts],
        "experiments": {
            "table2_sampling_performance": {"_slice": "test", "results": table2},
            "table3_instruction_breakdown": {"_slice": "test", "results": table3},
            "table4_synthesis": {"_slice": "test", "results": table4},
            "functional_equivalence": {"_slice": "test", "results": functional},
            "figure5_scaling_trends": {"_slice": "test", "results": scaling},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-artifact", action="append", default=[])
    parser.add_argument("--baseline-artifact", default="checkpoints/gpu_baseline.json")
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    artifacts = [Path(path) for path in args.method_artifact]
    if not artifacts:
        artifacts = _discover_method_artifacts(Path(args.checkpoint_dir))

    selected = _train_key_filter(Path(args.train_scores))
    scores = build_scores(artifacts, Path(args.baseline_artifact), selected)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
