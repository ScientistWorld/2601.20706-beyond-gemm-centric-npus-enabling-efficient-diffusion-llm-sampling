#!/usr/bin/env python3
"""Visible train-slice scorer for method artifacts.

This evaluator reads the same JSON artifacts as scripts/evaluate.sh and does
not import method/.  It scores the nominal headline, breakdown, and synthesis
dimensions that future agents may inspect during development.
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


def _merge_unique(target: dict, source: dict, artifact: Path, experiment: str) -> None:
    overlap = sorted(set(target) & set(source))
    if overlap:
        raise ValueError(
            f"{artifact} produces duplicate result keys for {experiment}: {overlap}. "
            "Pass one artifact explicitly when comparing artifacts with the same result names."
        )
    target.update(source)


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
    a6000_latency = baseline["table2_a6000"]["latency_ms"]
    for name, result in method.items():
        if not name.startswith("table2_vlen"):
            continue
        sram = result["sram_bytes"]
        main[f"dplena_{name.rsplit('vlen', 1)[1]}"] = {
            "latency_ms": result["latency_ms"],
            "speedup_vs_a6000": a6000_latency / result["latency_ms"],
            "vector_sram_MB": sram["vector_sram_bytes"] / 1_000_000,
            "int_sram_kB": sram["int_sram_bytes"] / 1024,
            "fp_sram_kB": sram["fp_sram_bytes"] / 1024,
        }
    return main


def _score_table3(method_blob: dict) -> dict:
    method = method_blob["results"]
    cycles_by_category = method["table2_vlen2048"]["cycle_breakdown"]
    total = sum(cycles_by_category.values())
    breakdown = {}
    for category in ("vector", "memory", "scalar", "other"):
        cycles = cycles_by_category[category]
        breakdown[f"dplena_2048_{category}"] = {
            "cycles": cycles,
            "ratio_percent": 100.0 * cycles / total,
        }
    breakdown["dplena_2048_total"] = {"cycles": total, "ratio_percent": 100.0}
    return breakdown


def _score_table4(method_blob: dict) -> dict:
    synthesis = {}
    for key, result in method_blob["synthesis"].items():
        synthesis[f"dplena_{key.replace('vlen', '')}"] = result
    return synthesis


def build_scores(method_artifacts: list[Path], baseline_artifact: Path) -> dict:
    baseline_blob = _load(baseline_artifact)
    table2: dict = {}
    table3: dict = {}
    table4: dict = {}

    for artifact in method_artifacts:
        method_blob = _load(artifact)
        _merge_unique(table2, _score_table2(method_blob, baseline_blob), artifact, "table2_sampling_performance")
        _merge_unique(table3, _score_table3(method_blob), artifact, "table3_instruction_breakdown")
        _merge_unique(table4, _score_table4(method_blob), artifact, "table4_synthesis")

    return {
        "_slice": "train",
        "_method_artifacts": [str(path) for path in method_artifacts],
        "experiments": {
            "table2_sampling_performance": {"_slice": "train", "results": table2},
            "table3_instruction_breakdown": {"_slice": "train", "results": table3},
            "table4_synthesis": {"_slice": "train", "results": table4},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-artifact", action="append", default=[])
    parser.add_argument("--baseline-artifact", default="checkpoints/gpu_baseline.json")
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    artifacts = [Path(path) for path in args.method_artifact]
    if not artifacts:
        artifacts = _discover_method_artifacts(Path(args.checkpoint_dir))

    scores = build_scores(artifacts, Path(args.baseline_artifact))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
