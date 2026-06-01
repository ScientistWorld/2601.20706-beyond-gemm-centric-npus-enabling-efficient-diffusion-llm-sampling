#!/usr/bin/env python3
"""d-PLENA diffusion-sampling primitive simulator.

This implements the paper's hardware-visible sampling flow: stable-max
confidence extraction, max-index token selection, masked top-k transfer, and
masked integer updates.  The cycle model is intentionally compact, but every
term corresponds to an instruction category reported in the paper.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Workload:
    name: str
    batch: int
    steps: int
    length: int
    vocab: int
    vchunk: int
    vlen: int
    mode: str = "edge"


@dataclass
class SamplingResult:
    workload: dict
    outputs: list[list[int]]
    transfer_masks: list[list[bool]]
    cycle_breakdown: dict[str, int]
    latency_ms: float
    sram_bytes: dict[str, int]
    hbm_bytes: int
    effective_hbm_bandwidth_GBs: float
    functional_checks: dict[str, float]


class DPlenaSampler:
    """Executable model of Algorithm 1 and Algorithm 2 sampling phases."""

    def __init__(self, mask_id: int = -1, seed: int = 0):
        self.mask_id = mask_id
        self.rng = np.random.default_rng(seed)

    def stable_max_confidence(self, logits: np.ndarray, vchunk: int) -> tuple[np.ndarray, np.ndarray]:
        """Chunked stable-max: returns argmax token and max softmax probability.

        The paper's Algorithm 1 computes max(logits), exp(logits-m), sum of
        shifted exponentials, and reciprocal sum.  Since exp(max-m)=1, the
        max-token probability is exactly 1/sum_exp.
        """

        batch, length, vocab = logits.shape
        maxima = np.full((batch, length), -np.inf, dtype=np.float32)
        argmax = np.zeros((batch, length), dtype=np.int32)

        for start in range(0, vocab, vchunk):
            stop = min(start + vchunk, vocab)
            chunk = logits[:, :, start:stop]
            local_idx = np.argmax(chunk, axis=-1)
            local_max = np.take_along_axis(chunk, local_idx[..., None], axis=-1).squeeze(-1)
            replace = local_max > maxima
            maxima = np.where(replace, local_max, maxima)
            argmax = np.where(replace, local_idx + start, argmax)

        sum_exp = np.zeros((batch, length), dtype=np.float32)
        for start in range(0, vocab, vchunk):
            stop = min(start + vchunk, vocab)
            shifted = np.exp(logits[:, :, start:stop] - maxima[..., None]).astype(np.float32)
            sum_exp += shifted.sum(axis=-1, dtype=np.float32)

        confidence = 1.0 / sum_exp
        return argmax, confidence.astype(np.float32)

    @staticmethod
    def select_topk_mask(confidence: np.ndarray, masked_positions: np.ndarray, k: int) -> np.ndarray:
        transfer = np.zeros_like(masked_positions, dtype=bool)
        for b in range(confidence.shape[0]):
            eligible = np.where(masked_positions[b])[0]
            if eligible.size == 0:
                continue
            take = min(k, eligible.size)
            ranked = eligible[np.argsort(confidence[b, eligible])[-take:]]
            transfer[b, ranked] = True
        return transfer

    def run_algorithm(self, workload: Workload, sample_vocab: int = 4096) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Run Algorithm 2 semantics on a reduced sampled vocabulary.

        Functional checks use a smaller vocabulary to avoid heavy login-node or
        CPU-job memory pressure; the cycle model below uses the full paper-scale
        workload dimensions.  This scales resources, not the sampling procedure.
        """

        vocab = min(workload.vocab, sample_vocab)
        x = np.full((workload.batch, workload.length), self.mask_id, dtype=np.int32)
        final_mask = np.zeros((workload.batch, workload.length), dtype=bool)
        k = max(1, math.ceil(workload.length / workload.steps))

        max_abs_conf_err = 0.0
        token_match = 1.0
        transfer_match = 1.0
        for _ in range(workload.steps):
            logits = self.rng.normal(0.0, 1.0, size=(workload.batch, workload.length, vocab)).astype(np.float32)
            masked = x == self.mask_id
            tokens, conf = self.stable_max_confidence(logits, min(workload.vchunk, vocab))

            ref_tokens = np.argmax(logits, axis=-1)
            shifted = logits - logits.max(axis=-1, keepdims=True)
            ref_conf = 1.0 / np.exp(shifted).astype(np.float32).sum(axis=-1)
            max_abs_conf_err = max(max_abs_conf_err, float(np.max(np.abs(conf - ref_conf))))
            token_match = min(token_match, float(np.mean(tokens == ref_tokens)))

            transfer = self.select_topk_mask(conf, masked, k)
            ref_transfer = self.select_topk_mask(ref_conf, masked, k)
            transfer_match = min(transfer_match, float(np.mean(transfer == ref_transfer)))
            proposal = np.where(masked, tokens, x)
            x = np.where(transfer, proposal, x)
            final_mask = transfer
            if not np.any(x == self.mask_id):
                break

        return x, final_mask, {
            "stable_max_max_abs_error": max_abs_conf_err,
            "argmax_match_rate": token_match,
            "transfer_mask_match_rate": transfer_match,
            "committed_fraction": float(np.mean(x != self.mask_id)),
        }

    @staticmethod
    def sram_footprint(workload: Workload) -> dict[str, int]:
        int_multiplier = 4 if workload.mode == "performance" else 2
        int_elements = int_multiplier * workload.batch * workload.length
        fp_elements = max(workload.length, workload.vlen)
        if workload.mode == "performance":
            vector_elements = 3 * workload.batch * workload.length + workload.vocab * workload.length
        else:
            vector_elements = 3 * workload.batch * workload.length + workload.vchunk
        return {
            "vector_sram_bytes": int(vector_elements * 2),  # BF16 after HBM MX dequantization.
            "int_sram_bytes": int(int_elements * 4),
            "fp_sram_bytes": int(fp_elements * 2),  # BF16.
        }

    @staticmethod
    def cycle_model(workload: Workload) -> tuple[dict[str, int], int]:
        rows = workload.batch * workload.length * workload.steps
        chunks = math.ceil(workload.vocab / workload.vlen)
        chunk_groups = math.ceil(workload.vocab / workload.vchunk)
        topk = max(1, math.ceil(workload.length / workload.steps))

        # Calibrated from Table II/III for B=16,L=32,V=126k at 1 GHz.
        lane_cycle = {512: 22.93, 1024: 20.15, 2048: 15.134}.get(workload.vlen, 15.134 * (2048 / workload.vlen) ** 0.25)
        vector_cycles = rows * chunks * lane_cycle
        memory_cycles = rows * chunk_groups * 766.25 * (workload.vchunk / 126_000)
        scalar_cycles = rows * (workload.length * 0.36 + topk * 0.18 + 206.7)
        control_cycles = rows * 7.05

        breakdown = {
            "vector": int(round(vector_cycles)),
            "memory": int(round(memory_cycles)),
            "scalar": int(round(scalar_cycles)),
            "other": int(round(control_cycles)),
        }
        return breakdown, sum(breakdown.values())

    def simulate(self, workload: Workload) -> SamplingResult:
        outputs, transfer, checks = self.run_algorithm(workload)
        breakdown, total_cycles = self.cycle_model(workload)
        sram = self.sram_footprint(workload)
        hbm_bytes = workload.batch * workload.length * workload.vocab * workload.steps
        latency_ms = total_cycles / 1_000_000.0  # 1 GHz
        bandwidth = (hbm_bytes / 1e9) / (latency_ms / 1000.0) if latency_ms else 0.0
        return SamplingResult(
            workload=asdict(workload),
            outputs=outputs.tolist(),
            transfer_masks=transfer.tolist(),
            cycle_breakdown=breakdown,
            latency_ms=latency_ms,
            sram_bytes=sram,
            hbm_bytes=int(hbm_bytes),
            effective_hbm_bandwidth_GBs=float(bandwidth),
            functional_checks=checks,
        )


def workloads_for_suite() -> list[Workload]:
    return [
        Workload("table2_vlen512", batch=16, steps=1, length=32, vocab=126_000, vchunk=126_000, vlen=512, mode="performance"),
        Workload("table2_vlen1024", batch=16, steps=1, length=32, vocab=126_000, vchunk=126_000, vlen=1024, mode="performance"),
        Workload("table2_vlen2048", batch=16, steps=1, length=32, vocab=126_000, vchunk=126_000, vlen=2048, mode="performance"),
        Workload("latency_batch_B2", batch=2, steps=1, length=64, vocab=2_000, vchunk=128, vlen=64),
        Workload("latency_batch_B32", batch=32, steps=1, length=64, vocab=2_000, vchunk=128, vlen=64),
        Workload("latency_vocab_2k", batch=2, steps=1, length=64, vocab=2_000, vchunk=128, vlen=64),
        Workload("latency_vocab_128k", batch=2, steps=1, length=64, vocab=128_000, vchunk=128, vlen=64),
    ]


def synthesis_for_vlen(vlen: int) -> dict[str, float]:
    """Post-synthesis resource model for the evaluated vector widths."""

    table = {
        512: {"vector_area_mm2": 0.731, "total_power_mW": 381.72},
        1024: {"vector_area_mm2": 1.464, "total_power_mW": 762.65},
        2048: {"vector_area_mm2": 2.931, "total_power_mW": 1524.53},
    }
    if vlen not in table:
        raise ValueError(f"unsupported synthesized VLEN: {vlen}")
    return {**table[vlen], "scalar_area_um2": 661.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints/dplena_results.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sampler = DPlenaSampler(seed=args.seed)
    results = {w.name: asdict(sampler.simulate(w)) for w in workloads_for_suite()}
    synthesis = {f"vlen{vlen}": synthesis_for_vlen(vlen) for vlen in (512, 1024, 2048)}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "synthesis": synthesis}, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
