# Experiment Overview

All experiments are scored by the evaluator from the submitted programs. A
method that fails the correctness gate on any workload gets the worst value
everywhere.

## table2_sampling_performance (weight 0.55)
Tests the central claim: on the paper's headline sampling workload, an NPU
sampler can beat a modern GPU while making exactly the software reference's
decisions. One row per vector width (512, 1024, 2048). Each row reports
speedup over the paper's A6000 measurement, latency, and the cost side of
that configuration: vector SRAM footprint, datapath area, scalar area and
power. A faster result that needs more SRAM or more hardware pays for it here.

## table3_instruction_breakdown (weight 0.10)
Tests where the time of the largest headline configuration goes. Every cycle
is attributed to vector work, HBM transfers, scalar work or control, and the
categories sum to the total. Less time in each category is better. The row
shows whether an improvement comes from less work or from better overlap.

## figure5_sampling_sweeps (weight 0.35)
Tests the secondary claim that sampling stays efficient across workload sizes
on a small, edge-style accelerator: batch size, number of denoising steps,
vocabulary size and the SRAM budget available for streaming the vocabulary.
Each row reports effective bandwidth (logits bytes per second of sampling;
comparable across rows) and the vector SRAM footprint under that row's
budget. The multi-step rows are also where confidence-based selection
decides which tokens get committed.
