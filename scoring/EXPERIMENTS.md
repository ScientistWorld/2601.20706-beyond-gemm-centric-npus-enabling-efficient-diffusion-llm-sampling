# Experiment Overview

## table2_sampling_performance
Tests whether the reproduced system achieves the paper's central sampling-stage performance claim under the main benchmark workload. This experiment compares latency, speedup, and storage footprint against the reference/GPU baseline while keeping the workload fixed.

## table3_instruction_breakdown
Tests whether the measured runtime is concentrated in the expected broad categories of sampling work. This experiment is a diagnostic for understanding bottlenecks and for comparing future improvements at a category level.

## table4_synthesis
Tests whether the performance result is compatible with the hardware-cost constraints emphasized by the paper. This experiment records area and power so improvements cannot come only from unbounded compute resources.

## functional_equivalence
Tests whether the candidate sampler produces the same externally visible sampling decisions as the software reference. This experiment exists to ensure any speedup preserves the problem definition rather than changing the sampled sequence.

## figure5_scaling_trends
Tests whether the sampler exhibits the paper's secondary scaling claim: latency grows approximately linearly with batch size, denoising steps, and vocabulary size while bandwidth utilization stays stable. This gives future agents a scored surface beyond the single headline workload.

## figure5_chunk_size_trend
Tests whether the sampler exhibits the paper's chunk-size trend: larger vocabulary chunks reduce overhead and improve bandwidth until the design reaches a saturation region, while the on-chip storage footprint remains bounded.
