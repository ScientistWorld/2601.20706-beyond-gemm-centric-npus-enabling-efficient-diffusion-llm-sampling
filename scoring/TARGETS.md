# Evaluation Targets

## Primary + Constraint: table2_sampling_performance
Tests the central performance claim on the paper's main sampling workload while tracking the storage constraint.
- **Metric:** latency_ms (lower is better)
- **Metric:** speedup_vs_a6000 (higher is better)
- **Metric:** vector_sram_MB (lower is better)
- **Metric:** int_sram_kB (lower is better)
- **Metric:** fp_sram_kB (lower is better)
- **Run:** execute the headline sampling-only benchmark and report SRAM footprint for every compared configuration.

## Ablation: table3_instruction_breakdown
Tests whether the claimed bottlenecks and acceleration opportunities are visible at instruction/category level.
- **Metric:** cycles (lower is better)
- **Metric:** ratio_percent (reported)
- **Run:** collect cycle breakdowns for the largest headline configuration or closest reproduced setting.

## Constraint: table4_synthesis
Tests whether the reported speed configurations remain within the paper's hardware cost envelope.
- **Metric:** vector_area_mm2 (lower is better)
- **Metric:** scalar_area_um2 (lower is better)
- **Metric:** total_power_mW (lower is better)
- **Run:** report post-synthesis or modeled hardware cost for each vector-width configuration.

## Constraint: functional_equivalence
Tests whether faster sampling preserves the same externally visible sampling decisions as the reference implementation.
- **Metric:** argmax_match_rate (higher is better)
- **Metric:** transfer_mask_match_rate (higher is better)
- **Metric:** stable_max_max_abs_error (lower is better)
- **Metric:** committed_fraction (higher is better)
- **Run:** compare candidate outputs against the deterministic software reference on representative workloads before interpreting latency or hardware-cost metrics.

## Secondary Claim: figure5_scaling_trends
Tests whether the sampling stage follows the paper's reported scaling behavior across batch size, denoising steps, and vocabulary size.
- **Metric:** batch_latency_ratio_B32_over_B2 (target near 16)
- **Metric:** batch_linearity_error_percent (lower is better)
- **Metric:** steps_latency_ratio_T32_over_T2 (target near 16)
- **Metric:** steps_linearity_error_percent (lower is better)
- **Metric:** vocab_latency_ratio_128k_over_2k (target near 64)
- **Metric:** vocab_linearity_error_percent (lower is better)
- **Metric:** batch_bandwidth_ratio_B32_over_B2 (target near 1)
- **Metric:** steps_bandwidth_ratio_T32_over_T2 (target near 1)
- **Metric:** vocab_bandwidth_ratio_128k_over_2k (target near 1)
- **Run:** execute the same sampler on the Figure 5-style batch and vocabulary sweeps and compare latency and bandwidth trends.

## Secondary Claim: figure5_chunk_size_trend
Tests whether larger vocabulary chunks amortize transfer/control overhead until the approximate 4k-entry saturation point reported in the paper.
- **Metric:** latency_reduction_128_to_4096 (higher is better)
- **Metric:** bandwidth_gain_4096_over_128 (higher is better)
- **Metric:** saturation_latency_ratio_30000_over_4096 (target near 1)
- **Metric:** vector_sram_kB_at_4096 (lower is better; must stay below the edge-mode SRAM envelope)
- **Run:** execute the chunk-size sweep at V=128k, B=2, T=1 and compare small, saturation-point, and large chunk settings.
