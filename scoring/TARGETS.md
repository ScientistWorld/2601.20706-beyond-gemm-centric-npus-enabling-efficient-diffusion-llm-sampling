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

## Required Correctness Gate
All scored experiments must first pass exact functional agreement with the software sampling reference for token IDs and transfer masks. This gate is required before latency, cycle, or hardware-cost metrics are interpreted.
