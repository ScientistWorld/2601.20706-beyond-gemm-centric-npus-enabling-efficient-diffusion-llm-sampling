# Evaluation Targets

## Gate (all experiments): functional equivalence
Every step of every workload must reproduce the software reference: exact
argmax tokens (first index on ties), exactly `k_t` committed masked positions
per batch row chosen as the most confident ones, and every position's
confidence within 2% of the reference softmax probability. SRAM accesses must
stay within the workload's budget, and programs must be well formed and
execute at most 12M instructions. Any failure gives the worst value in every
metric below.

## Primary + Constraint: table2_sampling_performance
Headline workload (B=16, L=32, T=1, V of about 126k), one row per VLEN
(512, 1024, 2048).
- **Metric:** speedup_vs_a6000 (higher is better; largest coefficient)
- **Metric:** latency_ms (lower is better; primary_metric field)
- **Metric:** vector_sram_MB (lower is better; constraint)
- **Metric:** vector_area_mm2 (lower is better; constraint, paper Table IV)
- **Metric:** scalar_area_um2 (lower is better; constraint, paper Table IV)
- **Metric:** total_power_mW (lower is better; constraint, paper Table IV)
- **Run:** the headline program for each VLEN on the evaluator's machine model.

## Diagnostic + Benefit: table3_instruction_breakdown
Cycle breakdown of the VLEN-2048 headline workload.
- **Metric:** total_cycles (lower is better; primary)
- **Metric:** vector_cycles, memory_cycles, scalar_cycles, other_cycles (lower is better)
- **Run:** cycle stack of the VLEN-2048 headline program.

## Secondary Claim + Constraint: figure5_sampling_sweeps
Edge mode (L=64, VLEN=64, vector SRAM budget 3*B*L + V_chunk). Rows:
batch_small, batch_large, steps_few, steps_many, vocab_mid, vocab_large,
chunk_mid, chunk_large.
- **Metric:** effective_bandwidth_GBs (higher is better)
- **Metric:** vector_sram_bytes (lower is better; constraint; primary_metric
  field, since the paper reports it exactly at every sweep point)
- **Run:** one program per sweep point on the evaluator's machine model.
