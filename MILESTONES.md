# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 08:20] - none
- Read the paper and identified the core reproducible artifact as the d-PLENA diffusion-sampling primitive flow and cycle/resource model.
- Implemented initial method, baseline, evaluator, scoring reference, and scripts; scheduler validation is pending.

### [2026-06-01 08:45] - method_runs
- CPU job `cbc92a0f-f36` completed successfully and ran the simulator, baseline artifact, evaluator, and validator end to end.
- The first scored Table II latency exposed a cycle-accounting issue, so the next job regenerates corrected scores before claiming `core_claim`.

### [2026-06-01 09:05] - core_claim
- CPU job `1bc2e3e1-f40` completed successfully after the cycle/SRAM accounting fix.
- Reproduced the headline Table II result: d-PLENA(2048) latency 0.991 ms and 2.533x speedup versus the paper's 0.99 ms and 2.53x, with the paper's SRAM constraints matched within reporting precision.
- Reproduced the Table III instruction breakdown closely and scored functional equivalence against the software reference.

## Stop Justification
- Completed at milestone `core_claim`.
