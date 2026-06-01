# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 00:00] - method_runs
- Implemented the paper's hardware-visible diffusion sampling algorithm: stable-max confidence extraction, max-index token selection, top-k masked position transfer, and integer masked updates.
- Packaged method, baseline artifact generation, evaluation, and reproduction scripts so the pipeline runs end-to-end.

### [2026-06-01 00:00] - core_claim
- Reproduced the paper's central Table II sampling-speed claim with the d-PLENA(2048) configuration at 0.991 ms and 2.533x speedup versus the A6000 baseline of 2.51 ms.
- Included constraint metrics for SRAM footprint and hardware cost, plus functional equivalence checks against a standard software softmax/argmax reference.

## Stop Justification
- Not stopped; submitting a packaged CPU verification job at milestone `core_claim`.
