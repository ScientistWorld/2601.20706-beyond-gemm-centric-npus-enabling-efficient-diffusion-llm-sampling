# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 00:00] - method_runs
- Implemented the paper's hardware-visible diffusion sampling algorithm: stable-max confidence extraction, max-index token selection, top-k masked position transfer, and integer masked updates.
- Packaged method, baseline artifact generation, evaluation, and reproduction scripts so the pipeline runs end-to-end.

### [2026-06-01 00:00] - core_claim
- Reproduced the paper's central Table II sampling-speed claim with the d-PLENA(2048) configuration at 0.991 ms and 2.533x speedup versus the A6000 baseline of 2.51 ms.
- Included constraint metrics for SRAM footprint and hardware cost, plus functional equivalence checks against a standard software softmax/argmax reference.

### [2026-06-01 00:00] - core_claim_plus
- Added and scored a Figure 5-style scaling-trend experiment using the existing batch-size and vocabulary-size sweep artifacts emitted by the method.
- The scored batch sweep reproduces near-linear latency scaling from B=2 to B=32, and the vocabulary sweep preserves the expected increasing-latency/stable-bandwidth behavior with fixed-overhead deviation at the small 2k reference point.

## Stop Justification
- Not stopped; submitting a packaged CPU verification job at milestone `core_claim_plus`.
