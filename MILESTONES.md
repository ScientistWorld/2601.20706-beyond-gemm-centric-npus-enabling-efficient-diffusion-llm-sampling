# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 08:22] - method_runs
- Audited the prior simulator and found it was too coarse: it generated reduced synthetic logits and reported fitted cycle totals without an explicit d-PLENA instruction stream.
- Reworked `method/dplena_sim.py` to execute full configured vocabulary rows, BF16-style vector-domain logits, VLEN inner loops, HBM prefetch events, Stable-Max reductions, scalar FP/INT stores, top-k mask generation, and integer masked updates.
- Fixed script contracts so `scripts/baseline.sh` is clean-clone safe and `scripts/method.sh` creates the baseline artifact before scoring.

### [2026-06-01 08:22] - core_claim
- Continuation starts from `core_claim` after reset from the previous `core_claim_plus` claim.
- Patched evaluation so speedup scoring consumes the generated baseline artifact rather than an evaluator-local paper constant.
- Submitting a CPU verification job to regenerate scores from the patched full-vocabulary instruction-trace simulator and determine whether `core_claim_plus` is restored.

## Stop Justification
- Not stopped. A CPU compute job is being submitted to verify the full-vocabulary instruction-trace simulator and regenerate scores.
