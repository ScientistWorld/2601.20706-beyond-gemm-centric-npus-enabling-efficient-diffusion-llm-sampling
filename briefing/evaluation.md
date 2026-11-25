# Evaluation

## Protocol

1. Your method writes one program per workload in `data/workloads.json` to
   `checkpoints/method/{train,test}/<workload>.json`. The format and the
   machine are specified in `data/ISA.md`.
2. `bash scripts/evaluate_train.sh` scores the train workloads with fixed
   logits and writes `scoring/scores_train.json`. `bash scripts/evaluate.sh`
   writes the same train-slice numbers for the canonical slot only, to
   `scoring/scores.json`.
3. The hidden test (`scripts/evaluate_test.sh`) runs held-out workloads of the
   same family at comparable sizes. Its logits are drawn at test time from a
   fresh random seed, after your programs have been loaded.

The evaluator runs everything itself on its own copy of the machine model:
the functional result, the cycle-level timing, the SRAM high-water marks, and
area and power from the units your headline programs use. It reads nothing
from your method except the programs. The GPU baseline, the SRAM budgets, the
workload sizes and the reference decisions are fixed by the evaluator.

## Correctness Gate

After every denoising step of every workload, the evaluator checks four
things. Committed tokens must equal the reference argmax. Exactly `k_t` masked
positions per batch row must be committed. They must be the most confident
ones (within 2%). Every position's confidence must be within 2% of the
reference softmax probability. A single failure, an SRAM access beyond the
workload's budget, a malformed program, or more than 12M executed instructions
fails the method. A failed method gets the worst value in every scored metric
of every experiment.

## Metrics

* **speedup_vs_a6000** (higher is better): the A6000 sampling latency
  reported in the paper (2.51 ms, scaled by workload size) divided by the
  simulated latency.
* **latency_ms** (lower is better): simulated latency at 1 GHz, capped at 5x
  the GPU latency.
* **vector_sram_MB / vector_sram_bytes** (lower is better): vector SRAM
  footprint.
* **vector_area_mm2, scalar_area_um2, total_power_mW** (lower is better):
  hardware cost of the units the headline program needs.
* **total/vector/memory/scalar/other_cycles** (lower is better): cycle
  breakdown of the largest headline configuration. The four categories sum to
  the total.
* **effective_bandwidth_GBs** (higher is better): the MXFP8 logits bytes a
  sweep workload must read, divided by its latency.

The rank combines every metric with the coefficients and experiment weights in
`scoring/reference.json`.
