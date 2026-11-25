# Research Direction

## Research Problem
Make diffusion-LLM sampling (vocabulary-wide argmax, softmax confidence, top-k
commitment and masked token update) fast on a small NPU, with exact
equivalence to the software sampler.

## Core Contribution Area
Kernels for the fixed NPU in `data/ISA.md`: how the sampling computation is
formulated, how logits are streamed from HBM through a limited vector SRAM,
how transfers are overlapped with computation, how reductions are scheduled
around unit latencies, and which hardware units the kernel needs (area and
power count).

## Approach Scope
In scope: any reformulation of the sampling computation that gives the same
decisions; different instruction choices and orders; data layouts within the
SRAM budgets; overlap of DMA, vector and scalar work; reducing SRAM, area and
power at equal or better speed.

## Out of Bounds
- Approximate sampling that changes tokens, commitment or confidences beyond
  the 2% tolerance.
- Programs that depend on particular logits (the test logits are fresh).
- Changing the machine model or the evaluator; the hidden test uses its own copy.
- Optimizing the transformer forward pass, which is not part of the workload.
