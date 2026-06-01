# Research Direction

## Research Problem
This benchmark studies efficient execution of diffusion LLM sampling. The research question is how to accelerate repeated vocabulary-wide reduction, selection, and masked-update work while keeping the same sampling semantics as a standard software implementation.

## Core Contribution Area
The scientist must work on sampler execution for diffusion block decoding. Improvements should target the computational, scheduling, memory, or hardware-model aspects of the sampling stage rather than changing the language model or the generation task.

## Approach Scope
In-scope work includes alternative sampling primitive implementations, different scheduling of the same sampling computation, improved memory movement, better cycle modeling, more efficient hardware resource organization, or sharper simulation of the same workload. The method may differ from d-PLENA, but it must still solve the same diffusion sampling primitive problem and expose comparable correctness and hardware-efficiency metrics.

## Out of Bounds
- Replacing diffusion sampling with autoregressive decoding or another generation paradigm.
- Optimizing transformer/model execution instead of the sampling stage for the scored claim.
- Using approximate sampling that does not match the reference token and mask decisions.
- Claiming improvement only through larger hardware budgets, omitted memory traffic, changed precision without equivalence checks, or different workload inputs.
- Evaluating text quality or downstream task accuracy as the main score instead of sampling correctness and efficiency.
