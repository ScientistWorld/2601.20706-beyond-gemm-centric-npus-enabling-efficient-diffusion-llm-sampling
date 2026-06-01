# Paper's Method

## Key Contribution

The paper introduces d-PLENA, a PLENA-style NPU extension for diffusion LLM sampling. Its contribution is not a new language model; it is a hardware/software execution path for the non-GEMM sampling primitives that follow each diffusion denoising step.

## Approach

d-PLENA reorganizes the standard sampling flow into hardware-visible phases. Vocabulary logits are streamed from HBM into vector SRAM, reduced to obtain per-position confidence and token candidates, written into separate floating-point and integer scalar memories, remapped for top-k position selection, and finally applied through masked integer updates.

The core computational transformation is a stable softmax-compatible reduction path: compute the maximum logit, exponentiate shifted logits, accumulate the shifted exponential sum, and derive the winning-token probability from the reciprocal of that sum. The same stream also identifies the token index. The paper exposes these steps through lightweight instructions for max-index reduction, scalar stores, scalar-to-vector mapping, top-k masked selection, and integer masked select.

The architecture separates vector data, floating-point scalars, and integer token IDs into distinct SRAM domains. This reduces fragmentation and keeps high-throughput vector operations separate from token-control traffic. The evaluation framework combines a cycle-accurate simulator, PyTorch reference checks, Cocotb RTL verification, and post-synthesis area/power estimates.

## Main Claims

Primary claim: specialized non-GEMM sampling primitives can accelerate diffusion LLM sampling over a GPU baseline while preserving functional equivalence to the software reference.

Secondary claims:

- The proposed sampling flow has predictable scaling with batch size, denoising steps, and vocabulary size.
- Chunked vocabulary processing can reduce SRAM demand while maintaining useful bandwidth and latency behavior.
- The hardware cost scales mainly with vector width, while scalar/control overhead remains small.
