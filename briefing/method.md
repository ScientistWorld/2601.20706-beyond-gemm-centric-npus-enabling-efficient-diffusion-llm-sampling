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

## Reproduction in This Gym

`method/dplena_compiler.py` compiles the paper's flow (Algorithms 1 and 2)
into programs for the NPU of `data/ISA.md`:

- **Performance mode (Table II, R = 1).** Each batch row's whole `L x V`
  logits block is preloaded into vector SRAM with one transfer. For each
  position, one `V_RED_MAX_IDX` pass over the VLEN groups yields the maximum
  and its token index. A second pass overwrites the logits in place with
  `exp(logit - m)` and accumulates their sum (`V_RED_SUM`). The confidence is
  `1 / sum` (`S_RECIP_F`).
- **Edge mode (Figure 5).** The vocabulary is streamed `V_chunk` elements at
  a time. Both passes run per chunk, and the running sum is rescaled by
  `exp(m_old - m_new)` on the scalar FP unit whenever the maximum grows.
- **Phases 2 to 4.** `S_ST_FP` and `S_ST_INT` store confidence and token in
  the decoupled FP and INT SRAMs. `S_MAP_V_FP` maps a batch row's confidences
  into vector SRAM. `I_EQ_MASK` marks masked positions, `V_TOPK_MASK` selects
  the top-k, and two `V_SELECT_INT` apply the masked updates.
- **Memory layout.** It follows the paper's Eq. 2-4.

`baseline/softmax_compiler.py` is the paper's Method 1 (a standard software
softmax) on the same machine, as the weaker baseline: separate max and argmax
passes, a normalisation pass, and in edge mode four HBM passes per position.
