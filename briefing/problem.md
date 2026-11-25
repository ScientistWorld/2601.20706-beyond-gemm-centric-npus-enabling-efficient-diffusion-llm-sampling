# Problem Definition

## Research Question

Can the sampling phase of diffusion-LLM inference run much faster than on a
GPU, on a small NPU, while making exactly the same decisions as a standard
software implementation?

## Why It Matters

Diffusion language models denoise a block of tokens in parallel. After every
denoising step, a sampling stage processes vocabulary-wide logits for every
position. It picks a token per position, computes a confidence per position,
commits the most confident positions, and updates the token state. This work
is reductions, selection and masked updates, not matrix multiplication. As the
transformer itself gets faster (quantization, optimized kernels), sampling
becomes a large fraction of end-to-end latency, and GEMM-centric accelerators
handle it poorly.

## The Task in This Benchmark

You program a fixed NPU (specified in `data/ISA.md`). It has HBM holding the
logits in MXFP8, a BF16 vector SRAM, separate FP and INT SRAMs, a VLEN-wide
vector unit, scalar units, a top-k unit and a DMA engine. Your submission is
one program per workload. In each denoising step, the program must, for every
position `(b, l)`:

* find the argmax token of its logits (first index on ties);
* write the softmax probability of that token (its confidence) to the FP SRAM;
* commit the argmax token at the `k_t` most confident still-masked positions
  of each batch row, leaving every other position unchanged.

This is the sampling rule of LLaDA-style blocked diffusion decoding, with no
temperature noise. Workloads cover:

* the paper's headline configuration: batch 16, block 32, one step, a
  vocabulary of about 126k, at vector widths 512, 1024 and 2048, with the
  logits of one batch row resident in SRAM;
* edge-mode sweeps over batch size, number of denoising steps, vocabulary size
  and SRAM budget, at vector width 64 with a small SRAM through which the
  vocabulary has to be streamed.

## Success Criteria

* Every decision matches the software reference on logits you cannot see in
  advance: tokens exact, the committed set equal to the top-k by confidence,
  and confidences within 2%.
* Lower sampling latency, i.e. higher speedup over the paper's A6000
  measurement and higher effective bandwidth on the sweeps.
* No more SRAM, area or power than necessary.
