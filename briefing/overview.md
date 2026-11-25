# Overview

- **Paper ID:** 2601.20706
- **Title:** Beyond GEMM-Centric NPUs: Enabling Efficient Diffusion LLM Sampling
- **Domain:** Computer architecture / accelerator simulation / diffusion LLM inference
- **TL;DR:** The paper targets the sampling bottleneck in diffusion language models with NPU primitives and a cycle model for reduction-, selection-, and masked-update-heavy decoding.

## Short Summary

Diffusion LLMs can denoise many tokens in parallel, but their sampling stage repeatedly scans vocabulary-wide logits and performs reductions, top-k selection, and masked token updates. These operations are poorly matched to GEMM-centric NPUs and can dominate inference latency as model-side kernels improve. The paper proposes d-PLENA, an extension of a PLENA-style accelerator stack with non-GEMM vector/scalar sampling primitives, phased memory reuse, and a mixed-precision memory hierarchy. Evaluation uses cycle-accurate simulation and RTL-level checks to compare sampling latency, bandwidth, SRAM use, area, and power against GPU and hardware configurations.

## Key Results

- Sampling latency scales predictably with batch size, diffusion steps, and vocabulary size while maintaining stable bandwidth utilization.
- Larger vocabulary chunk sizes improve latency and bandwidth until saturation, showing that near-peak behavior does not require full-logit SRAM residency in the edge setting.
- On the paper's headline workload, the largest d-PLENA configuration reports up to 2.53x sampling speedup over an NVIDIA RTX A6000 under the paper's normalization assumptions.

## This Benchmark

Methods submit programs for a fixed NPU model (`data/ISA.md`). The evaluator
runs them on logits it generates and checks every sampling decision. It
computes latency, cycle breakdown, SRAM footprint, area and power itself.
