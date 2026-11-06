# Beyond GEMM-Centric NPUs: Enabling Efficient Diffusion LLM Sampling

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.20706"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.20706-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.20706](https://arxiv.org/abs/2601.20706) |
|:---|:---|
| **Domain** | Computer architecture / accelerator simulation / diffusion LLM inference |
| **TL;DR** | The paper targets the sampling bottleneck in diffusion language models with NPU primitives and a cycle model for reduction-, selection-, and masked-update-heavy decoding. |

## Summary

Diffusion LLMs can denoise many tokens in parallel, but their sampling stage repeatedly scans vocabulary-wide logits and performs reductions, top-k selection, and masked token updates. These operations are poorly matched to GEMM-centric NPUs and can dominate inference latency as model-side kernels improve. The paper proposes d-PLENA, an extension of a PLENA-style accelerator stack with non-GEMM vector/scalar sampling primitives, phased memory reuse, and a mixed-precision memory hierarchy. Evaluation uses cycle-accurate simulation and RTL-level checks to compare sampling latency, bandwidth, SRAM use, area, and power against GPU and hardware configurations.

## Problem

Can the sampling phase of diffusion language model inference be executed substantially faster and more efficiently than a conventional GPU baseline while preserving the exact token-selection behavior of a standard software implementation?

## The paper's method

The paper introduces d-PLENA, a PLENA-style NPU extension for diffusion LLM sampling. Its contribution is not a new language model; it is a hardware/software execution path for the non-GEMM sampling primitives that follow each diffusion denoising step.

## Key results of the paper

- Sampling latency scales predictably with batch size, diffusion steps, and vocabulary size while maintaining stable bandwidth utilization.
- Larger vocabulary chunk sizes improve latency and bandwidth until saturation, showing that near-peak behavior does not require full-logit SRAM residency in the edge setting.
- On the paper's headline workload, the largest d-PLENA configuration reports up to 2.53x sampling speedup over an NVIDIA RTX A6000 under the paper's normalization assumptions.

## Run it

```bash
pip install sciworld
sw research 2601.20706 --mode innovate --agent claude-code
sw evaluate 2601.20706
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

