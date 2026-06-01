# Evaluation

## Metrics

- **Functional match:** exact agreement with a software reference for sampled token IDs and position-transfer masks; higher is better, with exact match required for correctness claims.
- **Sampling latency:** elapsed simulated or measured time for the sampling stage only; lower is better.
- **Speedup vs GPU/reference:** baseline latency divided by candidate latency on the same workload; higher is better.
- **HBM bandwidth:** effective external-memory bandwidth during sampling; higher is better when paired with correct outputs and fixed workload.
- **On-chip SRAM footprint:** bytes required for vector, floating-point scalar, and integer scalar storage; lower is better for equivalent performance.
- **Hardware cost:** area and power for evaluated accelerator configurations; lower is better at comparable latency and correctness.

## Baselines and Targets

The main baseline is a software/GPU implementation of the same diffusion sampling workload. The paper reports an NVIDIA RTX A6000 sampling latency of 2.51 ms for the headline workload with batch size 16, block length 32, one denoising step, and vocabulary size about 126k. Reported accelerator targets for the same workload are 3.41 ms, 1.79 ms, and 0.99 ms for increasing vector widths, corresponding to 0.73x, 1.40x, and 2.53x speedup versus the GPU baseline.

Secondary targets cover parameter sweeps over batch size, denoising steps, vocabulary size, and vocabulary chunk size. These should reproduce the paper's qualitative trends: near-linear latency scaling with batch size, denoising steps, and vocabulary size; improved latency and bandwidth as chunk size grows until saturation; and bounded SRAM use in the chunked setting.

## Evaluation Protocol

Evaluate the sampling stage in isolation from transformer execution. Use deterministic logits or recorded model logits so every candidate system sees identical inputs. Compare every run against a software reference before scoring performance.

Run the headline comparison at the paper's reported workload: batch size 16, block length 32, one denoising step, vocabulary size about 126k, and one resident batch of full-block logits per iteration. Run scaling sweeps with generation/block length 64 for batch size, denoising steps, vocabulary size, and chunk size. Report the exact workload, numerical format, clock assumption, and whether logits are chunked or resident for each result.
