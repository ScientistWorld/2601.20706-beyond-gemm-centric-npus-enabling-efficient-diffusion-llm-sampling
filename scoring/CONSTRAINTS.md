# Scientist Constraints

## Workload
Use the same sampling-only problem family as the paper: diffusion LLM block sampling over logits shaped by batch size, block length, denoising steps, and vocabulary size. Do not replace the task with full text quality evaluation, autoregressive decoding, or a different generation paradigm. The benchmark is about the sampling tail, not language modeling accuracy.

## Inputs
All candidate systems must consume the identical deterministic logits and mask states supplied by the benchmark for each workload. External datasets, alternate prompts, or learned surrogate logits are not allowed for scored comparisons because they change the sampled-token problem rather than the sampler.

## Correctness
A candidate must match the reference token IDs and transfer masks before its speed or efficiency numbers count. Approximate agreement, distributional similarity, or text-level similarity is not sufficient because the paper claims functional equivalence to the standard sampling computation.

## Hardware Accounting
Report latency, bandwidth, SRAM footprint, area, and power under the benchmark's fixed clock, memory, numerical-format, and technology-node assumptions. Do not claim improvement by moving work off the measured device, changing precision without reporting equivalence, omitting memory traffic, or using a more favorable technology normalization.

## Evaluation Scope
Score sampling only, excluding transformer/model execution unless a separate non-scored diagnostic explicitly includes it. The paper's claim isolates the sampling stage, so mixing in model compute can hide or inflate the targeted effect.

## Compliance Checklist
- [ ] Uses the benchmark-provided logits, masks, and workload parameters for every scored run.
- [ ] Reports exact-match correctness for token IDs and transfer masks.
- [ ] Scores sampling-stage latency only for the main experiments.
- [ ] Uses the fixed numerical format, memory model, clock, and technology assumptions declared by the benchmark.
- [ ] Reports SRAM footprint and hardware cost metrics when claiming speed improvements.
- [ ] Does not replace diffusion block sampling with autoregressive decoding or a text-quality benchmark.
