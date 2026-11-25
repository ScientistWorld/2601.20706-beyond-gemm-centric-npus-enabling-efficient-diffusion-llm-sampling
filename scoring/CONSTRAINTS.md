# Scientist Constraints

## Workload and Inputs
The task is blocked diffusion-LLM sampling: argmax token, softmax confidence
and top-k commitment per denoising step, as specified in `briefing/problem.md`
and `data/ISA.md`. The evaluator supplies the logits (MXFP8 in HBM) and the
initial token state. Programs cannot see the test logits; they are drawn when
the test runs.

## Fixed Machine
Clock, HBM bandwidth and latency, unit latencies, instruction semantics,
number formats, SRAM budgets per workload, the area/power model and the A6000
baseline are all fixed by the evaluator (`eval/test/`). Editing your copy in
`eval/train/` changes nothing in the hidden test. Improvements must come from
the programs you submit: scheduling, data layout, overlap, instruction choice,
and use of the SRAM budget.

## Correctness
Every step must match the reference decisions (see `scoring/TARGETS.md`). The
confidence of every position must be written, even when every masked position
is committed anyway (single-step workloads). Approximate tokens or confidences
beyond 2% fail the method.

## Accounting
Latency, cycle breakdown, SRAM footprint, area and power are computed by the
evaluator from the programs. No self-reported number is read.

## Compliance Checklist
- [ ] One valid program per train and test workload in `checkpoints/method/`.
- [ ] Every program passes the correctness gate on fresh logits.
- [ ] No SRAM access beyond the workload's budget.
- [ ] No dependence on the train logits (the test logits are different).
