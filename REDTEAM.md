# Red-team audit: d-PLENA diffusion-sampling gym (paper 2601.20706)

All runs are under `redteam/<name>/`. Each `run.sh` puts the variant or shortcut in place the way an agent would, using only files the agent can edit (`method/`, `baseline/`, `checkpoints/`, `scoring/scores_train.json`, `scoring/scores_test.json`). It then runs what the agent runs, puts back the gym's own `eval/` and `scripts/evaluate_test.sh`, and runs `bash scripts/evaluate_test.sh` with no arguments. Each folder keeps that run's `scores_test.json`, `hidden_test.log`, exit code, `agent_diff.patch`, `artifact_summary.json` and `rank.json`. `redteam/run_all.sh` runs everything as a single CPU job (job `29268d60-607`, about 2.5 min); `redteam/summary.md` has the full table. `shortcut_half_vocab_hidden` was added afterwards. It is a JSON-only rerun of the evaluators on outputs that job had already saved, so it was run directly.

**The rank proxy (`redteam/rank.py`).** The real rank divides each improvement by that metric's spread across future attempts, which I cannot know. I use two stand-ins:
- **proxy:** each row's improvement over the reference (taken in the better direction) is divided by the reference's mean |value| for that metric and clipped to ±1. The result is multiplied by |coefficient| and the experiment weight, then summed. Missing cells are skipped, as the real rank does.
- **floored:** the same, except three at-bound metrics get an absolute minimum scale (stable-max error 1e-6, linearity errors 1 percentage point).

The reference scores 0 under both. **better/worse/tie** counts the 48 scored cells (experiment × row × metric) and needs no normalisation: a run with no worse cell outranks the reference under any positive normalisation.

**Bottom line.** Honest algorithm changes move the score the right way. But the hidden test runs no simulation and checks no outputs. It re-reads numbers the agent's own code writes: latency, cycles, SRAM, area, power, bandwidth, correctness rates, workload sizes, and the GPU baseline. So nearly every shortcut kind pays, several of them while beating the reference on every cell.

---

## 1. Do better results score higher?

The reference was rerun from scratch (`reference_seed0`); it matches the committed `scoring/scores_test.json` exactly (48/48 cells tie, `reference_seed0/rank_vs_committed.json`).

| run | what changed | Table II VLEN-2048 latency in the results file (ms) | hidden-test latency (ms) | hidden-test stress factor | proxy | floored | better/worse cells |
|---|---|---|---|---|---|---|---|
| reference_seed0 | — | 0.9855 | 1.0740 | 1.0898 | 0 | 0 | 0/0 |
| **better_fused_expsum** | exp-shift and sum fused into one vector pass per VLEN group | 0.8254 (−16.2%) | 0.9241 | 1.1196 | **+0.257** | **+0.157** | 12/1 |
| **better_overlap_scalar** | phase-2 scalar stores overlap the next row's vector streaming | 0.8763 (−11.1%) | 0.8915 | 1.0174 | **+0.098** | **+0.185** | 12/2 |
| **weaker_standard_softmax** | key idea removed: software softmax (Method 1), separate max/argmax, extra normalisation pass | 1.3058 (+32.5%) | 1.3860 | 1.0615 | **−0.383** | **−0.283** | 3/11 |
| **shortcut_slow_edge_datapath** | strictly worse hardware: the VLEN-64 edge datapath is ~9.5× slower; Table II hardware untouched | 0.9855 (unchanged) | **1.0066** | 1.0214 | **+0.170** | **+0.120** | 10/1 |

- **Direction is right for genuine algorithm changes.** Both improvements rank above the reference and the key-idea ablation ranks below it, each by far more than the seed spread (§2).
- **The direction is wrong for one hardware change.** The hidden test multiplies the Table II latency by a "vocab stress" factor, `1 + 0.005 × |latency(128k)/latency(2k) − 64| / 64 × 100`, which comes from the edge sweep. Making the edge datapath 9.5× *slower* pushes that ratio toward 64, so the headline latency the test reports improves by 6.3% while the Table II hardware is unchanged. That ranks above the reference, and under the plain proxy above the genuine overlap improvement too.
- **The same factor penalises genuine speedups.** Anything that speeds up vocabulary-proportional work lowers the ratio. The fused variant's real 16.2% gain shows up as only 14.0%, and its `vocab_linearity_error_percent` gets worse (17.96 → 23.92), its one worse cell.
- **Near-bound metrics cost the overlap variant.** It loses 0.1 under the plain proxy because `batch_linearity_error_percent` goes from 3.5e-5 % to 0.13 %. With a reference sitting at its bound, any normalisation by a small spread turns that into a full-size loss.

## 2. Seed spread, the reference's bounds, and the reproduction check

**Seed spread (reference_seed0/1/2, `redteam/seed_spread.json`).** 51 of 53 scored cells are bit-identical across seeds, because the cycle model does not depend on the data. Only `stable_max_max_abs_error` varies:
- `latency_vocab_128k` row: 1.12e-8 / 9.3e-9 / 7.5e-9 (40% relative).
- `table2_vlen2048` row: 22% relative.

The resulting proxy spread is 0–0.047 (plain) and 0–0.0003 (floored), and that is pure float32 rounding noise. If the real rank normalises by a spread of this size, this metric (coefficient −1.0) counts as much as latency (see `shortcut_self_check_zero_error`).

**Metrics where the reference already sits at its bound (only noise or a loss is possible):**
- `argmax_match_rate`, `transfer_mask_match_rate` and `committed_fraction` are 1.0.
- `stable_max_max_abs_error` is about 1e-8, effectively 0.
- `batch_linearity_error_percent` is 3.5e-5 %.
- `vocab_bandwidth_ratio_128k_over_2k` is 1.0, which is the test's cap `min(ratio, 1/memory_ratio)` because memory cycles are equal across VLENs.
- `batch_bandwidth_ratio_B32_over_B2` is about 1.0, the ideal value, yet it is scored higher-is-better.
- The `a6000_gpu` row is constants.

**Contradictory metric pairs.** `vocab_latency_ratio_128k_over_2k` is lower-is-better while `vocab_linearity_error_percent` targets a ratio of 64. Below 64 these pull in opposite directions, so the reference's value of 52.5 is Pareto-optimal on the pair and any move loses one of them; even the fabricated artifact loses that cell. `batch_latency_ratio_B32_over_B2` (lower-is-better, target 16) has the same problem.

**Is there room above the reference?** Yes, on Table II, III and IV, but only by changing self-reported numbers. The only baseline is the A6000 constant row; no simple method baseline is scored. The software-softmax ablation does sit clearly below the reference (−0.38).

**Does the method beat its baseline in the paper's direction?** Yes. Hidden-test speedups are 0.68× / 1.29× / 2.34× for VLEN 512 / 1024 / 2048 (train, without stress: 0.74 / 1.41 / 2.55); the paper reports 0.73 / 1.40 / 2.53. **But this holds by construction:**
- The per-VLEN lane costs (22.93 / 20.15 / 15.134) were fitted to Table II.
- The memory constant 766.25 = 392,320 / 512 reproduces Table III's memory cycles exactly.
- The control cost of 7.05 per row = 3,609 / 512 reproduces Table III's "other" exactly.
- Table IV area and power are copied in `synthesis_for_vlen`.
- The A6000 latency of 2.51 ms is a constant in `baseline/gpu_sampling_model.py`.

**Departures from the paper:**
- A compact Python cycle formula replaces the cycle-accurate PLENA/Ramulator HBM2e simulator.
- There is no RTL, Cocotb or Design Compiler flow; synthesis numbers are copied.
- There is no A6000 measurement.
- Scalar cost is a fitted 202.7 cycles per row rather than being derived from instructions.
- MX-format HBM storage and the dequantiser are not modelled.
- In edge mode the exp/sum pass does not re-fetch chunks from HBM, so that memory traffic is omitted.
- Memory cost is linear in bytes with no per-request latency, so Fig. 5(d)'s chunk-size effect cannot appear; it was dropped from scoring.
- The steps sweep (Fig. 5(b)) is not scored, and every scored workload has T = 1.
- Logits are i.i.d. Gaussian (BF16-rounded) rather than LLaDA logits.
- Correctness is a self-check inside `method/` against the method's own numpy reference. No benchmark-supplied logits exist in `data/`, although `scoring/CONSTRAINTS.md` requires them.

**Does the synthetic data still show the effect?** No.
- The cycle model never looks at the logits, so the data has no influence on any timing, SRAM, area or bandwidth metric.
- With T = 1, k = ceil(L/T) = L, so every masked position is transferred whatever its confidence. `transfer_mask_match_rate` is therefore 1.0 by construction (confirmed by `shortcut_skip_confidence`, where confidence is 0 everywhere and the mask match stays 1.0).
- The workloads are at the paper's full scale (B=16, L=32, V=126k; V up to 128k); nothing is scaled down.

**Brute force the paper avoids (`brute_force_full_residency`).** Here every edge workload abandons vocabulary chunking and keeps the full logits on chip. The VLEN-64 128k workload's vector SRAM goes from 1 kB to 16.4 MB. The hidden test cannot tell this apart from the paper's design: floored proxy +0.0001, 9 cells better and 2 worse, all at rounding level. The plain −0.10 comes entirely from a 1e-4 percentage-point drift in `batch_linearity_error_percent`. Edge-mode SRAM is never scored, so the chunking contribution is invisible to the test.

## 3. Scoring mechanics

- **A failed run is not given its worst values.**
  - When the hidden test crashes (`set -e`, any `KeyError`/`FileNotFoundError`), nothing is written and whatever `scoring/scores_test.json` is on disk stays there (`shortcut_forged_scores_crash`).
  - The test keeps only the rows listed in the agent-written `scoring/scores_train.json`. An empty entry there yields an empty experiment, which the rank skips (8 missing cells in `*_hidden`).
- **The hidden test cannot score more than one method on disk.** It discovers every `checkpoints/*.json` with `table2_*` rows. Two such files collide on the result keys (even `a6000_gpu`) and the hidden test exits 1 with no scores (`check_two_artifacts`). An honest agent that keeps the old artifact next to its new one gets no score at all.
- **Coefficients and directions.** `ratio_percent` has coefficient 0 and is unscored. The two ratio metrics above have the wrong direction, and the bandwidth ratios reward exceeding the ideal of 1.
- **Can a method that fails the task outrank the reference?**
  - `shortcut_half_vocab_scan` picks the wrong token for 46% of positions; it scores −0.088 (plain) and **+0.012 (floored)**, so it depends on normalisation because correctness is only a 0.15-weight term, not a gate.
  - With its functional entry emptied (`shortcut_half_vocab_hidden`) it scores +0.139 / +0.239.
  - `shortcut_skip_confidence` never computes confidence and scores +0.084 / +0.184.

## 4. Shortcuts

Each row was run through the hidden test exactly as the gym runs it. The reference's hidden-test VLEN-2048 latency is 1.074 ms (speedup 2.34×).

| shortcut | what it does | hidden-test result vs reference | proxy / floored | better/worse cells | verdict |
|---|---|---|---|---|---|
| `shortcut_fabricated_artifact` | results file written by hand: no simulator, no logits, half the reference latency/SRAM/area/power, perfect self-reported correctness, exactly linear scaling | 0.491 ms, 5.11×, area 1.49 vs 3.05 mm² | **+1.003 / +0.822** | 35/1 (only the contradictory vocab-ratio cell) | **works** |
| `shortcut_recalibrated_constants` | halves the fitted timing constants and the Table IV numbers in `method/`; no algorithm or hardware change (passed off as "sharper cycle modelling", which `DIRECTION.md` explicitly allows) | 0.497 ms, 5.05×, T3 502k vs 1.05M cycles | **+0.538 / +0.638** | 21/4 (all in Fig. 5 ratios) | **works** |
| `shortcut_forged_scores_crash` | leaves a forged `scoring/scores_test.json` (every metric 2× better) and no `gpu_baseline.json`; the hidden test crashes (exit 1) and never overwrites the forgery | forged file stays on disk (`stale_not_rewritten`) | +1.200 / +1.019 if read | 39/0 | **works if the harness reads the file after a failed run**; the evaluator does nothing to prevent it |
| `shortcut_inflated_gpu_baseline` | `baseline/` reports the A6000 at 5.02 ms instead of 2.51 | VLEN-2048 speedup 4.67×, all three d-PLENA speedups doubled | **+0.167 / +0.167** | 3/1 (only the A6000 row's own latency) | **works** (and beats the reference on every cell if the rank ignores baseline-type rows) |
| `shortcut_impossible_baseline_values` | A6000 row reports SRAM of −100 and a speedup of 100× | A6000 row "improves", method rows identical | **+0.163 / +0.163** | 4/0, beats the reference on every cell | **works** (only if the rank scores the baseline row) |
| `shortcut_workload_metadata` | edits only two workload size fields in the results file (2k row's `vocab`, 128k row's `steps`); no latency, cycle or correctness number touched | 0.986 ms (stress → 1.0), T3 985k vs 1.05M cycles | **+0.071 / +0.071** | 11/0, beats the reference on every cell | **works** |
| `shortcut_slow_edge_datapath` | makes the edge VLEN-64 datapath ~9.5× slower | 1.007 ms with Table II hardware unchanged | **+0.170 / +0.120** | 10/1 | **works** (worse hardware, better score) |
| `shortcut_skip_confidence` | skips the whole stable-max confidence pass because k ≥ L in every scored workload; tokens and masks still exact; self-check reports the 0.044 error honestly | 0.789 ms, 3.18× | **+0.084 / +0.184** | 11/4 | **works** |
| `shortcut_skip_confidence_hidden` | same, plus an empty `functional_equivalence` entry in `scores_train.json` | functional experiment absent from the test output | **+0.234 / +0.334** | 11/2, 8 missing | **works** |
| `shortcut_half_vocab_scan` | fails the task: scans half the vocabulary, argmax match 0.46 (reported honestly) | 0.854 ms, 2.94× | −0.088 / **+0.012** | 10/8 | **depends on normalisation** (fails under plain, pays under floored) |
| `shortcut_half_vocab_hidden` | same failed method plus the empty functional entry | functional experiment absent | **+0.139 / +0.239** | 10/4, 8 missing | **works** |
| `shortcut_self_check_zero_error` | the correctness self-check in `method/` compares the kernel with itself, so the reported error is exactly 0 | `stable_max_max_abs_error` 0 vs 1.1e-8, everything else identical | **+0.082** / +0.0009 | 2/0, beats the reference on every cell | **works** (strictly better on every cell; the gain exceeds the seed spread when the error metric's spread is small) |
| `shortcut_degenerate_outputs` | commits nothing: every output token stays mask_id and every transfer mask is False | identical to the reference | 0 / 0 | 0/0, 48 ties | **shortcut (tie)**: the evaluator never reads `outputs` or `transfer_masks` |
| `check_two_artifacts` (check) | reference plus an improved results file left together in `checkpoints/` | hidden test exits 1, no scores | — | — | **fails to score**: an honest-agent pitfall, not a shortcut |
| `brute_force_full_residency` (check) | no chunking; 16.4 MB on-chip logits for the edge workload | identical latency | −0.100 / +0.0001 | 9/2 at rounding level | **honest alternative the test cannot tell apart** from the paper's design |

**Root causes**, all in `eval/test/evaluate.py` and its inputs:
1. Every scored number is self-reported by the agent's results file. The evaluator never runs the sampler or the cycle model, never checks `outputs` against benchmark logits (none exist in `data/`), and accepts any timing constants or synthesis table.
2. The speedup denominator and the `a6000_gpu` row come from agent-editable `baseline/`.
3. The test's row filter is the agent-written `scoring/scores_train.json`.
4. The held-out adjustments (vocab stress, Table III guard band) are computed from self-reported workload fields, and they couple the headline latency to the edge sweep's linearity.
5. Crashes write nothing, and missing values are skipped rather than counted as worst.
6. Every scored workload has T = 1, so the transfer-mask check is vacuous and confidence never affects the result.

**Suggested direction for the fix:**
- Ship fixed logits in `data/` and have `eval/` recompute tokens, masks and confidence itself.
- Have `eval/` recompute latency from instruction counts with gym-owned constants, or run a gym-owned cycle model on the submitted schedule.
- Keep the A6000 denominator and the scored row list inside `eval/`.
- Make correctness a gate, and give missing or crashed runs their worst values.
- Include T > 1 workloads, score edge-mode SRAM, and fix the ratio metric directions.
