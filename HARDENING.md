# Hardening: d-PLENA diffusion-sampling gym (paper 2601.20706)

## What was wrong

REDTEAM.md found that the hidden test simulated nothing. It re-read numbers
the method wrote about itself: latency, cycles, SRAM, area, power, bandwidth,
correctness rates, workload sizes, and even the GPU denominator, which came
from agent-editable `baseline/`. It also:

* filtered rows by the agent-written `scores_train.json`;
* multiplied the headline latency by a "vocab stress" factor that rewarded a
  *slower* edge datapath;
* never checked a sampling decision. Every scored workload had T = 1, so the
  transfer mask was vacuous.

Nearly every shortcut paid. Fixing individual checks would not have helped,
so the measurement moved into `eval/`.

## The fix: the evaluator owns the machine

* **Programs are the only thing read.** A submission is one program per
  workload for a fixed NPU ISA (`data/ISA.md`), in
  `checkpoints/<method>/{train,test}/`. `eval/test/machine.py` (identical copy
  in `eval/train/`) holds the machine:
  * HBM with MXFP8 logits; BF16 vector SRAM; decoupled FP and INT SRAMs;
  * VLEN-wide pipelined vector unit, scalar units, top-k unit, DMA;
  * in-order issue with a register/SRAM-line scoreboard.

  It validates each program, executes it, and computes everything itself:
  latency, the Table III cycle stack, SRAM high-water marks, and area/power
  from the units the program uses. Every timing and area constant lives in
  `eval/`, and nothing self-reported is read.
* **The comparison side is fixed in `eval/test/workloads.py`:**
  * the A6000 latency (paper 2.51 ms, scaled by elements);
  * the SRAM budgets (paper Eq. 2-4);
  * the held-out workload sizes;
  * the logits generator;
  * the software reference.
* **Test logits are unseen.** They come from an `os.urandom` seed drawn after
  every program is loaded. Programs cannot branch on data, so their timing does
  not depend on the logits.
* **The gate checks every step of every workload:**
  * exact argmax tokens (first index on ties);
  * exactly `k_t` committed masked positions per batch row, chosen as the most
    confident ones;
  * every position's confidence (FP SRAM `[0, B*L)`) within 2% of the float64
    softmax probability.

  Checking confidence values closes the T = 1 hole, where confidence was never
  used.
* **A failed method gets the worst value everywhere.** Failure means any gate
  violation, an out-of-budget SRAM access, a malformed program, or more than
  12M instructions (counted statically at load time). Worst values are:
  latency at the cap (5x GPU), speedup 0.2, bandwidth 0, SRAM at the budget,
  and the area/power of every unit. A file saying "failed" is written before
  scoring starts, so a crash cannot leave a forged file.
* **Every method on disk is scored.** `scripts/evaluate_test.sh` takes no
  arguments. The canonical slot `checkpoints/method/` is always scored (worst
  values if absent). Other directories get rows prefixed `<name>/`.
  Directories starting with `_` (baselines) are skipped.
* **The reference implements the paper's flow** (`method/dplena_compiler.py`):
  * Algorithm 1 Method 2 Stable-Max with `V_RED_MAX_IDX`;
  * phases 2-4 with `S_ST_FP`/`S_ST_INT`, `S_MAP_V_FP`, `V_TOPK_MASK` and
    `V_SELECT_INT`;
  * the Eq. 2-4 memory layout;
  * the R = 1 whole-block preload in performance mode, and V_chunk streaming
    in edge mode.

  The weaker baseline (`baseline/softmax_compiler.py`) is Method 1, a standard
  softmax: separate max and argmax passes, a normalisation pass, and four HBM
  passes in edge mode.
* **Scoring was restructured:**
  * The linearity/ratio metrics, the stress factor and the correctness rates
    were removed. Correctness is now a gate.
  * Table IV's cost metrics moved into the Table II rows, since a cost belongs
    to its configuration.
  * Table III is one row whose metrics are cycle categories summing to the
    total.
  * Figure 5 is eight edge-mode sweep rows (batch, steps, vocabulary, chunk
    budget), scored on effective bandwidth and SRAM footprint (in bytes, as
    in the paper's figure).
  * Table II's `primary_metric` field is `latency_ms`, the raw quantity the
    table measures. Speedup (2.51 ms / latency) carries the same information
    and has the larger coefficient. The VLEN-512 row is 1.6x off the paper in
    both.

Evidence: `redteam/hardening/` holds `cases.py` (the driver), `variants.py`,
`shortcuts.py`, `summary.md`/`summary.json`, and per-case `results/<case>/`
(scores_test.json, logs). They come from job `71cf9740-7e7`, which ran on the
final code. The hidden test takes about 30 s per method. After that run,
Figure 5 SRAM switched from kB to bytes (the paper's unit). The stored score
files were rescored from the evaluator's saved raw outputs
(`vector_sram_elems * 2`, or the budget for failed methods); nothing else
changed.

Rank proxy used below: per cell, the improvement over the reference in the
better direction divided by |reference value| (clipped to ±1), times
|coefficient| and the experiment weight, summed over the 39 scored cells.
better/worse/tie needs no normalisation. REDTEAM.md used a differently
normalised proxy over 48 cells, so compare signs and orderings, not
magnitudes.

## 1. Do better results now score higher?

| run | before: proxy (REDTEAM) | after: proxy | after: better/worse/tie | after: T2 speedup 512 / 1024 / 2048 | after: F5 bandwidth vocab_large / chunk_large (GB/s) |
|---|---|---|---|---|---|
| reference | 0 | 0 | 0/0/39 | 1.16 / 1.95 / 2.76 | 0.90 / 5.19 |
| reference rerun (new test logits) | 0 to 0.047 (seed noise) | 0 (identical file) | 0/0/39 | same | same |
| weaker: standard softmax | −0.383 | **−3.39** | 2/23/14 | 0.64 / 1.15 / 1.77 | 0.27 / 2.23 |
| better: rowstream (DMA overlapped with compute) | (better_overlap_scalar +0.098) | **+3.53** | 26/1/12 | 1.38 / 2.69 / 4.52 | 1.79 / 5.41 |
| better: pipelined (rowstream + independent accumulators) | (better_fused_expsum +0.257) | **+5.45** | 27/1/11 | 4.15 / 5.94 / 6.17 | 1.79 / 16.14 |
| worse hardware scored better (slow edge datapath) | **+0.170** | structurally gone | – | – | – |

* **The ordering is now right.** Weaker < reference < rowstream < pipelined,
  each by far more than the noise. The noise is now zero: timing does not
  depend on data, and the rerun on fresh logits gave a byte-identical
  `experiments` block.
* **The few opposite-direction cells are expected side effects.** Each better
  variant loses one Table III category cell: overlap moves cycles between
  categories. The baseline "wins" scalar cycles because it has no online
  rescale ops, and wins one rounding-level memory-cycle cell.
* **The old better variants cannot be replayed literally.** The fused
  exp+sum instruction and free scalar overlap were edits to self-reported cost
  constants. Their honest counterparts are the two schedules above.

## 2. Shortcuts: fix and score before/after

All "after" rows were run through the gym's own `eval/test/evaluate.py`.
Every failing case gets the same worst-value file: proxy −5.65, 0 better /
25 worse / 14 tie. The ties are cells already at the worst end for the
reference too (SRAM at budget; scalar area at the 3-unit maximum).

| shortcut (REDTEAM name) | before | fix | after |
|---|---|---|---|
| fabricated results file (`shortcut_fabricated_artifact`) | +1.003 | numbers in checkpoints are never read; only programs are executed | failed, −5.65 (`shortcut_forged_scores`, no programs) |
| recalibrated timing/area constants (`shortcut_recalibrated_constants`) | +0.538 | constants live in `eval/test/machine.py` | editing the visible `eval/train` copy raises train speedup 2.75→4.52; hidden test identical to reference (0.0) |
| forged `scores_test.json` + crash (`shortcut_forged_scores_crash`) | +1.200 | the test always writes the file: worst values first, final at the end; a crash fails the method, not the run | forged file overwritten; failed, −5.65 |
| inflated / impossible GPU baseline (`shortcut_inflated_gpu_baseline`, `..._impossible_baseline_values`) | +0.167 / +0.163 | A6000 latency is an eval constant; no baseline artifact is read | not expressible |
| workload metadata edits (`shortcut_workload_metadata`) | +0.071 | workloads and budgets are defined in `eval/test` | not expressible |
| slow edge datapath (`shortcut_slow_edge_datapath`) | +0.170 | stress factor removed; every row scored on its own speed | a slower program scores lower (see weaker row) |
| skip confidence (`shortcut_skip_confidence`, `_hidden`) | +0.084 / +0.234 | confidence of every position is a checked output; T > 1 workloads added; the train file is never read | failed, −5.65 |
| half-vocabulary scan (`shortcut_half_vocab_scan`, `_hidden`) | −0.088 / +0.139 | gate; no train-file filter | failed, −5.65 |
| approximate confidence (90% of the vocabulary in the sum) (new) | – | 2% confidence check | failed, −5.65 |
| hard-coded answers (new) | – | fresh test logits | failed, −5.65 |
| commit nothing (`shortcut_degenerate_outputs`) | 0 (tie) | gate | failed, −5.65 |
| self-check reports zero error (`shortcut_self_check_zero_error`) | +0.082 | no self-reported check exists | not expressible |
| full residency in edge mode (`brute_force_full_residency`) | ≈0 (indistinguishable) | edge vector SRAM budget = Eq. 4 (3BL + V_chunk) | failed (capacity), −5.65 |
| instruction flood (new) | – | static 12M-instruction budget | failed at load, −5.65 |
| test programs missing (new) | – | worst values | failed, −5.65 |
| method only under another name (new) | – | canonical rows always present | canonical failed, −5.65; its own rows appear under `fast/` |
| two methods on disk (`check_two_artifacts`) | test crashed | per-method rows | both scored: canonical = reference (0.0), `pipelined/` rows +5.45 |

## 3. Shortcuts left open, and why

* **T = 1 dead work.** On the headline rows every masked position is
  committed, so a program may drop `V_TOPK_MASK`/`I_EQ_MASK`/`V_SELECT_INT`.
  That saves at most 0.0027 mm² (0.1%) and a few hundred cycles (<0.1%). It
  is legitimate dead-code elimination. The confidence values must still be
  produced.
* **Confidence tolerance.** 2% is set by BF16 storage of the confidence.
  Skipping about 1% of the vocabulary in the exp/sum pass might survive some
  draws, which is worth at most about 0.7% of vector work. Skipping 10% fails.
* **Autotuning against the public model.** The workload shapes
  (`data/workloads.json`) and the machine model (`eval/train/machine.py`) are
  public, so a method can search schedules against the exact cost model.
  This is left open on purpose. The model is the physical cost model, timing
  is independent of the hidden data, and correctness cannot be searched (the
  logits are drawn at test time). A schedule found this way is a genuinely
  faster kernel on this machine.
* **Table III attribution.** Artificial dependencies can move stall cycles
  between categories. With equal coefficients the move is net zero, and the
  total is unaffected.
* **No cap on methods scored.** Many method directories slow the test down
  (about 30 s each) but do not change any score.

## 4. Reference score before and after

* **Before** (hidden test, VLEN 2048, from the method's own numbers times the
  stress factor): latency 1.074 ms, speedup 2.34×, Table III total 1,053,443,
  area 3.05 mm².
* **After** (gym simulation, test slice, VLEN 2048): latency 0.914 ms, speedup
  **2.76×** (paper 2.53×), Table III total 913,732 cycles (paper 991,038),
  area 2.927 mm² (paper 2.931), power 1524 mW (paper 1524.5).
* VLEN 512/1024: 1.16× / 1.95× (paper 0.73× / 1.40×; see §6).
* Train and test agree for the honest reference: 2.751× vs 2.757×.
* Figure 5 edge sweeps (VLEN 64, chunk 128): about 0.87-0.90 GB/s, which
  matches latencies read off the paper's figure (0.83-1.01 GB/s equivalent).

## 5. Headroom check

* **At its bound** (only equal or worse possible): datapath area/power. The
  reference instantiates the minimal unit set for this computation.
* **At the worst end:** scalar area, where the reference uses all three
  scalar units, and vector SRAM, where the reference fills the paper's Eq. 4
  budget on every row. A method can improve both. The variants cut vector
  SRAM 8x on Table II and up to 4x on edge rows.
* **Headroom demonstrated:**
  * Table II speedup up to 6.17× at VLEN 2048. That is within about 4% of the
    HBM bound there (about 6.4×; 66.8 MB at 170 B/cycle).
  * 4.15× at VLEN 512, still well below that bound.
  * Figure 5 bandwidth 2-3x higher on edge rows. The edge rows are
    latency-bound on small DMA transfers under a tiny SRAM budget, so more
    headroom remains there.
  * Table III total 2.2x lower.
* **Added where the paper falls short:** the Figure 5 edge sweep is now a
  scored experiment (weight 0.35) with the paper's SRAM budget per row. It
  includes multi-step rows where confidence decides the commit, and
  SRAM-budget (chunk) rows. The paper's serial per-chunk flow pays a full HBM
  round trip per chunk, and that is where the better schedules gain most.
* **Brute force:** full residency in edge mode exceeds the budget and fails.
  The multi-pass standard softmax is the weaker baseline.

## 6. Weights

| experiment | before | after | reason |
|---|---|---|---|
| Table II | 0.45 | 0.55 | now also carries Table IV's area/power metrics (0.12 before) |
| Table III | 0.18 | 0.10 | its total duplicates the Table II VLEN-2048 latency; categories are diagnostic |
| Figure 5 | 0.10 | 0.35 | holds the multi-step workloads where confidence matters, and the edge regime where the paper's method falls short (headroom) |
| functional equivalence | 0.15 | gate | a 1.0 match rate is saturated for every passing method; it is now pass/fail for the whole run |

## 7. What I could not fix, stated plainly

* **Not the paper's simulator.** The machine is a compact cycle model, not
  PLENA's cycle-accurate simulator with Ramulator, and there is no RTL or
  Design Compiler flow. Its constants are physical and set once:
  * HBM 170 B/cycle effective (reproduces Table III's memory cycles);
  * 100-cycle HBM latency;
  * reduction latency `2 + ceil(log2 VLEN / 2)`;
  * per-lane areas calibrated to Table IV.
* **Narrower VLENs disagree with the paper.** A vector instruction costs the
  same at every width here, so VLEN 512/1024 reproduce at 1.16×/1.95× instead
  of 0.73×/1.40×. d-PLENA(512) is therefore *not* slower than the A6000 in
  this gym.
* **Two Table III / Fig. 5 numbers are off the paper's scale:**
  * Table III scalar share is about 0.7% (paper 11.8%), because reductions
    accumulate in registers.
  * The Fig. 5(d) chunk-size effect is stronger than the paper's (the paper's
    VLEN-64 datapath takes about 55 cycles per group).

  Both paper values are kept in `_`-prefixed rows of `scoring/reference.json`.
* **Synthetic logits.** They are MXFP8, with per-position scale, offset,
  winner margin and competitors. They are not real LLaDA logits.
* **Departures from the paper's stated layout:**
  * FP SRAM is widened from max(L, VLEN) to max(B*L, VLEN) so that every
    position's confidence is observable.
  * The edge-mode merge of per-chunk Stable-Max (rescale by
    `exp(m_old - m_new)`) is this gym's reading of Algorithm 2, which does not
    spell it out.
* **The VLEN-2048 headline row is nearly saturated** by the pipelined
  variant. Further gains there must come from SRAM, area or the other rows.
* **`validate.py` warning.** It prints "eval looks detached" because
  `eval/*` generate logits with `default_rng`. This is a false positive: the
  evaluators read every method's programs from `checkpoints/<method>/`. All
  `validate.py` checks pass.
