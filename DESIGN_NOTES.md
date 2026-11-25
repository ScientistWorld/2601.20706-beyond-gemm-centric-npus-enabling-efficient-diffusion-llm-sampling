> Superseded (iteration 11): the artifact-based evaluator described below was replaced by a gym-owned machine model that scores submitted programs. See HARDENING.md and data/ISA.md.

Stage 2 train/test evaluation design notes

Checked:
- Compared scripts/evaluate_train.sh and scripts/evaluate_test.sh for slice paths and output paths. Train writes scoring/scores_train.json through eval/train/evaluate.py; test writes scoring/scores_test.json through eval/test/evaluate.py.
- Checked for hardcoded method defaults. Both split scripts accept an explicit artifact but otherwise let the evaluator discover JSON method artifacts under checkpoints/.
- Checked eval/train and eval/test for imports across the split. The split evaluators duplicate the small scoring helpers and do not import each other or method/.
- Checked scoring/reference.json for paper-agreement metric names and formulas. The active metrics score simulated latency, speedup, modeled cycles, area, power, equivalence, commitment, and scaling behavior rather than deviation from published values.
- Checked that scoring/scores_train.json and scoring/scores_test.json are absent.

Changed:
- Expanded eval/train/evaluate.py to score functional_equivalence and figure5_scaling_trends, so the visible slice now covers the same experiment surface as reference.json instead of only the Table II/III/IV-style metrics.
- Expanded eval/test/evaluate.py to score functional_equivalence and figure5_scaling_trends with held-out aggregations from the existing artifact interface. The test slice now catches methods that only optimize the visible headline rows by checking worst-case functional agreement across auxiliary workloads, committed_fraction, batch-scaling invariants, and memory/bandwidth plausibility.
- Added committed_fraction as a constraint metric in functional_equivalence to prevent a method from avoiding incorrect token choices by failing to commit decisions.
- Added the required higher_is_better, coefficient, and description metadata for every metric in scoring/reference.json.

Runtime concerns for the runner iteration:
- The split evaluators intentionally read method artifacts only; they do not regenerate workloads or import method/. If future methods emit a different JSON shape, the next iteration should document the required artifact fields rather than coupling eval/ to a specific method implementation.
- Artifact discovery currently works best when a run produces one method artifact. Multiple artifacts with identical result keys will raise a duplicate-key error; this is safer than silently mixing variants, but a future multi-method comparison runner may want to pass one artifact at a time.
- The latency metrics are simulator/model outputs from the method artifact, not wall-clock measurements. The runner should watch for methods that emit implausible latency without corresponding cycle, SRAM, synthesis, and functional fields.
- Test-slice scaling is deliberately a metric split, not a random data split, because this paper's primary quantities are global hardware-model summaries rather than independent per-sample predictions.
