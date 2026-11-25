> Superseded (iteration 11): the artifact-based evaluator described below was replaced by a gym-owned machine model that scores submitted programs. See HARDENING.md and data/ISA.md.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a working compact reproduction of the paper's sampling-accelerator results. The core artifacts were present: method implementation, baseline model, standalone evaluator, train/test evaluation slices, environment files, and scored outputs.

During verification I found that the most recent secondary expansion had changed the scoring contract without regenerating matching method outputs and scores. I reverted that expansion and revalidated the restored `core_claim_plus` package.

## Issues Found
- Critical, fixed: an unverified secondary expansion added reference metrics and targets that were not present in regenerated `scores.json` or the train/test scoring artifacts. Leaving that in place would have made the gym's scored contract inconsistent.
- Minor, accepted: the reproduction uses an inspectable Python cycle/resource model rather than the paper's full cycle-accurate PLENA/Ramulator simulator and RTL/synthesis flow. This is sufficient for the claimed `core_claim_plus` reproduction but should not be interpreted as a full hardware-flow reproduction.
- Minor, accepted: the train/test split is lightweight and artifact-based; the test slice applies stress/guard-band checks to existing outputs rather than running a fully independent hidden hardware workload. It still exercises the same method interface and does not import from `method/`.
- Minor, external: unrelated system-managed files remain dirty in the worktree (`README.md`, `manifest.json`, and `trajectory/` files). They are outside the reproduction package and were left untouched.

## Fixes Applied
- Reverted commit `0015efe` (`Add secondary dPLENA scaling checks`) to restore the previously validated five-experiment scoring contract.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass after the revert.
- Confirmed `eval/` does not import from `method/`, evaluation reads generated artifacts, `scripts/download.sh` has no `shared/` dependency, and method-agnostic documents do not expose implementation details needed to identify the paper's algorithm.

## Final Judgment
The workspace is ready to serve as a research gym. Problem/solution separation is clean enough for from-scratch mode, `eval/` reads method artifacts without importing `method/`, the download script is self-contained with no external resources required, and the scored metrics include both benefit and constraint signals. The main limitation is that hardware timing and synthesis are reproduced through an inspectable Python cycle/resource model, not the paper's full cycle-accurate PLENA/Ramulator simulator or RTL flow.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: Python cycle/resource model rather than full hardware simulator and RTL reproduction.
