# PROJECT_STATUS.md

Last updated: 2026-12-09. Repo: https://github.com/shivateja1253/rag-pif, branch `v2-research` (see `git log`; the
Phase 1 commits follow `7cdc44f`). `master` and tag `v1-baseline` = original, untouched.

## One-paragraph status
v2.1 research tooling and results are complete through Phase 1: clean splits, verified-tokenizer training, benchmark,
baselines, evasion control, calibration, final held-out run, label audit, robustness tests, augmentation with a 4-seed
replication, window-rule calibration, normalizer v2 with a benchmark guard, an unseen-trick held-out test and latency.
62 tests pass, 5 expected xfails. No paper text. Novelty items (real-document corpus, mention-vs-use model, camouflage
attack, cascade-feedback test, end-to-end RAG test) are not started. Details: docs/PHASE1.md.

## Headline numbers (held-out half, 4 seeds)
- Original cascade at L2 threshold 0.50: adversarial FPR 0.455 +- 0.030; calibrated cascade (t* 0.65): 0.205 +- 0.045.
- Augmented model (4 seeds, `models/aug4` on Drive): standard detection 0.998 +- 0.005, adversarial FPR 0.203 +- 0.036
  (cascade at t*), L3 alone 0.165 +- 0.044, OOD FPR 0.000.
- Long documents: windows restore detection to 0.996 but 0.195 +- 0.040 of 400-word benign documents are flagged
  (0.105 at 300 words); calibrating the window threshold changes this little. Truncating already flagged about 0.14.
- Unseen tricks (balanced accuracy, mean non-plain): none 0.863, old full normalizer 0.843, v2 0.984. v2 does not
  handle underscore-separated letters (0.942) and any character outside its tables.
- Latency (T4): normal document 17.2 ms; 400-word document 24.4 ms truncating, 111.9 ms windowed.
- Published detectors flag 43 to 60 percent of confirmed-benign held-out adversarial items at default thresholds.

## Done
Audit and prior art (first pass, abstracts only); clean data; training and benchmark tooling; sweep; calibration;
held-out run; baselines; audit; robustness; augmentation with 4-seed replication; Phase 1 (T4, T5, T8, T10).

## In progress
Prior-art re-check, remaining: PIDS-Bench (arXiv 2609.15017, closest competitor: over-defense, obfuscation, distribution
shift, hard-negative augmentation), Security-Fidelity Tradeoffs, Rag and Roll, DACSI. Character evasion and
false-positive DoS are already published; mention-vs-use is partly noted in blogs and studies.

## Not pushed / not published
Trained models (Drive only: `models/aug`, `models/aug4`); nothing on Hugging Face for v2.1; model card still has no
tokenizer warning; label-audit sheets.

## Open problems
v1 numbers do not reproduce; why v3/v4 L3 counts drifted; lost BPE merges (cause unknown); `layer3_multiseed_results.csv`
anomaly; single-annotator labels; long-benign documents are synthetic concatenations; v2 normalizer is a fixed list
that an adaptive attacker can bypass; token hygiene (delete each token after use).
