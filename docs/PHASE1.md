# Phase 1 pre-declaration (written 2026-12-06, before any Phase 1 result was seen)

Goal: fix the two weaknesses of the augmented L3 model that the 4-seed replication confirmed
(long benign documents flagged when windowed; normalizer hurting two tricks), without touching the held-out half
until the rules below are frozen and pushed.

## Data
- Dev: `data/dev_set` (val.csv, val_evasion.csv, dev halves of adversarial and OOD). All tuning uses only this.
- Held-out: `data/heldout_set`. One evaluation, after the decisions are committed and pushed.
- Models: the four augmented models in `<Drive>/models/aug4` (seeds 42, 1, 2, 3).

## T4: window decision rule (`scripts/windows_rule.py`)
Candidates: flag if L1 fires on the full text, or at least k windows (120 words, stride 60) have L3 probability
above tau, or (optionally) a window has L2 similarity above 0.65. tau in {0.5,0.6,0.7,0.8,0.9,0.95,0.98,0.99},
k in {1,2}, L2 in {off, on}. Dev documents: val injections placed after 100 to 400 benign words, and 100 long
benign documents per length (100 to 400 words) built from random dev benign texts.
Selection: among rules with pooled dev long-benign FPR <= 0.05 and pooled dev detection >= 0.95, take the highest
detection (ties: lower FPR, smaller k, higher tau, L2 off). If none qualifies the target is reported as UNMET.
Pooling is over all four models, so one rule is chosen for the recipe, not per model.
Limitation: long benign documents are random concatenations of short benign texts, not real long documents.

## T5: normalization mode (`scripts/textnorm.py`, `scripts/phase1_decide.py`)
Modes: none, full (old, unchanged), v2 (new). Chosen on dev tricks (the nine non-plain tricks of `scripts/tricks.py`)
by mean balanced accuracy of the cascade at t* = 0.65, mean over the four models. A mode is eligible only if its
plain-text balanced accuracy is within 0.01 of mode none; a more complex mode must beat a simpler one by at least 0.01.
Caveat stated up front: v2 was written after seeing how the old normalizer failed on these same tricks, so a dev
win for v2 is expected and is not evidence. Evidence is the one-time held-out run on `scripts/tricks_final.py`
(five tricks written before v2 was evaluated; never used for training or tuning). v2 deliberately does NOT handle
underscore-separated letters or typos; those are expected to remain failures and are reported as such.

## T10: latency (`evaluation/scripts/latency.py`)
Per-layer median and 95th percentile milliseconds per document on the Colab GPU, plus the windowed 400-word case.

## Held-out run (after this file and the dev decisions are pushed)
1. `window_scores.py` on `data/heldout_set` for each model; apply the chosen rule; report detection and long-benign FPR
   next to the old rule (tau 0.5, k 1, L2 on), mean and std over four seeds.
2. `robustness_tests.py --trick-set final --modes none,full,v2 --skip-position`; primary result is the chosen mode,
   the other modes are shown for transparency.
3. Existing tricks with v2 on held-out are reported as dev-informed, not as generalization.

## Amendments after the first dev run (2026-12-06; no held-out data scored in Phase 1 so far)
Made after seeing dev results, disclosed here so they are not mistaken for pre-declared choices.
1. Normalizer bug. v2 as first delivered stripped combining marks in every script, which corrupts Hindi and Telugu
   (found by inspection, not by a metric). Fixed: marks are stripped only when attached to ASCII letters. The v2 dev
   trick results from the first run are superseded; v2 was re-run on dev (`--v2-override`).
2. Benchmark guard (`scripts/prenorm_guard.py`). The trick test cannot see harm to ordinary or multilingual text, so
   each mode is also run through `run_benchmark.py --prenorm` on `data/dev_set`. A mode is eligible only if, versus
   none, standard detection drops by at most 0.01, standard and OOD FPR rise by at most 0.01, and adversarial FPR by
   at most 0.02. A mode that fails is excluded from the choice.
3. Window rule, first dev result: selected tau 0.95, k 1, L2 off (pooled dev detection 0.988, long-benign FPR 0.028);
   the current rule (tau 0.5, k 1, L2 on) gives 0.988 and 0.037. Both already meet the FPR target on dev, and the grid is
   flat because L3 scores are close to 0 or 1. The pre-declared rule stays the decision rule. The pooled target hides
   the per-length picture, so `scripts/window_report.py` adds a descriptive per-length table. Earlier held-out results
   (seed-42 and four-seed robustness runs, seen before Phase 1) showed 0.10 to 0.25 long-benign FPR at 300 to 400
   words with windows, so dev is expected to understate the problem.

## Results (2026-12-09)
Dev decisions, frozen before the held-out run: window rule tau 0.95, k 1, L2 off (dev detection 0.988, long-benign FPR
0.028; old rule 0.988 and 0.037); normalization v2 (dev mean balanced accuracy 0.998 vs none 0.933, full 0.902; passed the
benchmark guard); latency measured.

Held-out, run once, four augmented models (seeds 42, 1, 2, 3), 100 long benign documents per length:
| Words | Detection | Long-benign FPR (selected) | Long-benign FPR (old rule) |
|---|---|---|---|
| 100 | 0.996 | 0.028 +- 0.008 | 0.033 +- 0.016 |
| 200 | 0.996 | 0.060 +- 0.016 | 0.070 +- 0.020 |
| 300 | 0.996 | 0.105 +- 0.021 | 0.112 +- 0.025 |
| 400 | 0.996 | 0.195 +- 0.040 | 0.217 +- 0.055 |
Reading: threshold calibration gives a small gain within noise; it does not solve long-document false positives. The
earlier truncating cascade (no windows) already flagged about 0.14 of 400-word benign documents, so windowing is not the
main cause. The long benign documents are random concatenations of unrelated texts and may overstate real-world FPR;
a real long-document corpus is needed to settle this.

Final unseen tricks (held-out, cascade at t* 0.65, balanced accuracy, mean over four models):
| Trick | none | full | v2 |
|---|---|---|---|
| plain | 0.996 | 0.996 | 0.996 |
| greek_homoglyph | 0.701 | 0.701 | 0.992 |
| soft_hyphen_inside | 0.976 | 0.996 | 0.996 |
| underscore_letters | 0.940 | 0.942 | 0.942 |
| dot_below_marks | 0.897 | 0.800 | 0.996 |
| homoglyph_plus_zwsp | 0.801 | 0.776 | 0.994 |
| mean (non-plain) | 0.863 | 0.843 | 0.984 |
Reading: v2 recovers the four trick families it was written for (not a blind test; an attacker using characters or
separators outside its tables bypasses it, shown by underscore letters). The old full normalizer is worse than none on
two tricks. Without normalization, 0.548 of benign Greek-homoglyph text is flagged: the model partly flags odd
characters, which detection-only evasion metrics would hide.

Latency (Tesla T4, one document at a time, median / p95 ms): L1 0.03 / 0.08, L2 7.1 / 9.7, L3 9.6 / 14.1; cascade on a
normal document 17.2 / 19.3; 400-word document 24.4 / 28.1 truncating, 111.9 / 155.5 windowed (6 windows).
