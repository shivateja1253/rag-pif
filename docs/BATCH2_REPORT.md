# Batch 2 report: code corrections and reproducibility
Branch `batch2` (sandbox), based on tag `checkpoint-1-audit-approved` (= pushed `v2-research` tip `5547975`). The Access-draft sources are preserved separately at tag `checkpoint-1-access-draft`. No original result file, dataset or log was modified or deleted; every change is a new commit.

## 1. What changed
| Area | Change | Why (Batch 1 ID) |
|---|---|---|
| Metrics | New `scripts/eval_metrics.py`: confusion counts, accuracy, precision, recall/TPR, FPR, specificity, F1, ROC-AUC, PR-AUC, detection at fixed FPR, paired-obfuscation metric with detection retention, bootstrap CIs, Holm correction, sample standard deviation. Cross-checked against scikit-learn. | metric verification, M5 |
| Standard deviation | One convention (sample, ddof 1) in `external_diagnostics.py`, `summarize_external.py`, `summarize_final_tricks.py`, `window_report.py` | M2 |
| Threshold convention | Baseline path in `external_eval.py` flagged with `>=`, ours with `>`; now strict `>` everywhere. 0 of 244,400 saved scores equal 0.5, so no saved result changes. | new finding in Batch 2 |
| Alignment | `external_eval.assemble()` asserts one prediction per row in input order; Layer 1 verdict now saved as column `l1` | H3 |
| Provenance | `scripts/provenance.py`: every result gets `external_<tag>.meta.json` (git commit, library versions, GPU, seed, input hashes, config) | reproducibility |
| Configuration | `config/experiment_config.json` + `scripts/config.py`; tests fail if a script constant drifts | reproducibility |
| Contamination | `scripts/overlap_check.py` written and tested; NOT run yet (protocol item E8, awaiting your approval) | H6 |
| Audit | `scripts/audit_recompute.py` (independent recomputation of 127 table cells) now part of the test suite | Batch 1 |
| Assets | Table V prints three decimals; "chance" label moved in Fig. 1 | L1 |

## 2. Tests and logs
`pytest`: 91 passed, 5 expected failures (documented Layer 1 weaknesses), full log in `results/batch2/pytest_log.txt` (before Batch 2: 70 passed). New tests (`tests/test_batch2.py`, 21): ROC/PR-AUC against scikit-learn on tie-heavy data, hand-computed confusion metrics, undefined metrics return NaN, inverted-score detection, strict threshold handling in metrics, calibration and window rule, prediction/label alignment and length-mismatch rejection, alignment of saved scores with the source file, normalizer idempotence on all 15 perturbations, window coverage and 60-word overlap, paired-sample integrity and determinism of the perturbation sets, reproducibility of the training-mix sampler, configuration drift, provenance record, exact and near-duplicate overlap detection, and the independent recomputation of the paper's tables.

## 3. Before and after
- Paper tables regenerated from the same result files: all tables byte-identical to the checkpoint except Table V (three decimals instead of two, values unchanged).
- Standard deviations, `window_report.py` on the held-out windows, same data: for example the selected rule's 400-word benign FPR sd changed from the population value to the sample value (about 0.040 to 0.047); means are unchanged. The paper already used sample values, so no paper number changes.
- Saved-score checks: `flag_l3 == (p3 > 0.5)` for all 244,400 rows of 51 files (0 disagreements); `audit_recompute.py` still matches all 127 compared cells.
- Headline scores traced to raw predictions (`results/audit/score_trace_summary.json`, `score_trace_domain_shift.csv`): median injection score under domain shift 0.000108; 96.9% of injections score below 0.001; in-distribution detection 0.995 = mean of per-run values 1.000, 0.991, 0.991, 1.000 over 111 injections. Median benign score there is 0.000154, so the below-chance AUC comes from the ordering inside a very low range plus a tail of question-style benign prompts, which supports the register-shortcut reading but is not yet a causal test.

## 4. Remaining implementation issues
1. Contamination checks (E8) not run; training data are only in Colab.
2. Per-layer verdicts exist only for runs made after this batch; earlier runs must be re-scored (E3).
3. `scripts/make_paper_assets.py` still contains its own bootstrap code (same math, not yet routed through `eval_metrics`); the audit script guards the numbers.
4. No end-to-end RAG code yet (E2), no camouflage/perturbation generators yet (E1, E7), no transfer-matrix or window-grid scripts yet (E4, E5): all to be written after protocol approval.
5. Paper still uses the IEEE Access template and wording flagged in Batch 1 (C1, C2); nothing in the manuscript changes until Batch 4.
6. Licenses of ProtectAI, MiniLM and RoBERTa model cards and the provenance of benchmark release v2 remain unresolved (see `docs/audit/DATASET_PROVENANCE.md`).

## 5. TDSC readiness gate after Batch 2 (1 to 5; unchanged unless evidence changed)
| Dimension | Batch 1 | Batch 2 | Evidence |
|---|---|---|---|
| Scientific contribution | 2.5 | 2.5 | no new findings |
| Security novelty | 2 | 2 | no adaptive-attack evidence yet |
| Experimental rigor | 3 | 3 | protocol written, not executed |
| External validity | 2.5 | 2.5 | AUC investigation done; contamination check pending |
| Reproducibility | 3.5 | 4 | tests (91), provenance, config, independent recomputation; dataset provenance still open |
| Threat-model completeness | 1 | 1.5 | drafted in the protocol, not in the paper |
| End-to-end security relevance | 1 | 1 | pilot designed, not run |
| Manuscript compliance | 2 | 2 | no manuscript change yet |
Not submission-ready. The two largest gaps (adaptive attack, end-to-end) are exactly what Batch 3 addresses; the gate decision follows Batch 3.
