# Claims versus evidence

Every number in the paper comes from a generated table (`paper/tables/*.tex`, built by `scripts/make_paper_assets.py` from the files in `results/`) or from the handover documents (marked H). Re-run `python scripts/make_paper_assets.py --out paper` to regenerate.

| # | Claim in the paper | Where it comes from |
|---|---|---|
| 1 | Held-out standard detection 0.995 (ours); adversarial FPR 0.165 / 0.212 / 0.323 (ours / mixed / fine-tuned) | Table II, `results/phase2/heldout_sets`, `results/phase2/ft/heldout` |
| 2 | L1+L2 changed detection 0.995 to 0.998 and adversarial FPR 0.165 to 0.203 | same files, `flag_cascade` vs `flag_l3` |
| 3 | AUC of ours: 0.623 / 0.165 / 0.414 on PIDS test / domain / structural, 0.780 on deepset | Table III, `results/phase2/external`, `results/phase2/extra` |
| 4 | Fine-tuned ProtectAI beats ours on deepset by +0.067 (95% CI 0.035 to 0.099) | Table IV (paired bootstrap over test rows) |
| 5 | Mixed-data model: PIDS test AUC 0.997 but deepset only +0.017 (CI -0.009 to 0.043) over ours | Tables III and IV |
| 6 | Public ProtectAI reproduces PIDS-Bench's published 0.410 (curated hard-benign FPR) and 0.4525 (structural FPR) | `results/phase2/external` vs PIDS-Bench paper tables |
| 7 | Defaults: ours detects 0.22 of PIDS test injections; ProtectAI flags 0.41 curated hard-benign, fine-tuned 0.07 | Table V |
| 8 | Calibrated thresholds 0.993 to 0.9999; mixed model detection 0.90 / FPR 0.01 on PIDS test; deepset det 0.47 / FPR 0.10 | Table VI |
| 9 | Public ProtectAI: detection 0.999, benign flagged 0.771, balanced accuracy 0.614 over 14 perturbations | Table VII, `results/phase2/tricks` |
| 10 | With normalizer: benign flagged 0.048 (fine-tuned), 0.013 (ours); balanced accuracy 0.976 / 0.989 | Table VII |
| 11 | Five unseen perturbations: none 0.863, earlier normalizer 0.843, v2 0.984; underscore stays 0.942 | Table VIII, `results/phase1/heldout_final_tricks.json` |
| 12 | No windows: detection 0.996 / 0.411 / 0.068 at 0 / 200 / 300+ words; benign 0.142 at 400 words | Table IX, `results/robustness_aug4` |
| 13 | Windows: detection 0.996 at all lengths; benign flagged 0.028 to 0.195 (selected), 0.217 at 400 (default) | Table X, `results/phase1/heldout` |
| 14 | Latency: 17.2 ms typical, 24.4 ms truncated vs 111.9 ms windowed (400 words), Tesla T4 | Table XI, `results/phase1/dev/latency.json` |
| 15 | v1 leaks: 150 evasion samples and 80 of 131 injections inside the L2 index; tokenizer with 0 merges; OOD set in-domain | H: `PROJECT_HANDOVER.md` sections 3 and 5 |
| 16 | Benchmark: 1,750 rows, 22 categories, 6 languages; splits 1,097 / 244 / 242; group thresholds 0.85 and 0.25 | H: section 7 |
| 17 | Audit: 250 rows by one author, blind; 158 of 200 adversarial confirmed benign (79%); halves 64% vs 94% | H: section 8.5 |
| 18 | Training sets: 2,736 rows (1,097 + 574 + 500 + 489 + 76); mixed model 5,472 rows | printed by `augment_train.py` and `build_mix.py`, `results/phase2/train_mix.audit.json` |
| 19 | PIDS-Bench: obfuscated set has attacks only, so benign FPR undefined there; 664 of 872 external hard-benign texts stripped | PIDS-Bench paper and `data/pids_bench_v3` release |
| 20 | Fine-tuning recipe identical to ours (5 epochs, batch 16, lr 2e-5, weighted loss, last epoch) | `scripts/finetune_baseline.py`, `results/phase2/ft/meta/*.json` |

## Not independently verified (please check before submitting)
- Author titles/order, affiliation text, biographies (placeholders).
- Reference details written from memory (standard, but check on Google Scholar): Lewis et al. 2020, Perez and Ribeiro 2022, Greshake et al. 2023 pages, Schulhoff et al. 2023, He et al. 2023, Reimers and Gurevych 2019, Johnson et al. 2021, Efron 1979, Wolf et al. 2020.
- References checked against their sources in this project: PIDS-Bench, Hackett et al., Zhang et al., Hermon et al., De Stefano et al., Zhu, Fomin, Liu (Passing the Test), Liu et al. (USENIX 2024).
- The AI-disclosure paragraph (Acknowledgment) must be accurate to what you actually did.
