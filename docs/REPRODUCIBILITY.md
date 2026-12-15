# Reproducibility instructions (clean environment)
All steps assume Python 3.10+ and, for model scoring, a CUDA GPU (a Colab T4 was used). Tests, metric recomputation and table generation need no GPU.

1. `git clone https://github.com/shivateja1253/rag-pif.git && cd rag-pif && git checkout <tag>` (tags: `checkpoint-1-audit-approved` = state audited in Batch 1; later tags are created at each approved batch).
2. `pip install -r requirements-dev.txt` and `pip install scikit-learn`.
3. Data: `python scripts/download_data.py --data-dir data`, then `python scripts/build_splits.py --data-dir data --out-dir data/v2_1 --seed 42`, `python scripts/build_index.py --train data/v2_1/train.csv --out datasets/injection_index_v2_1.faiss`, `python scripts/make_dev_split.py --data-dir data/v2_1 --audit results/label_audit/audit_scored_all.csv --out data`. PIDS-Bench: `git clone --branch v1.0-pids-bench https://github.com/ShirePyDev/Prompt-Injection-Detection-System.git` (research-use license; scripts verify its SHA-256 checksums before use).
4. Check the code: `python -m pytest tests -q` (expected: all pass; 5 documented expected failures for known Layer 1 weaknesses).
5. Re-derive every reported number from the saved per-row scores without a GPU: `python scripts/audit_recompute.py` (independent code path; exits non-zero on any mismatch), then `python scripts/make_paper_assets.py --out paper` regenerates all tables and figures.
6. Re-score with models (GPU): see `docs/EXPERIMENT_PROTOCOL.md` for the commands of each experiment; every run writes `external_<tag>.csv` (per-row scores, per-layer verdicts) and `external_<tag>.meta.json` (git commit, library versions, GPU, seed, SHA-256 of every input file).
7. Constants (thresholds, window rule, calibration grid, seeds, bootstrap settings) live only in `config/experiment_config.json`; `tests/test_batch2.py` fails if a script's constant drifts from it.

Known non-determinism: GPU training and some attention kernels are not bitwise reproducible; same-seed reruns differed by up to about 0.035 in some rates earlier in this project. We therefore report means and sample standard deviations over independently trained models and never claim bitwise reproducibility. Trained models are on the authors' Drive and are not in the repository.
