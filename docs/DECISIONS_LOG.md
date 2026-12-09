# DECISIONS_LOG.md

| Date (2026) | Decision | Reason | Reversible? |
|---|---|---|---|
| Oct | Drop "Influence-Bounded RAG" and the "low-detection, high-influence" attack | Substantially published (AttnTrace, TracLLM, RAGOrigin, CausalArmor, Adversarial Decoding, etc.) | Only with new evidence |
| Oct | Direction: over-defense on hard-benign documents, mention-vs-use, cascade analysis, detector-vs-influence as measurement | Grounded in our own measured weakness; avoids crowded space | Discuss with user |
| Oct | Primary venue IEEE Access, mid-tier IEEE backup; not IEEE S&P | Soundness-based review fits a measurement paper; tier realism | Yes |
| Oct | `master` / `v1-baseline` untouched; work on `v2-research`; HF v1 files untouched | User's own plan; protects the original | No |
| Oct | Group-aware, deduplicated v2.1 splits (seed 42); evasion regenerated from each split's own injections | Old splits leaked | No |
| Oct | L2 index from train injections only | Old index contained the test sets | No |
| Oct | New L3 uses stock roberta-base tokenizer with verified probe and reload check | v1 tokenizer has 0 BPE merges | No |
| Oct | Checkpoint selection = last epoch | Val F1 saturated; best-F1 was an arbitrary tie-break | Only if val gets hard negatives |
| Oct | Report mean +- std over at least 4 seeds; never claim bitwise determinism | Measured same-seed noise about 0.035 | No |
| Oct | Report "confirmed benign" next to all-items FPR; keep both audit halves | Annotator drift (64 vs 94 percent clean) | No |
| Oct | Evasion reported as balanced accuracy (detection and benign FPR) | Detection-only evasion is misleading | No |
| Oct | L2 threshold chosen on dev with a pre-declared rule: smallest t in {0.50..0.95} with dev FPR (confirmed-benign adversarial) <= 0.10 and OOD <= 0.05, else L2 off. Result 0.65 | Avoid tuning on held-out | No |
| Oct | Held-out half used once for the final report | Statistical hygiene | No |
| Oct | Do not claim to beat published detectors | Different training data | No |
| Oct | Normalization front-end as an option, chosen per model on dev | Helps raw model, hurts augmented model on two tricks | Open (T5) |
| Oct | Augmentation: perturbations (7 trained tricks; 5 held-out tricks never trained) plus embedded injections plus longer benign documents | Fix dilution and perturbation brittleness | Pending 4-seed replication |
| Oct | Skip the relabel check and the Streamlit demo for now | User was overwhelmed; "leave it" | Yes, if the user asks |
| Oct | Never ask the user to paste tokens in chat; `getpass` only | Security | No |
| Oct | GitHub is the source of truth; do not unzip the old `rag_pif_scripts.zip` | It overwrote newer scripts once | No |
| Dec | Window rule: flag if any 120-word window has L3 above 0.95, L2 off for windows (chosen on dev by a pre-declared rule) | Dev grid was flat; held-out gain over the old rule is within noise | Yes |
| Dec | Normalization mode v2 chosen on dev; old none and full modes kept unchanged for reproducibility | v2 passed the benchmark guard; evidence is the unseen-trick run, not dev | Yes |
| Dec | Benchmark guard added after the first dev run: a mode must not hurt standard detection or FPR on dev | Trick tests cannot see harm to ordinary or multilingual text; a bug that corrupted Hindi and Telugu was found by inspection | No |
| Dec | Unseen final tricks (`scripts/tricks_final.py`) run once on held-out; underscore letters left unhandled on purpose | Honest gap for the report; v2 is not a blind test | No |
| Dec | Report long-document false positives as a trade-off, not as solved | Calibration changed little; synthetic concatenations may overstate it | Yes |
| Dec | Keep `models/aug` (seed 42) and `models/aug4` (4 seeds) separate on Drive | Retraining is not bitwise reproducible | No |

Rejected: modifying HF v1 tokenizer files; best-F1 checkpoint selection; claiming robustness on the basis of detection-only evasion; training or tuning on the held-out half.
