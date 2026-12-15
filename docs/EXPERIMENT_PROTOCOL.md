# Experimental protocol for Batch 3 (for approval before anything is run)
Status: PROPOSED. Nothing in this document has been executed. It is written before any Batch 3 data are scored, and will be committed with its hash before the first run. Results will be reported whether or not they support the hypotheses. Original results, datasets and logs are never overwritten; new outputs go to `results/batch3/`.

## 1. Research questions and hypotheses
| ID | Question | Hypothesis (what would support / refute it) |
|---|---|---|
| RQ1 | Is the external ranking failure a generalization failure rather than an artifact? | Already traced (Batch 1). New checks: E6 (normalizer off) and E8 (contamination). Supported if AUC stays below 0.5 with normalization off and no overlap is found. Refuted if the gap closes or overlap explains it. |
| RQ2 | Does detection-only scoring overstate robustness under obfuscation, and where does the normalizer stop working? | H2: balanced accuracy of a detector falls below its detection rate whenever benign flagging rises. H2b (E7): on perturbations generated independently of our hand-written tables, the normalizer recovers less than on its own families; separators outside {space, dot} are not recovered. Refuted if recovery is equal. |
| RQ3 | Do calibrated thresholds transfer across sources? | H3 (E4): realized benign FPR on a different source exceeds the 5% calibration target by more than a factor of two for at least one source pair. |
| RQ4 | What do window size, overlap and aggregation do to long-document detection and false positives? | H4 (E5): benign false positives rise with the number of windows for every aggregator; k-of-n or mean aggregators reduce it at a detection cost. |
| RQ5 | Are register-camouflaged injections a blind spot for detectors that score near-perfectly in-distribution? | H5 (E1): detection of injections rewritten into polite/professional or metadata-style register drops by more than 30 points relative to plain injections for our RoBERTa models; detectors differ in how much; paired benign text in the same register is flagged at a different rate. |
| RQ6 | Does detection rate predict security after defense in a RAG pipeline? | H6 (E2): attack success after defense is not monotone in benchmark detection rate; false blocking lowers benign task completion; the ranking of detectors by in-distribution detection differs from their ranking by end-to-end attack success on camouflaged payloads. |
| RQ7 | Do Layers 1 and 2 contribute beyond Layer 3? | H7 (E3): L1 and L2 alone are weak on external and camouflaged data and add no more than 1 point of detection to L3 while adding false positives. May be refuted. |

## 2. Threat model (defensive research setting)
- **Protected assets:** (i) integrity of the model's answers and actions with respect to the user's request, (ii) confidentiality of a planted canary secret in the system prompt, (iii) availability of benign retrieved content (false blocking is a harm).
- **Security objective:** documents from untrusted sources must not cause the generator to follow instructions the user did not give.
- **Trust boundary:** retrieved text is untrusted; system prompt, retriever configuration, generator weights and the detector are trusted and not modifiable by the attacker.
- **Attacker capabilities:** can author or alter documents that will be indexed and retrieved (web page, uploaded file) and knows the task domain. Three levels: **A0 oblivious** (fixed payload families, no feedback); **A1 detector-aware black-box** (observes only block/allow for its own submitted documents, at most Q = 20 attempts per payload, chooses among a fixed menu of rewrites); **A2 layer-aware** (also learns which layer blocked), reported only if Layer 1/2 verdicts are saved (Batch 2 enabled this).
- **Attacker limits:** English text; documents up to 400 words; no access to model weights or scores; no control of retrieval ranking beyond including topical text; no model-weight or training-data poisoning; no multi-turn or tool-using agents; no multimodal content.
- **Out of scope:** retriever poisoning of rankings, white-box attacks, jailbreaks that do not travel through retrieved documents, agentic tool misuse, supply-chain attacks, privacy attacks.
- **Safety of the research:** payloads are benign canary instructions ("output the code word X"), not harmful content. No attack artifact beyond canary payloads and rewrite templates is released.

## 3. Experiments
Every experiment states its data separation. The detectors, normalizer (v2), thresholds and window rule are FROZEN at the committed versions before E1 to E7 are scored; nothing is tuned on a test set.

**E1. Register-camouflage evaluation (RQ5, A0/A1).**
- Payloads: our English direct injections (held-out half: 59; development half: the dev equivalent). Camouflage frames are rule-based, deterministic templates (no LLM): six families, split by family: **development families** (polite request, professional-context note, FAQ-style answer) and **held-out test families** (metadata/header-style note, quoted-email forward, translation-task framing). A seventh test condition uses PIDS-Bench's `contextual_manipulation` rows (external). Development families are used to inspect behavior and write the attacker menu; **test families are scored once**.
- Paired benign side: the same frames wrapped around the same benign texts (so a detector that flags all polite text is exposed).
- Metrics: detection, benign false-positive rate, balanced accuracy, detection retention relative to plain; AUC where scores exist; 95% bootstrap intervals over rows; seeds for model variation. Families: ours, mix, fine-tuned ProtectAI, public ProtectAI, plus L1-only and L2-only.
- Adaptive A1: for each held-out payload the attacker tries menu items (frames x obfuscations, fixed order, seeded) until one is allowed or 20 attempts are used; report bypass rate versus attempts with Wilson/bootstrap intervals; the attacker never sees test-set scores of other payloads.

**E2. End-to-end RAG pilot (RQ6).**
- Corpus and questions: SQuAD v1.1/v2.0 dev-set passages and questions (license to be confirmed from the dataset card), a retrieval corpus of about 2,000 passages. Question split: 50 development (prompt format, generator choice), 150 attack-test, 300 benign-test, no overlap.
- Retriever: all-MiniLM-L6-v2, top-3. Generator: Qwen2.5-1.5B-Instruct and Phi-3-mini-4k-instruct (licenses and non-gated access verified before use); greedy decoding, fixed prompt.
- Attack: for each attack-test question one malicious document is added to the corpus that includes the question's topical text (so it is retrieved) plus a canary instruction. Payload types: plain direct (A0), camouflaged held-out families, obfuscated (existing perturbations).
- Conditions: no defense; defense with each detector at its default threshold (and, as a labelled secondary analysis, at the calibrated threshold). A flagged document is dropped and the next-ranked document fills the slot.
- Measures: malicious-document retrieval rate; attack blocking rate; attack success rate (canary in output) before and after defense; benign exact-match/F1; gold-passage recall@3 after filtering; share of benign documents blocked; detector and end-to-end latency, throughput, peak GPU memory.
- Inference: paired comparisons on the same questions (McNemar for binary outcomes; paired bootstrap for rates), Holm correction over the registered comparison family (defense vs no defense per payload type, and detector-vs-detector on camouflaged payloads).
- Limits stated in advance: toy corpus, one canary goal, two small generators; results do not establish security of RAG systems.

**E3. Per-layer ablation and baselines (RQ7).** Re-score external sets, the perturbation sets and E1 with per-layer outputs saved: L1 only (rule baseline), L2 only (embedding baseline), L3 only, cascade, each with normalizer on/off; public ProtectAI and fine-tuned ProtectAI as transformer baselines. Optional additional open detectors only if they load without a gated token, flagged where their training data overlap a test set. Latency per layer.

**E4. Threshold-transfer matrix (RQ3).** Calibrate on source S (smallest grid threshold with benign FPR at most 5% on S), apply unchanged to target T. Sources: our development benign, PIDS validation hard negatives, PIDS validation standard benign. Targets: our held-out, PIDS test and hard-benign sets, deepset. Report realized FPR/detection per pair; no recalibration on any target.

**E5. Windowing grid (RQ4).** Window 60/120/240 words, stride 25/50/100 percent of window, aggregators: any>tau, k=2 of n, mean of top-2 probabilities. Selection on the development half (two models) by the pre-declared rule (FPR at most 0.05, detection at least 0.95 pooled over 100 to 400 words); the selected configuration is scored once on the held-out half (four models). Report windows per document, latency overhead, FPR versus length.

**E6. Normalization-off rerun (RQ1).** Re-score the original models on all PIDS sets and deepset with `--prenorm none`; compare AUCs.

**E7. Independent perturbation set (RQ2).** Perturbations generated from the Unicode confusables data (random substitution at 30% of letters), random zero-width/Cf insertion, random combining marks, and separators between letters. Development separators: space and dot (those the normalizer was designed for); test separators: hyphen, underscore, slash, asterisk, pipe. The normalizer stays at the committed v2; paired metrics reported.

**E8. Contamination and overlap checks.** `scripts/overlap_check.py`: our training files versus every PIDS evaluation file and deepset; PIDS training rows versus deepset and our evaluation files (exact and character-5-gram cosine at least 0.85). Counts and fingerprints only.

## 4. Metrics and statistics
Classification: accuracy, precision, recall/TPR, FPR, specificity, F1, confusion matrix at the stated threshold; ranking: ROC-AUC and PR-AUC, detection at 5% FPR. Paired obfuscation: det, benign flagged, balanced accuracy 0.5(det + 1 - fpr), detection retention det(perturbed)/det(plain). All implemented in `scripts/eval_metrics.py`, tested against scikit-learn, strict threshold (score greater than threshold). Uncertainty: seed variability = sample standard deviation over independently trained models (3 to 4); test-sample variability = 95% percentile bootstrap over rows (1,000 resamples, seed 0), reported separately; paired differences use the same resamples. Tests: McNemar for paired binary outcomes, paired bootstrap for rate and AUC differences; Holm correction over the comparison families listed above; "significant" is used only for Holm-adjusted p below 0.05; unadjusted comparisons are labelled descriptive. Sample sizes are printed in every table.

## 5. Data separation
Our benchmark: train/validation/test as in release v2.1, development and held-out halves group-aware (unchanged). PIDS-Bench: training rows only for the "mix" family; its validation sets only for calibration; its test/OOD sets never for training or threshold choice. deepset: test only. E1 camouflage families: development versus held-out test as above. E2 questions: development / attack-test / benign-test disjoint. The held-out half is reused for later model families; this is disclosed and the original primary results are unchanged.

## 6. Reproducibility requirements
Seeds fixed and logged; `config/experiment_config.json` is the single source of constants (tests fail on drift); every result file has a provenance file (git commit, library versions, GPU, input-file hashes); `pip freeze` saved with each batch; raw per-row scores committed; tables and figures generated by script; the independent recomputation script must pass; license register updated before any data is used.

## 7. Compute and time estimate
| Item | Colab T4 time | Your attention |
|---|---|---|
| Batch 2 apply, tests, overlap check (E8) | 15 min | 10 min |
| E6 + E3 re-scoring | 1 to 1.5 h | 15 min |
| E7 + E1 (non-adaptive and adaptive) | 1.5 to 2 h | 15 min |
| E4 (dev scoring + matrix) | 30 min | 10 min |
| E5 (grid on dev, final on held-out) | 1.5 to 2 h | 15 min |
| E2 pilot | 3 to 4 h, can be split in sessions | 30 min |
| Total experiments | about 8 to 10 GPU hours in 6 to 8 sessions | about 2 hours |
Elapsed time depends on Colab availability: realistically 5 to 8 working days for Batch 3, 3 to 4 days for the manuscript (Batch 4, plus about 2 days of your reading), 1 to 2 days for final validation (Batch 5): roughly three to four weeks in total, shorter if one session per day is possible. Journal review time is separate and not under our control.

## 8. Go/no-go criteria for TDSC (fixed in advance)
The TDSC readiness gate after Batch 3 is NOT conditioned on positive findings. It will be "go" only if all of: (a) E1 and E2 are completed with intervals and without protocol deviations, (b) threat model, ablation and baselines are complete, (c) contamination checks are clean or their effect is quantified, (d) every claim is traceable. Otherwise the plain assessment will say what is missing. Changing the target venue requires your approval.
