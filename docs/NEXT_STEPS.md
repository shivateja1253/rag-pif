# NEXT_STEPS.md

Follow in order unless the user redirects. One step at a time with exact Colab cells. Restore after a runtime reset:
mount Drive, clone, checkout `v2-research`, download data, build splits, build index, make dev split; then upload the
newest code zip (code not yet pushed is lost on reset, so push often).

## Done (Phase 1)
T3 4-seed augmentation replication; T4 window rule (tau 0.95, k 1, L2 off; small gain); T5 normalization mode (v2);
T8 improved normalizer; T10 latency; benchmark guard.

## Immediate
1. Finish the prior-art re-check: read PIDS-Bench (arXiv 2609.15017) in full, then Security-Fidelity Tradeoffs
   (arXiv 2606.30783), Rag and Roll, DACSI (arXiv 2606.09005); search mention-versus-use and cascade-feedback. Map each
   planned contribution to its closest paper; update section 4.3 of PROJECT_HANDOVER.md.
2. Tell the user, plainly, what is and is not novel. Evasion tricks and the over-blocking attack are not new attack classes;
   novelty has to come from the real-document corpus, mention-vs-use, the paired metric (detection plus benign FPR under the
   same trick, which exposed that the model flags odd characters), register analysis and robustness training.
3. Phase 2: fairness fine-tune of ProtectAI on the same rows (T6), Prompt Guard 2 in robustness runs (T7, needs a valid HF
   token), optional second annotator (T9).
4. Phase 3 (novelty): real-document security corpus (T11, human-labeled, independent, also settles whether long-document
   false positives are real), mention-vs-use model (T12), camouflage attack (T13), cascade feedback test (T14),
   end-to-end RAG test (T15). Decide with the user which two or three to do.
5. Phase 4: rerun key results with the final recipe on all seeds, confidence intervals and paired tests; resolve or drop v1
   claims (do not cite `layer3_multiseed_results.csv`).

## Finalization
README and model-card fixes; upload dataset v2.1 and final model to HF as new versions; figures and tables; paper draft;
three mock reviews; tag `v2.0-research-freeze`; choose venue and check current fees; submit.

## Housekeeping for the user
Delete each GitHub token after use (https://github.com/settings/tokens) and the Hugging Face token.
