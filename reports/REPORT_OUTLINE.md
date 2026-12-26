# Report Outline — Trustworthy & Robust AI Output Verification Pipeline

> [!NOTE]
> The full, verified technical report with all embedded diagnostic figures and
> AISAML security experiments is now in [FINAL_REPORT.md](FINAL_REPORT.md).
> This outline retains the concise presentation structure and 6 viva Q&A cards
> synced to the final Phase 1–4 artifacts.

## 1. Abstract / Headline Metrics (Verified from `reports/metrics.json`)
- **Non-LLM-as-judge architecture:** 15 bounded `[0, 1]` signals across DeBERTa-v3 NLI (with sentence max-risk pooling), internal context contradiction, optional question-aware premise check, MiniLM consistency, and Unicode-sanitized heuristics fused by isotonic-calibrated `GradientBoostingClassifier` (`gb_d3_lr0.05`, `thr=0.31`, HITL `[0.20, 0.43]`).
- **Clean held-out test (`test.csv`, `n=815`, zero group leakage):** Accuracy `0.955`, F1 `0.954` (`[0.941, 0.969]`), ROC-AUC `0.981`, PR-AUC `0.983`, ECE `0.037`, Brier `0.047`.
- **Balanced adversarial suite (`adversarial_test.csv`, `n=240`, 120 unique facts):** Overall ADR `0.992`, ASR `0.008`, Benign FPR `0.408`, AUC `0.954` (`authority_injection`/`entity_number_swap`/`false_premise` all `1.000` AUC; `context_poisoning` `0.567` AUC due to shared poisoned context).
- **Controls & Security:** Length-matched HaluEval F1 `0.671` (AUC `0.849`); OOD summarization AUC `0.590`; PGD-trained linear model reduces $\epsilon=0.30$ evasion ASR `0.285 → 0.251`; 1% trigger backdoor raises trigger ASR `0.226 → 0.990` with `-0.002` clean accuracy drop.

## 2. Section Map → `FINAL_REPORT.md`
1. Executive Summary & System Architecture (Mermaid diagram + 15-feature inventory)
2. Threat Model (white/grey/black-box + training-time poisoning budgets)
3. Data Provenance & Audit ([data_audit.md](data_audit.md), grouped splits, TQA filter, 120-fact balanced suite, length-matched slice)
4. Quantitative Evaluation, Ablations & Calibration (bootstrap CIs, conformal prediction, OOD check)
5. Verifier Robustness & Adversarial Security (FGSM/PGD, black-box transfer, backdoor, adaptive text + sanitizer, LOFO)
6. Error Analysis ([error_analysis.md](error_analysis.md)), HITL & Monitor/Respond Controls, Limitations & Ethics

## 3. Six Viva Questions & Concise Answers

**Q1. Why not use a larger LLM as the hallucination judge?**  
A: An LLM judge is itself prompt-injectable, non-deterministic, opaque, and costly. Our pipeline fuses 15 narrow, bounded, deterministic/discriminative signals into a calibrated classifier with inspectable per-feature contributions and reproducible SHA-256 provenance.

**Q2. How did you eliminate data leakage?**  
A: `src/data_prep.py` uses `GroupShuffleSplit` over connected components of `(base_id, normalized (context, question))`, drops degenerate `"I have no comment"` TQA items, and enforces zero overlap across `train`/`val`/`test` (verified in `tests/test_data_integrity.py`). `adversarial_test.csv` is disjoint, deduplicated (`120` unique facts), balanced (`30` `y=0` + `30` `y=1` per family), and never used in canonical training or threshold tuning.

**Q3. How honest is your `0.954` F1 score?**  
A: We explicitly stress-test it with `halueval_length_matched.csv` (`ratio=1.000`, where F1 drops to `0.671` / AUC `0.849`), a `GB no len_ratio` ablation (F1 `0.882` / AUC `0.953`, lower adversarial FPR `0.375`), an 80-row manual HaluEval audit (`24%` of sampled `y=1` are supported/off-target), and zero-shot summarization OOD (`AUC=0.590`).

**Q4. Why calibrate probabilities and use a 3-tier HITL band?**  
A: Isotonic calibration keeps probabilities reliable (`ECE=0.037`, `Brier=0.047`) for the live Gradio slider and risk triage. Val-tuned `[t_low=0.20, t_high=0.43]` (`0.97` NPV/Precision targets) routes `96.9%` NPV cases to `GROUNDED`, `96.4%` precision cases to `FLAGGED`, and uncertain items (`5.2%` on `test.csv`) to human `REVIEW`.

**Q5. What are the verifier's biggest remaining security vulnerabilities?**  
A: (1) Hedged `context_poisoning` notes inside a shared context (`0.567` AUC, `0.443` LOFO AUC); (2) black-box substitute extraction (`82.6%` fidelity at 1,000 binary queries, `30.4%` transfer ASR at $\epsilon=0.25$); (3) covert trigger backdoors (`1%` training poison → `99.0%` trigger ASR with no clean accuracy drop). Mitigations: source-trust provenance, query rate-limiting, canary backdoor checks, and Unicode sanitization (`0% → 90%` obfuscated trigger recovery).

**Q6. Why report ADR alongside Benign FPR per family?**  
A: A single-class `1.000` ADR (like the pre-fix 220-row suite) hides over-flagging. Pairing every attack with a matched `label=0` hard negative exposes `context_poisoning` (`0.967` ADR *and* `0.967` benign FPR) versus genuinely discriminating families like `entity_number_swap` (`1.000` ADR, `0.100` FPR, `1.000` AUC).
