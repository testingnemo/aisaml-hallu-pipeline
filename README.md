# Trustworthy & Robust AI Output Verification Pipeline
### AISAML Capstone — Non-Generative Hallucination Detection + Adversarial Robustness

An open-source, CPU/Colab-friendly verification pipeline that detects **natural hallucinations** and **adversarially induced false answers** without paid APIs and **without any LLM-as-a-judge**. Detection fuses **15 bounded `[0.0, 1.0]` signals** (DeBERTa-v3 NLI with sentence max-risk pooling, internal context self-contradiction, optional question-aware premise check, MiniLM semantic consistency, and Unicode-sanitized deterministic heuristics) via an isotonic-calibrated `GradientBoostingClassifier` with a 3-tier HITL triage band (`GROUNDED` / `REVIEW` / `FLAGGED`).

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Q[Question] --> SAN[Unicode Sanitizer]
    C[Context] --> SAN
    A[Answer] --> SAN
    SAN --> S1["NLI (DeBERTa-v3)<br/>+ Max-Risk Pooling"]
    SAN --> S2["Context Self-Contradiction"]
    SAN --> S3["Question-Context Check"]
    SAN --> S4["Consistency (MiniLM)"]
    SAN --> S5["Upgraded Heuristics<br/>(Numbers, Entities, Triggers, LenRatio)"]
    S1 & S2 & S3 & S4 & S5 --> M["Calibrated Meta-Classifier<br/>(gb_d3_lr0.05 + Isotonic)"]
    M --> T{"HITL Triage<br/>[0.20, 0.43]"}
    T --> G[GROUNDED]
    T --> R[REVIEW]
    T --> F[FLAGGED]
```

---

## 2. Headline Verified Metrics (`seed=42`, commit `e2d40be`)

| Evaluation Slice | `n` | Acc | F1 | ROC-AUC | ECE / Brier | Key Note |
|---|---:|---:|---:|---:|---|---|
| **Clean `test.csv` (zero group leakage)** | 815 | **0.955** | **0.954** | **0.981** | 0.037 / 0.047 | PR-AUC `0.983`, R@5%FPR `0.956` |
| **Balanced `adversarial_test.csv`** | 240 | — | 0.826 | **0.954** | 0.145 / 0.119 | ADR **`0.992`**, ASR **`0.008`**, Benign FPR `0.408` |
| `halueval_length_matched.csv` (ratio `1.000`) | 608 | 0.536 | 0.671 | 0.849 | 0.238 / 0.221 | Quantifies HaluEval length shortcut |
| `GB Full (no len_ratio)` ablation | 815 | 0.885 | 0.882 | 0.953 | 0.037 / 0.085 | Adv FPR drops `0.408 → 0.375` |
| OOD: HaluEval Summarization (zero-shot) | 200 | 0.500 | 0.667 | 0.590 | 0.484 / 0.475 | Cross-task length shift (`200/200 FLAGGED`) |

**AISAML security highlights ([reports/security_metrics.json](reports/security_metrics.json)):**
- **White-box PGD ($\epsilon=0.30$):** `pgd`-trained linear classifier improves accuracy `0.517 → 0.607` (`+9.0 pp`) and cuts positive ASR `0.285 → 0.251`.
- **Black-box transfer ($B=1000$ binary queries):** Substitute fidelity `0.826`, transfer ASR up to `0.304` ($\epsilon=0.25$).
- **Training-time backdoor (1% poison / 38 rows):** Clean accuracy unchanged (`-0.002`) while trigger-injected ASR surges `0.226 → 0.990`.
- **Unicode homoglyph sanitizer:** Recovers explicit trigger detection from **`0.0% → 90.0%`**.

Full report, threat model, ablations, error taxonomy, and embedded diagnostic figures: **[reports/FINAL_REPORT.md](reports/FINAL_REPORT.md)**.

---

## 3. Repository Layout

```text
aisaml-hallu-pipeline/
├── Makefile                      # One-command data / train / eval / test / app targets
├── config.yaml                   # Seeds, models, split ratios, triage & PGD settings
├── requirements.txt              # Pinned open-source deps (incl. pytest)
├── .repomixignore / .gitignore   # Packing and VCS hygiene
├── CHANGELOG.md                  # Phase-by-phase changelog under [Unreleased]
├── data/processed/               # Grouped splits, 120-fact balanced adv suite, length-matched slice
├── src/
│   ├── utils.py                  # Seeding, Unicode sanitizer, sentence splitter, SHA-256/git helpers
│   ├── data_prep.py              # Grouped splitting, TQA filtering, balanced adv suite, length-matched slice
│   ├── verifier.py               # 15-signal MetaVerifier, val-only calibration & 3-tier HITL thresholds
│   ├── robust_train.py           # FGSM/PGD adversarial training & isolated LOFO diagnostic
│   ├── security_eval.py          # White-box, black-box transfer, poisoning/backdoor & adaptive text suite
│   └── evaluate.py               # Metrics, CIs, ablations, 6 diagnostic PNGs, conformal & OOD checks
├── app/app.py                    # Hardened 3-tab Gradio UI (lazy singleton, tempfiles, adaptive lab)
├── tests/                        # 30 pytest checks (data integrity, heuristics, verifier, UI)
├── models/meta_classifier.joblib # Saved calibrated classifier + metadata + SHA-256 provenance
├── notebooks/colab_quickstart.md # Colab CPU/T4 quickstart
└── reports/
    ├── FINAL_REPORT.md           # Full AISAML technical report with embedded figures
    ├── REPORT_OUTLINE.md         # Presentation structure & 6 viva Q&A cards
    ├── data_audit.md             # 80-row manual HaluEval/TQA label-noise & length audit
    ├── error_analysis.md         # 30 sampled FP/FN cases & taxonomy
    ├── ablation_table.md         # 5-stage + GB no-len_ratio + deployed ablation
    ├── metrics.json              # Full test/adv/source/CI/provenance JSON
    ├── security_metrics.json     # 4 AISAML security experiments
    ├── ood_conformal.json        # Split conformal coverage & zero-shot OOD check
    ├── val_model_selection.json  # Val-only 14-model benchmark, PGD & LOFO diagnostics
    └── figures/*.png             # 6 publication-grade diagnostic plots
```

---

## 4. Quickstart (Reproducible Commands)

```bash
# 1. Setup environment (CPU-only machines: install CPU torch first)
python -m venv .venv && source .venv/bin/activate
pip install "torch==2.4.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Run end-to-end via Makefile
make data      # Build grouped splits, balanced adversarial_test.csv & halueval_length_matched.csv
make train     # Val-only benchmark, calibration, HITL triage, PGD & isolated LOFO
make eval      # Test/adv metrics, CIs, security suite, 6 figures, conformal & OOD check
make test      # Run all 30 pytest checks
make app       # Launch Gradio UI at http://localhost:7860
```

See [notebooks/colab_quickstart.md](notebooks/colab_quickstart.md) for Google Colab (CPU / free T4) cells with `--cache_dir` feature caching.

---

## 5. Known Limitations
- **Length confounding:** HaluEval `label=0` spans are 4.5× shorter than `label=1` sentences (`heur_answer_len_ratio` carries `35.3%` of GB importance); see `halueval_length_matched.csv` results above.
- **Cross-task shift:** Zero-shot summarization OOD drops to `0.590` AUC; recalibration is required for non-QA tasks.
- **Single-context poisoning:** Hedged conflicting addenda inside `context` affect both `y=0` and `y=1` (`context_poisoning` AUC `0.567`), requiring external source-trust provenance.
- **Heuristic boundaries:** Lightweight regex/fuzzy entity matching (no neural NER), English-only evaluation, and Cyrillic `\u0443 → y` homoglyph edge case.
