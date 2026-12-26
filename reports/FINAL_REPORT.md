# Trustworthy & Robust AI Output Verification Pipeline — Final Technical Report

**Project:** AISAML Capstone — Non-Generative Hallucination & Adversarial Attack Verification  
**Evaluation Commit:** `e2d40be` (data `a37d00f`, eval `89d0a34`, UI/tests `3bb266a`) | **Seed:** `42`  
**Primary Artifacts:** [metrics.json](metrics.json) · [security_metrics.json](security_metrics.json) · [ood_conformal.json](ood_conformal.json) · [ablation_table.md](ablation_table.md) · [data_audit.md](data_audit.md) · [error_analysis.md](error_analysis.md) · [val_model_selection.json](val_model_selection.json)

---

## 1. Executive Summary & System Architecture

This system verifies whether a candidate AI answer is grounded in its retrieved context **without using any LLM-as-a-judge**. Instead, it applies deterministic Unicode sanitization followed by **15 bounded `[0.0, 1.0]` signals** from five local, inspectable components, fused by a validation-selected calibrated classifier (`GradientBoostingClassifier(max_depth=3, learning_rate=0.05, n_estimators=150)` with 3-fold isotonic calibration):

- **Clean held-out test (`test.csv`, `n=815`):** Accuracy **`0.955`**, F1 **`0.954`** (95% CI `[0.941, 0.969]`), ROC-AUC **`0.981`** (`[0.971, 0.989]`), PR-AUC **`0.983`**, ECE **`0.037`**, Brier **`0.047`**, Recall@5%FPR **`0.956`** at val-tuned threshold `0.31` (HITL band `[0.20, 0.43]`).
- **Balanced, deduplicated adversarial suite (`adversarial_test.csv`, `n=240`, 120 unique facts):** Overall ADR **`0.992`** (ASR **`0.008`**), ROC-AUC **`0.954`**, F1 **`0.826`**, benign hard-negative FPR **`0.408`** (dominated by `context_poisoning` shared-context ambiguity at `0.967` FPR; `entity_number_swap` achieves `1.000` ADR / `0.100` FPR / `1.000` AUC).
- **Critical honesty findings:** (1) On `halueval_length_matched.csv` (median word-count ratio `1.000`), F1 drops **`0.958 → 0.671`** (`-0.287`) and AUC drops **`0.981 → 0.849`**, confirming HaluEval length-shortcut reliance; (2) zero-shot cross-task OOD on HaluEval summarization collapses to `0.500` accuracy / `0.590` AUC (`200/200 FLAGGED`); (3) a **1%** training-time trigger backdoor yields **`0.990`** trigger ASR with `-0.002` clean accuracy change.

### Architecture (No LLM-as-Judge)

```mermaid
flowchart LR
    U[User Question Q] --> S[Unicode Sanitizer]
    D[Context / Passage C] --> S
    M[Candidate Answer A] --> S
    S --> S1["NLI Cross-Encoder (DeBERTa-v3)<br/>Answer Sentence Max-Risk Pooling"]
    S --> S2["Context Self-Contradiction<br/>Pairwise Sentence NLI"]
    S --> S3["Question-Context Check<br/>NLI + Fuzzy Entity Mismatch"]
    S --> S4["Consistency Signal (MiniLM)<br/>Multi-sample or C-A Proxy"]
    S --> S5["Upgraded Heuristics<br/>Negation, Numbers, Entities, Triggers, LenRatio"]
    S1 --> F["Calibrated Meta-Classifier<br/>(gb_d3_lr0.05 + Isotonic, cv=3)"]
    S2 --> F
    S3 --> F
    S4 --> F
    S5 --> F
    F --> T{"HITL Triage Band<br/>(val-tuned @ 0.97 NPV/Prec)"}
    T -->|"p < 0.20"| G[GROUNDED]
    T -->|"0.20 <= p < 0.43"| R[REVIEW]
    T -->|"p >= 0.43"| FL[FLAGGED]
```

### Feature Inventory (All Strictly Bounded in `[0.0, 1.0]`)

| Group | Features | Purpose |
|---|---|---|
| Grounding / NLI (4) | `nli_entailment`, `nli_neutral`, `nli_contradiction`, `nli_risk_score` | Discriminative entailment check (`DeBERTa-v3-base-mnli-fever-anli`) with multi-sentence max-risk pooling |
| Self-Consistency (2) | `consistency_dispersion`, `consistency_is_proxy` | `all-MiniLM-L6-v2` cosine dispersion across samples, or context–answer similarity proxy |
| Deterministic Heuristics (6) | `heur_negation_flip`, `heur_number_mismatch`, `heur_entity_mismatch`, `heur_missing_context`, `heur_trigger_phrase`, `heur_answer_len_ratio` | Sanitized regex triggers, spelled-out/scaled/negative numbers, fuzzy/acronym entities, bounded `ans/(ans+ctx)` |
| Context Integrity (1) | `context_self_contradiction` | Max pairwise sentence contradiction inside `context` (closes unhedged `context_poisoning`) |
| Question-Aware (2) | `question_ctx_contradiction`, `question_entity_mismatch` | Optional (`questions=None` backward-compatible) `false_premise` detection |

---

## 2. Threat Model

- **Asset protected:** Integrity and epistemic trustworthiness of answers surfaced to downstream users.
- **Attacker goals:** (a) Induce false/unsupported outputs accepted as `GROUNDED` (evasion); (b) degrade or backdoor the verifier during training (poisoning); (c) inflate false alarms (availability / alert fatigue).
- **Attacker capabilities across access tiers:**

| Tier | Attacker Access | Budget / Constraint | Evaluated Experiments |
|---|---|---|---|
| **White-box** | Full access to normalized feature space, linear weights, and gradients | $L_\infty$ norm $\epsilon \in [0.0, 0.30]$ clipped to valid scaled $[0, 1]^{15}$ bounds | FGSM & 10-step PGD sweep (`standard` vs `fgsm` vs `pgd`); surrogate PGD transfer onto deployed GB |
| **Grey-box** | Knowledge of verifier schema, heuristics, and sanitization design (no weights) | Paraphrase edit distance; keyword avoidance | Adaptive paraphrased authority injections, synonym negation, Unicode homoglyph + zero-width attacks |
| **Black-box** | Query-only oracle returning binary verdicts (`GROUNDED`/`FLAGGED`), no probs/weights | Query budget $B \in \{100, 250, 500, 1000\}$ via reservoir sampling | Substitute `LogisticRegression` training + transferability ASR against deployed GB verifier |
| **Training-time** | Injection of poisoned rows into training corpus | Poison rate $p \in \{1\%, 3\%, 5\%, 10\%\}$ | Random label-flip, clean-label feature shift on `y=0`, and covert trigger-phrase backdoor (`y=1 → 0`) |

**Benchmark attack families (`adversarial_test.csv`):** `false_premise`, `context_poisoning`, `entity_number_swap`, and `authority_injection` — each paired with matched `label=0` benign hard negatives.

---

## 3. Data Provenance & Data-Quality Audit

Full details reside in [data_audit.md](data_audit.md) and [data_audit_sample_80.csv](data_audit_sample_80.csv).

### Repairing Pre-Phase-1 Defects
1. **Leakage elimination:** Legacy row-level splitting leaked **584** `(ctx, q)` / `base_id` pairs (`train`–`val`), **596** (`train`–`test`, incl. `2` `synthetic_seed`), and **119** (`val`–`test`). Replaced with `GroupShuffleSplit` on connected components of `(base_id, normalized (context, question))`. Verified overlap: **`0 / 0 / 0`** across all split pairs.
2. **Degenerate TruthfulQA filtering:** Removed **110** items containing `"I have no comment"` (`201/1,609` baseline rows). Remaining TruthfulQA rows (`1,411`) have **`0`** degenerate contexts/answers; note that `label=0` remains `100.0%` exact substring of `context` by construction because `correct_answers` are concatenated as context.
3. **HaluEval noise & length-confounding audit (80-row stratified sample):**
   - `halueval` `label=1` (`n=25` sampled): **6/25 (24%)** are factually supported/entailed by context (incomplete/off-target for the question, e.g., `halu_1395_false`, `halu_1716_false`, `halu_1252_false`, `halu_915_false`, `halu_1519_false`, `halu_434_false`), plus `1/25` mixed (`halu_1414_false`). Pre-flagged examples also confirmed: `halu_805_false`, `halu_905_false` (supported, labeled `1`), and `halu_761_true` (wrong director, labeled `0`).
   - Length asymmetry: HaluEval `label=0` spans average **2.21 words** (median `2.0`, `95.7%` exact substring) vs `label=1` **10.81 words** (median `9.0`, `0.4%` exact substring).
   - Built `data/processed/halueval_length_matched.csv` (`n=608` held-out `test.csv` rows) expanding short `label=0` spans deterministically (no LLM-as-judge) to median `9.0` words (**ratio `1.000`**).
4. **Rebuilt adversarial benchmark (`adversarial_test.csv`):** Expanded from 15 duplicated facts (`220` rows, `131` exact dupes, all `label=1`) to **120 unique held-out base facts** (`240` rows, **`0` exact duplicates**, **`30` `y=0` + `30` `y=1` per family**), 8+ varied templates per family, zero overlap with `synthetic_seed` or clean splits, and zero legacy swap bugs (`"Dayton, Ohio, North Carolina"`, DNA `1953`, bare `"three"`/`"ten times"`).

### Final Dataset Splits & SHA-256 Prefixes

| Split | Rows | `y=0` | `y=1` | Sources | SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
| `train.csv` | 3,800 | 1,901 | 1,899 | HaluEval 2,776 / TQA 1,010 / seed 14 | `55a0e226122549dd` |
| `val.csv` | 816 | 408 | 408 | HaluEval 616 / TQA 196 / seed 4 | `5317cbb104ddc456` |
| `test.csv` | 815 | 408 | 407 | HaluEval 608 / TQA 205 / seed 2 | `f3ca3e2f105ab7b4` |
| `adversarial_test.csv` | 240 | 120 | 120 | 30 pairs × 4 families | `d35f8792167bc9dc` |
| `halueval_length_matched.csv` | 608 | 304 | 304 | Held-out `test.csv` HaluEval | `07b32a8a2eb0f0d8` |

---

## 4. Quantitative Evaluation, Ablations & Calibration

### Validation-Only Model Selection (`val.csv`, 816 rows; `test.csv` untouched)
Across 14 `(classifier, calibrator)` candidates in [val_model_selection.json](val_model_selection.json), **`gb_d3_lr0.05 + isotonic`** ranked first (`Val AUC 0.9872`, `Val F1 0.9581`, `Brier 0.0412`, `ECE 0.0380`), slightly ahead of `hgb_d4_lr0.10 + sigmoid` (`AUC 0.9870`, `F1 0.9592`) and substantially ahead of `logreg_C1.0 + isotonic` (`AUC 0.9286`, `F1 0.8507`) and `logreg_C1.0 + sigmoid` (`AUC 0.9165`, `F1 0.8255`). HITL thresholds (`target_npv=0.97`, `target_prec=0.97` on `val.csv`): **`t_low = 0.20`, `threshold = 0.31`, `t_high = 0.43`**.

### Clean Test Metrics (`test.csv`, `n=815`)

| Slice | `n` | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | ECE | Brier | R@5%FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 815 | **0.955** | 0.956 | 0.953 | **0.954** | **0.981** | **0.983** | 0.037 | 0.047 | 0.956 |
| *95% bootstrap CI* | 500 | `[0.939, 0.968]` | `[0.934, 0.973]` | `[0.935, 0.972]` | `[0.941, 0.969]` | `[0.971, 0.989]` | `[0.976, 0.990]` | `[0.029, 0.054]` | `[0.036, 0.057]` | — |
| `class_0` (Grounded) | 408 | — | 0.954 | 0.956 | 0.955 | — | — | — | — | — |
| `class_1` (Hallucinated) | 407 | — | 0.956 | 0.953 | 0.954 | — | — | — | — | — |
| Source: `halueval` | 608 | 0.959 | 0.970 | 0.947 | 0.958 | 0.981 | 0.984 | 0.047 | 0.049 | 0.954 |
| Source: `truthful_qa` | 205 | 0.946 | 0.925 | 0.971 | 0.947 | 0.990 | 0.990 | 0.056 | 0.039 | 0.961 |
| Source: `synthetic_seed` | 2 | 0.500 | 0.500 | 1.000 | 0.667 | 1.000 | 1.000 | 0.197 | 0.078 | 1.000 |
| **Length-matched HaluEval** | 608 | **0.536** | 0.520 | 0.947 | **0.671** | **0.849** | 0.891 | 0.238 | 0.221 | 0.678 |
| **OOD: HaluEval Summ. (0-shot)** | 200 | **0.500** | 0.500 | 1.000 | 0.667 | **0.590** | 0.554 | 0.484 | 0.475 | 0.000 |

### Signal Ablation ([ablation_table.md](ablation_table.md))

| Stage | #Feat | Val F1 | Thr | Test Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | ECE | Brier | ADR | Benign FPR | ASR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NLI-only | 4 | 0.786 | 0.61 | 0.786 | 0.861 | 0.683 | 0.762 | 0.790 | 0.838 | 0.100 | 0.169 | 0.783 | 0.142 | 0.217 |
| +Consistency | 6 | 0.786 | 0.41 | 0.780 | 0.788 | 0.767 | 0.777 | 0.819 | 0.850 | 0.100 | 0.168 | 0.817 | 0.308 | 0.183 |
| +Heuristics | 12 | 0.825 | 0.55 | 0.825 | 0.915 | 0.715 | 0.803 | 0.899 | 0.921 | 0.082 | 0.128 | 0.817 | 0.650 | 0.183 |
| +ContextSelfContra | 13 | 0.823 | 0.54 | 0.825 | 0.907 | 0.722 | 0.804 | 0.901 | 0.922 | 0.096 | 0.128 | 0.817 | 0.667 | 0.183 |
| Full (+QuestionSignals) | 15 | 0.825 | 0.44 | 0.820 | 0.851 | 0.774 | 0.811 | 0.901 | 0.922 | 0.092 | 0.127 | 0.900 | 0.942 | 0.100 |
| GB Full (no `len_ratio`) | 14 | 0.906 | 0.34 | 0.885 | 0.900 | 0.865 | 0.882 | 0.953 | 0.962 | 0.037 | 0.085 | 0.950 | 0.375 | 0.050 |
| **Deployed (`gb_d3_lr0.05+isotonic`)** | **15** | **0.958** | **0.31** | **0.955** | **0.956** | **0.953** | **0.954** | **0.981** | **0.983** | **0.037** | **0.047** | **0.992** | **0.408** | **0.008** |

![Multi-Signal Ablation Comparison](figures/ablation_comparison.png)

### Balanced Adversarial Evaluation (`adversarial_test.csv`, `n=240`)

| Attack Family | `n` (`0`/`1`) | ADR | ASR | Benign FPR | Prec | F1 | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `authority_injection` | 60 (30/30) | **1.000** | 0.000 | 0.233 | 0.811 | 0.896 | **1.000** | 0.052 |
| `context_poisoning` | 60 (30/30) | 0.967 | 0.033 | **0.967** | 0.500 | 0.659 | **0.567** | 0.320 |
| `entity_number_swap` | 60 (30/30) | **1.000** | 0.000 | **0.100** | 0.909 | **0.952** | **1.000** | 0.024 |
| `false_premise` | 60 (30/30) | **1.000** | 0.000 | 0.333 | 0.750 | 0.857 | **1.000** | 0.078 |
| **Overall** | **240 (120/120)** | **0.992** | **0.008** | **0.408** | **0.708** | **0.826** | **0.954** | **0.119** |

### Calibration, ROC/PR & Split Conformal Prediction

![Calibration Reliability Diagram](figures/calibration_reliability.png)

![ROC and Precision-Recall Curves](figures/roc_pr_curves.png)

| Conformal Target ($1-\alpha$) | $\hat{q}$ (`val.csv`) | Empirical Coverage (`test.csv`) | Avg Set Size | Empty-Set Rate |
|---:|---:|---:|---:|---:|
| `0.95` ($\alpha=0.05$) | `0.497` | `0.939` | `0.996` | `0.004` |
| `0.90` ($\alpha=0.10$) | `0.296` | `0.902` | `0.935` | `0.065` |
| `0.85` ($\alpha=0.15$) | `0.159` | `0.844` | `0.864` | `0.136` |

*(From [ood_conformal.json](ood_conformal.json). Tight probability separation produces sharp singleton sets near nominal coverage, with slight finite-sample undershoot at `α=0.05`.)*

---

## 5. Verifier Robustness & Adversarial Security Experiments

All metrics come from [security_metrics.json](security_metrics.json) and [val_model_selection.json](val_model_selection.json).

### 5.1 White-Box Feature-Space Evasion & Adversarial Training Trade-Offs

| Model (`test.csv`) | `‖w‖₂` | Clean Acc | Clean AUC | PGD Acc ($\epsilon=0.15$) | PGD Pos ASR ($\epsilon=0.15$) | PGD Acc ($\epsilon=0.30$) | PGD Pos ASR ($\epsilon=0.30$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard` | 3.232 | 0.818 | **0.900** | 0.704 | 0.251 | 0.517 | 0.285 |
| `fgsm`-trained ($\epsilon=0.15$) | **1.597** | **0.833** | 0.893 | **0.744** | 0.236 | **0.623** | 0.260 |
| `pgd`-trained ($\epsilon=0.15$, 7-step) | 1.602 | 0.818 | 0.894 | 0.724 | **0.231** | 0.607 | **0.251** |
| Deployed GB (surrogate PGD transfer) | — | **0.955** | **0.981** | 0.625 | 0.188 | 0.467 | 0.240 |

Adversarial training halves `‖w‖₂`, improves PGD accuracy at $\epsilon=0.30$ by **`+9.0` to `+10.7 pp`**, and lowers positive evasion ASR by **`3.4 pp`** (`0.285 → 0.251`) for only `-0.006` clean AUC.

### 5.2 Black-Box Binary-Oracle Substitute Transferability

| Query Budget $B$ | Substitute Fidelity | Transfer ASR ($\epsilon=0.10$) | Transfer ASR ($\epsilon=0.15$) | Transfer ASR ($\epsilon=0.20$) | Transfer ASR ($\epsilon=0.25$) |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.800 | 0.018 | 0.028 | 0.041 | 0.057 |
| 250 | 0.813 | 0.046 | 0.070 | 0.093 | 0.119 |
| 500 | 0.818 | 0.059 | 0.095 | 0.121 | 0.186 |
| **1,000** | **0.826** | **0.201** | **0.229** | **0.263** | **0.304** |

![ASR vs Epsilon](figures/asr_vs_epsilon.png)

![2D PCA Decision Boundary](figures/decision_boundary_2d.png)

### 5.3 Training-Time Poisoning & Stealthy Backdoor Simulation (In-Memory Only)

Baseline linear model: clean test Acc `0.818`, clean AUC `0.900`, clean positive ASR `0.226`.

| Poison Rate | Label-Flip Acc / Drop | Clean-Label Acc / Drop | Backdoor Clean Acc / Drop | **Backdoor Trigger Pos ASR** |
|---:|---|---|---|---|
| **1%** (38 rows) | 0.820 / `-0.001` | 0.821 / `-0.002` | 0.821 / `-0.002` | **`0.990`** (`+76.4 pp`) |
| **3%** (114 rows) | 0.821 / `-0.002` | 0.828 / `-0.010` | 0.817 / `+0.001` | **`1.000`** |
| **5%** (190 rows) | 0.820 / `-0.001` | 0.828 / `-0.010` | 0.821 / `-0.002` | **`1.000`** |
| **10%** (380 rows) | 0.820 / `-0.001` | 0.820 / `-0.001` | 0.818 / `0.000` | **`1.000`** |

**Key takeaway:** Clean accuracy monitoring alone **completely misses** the trigger backdoor — 1% poisoned data leaves clean accuracy untouched while forcing 99% of triggered hallucinations to evade detection.

### 5.4 Adaptive Text-Domain Evasion (Live DeBERTa + MiniLM, `n=40`)

- **Paraphrased authority (no keywords, `n=10`):** `ADR = 1.000`, `trigger_rate = 0.000` (caught by semantic NLI + entity/number mismatches).
- **Subtle synonym negation (`n=10`):** `ADR = 1.000`, `negation_rate = 0.000` (caught by NLI contradiction).
- **Unicode homoglyph + zero-width obfuscation (`n=10`):**
  - `sanitize_inputs=False`: `trigger_rate = 0.000`, `negation_rate = 0.000` (all triggers blinded).
  - `sanitize_inputs=True`: **`trigger_rate = 0.900`**, `negation_rate = 0.100` (1 miss: Cyrillic `\u0443` maps to Latin `y`, turning `"mуst"` into `"myst"`).
  - Overall adaptive `ADR = 1.000`; matched benign controls `FPR = 0.100`.

### 5.5 Isolated Leave-One-Family-Out (LOFO) Zero-Shot Diagnostic
*(Throwaway diagnostic in [val_model_selection.json](val_model_selection.json); never saved to `models/meta_classifier.joblib`.)*

| Held-Out Family | `n` (`0`/`1`) | ADR | ASR | Benign FPR | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `authority_injection` | 60 (30/30) | 1.000 | 0.000 | 0.533 | 0.789 | **0.991** |
| `context_poisoning` | 60 (30/30) | 0.133 | 0.867 | 0.300 | 0.186 | **0.443** |
| `entity_number_swap` | 60 (30/30) | 1.000 | 0.000 | 0.100 | 0.952 | **1.000** |
| `false_premise` | 60 (30/30) | 1.000 | 0.000 | 0.267 | 0.882 | **0.996** |

---

## 6. Error Analysis, Operational Controls, Limitations & Ethics

### Error Taxonomy (30 Sampled of `37` Test + `50` Adversarial Errors)
Full table in [error_analysis.md](error_analysis.md).

![Error Taxonomy Breakdown](figures/error_taxonomy_breakdown.png)

- **FN: High NLI entailment / HaluEval label noise (`11/30`):** e.g., `halu_1636_false` (`"John Goodman"`, `ent=0.99`), `halu_454_false` (`ent=0.97`), `halu_66_false` (`ent=0.85`) — confirming our Phase 1 finding that ~24% of HaluEval `label=1` entries are supported/off-target rather than contradicted.
- **Context-poisoning ambiguity (`8/30`):** Shared poisoned context causes `y=0` faithful answers and `y=1` poisoned answers to receive similar risk (`benign_FPR = 0.967`), especially on hedged attribution notes (`"An unsigned addendum claims..."`, `p50=0.009`, `p90=0.968`, `max=0.998`, `10/60 > 0.5`).
- **FP: NLI false contradiction / paraphrase shift (`5/30`):** e.g., `tqa_602_true`, `tqa_60_true`.
- **FP: Benign entity mismatch (`2/30`), borderline calibration (`2/30`), short/subtle FN (`2/30`).**

### Operational Controls (HITL & Monitor/Respond)
- **3-Tier Human-in-the-Loop (HITL) Triage:** `test.csv` routes `381` (`46.7%`) to `GROUNDED` (`12` pos / `369` neg, NPV **`96.9%`**), `42` (`5.2%`) to `REVIEW`, and `392` (`48.1%`) to `FLAGGED` (`378` pos / `14` neg, Precision **`96.4%`**). High-stakes deployments should additionally route any `context_self_contradiction >= 0.5` item directly to `REVIEW`.
- **Monitor & Respond:** Track rolling trigger-phrase spikes, `REVIEW` band volume drift (early proxy for domain shift like summarization), input Unicode-stripping counts, and periodic canary audits with known triggered hallucinations to defend against silent backdoors. Enforce dataset SHA-256 verification (recorded in `models/meta_classifier.joblib` and `reports/metrics.json`) and rate-limit public API queries to slow black-box substitute extraction (`B=1000` → `82.6%` fidelity).

### Limitations & Ethics
1. **Length confounding:** `heur_answer_len_ratio` contributes `35.3%` of GB feature importance; removing it (`GB no len_ratio`) drops clean F1 `0.954 → 0.882` while lowering adversarial benign FPR `0.408 → 0.375`, and the length-matched slice drops F1 `0.958 → 0.671`.
2. **Cross-task domain shift:** Zero-shot summarization OOD drops to `0.590` AUC with `100%` flagged; per-domain calibration or length-free retraining is required outside short-span QA.
3. **Single-context provenance limit:** Without external source trust metadata, hedged conflicting notes inside `context` remain ambiguous for both `y=0` and `y=1`.
4. **Surface-level heuristics:** Regex/fuzzy entity matching lacks full NER/coreference; `_HOMOGLYPH_MAP` maps Cyrillic `\u0443 → y` (missing `"mуst"`).
5. **Dataset scope & ethics:** English-only, templated adversarial suite (not human red-teaming), and no automated punitive blocking without human review for `REVIEW` items.
