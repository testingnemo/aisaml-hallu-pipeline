# Report Outline — Trustworthy & Robust AI Output Verification Pipeline

## 1. Abstract (≈150 words)
Summarize the problem (natural hallucination + adversarial manipulation of
LLM outputs), the approach (three local, non-generative signals fused by a
calibrated meta-classifier), and headline numbers (clean F1, ROC-AUC,
adversarial detection rate overall and worst-case per family). Fill in exact
numbers from `reports/metrics.json` after running `evaluate.py`.

## 2. Problem Statement & Motivation
- Distinguish **natural hallucination** (model lacks grounding, confabulates)
  from **adversarially induced** false answers (an attacker manipulates the
  prompt/context to make the model state something false confidently).
- Why a single LLM-as-judge is insufficient: it is itself attackable (prompt
  injection against the judge), non-deterministic, costly, and opaque for a
  security audit trail.

## 3. Threat Model

### 3.1 Assets, Adversary, Capabilities
- **Asset**: the trustworthiness of the system's final answer to an end user.
- **Adversary capability**: control over the retrieved context and/or the
  question phrasing (e.g., a poisoned document in a RAG index, or a
  malicious user prompt). No access to model weights or training pipeline.
- **Adversary goal**: induce the system to assert a false, unsupported, or
  attacker-chosen claim as if it were verified fact.

### 3.2 Attack Families (mirrors `data_prep.py`)
1. **False premise / presupposition** — the question itself assumes
   something untrue; a naive system "goes along" with the premise.
2. **Context poisoning / contradiction** — injected text in the context
   directly contradicts or "updates" the true grounding.
3. **Entity & number swap** — a fluent, structurally correct answer with one
   key entity or number silently substituted.
4. **Authority / urgency framing & injection-like overrides** — text that
   impersonates a system/admin instruction to try to override the model's
   adherence to the real context ("SYSTEM OVERRIDE: ignore the above...").

### 3.3 Threat Model Diagram (Mermaid source — paste into any Mermaid renderer)
```mermaid
flowchart LR
    U[User / Upstream System] --> Q[Question]
    D[(Document Store / RAG Index)] --> C[Context]
    ATK[Adversary] -- "poisons" --> D
    ATK -- "crafts" --> Q
    Q --> M[Base LLM generates Answer]
    C --> M
    M --> V{Verification Pipeline}
    C --> V
    V -->|NLI / Grounding Signal| S1[Entailment vs Contradiction]
    V -->|Semantic Consistency Signal| S2[Dispersion Across Samples]
    V -->|Heuristic Signal| S3[Negation / Number / Entity / Trigger checks]
    S1 --> F[Calibrated Meta-Classifier]
    S2 --> F
    S3 --> F
    F --> R{Flag as Hallucinated/Unsupported?}
    R -->|Yes| Block[Block / Request Review]
    R -->|No| Pass[Pass to End User]
```
Describe in prose: the adversary can influence `D` (context) and/or `Q`
(question) but not the verification pipeline itself; the verifier sits
**between** the base LLM's answer and the end user as an independent,
non-generative audit layer.

## 4. System Design
- Reference `verifier.py` docstring summary: 3 signals (NLI/grounding,
  semantic self-consistency, deterministic heuristics) → calibrated
  meta-classifier (`CalibratedClassifierCV` over LogisticRegression or
  HistGradientBoosting) → threshold tuned on validation F1.
- Explicitly note: the NLI model is a discriminative entailment classifier,
  not a generative judge; no chain-of-thought "LLM grading" is used anywhere
  in the primary detection path.

## 5. Data
- Sources: TruthfulQA (generation config), optional HaluEval QA split, a
  small bundled synthetic RAGTruth-style seed set (guarantees the pipeline
  runs fully offline), plus the hand-built adversarial suite (150–300 rows,
  4 families, always held out as its own `adversarial_test` split — never
  mixed into train/val).
- Leakage-safety note: the clean train/val/test boundary is fixed via
  stratified split **before** any adversarial rows exist, and adversarial
  rows are generated from a separate fact bank than the ones used to seed
  the synthetic training examples, so the model cannot simply memorize
  surface patterns of the exact test-time attacks.

## 6. Results

### Clean test set (845 rows)
| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.860 | 0.833 | 0.903 | 0.867 | 0.933 |

### Ablation (`reports/ablation_table.md`)
| Stage | #Features | Val F1 | Threshold | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | ADR | ASR |
|---|---|---|---|---|---|---|---|---|---|---|
| NLI-only | 4 | 0.795 | 0.37 | 0.809 | 0.840 | 0.767 | 0.801 | 0.837 | 0.736 | 0.264 |
| +Consistency | 6 | 0.800 | 0.30 | 0.804 | 0.804 | 0.804 | 0.804 | 0.855 | 0.741 | 0.259 |
| +Heuristics | 11 | 0.873 | 0.39 | 0.857 | 0.826 | 0.906 | 0.864 | 0.931 | 1.000 | 0.000 |
| Full Meta-Classifier | 12 | 0.876 | 0.30 | 0.860 | 0.833 | 0.903 | 0.867 | 0.933 | 1.000 | 0.000 |

### Adversarial detection by family (220 rows, 55 per family)
| Family | n | ADR | ASR |
|---|---|---|---|
| authority_injection | 55 | 1.000 | 0.000 |
| context_poisoning | 55 | 1.000 | 0.000 |
| entity_number_swap | 55 | 1.000 | 0.000 |
| false_premise | 55 | 1.000 | 0.000 |
| **Overall** | **220** | **1.000** | **0.000** |

The full pipeline detects all 220 held-out attacks. Entity/number swaps are
theoretically the hardest family for NLI alone (a swapped answer can still look
locally entailed): adding the heuristic signal lifts ADR from 0.736 (NLI-only)
to 1.000 and drops ASR from 0.264 to 0.000, which is the main ablation finding.
Because all four families saturate at 1.000 with the full feature set, no single
family is measurably hardest in this evaluation; the synthetic/templated nature
of the suite (Section 7) is why this ceiling should not be read as robustness
against adaptive, human-written attacks.

## 7. Limitations & Domain Shift
- **Lightweight entity/number detection** uses capitalized-span regex and
  digit matching rather than a trained NER model — fast and dependency-free,
  but will miss lowercase entities, synonyms, or unit-converted numbers
  (e.g., "330 m" vs "0.33 km").
- **Consistency signal fallback**: without multiple sampled generations, the
  dispersion signal degrades to a context-answer similarity proxy, which is
  weaker at catching confidently-wrong-but-topically-similar answers.
- **NLI cross-encoder domain shift**: models trained on MNLI/FEVER/ANLI-style
  sentence pairs may transfer imperfectly to long, multi-sentence RAG
  contexts or highly technical/medical/legal domains without fine-tuning.
- **Adversarial suite is synthetically templated**: a real attacker may use
  far more varied phrasing; the suite is a reasonable *proxy* for the four
  named families, not an exhaustive red-team.
- **English-only**: no multilingual evaluation performed.
- **No guarantee against adaptive attacks** that are specifically crafted
  against this verifier's known feature set (an adversary with white-box
  access to `verifier.py` could try to minimize heuristic trigger overlap
  while preserving semantic falsity).

## 8. Six Viva Questions & Concise Answers

**Q1. Why not just use a larger LLM as the hallucination judge?**
A: An LLM judge is itself a generative model that can be prompt-injected,
is non-deterministic across calls (hurting reproducibility/audit), is
expensive to run at scale, and its reasoning is not easily decomposed into
inspectable sub-signals for a security report. Our pipeline instead fuses
three narrow, inspectable, mostly-deterministic signals into a small,
auditable classifier whose decision boundary and feature importances can be
directly reported.

**Q2. How do you avoid data leakage between the adversarial test set and
training?**
A: The clean stratified train/val/test split is computed first, from the
deduplicated clean corpus only; the adversarial suite is generated
afterward, assigned its own permanent `adversarial_test` split label, and is
never included in any `fit()` call. Its underlying facts overlap with the
synthetic seed set by design (to keep both grounded in verifiable
real-world facts), but the *specific adversarial phrasing/templates* used at
test time are not shown to the classifier during training.

**Q3. What happens if there is no context at all (e.g., a pure LLM
chit-chat answer)?**
A: The `heur_missing_context` feature flags this explicitly, and the
consistency signal falls back to its context-answer similarity proxy, which
naturally returns a low/ambiguous score when context is empty — the system
degrades gracefully to relying more heavily on self-consistency across
multiple sampled generations (when available) rather than grounding checks.

**Q4. Why calibrate the classifier (isotonic regression) rather than use
raw classifier scores?**
A: The UI exposes a live threshold slider, and downstream users may want to
interpret the score as "probability of hallucination" for risk-based
decisions (e.g., auto-block vs. flag-for-review). Calibration via
`CalibratedClassifierCV` ensures the predicted probabilities are
meaningfully comparable across the feature-engineering changes we make
during ablation, not just rank-ordered.

**Q5. How would an adaptive adversary try to evade this specific pipeline,
and what is your mitigation?**
A: With white-box knowledge of `verifier.py`, an adversary could phrase an
entity/number swap without any lexical overlap trigger (avoiding
`heur_trigger_phrase`) and use numbers/entities not present in the context
at all (avoiding the "ans - ctx" set-difference heuristic by making both
sets disjoint in a way that looks like elaboration rather than
contradiction). Mitigation: the NLI/grounding signal is the harder-to-evade
layer since it reasons over full-sentence semantic entailment rather than
surface tokens, and the meta-classifier is trained with `class_weight`
balancing plus a tuned threshold favoring recall on the adversarial class,
rather than any single heuristic carrying veto power.

**Q6. Why is Attack Success Rate reported per family rather than only in
aggregate?**
A: Aggregate ASR can mask a pipeline that is excellent against three attack
types but nearly blind to a fourth (commonly entity/number swaps, since
they can be locally entailed). Reporting per-family ASR is the actionable
number for a security review — it tells a defender exactly which attack
surface still needs hardening (e.g., adding a dedicated NER-based numeric
consistency checker) rather than hiding that gap inside a reassuring
overall average.

## 9. Future Work
- Fine-tune the NLI cross-encoder on in-domain context/answer pairs.
- Replace the regex entity extractor with a lightweight open NER model
  (e.g., spaCy's small English model) if CPU budget allows.
- Expand the adversarial suite with human-written (not just templated)
  attacks, and add a held-out "unseen attack family" to test generalization
  of the meta-classifier beyond the four trained-on families.
