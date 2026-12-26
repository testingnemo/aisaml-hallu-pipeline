# Trustworthy & Robust AI Output Verification Pipeline
### AISAML Capstone — Hallucination Detection + Adversarial Robustness

A fully open-source, CPU/Colab-friendly pipeline that detects both **natural
hallucinations** (ungrounded/unsupported answers) and **adversarially induced
false answers** (prompt-injection style attacks that try to steer a model into
confidently wrong output). No paid APIs. No LLM-as-a-judge as the primary
detector — detection is done with small, local, inspectable models + explicit
heuristics + a calibrated classifier.

---

## 1. Repository Layout

```
aisaml-hallu-pipeline/
├── README.md                     # This file — overview, setup, work split
├── requirements.txt               # Pinned, 100% free/open-source deps
├── config.yaml                    # Central config: seeds, model names, paths, thresholds
├── data/
│   ├── raw/                       # Downloaded source datasets (gitignored, fetched by script)
│   │   └── .gitkeep
│   └── processed/                 # Cleaned, split, and adversarial CSV/JSON outputs
│       └── .gitkeep
├── src/
│   ├── __init__.py                # Package marker
│   ├── data_prep.py                # Deliverable 2: loading, cleaning, splitting, attack generation
│   ├── verifier.py                 # Deliverable 3: NLI + consistency + heuristics + meta-classifier
│   ├── evaluate.py                 # Deliverable 4: metrics, ASR/ADR, ablation harness
│   └── utils.py                    # Shared helpers: seeding, text normalization, I/O
├── app/
│   └── app.py                      # Deliverable 5: Gradio audit UI + Adversarial Attack Lab
├── reports/
│   ├── metrics.json                # Written by evaluate.py (clean + adversarial metrics)
│   ├── ablation_table.md           # Written by evaluate.py
│   └── REPORT_OUTLINE.md           # Deliverable 6: viva prep, threat model, limitations
├── notebooks/
│   └── colab_quickstart.md         # Copy-paste Colab cell sequence (T4/CPU safe)
└── models/
    └── meta_classifier.joblib      # Saved trained classifier (produced by verifier.py --train)
```

**One-line purpose per core file**

| File | Purpose |
|---|---|
| `src/utils.py` | Seeding, text normalization, safe batching, JSON/CSV I/O helpers shared by every module |
| `src/data_prep.py` | Pulls TruthfulQA + a RAGTruth-style grounding schema (context/answer/label), dedupes, stratified-splits, and generates the labeled adversarial suite (4 attack families, 150–300 rows) |
| `src/verifier.py` | The detection engine: NLI/grounding signal, semantic self-consistency signal, deterministic heuristic signal, and a calibrated meta-classifier that fuses all three |
| `src/evaluate.py` | Runs the trained pipeline over clean + adversarial test sets, computes Accuracy/Precision/Recall/F1/ROC-AUC, Attack Detection Rate / ASR per attack family, and an ablation table |
| `app/app.py` | Gradio app: single-item inspector with per-signal risk bars, threshold slider, batch CSV scoring tab, and a live "Adversarial Attack Lab" to hand-craft injections and watch the verifier react |
| `reports/REPORT_OUTLINE.md` | Threat model (Mermaid diagram description), limitations/domain-shift discussion, 6 AISAML viva Q&A |

---

## 2. Work Split (50/50)

### Partner A — ML / Verification Core (the "defender")
- Owns `src/verifier.py` in full: NLI/grounding cross-encoder integration, semantic
  self-consistency/dispersion scoring, heuristic feature engineering, meta-classifier
  training + calibration + threshold tuning.
- Owns the **model-selection and ablation** parts of `src/evaluate.py` (clean-split
  Accuracy/Precision/Recall/F1/ROC-AUC, NLI-only vs +Consistency vs +Heuristics vs
  Full ablation table).
- Owns `models/meta_classifier.joblib` training run, hyperparameter notes, and the
  "Verification Engine" section of the report + 3 of the 6 viva questions (the
  modeling/metrics ones).
- Secondary: reviews Partner B's attack taxonomy for label correctness before
  training on it (no data leakage between the attacks used for training vs. the
  held-out adversarial *test* subset).

### Partner B — Adversarial Red-Team, Data & App (the "attacker + product")
- Owns `src/data_prep.py` in full: dataset loading/normalization, deduplication,
  stratified splitting, and hand-crafting the 150–300 row labeled adversarial suite
  across all 4 attack families (false premise, context poisoning, entity/number
  swap, authority/urgency injection).
- Owns the **Adversarial Detection Rate / Attack Success Rate by family** part of
  `src/evaluate.py` and all adversarial-robustness plots/tables.
- Owns `app/app.py` in full (Gradio UI, batch CSV scoring, Attack Lab tab).
- Owns the "Threat Model" Mermaid diagram, the limitations/domain-shift write-up,
  and 3 of the 6 viva questions (the adversarial/threat-model ones).

Both partners jointly review `config.yaml`, agree on the train/val/test split
boundary **before** either of them touches it (to avoid leakage), and jointly
run the final end-to-end Colab pass before submission.

---

## 3. Setup

### Local
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# CPU-only machines: install CPU torch first to avoid ~2.5 GB of CUDA wheels
pip install "torch==2.4.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/data_prep.py --out_dir data/processed
python src/verifier.py --train --data_dir data/processed --model_out models/meta_classifier.joblib
python src/evaluate.py --data_dir data/processed --model_path models/meta_classifier.joblib --report_dir reports
python app/app.py
```
Outputs: `data/processed/*.csv` (5,849 rows incl. 220 held-out adversarial),
`models/meta_classifier.joblib`, `reports/metrics.json`, `reports/ablation_table.md`,
and the Gradio UI at `http://localhost:7860`. The two Hugging Face models are
downloaded once on first train/run and cached afterward; full training plus
evaluation takes ~20 minutes on CPU.

### Google Colab (free T4/CPU)
See `notebooks/colab_quickstart.md` — it's the exact same four commands,
preceded by a `!pip install -r requirements.txt -q` and a Drive/zip upload
step, with batch sizes already tuned for the free tier.

---

## 4. Design Principles (why it satisfies the "no LLM-as-judge" constraint)

The **primary** detector is a fusion of three deterministic/local signals feeding
a small, fully-inspectable `LogisticRegression`/`HistGradientBoostingClassifier`:

1. **Grounding/NLI signal** — a small open cross-encoder trained for
   entailment/contradiction (e.g. DeBERTa-v3 MNLI-FEVER-ANLI or Vectara HHEM)
   checks whether the answer is entailed by, neutral to, or contradicted by the
   provided context. This is a classifier, not a generative judge.
2. **Semantic self-consistency signal** — if multiple sampled generations are
   available, we embed them with `all-MiniLM-L6-v2` and measure pairwise cosine
   dispersion (high disagreement ⇒ higher hallucination risk). Falls back to a
   context-answer similarity proxy when only one generation is given.
3. **Deterministic heuristic signal** — rule-based checks: negation flips between
   context and answer, numeric/entity mismatches, missing-context flags, and
   known injection/authority trigger phrases.

An LLM is never asked "is this hallucinated?" — it only ever appears, optionally,
as the *subject being evaluated* (the system being red-teamed), never as the judge.
