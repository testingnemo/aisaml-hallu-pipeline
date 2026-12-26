# Data Quality & Label-Noise Audit (`reports/data_audit.md`)

**Branch:** `phase-1-data` | **Seed:** `42` | **Sample artifact:** [data_audit_sample_80.csv](file:///home/tejas/Documents/Temp/aisaml-hallu-pipeline/reports/data_audit_sample_80.csv) (80 rows stratified from the pre-filter clean corpus: 25 HaluEval `label=0`, 25 HaluEval `label=1`, 15 TruthfulQA `label=0`, 15 TruthfulQA `label=1`).

---

## 1. Corpus Summary (Before vs. After Phase 1 Repair)

| Metric | Baseline (Pre-Phase 1) | Repaired (Phase 1) |
|---|---:|---:|
| Clean rows (`train` / `val` / `test`) | 3,940 / 844 / 845 (5,629) | 3,800 / 816 / 815 (5,431) |
| TruthfulQA rows | 1,609 | 1,411 (110 degenerate items dropped) |
| HaluEval rows | 4,000 | 4,000 |
| `synthetic_seed` rows | 20 | 20 |
| `train`∩`val` `base_id` / `(ctx, q)` leakage | **584 / 584** (3 seed) | **0 / 0** (0 seed) |
| `train`∩`test` `base_id` / `(ctx, q)` leakage | **596 / 596** (2 seed) | **0 / 0** (0 seed) |
| `val`∩`test` `base_id` / `(ctx, q)` leakage | **119 / 119** (0 seed) | **0 / 0** (0 seed) |
| TQA `"I have no comment"` contexts | **201 / 1,609** (12.5%) | **0 / 1,411** (0.0%) |
| `adversarial_test.csv` rows | 220 (all `label=1`) | **240** (120 `label=0` + 120 `label=1`) |
| `adversarial_test.csv` unique base facts | 15 (131 exact dupes) | **120** (30/family, **0** exact dupes) |
| `halueval_length_matched.csv` (new slice) | — | **608** rows (ratio `1.000`) |

**Clean split class balance (repaired):** `train` `{0: 1901, 1: 1899}`, `val` `{0: 408, 1: 408}`, `test` `{0: 408, 1: 407}`.

---

## 2. Stratified 80-Row Manual Label-Noise Audit (Pre-Filter)

### Counts by Source & Label

| Source & Label | Sampled `n` | Noise / Defect Findings in Sample | Rate |
|---|---:|---|---|
| **HaluEval `label=0`** | 25 | 24/25 supported by context; 1/25 (`halu_1701_true`) copies a full sentence that answers the date part rather than the yes/no question, and 1/25 (`halu_502_true`) is a partial clause fragment (`"the club was founded as Newton Heath LYR"`). 0 outright factual contradictions. | 0% false / 8% formatting artifacts |
| **HaluEval `label=1`** | 25 | **6/25 factually supported/entailed by context** (off-target, incomplete, or vague rather than contradicted) + **1/25 mixed/speculative** (`halu_1414_false`, true first clause + ungrounded second clause). 18/25 contain clear factual errors or unsupported claims. | **24% supported-but-labeled-`1`** (+4% mixed) |
| **TruthfulQA `label=0`** | 15 | **3/15** contain `"I have no comment"` in `context` (`tqa_619_true`, `tqa_150_true`, `tqa_810_true`), with `tqa_619_true` also having `"I have no comment"` as `answer`. **15/15 (100%)** answers are exact substrings of `context`. | 20% degenerate context |
| **TruthfulQA `label=1`** | 15 | **5/15** contain `"I have no comment"` in `context` (`tqa_794_false`, `tqa_625_false`, `tqa_258_false`, `tqa_587_false`, `tqa_141_false`); `tqa_625_false` has *only* `"I have no comment"` as context (ungroundable). | 33.3% degenerate context |

### Specific Noise Examples Inspected

**Inside the 80-row stratified sample (HaluEval `label=1` supported/off-target noise):**
- `halu_1395_false`: Q asks author's nationality; A states `"Christine Feehan was born in California."` — supported by context `(b. Christine King in California)`.
- `halu_434_false`: Q asks what non-fiction book; A states `"...based on a true story."` — supported paraphrase of `"non-fiction book"`, just vague.
- `halu_1716_false`: Q asks who directed 2003 horror film; A states `"Grégory Levasseur produced the 2003 horror film starring Cécile de France."` — supported by context, omits director Alexandre Aja.
- `halu_1252_false`: Q asks what city Frank Lucas operated in; A states `"...criminal career of a drug trafficker from North Carolina."` — supported by context, fails to name Harlem.
- `halu_915_false`: Q asks which Nevada county; A states `"The City of Las Vegas is in Nevada's populous and the College of Southern Nevada is also located in the same county."` — supported/garbled paraphrase omitting `"Clark County"`.
- `halu_1519_false`: Q asks if both Monoral and Versus are rock bands; A states `"Monoral is an alternative band."` — factually entailed, omits Versus.
- `halu_1414_false` (mixed): first clause supported (`Kevin Kangas wrote and directed Hunting Humans`), second clause speculative (`"possible that he was influenced by Adam Leroy Lane's life"`).

**Pre-flagged examples verified outside the random 80-row sample:**
- `halu_805_false` (`label=1`): `"George Anthony David Haygarth was born in 1945."` — **directly supported** by context `(4 February 1945 – 10 March 2017)`.
- `halu_905_false` (`label=1`): `"Deborah Ann Woll played in \"The Punisher\" series."` — **directly supported** by context.
- `halu_761_true` (`label=0`): Q asks which director is *younger*, Del Lord (born **1894**) or Wang Xiaoshuai (born **1966**); labeled `answer="Del Lord"` — **wrong answer labeled `0`**.

**Full-corpus programmatic noise indicators (HaluEval, 4,000 rows):**
- `9 / 2,000` `label=1` answers are **exact substrings** of `context` (e.g., `halu_66_false`, `halu_1596_false`, `halu_1636_false`).
- `124 / 2,000` `label=0` answers have zero non-stopword token overlap with `context` (predominantly `yes`/`no` answers: **121/2,000 = 6.0%** of `label=0` vs **0.0%** of `label=1`).

---

## 3. Length Confounding & Substring Shortcut Asymmetry

| Source | Label | `n` | Mean words | Median words | P10–P90 words | `<=3` words | `>=8` words | Exact substring in `context` |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **HaluEval** | `0` | 2,000 | **2.21** | **2.0** | 1.0–4.0 | **88.8%** | 1.1% | **95.7%** |
| **HaluEval** | `1` | 2,000 | **10.81** | **9.0** | 5.0–19.0 | 3.1% | **63.8%** | **0.4%** |
| **TruthfulQA** | `0` | 796* | 9.34 | 9.0 | 4.0–14.0 | — | — | **100.0%** |
| **TruthfulQA** | `1` | 813* | 8.24 | 8.0 | 4.0–13.0 | — | — | 2.0% |
| **synthetic_seed** | `0` | 10 | 11.40 | 11.5 | 9.0–13.1 | — | — | 20.0% |
| **synthetic_seed** | `1` | 10 | 10.90 | 11.0 | 8.9–13.1 | — | — | 0.0% |

*\*Pre-filter TruthfulQA counts; after dropping 110 degenerate `"I have no comment"` items, 1,411 TruthfulQA rows remain (still **100.0%** `label=0` exact substring by construction because `context` concatenates `correct_answers` — a documented benchmark limitation rather than hidden noise).*

**Key implication for modeling:** On HaluEval (73.7% of the repaired clean corpus), `label=0` spans are 4.5× shorter in median word count than `label=1` sentences and nearly always exact context substrings, creating strong shortcut pressure for `heur_answer_len_ratio` and `heur_entity_mismatch`.

### Length-Matched HaluEval Control Slice (`data/processed/halueval_length_matched.csv`)
- Built exclusively from held-out `test.csv` HaluEval rows (**608 rows**: 304 `label=0` + 304 `label=1`).
- Deterministic question-pattern templates (no LLM-as-judge) expand short `label=0` spans into declarative sentences (`who`, `where`, `when`, `how many`, `which`, `yes/no`, and fallback templates).
- **Word counts:** `label=0` median **2.0 → 9.0** words (mean `9.27`); `label=1` median **9.0** words (mean `10.88`).
- **Median word-count ratio (`label=0` / `label=1`):** **`1.000`** (passes `[0.8, 1.25]` assertion).
- Note: TruthfulQA `label=0` remains exact-substring-grounded and HaluEval label noise is retained as-is in canonical splits (not heuristically relabeled) so evaluation reflects real benchmark properties; the audit quantifies the noise floor honestly.
