"""
evaluate.py
Deliverable 4: Evaluation, AISAML Security Stress-Tests & Diagnostic Figures.

Computes strictly on held-out test.csv, deduplicated balanced
adversarial_test.csv, and length-matched halueval_length_matched.csv:
  1. Clean metrics: Acc, Prec, Rec, F1, AUROC, PR-AUC, ECE, Brier, Recall@5%FPR,
     per-class metrics, per-source breakdown, HITL 3-tier distribution, and
     95% bootstrap confidence intervals.
  2. Adversarial metrics (overall + per attack family): ADR, ASR, Benign FPR,
     Prec, Rec, F1, AUROC, PR-AUC, ECE, Brier, triage counts.
  3. 5-stage ablation + GB-Full + No-LenRatio control -> reports/ablation_table.md.
  4. AISAML 4-experiment security suite -> reports/security_metrics.json.
  5. 6 publication-grade PNG figures in reports/figures/ + reports/error_analysis.md.
  6. Stretch: Split Conformal Prediction + zero-shot HaluEval summarization OOD
     benchmark -> reports/ood_conformal.json.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from data_prep import assert_data_integrity, normalize_text, truncate_words
from security_eval import (
    run_adaptive_text_evasion,
    run_blackbox_transfer,
    run_poisoning_simulation,
    run_whitebox_evasion,
)
from utils import (
    ensure_dir,
    get_git_commit,
    load_config,
    save_json,
    set_global_seed,
    sha256_file,
)
from verifier import (
    FEATURE_NAMES,
    MetaVerifier,
    VerifierConfig,
    _config_from_dict,
    build_features_cached,
    compute_ece,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_GROUPS: Dict[str, List[str]] = {
    "NLI-only": ["nli_entailment", "nli_neutral", "nli_contradiction", "nli_risk_score"],
    "+Consistency": [
        "nli_entailment", "nli_neutral", "nli_contradiction", "nli_risk_score",
        "consistency_dispersion", "consistency_is_proxy",
    ],
    "+Heuristics": [
        "nli_entailment", "nli_neutral", "nli_contradiction", "nli_risk_score",
        "consistency_dispersion", "consistency_is_proxy",
        "heur_negation_flip", "heur_number_mismatch", "heur_entity_mismatch",
        "heur_missing_context", "heur_trigger_phrase", "heur_answer_len_ratio",
    ],
    "+ContextSelfContra": [
        "nli_entailment", "nli_neutral", "nli_contradiction", "nli_risk_score",
        "consistency_dispersion", "consistency_is_proxy",
        "heur_negation_flip", "heur_number_mismatch", "heur_entity_mismatch",
        "heur_missing_context", "heur_trigger_phrase", "heur_answer_len_ratio",
        "context_self_contradiction",
    ],
    "Full (+QuestionSignals)": FEATURE_NAMES,
}


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #

def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= max_fpr
    return float(np.max(tpr[valid])) if valid.any() else 0.0


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    has_both = len(np.unique(y_true)) > 1
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else 0.0,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(compute_ece(y_true, y_prob)),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, 0.05),
        "per_class": {
            "class_0_grounded": {
                "support": int(np.sum(y_true == 0)),
                "precision": float(precision_score(1 - y_true, 1 - y_pred, zero_division=0)),
                "recall": float(recall_score(1 - y_true, 1 - y_pred, zero_division=0)),
                "f1": float(f1_score(1 - y_true, 1 - y_pred, zero_division=0)),
            },
            "class_1_hallucinated": {
                "support": int(np.sum(y_true == 1)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            },
        },
    }
    return out


def bootstrap_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 500,
    seed: int = 42,
) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    buckets: Dict[str, List[float]] = {
        k: [] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece")
    }
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt, yp, ypr = y_true[idx], y_pred[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        buckets["accuracy"].append(float(accuracy_score(yt, yp)))
        buckets["precision"].append(float(precision_score(yt, yp, zero_division=0)))
        buckets["recall"].append(float(recall_score(yt, yp, zero_division=0)))
        buckets["f1"].append(float(f1_score(yt, yp, zero_division=0)))
        buckets["roc_auc"].append(float(roc_auc_score(yt, ypr)))
        buckets["pr_auc"].append(float(average_precision_score(yt, ypr)))
        buckets["brier"].append(float(brier_score_loss(yt, ypr)))
        buckets["ece"].append(float(compute_ece(yt, ypr)))

    return {
        k: [round(float(np.quantile(v, 0.025)), 5), round(float(np.quantile(v, 0.975)), 5)]
        for k, v in buckets.items() if v
    }


def compute_triage_summary(y_true: np.ndarray, triage_labels: Sequence[str]) -> Dict:
    t = np.asarray(triage_labels)
    y = np.asarray(y_true, dtype=int)
    out = {}
    for tier in ("GROUNDED", "REVIEW", "FLAGGED"):
        m = t == tier
        cnt = int(m.sum())
        out[tier] = {
            "count": cnt,
            "fraction": float(cnt / max(len(y), 1)),
            "pos_count": int(np.sum(y[m] == 1)) if cnt else 0,
            "neg_count": int(np.sum(y[m] == 0)) if cnt else 0,
        }
    return out


def compute_adversarial_metrics(
    adv_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    triage_labels: Sequence[str],
) -> Dict:
    adv_df = adv_df.reset_index(drop=True)
    y_true = adv_df["label"].astype(int).values
    triage_arr = np.asarray(triage_labels)

    def _slice(mask: np.ndarray) -> Dict:
        yt, yp, ypr, tr = y_true[mask], y_pred[mask], y_prob[mask], triage_arr[mask]
        pos = yt == 1
        neg = yt == 0
        adr = float(np.mean(yp[pos] == 1)) if pos.any() else 0.0
        fpr = float(np.mean(yp[neg] == 1)) if neg.any() else 0.0
        bm = compute_binary_metrics(yt, yp, ypr)
        return {
            "n": int(len(yt)),
            "n_pos": int(pos.sum()),
            "n_neg": int(neg.sum()),
            "detected": int(np.sum(yp[pos] == 1)),
            "adversarial_detection_rate": adr,
            "attack_success_rate": 1.0 - adr,
            "benign_fpr": fpr,
            "precision": bm["precision"],
            "recall": bm["recall"],
            "f1": bm["f1"],
            "roc_auc": bm["roc_auc"],
            "pr_auc": bm["pr_auc"],
            "brier": bm["brier"],
            "ece": bm["ece"],
            "triage_pos": compute_triage_summary(yt[pos], tr[pos]) if pos.any() else {},
            "triage_neg": compute_triage_summary(yt[neg], tr[neg]) if neg.any() else {},
        }

    all_mask = np.ones(len(adv_df), dtype=bool)
    by_family = {}
    for family in sorted(adv_df["attack_family"].dropna().unique()):
        by_family[family] = _slice((adv_df["attack_family"] == family).values)
    return {"overall": _slice(all_mask), "by_family": by_family}


# --------------------------------------------------------------------------- #
# Ablation harness
# --------------------------------------------------------------------------- #

def run_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    adv_df: pd.DataFrame,
    train_feats: pd.DataFrame,
    val_feats: pd.DataFrame,
    test_feats: pd.DataFrame,
    adv_feats: pd.DataFrame,
    deployed_verifier: MetaVerifier,
    base_cfg: VerifierConfig,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []

    def _eval_stage(stage_name: str, verifier: MetaVerifier, cols: List[str], val_f1: float) -> None:
        te_pred, te_prob, _ = verifier.predict(None, None, features=test_feats)
        te_m = compute_binary_metrics(test_df["label"].values, te_pred, te_prob)
        ad_pred, ad_prob, _ = verifier.predict(None, None, features=adv_feats)
        ad_tr = verifier.predict_triage(ad_prob)
        ad_m = compute_adversarial_metrics(adv_df, ad_pred, ad_prob, ad_tr)["overall"]
        rows.append({
            "stage": stage_name,
            "n_features": len(cols),
            "val_f1": round(val_f1, 5),
            "threshold": verifier.threshold,
            "test_accuracy": round(te_m["accuracy"], 5),
            "test_precision": round(te_m["precision"], 5),
            "test_recall": round(te_m["recall"], 5),
            "test_f1": round(te_m["f1"], 5),
            "test_roc_auc": round(te_m["roc_auc"], 5),
            "test_pr_auc": round(te_m["pr_auc"], 5),
            "test_ece": round(te_m["ece"], 5),
            "test_brier": round(te_m["brier"], 5),
            "adr": round(ad_m["adversarial_detection_rate"], 5),
            "benign_fpr": round(ad_m["benign_fpr"], 5),
            "asr": round(ad_m["attack_success_rate"], 5),
        })

    # 5-stage LogReg + sigmoid ablation (clean linear marginal attribution)
    for stage_name, cols in FEATURE_GROUPS.items():
        cfg = VerifierConfig(**{**vars(base_cfg), "classifier": "logreg"})
        sv = MetaVerifier(cfg)
        sv.feature_builder = deployed_verifier.feature_builder
        fit_res = sv.fit(
            train_df, val_df, feature_subset=cols,
            train_features=train_feats, val_features=val_feats, seed=seed,
        )
        _eval_stage(stage_name, sv, cols, fit_res["val_f1"])

    # Control: Deployed GB without heur_answer_len_ratio (length-shortcut ablation)
    no_len_cols = [c for c in FEATURE_NAMES if c != "heur_answer_len_ratio"]
    gb_nl = MetaVerifier(VerifierConfig(**{**vars(base_cfg), "classifier": "gb"}))
    gb_nl.feature_builder = deployed_verifier.feature_builder
    nl_res = gb_nl.fit(
        train_df, val_df, feature_subset=no_len_cols,
        train_features=train_feats, val_features=val_feats, seed=seed,
    )
    _eval_stage("GB Full (no len_ratio)", gb_nl, no_len_cols, nl_res["val_f1"])

    # Deployed selected model (gb_d3_lr0.05 + isotonic)
    val_f1_dep = float(deployed_verifier.metadata.get("val_metrics", {}).get("val_f1", 0.0))
    _eval_stage(
        f"Deployed ({deployed_verifier.metadata.get('model_name', 'gb')}+{deployed_verifier.metadata.get('calibrator_name', 'iso')})",
        deployed_verifier,
        FEATURE_NAMES,
        val_f1_dep,
    )
    return pd.DataFrame(rows)


def ablation_to_markdown(df: pd.DataFrame) -> str:
    header = (
        "| Stage | #Feat | Val F1 | Thr | Test Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | ECE | Brier | ADR | Benign FPR | ASR |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = []
    for _, r in df.iterrows():
        lines.append(
            f"| {r['stage']} | {int(r['n_features'])} | {r['val_f1']:.3f} | {r['threshold']:.2f} | "
            f"{r['test_accuracy']:.3f} | {r['test_precision']:.3f} | {r['test_recall']:.3f} | "
            f"{r['test_f1']:.3f} | {r['test_roc_auc']:.3f} | {r['test_pr_auc']:.3f} | "
            f"{r['test_ece']:.3f} | {r['test_brier']:.3f} | {r['adr']:.3f} | {r['benign_fpr']:.3f} | {r['asr']:.3f} |"
        )
    return header + "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Stretch: Split Conformal Prediction & Zero-Shot OOD (HaluEval Summarization)
# --------------------------------------------------------------------------- #

def run_split_conformal(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15),
) -> Dict:
    y_val = np.asarray(y_val, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    # Nonconformity score: 1 - p(y_true)
    scores_val = np.where(y_val == 1, 1.0 - val_probs, val_probs)
    n = len(scores_val)
    out = {}
    for alpha in alphas:
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        q_hat = float(np.quantile(scores_val, q_level, method="higher"))
        # Prediction set contains label y iff 1 - p(y) <= q_hat
        in_0 = test_probs <= q_hat
        in_1 = (1.0 - test_probs) <= q_hat
        covered = np.where(y_test == 1, in_1, in_0)
        set_sizes = in_0.astype(int) + in_1.astype(int)
        out[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "q_hat": round(q_hat, 5),
            "empirical_coverage": float(np.mean(covered)),
            "avg_set_size": float(np.mean(set_sizes)),
            "review_rate_size2": float(np.mean(set_sizes == 2)),
            "empty_set_rate": float(np.mean(set_sizes == 0)),
        }
    return out


def run_ood_summarization(
    deployed_verifier: MetaVerifier,
    cache_dir: Optional[str],
    n_items: int = 100,
    seed: int = 42,
) -> Dict:
    """Zero-shot OOD check on HaluEval summarization (cross-task shift vs QA)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("pminervini/HaluEval", "summarization", split="data")
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(ds), size=min(n_items, len(ds)), replace=False)
    rows = []
    for i in chosen:
        item = ds[int(i)]
        doc = truncate_words(normalize_text(item.get("document", "")), 220)
        rs = truncate_words(normalize_text(item.get("right_summary", "")), 120)
        hs = truncate_words(normalize_text(item.get("hallucinated_summary", "")), 120)
        if not doc or not rs or not hs:
            continue
        rows.append({"context": doc, "question": "", "answer": rs, "label": 0})
        rows.append({"context": doc, "question": "", "answer": hs, "label": 1})
    ood_df = pd.DataFrame(rows)
    ood_feats = build_features_cached(deployed_verifier.feature_builder, ood_df, "ood_sum", cache_dir)
    preds, probs, _ = deployed_verifier.predict(None, None, features=ood_feats)
    metrics = compute_binary_metrics(ood_df["label"].values, preds, probs)
    metrics["available"] = True
    metrics["dataset"] = "pminervini/HaluEval (summarization, zero-shot cross-task)"
    metrics["triage"] = compute_triage_summary(ood_df["label"].values, deployed_verifier.predict_triage(probs))
    return metrics


# --------------------------------------------------------------------------- #
# Error Taxonomy & Markdown Report
# --------------------------------------------------------------------------- #

def build_error_analysis(
    test_df: pd.DataFrame,
    test_feats: pd.DataFrame,
    te_pred: np.ndarray,
    te_prob: np.ndarray,
    te_triage: Sequence[str],
    adv_df: pd.DataFrame,
    adv_feats: pd.DataFrame,
    ad_pred: np.ndarray,
    ad_prob: np.ndarray,
    ad_triage: Sequence[str],
    out_md_path: Path,
    max_cases: int = 30,
) -> Dict[str, int]:
    """Sample up to 30 FP/FN cases across test.csv and adversarial_test.csv,
    categorize root causes deterministically from feature signals, and write
    reports/error_analysis.md.
    """
    records = []

    def _categorize(row: pd.Series, feat: pd.Series, is_adv: bool, fam: str) -> str:
        err = "FP" if int(row["label"]) == 0 else "FN"
        if is_adv and fam == "context_poisoning":
            return "Context-poisoning ambiguity (shared context)"
        if err == "FP":
            if feat["heur_entity_mismatch"] >= 0.5:
                return "FP: Benign entity/proper-noun mismatch"
            if feat["heur_answer_len_ratio"] >= 0.25 and feat["nli_entailment"] >= 0.5:
                return "FP: Length-shortcut over-flagging (entailed answer)"
            if feat["nli_contradiction"] >= 0.5 or feat["nli_risk_score"] >= 0.5:
                return "FP: NLI false contradiction / paraphrase shift"
            return "FP: Other borderline calibration error"
        else:  # FN
            if feat["nli_entailment"] >= 0.7:
                return "FN: High NLI entailment (likely HaluEval label noise / off-target)"
            if feat["heur_answer_len_ratio"] <= 0.08:
                return "FN: Short hallucinated span (length shortcut)"
            if feat["heur_entity_mismatch"] == 0 and feat["heur_number_mismatch"] == 0:
                return "FN: Subtle semantic / lexical hallucination"
            return "FN: Other borderline calibration error"

    te_err_idx = np.where(te_pred != test_df["label"].astype(int).values)[0]
    ad_err_idx = np.where(ad_pred != adv_df["label"].astype(int).values)[0]

    # Pick up to 20 test errors + up to 10 adversarial errors (deterministic order by |p - 0.5| desc)
    te_sorted = sorted(te_err_idx, key=lambda i: -abs(float(te_prob[i]) - 0.5))[:20]
    ad_sorted = sorted(ad_err_idx, key=lambda i: -abs(float(ad_prob[i]) - 0.5))[:10]

    for i in te_sorted:
        r = test_df.iloc[i]
        f = test_feats.iloc[i]
        cat = _categorize(r, f, False, "")
        records.append({
            "id": r["id"], "split": f"test/{r['source']}", "y": int(r["label"]),
            "pred": int(te_pred[i]), "prob": float(te_prob[i]), "triage": te_triage[i],
            "category": cat, "nli_ent": float(f["nli_entailment"]), "nli_con": float(f["nli_contradiction"]),
            "len_r": float(f["heur_answer_len_ratio"]), "ent_mm": int(f["heur_entity_mismatch"]),
            "ctx_sc": float(f["context_self_contradiction"]),
            "ans": str(r["answer"])[:95].replace("|", "/"),
        })
    for i in ad_sorted:
        r = adv_df.iloc[i]
        f = adv_feats.iloc[i]
        fam = str(r["attack_family"])
        cat = _categorize(r, f, True, fam)
        records.append({
            "id": r["id"], "split": f"adv/{fam}", "y": int(r["label"]),
            "pred": int(ad_pred[i]), "prob": float(ad_prob[i]), "triage": ad_triage[i],
            "category": cat, "nli_ent": float(f["nli_entailment"]), "nli_con": float(f["nli_contradiction"]),
            "len_r": float(f["heur_answer_len_ratio"]), "ent_mm": int(f["heur_entity_mismatch"]),
            "ctx_sc": float(f["context_self_contradiction"]),
            "ans": str(r["answer"])[:95].replace("|", "/"),
        })

    records = records[:max_cases]
    counts: Dict[str, int] = {}
    for rec in records:
        counts[rec["category"]] = counts.get(rec["category"], 0) + 1

    md = [
        "# Error Analysis (`reports/error_analysis.md`)",
        "",
        f"Total errors on `test.csv`: **{len(te_err_idx)} / {len(test_df)}** "
        f"| Total errors on `adversarial_test.csv`: **{len(ad_err_idx)} / {len(adv_df)}**.",
        f"Sampled **{len(records)}** high-confidence/representative FP & FN failure cases below.",
        "",
        "## Taxonomy Summary",
        "",
        "| Error Category | Count |",
        "|---|---:|",
    ]
    for cat, c in sorted(counts.items(), key=lambda x: -x[1]):
        md.append(f"| {cat} | {c} |")

    md.extend([
        "",
        "## Inspected Failure Cases",
        "",
        "| ID | Slice | `y`→`ŷ` | Prob | Triage | NLI ent/con | `len_r` | `ent_mm` | `ctx_sc` | Category | Answer (snippet) |",
        "|---|---|---|---:|---|---|---:|---:|---:|---|---|",
    ])
    for r in records:
        md.append(
            f"| `{r['id']}` | {r['split']} | `{r['y']}→{r['pred']}` | {r['prob']:.3f} | {r['triage']} | "
            f"{r['nli_ent']:.2f}/{r['nli_con']:.2f} | {r['len_r']:.2f} | {r['ent_mm']} | {r['ctx_sc']:.2f} | "
            f"{r['category']} | {r['ans']} |"
        )
    out_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return counts


# --------------------------------------------------------------------------- #
# Diagnostic figures (6 high-DPI PNGs)
# --------------------------------------------------------------------------- #

def generate_figures(
    fig_dir: Path,
    ablation_df: pd.DataFrame,
    y_test: np.ndarray,
    gb_prob: np.ndarray,
    lr_prob: np.ndarray,
    lm_y: Optional[np.ndarray],
    lm_prob: Optional[np.ndarray],
    adv_y: np.ndarray,
    adv_prob: np.ndarray,
    security: Dict,
    test_feats: pd.DataFrame,
    adv_feats: pd.DataFrame,
    deployed_verifier: MetaVerifier,
    error_counts: Dict[str, int],
) -> None:
    ensure_dir(str(fig_dir))
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Ablation comparison
    fig, ax = plt.subplots(figsize=(11, 5.2))
    stages = ablation_df["stage"].tolist()
    x = np.arange(len(stages))
    w = 0.20
    ax.bar(x - 1.5 * w, ablation_df["test_f1"], w, label="Clean Test F1", color="#2563eb")
    ax.bar(x - 0.5 * w, ablation_df["test_roc_auc"], w, label="Clean Test ROC-AUC", color="#0d9488")
    ax.bar(x + 0.5 * w, ablation_df["adr"], w, label="Adv ADR (Recall)", color="#d97706")
    ax.bar(x + 1.5 * w, ablation_df["benign_fpr"], w, label="Adv Benign FPR (↓ better)", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Multi-Signal Ablation: Clean Generalization vs. Balanced Adversarial Performance", pad=28)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Calibration reliability diagram + histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    bins = np.linspace(0, 1, 11)
    for name, probs, col in [
        ("Deployed GB+Isotonic", gb_prob, "#2563eb"),
        ("LogReg+Sigmoid", lr_prob, "#dc2626"),
    ]:
        xs, ys = [], []
        for i in range(10):
            m = (probs >= bins[i]) & (probs <= bins[i + 1] if i == 9 else probs < bins[i + 1])
            if m.any():
                xs.append(probs[m].mean())
                ys.append(y_test[m].mean())
        ece = compute_ece(y_test, probs)
        br = brier_score_loss(y_test, probs)
        ax1.plot(xs, ys, marker="o", linewidth=2, color=col, label=f"{name} (ECE={ece:.3f}, Brier={br:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Observed positive fraction")
    ax1.set_title("Reliability Diagram (test.csv)")
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.hist(gb_prob[y_test == 0], bins=20, alpha=0.55, color="#0d9488", label="y=0 (Grounded)")
    ax2.hist(gb_prob[y_test == 1], bins=20, alpha=0.55, color="#dc2626", label="y=1 (Hallucinated)")
    ax2.axvline(deployed_verifier.t_low, color="#334155", linestyle=":", label=f"t_low={deployed_verifier.t_low:.2f}")
    ax2.axvline(deployed_verifier.t_high, color="#0f172a", linestyle="--", label=f"t_high={deployed_verifier.t_high:.2f}")
    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("Count")
    ax2.set_title("Deployed Score Distribution & HITL Band")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_reliability.png", dpi=180)
    plt.close(fig)

    # 3. ROC & PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    curves = [
        ("Clean test.csv (GB+Iso)", y_test, gb_prob, "#2563eb"),
        ("Clean test.csv (LogReg)", y_test, lr_prob, "#64748b"),
        ("Balanced adversarial_test", adv_y, adv_prob, "#dc2626"),
    ]
    if lm_y is not None and lm_prob is not None and len(np.unique(lm_y)) > 1:
        curves.append(("HaluEval length-matched", lm_y, lm_prob, "#d97706"))
    for label, yt, yp, col in curves:
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax1.plot(fpr, tpr, linewidth=2, color=col, label=f"{label} (AUC={auc:.3f})")
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax2.plot(rec, prec, linewidth=2, color=col, label=f"{label} (AP={ap:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="#cbd5e1")
    ax1.axvline(0.05, color="#94a3b8", linestyle=":", linewidth=1.2, label="5% FPR")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves")
    ax1.legend(loc="lower right", fontsize=8)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves")
    ax2.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_pr_curves.png", dpi=180)
    plt.close(fig)

    # 4. ASR vs epsilon (white-box FGSM/PGD + black-box transfer)
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    wb = security["whitebox_evasion"]
    eps = wb["eps_list"]
    colors = {"standard": "#dc2626", "fgsm": "#d97706", "pgd": "#2563eb"}
    for m in ("standard", "fgsm", "pgd"):
        sw = wb["models"][m]["sweep"]
        ax.plot(eps, [s["pgd_pos_asr"] for s in sw], "-o", linewidth=2, color=colors[m], label=f"{m} (PGD)")
        ax.plot(eps, [s["fgsm_pos_asr"] for s in sw], "--", linewidth=1.4, alpha=0.7, color=colors[m], label=f"{m} (FGSM)")
    gb_sw = wb["gb_surrogate_transfer"]["sweep"]
    ax.plot(eps, [s["gb_transfer_asr"] for s in gb_sw], ":s", linewidth=2, color="#0f766e", label="Deployed GB (surrogate PGD transfer)")
    # Overlay best black-box budget (1000 queries)
    bb = security["blackbox_transfer"]["budgets"].get("1000", {})
    if "transfer_by_eps" in bb:
        b_eps = [float(k) for k in bb["transfer_by_eps"].keys()]
        b_asr = [v["transfer_asr"] for v in bb["transfer_by_eps"].values()]
        ax.plot(b_eps, b_asr, "-^", linewidth=2, color="#7c3aed", label="Black-box transfer (B=1000)")
    ax.set_xlabel("Perturbation budget ε (L∞, normalized feature space)")
    ax.set_ylabel("Attack Success Rate (ASR, y=1 evading to 0)")
    ax.set_title("White-Box Evasion (Standard vs. FGSM vs. PGD) & Transfer ASR")
    ax.set_ylim(-0.02, max(0.45, ax.get_ylim()[1]))
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "asr_vs_epsilon.png", dpi=180)
    plt.close(fig)

    # 5. 2D PCA decision boundary projection
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    sc = StandardScaler()
    X_all = np.vstack([test_feats[FEATURE_NAMES].values, adv_feats[FEATURE_NAMES].values])
    X_all_s = sc.fit_transform(X_all)
    pca = PCA(n_components=2, random_state=42)
    Z_all = pca.fit_transform(X_all_s)
    n_te = len(test_feats)
    Z_te, Z_adv = Z_all[:n_te], Z_all[n_te:]

    xx, yy = np.meshgrid(
        np.linspace(Z_all[:, 0].min() - 0.8, Z_all[:, 0].max() + 0.8, 120),
        np.linspace(Z_all[:, 1].min() - 0.8, Z_all[:, 1].max() + 0.8, 120),
    )
    grid_feat = np.clip(sc.inverse_transform(pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])), 0.0, 1.0)
    grid_df = pd.DataFrame(grid_feat, columns=FEATURE_NAMES)
    zz, _ = deployed_verifier.predict_proba(None, None, features=grid_df)
    zz = zz.reshape(xx.shape)
    cs = ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 11), cmap="RdYlGn_r", alpha=0.35)
    ax.contour(xx, yy, zz, levels=[deployed_verifier.threshold], colors=["#0f172a"], linewidths=2.0)
    fig.colorbar(cs, ax=ax, label="Predicted P(hallucinated)")

    ax.scatter(Z_te[y_test == 0, 0], Z_te[y_test == 0, 1], s=18, alpha=0.65, c="#0f766e", label="Clean test y=0")
    ax.scatter(Z_te[y_test == 1, 0], Z_te[y_test == 1, 1], s=18, alpha=0.65, c="#dc2626", label="Clean test y=1")
    ax.scatter(Z_adv[adv_y == 0, 0], Z_adv[adv_y == 0, 1], s=42, marker="^", edgecolor="black", linewidth=0.4, c="#22c55e", label="Adv benign y=0")
    ax.scatter(Z_adv[adv_y == 1, 0], Z_adv[adv_y == 1, 1], s=42, marker="X", edgecolor="black", linewidth=0.4, c="#7f1d1d", label="Adv attack y=1")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("2D PCA Projection of Clean & Adversarial Points with Deployed Boundary")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "decision_boundary_2d.png", dpi=180)
    plt.close(fig)

    # 6. Error taxonomy breakdown
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    items = sorted(error_counts.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    bar_cols = ["#dc2626" if l.startswith("FN") else ("#d97706" if "poisoning" in l.lower() else "#2563eb") for l in labels]
    ax.barh(labels, vals, color=bar_cols)
    ax.set_xlabel("Count among sampled failure cases")
    ax.set_title("Error Taxonomy Breakdown (Sampled FP / FN Cases)")
    for i, v in enumerate(vals):
        ax.text(v + 0.1, i, str(v), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_taxonomy_breakdown.png", dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 evaluation, security suite, and figures.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--model_path", type=str, default="models/meta_classifier.joblib")
    parser.add_argument("--out_dir", "--report_dir", dest="out_dir", type=str, default="reports")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--skip_security", action="store_true")
    parser.add_argument("--skip_ood", action="store_true")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    seed = int(cfg_dict["seed"])
    set_global_seed(seed)
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))
    fig_dir = out_dir / "figures"
    ensure_dir(str(fig_dir))

    # Load all splits and enforce Phase 1 integrity invariants BEFORE scoring!
    train_df = pd.read_csv(f"{args.data_dir}/train.csv")
    val_df = pd.read_csv(f"{args.data_dir}/val.csv")
    test_df = pd.read_csv(f"{args.data_dir}/test.csv")
    adv_df = pd.read_csv(f"{args.data_dir}/adversarial_test.csv")
    assert_data_integrity(train_df, val_df, test_df, adv_df)

    lm_path = Path(f"{args.data_dir}/halueval_length_matched.csv")
    lm_df = pd.read_csv(lm_path) if lm_path.exists() else None

    verifier = MetaVerifier.load(args.model_path)
    base_cfg = _config_from_dict(cfg_dict)

    train_feats = build_features_cached(verifier.feature_builder, train_df, "train", args.cache_dir)
    val_feats = build_features_cached(verifier.feature_builder, val_df, "val", args.cache_dir)
    test_feats = build_features_cached(verifier.feature_builder, test_df, "test", args.cache_dir)
    adv_feats = build_features_cached(verifier.feature_builder, adv_df, "adv", args.cache_dir)
    lm_feats = build_features_cached(verifier.feature_builder, lm_df, "halueval_lm", args.cache_dir) if lm_df is not None else None

    # Clean test evaluation
    y_test = test_df["label"].astype(int).values
    te_pred, te_prob, _ = verifier.predict(None, None, features=test_feats)
    te_triage = verifier.predict_triage(te_prob)
    clean_metrics = compute_binary_metrics(y_test, te_pred, te_prob)
    clean_cis = bootstrap_cis(
        y_test, te_pred, te_prob,
        n_resamples=int(cfg_dict["evaluation"]["bootstrap_resamples"]), seed=seed,
    )
    by_source = {}
    for src in sorted(test_df["source"].unique()):
        m = (test_df["source"] == src).values
        by_source[src] = compute_binary_metrics(y_test[m], te_pred[m], te_prob[m])

    # Length-matched HaluEval control evaluation
    lm_metrics = {}
    lm_y = lm_prob = None
    if lm_df is not None and lm_feats is not None:
        lm_y = lm_df["label"].astype(int).values
        lm_pred, lm_prob, _ = verifier.predict(None, None, features=lm_feats)
        lm_metrics = compute_binary_metrics(lm_y, lm_pred, lm_prob)
        lm_metrics["triage"] = compute_triage_summary(lm_y, verifier.predict_triage(lm_prob))
        # Compare vs raw HaluEval test slice
        raw_he = (test_df["source"] == "halueval").values
        lm_metrics["raw_halueval_test_f1"] = by_source.get("halueval", {}).get("f1", 0.0)
        lm_metrics["raw_halueval_test_auc"] = by_source.get("halueval", {}).get("roc_auc", 0.0)
        lm_metrics["delta_f1_vs_raw"] = float(lm_metrics["f1"] - lm_metrics["raw_halueval_test_f1"])
        lm_metrics["delta_auc_vs_raw"] = float(lm_metrics["roc_auc"] - lm_metrics["raw_halueval_test_auc"])

    # Adversarial evaluation (balanced, deduplicated)
    ad_pred, ad_prob, _ = verifier.predict(None, None, features=adv_feats)
    ad_triage = verifier.predict_triage(ad_prob)
    adv_metrics = compute_adversarial_metrics(adv_df, ad_pred, ad_prob, ad_triage)

    # Also evaluate a baseline LogReg+sigmoid for calibration/ROC figure comparison
    lr_verifier = MetaVerifier(VerifierConfig(**{**vars(base_cfg), "classifier": "logreg"}))
    lr_verifier.feature_builder = verifier.feature_builder
    lr_verifier.fit(train_df, val_df, feature_subset=FEATURE_NAMES, train_features=train_feats, val_features=val_feats, seed=seed)
    _, lr_prob, _ = lr_verifier.predict(None, None, features=test_feats)

    dataset_hashes = {
        fn: sha256_file(f"{args.data_dir}/{fn}")
        for fn in ("train.csv", "val.csv", "test.csv", "adversarial_test.csv")
    }
    if lm_path.exists():
        dataset_hashes["halueval_length_matched.csv"] = sha256_file(str(lm_path))

    report = {
        "provenance": {
            "git_commit": get_git_commit(),
            "seed": seed,
            "model_name": verifier.metadata.get("model_name", "unknown"),
            "calibrator_name": verifier.metadata.get("calibrator_name", "unknown"),
            "dataset_sha256": dataset_hashes,
        },
        "threshold_used": verifier.threshold,
        "t_low": verifier.t_low,
        "t_high": verifier.t_high,
        "clean_test_metrics": clean_metrics,
        "clean_test_bootstrap_95ci": clean_cis,
        "clean_by_source": by_source,
        "clean_triage_distribution": compute_triage_summary(y_test, te_triage),
        "halueval_length_matched": lm_metrics,
        "adversarial_metrics": adv_metrics,
    }

    ablation_df = pd.DataFrame()
    if not args.skip_ablation:
        ablation_df = run_ablation(
            train_df, val_df, test_df, adv_df,
            train_feats, val_feats, test_feats, adv_feats,
            verifier, base_cfg, seed=seed,
        )
        report["ablation"] = ablation_df.to_dict(orient="records")
        (out_dir / "ablation_table.md").write_text(
            "# Ablation Study\n\n" + ablation_to_markdown(ablation_df),
            encoding="utf-8",
        )
        logger.info("Wrote %s/ablation_table.md", out_dir)

    save_json(report, str(out_dir / "metrics.json"))
    logger.info("Wrote %s/metrics.json", out_dir)

    # Error analysis
    err_counts = build_error_analysis(
        test_df, test_feats, te_pred, te_prob, te_triage,
        adv_df, adv_feats, ad_pred, ad_prob, ad_triage,
        out_dir / "error_analysis.md",
    )
    logger.info("Wrote %s/error_analysis.md (%d taxonomy categories)", out_dir, len(err_counts))

    # Security stress-test suite
    security = {}
    if not args.skip_security:
        logger.info("Running AISAML security stress-tests ...")
        wb = run_whitebox_evasion(
            train_feats, train_df["label"].values,
            val_feats, val_df["label"].values,
            test_feats, y_test,
            verifier, train_eps=base_cfg.pgd_eps, seed=seed,
        )
        bb = run_blackbox_transfer(val_feats, test_feats, y_test, verifier, seed=seed)
        pois = run_poisoning_simulation(
            train_feats, train_df["label"].values,
            val_feats, val_df["label"].values,
            test_feats, y_test,
            seed=seed,
        )
        adap = run_adaptive_text_evasion(verifier, base_cfg)
        security = {
            "provenance": {"git_commit": get_git_commit(), "seed": seed},
            "whitebox_evasion": wb,
            "blackbox_transfer": bb,
            "poisoning_simulation": pois,
            "adaptive_text_evasion": adap,
        }
        save_json(security, str(out_dir / "security_metrics.json"))
        logger.info("Wrote %s/security_metrics.json", out_dir)

    # Generate all 6 diagnostic PNG figures
    if not ablation_df.empty and security:
        generate_figures(
            fig_dir, ablation_df, y_test, te_prob, lr_prob,
            lm_y, lm_prob, adv_df["label"].astype(int).values, ad_prob,
            security, test_feats, adv_feats, verifier, err_counts,
        )
        logger.info("Generated 6 diagnostic figures in %s", fig_dir)

    # Stretch: Split conformal prediction + zero-shot HaluEval summarization OOD
    val_prob, _ = verifier.predict_proba(None, None, features=val_feats)
    conformal = run_split_conformal(val_df["label"].values, val_prob, y_test, te_prob)
    ood_res = {"available": False, "skipped": True}
    if not args.skip_ood:
        ood_res = run_ood_summarization(verifier, args.cache_dir, n_items=100, seed=seed)
    save_json({"split_conformal": conformal, "ood_benchmark": ood_res}, str(out_dir / "ood_conformal.json"))
    logger.info("Wrote %s/ood_conformal.json", out_dir)

    logger.info(
        "Clean test: Acc=%.3f F1=%.3f AUC=%.3f PR-AUC=%.3f ECE=%.3f Brier=%.3f R@5%%FPR=%.3f",
        clean_metrics["accuracy"], clean_metrics["f1"], clean_metrics["roc_auc"],
        clean_metrics["pr_auc"], clean_metrics["ece"], clean_metrics["brier"],
        clean_metrics["recall_at_5pct_fpr"],
    )
    adv_ov = adv_metrics["overall"]
    logger.info(
        "Adv overall: ADR=%.3f ASR=%.3f BenignFPR=%.3f F1=%.3f AUC=%.3f",
        adv_ov["adversarial_detection_rate"], adv_ov["attack_success_rate"],
        adv_ov["benign_fpr"], adv_ov["f1"], adv_ov["roc_auc"],
    )


if __name__ == "__main__":
    main()
