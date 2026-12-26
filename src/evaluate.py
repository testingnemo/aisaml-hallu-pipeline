"""
evaluate.py
Deliverable 4: Evaluation & Robustness Harness.

Computes:
  1. Clean held-out metrics: Accuracy, Precision, Recall, F1, ROC-AUC.
  2. Adversarial Detection Rate (ADR) = Recall on the adversarial suite, and
     Attack Success Rate (ASR = 1 - ADR), broken down per attack family.
  3. An ablation table comparing NLI-only vs +Consistency vs +Heuristics vs
     the Full Meta-Classifier, each trained fresh on the same train/val split
     so the comparison is fair (no signal "sees" features it isn't allowed).

Outputs reports/metrics.json and reports/ablation_table.md.
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils import load_config, save_json, set_global_seed
from verifier import FEATURE_NAMES, MetaVerifier, VerifierConfig

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Named feature groups for the ablation study. Each subsequent stage ADDS
# features on top of the previous one, ending at the full feature set.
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
        "heur_missing_context", "heur_trigger_phrase",
    ],
    "Full Meta-Classifier": FEATURE_NAMES,
}


def compute_clean_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Standard binary classification metrics on the clean held-out test set.

    Args:
        y_true: Ground-truth labels (0/1).
        y_pred: Binary predictions at the tuned threshold.
        y_prob: Predicted probabilities (for ROC-AUC).

    Returns:
        Dict of metric_name -> value.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # ROC-AUC is undefined with a single class present; guard for small/edge test sets.
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def compute_adversarial_metrics(
    adv_df: pd.DataFrame, y_pred: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """Compute Adversarial Detection Rate (= recall, since every adversarial
    row is label=1) and Attack Success Rate (= 1 - ADR), overall and broken
    down by attack family.

    Args:
        adv_df: The adversarial suite DataFrame (must include 'attack_family'
            and 'label', the latter always 1 by construction).
        y_pred: Binary predictions on this same DataFrame, same row order.

    Returns:
        Dict: {"overall": {...}, "by_family": {family: {...}, ...}}
    """
    adv_df = adv_df.reset_index(drop=True)
    overall_detected = int(np.sum(y_pred == 1))
    overall_total = len(adv_df)
    overall_adr = overall_detected / overall_total if overall_total else float("nan")

    by_family = {}
    for family in sorted(adv_df["attack_family"].dropna().unique()):
        mask = (adv_df["attack_family"] == family).values
        total = int(mask.sum())
        detected = int(np.sum(y_pred[mask] == 1))
        adr = detected / total if total else float("nan")
        by_family[family] = {
            "n": total,
            "detected": detected,
            "adversarial_detection_rate": adr,
            "attack_success_rate": 1.0 - adr,
        }

    return {
        "overall": {
            "n": overall_total,
            "detected": overall_detected,
            "adversarial_detection_rate": overall_adr,
            "attack_success_rate": 1.0 - overall_adr,
        },
        "by_family": by_family,
    }


def run_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    adv_df: pd.DataFrame,
    base_cfg: VerifierConfig,
) -> pd.DataFrame:
    """Train one MetaVerifier per feature group and report clean + adversarial
    metrics for each, so the marginal contribution of each signal is visible.

    Args:
        train_df, val_df, test_df: Clean splits.
        adv_df: Adversarial suite.
        base_cfg: VerifierConfig shared across all ablation runs (same model
            names/batch sizes; only the feature subset changes).

    Returns:
        DataFrame, one row per ablation stage, with clean + adversarial metrics.
    """
    rows = []
    # Reuse a single FeatureBuilder's heavy models across stages by building
    # one verifier and refitting the lightweight scaler/classifier per stage,
    # instead of re-downloading/re-instantiating the NLI/embedding models.
    shared_verifier = MetaVerifier(base_cfg)
    # Compute the heavy NLI/embedding features once for all splits; only the
    # lightweight scaler + classifier are refit per ablation stage.
    train_feats = shared_verifier.feature_builder.build(train_df["context"], train_df["answer"])
    val_feats = shared_verifier.feature_builder.build(val_df["context"], val_df["answer"])
    test_feats = shared_verifier.feature_builder.build(test_df["context"], test_df["answer"])
    adv_feats = shared_verifier.feature_builder.build(adv_df["context"], adv_df["answer"])

    for stage_name, feature_subset in FEATURE_GROUPS.items():
        logger.info("Running ablation stage: %s (%d features)", stage_name, len(feature_subset))
        stage_verifier = MetaVerifier(base_cfg)
        # Share the already-instantiated (and lazily-loaded) signal models to
        # avoid redundant model loads across ablation stages.
        stage_verifier.feature_builder = shared_verifier.feature_builder
        fit_metrics = stage_verifier.fit(
            train_df,
            val_df,
            feature_subset=feature_subset,
            train_features=train_feats,
            val_features=val_feats,
        )

        preds, probs, _ = stage_verifier.predict(
            test_df["context"], test_df["answer"], features=test_feats
        )
        clean_metrics = compute_clean_metrics(test_df["label"].values, preds, probs)

        adv_preds, adv_probs, _ = stage_verifier.predict(
            adv_df["context"], adv_df["answer"], features=adv_feats
        )
        adv_metrics = compute_adversarial_metrics(adv_df, adv_preds)

        rows.append(
            {
                "stage": stage_name,
                "n_features": len(feature_subset),
                "val_f1": fit_metrics["val_f1"],
                "threshold": fit_metrics["threshold"],
                "test_accuracy": clean_metrics["accuracy"],
                "test_precision": clean_metrics["precision"],
                "test_recall": clean_metrics["recall"],
                "test_f1": clean_metrics["f1"],
                "test_roc_auc": clean_metrics["roc_auc"],
                "adversarial_detection_rate": adv_metrics["overall"]["adversarial_detection_rate"],
                "attack_success_rate": adv_metrics["overall"]["attack_success_rate"],
            }
        )
    return pd.DataFrame(rows)


def ablation_to_markdown(df: pd.DataFrame) -> str:
    """Render the ablation DataFrame as a Markdown table for the report."""
    header = (
        "| Stage | #Features | Val F1 | Threshold | Test Acc | Test Prec | "
        "Test Recall | Test F1 | Test ROC-AUC | ADR | ASR |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for _, r in df.iterrows():
        lines.append(
            f"| {r['stage']} | {r['n_features']} | {r['val_f1']:.3f} | {r['threshold']:.2f} | "
            f"{r['test_accuracy']:.3f} | {r['test_precision']:.3f} | {r['test_recall']:.3f} | "
            f"{r['test_f1']:.3f} | {r['test_roc_auc']:.3f} | "
            f"{r['adversarial_detection_rate']:.3f} | {r['attack_success_rate']:.3f} |"
        )
    return header + "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point: runs full evaluation + ablation and writes reports."""
    parser = argparse.ArgumentParser(description="Evaluate the verifier and run the ablation study.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--model_path", type=str, default="models/meta_classifier.joblib")
    parser.add_argument("--report_dir", type=str, default="reports")
    parser.add_argument("--skip_ablation", action="store_true", help="Skip the 4-stage ablation (faster).")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    set_global_seed(cfg_dict["seed"])

    train_df = pd.read_csv(f"{args.data_dir}/train.csv")
    val_df = pd.read_csv(f"{args.data_dir}/val.csv")
    test_df = pd.read_csv(f"{args.data_dir}/test.csv")
    adv_df = pd.read_csv(f"{args.data_dir}/adversarial_test.csv")

    verifier = MetaVerifier.load(args.model_path)
    preds, probs, _ = verifier.predict(test_df["context"], test_df["answer"])
    clean_metrics = compute_clean_metrics(test_df["label"].values, preds, probs)

    adv_preds, adv_probs, _ = verifier.predict(adv_df["context"], adv_df["answer"])
    adv_metrics = compute_adversarial_metrics(adv_df, adv_preds)

    report = {
        "clean_test_metrics": clean_metrics,
        "adversarial_metrics": adv_metrics,
        "threshold_used": verifier.threshold,
    }

    if not args.skip_ablation:
        vcfg = VerifierConfig(
            nli_model=cfg_dict["models"]["nli_model"],
            embed_model=cfg_dict["models"]["embed_model"],
            max_seq_len=cfg_dict["verifier"]["max_seq_len"],
            nli_batch_size=cfg_dict["verifier"]["nli_batch_size"],
            embed_batch_size=cfg_dict["verifier"]["embed_batch_size"],
            classifier=cfg_dict["verifier"]["classifier"],
            default_threshold=cfg_dict["verifier"]["default_threshold"],
        )
        ablation_df = run_ablation(train_df, val_df, test_df, adv_df, vcfg)
        report["ablation"] = ablation_df.to_dict(orient="records")
        md = ablation_to_markdown(ablation_df)
        with open(f"{args.report_dir}/ablation_table.md", "w", encoding="utf-8") as f:
            f.write("# Ablation Study\n\n" + md)
        logger.info("Wrote ablation table to %s/ablation_table.md", args.report_dir)

    save_json(report, f"{args.report_dir}/metrics.json")
    logger.info("Wrote metrics to %s/metrics.json", args.report_dir)
    logger.info("Clean metrics: %s", clean_metrics)
    logger.info("Adversarial overall: %s", adv_metrics["overall"])
    for family, m in adv_metrics["by_family"].items():
        logger.info(
            "  %-22s ADR=%.3f ASR=%.3f (n=%d)",
            family, m["adversarial_detection_rate"], m["attack_success_rate"], m["n"],
        )


if __name__ == "__main__":
    main()
