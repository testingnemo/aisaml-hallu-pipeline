"""
robust_train.py
Feature-space FGSM / PGD adversarial training and isolated leave-one-attack-
family-out (LOFO) generalization diagnostics for the multi-signal meta-classifier.

All operations run strictly on precomputed numeric feature matrices (no LLM-as-
judge, deterministic NumPy/scikit-learn math). LOFO never modifies or saves the
canonical production model artifact.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_scaled_bounds(scaler: StandardScaler, n_features: int) -> Tuple[np.ndarray, np.ndarray]:
    """Map raw [0, 1]^d feature bounds into StandardScaler-normalized space."""
    zeros = np.zeros((1, n_features), dtype=np.float64)
    ones = np.ones((1, n_features), dtype=np.float64)
    low = scaler.transform(zeros)[0]
    high = scaler.transform(ones)[0]
    return low, high


def fgsm_attack(
    w: np.ndarray,
    b: float,
    X: np.ndarray,
    y: np.ndarray,
    eps: float,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Single-step L_inf FGSM perturbation maximizing BCE loss for a linear
    logistic model, projected onto [X - eps, X + eps] intersect feature bounds.
    """
    if eps <= 0.0:
        return X.copy()
    p = _sigmoid(X @ w + b)
    grad = (p - y)[:, None] * w[None, :]
    x_adv = X + eps * np.sign(grad)
    if bounds is not None:
        x_adv = np.clip(x_adv, bounds[0][None, :], bounds[1][None, :])
    return x_adv


def pgd_attack(
    w: np.ndarray,
    b: float,
    X: np.ndarray,
    y: np.ndarray,
    eps: float,
    alpha: float = 0.04,
    steps: int = 7,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Multi-step L_inf PGD attack maximizing BCE loss around X."""
    if eps <= 0.0 or steps <= 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    x_adv = X + rng.uniform(-eps, eps, size=X.shape)
    if bounds is not None:
        x_adv = np.clip(x_adv, bounds[0][None, :], bounds[1][None, :])
    for _ in range(steps):
        p = _sigmoid(x_adv @ w + b)
        grad = (p - y)[:, None] * w[None, :]
        x_adv = x_adv + alpha * np.sign(grad)
        delta = np.clip(x_adv - X, -eps, eps)
        x_adv = X + delta
        if bounds is not None:
            x_adv = np.clip(x_adv, bounds[0][None, :], bounds[1][None, :])
    return x_adv


def extract_linear_params(clf) -> Tuple[np.ndarray, float]:
    """Extract effective (w, b) from a LogisticRegression, RobustLinearClassifier,
    or CalibratedClassifierCV wrapping LogisticRegression.
    """
    if isinstance(clf, RobustLinearClassifier):
        return clf.coef_.copy(), float(clf.intercept_)
    if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
        return np.asarray(clf.coef_[0], dtype=np.float64), float(clf.intercept_[0])
    if hasattr(clf, "calibrated_classifiers_"):
        ws, bs = [], []
        for cc in clf.calibrated_classifiers_:
            est = cc.estimator
            if hasattr(est, "coef_") and hasattr(est, "intercept_"):
                ws.append(np.asarray(est.coef_[0], dtype=np.float64))
                bs.append(float(est.intercept_[0]))
        if ws:
            return np.mean(ws, axis=0), float(np.mean(bs))
    raise ValueError(f"Cannot extract linear parameters from classifier of type {type(clf).__name__}")


class RobustLinearClassifier:
    """Deterministic L2-regularized logistic regression supporting standard,
    FGSM, and multi-step PGD saddle-point adversarial training in feature space.
    """

    def __init__(
        self,
        C: float = 1.0,
        lr: float = 0.2,
        epochs: int = 250,
        method: str = "standard",
        eps: float = 0.15,
        alpha: float = 0.04,
        steps: int = 7,
        class_weight: str = "balanced",
        seed: int = 42,
    ):
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.method = method
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.class_weight = class_weight
        self.seed = seed
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "RobustLinearClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0

        if self.class_weight == "balanced":
            pos = max(float(y.sum()), 1.0)
            neg = max(float(n - y.sum()), 1.0)
            sw = np.where(y == 1.0, n / (2.0 * pos), n / (2.0 * neg))
        else:
            sw = np.ones(n, dtype=np.float64)

        reg = 1.0 / (max(self.C, 1e-6) * n)
        # Adam state for stable deterministic convergence
        m_w = np.zeros(d, dtype=np.float64)
        v_w = np.zeros(d, dtype=np.float64)
        m_b, v_b = 0.0, 0.0
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

        for ep in range(1, self.epochs + 1):
            if self.method == "fgsm":
                X_eff = fgsm_attack(w, b, X, y, self.eps, bounds=bounds)
            elif self.method == "pgd":
                X_eff = pgd_attack(
                    w, b, X, y, self.eps, alpha=self.alpha, steps=self.steps,
                    bounds=bounds, seed=self.seed + ep,
                )
            else:
                X_eff = X

            p = _sigmoid(X_eff @ w + b)
            err = (p - y) * sw
            gw = (X_eff.T @ err) / n + reg * w
            gb = float(np.mean(err))

            m_w = beta1 * m_w + (1.0 - beta1) * gw
            v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
            m_b = beta1 * m_b + (1.0 - beta1) * gb
            v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)

            bc1 = 1.0 - beta1 ** ep
            bc2 = 1.0 - beta2 ** ep
            w -= self.lr * (m_w / bc1) / (np.sqrt(v_w / bc2) + adam_eps)
            b -= self.lr * (m_b / bc1) / (np.sqrt(v_b / bc2) + adam_eps)

        self.coef_ = w
        self.intercept_ = float(b)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None, "RobustLinearClassifier must be fit first."
        p1 = _sigmoid(np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - p1, p1])


def compare_adversarial_training(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    bounds: Tuple[np.ndarray, np.ndarray],
    eps_list: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    train_eps: float = 0.15,
    pgd_alpha: float = 0.04,
    pgd_steps: int = 7,
    seed: int = 42,
) -> Dict[str, dict]:
    """Compare standard vs. FGSM-trained vs. PGD-trained linear meta-classifiers
    strictly on (train, val) splits across clean metrics and white-box PGD evasion.
    """
    results: Dict[str, dict] = {}
    y_val_arr = np.asarray(y_val, dtype=int)
    pos_mask = y_val_arr == 1

    for method in ["standard", "fgsm", "pgd"]:
        clf = RobustLinearClassifier(
            C=1.0,
            lr=0.15,
            epochs=250,
            method=method,
            eps=train_eps,
            alpha=pgd_alpha,
            steps=pgd_steps,
            seed=seed,
        ).fit(X_train_scaled, y_train, bounds=bounds)

        val_probs = clf.predict_proba(X_val_scaled)[:, 1]
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 91):
            f1 = f1_score(y_val_arr, (val_probs >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = float(f1), round(float(t), 2)
        clean_preds = (val_probs >= best_t).astype(int)

        evasion_by_eps: Dict[str, dict] = {}
        for eps in eps_list:
            X_fgsm = fgsm_attack(clf.coef_, clf.intercept_, X_val_scaled, y_val_arr, eps, bounds=bounds)
            X_pgd = pgd_attack(
                clf.coef_, clf.intercept_, X_val_scaled, y_val_arr, eps,
                alpha=max(eps / 4.0, 0.01), steps=10, bounds=bounds, seed=seed,
            )
            p_fgsm = (clf.predict_proba(X_fgsm)[:, 1] >= best_t).astype(int)
            p_pgd = (clf.predict_proba(X_pgd)[:, 1] >= best_t).astype(int)
            evasion_by_eps[f"{eps:.2f}"] = {
                "fgsm_val_acc": float(accuracy_score(y_val_arr, p_fgsm)),
                "fgsm_pos_asr": float(np.mean(p_fgsm[pos_mask] == 0)) if pos_mask.any() else 0.0,
                "pgd_val_acc": float(accuracy_score(y_val_arr, p_pgd)),
                "pgd_pos_asr": float(np.mean(p_pgd[pos_mask] == 0)) if pos_mask.any() else 0.0,
            }

        results[method] = {
            "threshold": best_t,
            "clean_val_acc": float(accuracy_score(y_val_arr, clean_preds)),
            "clean_val_f1": float(best_f1),
            "clean_val_roc_auc": float(roc_auc_score(y_val_arr, val_probs)),
            "l2_weight_norm": float(np.linalg.norm(clf.coef_)),
            "evasion_by_eps": evasion_by_eps,
        }
    return results


def run_leave_one_family_out(
    train_feats: pd.DataFrame,
    y_train: np.ndarray,
    adv_df: pd.DataFrame,
    adv_feats: pd.DataFrame,
    feature_subset: List[str],
    seed: int = 42,
) -> Dict[str, dict]:
    """Isolated diagnostic checking zero-shot cross-family robustness.

    For each held-out attack family F, trains a throwaway calibrated LogReg on
    clean train_feats + the other 3 families, then evaluates ONLY on family F.
    Never modifies or saves the canonical production MetaVerifier artifact.
    """
    families = sorted(adv_df["attack_family"].dropna().unique())
    X_clean = train_feats[feature_subset].values
    y_clean = np.asarray(y_train, dtype=int)
    X_adv_all = adv_feats[feature_subset].values
    y_adv_all = adv_df["label"].astype(int).values
    fam_col = adv_df["attack_family"].values

    lofo: Dict[str, dict] = {}
    for held_out in families:
        in_mask = fam_col != held_out
        out_mask = fam_col == held_out
        X_tr = np.vstack([X_clean, X_adv_all[in_mask]])
        y_tr = np.concatenate([y_clean, y_adv_all[in_mask]])
        X_te = X_adv_all[out_mask]
        y_te = y_adv_all[out_mask]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = CalibratedClassifierCV(
            LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced"),
            method="sigmoid",
            cv=3,
        )
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = (probs >= 0.5).astype(int)

        pos = y_te == 1
        neg = y_te == 0
        adr = float(np.mean(preds[pos] == 1)) if pos.any() else float("nan")
        fpr = float(np.mean(preds[neg] == 1)) if neg.any() else float("nan")
        auc = float(roc_auc_score(y_te, probs)) if len(np.unique(y_te)) > 1 else float("nan")

        lofo[held_out] = {
            "n_total": int(len(y_te)),
            "n_pos": int(pos.sum()),
            "n_neg": int(neg.sum()),
            "adr": adr,
            "asr": 1.0 - adr,
            "benign_fpr": fpr,
            "f1": float(f1_score(y_te, preds, zero_division=0)),
            "roc_auc": auc,
        }
    return lofo
