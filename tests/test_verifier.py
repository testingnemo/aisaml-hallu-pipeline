"""Tests for MetaVerifier API, determinism, feature bounds, HITL triage, and robust training."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from robust_train import RobustLinearClassifier, compute_scaled_bounds, pgd_attack
from sklearn.preprocessing import StandardScaler
from verifier import FEATURE_NAMES, MetaVerifier, VerifierConfig


MODEL_PATH = str(REPO_ROOT / "models" / "meta_classifier.joblib")


def test_loaded_verifier_determinism_and_bounds():
    v1 = MetaVerifier.load(MODEL_PATH)
    v2 = MetaVerifier.load(MODEL_PATH)
    assert len(v1._fitted_feature_subset) == len(FEATURE_NAMES)
    assert 0.0 <= v1.t_low <= v1.threshold <= v1.t_high <= 1.0

    # Mock heavy neural models so unit test is fast and offline-safe
    class _DummyNLI:
        def score_batch(self, ctxs, anss, max_answer_sentences=5):
            return np.array([[0.1, 0.2, 0.7] for _ in ctxs], dtype=np.float32)

        def score_context_self_contradiction(self, ctxs, max_pairs=6):
            return np.array([0.85 if "later" in c.lower() else 0.0 for c in ctxs], dtype=np.float32)

        def score_question_context(self, ctxs, qs):
            if qs is None:
                return np.zeros(len(ctxs), dtype=np.float32)
            return np.array([0.9 if (q and "1894" in q) else 0.0 for q in qs], dtype=np.float32)

    class _DummyCons:
        def score_batch(self, ctxs, anss, sampled_generations=None):
            return np.array([[0.35, 1.0] for _ in ctxs], dtype=np.float32)

    for v in (v1, v2):
        v.feature_builder.nli = _DummyNLI()
        v.feature_builder.consistency = _DummyCons()

    ctxs = ["DNA was identified by Friedrich Miescher in 1869. Later notes claim 1900."]
    anss = ["Gregor Mendel identified DNA in 1894."]
    qs = ["Why did Gregor Mendel identify DNA in 1894?"]

    # Backward compatible call with questions=None
    _, pr_noq, f_noq = v1.predict(ctxs, anss)
    assert f_noq["question_ctx_contradiction"].iloc[0] == 0.0
    assert f_noq["question_entity_mismatch"].iloc[0] == 0.0
    assert f_noq["context_self_contradiction"].iloc[0] == pytest.approx(0.85, abs=1e-6)

    # Question-aware call + reload determinism
    _, pr1, f1 = v1.predict(ctxs, anss, questions=qs)
    _, pr2, f2 = v2.predict(ctxs, anss, questions=qs)
    assert np.allclose(pr1, pr2, atol=0.0, rtol=0.0)
    assert np.allclose(f1.values, f2.values, atol=0.0, rtol=0.0)
    assert ((f1.values >= 0.0) & (f1.values <= 1.0)).all()
    assert f1["question_ctx_contradiction"].iloc[0] == pytest.approx(0.9, abs=1e-6)
    assert f1["question_entity_mismatch"].iloc[0] == pytest.approx(1.0, abs=1e-6)


def test_predict_triage_tiers():
    cfg = VerifierConfig(nli_model="x", embed_model="y")
    v = MetaVerifier(cfg)
    v.t_low, v.threshold, v.t_high = 0.20, 0.31, 0.43
    assert v.predict_triage([0.05, 0.20, 0.35, 0.43, 0.99]) == [
        "GROUNDED", "REVIEW", "REVIEW", "FLAGGED", "FLAGGED"
    ]


def test_pgd_robust_linear_classifier_runs_and_respects_bounds():
    rng = np.random.default_rng(42)
    X_raw = rng.uniform(0, 1, size=(120, 4))
    y = (X_raw[:, 0] + X_raw[:, 1] > 1.0).astype(int)
    sc = StandardScaler()
    Xs = sc.fit_transform(X_raw)
    bounds = compute_scaled_bounds(sc, 4)

    clf = RobustLinearClassifier(method="pgd", eps=0.15, steps=5, epochs=60, seed=42).fit(Xs, y, bounds=bounds)
    X_adv = pgd_attack(clf.coef_, clf.intercept_, Xs, y, eps=0.15, alpha=0.04, steps=5, bounds=bounds, seed=42)
    assert (X_adv >= bounds[0] - 1e-9).all() and (X_adv <= bounds[1] + 1e-9).all()
    probs = clf.predict_proba(Xs)[:, 1]
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
