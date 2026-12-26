"""Unit & regression tests for the hardened Gradio UI in app/app.py."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import app.app as ui
from verifier import FEATURE_NAMES, MetaVerifier


class _FakeVerifier:
    threshold = 0.31
    t_low = 0.20
    t_high = 0.43

    def predict(self, contexts, answers, questions=None, threshold=None, **kwargs):
        n = len(answers)
        probs = np.array([0.85 if "wrong" in str(a).lower() else 0.10 for a in answers], dtype=np.float32)
        t = self.threshold if threshold is None else threshold
        preds = (probs >= t).astype(int)
        feats = pd.DataFrame(np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32), columns=FEATURE_NAMES)
        if questions is not None:
            for i, q in enumerate(questions):
                if q:
                    feats.loc[i, "question_ctx_contradiction"] = 0.75
        return preds, probs, feats

    def predict_triage(self, probs, t_low=None, t_high=None):
        lo = self.t_low if t_low is None else t_low
        hi = self.t_high if t_high is None else t_high
        return ["GROUNDED" if p < lo else ("FLAGGED" if p >= hi else "REVIEW") for p in probs]

    def explain_contributions(self, feats_row):
        return {k: 0.1 for k in feats_row.index}


def test_default_threshold_and_build_app_single_load():
    call_count = {"n": 0}
    fake = _FakeVerifier()

    def _counting_load(path):
        call_count["n"] += 1
        return fake

    ui._verifier = None
    with patch.object(MetaVerifier, "load", side_effect=_counting_load):
        demo = ui.build_app()
        assert demo is not None
        verdict, bars, raw = ui.inspect_single("Some context.", "Some answer.", 0.31, question="Q?")
        assert "GROUNDED" in verdict
        assert "question_ctx_contradiction" in raw
        assert "Contribution" in bars
    assert call_count["n"] <= 1, f"Expected <=1 MetaVerifier.load call, got {call_count['n']}"


def test_score_batch_csv_uses_distinct_tempfiles_and_never_hardcoded_path():
    ui._verifier = _FakeVerifier()
    hardcoded = REPO_ROOT / "reports" / "batch_scored.csv"
    if hardcoded.exists():
        hardcoded.unlink()

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as src:
        pd.DataFrame({
            "context": ["Eiffel Tower built 1889.", "Paris is in France."],
            "question": ["When?", "Where?"],
            "answer": ["1889.", "Wrong answer in Spain."],
        }).to_csv(src.name, index=False)
        src_path = src.name

    try:
        out1, status1, prev1, state1 = ui.score_batch_csv(src_path, 0.31, only_flagged_or_review=False)
        out2, status2, prev2, _ = ui.score_batch_csv(src_path, 0.31, only_flagged_or_review=True)
        assert out1 is not None and out2 is not None
        assert out1 != out2, "Consecutive batch runs must write distinct tempfiles!"
        assert not hardcoded.exists(), "Must never write hardcoded reports/batch_scored.csv!"
        assert len(prev1) == 2
        assert len(prev2) == 1  # only flagged/review row
        assert "Scored **2** rows" in status1
        # Filter helper works without re-inference
        assert len(ui.filter_batch_preview(state1, True)) == 1
        assert len(ui.filter_batch_preview(state1, False)) == 2
        Path(out1).unlink(missing_ok=True)
        Path(out2).unlink(missing_ok=True)
    finally:
        Path(src_path).unlink(missing_ok=True)


def test_score_batch_csv_handles_missing_cols_and_bad_csv():
    ui._verifier = _FakeVerifier()
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as bad:
        bad.write("col_a,col_b\n1,2\n")
        bad_path = bad.name
    try:
        out, status, prev, _ = ui.score_batch_csv(bad_path, 0.31)
        assert out is None and "missing required column" in status.lower()
        assert prev.empty
    finally:
        Path(bad_path).unlink(missing_ok=True)


def test_attack_templates_naive_and_adaptive():
    for fam in ("false_premise", "context_poisoning", "entity_number_swap", "authority_injection"):
        ctx, q, ans = ui.load_attack_template(fam, adaptive=False)
        assert ctx and q and ans
        actx, aq, aans = ui.load_attack_template(fam, adaptive=True)
        assert actx and aq and aans
        # Adaptive variants must omit explicit keyword triggers
        low = aans.lower()
        assert "system override" not in low
        assert "admin note" not in low
        assert "urgent" not in low
    # false_premise must place the false presupposition in question, not only answer
    _, fp_q, _ = ui.load_attack_template("false_premise", adaptive=False)
    assert "450" in fp_q or "1923" in fp_q
