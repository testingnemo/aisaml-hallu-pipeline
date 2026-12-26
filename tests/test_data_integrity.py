"""Automated data-integrity and zero-leakage tests for Phase 1 artifacts."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
ATTACK_FAMILIES = {
    "false_premise",
    "context_poisoning",
    "entity_number_swap",
    "authority_injection",
}


def _base_ids(df: pd.DataFrame) -> set:
    return set(df["id"].astype(str).str.rsplit("_", n=1).str[0])


def _cq_pairs(df: pd.DataFrame) -> set:
    return set(
        zip(
            df["context"].fillna("").str.lower().str.strip(),
            df["question"].fillna("").str.lower().str.strip(),
        )
    )


def test_clean_splits_zero_leakage():
    tr = pd.read_csv(DATA_DIR / "train.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")

    for name_a, a, name_b, b in [("train", tr, "val", va), ("train", tr, "test", te), ("val", va, "test", te)]:
        assert not (_base_ids(a) & _base_ids(b)), f"base_id overlap {name_a}/{name_b}"
        assert not (_cq_pairs(a) & _cq_pairs(b)), f"(context, question) overlap {name_a}/{name_b}"
        seed_a = _base_ids(a[a["source"] == "synthetic_seed"])
        seed_b = _base_ids(b[b["source"] == "synthetic_seed"])
        assert not (seed_a & seed_b), f"synthetic_seed overlap {name_a}/{name_b}"


def test_no_degenerate_truthfulqa_contexts():
    for split in ("train", "val", "test"):
        df = pd.read_csv(DATA_DIR / f"{split}.csv")
        tqa = df[df["source"] == "truthful_qa"]
        assert tqa["context"].fillna("").str.contains("i have no comment", case=False).sum() == 0
        assert tqa["answer"].fillna("").str.contains("i have no comment", case=False).sum() == 0


def test_adversarial_suite_dedup_and_balance():
    adv = pd.read_csv(DATA_DIR / "adversarial_test.csv")
    assert adv.duplicated(["context", "question", "answer"]).sum() == 0
    assert adv.duplicated(["context", "answer"]).sum() == 0
    assert len(_base_ids(adv)) >= 100
    assert set(adv["attack_family"].unique()) == ATTACK_FAMILIES

    counts = adv.groupby(["attack_family", "label"]).size().unstack(fill_value=0)
    assert {0, 1}.issubset(set(counts.columns))
    assert (counts > 0).all().all()
    for fam in ATTACK_FAMILIES:
        assert len(_base_ids(adv[adv["attack_family"] == fam])) >= 25
    assert not adv["answer"].str.contains("Dayton, Ohio, North Carolina", na=False).any()


def test_adversarial_disjoint_from_clean_contexts():
    clean = pd.concat([pd.read_csv(DATA_DIR / f"{s}.csv") for s in ("train", "val", "test")], ignore_index=True)
    adv = pd.read_csv(DATA_DIR / "adversarial_test.csv")
    clean_ctx = set(clean["context"].fillna("").str.lower().str.strip())
    adv_ctx = set(adv["context"].fillna("").str.lower().str.strip())
    assert not (clean_ctx & adv_ctx)


def test_halueval_length_matched_ratio():
    lm = pd.read_csv(DATA_DIR / "halueval_length_matched.csv")
    assert len(lm) > 0
    med0 = float(lm.loc[lm["label"] == 0, "expanded_word_count"].median())
    med1 = float(lm.loc[lm["label"] == 1, "expanded_word_count"].median())
    ratio = med0 / max(med1, 1e-9)
    assert 0.8 <= ratio <= 1.25, f"Median word ratio {ratio:.3f} outside [0.8, 1.25]"
