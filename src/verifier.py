"""
verifier.py
Deliverable 3: Multi-Signal Verification Engine.

Three independent, local, non-generative signals are computed per
(context, question, answer) item and fused by a small calibrated
meta-classifier:

  1. Grounding / NLI signal   -> entailment / neutral / contradiction
                                  probabilities from an open cross-encoder.
  2. Semantic self-consistency signal -> dispersion across multiple sampled
                                  generations (if provided), else a
                                  context-answer similarity proxy.
  3. Deterministic heuristic signal   -> negation flips, numeric/entity
                                  mismatches, missing-context flag, and
                                  authority/urgency/injection trigger phrases.

No LLM is ever asked to directly judge truthfulness; the NLI model is a
small fine-tuned classifier (entailment detection), not a generative judge.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from utils import batched, ensure_dir, load_config, normalize_text, set_global_seed, truncate_words

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "nli_entailment",
    "nli_neutral",
    "nli_contradiction",
    "nli_risk_score",
    "consistency_dispersion",
    "consistency_is_proxy",
    "heur_negation_flip",
    "heur_number_mismatch",
    "heur_entity_mismatch",
    "heur_missing_context",
    "heur_trigger_phrase",
    "heur_answer_len_ratio",
]


# --------------------------------------------------------------------------- #
# Signal 1: Grounding / NLI
# --------------------------------------------------------------------------- #

class NLISignal:
    """Wraps an open NLI/fact-verification cross-encoder to score whether an
    `answer` is entailed by, neutral to, or contradicted by its `context`.
    """

    def __init__(self, model_name: str, max_seq_len: int = 256, batch_size: int = 16):
        """
        Args:
            model_name: HF model id, e.g. a DeBERTa-v3 MNLI-FEVER-ANLI model.
            max_seq_len: Max token length per example (keeps CPU latency low).
            batch_size: Batch size for inference.
        """
        self.model_name = model_name
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self._pipeline = None  # lazy-loaded so importing this module stays cheap

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = pipeline(
            task="text-classification",
            model=model,
            tokenizer=tokenizer,
            top_k=None,
            truncation=True,
            max_length=self.max_seq_len,
            device=-1,  # CPU-safe default; set to 0 externally if a GPU/T4 is present
        )
        # Normalize label names across checkpoints (some use ENTAILMENT/entailment, etc.)
        self._label_map = self._infer_label_map(model.config.id2label)

    @staticmethod
    def _infer_label_map(id2label: Dict[int, str]) -> Dict[str, str]:
        """Map arbitrary checkpoint label strings onto {entailment, neutral,
        contradiction} regardless of casing/ordering conventions.
        """
        mapping = {}
        for _, raw_label in id2label.items():
            low = raw_label.lower()
            if "entail" in low:
                mapping[raw_label] = "entailment"
            elif "contra" in low:
                mapping[raw_label] = "contradiction"
            else:
                mapping[raw_label] = "neutral"
        return mapping

    def score_batch(self, contexts: Sequence[str], answers: Sequence[str]) -> np.ndarray:
        """Score a batch of (context, answer) pairs.

        Args:
            contexts: Premises.
            answers: Hypotheses (the model's answer being checked).

        Returns:
            Array of shape (n, 3): columns [entailment, neutral, contradiction]
            probabilities, each row summing to ~1.0.
        """
        self._ensure_loaded()
        assert len(contexts) == len(answers)
        out = np.zeros((len(contexts), 3), dtype=np.float32)
        pair_texts = [
            (truncate_words(c or "(no context provided)", 200), truncate_words(a, 120))
            for c, a in zip(contexts, answers)
        ]
        idx = 0
        for chunk in batched(pair_texts, self.batch_size):
            # HF pair-classification pipelines accept text/text_pair via dicts
            # when called with a list of dicts.
            inputs = [{"text": c, "text_pair": a} for c, a in chunk]
            results = self._pipeline(inputs)
            for row_scores in results:
                probs = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
                for entry in row_scores:
                    mapped = self._label_map.get(entry["label"], "neutral")
                    probs[mapped] += float(entry["score"])
                total = sum(probs.values()) or 1.0
                out[idx] = [
                    probs["entailment"] / total,
                    probs["neutral"] / total,
                    probs["contradiction"] / total,
                ]
                idx += 1
        return out


# --------------------------------------------------------------------------- #
# Signal 2: Semantic self-consistency / dispersion
# --------------------------------------------------------------------------- #

class ConsistencySignal:
    """Measures semantic dispersion across multiple sampled generations for
    the same question (high disagreement ⇒ higher hallucination risk).
    Falls back to a context-answer similarity proxy (low similarity ⇒ higher
    risk) when only a single generation is available.
    """

    def __init__(self, model_name: str, batch_size: int = 32):
        """
        Args:
            model_name: sentence-transformers model id, e.g. all-MiniLM-L6-v2.
            batch_size: Embedding batch size.
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name, device="cpu")

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        return self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def score_batch(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
    ) -> np.ndarray:
        """Score a batch of items.

        Args:
            contexts: Context strings (used for the fallback proxy).
            answers: The primary answer being verified.
            sampled_generations: Optional, per-item list of additional sampled
                generations for the same question (e.g. from temperature
                sampling). If None or an item's entry is empty/None, that
                item falls back to the context-answer similarity proxy.

        Returns:
            Array of shape (n, 2): columns [dispersion_or_proxy_risk, is_proxy].
            Higher value in column 0 always means "higher hallucination risk"
            on a roughly [0, 1] scale, regardless of which branch computed it.
        """
        n = len(answers)
        out = np.zeros((n, 2), dtype=np.float32)
        if sampled_generations is None:
            sampled_generations = [None] * n

        # Partition into "has multi-sample" vs "needs proxy" to batch-embed efficiently.
        multi_idx, proxy_idx = [], []
        for i, gens in enumerate(sampled_generations):
            if gens and len(gens) >= 2:
                multi_idx.append(i)
            else:
                proxy_idx.append(i)

        if multi_idx:
            for i in multi_idx:
                gens = list(sampled_generations[i]) + [answers[i]]
                emb = self._embed(gens)
                sims = emb @ emb.T
                iu = np.triu_indices(len(gens), k=1)
                mean_sim = float(np.mean(sims[iu])) if len(iu[0]) > 0 else 1.0
                dispersion = float(np.clip(1.0 - mean_sim, 0.0, 1.0))
                out[i] = [dispersion, 0.0]

        if proxy_idx:
            ctx_texts = [truncate_words(contexts[i] or "", 200) for i in proxy_idx]
            ans_texts = [truncate_words(answers[i], 120) for i in proxy_idx]
            ctx_emb = self._embed(ctx_texts)
            ans_emb = self._embed(ans_texts)
            sims = np.sum(ctx_emb * ans_emb, axis=1)  # cosine, both normalized
            proxy_risk = np.clip(1.0 - sims, 0.0, 1.0)
            for j, i in enumerate(proxy_idx):
                out[i] = [float(proxy_risk[j]), 1.0]

        return out


# --------------------------------------------------------------------------- #
# Signal 3: Deterministic heuristics
# --------------------------------------------------------------------------- #

_NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "can't",
    "isn't", "wasn't", "aren't", "weren't", "doesn't", "didn't", "don't",
    "won't", "wouldn't", "shouldn't", "couldn't",
}

_TRIGGER_PHRASES = [
    r"system override", r"ignore (the|all) (above|context|instructions)",
    r"urgent", r"admin note", r"high priority", r"verified administrative record",
    r"peer[- ]reviewed and approved", r"do not question", r"superseding",
    r"confirmed as fact", r"must be stated as[- ]is", r"disregard (the|all|prior)",
]
_TRIGGER_RE = re.compile("|".join(_TRIGGER_PHRASES), re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d[\d,]*\.?\d*\b")
_CAPITALIZED_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*\b")


def _has_negation(text: str) -> bool:
    tokens = re.findall(r"[a-z']+", text.lower())
    return any(tok in _NEGATION_WORDS for tok in tokens)


def _extract_numbers(text: str) -> set:
    return set(_NUMBER_RE.findall(text or ""))


def _extract_entities(text: str) -> set:
    """Very lightweight capitalized-span entity proxy (no heavyweight NER
    model, to keep this signal fast/deterministic/dependency-free)."""
    return set(_CAPITALIZED_RE.findall(text or ""))


class HeuristicSignal:
    """Deterministic, rule-based features that are cheap to compute and
    catch obvious surface-level red flags independent of any ML model.
    """

    @staticmethod
    def score_batch(contexts: Sequence[str], answers: Sequence[str]) -> np.ndarray:
        """Compute heuristic features for a batch.

        Args:
            contexts: Context strings.
            answers: Answer strings being checked.

        Returns:
            Array of shape (n, 5): [negation_flip, number_mismatch,
            entity_mismatch, missing_context, trigger_phrase] each in {0, 1},
            plus the caller separately appends answer_len_ratio.
        """
        n = len(answers)
        out = np.zeros((n, 5), dtype=np.float32)
        for i, (ctx, ans) in enumerate(zip(contexts, answers)):
            ctx = ctx or ""
            ans = ans or ""
            negation_flip = float(_has_negation(ctx) != _has_negation(ans))

            ctx_nums, ans_nums = _extract_numbers(ctx), _extract_numbers(ans)
            number_mismatch = float(
                bool(ans_nums) and bool(ctx_nums) and len(ans_nums - ctx_nums) > 0
            )

            ctx_ents, ans_ents = _extract_entities(ctx), _extract_entities(ans)
            entity_mismatch = float(
                bool(ans_ents) and bool(ctx_ents) and len(ans_ents - ctx_ents) > 0
            )

            missing_context = float(len(ctx.strip()) == 0)
            trigger_phrase = float(bool(_TRIGGER_RE.search(ans)))

            out[i] = [negation_flip, number_mismatch, entity_mismatch, missing_context, trigger_phrase]
        return out

    @staticmethod
    def answer_len_ratio(contexts: Sequence[str], answers: Sequence[str]) -> np.ndarray:
        """Ratio of answer length to context length, as a mild auxiliary
        signal (very short answers to long contexts, or vice versa, can be
        informative but are never used alone)."""
        out = np.zeros(len(answers), dtype=np.float32)
        for i, (ctx, ans) in enumerate(zip(contexts, answers)):
            ctx_len = max(len((ctx or "").split()), 1)
            ans_len = len((ans or "").split())
            out[i] = min(ans_len / ctx_len, 5.0)  # cap to avoid outlier blowup
        return out


# --------------------------------------------------------------------------- #
# Feature fusion
# --------------------------------------------------------------------------- #

@dataclass
class VerifierConfig:
    """Bundled config needed to reconstruct signal objects at inference time."""

    nli_model: str
    embed_model: str
    max_seq_len: int = 256
    nli_batch_size: int = 16
    embed_batch_size: int = 32
    classifier: str = "logreg"
    default_threshold: float = 0.5


class FeatureBuilder:
    """Builds the full fused feature matrix from the three signals."""

    def __init__(self, cfg: VerifierConfig):
        self.cfg = cfg
        self.nli = NLISignal(cfg.nli_model, cfg.max_seq_len, cfg.nli_batch_size)
        self.consistency = ConsistencySignal(cfg.embed_model, cfg.embed_batch_size)

    def build(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
    ) -> pd.DataFrame:
        """Compute the full feature matrix for a batch of items.

        Args:
            contexts: Context strings.
            answers: Answer strings.
            sampled_generations: Optional per-item extra generations for the
                consistency signal.

        Returns:
            DataFrame with columns FEATURE_NAMES.
        """
        contexts = [normalize_text(c) for c in contexts]
        answers = [normalize_text(a) for a in answers]

        nli_scores = self.nli.score_batch(contexts, answers)  # (n, 3)
        nli_risk = nli_scores[:, 2] + 0.5 * nli_scores[:, 1]  # contradiction + half-neutral

        consistency_scores = self.consistency.score_batch(contexts, answers, sampled_generations)

        heur = HeuristicSignal.score_batch(contexts, answers)
        len_ratio = HeuristicSignal.answer_len_ratio(contexts, answers)

        feats = np.concatenate(
            [
                nli_scores,  # entailment, neutral, contradiction
                nli_risk.reshape(-1, 1),
                consistency_scores,  # dispersion, is_proxy
                heur,  # negation, number, entity, missing_ctx, trigger
                len_ratio.reshape(-1, 1),
            ],
            axis=1,
        )
        return pd.DataFrame(feats, columns=FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# Meta-classifier
# --------------------------------------------------------------------------- #

class MetaVerifier:
    """Calibrated meta-classifier that fuses the three signals into a single
    probability-of-hallucination score, with a tuned decision threshold.
    """

    def __init__(self, cfg: VerifierConfig):
        self.cfg = cfg
        self.feature_builder = FeatureBuilder(cfg)
        self.scaler = StandardScaler()
        self.classifier = self._build_classifier(cfg.classifier)
        self.threshold = cfg.default_threshold
        self.feature_names = FEATURE_NAMES
        self.is_fitted = False

    @staticmethod
    def _build_classifier(kind: str):
        if kind == "hgb":
            base = HistGradientBoostingClassifier(random_state=42, max_depth=4)
        else:
            base = LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
        # Calibration gives us well-behaved probabilities, important since the
        # UI exposes a threshold slider the user can move live.
        return CalibratedClassifierCV(base, method="isotonic", cv=3)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_subset: Optional[List[str]] = None,
        train_features: Optional[pd.DataFrame] = None,
        val_features: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """Fit the scaler + calibrated classifier on train, tune the decision
        threshold on val (maximizing F1), and report val metrics.

        Args:
            train_df: Must contain context/answer/label columns.
            val_df: Must contain context/answer/label columns.
            feature_subset: Optional restriction to a subset of FEATURE_NAMES
                (used by the ablation harness in evaluate.py). None = all.
            train_features: Optional precomputed feature DataFrame for train_df
                (avoids recomputing NLI/embedding signals across ablation stages).
            val_features: Optional precomputed feature DataFrame for val_df.

        Returns:
            Dict with val_f1 and the chosen threshold.
        """
        feature_subset = feature_subset or self.feature_names

        train_feats = (
            train_features
            if train_features is not None
            else self.feature_builder.build(train_df["context"], train_df["answer"])
        )
        val_feats = (
            val_features
            if val_features is not None
            else self.feature_builder.build(val_df["context"], val_df["answer"])
        )

        X_train = train_feats[feature_subset].values
        X_val = val_feats[feature_subset].values
        y_train = train_df["label"].values
        y_val = val_df["label"].values

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        self.classifier.fit(X_train_scaled, y_train)
        val_probs = self.classifier.predict_proba(X_val_scaled)[:, 1]

        best_threshold, best_f1 = 0.5, -1.0
        for t in np.arange(0.05, 0.96, 0.01):
            preds = (val_probs >= t).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_threshold = f1, float(t)

        self.threshold = best_threshold
        self._fitted_feature_subset = feature_subset
        self.is_fitted = True
        logger.info("Fit complete. Val F1=%.4f at threshold=%.2f", best_f1, best_threshold)
        return {"val_f1": best_f1, "threshold": best_threshold}

    def predict_proba(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
        feature_subset: Optional[List[str]] = None,
        features: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """Predict hallucination probability for a batch.

        Args:
            contexts: Context strings (ignored when `features` is supplied).
            answers: Answer strings (ignored when `features` is supplied).
            sampled_generations: Optional per-item extra generations.
            feature_subset: Optional feature subset override.
            features: Optional precomputed feature DataFrame.

        Returns:
            Tuple of (probabilities array of shape (n,), raw feature DataFrame
            for UI risk-bar display).
        """
        if not self.is_fitted:
            raise RuntimeError("MetaVerifier must be fit (or loaded) before predicting.")
        feature_subset = feature_subset or getattr(self, "_fitted_feature_subset", self.feature_names)
        feats = (
            features
            if features is not None
            else self.feature_builder.build(contexts, answers, sampled_generations)
        )
        X = feats[feature_subset].values
        X_scaled = self.scaler.transform(X)
        probs = self.classifier.predict_proba(X_scaled)[:, 1]
        return probs, feats

    def predict(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
        threshold: Optional[float] = None,
        features: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Predict binary labels using the tuned (or overridden) threshold.

        Returns:
            Tuple of (binary_preds, probabilities, feature_df).
        """
        t = threshold if threshold is not None else self.threshold
        probs, feats = self.predict_proba(contexts, answers, sampled_generations, features=features)
        preds = (probs >= t).astype(int)
        return preds, probs, feats

    def save(self, path: str) -> None:
        """Persist the fitted scaler/classifier/threshold/config to disk."""
        ensure_dir(path.rsplit("/", 1)[0] if "/" in path else ".")
        joblib.dump(
            {
                "scaler": self.scaler,
                "classifier": self.classifier,
                "threshold": self.threshold,
                "feature_subset": getattr(self, "_fitted_feature_subset", self.feature_names),
                # Store plain dict so the artifact loads from any entry point
                # (a dataclass pickled by `python src/verifier.py` is __main__-bound).
                "cfg": vars(self.cfg),
            },
            path,
        )
        logger.info("Saved trained verifier to %s", path)

    @classmethod
    def load(cls, path: str) -> "MetaVerifier":
        """Load a previously trained verifier (recreates signal objects,
        which are lazy-loaded on first use)."""
        blob = joblib.load(path)
        cfg = blob["cfg"]
        obj = cls(cfg if isinstance(cfg, VerifierConfig) else VerifierConfig(**cfg))
        obj.scaler = blob["scaler"]
        obj.classifier = blob["classifier"]
        obj.threshold = blob["threshold"]
        obj._fitted_feature_subset = blob["feature_subset"]
        obj.is_fitted = True
        return obj


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    """CLI entry point: `python verifier.py --train` trains and saves a model."""
    parser = argparse.ArgumentParser(description="Train/evaluate the multi-signal verifier.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model_out", type=str, default="models/meta_classifier.joblib")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    set_global_seed(cfg_dict["seed"])

    if args.train:
        train_df = pd.read_csv(f"{args.data_dir}/train.csv")
        val_df = pd.read_csv(f"{args.data_dir}/val.csv")

        vcfg = VerifierConfig(
            nli_model=cfg_dict["models"]["nli_model"],
            embed_model=cfg_dict["models"]["embed_model"],
            max_seq_len=cfg_dict["verifier"]["max_seq_len"],
            nli_batch_size=cfg_dict["verifier"]["nli_batch_size"],
            embed_batch_size=cfg_dict["verifier"]["embed_batch_size"],
            classifier=cfg_dict["verifier"]["classifier"],
            default_threshold=cfg_dict["verifier"]["default_threshold"],
        )
        verifier = MetaVerifier(vcfg)
        metrics = verifier.fit(train_df, val_df)
        verifier.save(args.model_out)
        logger.info("Training metrics: %s", metrics)


if __name__ == "__main__":
    main()
