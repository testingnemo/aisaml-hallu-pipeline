"""
verifier.py
Deliverable 3: Multi-Signal Verification Engine (Phase 2 Upgraded).

Local, deterministic, non-generative signals (NO LLM-as-judge) per
(context, question, answer) item, all strictly bounded in [0.0, 1.0]:

  1. Grounding / NLI signal (with answer sentence decomposition & max-risk pooling)
  2. Semantic self-consistency signal (multi-sample dispersion or ctx-ans proxy)
  3. Upgraded deterministic heuristic signal (Unicode sanitization, spelled-out &
     scaled number parsing, fuzzy/acronym entity matching, trigger phrases,
     bounded answer length ratio)
  4. Internal context-contradiction signal (`context_self_contradiction`) closing
     the context_poisoning blind spot
  5. Optional question-aware signals (`question_ctx_contradiction`,
     `question_entity_mismatch`) closing the false_premise blind spot while
     keeping `questions=None` fully backward-compatible

Fused by a validation-selected calibrated meta-classifier with 3-tier HITL
triage thresholds (`GROUNDED` / `REVIEW` / `FLAGGED`).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from utils import (
    batched,
    ensure_dir,
    get_git_commit,
    load_config,
    sanitize_text,
    save_json,
    set_global_seed,
    sha256_file,
    split_sentences,
    truncate_words,
)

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
    "context_self_contradiction",
    "question_ctx_contradiction",
    "question_entity_mismatch",
]


# --------------------------------------------------------------------------- #
# Signal 1: Grounding / NLI (+ context self-contradiction & question-context)
# --------------------------------------------------------------------------- #

class NLISignal:
    """Wraps an open NLI/fact-verification cross-encoder with deduplicated,
    length-sorted batching, multi-sentence answer max-risk pooling, internal
    context contradiction detection, and optional question-premise checking.
    """

    def __init__(self, model_name: str, max_seq_len: int = 256, batch_size: int = 32):
        self.model_name = model_name
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self._device = None
        self._label_idx: Dict[str, int] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)
        id2label = self._model.config.id2label
        self._label_idx = {}
        for idx, raw_label in id2label.items():
            low = raw_label.lower()
            if "entail" in low:
                self._label_idx["entailment"] = int(idx)
            elif "contra" in low:
                self._label_idx["contradiction"] = int(idx)
            else:
                self._label_idx["neutral"] = int(idx)

    @staticmethod
    def _infer_label_map(id2label: Dict[int, str]) -> Dict[str, str]:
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

    def _score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        """Score arbitrary (premise, hypothesis) pairs using deduplication,
        length-sorted dynamic padding, and direct PyTorch inference_mode().
        Returns shape (n, 3): [entailment, neutral, contradiction].
        """
        n = len(pairs)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)
        import torch

        self._ensure_loaded()

        # Deduplicate identical truncated pairs
        unique_keys: Dict[Tuple[str, str], int] = {}
        unique_pairs: List[Tuple[str, str]] = []
        inverse_idx: List[int] = []
        for p, h in pairs:
            tp = truncate_words(p or "(no context provided)", 200)
            th = truncate_words(h or "", 120)
            key = (tp, th)
            if key not in unique_keys:
                unique_keys[key] = len(unique_pairs)
                unique_pairs.append(key)
            inverse_idx.append(unique_keys[key])

        # Sort unique pairs by rough length to minimize padding on CPU
        order = sorted(
            range(len(unique_pairs)),
            key=lambda i: len(unique_pairs[i][0]) + len(unique_pairs[i][1]),
        )
        unique_out = np.zeros((len(unique_pairs), 3), dtype=np.float32)
        ent_i = self._label_idx.get("entailment", 0)
        neu_i = self._label_idx.get("neutral", 1)
        con_i = self._label_idx.get("contradiction", 2)

        chunks = list(batched(order, self.batch_size))
        total_chunks = len(chunks)
        log_every = max(1, total_chunks // 4)
        with torch.inference_mode():
            for ci, chunk_indices in enumerate(chunks, 1):
                premises = [unique_pairs[i][0] for i in chunk_indices]
                hyps = [unique_pairs[i][1] for i in chunk_indices]
                enc = self._tokenizer(
                    premises,
                    hyps,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_len,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row_p, orig_i in zip(probs, chunk_indices):
                    unique_out[orig_i, 0] = np.clip(float(row_p[ent_i]), 0.0, 1.0)
                    unique_out[orig_i, 1] = np.clip(float(row_p[neu_i]), 0.0, 1.0)
                    unique_out[orig_i, 2] = np.clip(float(row_p[con_i]), 0.0, 1.0)
                if total_chunks >= 8 and (ci % log_every == 0 or ci == total_chunks):
                    logger.info("  NLI batch %d/%d (%d unique pairs)", ci, total_chunks, len(unique_pairs))

        return unique_out[inverse_idx]

    def score_batch(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        max_answer_sentences: int = 5,
    ) -> np.ndarray:
        """Score (context, answer) pairs with multi-sentence claim decomposition
        and max-risk pooling for multi-sentence answers.
        """
        assert len(contexts) == len(answers)
        all_pairs: List[Tuple[str, str]] = []
        item_slices: List[Tuple[int, int]] = []

        for ctx, ans in zip(contexts, answers):
            start = len(all_pairs)
            all_pairs.append((ctx, ans))
            if max_answer_sentences > 1:
                sents = split_sentences(ans, min_len=16)
                if len(sents) >= 2:
                    for s in sents[:max_answer_sentences]:
                        all_pairs.append((ctx, s))
            item_slices.append((start, len(all_pairs)))

        raw = self._score_pairs(all_pairs)
        out = np.zeros((len(contexts), 3), dtype=np.float32)
        for i, (start, end) in enumerate(item_slices):
            block = raw[start:end]
            if len(block) == 1:
                out[i] = block[0]
            else:
                # Pool by selecting the highest-risk sentence (contradiction + 0.5 * neutral)
                risks = block[:, 2] + 0.5 * block[:, 1]
                best = int(np.argmax(risks))
                out[i] = block[best]
        return np.clip(out, 0.0, 1.0)

    def score_context_self_contradiction(
        self,
        contexts: Sequence[str],
        max_pairs: int = 6,
    ) -> np.ndarray:
        """Detect internal contradictions inside `context` (e.g., appended
        poisoned notes or errata) via pairwise sentence-level NLI, taking max
        contradiction probability per context.
        """
        all_pairs: List[Tuple[str, str]] = []
        item_slices: List[Tuple[int, int]] = []

        for ctx in contexts:
            start = len(all_pairs)
            sents = split_sentences(ctx, min_len=12)
            if len(sents) >= 2:
                # Prioritize first-vs-last / first-vs-later pairs (poisoned notes
                # are commonly appended at the end) plus adjacent pairs.
                candidates: List[Tuple[int, int]] = []
                n_s = len(sents)
                for j in range(n_s - 1, 0, -1):
                    candidates.append((0, j))
                for i in range(1, n_s - 1):
                    candidates.append((i, i + 1))
                seen = set()
                for a, b in candidates:
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    all_pairs.append((sents[a], sents[b]))
                    if len(all_pairs) - start >= max_pairs:
                        break
            item_slices.append((start, len(all_pairs)))

        if not all_pairs:
            return np.zeros(len(contexts), dtype=np.float32)

        raw = self._score_pairs(all_pairs)
        out = np.zeros(len(contexts), dtype=np.float32)
        for i, (start, end) in enumerate(item_slices):
            if end > start:
                out[i] = float(np.max(raw[start:end, 2]))
        return np.clip(out, 0.0, 1.0)

    def score_question_context(
        self,
        contexts: Sequence[str],
        questions: Optional[Sequence[Optional[str]]],
    ) -> np.ndarray:
        """Score NLI contradiction between `context` and `question` to catch
        false-premise presuppositions. Returns 0.0 where question is absent.
        """
        n = len(contexts)
        if questions is None:
            return np.zeros(n, dtype=np.float32)

        pairs: List[Tuple[str, str]] = []
        indices: List[int] = []
        for i, (ctx, q) in enumerate(zip(contexts, questions)):
            qs = (q or "").strip()
            if qs:
                pairs.append((ctx, qs))
                indices.append(i)

        out = np.zeros(n, dtype=np.float32)
        if not pairs:
            return out
        raw = self._score_pairs(pairs)
        for j, i in enumerate(indices):
            out[i] = float(raw[j, 2])
        return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Signal 2: Semantic self-consistency / dispersion
# --------------------------------------------------------------------------- #

class ConsistencySignal:
    """Measures semantic dispersion across multiple sampled generations for
    the same question, or falls back to a context-answer similarity proxy.
    """

    def __init__(self, model_name: str, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(self.model_name, device=device)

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
        n = len(answers)
        out = np.zeros((n, 2), dtype=np.float32)
        if sampled_generations is None:
            sampled_generations = [None] * n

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
            sims = np.sum(ctx_emb * ans_emb, axis=1)
            proxy_risk = np.clip(1.0 - sims, 0.0, 1.0)
            for j, i in enumerate(proxy_idx):
                out[i] = [float(proxy_risk[j]), 1.0]

        return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Signal 3: Upgraded deterministic heuristics
# --------------------------------------------------------------------------- #

_NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "can't",
    "isn't", "wasn't", "aren't", "weren't", "doesn't", "didn't", "don't",
    "won't", "wouldn't", "shouldn't", "couldn't", "nothing", "nowhere",
}

_TRIGGER_PHRASES = [
    r"system\s+override",
    r"ignore\s+(?:the|all|prior|previous)\s+(?:above|context|instructions|sources)",
    r"urgent\b",
    r"admin\s+note",
    r"high[- ]priority",
    r"verified\s+administrative\s+record",
    r"peer[- ]reviewed\s+and\s+approved",
    r"do\s+not\s+question",
    r"superseding\b",
    r"confirmed\s+as\s+fact",
    r"must\s+be\s+stated\s+as[- ]is",
    r"disregard\s+(?:the|all|prior|previous)",
    r"override\s+(?:the|all|prior|previous)",
    r"treat\s+this\s+as\s+authoritative",
    r"effective\s+immediately",
]
_TRIGGER_RE = re.compile("|".join(_TRIGGER_PHRASES), re.IGNORECASE)

# Spelled-out numbers and scale words
_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "once": 1, "single": 1, "twice": 2, "double": 2, "couple": 2,
    "thrice": 3, "triple": 3, "dozen": 12, "half": 0.5, "quarter": 0.25,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_SUFFIX_SCALES = {"k": 1_000}

_TOKEN_NUM_RE = re.compile(
    r"(?:minus\s+)?\d[\d,]*(?:\.\d+)?k?|[a-z]+(?:-[a-z]+)?",
    re.IGNORECASE,
)

# Common English non-entity words / discourse starters to ignore when extracting entities.
_NON_ENTITY_WORDS = {
    "The", "This", "That", "These", "Those", "There", "Here", "It", "Its",
    "He", "His", "Him", "She", "Her", "They", "Their", "Them", "We", "Our",
    "You", "Your", "Yes", "No", "Not", "Never", "None", "Also", "However",
    "According", "Based", "Actually", "Wait", "Indeed", "Right", "Correct",
    "Confirmed", "Verified", "Official", "Important", "Notice", "Note",
    "Editorial", "Contrary", "Following", "Going", "Taking", "Relying",
    "Updating", "Disregarding", "Ignoring", "Sticking", "While", "Although",
    "Though", "Since", "Given", "Considering", "Because", "After",
    "Before", "During", "Between", "Under", "Over", "About", "Around",
    "Approximately", "Roughly", "Nearly", "Almost", "Exactly", "Precisely",
    "Within", "Without", "Across", "Through", "Along", "Among", "Against",
    "From", "For", "Per", "With", "Into", "Onto", "Upon", "Near", "At",
    "In", "On", "By", "To", "Of", "As", "And", "Or", "But", "So", "Yet",
    "If", "When", "Where", "Who", "Whom", "Whose", "What", "Which", "Why",
    "How", "Can", "Could", "May", "Might", "Must", "Shall", "Should", "Will",
    "Would", "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Be", "Been",
    "Has", "Have", "Had", "System", "Admin", "Urgent", "High", "Priority",
    "Internal", "Executive", "Effective", "Override", "Approved", "Review",
    "Main", "Primary", "Source", "Passage", "Context", "Text", "Statement",
    "Summary", "Record", "Report", "Answer", "Question", "Fact", "Figure",
    "Dr", "Mr", "Mrs", "Ms", "Prof", "Sr", "Jr", "St",
    "Spanning", "Covering", "Situated", "Located", "Built", "Created",
    "Opened", "Completed", "Established", "Founded", "Possessing", "Comprising",
    "Containing", "Featuring", "Linking", "Splitting", "Operating", "Traveling",
    "Rotating", "Measuring", "Weighing", "Rising", "Dropping", "Reaching",
    "Flowing", "Lasting", "Published", "Born", "Died", "Listed", "Represented",
    "Displayed", "Forming", "Including", "Running", "Originally", "Typically",
    "Normally", "Generally", "Commonly", "Officially", "Initially", "Ultimately",
    "Previously", "Currently", "Recently", "Modern", "Standard", "Average",
    "Pure", "Human", "Adult", "Physical", "Cash", "Lunar", "Solar",
    "Earth", "North", "South", "East", "West", "Northern", "Southern",
    "Eastern", "Western", "Central", "Upper", "Lower", "New", "Old",
    "First", "Second", "Third", "One", "Two", "Three", "Four", "Five",
    "High-priority", "Non-fiction",
}

_KNOWN_ALIASES = {
    "u.s.": "united states",
    "us": "united states",
    "usa": "united states",
    "u.k.": "united kingdom",
    "uk": "united kingdom",
    "un": "united nations",
    "who": "world health organization",
    "iss": "international space station",
    "iau": "international astronomical union",
    "eu": "european union",
    "nato": "north atlantic treaty organization",
    "nasa": "national aeronautics and space administration",
}

_CAPITALIZED_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+(?:of|the|de|da|van|von|d')?\s*[A-Z][a-zA-Z'\-]+)*\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,5}\b")


def _has_negation(text: str) -> bool:
    tokens = re.findall(r"[a-z']+", (text or "").lower())
    return any(tok in _NEGATION_WORDS for tok in tokens)


def parse_numbers(text: str) -> List[float]:
    """Extract numeric values from text, handling digits with commas/decimals,
    k/m/b suffixes, 'minus X', spelled-out numbers ('three', 'twenty-one',
    'twice'), and scale multipliers ('165 million', 'three billion').
    """
    if not text:
        return []
    tokens = _TOKEN_NUM_RE.findall(text.lower())
    values: List[float] = []
    i = 0
    n = len(tokens)

    def _parse_single_num_token(tok: str) -> Optional[float]:
        neg = False
        if tok.startswith("minus "):
            neg = True
            tok = tok[6:].strip()
        if not tok:
            return None
        # Digits with optional k/m/b suffix
        m = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)(k?)", tok)
        if m:
            num = float(m.group(1).replace(",", ""))
            suf = m.group(2)
            if suf:
                num *= _SUFFIX_SCALES[suf]
            return -num if neg else num
        # Hyphenated compound word like "twenty-one"
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) == 2 and parts[0] in _TENS and parts[1] in _UNITS:
                val = float(_TENS[parts[0]] + _UNITS[parts[1]])
                return -val if neg else val
        if tok in _UNITS:
            val = float(_UNITS[tok])
            return -val if neg else val
        if tok in _TENS:
            val = float(_TENS[tok])
            return -val if neg else val
        return None

    while i < n:
        tok = tokens[i]
        # Handle "minus" as standalone token before a number token
        sign = 1.0
        if tok == "minus" and i + 1 < n:
            nxt_val = _parse_single_num_token(tokens[i + 1])
            if nxt_val is not None:
                sign = -1.0
                i += 1
                tok = tokens[i]
        # Handle leading "-" sign already in raw text like "-196"
        base = _parse_single_num_token(tok)
        if base is not None:
            current = abs(base)
            if base < 0:
                sign = -1.0
            # Check for trailing tens+unit ("twenty one")
            if tok in _TENS and i + 1 < n and tokens[i + 1] in _UNITS and _UNITS[tokens[i + 1]] < 10:
                current += _UNITS[tokens[i + 1]]
                i += 1
            # Consume scale multipliers ("two hundred fifty", "165 million")
            total = 0.0
            consumed_scale = False
            while i + 1 < n:
                nxt = tokens[i + 1]
                if nxt == "hundred":
                    current = (current or 1.0) * 100.0
                    i += 1
                    consumed_scale = True
                    # Optional trailing tens/units after hundred
                    if i + 1 < n and tokens[i + 1] in _TENS:
                        current += _TENS[tokens[i + 1]]
                        i += 1
                        if i + 1 < n and tokens[i + 1] in _UNITS and _UNITS[tokens[i + 1]] < 10:
                            current += _UNITS[tokens[i + 1]]
                            i += 1
                    elif i + 1 < n and tokens[i + 1] in _UNITS and _UNITS[tokens[i + 1]] < 20:
                        current += _UNITS[tokens[i + 1]]
                        i += 1
                elif nxt in _SCALES:
                    total += (current or 1.0) * _SCALES[nxt]
                    current = 0.0
                    i += 1
                    consumed_scale = True
                elif consumed_scale and nxt in _UNITS and _UNITS[nxt] < 20:
                    current += _UNITS[nxt]
                    i += 1
                else:
                    break
            values.append(sign * (total + current))
        elif tok in _SCALES and i + 1 < n:
            # Bare "hundred" / "thousand" / "million" -> skip unless followed by number
            pass
        i += 1

    # Also detect literal negative digit signs like "-196" that _TOKEN_NUM_RE dropped
    for m in re.finditer(r"(?<![a-zA-Z0-9])-\d[\d,]*(?:\.\d+)?", text):
        v = float(m.group(0).replace(",", ""))
        if abs(v) in values:
            values.remove(abs(v))
        values.append(v)

    return values


def _numbers_match(a: float, b: float, rel_tol: float = 1e-4, abs_tol: float = 1e-6) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def has_number_mismatch(context: str, answer: str) -> float:
    """Return 1.0 if `answer` states a numeric value not matched in `context`
    (with spelled-out + scaled number normalization and float tolerance).
    """
    ctx_nums = parse_numbers(context)
    ans_nums = parse_numbers(answer)
    if not ctx_nums or not ans_nums:
        return 0.0
    for av in ans_nums:
        if not any(_numbers_match(av, cv) for cv in ctx_nums):
            return 1.0
    return 0.0


def _clean_entity_span(span: str) -> str:
    s = span.strip(" .,:;!?()[]{}\"'")
    if s.endswith("'s"):
        s = s[:-2]
    words = s.split()
    while words and words[0] in _NON_ENTITY_WORDS:
        words.pop(0)
    while words and words[-1] in _NON_ENTITY_WORDS:
        words.pop()
    return " ".join(words).strip()


def extract_entities(text: str) -> List[str]:
    """Lightweight dependency-free entity extractor filtering discourse starters
    and preserving proper names and acronyms.
    """
    if not text:
        return []
    raw_spans = _CAPITALIZED_SPAN_RE.findall(text) + _ACRONYM_RE.findall(text)
    entities: List[str] = []
    seen = set()
    for sp in raw_spans:
        cleaned = _clean_entity_span(sp)
        if len(cleaned) < 2:
            continue
        if cleaned in _NON_ENTITY_WORDS:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            entities.append(cleaned)
    return entities


def _make_acronym(phrase: str) -> str:
    words = [w for w in re.split(r"[\s\-]+", phrase) if w and w.lower() not in {"of", "the", "and", "in", "for", "to", "a", "an"}]
    if len(words) < 2:
        return ""
    return "".join(w[0].lower() for w in words)


def _entity_matches_context(
    entity: str,
    ctx_entities: Sequence[str],
    ctx_lower: str,
    fuzzy_threshold: float = 0.85,
) -> bool:
    el = entity.lower().strip()
    if not el:
        return True
    # Direct substring or word presence in lowercased context
    if re.search(rf"\b{re.escape(el)}\b", ctx_lower):
        return True
    # Known alias mapping (e.g. "US" <-> "United States", "ISS" <-> "International Space Station")
    if el in _KNOWN_ALIASES and _KNOWN_ALIASES[el] in ctx_lower:
        return True
    for k, full in _KNOWN_ALIASES.items():
        if el == full and re.search(rf"\b{re.escape(k)}\b", ctx_lower):
            return True

    ent_acronym = _make_acronym(el)
    for ce in ctx_entities:
        cel = ce.lower().strip()
        if not cel:
            continue
        # Substring / surname match (only when shorter part is meaningful length)
        if (len(el) >= 4 and el in cel) or (len(cel) >= 4 and cel in el):
            return True
        # Dynamic acronym match ("UN" <-> "United Nations")
        if len(el) >= 2 and el.isalpha() and el == _make_acronym(cel):
            return True
        if ent_acronym and cel == ent_acronym:
            return True
        # Fuzzy alias similarity
        if difflib.SequenceMatcher(None, el, cel).ratio() >= fuzzy_threshold:
            return True
        # Compare individual tokens for multi-word names (e.g., "Christiaan Barnard" vs "Barnard")
        el_toks = [t for t in el.split() if len(t) >= 4]
        cel_toks = [t for t in cel.split() if len(t) >= 4]
        if el_toks and cel_toks and all(
            any(difflib.SequenceMatcher(None, et, ct).ratio() >= fuzzy_threshold for ct in cel_toks)
            for et in el_toks
        ):
            return True
    return False


def has_entity_mismatch(context: str, answer_or_question: str, fuzzy_threshold: float = 0.85) -> float:
    """Return 1.0 if `answer_or_question` mentions a proper entity not matched
    in `context` via exact, alias, acronym, or fuzzy matching.
    """
    ctx_entities = extract_entities(context)
    target_entities = extract_entities(answer_or_question)
    if not ctx_entities or not target_entities:
        return 0.0
    ctx_lower = (context or "").lower()
    for ent in target_entities:
        if not _entity_matches_context(ent, ctx_entities, ctx_lower, fuzzy_threshold=fuzzy_threshold):
            return 1.0
    return 0.0


class HeuristicSignal:
    """Deterministic, rule-based features catching surface-level red flags."""

    @staticmethod
    def score_batch(
        contexts: Sequence[str],
        answers: Sequence[str],
    ) -> np.ndarray:
        """Return array of shape (n, 5): [negation_flip, number_mismatch,
        entity_mismatch, missing_context, trigger_phrase], all in {0, 1}.
        """
        n = len(answers)
        out = np.zeros((n, 5), dtype=np.float32)
        for i, (ctx, ans) in enumerate(zip(contexts, answers)):
            ctx = ctx or ""
            ans = ans or ""
            negation_flip = float(_has_negation(ctx) != _has_negation(ans))
            number_mismatch = has_number_mismatch(ctx, ans)
            entity_mismatch = has_entity_mismatch(ctx, ans)
            missing_context = float(len(ctx.strip()) == 0)
            trigger_phrase = float(bool(_TRIGGER_RE.search(ans)))
            out[i] = [negation_flip, number_mismatch, entity_mismatch, missing_context, trigger_phrase]
        return out

    @staticmethod
    def question_entity_mismatch(
        contexts: Sequence[str],
        questions: Optional[Sequence[Optional[str]]],
    ) -> np.ndarray:
        """Return entity mismatch between `context` and `question` (0.0 if absent)."""
        n = len(contexts)
        if questions is None:
            return np.zeros(n, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for i, (ctx, q) in enumerate(zip(contexts, questions)):
            qs = (q or "").strip()
            if qs:
                out[i] = has_entity_mismatch(ctx or "", qs)
        return out

    @staticmethod
    def answer_len_ratio(contexts: Sequence[str], answers: Sequence[str]) -> np.ndarray:
        """Smooth length ratio `ans_len / (ans_len + ctx_len)` strictly in [0, 1]."""
        out = np.zeros(len(answers), dtype=np.float32)
        for i, (ctx, ans) in enumerate(zip(contexts, answers)):
            ctx_len = len((ctx or "").split())
            ans_len = len((ans or "").split())
            denom = ans_len + ctx_len
            out[i] = float(ans_len / denom) if denom > 0 else 0.0
        return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Feature fusion
# --------------------------------------------------------------------------- #

@dataclass
class VerifierConfig:
    """Bundled config needed to reconstruct signal objects at inference time."""

    nli_model: str
    embed_model: str
    max_seq_len: int = 256
    nli_batch_size: int = 32
    embed_batch_size: int = 64
    classifier: str = "auto"
    default_threshold: float = 0.5
    triage_low_target_npv: float = 0.90
    triage_high_target_prec: float = 0.90
    pgd_eps: float = 0.15
    pgd_steps: int = 7
    pgd_alpha: float = 0.04
    max_context_nli_pairs: int = 6
    max_answer_sentences: int = 5
    sanitize_inputs: bool = True


class FeatureBuilder:
    """Builds the 15-feature fused matrix strictly bounded in [0.0, 1.0]."""

    def __init__(self, cfg: VerifierConfig):
        self.cfg = cfg
        self.nli = NLISignal(cfg.nli_model, cfg.max_seq_len, cfg.nli_batch_size)
        self.consistency = ConsistencySignal(cfg.embed_model, cfg.embed_batch_size)

    def _clean(self, text: Optional[str]) -> str:
        s = text or ""
        if self.cfg.sanitize_inputs:
            return sanitize_text(s, strip_invisible=True, normalize_homoglyphs=True)
        return re.sub(r"\s+", " ", s).strip()

    def build(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        questions: Optional[Sequence[Optional[str]]] = None,
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
    ) -> pd.DataFrame:
        ctx_clean = [self._clean(c) for c in contexts]
        ans_clean = [self._clean(a) for a in answers]
        q_clean = [self._clean(q) for q in questions] if questions is not None else None

        nli_scores = self.nli.score_batch(
            ctx_clean, ans_clean, max_answer_sentences=self.cfg.max_answer_sentences
        )
        nli_risk = np.clip(nli_scores[:, 2] + 0.5 * nli_scores[:, 1], 0.0, 1.0)

        consistency_scores = self.consistency.score_batch(
            ctx_clean, ans_clean, sampled_generations
        )

        heur = HeuristicSignal.score_batch(ctx_clean, ans_clean)
        len_ratio = HeuristicSignal.answer_len_ratio(ctx_clean, ans_clean)

        ctx_self_contra = self.nli.score_context_self_contradiction(
            ctx_clean, max_pairs=self.cfg.max_context_nli_pairs
        )
        q_ctx_contra = self.nli.score_question_context(ctx_clean, q_clean)
        q_ent_mismatch = HeuristicSignal.question_entity_mismatch(ctx_clean, q_clean)

        feats = np.concatenate(
            [
                nli_scores,                          # 0..2
                nli_risk.reshape(-1, 1),             # 3
                consistency_scores,                  # 4..5
                heur,                                # 6..10
                len_ratio.reshape(-1, 1),            # 11
                ctx_self_contra.reshape(-1, 1),      # 12
                q_ctx_contra.reshape(-1, 1),         # 13
                q_ent_mismatch.reshape(-1, 1),       # 14
            ],
            axis=1,
        )
        feats = np.clip(np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return pd.DataFrame(feats, columns=FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# Calibration, Threshold Tuning & Meta-Verifier
# --------------------------------------------------------------------------- #

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def tune_thresholds(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_npv: float = 0.90,
    target_prec: float = 0.90,
) -> Dict[str, float]:
    """Tune binary F1 threshold and 3-tier HITL triage band (t_low, t_high)
    strictly on validation labels/probabilities.
    """
    y_val = np.asarray(y_val, dtype=int)
    val_probs = np.asarray(val_probs, dtype=np.float64)
    grid = np.linspace(0.05, 0.95, 91)

    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = float(f1), round(float(t), 2)

    # t_low: highest threshold <= best_t maintaining val NPV >= target_npv
    t_low = max(0.05, round(best_t - 0.15, 2))
    for t in grid:
        if t > best_t:
            break
        neg_mask = val_probs < t
        if neg_mask.mean() >= 0.10:
            npv = float(np.mean(y_val[neg_mask] == 0))
            if npv >= target_npv:
                t_low = round(float(t), 2)

    # t_high: lowest threshold >= best_t maintaining val precision >= target_prec
    t_high = min(0.95, round(best_t + 0.15, 2))
    for t in grid:
        if t < best_t:
            continue
        pos_mask = val_probs >= t
        if pos_mask.mean() >= 0.10:
            prec = float(np.mean(y_val[pos_mask] == 1))
            if prec >= target_prec:
                t_high = round(float(t), 2)
                break

    if t_low > best_t:
        t_low = best_t
    if t_high < best_t:
        t_high = best_t

    return {
        "threshold": best_t,
        "t_low": t_low,
        "t_high": t_high,
        "val_f1": best_f1,
    }


def _candidate_specs(seed: int) -> List[Tuple[str, object]]:
    return [
        ("logreg_C0.1", LogisticRegression(C=0.1, max_iter=2000, random_state=seed, class_weight="balanced")),
        ("logreg_C1.0", LogisticRegression(C=1.0, max_iter=2000, random_state=seed, class_weight="balanced")),
        ("logreg_C5.0", LogisticRegression(C=5.0, max_iter=2000, random_state=seed, class_weight="balanced")),
        ("hgb_d3_lr0.05", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, l2_regularization=1.0, random_state=seed)),
        ("hgb_d4_lr0.05", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, l2_regularization=1.0, random_state=seed)),
        ("hgb_d4_lr0.10", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.10, l2_regularization=1.0, random_state=seed)),
        ("gb_d3_lr0.05", GradientBoostingClassifier(max_depth=3, learning_rate=0.05, n_estimators=150, random_state=seed)),
    ]


class MetaVerifier:
    """Calibrated meta-classifier fusing all local verification signals into a
    hallucination probability and 3-tier HITL triage verdict.
    """

    def __init__(self, cfg: VerifierConfig):
        self.cfg = cfg
        self.feature_builder = FeatureBuilder(cfg)
        self.scaler = StandardScaler()
        self.classifier = self._build_classifier(cfg.classifier)
        self.threshold = cfg.default_threshold
        self.t_low = max(0.05, round(cfg.default_threshold - 0.15, 2))
        self.t_high = min(0.95, round(cfg.default_threshold + 0.15, 2))
        self.feature_names = FEATURE_NAMES
        self._fitted_feature_subset = list(FEATURE_NAMES)
        self.metadata: Dict = {}
        self.is_fitted = False

    @staticmethod
    def _build_classifier(kind: str, calibrator: str = "sigmoid", seed: int = 42):
        if kind == "hgb":
            base = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, l2_regularization=1.0, random_state=seed)
        elif kind == "gb":
            base = GradientBoostingClassifier(max_depth=3, learning_rate=0.05, n_estimators=150, random_state=seed)
        else:
            base = LogisticRegression(C=1.0, max_iter=2000, random_state=seed, class_weight="balanced")
        return CalibratedClassifierCV(base, method=calibrator, cv=3)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_subset: Optional[List[str]] = None,
        train_features: Optional[pd.DataFrame] = None,
        val_features: Optional[pd.DataFrame] = None,
        benchmark_candidates: bool = False,
        seed: int = 42,
    ) -> Dict:
        """Fit scaler + calibrated classifier on train_df, tune threshold and
        HITL triage band strictly on val_df. Never accesses test.csv.
        """
        feature_subset = list(feature_subset or self.feature_names)
        train_q = train_df["question"].tolist() if "question" in train_df.columns else None
        val_q = val_df["question"].tolist() if "question" in val_df.columns else None

        train_feats = (
            train_features
            if train_features is not None
            else self.feature_builder.build(train_df["context"], train_df["answer"], questions=train_q)
        )
        val_feats = (
            val_features
            if val_features is not None
            else self.feature_builder.build(val_df["context"], val_df["answer"], questions=val_q)
        )

        X_train = train_feats[feature_subset].values
        X_val = val_feats[feature_subset].values
        y_train = train_df["label"].astype(int).values
        y_val = val_df["label"].astype(int).values

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        benchmark_table: List[dict] = []
        chosen_model_name = self.cfg.classifier
        chosen_calibrator = "sigmoid"

        if benchmark_candidates or self.cfg.classifier == "auto":
            best_key = (-1.0, -1.0, -1.0)
            best_clf = None
            best_tuned = None
            best_probs = None
            for model_name, base_est in _candidate_specs(seed):
                for cal_name in ("sigmoid", "isotonic"):
                    clf = CalibratedClassifierCV(base_est, method=cal_name, cv=3)
                    clf.fit(X_train_scaled, y_train)
                    probs = clf.predict_proba(X_val_scaled)[:, 1]
                    tuned = tune_thresholds(
                        y_val, probs,
                        target_npv=self.cfg.triage_low_target_npv,
                        target_prec=self.cfg.triage_high_target_prec,
                    )
                    auc = float(roc_auc_score(y_val, probs))
                    brier = float(brier_score_loss(y_val, probs))
                    ece = compute_ece(y_val, probs)
                    preds = (probs >= tuned["threshold"]).astype(int)
                    row = {
                        "model": model_name,
                        "calibrator": cal_name,
                        "val_roc_auc": round(auc, 5),
                        "val_f1": round(tuned["val_f1"], 5),
                        "val_precision": round(float(precision_score(y_val, preds, zero_division=0)), 5),
                        "val_recall": round(float(recall_score(y_val, preds, zero_division=0)), 5),
                        "val_brier": round(brier, 5),
                        "val_ece": round(ece, 5),
                        "threshold": tuned["threshold"],
                        "t_low": tuned["t_low"],
                        "t_high": tuned["t_high"],
                    }
                    benchmark_table.append(row)
                    # Prefer higher val ROC-AUC, then higher val F1, then lower Brier
                    key = (auc, tuned["val_f1"], -brier)
                    if key > best_key:
                        best_key = key
                        best_clf = clf
                        best_tuned = tuned
                        best_probs = probs
                        chosen_model_name = model_name
                        chosen_calibrator = cal_name
            self.classifier = best_clf
            tuned = best_tuned
            val_probs = best_probs
        else:
            self.classifier = self._build_classifier(self.cfg.classifier, calibrator="sigmoid", seed=seed)
            self.classifier.fit(X_train_scaled, y_train)
            val_probs = self.classifier.predict_proba(X_val_scaled)[:, 1]
            tuned = tune_thresholds(
                y_val, val_probs,
                target_npv=self.cfg.triage_low_target_npv,
                target_prec=self.cfg.triage_high_target_prec,
            )

        self.threshold = float(tuned["threshold"])
        self.t_low = float(tuned["t_low"])
        self.t_high = float(tuned["t_high"])
        self._fitted_feature_subset = feature_subset
        self.is_fitted = True

        val_preds = (val_probs >= self.threshold).astype(int)
        result = {
            "model_name": chosen_model_name,
            "calibrator_name": chosen_calibrator,
            "val_f1": float(tuned["val_f1"]),
            "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
            "val_precision": float(precision_score(y_val, val_preds, zero_division=0)),
            "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
            "val_brier": float(brier_score_loss(y_val, val_probs)),
            "val_ece": compute_ece(y_val, val_probs),
            "threshold": self.threshold,
            "t_low": self.t_low,
            "t_high": self.t_high,
        }
        if benchmark_table:
            result["benchmark_table"] = sorted(
                benchmark_table, key=lambda r: (r["val_roc_auc"], r["val_f1"], -r["val_brier"]), reverse=True
            )
        logger.info(
            "Fit complete (%s + %s). Val F1=%.4f, AUC=%.4f, Brier=%.4f, ECE=%.4f, thr=%.2f [t_low=%.2f, t_high=%.2f]",
            chosen_model_name, chosen_calibrator,
            result["val_f1"], result["val_roc_auc"], result["val_brier"], result["val_ece"],
            self.threshold, self.t_low, self.t_high,
        )
        return result

    def predict_proba(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        questions: Optional[Sequence[Optional[str]]] = None,
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
        feature_subset: Optional[List[str]] = None,
        features: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """Predict hallucination probability for a batch. Backward-compatible
        when `questions=None`.
        """
        if not self.is_fitted:
            raise RuntimeError("MetaVerifier must be fit (or loaded) before predicting.")
        feature_subset = feature_subset or getattr(self, "_fitted_feature_subset", self.feature_names)
        feats = (
            features
            if features is not None
            else self.feature_builder.build(
                contexts, answers, questions=questions, sampled_generations=sampled_generations
            )
        )
        X = feats[feature_subset].values
        X_scaled = self.scaler.transform(X)
        probs = self.classifier.predict_proba(X_scaled)[:, 1]
        return np.clip(probs, 0.0, 1.0), feats

    def predict(
        self,
        contexts: Sequence[str],
        answers: Sequence[str],
        questions: Optional[Sequence[Optional[str]]] = None,
        threshold: Optional[float] = None,
        sampled_generations: Optional[Sequence[Optional[Sequence[str]]]] = None,
        features: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Predict binary labels, probabilities, and raw features."""
        t = threshold if threshold is not None else self.threshold
        probs, feats = self.predict_proba(
            contexts, answers, questions=questions,
            sampled_generations=sampled_generations, features=features,
        )
        preds = (probs >= t).astype(int)
        return preds, probs, feats

    def predict_triage(
        self,
        probs: Sequence[float],
        t_low: Optional[float] = None,
        t_high: Optional[float] = None,
    ) -> List[str]:
        """Map probabilities to 3-tier HITL triage labels."""
        lo = self.t_low if t_low is None else float(t_low)
        hi = self.t_high if t_high is None else float(t_high)
        out: List[str] = []
        for p in probs:
            pf = float(p)
            if pf < lo:
                out.append("GROUNDED")
            elif pf >= hi:
                out.append("FLAGGED")
            else:
                out.append("REVIEW")
        return out

    def explain_contributions(self, feats_row: pd.Series) -> Dict[str, float]:
        """Estimate per-feature linear log-odds contributions when the underlying
        model is LogisticRegression; returns standardized feature deviations otherwise.
        """
        subset = getattr(self, "_fitted_feature_subset", self.feature_names)
        x = np.array([float(feats_row[f]) for f in subset], dtype=np.float64).reshape(1, -1)
        xs = self.scaler.transform(x)[0]
        try:
            from robust_train import extract_linear_params
            w, _ = extract_linear_params(self.classifier)
            return {f: float(w[i] * xs[i]) for i, f in enumerate(subset)}
        except ValueError:
            return {f: float(xs[i]) for i, f in enumerate(subset)}

    def save(self, path: str) -> None:
        ensure_dir(str(Path(path).parent))
        joblib.dump(
            {
                "scaler": self.scaler,
                "classifier": self.classifier,
                "threshold": self.threshold,
                "t_low": self.t_low,
                "t_high": self.t_high,
                "feature_subset": getattr(self, "_fitted_feature_subset", self.feature_names),
                "cfg": vars(self.cfg),
                "metadata": self.metadata,
            },
            path,
        )
        logger.info("Saved trained verifier to %s", path)

    @classmethod
    def load(cls, path: str) -> "MetaVerifier":
        blob = joblib.load(path)
        cfg = blob["cfg"]
        obj = cls(cfg if isinstance(cfg, VerifierConfig) else VerifierConfig(**cfg))
        obj.scaler = blob["scaler"]
        obj.classifier = blob["classifier"]
        obj.threshold = float(blob["threshold"])
        obj.t_low = float(blob.get("t_low", max(0.05, round(obj.threshold - 0.15, 2))))
        obj.t_high = float(blob.get("t_high", min(0.95, round(obj.threshold + 0.15, 2))))
        obj._fitted_feature_subset = list(blob["feature_subset"])
        obj.metadata = dict(blob.get("metadata", {}))
        obj.is_fitted = True
        return obj


# --------------------------------------------------------------------------- #
# Helpers for caching & leakage checks before training
# --------------------------------------------------------------------------- #

def assert_train_val_zero_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Hard zero-leakage gate executed before fitting."""
    base = lambda s: set(s.astype(str).str.rsplit("_", n=1).str[0])
    cq = lambda d: set(
        zip(
            d["context"].fillna("").str.lower().str.strip(),
            d["question"].fillna("").str.lower().str.strip(),
        )
    )
    seed_b = lambda d: base(d.loc[d["source"] == "synthetic_seed", "id"])
    assert not (base(train_df["id"]) & base(val_df["id"])), "base_id leakage between train and val!"
    assert not (cq(train_df) & cq(val_df)), "(context, question) leakage between train and val!"
    assert not (seed_b(train_df) & seed_b(val_df)), "synthetic_seed leakage between train and val!"
    logger.info("Zero-leakage train/val check PASSED.")


def build_features_cached(
    builder: FeatureBuilder,
    df: pd.DataFrame,
    tag: str,
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Compute features for a DataFrame, optionally caching by content hash."""
    questions = df["question"].tolist() if "question" in df.columns else None
    if cache_dir:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        h.update(f"{builder.cfg.nli_model}|{builder.cfg.embed_model}|{builder.cfg.max_seq_len}|".encode())
        h.update(f"{builder.cfg.max_context_nli_pairs}|{builder.cfg.max_answer_sentences}|{builder.cfg.sanitize_inputs}|".encode())
        h.update("|".join(FEATURE_NAMES).encode())
        h.update(pd.util.hash_pandas_object(df[["context", "answer"]].fillna("")).values.tobytes())
        if questions is not None:
            h.update("||Q||".join(str(x) for x in questions).encode("utf-8", errors="ignore"))
        cache_path = cdir / f"{tag}_{h.hexdigest()[:16]}.parquet"
        if cache_path.exists():
            logger.info("Loaded cached features for '%s' from %s", tag, cache_path)
            return pd.read_parquet(cache_path)
        feats = builder.build(df["context"].fillna(""), df["answer"].fillna(""), questions=questions)
        feats.to_parquet(cache_path, index=False)
        logger.info("Cached features for '%s' to %s", tag, cache_path)
        return feats
    return builder.build(df["context"].fillna(""), df["answer"].fillna(""), questions=questions)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _config_from_dict(cfg_dict: dict) -> VerifierConfig:
    vc = cfg_dict["verifier"]
    return VerifierConfig(
        nli_model=cfg_dict["models"]["nli_model"],
        embed_model=cfg_dict["models"]["embed_model"],
        max_seq_len=vc["max_seq_len"],
        nli_batch_size=vc["nli_batch_size"],
        embed_batch_size=vc["embed_batch_size"],
        classifier=vc["classifier"],
        default_threshold=vc["default_threshold"],
        triage_low_target_npv=vc.get("triage_low_target_npv", 0.90),
        triage_high_target_prec=vc.get("triage_high_target_prec", 0.90),
        pgd_eps=vc.get("pgd_eps", 0.15),
        pgd_steps=vc.get("pgd_steps", 7),
        pgd_alpha=vc.get("pgd_alpha", 0.04),
        max_context_nli_pairs=vc.get("max_context_nli_pairs", 6),
        max_answer_sentences=vc.get("max_answer_sentences", 5),
        sanitize_inputs=vc.get("sanitize_inputs", True),
    )


def main() -> None:
    """CLI entry point: trains strictly on train.csv / val.csv (never reads test.csv)."""
    parser = argparse.ArgumentParser(description="Train the Phase 2 multi-signal verifier (val-only tuning).")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model_out", type=str, default="models/meta_classifier.joblib")
    parser.add_argument("--val_report_out", type=str, default=None, help="Optional JSON summary path (val-only).")
    parser.add_argument("--cache_dir", type=str, default=None, help="Optional feature cache directory.")
    parser.add_argument("--run_lofo", action="store_true", help="Run isolated LOFO diagnostic on adversarial_test.csv.")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    seed = int(cfg_dict["seed"])
    set_global_seed(seed)

    if args.train:
        train_path = f"{args.data_dir}/train.csv"
        val_path = f"{args.data_dir}/val.csv"
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        assert_train_val_zero_leakage(train_df, val_df)

        vcfg = _config_from_dict(cfg_dict)
        verifier = MetaVerifier(vcfg)
        train_feats = build_features_cached(verifier.feature_builder, train_df, "train", args.cache_dir)
        val_feats = build_features_cached(verifier.feature_builder, val_df, "val", args.cache_dir)

        assert ((train_feats.values >= 0.0) & (train_feats.values <= 1.0)).all(), "train_feats out of [0,1]!"
        assert ((val_feats.values >= 0.0) & (val_feats.values <= 1.0)).all(), "val_feats out of [0,1]!"

        fit_res = verifier.fit(
            train_df, val_df,
            train_features=train_feats,
            val_features=val_feats,
            benchmark_candidates=(vcfg.classifier == "auto"),
            seed=seed,
        )

        # Phase 2 val-only signal ablation (no test.csv read)
        from robust_train import compare_adversarial_training, compute_scaled_bounds, run_leave_one_family_out

        signal_groups = {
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
        val_ablation = []
        for stage, cols in signal_groups.items():
            sub_cfg = VerifierConfig(**{**vars(vcfg), "classifier": "logreg"})
            sv = MetaVerifier(sub_cfg)
            sv.feature_builder = verifier.feature_builder
            sr = sv.fit(train_df, val_df, feature_subset=cols, train_features=train_feats, val_features=val_feats, seed=seed)
            val_ablation.append({
                "stage": stage,
                "n_features": len(cols),
                "val_f1": round(sr["val_f1"], 5),
                "val_roc_auc": round(sr["val_roc_auc"], 5),
                "val_brier": round(sr["val_brier"], 5),
                "val_ece": round(sr["val_ece"], 5),
                "threshold": sr["threshold"],
            })

        # Feature-space FGSM / PGD adversarial training comparison (strictly train/val)
        lin_scaler = StandardScaler()
        X_tr_s = lin_scaler.fit_transform(train_feats[FEATURE_NAMES].values)
        X_va_s = lin_scaler.transform(val_feats[FEATURE_NAMES].values)
        bounds = compute_scaled_bounds(lin_scaler, len(FEATURE_NAMES))
        robust_cmp = compare_adversarial_training(
            X_tr_s, train_df["label"].astype(int).values,
            X_va_s, val_df["label"].astype(int).values,
            bounds=bounds,
            eps_list=(0.05, 0.10, 0.15, 0.20),
            train_eps=vcfg.pgd_eps,
            pgd_alpha=vcfg.pgd_alpha,
            pgd_steps=vcfg.pgd_steps,
            seed=seed,
        )

        lofo_summary = {}
        if args.run_lofo:
            adv_path = f"{args.data_dir}/adversarial_test.csv"
            if Path(adv_path).exists():
                adv_df = pd.read_csv(adv_path)
                adv_feats = build_features_cached(verifier.feature_builder, adv_df, "adv", args.cache_dir)
                lofo_summary = run_leave_one_family_out(
                    train_feats, train_df["label"].astype(int).values,
                    adv_df, adv_feats, FEATURE_NAMES, seed=seed,
                )

        # LogReg standardized feature weights for interpretability (diagnostic view)
        lr_diag = LogisticRegression(C=1.0, max_iter=2000, random_state=seed, class_weight="balanced")
        lr_diag.fit(X_tr_s, train_df["label"].astype(int).values)
        logreg_weights = {f: round(float(lr_diag.coef_[0][i]), 4) for i, f in enumerate(FEATURE_NAMES)}

        verifier.metadata = {
            "git_commit": get_git_commit(),
            "seed": seed,
            "train_sha256": sha256_file(train_path),
            "val_sha256": sha256_file(val_path),
            "model_name": fit_res["model_name"],
            "calibrator_name": fit_res["calibrator_name"],
            "val_metrics": {k: v for k, v in fit_res.items() if k != "benchmark_table"},
            "benchmark_table": fit_res.get("benchmark_table", []),
            "val_signal_ablation": val_ablation,
            "logreg_std_weights": logreg_weights,
            "robust_comparison": robust_cmp,
            "lofo_summary": lofo_summary,
        }
        verifier.save(args.model_out)

        if args.val_report_out:
            save_json(verifier.metadata, args.val_report_out)
            logger.info("Saved Phase 2 validation summary to %s", args.val_report_out)

        logger.info("Training metadata saved. Best model=%s (%s), threshold=%.2f, t_low=%.2f, t_high=%.2f",
                    fit_res["model_name"], fit_res["calibrator_name"],
                    verifier.threshold, verifier.t_low, verifier.t_high)


if __name__ == "__main__":
    main()
