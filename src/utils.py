"""
utils.py
Shared helpers used across data_prep.py, verifier.py, robust_train.py,
evaluate.py, and app.py: deterministic seeding, Unicode sanitization,
sentence splitting, text normalization, safe batching, provenance hashing,
and JSON/CSV I/O.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Sequence, TypeVar

import numpy as np
import pandas as pd
import yaml

T = TypeVar("T")

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def load_config(config_path: str = "config.yaml") -> dict:
    """Load the project YAML config into a plain dict."""
    path = Path(config_path)
    if not path.exists():
        candidate = Path(__file__).resolve().parent.parent / "config.yaml"
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(
                f"Could not find config.yaml at '{config_path}' or '{candidate}'."
            )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #

def set_global_seed(seed: int = 42) -> None:
    """Seed every RNG we touch (python, numpy, torch if present)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if not torch.cuda.is_available():
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Text sanitization, normalization & sentence splitting
# --------------------------------------------------------------------------- #

_WHITESPACE_RE = re.compile(r"\s+")

# Common zero-width, directional-override, soft-hyphen, and tag characters.
_INVISIBLE_RE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufeff\uffa0]"
)

# Deterministic Cyrillic / Greek / typographic confusable-to-ASCII mapping.
_HOMOGLYPH_MAP = str.maketrans(
    {
        # Cyrillic lowercase
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
        "\u0458": "j", "\u0455": "s", "\u04cf": "l", "\u043d": "h",
        "\u0454": "e", "\u0432": "b", "\u043a": "k", "\u043c": "m",
        "\u0442": "t",
        # Cyrillic uppercase
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
        "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
        "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I",
        "\u0405": "S", "\u0408": "J",
        # Greek confusables
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X",
        "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
        "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c5": "u",
        "\u03c7": "x",
        # Typographic quotes / dashes / minus sign
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": "-", "\u2212": "-",
        "\u2026": "...",
    }
)

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|No|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K|D\.C)\.$",
    re.IGNORECASE,
)

# Split on standard sentence punctuation followed by whitespace + capital/quote/bracket,
# OR on concatenated sentences seen in HaluEval (e.g., "1971.George", "actor.Wang").
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'\(\[]?[A-Z])")
_CONCAT_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9\"\)])\.(?=[A-Z][a-z])")


def sanitize_text(
    text: str,
    strip_invisible: bool = True,
    normalize_homoglyphs: bool = True,
) -> str:
    """Deterministic pre-verification sanitizer defending against Unicode
    obfuscation (zero-width chars, bidi controls, fullwidth/math forms,
    Cyrillic/Greek homoglyphs) and irregular whitespace.
    """
    if not isinstance(text, str):
        return ""
    if strip_invisible:
        text = _INVISIBLE_RE.sub("", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = unicodedata.normalize("NFKC", text)
    if normalize_homoglyphs:
        text = text.translate(_HOMOGLYPH_MAP)
    if strip_invisible:
        text = _INVISIBLE_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_text(text: str) -> str:
    """Sanitize and normalize whitespace/Unicode form of a string."""
    return sanitize_text(text, strip_invisible=True, normalize_homoglyphs=True)


def split_sentences(text: str, min_len: int = 8) -> List[str]:
    """Split text into sentences deterministically while preserving common
    abbreviations and handling concatenated Wikipedia sentences (e.g. '1971.George').
    """
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip())
    if not cleaned:
        return []
    # Insert space in unambiguous concatenated sentence boundaries (e.g. "1971.George")
    # while skipping single-letter initials and U.S./D.C. style acronyms.
    cleaned = _CONCAT_BOUNDARY_RE.sub(". ", cleaned)
    parts = _SENT_BOUNDARY_RE.split(cleaned)
    merged: List[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    filtered = [s for s in merged if len(s) >= min_len]
    return filtered if filtered else [cleaned]


def truncate_words(text: str, max_words: int = 220) -> str:
    """Truncate text to a maximum word count to keep CPU inference fast."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #

def sha256_file(path: str) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    """Return current short git HEAD SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #

def batched(items: Sequence[T], batch_size: int) -> Iterator[List[T]]:
    """Yield successive batches from a sequence."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #

def ensure_dir(path: str) -> Path:
    """Create a directory (and parents) if it doesn't exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str, indent: int = 2) -> None:
    """Write a JSON-serializable object to disk, creating parent dirs."""
    p = Path(path)
    ensure_dir(str(p.parent))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=str)


def load_json(path: str) -> Any:
    """Load a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataframe(df: pd.DataFrame, path: str) -> None:
    """Save a DataFrame to CSV (parent dirs created as needed), no index column."""
    p = Path(path)
    ensure_dir(str(p.parent))
    df.to_csv(p, index=False)


def load_dataframe(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(path)


def chunk_iterable(it: Iterable[T], size: int) -> Iterator[List[T]]:
    """Chunk an arbitrary iterable into lists."""
    chunk: List[T] = []
    for item in it:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
