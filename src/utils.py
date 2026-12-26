"""
utils.py
Shared helpers used across data_prep.py, verifier.py, evaluate.py and app.py:
deterministic seeding, text normalization, safe batching, and JSON/CSV I/O.
"""

from __future__ import annotations

import json
import os
import random
import re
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
    """Load the project YAML config into a plain dict.

    Args:
        config_path: Path to config.yaml, relative to the repo root.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        # Fall back to a path relative to this file's repo root, so the
        # module works whether invoked from repo root or from src/.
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
    """Seed every RNG we touch (python, numpy, torch if present) for
    reproducible splits, sampling and training.

    Args:
        seed: Integer seed applied to all RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # local import: torch is optional at import time for utils.py

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Use a few CPU threads by default (torch can otherwise pick just one
        # on some Windows setups, making NLI inference unnecessarily slow).
        if torch.cuda.is_available():
            pass
        else:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        # Deterministic kernels where available; fine on CPU/T4 for this scale.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Text normalization
# --------------------------------------------------------------------------- #

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize whitespace and unicode form of a string for consistent
    downstream tokenization/comparison.

    Args:
        text: Raw input string.

    Returns:
        Normalized string: NFKC unicode form, trimmed, single-spaced.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def truncate_words(text: str, max_words: int = 220) -> str:
    """Truncate text to a maximum word count to keep CPU inference fast.

    Args:
        text: Input string.
        max_words: Maximum number of whitespace-delimited tokens to keep.

    Returns:
        Possibly-truncated string.
    """
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #

def batched(items: Sequence[T], batch_size: int) -> Iterator[List[T]]:
    """Yield successive batches from a sequence.

    Args:
        items: Any indexable sequence.
        batch_size: Positive batch size.

    Yields:
        Lists of length <= batch_size.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #

def ensure_dir(path: str) -> Path:
    """Create a directory (and parents) if it doesn't exist.

    Args:
        path: Directory path.

    Returns:
        The Path object for the directory.
    """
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
    """Chunk an arbitrary iterable (not necessarily indexable) into lists."""
    chunk: List[T] = []
    for item in it:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
