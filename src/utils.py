"""Small helpers used by every module: logging, random seeds, file read/write.

All CSV files are written as UTF-8 *with BOM* ("utf-8-sig"). The BOM is an
invisible mark at the start of the file that makes Microsoft Excel show
Amharic letters correctly instead of broken symbols.
"""
from __future__ import annotations

import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

CSV_ENCODING = "utf-8-sig"
LOGGER_NAME = "ethio"

# Columns that look like numbers but must stay text (IDs can be "1e5", "007").
_ID_COLUMNS = ("comment_id", "video_id", "parent_id", "channel_id", "video_category_id")
# Text columns that can be completely empty (e.g. "label" before anyone has
# labelled). pandas would read an all-empty column as numbers (float), and
# filling it with "" then fails in newer pandas versions.
_TEXT_COLUMNS = ("text", "text_embed", "text_tokens", "text_stem", "text_tfidf",
                 "label", "note", "notes", "true_language",
                 "source_type", "about_match", "about_terms", "about_institute")


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create the project logger (prints to the screen and writes to a file).

    Safe to call many times (for example when a notebook cell is re-run):
    old handlers are removed first, so each message is printed only once.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    screen = logging.StreamHandler(sys.stdout)
    screen.setFormatter(fmt)
    logger.addHandler(screen)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        to_file = logging.FileHandler(log_file, encoding="utf-8")
        to_file.setFormatter(fmt)
        logger.addHandler(to_file)
    return logger


def get_logger(module: str) -> logging.Logger:
    """Return a child logger, e.g. ``get_logger("collect")`` -> ``ethio.collect``."""
    return logging.getLogger(f"{LOGGER_NAME}.{module}")


def set_seed(seed: int) -> None:
    """Fix the random seed everywhere so results repeat exactly."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # only installed from the embedding step onwards

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def utc_now() -> str:
    """Current time in UTC as text, e.g. ``2026-11-28T14:03:55Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a table to CSV (UTF-8 with BOM, no index column)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=CSV_ENCODING)
    return path


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV written by :func:`save_csv`.

    ``keep_default_na=False`` is important for text data: without it pandas
    turns real comments such as "NA", "null" or "None" into missing values.
    Only truly empty cells become missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    header = pd.read_csv(path, encoding=CSV_ENCODING, nrows=0)
    dtypes = {c: str for c in _ID_COLUMNS + _TEXT_COLUMNS if c in header.columns}
    return pd.read_csv(path, encoding=CSV_ENCODING, dtype=dtypes, keep_default_na=False, na_values=[""])


def video_url(video_id: str) -> str:
    """Public watch link of a YouTube video."""
    return f"https://www.youtube.com/watch?v={video_id}"


def add_video_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the ``video_url`` column where it is missing (raw files saved before it existed)."""
    out = df.copy()
    current = out["video_url"] if "video_url" in out.columns else pd.Series("", index=out.index, dtype=object)
    missing = current.isna() | (current.astype(str).str.strip() == "")
    out["video_url"] = current.where(~missing, out["video_id"].astype(str).map(video_url))
    return out


def save_json(obj: Any, path: str | Path) -> Path:
    """Write a dictionary to a readable JSON file (Amharic kept as letters)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    return path
