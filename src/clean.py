"""Stage 2 - remove empty rows, spam, irrelevant content and duplicates.

Takes in : the raw table (data/raw/comments_raw.csv). It is never changed.
Returns  : (clean table, report table). The report counts how many rows
           each rule removed, which documents the cleaning for the report.

Rules are applied in a fixed order and every removed row is counted once,
under the first rule that removed it.

Design decisions
----------------
* Emoji-only comments are KEPT here. They carry sentiment (for example
  "👏👏"), so deleting them as "noise" would bias the data. The language
  stage labels them ``emoji_only`` and they are reported separately.
* Spam rules are simple and transparent (links, phone numbers, promotion
  phrases, one character repeated). A learned spam filter would need labels.
* Duplicates are found on a *comparison key* (lower case, no punctuation,
  no extra spaces), so "ጎበዝ!!" and "ጎበዝ" count as the same text.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

from .textutils import (
    ETHIOPIC_PUNCT_RE,
    PHONE_RE,
    URL_RE,
    collapse_whitespace,
    count_scripts,
)
from .utils import add_video_urls, get_logger

logger = get_logger("clean")

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def comparison_key(text: str) -> str:
    """Simplified text used only to detect duplicates."""
    original = collapse_whitespace(str(text).lower())
    simplified = collapse_whitespace(_PUNCT_RE.sub(" ", ETHIOPIC_PUNCT_RE.sub(" ", original)))
    # Emoji-only comments have no letters left: compare them as they are.
    return simplified or original


def is_spam(text: str, promo_keywords: list[str], max_char_share: float, drop_urls: bool, drop_phones: bool) -> bool:
    """Return True if a comment looks like promotion or flooding.

    Args:
        text: the comment.
        promo_keywords: phrases typical for self-promotion.
        max_char_share: if one character is more than this share of a long
            comment (for example "aaaaaaaaaaaa"), it is flooding.
        drop_urls / drop_phones: treat links / phone numbers as spam.
    """
    lowered = text.lower()
    if drop_urls and URL_RE.search(lowered):
        return True
    if drop_phones and PHONE_RE.search(lowered):
        return True
    if any(keyword.lower() in lowered for keyword in promo_keywords):
        return True
    compact = re.sub(r"\s", "", lowered)
    if len(compact) >= 15:
        most_common_count = Counter(compact).most_common(1)[0][1]
        if most_common_count / len(compact) > max_char_share:
            return True
    return False


def clean_comments(raw: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all cleaning rules.

    Args:
        raw: raw table with at least ``comment_id``, ``text``, ``video_id``.
        cfg: full config; the ``cleaning`` section is used.

    Returns:
        clean: table with the kept rows (same columns as raw).
        report: table with columns step, removed, remaining.
    """
    c = cfg.get("cleaning", {})
    spam_cfg = c.get("spam", {})
    df = add_video_urls(raw) if "video_id" in raw.columns else raw.copy()
    report: list[dict[str, Any]] = [{"step": "0. raw dataset", "removed": 0, "remaining": len(df)}]

    def record(step: str, keep: pd.Series) -> pd.DataFrame:
        removed = int((~keep).sum())
        report.append({"step": step, "removed": removed, "remaining": int(keep.sum())})
        logger.info("%-42s removed %6d, remaining %6d", step, removed, int(keep.sum()))
        return df[keep].copy()

    # 1. Missing or empty text (also fixes strange encodings by forcing text type).
    df["text"] = df["text"].where(df["text"].notna(), "").astype(str).map(collapse_whitespace)
    df = record("1. empty text", df["text"].str.len() > 0)

    # 2. Same comment ID twice (can happen if a video was collected twice).
    df = record("2. repeated comment ID", ~df["comment_id"].duplicated(keep="first"))

    # 3. Irrelevant: no letters and no emojis (only digits or punctuation).
    counts = df["text"].map(count_scripts)
    n_letters = counts.map(lambda d: d["ethiopic"] + d["latin"] + d["other"])
    n_emoji = counts.map(lambda d: d["emoji"])
    min_letters = int(c.get("min_letters", 2))
    df = record("3. no real content (digits/punctuation)", (n_letters >= min_letters) | (n_emoji > 0))

    # 4. Spam: links, phone numbers, promotion phrases, character flooding.
    spam = df["text"].map(
        lambda t: is_spam(
            t,
            promo_keywords=list(spam_cfg.get("promo_keywords", [])),
            max_char_share=float(spam_cfg.get("max_char_share", 0.7)),
            drop_urls=bool(spam_cfg.get("drop_if_url", True)),
            drop_phones=bool(spam_cfg.get("drop_if_phone", True)),
        )
    )
    df = record("4. spam (links, phones, promotion, flooding)", ~spam)

    # 5. Duplicate texts. Keep the earliest copy.
    df = df.sort_values("published_at", kind="stable")
    key = df["text"].map(comparison_key)
    scope = str(c.get("duplicate_scope", "global"))
    if scope == "video":
        dup = pd.DataFrame({"k": key, "v": df["video_id"]}).duplicated(keep="first")
        step = "5. duplicate text (same video)"
    else:
        dup = key.duplicated(keep="first")
        step = "5. duplicate text (whole dataset)"
    df = record(step, ~dup)

    return df.reset_index(drop=True), pd.DataFrame(report)
