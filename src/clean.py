"""Stage 2 - remove empty rows, spam, irrelevant content, duplicates and
comments that are not about the institute.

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
* Spam rules (rule 4) are simple and transparent (links, phone numbers,
  transaction / voucher codes, promotion phrases, one character repeated =
  flooding). A learned spam filter would need labels.
* Rule 4b removes comments written by the channel owner. The column
  ``by_channel_owner`` says if the comment author is the channel that posted
  the video. On the official channels this is Ethio Telecom's customer
  service; on other channels it is the maker of the video. Such comments
  are not customer opinions. Rows collected before this column existed
  have no value. For them we guess with phrases
  (``cleaning.institute_reply_patterns``), and only for replies on the
  official channels.
* Duplicates are found on a *comparison key* (lower case, no punctuation,
  no extra spaces), so "ጎበዝ!!" and "ጎበዝ" count as the same text.
* Rule 6 keeps only comments about the institute (one-institute rule: the
  comments must be about the institute, not about the video content). The
  keyword rules are in config ``institute`` and src/relevance.py. It runs
  last, so its count is not mixed up with spam or duplicates, and the
  removed comments are returned for the manual recall check.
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
    looks_like_code,
)
from .relevance import add_relevance_columns, build_matcher
from .utils import add_video_urls, get_logger

logger = get_logger("clean")

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def comparison_key(text: str) -> str:
    """Simplified text used only to detect duplicates."""
    original = collapse_whitespace(str(text).lower())
    simplified = collapse_whitespace(_PUNCT_RE.sub(" ", ETHIOPIC_PUNCT_RE.sub(" ", original)))
    # Emoji-only comments have no letters left: compare them as they are.
    return simplified or original


def is_spam(text: str, promo_keywords: list[str], max_char_share: float, drop_urls: bool, drop_phones: bool,
            drop_codes: bool = False) -> bool:
    """Return True if a comment looks like promotion or flooding.

    Args:
        text: the comment.
        promo_keywords: phrases typical for self-promotion.
        max_char_share: if one character is more than this share of a long
            comment (for example "aaaaaaaaaaaa"), it is flooding.
        drop_urls / drop_phones: treat links / phone numbers as spam.
        drop_codes: treat transaction / voucher codes ("AA46VSR596") as spam.
            Under prize-draw videos people post their telebirr transaction
            number to take part; that is an entry, not an opinion.
    """
    lowered = text.lower()
    if drop_urls and URL_RE.search(lowered):
        return True
    if drop_phones and PHONE_RE.search(lowered):
        return True
    if drop_codes and looks_like_code(text):
        return True
    if any(keyword.lower() in lowered for keyword in promo_keywords):
        return True
    compact = re.sub(r"\s", "", lowered)
    if len(compact) >= 15:
        most_common_count = Counter(compact).most_common(1)[0][1]
        if most_common_count / len(compact) > max_char_share:
            return True
    return False


def _as_bool(value: object) -> bool | None:
    """True / False from a CSV cell; None when unknown (empty, or column missing)."""
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    return None


def written_by_institute(df: pd.DataFrame, patterns: list[re.Pattern[str]]) -> pd.Series:
    """True for comments written by the channel owner (the institute answering).

    The exact column ``by_channel_owner`` is used where it is known. Where it
    is unknown (data collected before the column existed) a reply on one of
    the institute's own channels counts if it uses the institute's reply
    phrases ("ይላኩልን" "send us", "ደንበኛችን" "our customer" ...).
    """
    known = df["by_channel_owner"].map(_as_bool) if "by_channel_owner" in df.columns else pd.Series(None, index=df.index)
    is_reply = df["is_reply"].map(_as_bool).fillna(False) if "is_reply" in df.columns else pd.Series(False, index=df.index)
    official = df["source_type"].astype(str).eq("official") if "source_type" in df.columns else pd.Series(False, index=df.index)
    by_phrase = df["text"].map(lambda t: any(p.search(str(t)) for p in patterns))
    guess = is_reply.astype(bool) & official & by_phrase
    return known.where(known.notna(), guess).astype(bool)


def clean_comments(raw: pd.DataFrame, cfg: dict[str, Any], return_removed: bool = False):
    """Apply all cleaning rules.

    Args:
        raw: raw table with at least ``comment_id``, ``text``, ``video_id``.
        cfg: full config; the ``cleaning`` and ``institute`` sections are used.
        return_removed: also return the comments removed by rule 6.

    Returns:
        clean: table with the kept rows (raw columns, plus ``about_match`` and
            ``about_terms`` when rule 6 is on).
        report: table with columns step, removed, remaining.
        removed (only if ``return_removed``): rows removed by rule 6.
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
            drop_codes=bool(spam_cfg.get("drop_if_code", False)),
        )
    )
    df = record("4. spam (links, phones, codes, promotion, flooding)", ~spam)

    # 4b. Written by the institute itself (its customer service replying).
    patterns = [re.compile(p, re.IGNORECASE) for p in (c.get("institute_reply_patterns") or [])]
    if patterns or "by_channel_owner" in df.columns:
        df = record("4b. written by the channel owner (e.g. the institute replying)", ~written_by_institute(df, patterns))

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

    # 6. Not about the institute (one-institute rule). Off = keep everything.
    removed = df.iloc[0:0].copy()
    matcher = build_matcher(cfg)
    if bool(c.get("about_institute", True)) and matcher.active:
        df = add_relevance_columns(df, matcher)
        about = df["about_match"] != ""
        removed = df[~about].reset_index(drop=True)
        df = record(f"6. not about {matcher.name or 'the institute'}", about)
    elif bool(c.get("about_institute", False)):
        logger.warning("cleaning.about_institute is on, but config has no institute.name_terms: rule 6 skipped.")

    df, report_df = df.reset_index(drop=True), pd.DataFrame(report)
    return (df, report_df, removed) if return_removed else (df, report_df)
