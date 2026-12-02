"""Shared text patterns: URLs, emojis, scripts. Used by clean, langid and preprocess.

A "script" is a writing system. Amharic and Tigrinya use the Ethiopic
(Ge'ez) script; English and Afaan Oromoo use the Latin script.
"""
from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w\-]+\.(?:com|net|org|et|me|ly|tv)/\S*)", re.IGNORECASE)
MENTION_RE = re.compile(r"@[\w.\-]+")
PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s\-]{7,}\d(?!\d)")
# A candidate transaction / voucher code: 8-14 letters and digits in one
# token, with at least 2 of each. See looks_like_code() for the full rule.
CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?=(?:[A-Za-z]*\d){2})(?=(?:\d*[A-Za-z]){2})[A-Za-z0-9]{8,14}(?![A-Za-z0-9])")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
WHITESPACE_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{2,}", re.DOTALL)  # same character 3+ times in a row

# Ethiopic letters (syllables). Ethiopic punctuation and numerals are excluded.
ETHIOPIC_LETTERS = "\u1200-\u135A\u1380-\u138F\u2D80-\u2DDE\uAB01-\uAB2E"
ETHIOPIC_LETTER_RE = re.compile(f"[{ETHIOPIC_LETTERS}]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
ETHIOPIC_PUNCT_RE = re.compile("[\u1360-\u1368]")       # ፠ ፡ ። ፣ ፤ ፥ ፦ ፧ ፨
ETHIOPIC_DIGIT_RE = re.compile("[\u1369-\u137C]")       # ፩ ... ፼

# Emoji code-point ranges (pictures, faces, hands, hearts, flags, symbols).
_EMOJI_RANGES = (
    "\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U0001F1E6-\U0001F1FF"
    "\u2600-\u26FF\u2700-\u27BF\u2B50\u2B55"
)
EMOJI_RE = re.compile(f"[{_EMOJI_RANGES}]")
# Invisible helpers that are not emojis themselves: variation selector,
# zero-width joiner, and the five skin-tone modifiers.
EMOJI_MODIFIER_RE = re.compile("[\uFE0F\u200D\U0001F3FB-\U0001F3FF]")


def collapse_whitespace(text: str) -> str:
    """Turn any run of spaces, tabs and new lines into one space."""
    return WHITESPACE_RE.sub(" ", text).strip()


def find_emojis(text: str) -> list[str]:
    """Return every emoji in the text (skin-tone and joiner marks are ignored)."""
    return EMOJI_RE.findall(EMOJI_MODIFIER_RE.sub("", text))


def remove_emojis(text: str) -> str:
    """Delete all emojis and their invisible helper characters."""
    return EMOJI_RE.sub(" ", EMOJI_MODIFIER_RE.sub("", text))


def count_scripts(text: str) -> dict[str, int]:
    """Count letters by writing system.

    Returns:
        dict with keys ``ethiopic``, ``latin``, ``other`` (letters of any
        other script, e.g. Arabic) and ``emoji``.
    """
    ethiopic = len(ETHIOPIC_LETTER_RE.findall(text))
    latin = len(LATIN_LETTER_RE.findall(text))
    letters = sum(1 for ch in text if unicodedata.category(ch).startswith("L"))
    return {
        "ethiopic": ethiopic,
        "latin": latin,
        "other": max(letters - ethiopic - latin, 0),
        "emoji": len(find_emojis(text)),
    }


def looks_like_code(text: str) -> bool:
    """True if the text contains a transaction / voucher code like "AA46VSR596".

    Such codes are posted under prize-draw videos to take part. A real code
    switches between letters and digits at least 2 times. Examples:
    "AA46VURQJI" -> AA|46|VURQJI -> 2 switches; "AA46VSR596" ->
    AA|46|VSR|596 -> 3 switches. Words such as "1000birr", "5GB", "1000Mbps" or
    "telebirr2024" switch only once, so they are NOT codes.
    """
    for m in CODE_RE.finditer(text):
        token = m.group(0)
        kinds = ["d" if ch.isdigit() else "a" for ch in token]
        switches = sum(1 for a, b in zip(kinds, kinds[1:]) if a != b)
        if switches >= 2:
            return True
    return False
