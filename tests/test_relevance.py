"""Checks of the institute keyword rules (config.yaml ``institute``).

These tests use the REAL config.yaml, so they check the patterns that are
really used for collection (video titles) and for cleaning rule 6
(comments). The false hits below are words that start like the institute's
name but mean something else (ቴሌቪዥን "television", ቴሌግራም "Telegram",
the name ቃሲም). Run from the project folder:
    python tests/test_relevance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.relevance import build_matcher  # noqa: E402

# (text, expected kind): "name" = names the institute or its products,
# "service" = only a service word, "" = not about the institute.
CASES = [
    # Names of the institute, written in different ways.
    ("ኢትዮ ቴሌኮም", "name"),
    ("ኢትዮቴሌኮም", "name"),
    ("ኢቲዮ ቴሌኮም", "name"),
    ("ኢትዮ-ቴሌ", "name"),
    ("የቴሌ ስራ", "name"),
    ("ቴሌው ጠፍቷል", "name"),
    ("ቴሌብር ይሰራል", "name"),
    ("telebirr works well", "name"),
    ("Ethio telecom is slow", "name"),
    ("ethiotelecom", "name"),
    ("ፍሬሕይወት ታምሩ", "name"),            # the CEO; ሕ is normalized to ህ
    # Services only.
    ("ኔትወርክ የለም", "service"),
    ("net yelem", "service"),
    ("ዳታ በጣም ውድ ነው", "service"),
    ("4G is not working", "service"),
    ("ሲም ካርድ", "service"),
    # Not about the institute.
    ("ቴሌቪዥን", ""),                       # television
    ("ቴሌግራም", ""),                       # Telegram
    ("ቃሲም", ""),                          # a person's name with ሲም inside
    ("ኢትዮጵያ", ""),                       # Ethiopia
    ("እግዚአብሔር ይመስገን አሜን", ""),         # a plain prayer
    ("I love this song", ""),
]

# Video titles: names_institute decides which videos are collected.
TITLES = [
    ("ኢትዮ ቴሌኮም አዲስ ጥቅል አቀረበ", True),
    ("telebirr SuperApp launch", True),
    ("Ethio Telecom 5G in Addis Ababa", True),
    ("የቴሌ ዋጋ ጭማሪ", True),
    ("ኔትወርክ ተቋረጠ", False),               # a service word alone does not name the institute
    ("አዲስ ሙዚቃ 2026", False),
    ("ቴሌቪዥን ዜና", False),
    ("Ethio Television news", False),   # found by the code review: prefix matches
    ("ethio telegram channel", False),
    ("ኢትዮ ቴሌቪዥን", False),
]

# (invented comment, source_type, expected kind)
ADDRESS_CASES = [
    ("ስራችሁ ከክፍያችሁ ጋር አይመጣጠንም", "official", "address"),   # "your work does not match your charges"
    ("Keep up the good work!", "official", "address"),
    ("I appreciate your progress", "official", "address"),
    ("ስራችሁ ከክፍያችሁ ጋር አይመጣጠንም", "other", ""),           # under a news video "you" may be the journalist
    ("Keep up the good work!", "media", ""),
    ("ሀገሬ ሰላም ይሁን", "official", ""),                  # a prayer: no address word
    ("እንኳን አደረሳችሁ", "official", ""),                 # holiday greeting
    ("ሁላችሁም ተባረኩ", "official", ""),                   # "bless you all" (to other commenters)
]

# (invented comment, expected is_spam with drop_codes=True)
CODE_CASES = [
    ("AA46VSR596", True),
    ("transaction number is AA57W0CVNT.", True),
    ("9Lc5tlgt4b", True),
    ("4G network is slow", False),
    ("covid19 time", False),
    ("ዋጋው 2018 ላይ ጨመረ", False),
    ("I paid 1000birr for 5GB", False),     # found by the code review: prices are not codes
    ("1000Mbps fiber is slow", False),
    ("telebirr2024 is great", False),
]


def run_tests() -> None:
    cfg = load_config()
    matcher = build_matcher(cfg)
    assert matcher.active, "config.yaml has no institute.name_terms"
    assert matcher.name == "Ethio Telecom"

    failed = []
    for text, expected in CASES:
        kind, words = matcher.match(text)
        if kind != expected:
            failed.append(f"match({text!r}) = {kind!r} {words}, expected {expected!r}")
        elif expected and not words:
            failed.append(f"match({text!r}) gives no matched words")
    for title, expected in TITLES:
        if matcher.names_institute(title) != expected:
            failed.append(f"names_institute({title!r}) should be {expected}")
    # Comments that speak TO the institute count only on its official channels.
    for text, source_type, expected in ADDRESS_CASES:
        kind, _words = matcher.match(text, source_type)
        if kind != expected:
            failed.append(f"match({text!r}, {source_type!r}) = {kind!r}, expected {expected!r}")
    # Prize-draw transaction codes are spam; ordinary words with digits are not.
    from src.clean import is_spam
    for text, expected in CODE_CASES:
        if is_spam(text, [], 0.7, True, True, drop_codes=True) != expected:
            failed.append(f"is_spam({text!r}) should be {expected}")
    # Rule 4b: replies written by the institute itself are removed.
    import re

    import pandas as pd

    from src.clean import written_by_institute
    patterns = [re.compile(p, re.IGNORECASE) for p in cfg["cleaning"]["institute_reply_patterns"]]
    rows = pd.DataFrame({
        "text": ["ውድ ደንበኛችን፤ እባክዎ ቁጥርዎን ይላኩልን", "Dear customer, thank you for your feedback",
                 "ኔትወርክ የለም", "ውድ ደንበኛችን፤ እባክዎ ቁጥርዎን ይላኩልን", "any text"],
        "is_reply": ["True", "True", "True", "False", "True"],
        "source_type": ["official"] * 5,
        "by_channel_owner": ["", "", "", "", "True"],   # "" = unknown (older data): the phrases decide
    })
    got = written_by_institute(rows, patterns).tolist()
    if got != [True, True, False, False, True]:
        failed.append(f"written_by_institute gave {got}")
    assert not failed, "\n".join(failed)
    print("ALL RELEVANCE TESTS PASSED")


def test_relevance() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
