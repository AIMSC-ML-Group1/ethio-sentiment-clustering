"""Checks of the sentiment word list (resources/sentiment_lexicon.csv).

The cases come from false matches found in the real YouTube comments
(2026-11-30). Run from the project folder:
    python tests/test_lexicon.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import count_sentiment_words, load_resources, normalize_for_matching  # noqa: E402


def run_tests() -> None:
    res = load_resources()

    def neg(text: str) -> int:
        return count_sentiment_words(normalize_for_matching(text), res)[1]

    # Inflected forms of negative words are found ...
    assert neg("ደንቆሮዎች ናችሁ") == 1
    assert neg("የጠላት ስራ ነው") == 1
    assert neg("ተላላኪዎች") == 1
    assert neg("ባንዳዎች") == 1
    assert neg("በከንቱ") == 1
    assert neg("This is wrong") == 1
    # ... but "exact" entries no longer hit other words.
    assert neg("ባንዲራችን ከፍ ይበል") == 0  # flag, not ባንዳ "traitor"
    assert neg("የከተማችን ከንቲባ") == 0  # mayor, not ከንቱ "vain"
    assert neg("ድህነት መጥፋት አለበት") == 0  # "must disappear", not መጥፎ "bad"
    print("ALL LEXICON TESTS PASSED")


def test_lexicon() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
