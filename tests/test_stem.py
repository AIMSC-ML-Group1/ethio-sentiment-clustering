"""Unit tests for the corpus-checked stemmer (src/stem.py).

Run from the project folder:
    python tests/test_stem.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stem import CorpusStemmer, stemming_table, to_base_form  # noqa: E402


def make_stemmer(words: dict[str, int], exceptions: tuple[str, ...] = ()) -> CorpusStemmer:
    """Stemmer whose vocabulary contains each word ``count`` times."""
    tokens = [w for w, n in words.items() for _ in range(n)]
    return CorpusStemmer([tokens], min_count=2, exceptions=exceptions)


def run_tests() -> None:
    # Base (6th order) form of the last letter.
    assert to_base_form("ልጆ") == "ልጅ"
    assert to_base_form("ፕሮግራሙ") == "ፕሮግራም"
    assert to_base_form("abc") is None

    s = make_stemmer({
        "ኢትዮጵያ": 5, "ለኢትዮጵያ": 1, "የኢትዮጵያን": 1,
        "ፕሮግራም": 3, "ፕሮግራሙ": 1,
        "ልጅ": 2, "ልጆች": 1,
        "ሀገር": 4, "ሀገራችን": 1,
        "ከተማ": 2, "ሰላም": 3, "ሰላ": 3,
        "liar": 2, "liars": 1, "love": 3, "loving": 1, "new": 5, "news": 2, "not": 9, "noted": 1,
    })
    # Prefixes, suffixes and both together.
    assert s.stem("ለኢትዮጵያ", "am") == "ኢትዮጵያ"
    assert s.stem("የኢትዮጵያን", "am") == "ኢትዮጵያ"
    # Endings melted into the last letter.
    assert s.stem("ፕሮግራሙ", "am") == "ፕሮግራም"
    assert s.stem("ልጆች", "am") == "ልጅ"
    assert s.stem("ሀገራችን", "am") == "ሀገር"
    # No cut when the remainder is not a word of the corpus (ተማ is not).
    assert s.stem("ከተማ", "am") == "ከተማ"

    # Wrong merges seen in real YouTube comments (live trial, 2026-11-29):
    real = make_stemmer({"ይህ": 5, "ይሁን": 2, "እናት": 4, "እናተም": 1, "ህዝብ": 4, "ህዝቡን": 2,
                         "እናቷን": 1, "እናቴን": 1, "ልጅ": 5, "ልጇም": 1})
    assert real.stem("ይሁን", "am") == "ይሁን"     # "let it be" is not ይህ "this"
    assert real.stem("እናተም", "am") == "እናተም"   # ä is never left by a suffix
    # ... while the correct merges from the same comments still work.
    assert real.stem("ህዝቡን", "am") == "ህዝብ"
    assert real.stem("እናቷን", "am") == "እናት"
    assert real.stem("እናቴን", "am") == "እናት"
    assert real.stem("ልጇም", "am") == "ልጅ"
    # Without the exception list ሰላም would become ሰላ ...
    assert s.stem("ሰላም", "am") == "ሰላ"
    # ... with it, the word is protected.
    protected = make_stemmer({"ሰላም": 3, "ሰላ": 3}, exceptions=("ሰላም",))
    assert protected.stem("ሰላም", "am") == "ሰላም"

    # English: only in English comments, and the base form must exist.
    assert s.stem("liars", "en") == "liar"
    assert s.stem("loving", "en") == "love"
    assert s.stem("news", "en") == "news"  # protected word
    assert s.stem("noted", "en") == "noted"  # seen in real comments: must not become "not"
    assert s.stem("liars", "om") == "liars"  # Afaan Oromoo comments are not stemmed
    assert s.stem("ለኢትዮጵያ", "ti") == "ለኢትዮጵያ"  # nor Tigrinya

    table = stemming_table(pd.DataFrame({
        "text_tokens": ["ለኢትዮጵያ ኢትዮጵያ", "ኢትዮጵያ ፕሮግራሙ"],
        "text_stem": ["ኢትዮጵያ ኢትዮጵያ", "ኢትዮጵያ ፕሮግራም"],
    }))
    assert list(table["stem"]) == ["ኢትዮጵያ"] and int(table["tokens"].iloc[0]) == 3
    print("ALL STEMMER TESTS PASSED")


def test_stem() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
