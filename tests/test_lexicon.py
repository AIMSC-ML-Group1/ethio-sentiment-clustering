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
    # Telecom complaint words added after checking the Ethio Telecom comments (2026-12-03).
    assert neg("ዘራፊ ድርጅት ነው") == 1  # "robber"
    assert neg("የዘራፊዎች ስራ") == 1
    assert neg("ኔትወርኩ በጣም ቀርፋፋ ነው") == 1  # "slow"
    assert neg("The network is so slow") == 1
    assert neg("Packages are too expensive") == 1
    assert neg("poor service") == 1

    def pos(text: str) -> int:
        return count_sentiment_words(normalize_for_matching(text), res)[0]

    # Blessings, thanks and greetings found in the real comments.
    assert pos("ጤና ይስጥልን") == 1
    assert pos("እንኳን ደህና መጣችሁ") == 1
    assert pos("ቃለ ህይወት ያሰማልን") == 1
    assert pos("ደስ አላችሁ") == 1
    assert pos("Keep it up") == 1
    # Words left out on purpose (see README): no positive hit.
    assert pos("የኑሮ ውድነት") == 0  # "high cost of living", not ውድ "dear"
    assert pos("ይህ ደግሞ ሌላ ጉዳይ ነው") == 0  # "also", not ደግ "kind"

    # Stop words: function words go, negations stay.
    from src.preprocess import remove_stopwords, tokenize

    def kept(text: str, language: str) -> list[str]:
        return remove_stopwords(tokenize(normalize_for_matching(text)), language, res)

    assert kept("ይህ ነዉ እኮ የሆነ ጥሩ ስራ ምንም አይደለም", "am") == ["ጥሩ", "ስራ", "ምንም", "አይደለም"]
    assert kept("I just really think this is not good, yes", "en") == ["not", "good"]
    print("ALL LEXICON TESTS PASSED")


def test_lexicon() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
