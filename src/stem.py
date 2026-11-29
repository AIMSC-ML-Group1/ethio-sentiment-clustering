"""Light stemming for Amharic and English, checked against the corpus.

Takes in : the token lists of all comments (after normalization and stop
           word removal) and the language of each comment.
Returns  : a stem for every token. Used for TF-IDF, top terms and word
           clouds. The embedding model does NOT use stems (it splits words
           into sub-word pieces by itself and was trained on full words).

Why stem?
---------
Amharic attaches prepositions, articles, plural and possessive endings to
the word: ኢትዮጵያ, ለኢትዮጵያ, የኢትዮጵያ, ኢትዮጵያን are one word in four forms.
Without stemming each form is counted separately, so the top terms and word
clouds show the same word several times and every count is split.

How it works (corpus-checked affix removal)
-------------------------------------------
1. Candidate stems are made by removing ONE known prefix or suffix:
     prefixes  የ ለ በ ከ ስለ እንደ ወደ እስከ ከነ
     suffixes  -ዎች -ዎቹ -ዎችን -ች -ቹ -ችን -ቸው -ችሁ -ን -ው -ዋ -ውን -ም -ና -ነት ...
   Some endings melt into the vowel of the last letter (ፕሮግራሙ = ፕሮግራም + u,
   ልጆች = ልጅ + o + ች, ሀገራችን = ሀገር + a + ችን). For these the last letter is
   also tried in its base form (6th order).
2. A candidate is accepted ONLY if it occurs as a word of its own in the
   collected comments at least ``min_count`` times. This is the key rule:
   ሰላም "peace" is not cut to ሰላ, and ከተማ "city" is not cut to ተማ, because
   ሰላ and ተማ are not words in the data. Every stem is therefore a real,
   readable word, which keeps the word clouds interpretable.
3. Up to three affixes are removed together, so የኢትዮጵያን -> ኢትዮጵያ. Only
   the final stem has to be a corpus word. If several stems qualify, the
   most frequent one is chosen.
4. Words in ``resources/stem_exceptions.txt`` are never stemmed. Add words
   there when a stem joins two different meanings (ዓለም "world" -> አለ "there is").

English tokens get the same treatment with plural, possessive, -ed and -ing
endings (liars -> liar, blessed -> bless, loving -> love).
Afaan Oromoo and Tigrinya comments are not stemmed (no reviewed rules, and
they are not clustered).

Rejected: HornMorpho (full morphological analyzer; slow, heavy to install),
fixed-rule light stemmers without a corpus check (they cut many root words).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd

AM_PREFIXES = ("እንደ", "እስከ", "ስለ", "ወደ", "ከነ", "የ", "ለ", "በ", "ከ")
AM_SUFFIXES = (
    "ዎቻችን", "ዎቻቸው", "ዎቻችሁ", "ዎቹን", "ዎችን", "ዎቹ", "ዎች",
    "ቻችን", "ቻቸው", "ቻችሁ", "ቹን", "ችን", "ቸው", "ችሁ",
    "ውን", "ዋን", "ነት", "ን", "ው", "ዋ", "ች", "ቹ", "ም", "ና",
)
_ETH_RE = re.compile(r"^[ሀ-፿]")
_U_ORDER, _BASE_ORDER = 1, 5  # vowel orders: 0 ä, 1 u, 2 i, 3 a, 4 e, 5 ə (base), 6 o, 7 wa
# Vowels left on the last letter when a suffix melts into it: -u (ህዝቡን),
# -i, -a (ሀገራችን), -e (እናቴን), -o (ልጆች), -wa (እናቷን). Never ä.
_FUSED_ORDERS = {1, 2, 3, 4, 6, 7}
# For two-letter remainders only the plural / possessive vowels are trusted
# (ልጆች -> ልጅ). Short u-forms are often verbs: ይሁን "let it be" is not ይህ "this".
_SHORT_FUSED_ORDERS = {3, 6, 7}

EN_KEEP = frozenset({
    "news", "series", "species", "always", "perhaps", "various", "sometimes", "thus", "yes",
    "bus", "gas", "plus", "unless", "across", "famous", "serious", "previous", "virus",
    "status", "bonus", "chaos", "process", "progress", "business", "access", "bless",
})


def to_base_form(word: str) -> str | None:
    """Change the vowel of the last Ethiopic letter to the base (6th) order.

    Returns None if the last letter is not an Ethiopic syllable or the base
    form does not exist in Unicode.
    """
    if not word:
        return None
    cp = ord(word[-1])
    if not 0x1200 <= cp <= 0x135A:
        return None
    base = cp - ((cp - 0x1200) % 8) + _BASE_ORDER
    if base == cp:
        return None
    try:
        unicodedata.name(chr(base))
    except ValueError:
        return None
    return word[:-1] + chr(base)


def _vowel_order(letter: str) -> int:
    return (ord(letter) - 0x1200) % 8


def amharic_candidates(word: str) -> list[str]:
    """All words that remain after removing ONE affix (not yet checked)."""
    out: list[str] = []
    for prefix in AM_PREFIXES:
        if word.startswith(prefix) and len(word) > len(prefix):
            out.append(word[len(prefix):])
    for suffix in AM_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            rest = word[: -len(suffix)]
            out.append(rest)
            if _ETH_RE.match(rest[-1]):
                order = _vowel_order(rest[-1])
                allowed = _FUSED_ORDERS if len(rest) >= 3 else _SHORT_FUSED_ORDERS
                base = to_base_form(rest) if order in allowed else None
                if base:
                    out.append(base)
    # Definite article melted into the last letter: ፕሮግራሙ -> ፕሮግራም.
    if len(word) >= 3 and _vowel_order(word[-1]) == _U_ORDER:
        base = to_base_form(word)
        if base:
            out.append(base)
    return out


def english_candidates(word: str) -> list[str]:
    """Possible base forms of an English word (not yet checked)."""
    if len(word) <= 3 or word in EN_KEEP:
        return []
    out: list[str] = []
    if word.endswith("'s"):
        out.append(word[:-2])
    if word.endswith("ies") or word.endswith("ied"):
        out.append(word[:-3] + "y")
    if word.endswith("es"):
        out.append(word[:-2])
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "'s")):
        out.append(word[:-1])
    # -ed / -ing need a stem of 4+ letters: "noted" must not become "not".
    if word.endswith("ed"):
        out += [w for w in (word[:-2], word[:-1]) if len(w) >= 4]
    if word.endswith("ing"):
        out += [w for w in (word[:-3], word[:-3] + "e") if len(w) >= 4]
    return [w for w in out if len(w) >= 3]


class CorpusStemmer:
    """Stemmer whose stems must be words that occur in the corpus.

    Args:
        token_lists: tokens of every comment (builds the vocabulary).
        min_count: a stem must occur at least this often as a word of its own.
        exceptions: words that are never stemmed.
    """

    def __init__(self, token_lists: Iterable[list[str]], min_count: int = 2, exceptions: Iterable[str] = ()):
        self.vocab: Counter[str] = Counter(t for tokens in token_lists for t in tokens)
        self.min_count = int(min_count)
        self.exceptions = set(exceptions)
        self._cache: dict[tuple[str, str], str] = {}

    def _known(self, word: str) -> bool:
        return len(word) >= 2 and self.vocab.get(word, 0) >= self.min_count

    def _stem(self, word: str, kind: str) -> str:
        if word in self.exceptions:
            return word
        # Remove up to three affixes (English: one). The in-between forms do
        # not have to be words (የኢትዮጵያን -> ኢትዮጵያን -> ኢትዮጵያ works even if
        # ኢትዮጵያን never occurs alone); only the final stem is checked.
        found: set[str] = set()
        frontier = {word}
        for _ in range(3 if kind == "am" else 1):
            nxt: set[str] = set()
            for w in frontier:
                nxt.update(amharic_candidates(w) if kind == "am" else english_candidates(w))
            nxt.discard(word)
            found |= nxt
            frontier = nxt
        valid = [w for w in found if self._known(w)]
        if not valid:
            return word
        # The most frequent candidate is the most likely base form.
        return max(valid, key=lambda w: (self.vocab[w], -len(w), w))

    def stem(self, token: str, language: str) -> str:
        """Stem one token. ``language`` is the language of its comment."""
        if _ETH_RE.match(token):
            kind = "am" if language != "ti" else ""
        else:
            kind = "en" if language == "en" else ""
        if not kind:
            return token
        key = (token, kind)
        if key not in self._cache:
            self._cache[key] = self._stem(token, kind)
        return self._cache[key]

    def stem_tokens(self, tokens: list[str], language: str) -> list[str]:
        return [self.stem(t, language) for t in tokens]


def read_exceptions(path: str | Path, normalize=lambda s: s) -> set[str]:
    """Read the never-stem list (one word per line, # starts a comment)."""
    path = Path(path)
    if not path.exists():
        return set()
    words = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            words.add(normalize(line.lower()))
    return words


def stemming_table(df: pd.DataFrame, top: int = 100) -> pd.DataFrame:
    """Which word forms were joined into one stem? (for review and the report)

    Uses the aligned columns ``text_tokens`` (original forms) and
    ``text_stem`` (one stem per token, same order).

    Returns:
        Table with stem, tokens (total count), n_forms and the forms with counts,
        largest groups first. Only stems that joined two or more forms are listed.
    """
    forms: dict[str, Counter[str]] = defaultdict(Counter)
    for original, stemmed in zip(df["text_tokens"].fillna("").astype(str), df["text_stem"].fillna("").astype(str)):
        for o, s in zip(original.split(), stemmed.split()):
            forms[s][o] += 1
    rows = [
        {"stem": s, "tokens": sum(c.values()), "n_forms": len(c),
         "forms": ", ".join(f"{w} ({n})" for w, n in c.most_common(8))}
        for s, c in forms.items() if len(c) >= 2
    ]
    columns = ["stem", "tokens", "n_forms", "forms"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["tokens", "stem"], ascending=[False, True]).head(top).reset_index(drop=True)
