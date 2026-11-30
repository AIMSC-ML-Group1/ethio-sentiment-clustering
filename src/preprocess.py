"""Stage 4 - language-specific preprocessing and sentiment indicator features.

Takes in : the table with language columns.
Returns  : the same table with new columns
           text_embed   lightly cleaned text for the embedding model
           text_tokens  normalized tokens without stop words (not stemmed)
           text_stem    the stem of every token in text_tokens (same order)
           text_tfidf   the tokens used for TF-IDF, top terms and word clouds:
                        stems without stop words if stemming is on, else text_tokens
           n_tokens     number of tokens in text_tokens (the same with or
                        without stemming, so both select the same comments)
           n_emoji, emoji_pos, emoji_neg     emoji counts by polarity
           lex_pos, lex_neg                  sentiment word counts
           is_question                       1 if the comment is a question

Why two text versions?
----------------------
Embedding models were trained on natural sentences, so heavy cleaning hurts
them: ``text_embed`` only loses links, @mentions and very long repeats.
TF-IDF counts tokens, so it needs strong normalization: ``text_tfidf`` has
one spelling per sound, no punctuation, no digits and no stop words.

Amharic normalization
---------------------
Several Ethiopic letters have the same sound in Amharic (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ,
ጸ/ፀ) and writers mix them freely. Without normalization "ሰላም" and "ሠላም"
would be two different words. Each group is mapped to one letter.

Stemming
--------
Light stemming checked against the corpus (see ``stem.py``): a prefix or
suffix is removed only if what remains is itself a word in the collected
comments. Controlled by ``preprocess.stemming`` in config.yaml; the
ablation variant ``tfidf_nostem`` measures what it changes. The embedding
model gets the full text, because it splits words into sub-word pieces itself.
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .config import PROJECT_ROOT
from .stem import CorpusStemmer, read_exceptions
from .textutils import (
    ETHIOPIC_DIGIT_RE,
    ETHIOPIC_LETTERS,
    ETHIOPIC_PUNCT_RE,
    MENTION_RE,
    REPEAT_RE,
    TIMESTAMP_RE,
    URL_RE,
    collapse_whitespace,
    find_emojis,
    remove_emojis,
)
from .utils import get_logger

logger = get_logger("preprocess")

_TOKEN_RE = re.compile(f"[{ETHIOPIC_LETTERS}]+|[a-z]+(?:'[a-z]+)?")
_ETH_START_RE = re.compile(f"^[{ETHIOPIC_LETTERS}]")
_QUESTION_WORDS = {"ለምን", "ምን", "ማን", "እንዴት", "መቼ", "የት", "why", "what", "who", "how", "when", "where", "which"}
_EN_NEGATIONS = {"no", "not", "nor", "never", "cannot", "none", "nothing", "neither", "nobody", "without", "against"}


# --------------------------------------------------------------------------- #
# Amharic normalization
# --------------------------------------------------------------------------- #
def _build_amharic_table() -> dict[int, int]:
    """Create the letter-replacement table for same-sound Ethiopic letters.

    Ethiopic letters are stored in rows of 8 code points (one row per
    consonant, one column per vowel), so a whole row can be mapped at once.
    """
    table: dict[int, int] = {}
    rows = [  # (first code point of the source row, first code point of the target row)
        (0x1210, 0x1200),  # ሐ row -> ሀ row
        (0x1280, 0x1200),  # ኀ row -> ሀ row
        (0x1220, 0x1230),  # ሠ row -> ሰ row
        (0x12D0, 0x12A0),  # ዐ row -> አ row
        (0x1340, 0x1338),  # ፀ row -> ጸ row
    ]
    for src, dst in rows:
        for i in range(7):  # the 7 basic vowel orders
            table[src + i] = dst + i
    # In Amharic the 1st and 4th order of these letters sound the same.
    table[0x1203] = 0x1200  # ሃ -> ሀ
    table[0x12A3] = 0x12A0  # ኣ -> አ
    for key, value in list(table.items()):  # ሓ -> ሃ -> ሀ and ዓ -> ኣ -> አ
        table[key] = table.get(value, value)
    return table


_AMHARIC_TABLE = _build_amharic_table()


def normalize_amharic(text: str) -> str:
    """Map same-sound Ethiopic letters to one standard letter."""
    return text.translate(_AMHARIC_TABLE)


# --------------------------------------------------------------------------- #
# Resources: stop words, sentiment words, emoji polarity
# --------------------------------------------------------------------------- #
def _read_word_file(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Resource file not found: %s", path)
        return set()
    words = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.add(normalize_amharic(line.lower()))
    return words


def load_resources(resources_dir: str | Path | None = None) -> dict[str, Any]:
    """Load stop words, the sentiment word list and the emoji polarity list.

    Returns:
        dict with ``stop_am``, ``stop_en``, ``stop_om`` (sets), ``lex_pos`` /
        ``lex_neg`` (compiled patterns) and ``emoji_pos`` / ``emoji_neg`` (sets).
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    rdir = Path(resources_dir) if resources_dir else PROJECT_ROOT / "resources"
    res: dict[str, Any] = {
        "stop_am": _read_word_file(rdir / "stopwords_am.txt"),
        "stop_om": _read_word_file(rdir / "stopwords_om.txt"),
        # scikit-learn's English list plus our extra words (stopwords_en.txt).
        # English negations stay in the text because they change sentiment.
        "stop_en": (set(ENGLISH_STOP_WORDS) | _read_word_file(rdir / "stopwords_en.txt")) - _EN_NEGATIONS,
    }

    lex = pd.read_csv(rdir / "sentiment_lexicon.csv", encoding="utf-8-sig", keep_default_na=False)
    # Optional column "match": "exact" switches off the flexible last letter
    # for words where it causes false hits (ባንዳ "traitor" vs ባንዲራ "flag").
    exact_col = lex["match"] if "match" in lex.columns else pd.Series("", index=lex.index)
    for polarity in ("positive", "negative"):
        rows = lex["polarity"] == polarity
        entries = {
            normalize_amharic(str(w).strip().lower()): str(m).strip().lower() == "exact"
            for w, m in zip(lex.loc[rows, "word"], exact_col[rows])
        }
        words = sorted((w for w in entries if w), key=len, reverse=True)  # longest first
        ethiopic = [re.escape(w) if entries[w] else _flexible_ethiopic_pattern(w)
                    for w in words if _ETH_START_RE.match(w)]
        latin = [re.escape(w) for w in words if not _ETH_START_RE.match(w)]
        # Ethiopic: match inside words too, because Amharic attaches prefixes
        # and suffixes (የ-ውሸት-ኛ). Latin: whole words only.
        parts = []
        if ethiopic:
            parts.append("(?:" + "|".join(ethiopic) + ")")
        if latin:
            parts.append(r"\b(?:" + "|".join(latin) + r")\b")
        res["lex_pos" if polarity == "positive" else "lex_neg"] = re.compile("|".join(parts) if parts else r"(?!x)x")

    emo = pd.read_csv(rdir / "emoji_polarity.csv", encoding="utf-8-sig", keep_default_na=False)
    res["emoji_pos"] = set(emo.loc[emo["polarity"] == "positive", "emoji"])
    res["emoji_neg"] = set(emo.loc[emo["polarity"] == "negative", "emoji"])
    res["stem_exceptions"] = read_exceptions(rdir / "stem_exceptions.txt", normalize_amharic)
    return res


def _flexible_ethiopic_pattern(word: str) -> str:
    """Pattern for an Amharic word that also matches its inflected forms.

    When a suffix is added, the vowel of the last letter changes
    (ውሸት "lie" -> ውሸታም "liar"; ሌባ "thief" -> ሌቦች "thieves"). So for words of
    3 or more letters the last letter may have any vowel. Two-letter words
    must match exactly, otherwise ጥሩ "good" would also match ጥር "January".
    """
    last = ord(word[-1])
    if len(word) < 3 or not (0x1200 <= last <= 0x135A):
        return re.escape(word)
    row_start = last - ((last - 0x1200) % 8)  # first letter of the same consonant row
    return re.escape(word[:-1]) + "[" + "".join(chr(row_start + i) for i in range(8)) + "]"


_CLAUSE_END_RE = re.compile(r"[,.!?;:።፣፤፥]")
_AM_NEGATORS = ("አይደለ", "አይደሉ", "የለም", "የለውም", "የላቸውም")  # come AFTER the word: "ጥሩ አይደለም"


def count_sentiment_words(norm_text: str, res: dict[str, Any]) -> tuple[int, int]:
    """Count positive and negative words, with a simple negation rule.

    Negation flips the polarity: "not good" counts as negative, and
    "ጥሩ አይደለም" (not good) counts as negative. English negation words stand
    before the word (window: 2 words); Amharic ones stand after it.
    This rule is rough. Amharic usually marks negation inside the verb
    (አል...ም), which this rule cannot see - a known limitation.

    Returns:
        (positive count, negative count)
    """
    counts = {"pos": 0, "neg": 0}
    for polarity, other in (("pos", "neg"), ("neg", "pos")):
        for match in res[f"lex_{polarity}"].finditer(norm_text):
            # Look back only inside the same clause (stop at punctuation).
            clause = _CLAUSE_END_RE.split(norm_text[: match.start()])[-1]
            before = clause.split()[-2:]
            after = " ".join(norm_text[match.end():].split()[:3])
            negated = any(tok in _EN_NEGATIONS or tok.endswith("n't") for tok in before) or any(
                neg in after for neg in _AM_NEGATORS
            )
            counts[other if negated else polarity] += 1
    return counts["pos"], counts["neg"]


# --------------------------------------------------------------------------- #
# Text versions
# --------------------------------------------------------------------------- #
def make_text_embed(text: str) -> str:
    """Light cleaning for the embedding model (emojis and punctuation stay)."""
    text = html.unescape(str(text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)  # "ጎበዝዝዝዝ" -> "ጎበዝዝ", "😂😂😂😂" -> "😂😂"
    return collapse_whitespace(text)


def normalize_for_matching(text: str) -> str:
    """Lower case, one spelling per sound, no links: used for word matching."""
    text = html.unescape(str(text)).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return collapse_whitespace(normalize_amharic(text))


def tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens (Ethiopic words or Latin words)."""
    text = TIMESTAMP_RE.sub(" ", text)
    text = ETHIOPIC_PUNCT_RE.sub(" ", ETHIOPIC_DIGIT_RE.sub(" ", remove_emojis(text)))
    return _TOKEN_RE.findall(text)


def remove_stopwords(tokens: list[str], language: str, res: dict[str, Any]) -> list[str]:
    """Drop stop words and one-letter tokens. The list depends on the token's script."""
    latin_stop = res["stop_om"] if language == "om" else res["stop_en"]
    kept = []
    for tok in tokens:
        if len(tok) < 2:
            continue
        if _ETH_START_RE.match(tok):
            if tok in res["stop_am"]:
                continue
        elif tok in latin_stop:
            continue
        kept.append(tok)
    return kept


def preprocess_comments(df: pd.DataFrame, cfg: dict[str, Any], resources: dict[str, Any] | None = None) -> pd.DataFrame:
    """Create both text versions and the sentiment indicator columns."""
    res = resources or load_resources()
    pcfg = cfg.get("preprocess", {}) or {}
    use_stems = bool(pcfg.get("stemming", True))
    out = df.copy()
    texts, languages = out["text"].astype(str).tolist(), out["language"].astype(str).tolist()
    norms = [normalize_for_matching(t) for t in texts]
    all_tokens = [tokenize(n) for n in norms]

    # The stemmer's vocabulary is the whole corpus (first pass), so a stem
    # is accepted only if it is a word somewhere in the collected comments.
    stemmer = CorpusStemmer(all_tokens, int(pcfg.get("stem_min_count", 2)), res.get("stem_exceptions", ()))

    rows: list[dict[str, Any]] = []
    for text, language, norm, tokens in zip(texts, languages, norms, all_tokens):
        kept = remove_stopwords(tokens, language, res)
        stems = stemmer.stem_tokens(kept, language)
        # A stem can be a stop word (የዛሬው -> ዛሬ), so stop words are removed again.
        tfidf_tokens = remove_stopwords(stems, language, res) if use_stems else kept
        emojis = find_emojis(text)
        first = tokens[0] if tokens else ""
        lex_pos, lex_neg = count_sentiment_words(norm, res)
        rows.append(
            {
                "text_embed": make_text_embed(text),
                "text_tokens": " ".join(kept),
                "text_stem": " ".join(stems),
                "text_tfidf": " ".join(tfidf_tokens),
                "n_tokens": len(kept),
                "n_emoji": len(emojis),
                "emoji_pos": sum(e in res["emoji_pos"] for e in emojis),
                "emoji_neg": sum(e in res["emoji_neg"] for e in emojis),
                "lex_pos": lex_pos,
                "lex_neg": lex_neg,
                "is_question": int(("?" in text) or ("፧" in text) or (first in _QUESTION_WORDS)),
            }
        )
    features = pd.DataFrame(rows, index=out.index)
    for col in features.columns:
        out[col] = features[col]
    logger.info(
        "Preprocessed %d comments. With a positive indicator: %.1f%%, negative: %.1f%%, questions: %.1f%%.",
        len(out),
        100 * ((out["lex_pos"] + out["emoji_pos"]) > 0).mean() if len(out) else 0,
        100 * ((out["lex_neg"] + out["emoji_neg"]) > 0).mean() if len(out) else 0,
        100 * out["is_question"].mean() if len(out) else 0,
    )
    n_tok = sum(len(k.split()) for k in out["text_tokens"])
    changed = sum(a != b for k, s in zip(out["text_tokens"], out["text_stem"]) for a, b in zip(k.split(), s.split()))
    logger.info(
        "Stemming %s: %.1f%% of tokens shortened; distinct words %d -> %d.",
        "ON" if use_stems else "OFF (stems are computed for the ablation only)",
        100 * changed / n_tok if n_tok else 0,
        len(set(" ".join(out["text_tokens"]).split())),
        len(set(" ".join(out["text_stem"]).split())),
    )
    return out
