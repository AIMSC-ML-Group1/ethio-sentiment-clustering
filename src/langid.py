"""Stage 3 - detect the script and the language of every comment.

Takes in : the clean table.
Returns  : the same table with new columns
           script          ethiopic | latin | other | none
           language        am | ti | en | om | am_latn | emoji_only | other | und
           lang_confidence number from 0 to 1 (how sure the rule is)
           is_code_mixed   True if two scripts or two languages are mixed
           lang_method     which method decided ("rules" or "glotlid")

Language codes: am = Amharic, ti = Tigrinya, en = English, om = Afaan Oromoo,
am_latn = Amharic written with Latin letters, und = undetermined.

Method (and why)
----------------
1. Script rule. Ethiopic letters mean Amharic or Tigrinya; Latin letters
   mean English, Afaan Oromoo or Latin-letter Amharic. This step is almost
   never wrong and works even for one-word comments.
2. Function-word rule. Very common small words ("ነው", "the", "fi") differ
   between languages. We count them and pick the language with most hits.
3. Optional: the GlotLID model for Latin-script comments (config:
   ``langid.use_glotlid``). Its authors warn that it is weak on very short
   text, so it is only used for comments with 3 or more words.

Rejected alternative: a model alone. Language-ID models are trained on long,
clean sentences and make many mistakes on short social-media comments.
The accuracy of this stage is measured later on your manual sample.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .textutils import ETHIOPIC_LETTERS, count_scripts
from .utils import get_logger

logger = get_logger("langid")

_ETH_TOKEN_RE = re.compile(f"[{ETHIOPIC_LETTERS}]+")
_LAT_TOKEN_RE = re.compile(r"[a-z']+")

# --- Ethiopic script: Amharic vs Tigrinya markers --------------------------- #
AM_MARKERS = {"ነው", "እና", "ላይ", "ውስጥ", "ነበር", "እንደ", "ወደ", "ይህ", "ናቸው", "ግን", "በጣም", "ነገር", "ደግሞ",
              "አይደለም", "የለም", "እንዴት", "ለምን", "ጋር", "ብቻ", "ሁሉ", "ነን", "ነህ", "አለ", "እኛ", "እኔ"}
TI_MARKERS = {"እዩ", "ኢዩ", "ኣብ", "ናይ", "እዚ", "እቲ", "ኣሎ", "ድማ", "እዮም", "ኣይኮነን", "ከም", "ንሕና", "እዛ",
              "ኣለኹ", "ብጣዕሚ", "እንታይ", "ስለምንታይ", "ምስ", "ግና", "ኣለዎ", "ኣብዚ", "ንዓኻ", "ኢና", "ኣለና"}

# --- Latin script: English vs Afaan Oromoo vs Latin-letter Amharic ----------- #
EN_WORDS = {
    "the", "is", "are", "was", "were", "and", "of", "to", "in", "for", "this", "that", "it", "you", "we", "they",
    "he", "she", "not", "no", "but", "with", "have", "has", "be", "on", "at", "as", "by", "from", "all", "so",
    "what", "why", "how", "who", "when", "where", "your", "our", "their", "his", "her", "my", "me", "us", "them",
    "do", "does", "did", "will", "would", "can", "should", "just", "very", "more", "about", "there", "if", "or",
    "an", "a", "i", "am", "good", "great", "nice", "love", "thanks", "thank", "wow", "please", "god", "bless",
    "people", "country", "government", "news", "video", "like", "best", "bad", "really", "always", "never",
    "ok", "okay", "yes", "hi", "hello", "these", "those", "than", "then", "because", "only", "also", "too", "much", "many", "one", "now", "its",
}
OM_WORDS = {
    "fi", "kan", "akka", "irra", "irraa", "keessa", "keessatti", "jira", "jiru", "dha", "hin", "kana", "sana",
    "kun", "ni", "waan", "garuu", "yoo", "isaan", "nuti", "ani", "ati", "inni", "isheen", "maal", "eessa",
    "galatoomaa", "galatoomi", "baay'ee", "baayee", "gaarii", "nagaa", "ummata", "oromoo", "oromiyaa", "biyya",
    "keenya", "koo", "kee", "tokko", "hunda", "jedhe", "ta'e", "akkam", "waaqayyo", "rabbi", "bilisummaa",
    "dhugaa", "jiraadhu", "jiraadhaa", "nama", "namni", "mootummaa", "immoo", "yeroo", "amma", "isin", "eenyu",
}
AM_LATN_WORDS = {
    "betam", "konjo", "ende", "gin", "eko", "yihe", "egziabher", "egziabeher", "amlak", "selam", "ameseginalehu",
    "amesegnalehu", "tebarek", "tebareku", "yibarkih", "yibarkachu", "wendime", "ehite", "gobez", "des", "yilal",
    "nachew", "alew", "yelem", "aydelem", "lemin", "bezu", "ewedalehu", "ewedihalehu", "arif", "tiru", "new",
    "nen", "neber", "enante", "ante", "anchi", "esu", "egna", "hulum", "wede", "wust", "min", "endet", "yene",
    "ethiopiaye", "hagere", "hager", "ayzoh", "ayzosh", "berta", "bertu", "enkuan", "melkam", "fikir", "dess",
}
_OM_VOWEL_RE = re.compile(r"aa|ii|uu")  # long vowels are typical for Oromo spelling

_GLOTLID_MAP = {"eng_Latn": "en", "gaz_Latn": "om", "orm_Latn": "om", "amh_Ethi": "am", "tir_Ethi": "ti", "amh_Latn": "am_latn"}


def detect_language(text: str) -> dict[str, Any]:
    """Classify one comment with the script rule and the function-word rule.

    Returns:
        dict with script, language, lang_confidence, is_code_mixed, lang_method.
    """
    text = str(text)
    counts = count_scripts(text)
    eth, lat, other = counts["ethiopic"], counts["latin"], counts["other"]
    letters = eth + lat + other
    result: dict[str, Any] = {"script": "none", "language": "und", "lang_confidence": 0.0,
                              "is_code_mixed": False, "lang_method": "rules"}

    if letters == 0:
        if counts["emoji"] > 0:
            result.update(language="emoji_only", lang_confidence=1.0)
        return result
    if other / letters > 0.5:
        result.update(script="other", language="other", lang_confidence=0.9)
        return result

    # Two scripts in one comment = code-mixed. The smaller script must have
    # at least 3 letters and at least 10% of all letters.
    mixed_scripts = min(eth, lat) >= 3 and min(eth, lat) / max(eth + lat, 1) >= 0.1

    if eth >= lat:  # ---------------- Ethiopic script ----------------------- #
        tokens = set(_ETH_TOKEN_RE.findall(text))
        am_hits, ti_hits = len(tokens & AM_MARKERS), len(tokens & TI_MARKERS)
        if ti_hits > am_hits:
            language, conf = "ti", min(0.6 + 0.1 * ti_hits, 0.95)
        else:
            # Amharic is the default for Ethiopic script in Ethiopian media.
            language, conf = "am", (min(0.8 + 0.05 * am_hits, 0.98) if am_hits else 0.7)
        result.update(script="ethiopic", language=language, lang_confidence=round(conf, 2), is_code_mixed=mixed_scripts)
        return result

    # ---------------------------- Latin script ------------------------------ #
    tokens = _LAT_TOKEN_RE.findall(text.lower())
    n = max(len(tokens), 1)
    scores = {
        "en": sum(t in EN_WORDS for t in tokens) / n,
        "om": sum((t in OM_WORDS) or bool(_OM_VOWEL_RE.search(t)) for t in tokens) / n,
        "am_latn": sum(t in AM_LATN_WORDS for t in tokens) / n,
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, best_score), (_, second_score) = ranked[0], ranked[1]
    if best_score == 0:
        result.update(script="latin", language="und", lang_confidence=0.0, is_code_mixed=mixed_scripts)
        return result
    confidence = round(min(0.5 + best_score / 2, 0.95) if best_score > second_score else 0.4, 2)
    mixed_languages = len(tokens) >= 4 and second_score >= 0.25
    result.update(script="latin", language=best, lang_confidence=confidence,
                  is_code_mixed=bool(mixed_scripts or mixed_languages))
    return result


def _load_glotlid() -> Any | None:
    """Try to load the optional GlotLID model. Returns None if anything fails."""
    try:
        import fasttext  # type: ignore
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")
        return fasttext.load_model(path)
    except Exception as err:  # not installed, no internet, ...
        logger.warning("GlotLID is not available (%s). Using the rules only.", type(err).__name__)
        return None


def add_language_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add the language columns to the table (see module text for the columns)."""
    out = df.copy()
    # The column names come from detect_language(""), so an empty table
    # still gets every language column (and does not crash below).
    detected = pd.DataFrame([detect_language(t) for t in out["text"]], index=out.index,
                            columns=list(detect_language("").keys()))

    lcfg = cfg.get("langid", {})
    if lcfg.get("use_glotlid", False):
        model = _load_glotlid()
        if model is not None:
            threshold = float(lcfg.get("glotlid_min_probability", 0.6))
            changed = 0
            for idx, text in out["text"].items():
                if detected.at[idx, "script"] != "latin" or len(str(text).split()) < 3:
                    continue
                labels, probs = model.predict(str(text).replace("\n", " "), k=1)
                code = labels[0].replace("__label__", "")
                if probs[0] >= threshold and code in _GLOTLID_MAP:
                    detected.at[idx, "language"] = _GLOTLID_MAP[code]
                    detected.at[idx, "lang_confidence"] = round(float(probs[0]), 2)
                    detected.at[idx, "lang_method"] = "glotlid"
                    changed += 1
            logger.info("GlotLID decided %d Latin-script comments.", changed)

    for col in detected.columns:
        out[col] = detected[col]
    shares = out["language"].value_counts(normalize=True).round(3).to_dict()
    logger.info("Language shares: %s", shares)
    return out


def language_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Table: number and percentage of comments per language (for the report)."""
    counts = df["language"].value_counts()
    table = pd.DataFrame({"language": counts.index, "comments": counts.values})
    table["percent"] = (100 * table["comments"] / max(len(df), 1)).round(2)
    table["code_mixed"] = [int(df.loc[df["language"] == lang, "is_code_mixed"].sum()) for lang in table["language"]]
    return table
