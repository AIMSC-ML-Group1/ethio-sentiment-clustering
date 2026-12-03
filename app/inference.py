"""Place one new comment in the final K-Means clusters, exactly as the pipeline would.

No Streamlit here, so this module can be tested on its own.

The steps mirror ``src.vectorize.build_features`` for the main variant
``emb_centered_sent`` and reuse the project's own text functions
(``detect_language``, ``normalize_for_matching``, ``count_sentiment_words``,
``tokenize``, ``remove_stopwords``, ``make_text_embed``, ``find_emojis``):

1. language: the project's rule-based detector. Only am / en were clustered.
2. embedding: ``"query: " + make_text_embed(text)`` with multilingual-e5-base,
   unit length.
3. centring: minus the overall mean and the mean of the comment's language.
   The pipeline ALSO subtracted the mean of the comment's video; a typed
   comment has no video, so this step is skipped (cost measured in
   ``scripts/export_app_artifacts.py``, stored in ``inference.json``).
4. unit length, then the saved PCA projection and block scale.
5. positive / negative indicators (words + emojis): log(1 + count),
   standardised with the training mean and spread, times sqrt(weight / 2).
6. nearest of the three saved K-Means centres (Euclidean distance).

The numbers in ``app/artifacts`` are produced and verified by
``scripts/export_app_artifacts.py``.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.langid import detect_language  # noqa: E402
from src.preprocess import (  # noqa: E402
    _AM_NEGATORS,
    _CLAUSE_END_RE,
    _EN_NEGATIONS,
    count_sentiment_words,
    load_resources,
    make_text_embed,
    normalize_for_matching,
    remove_stopwords,
    tokenize,
)
from src.textutils import find_emojis  # noqa: E402

Encoder = Callable[[list[str]], np.ndarray]


@dataclass
class Artifacts:
    """The exported parameters (see ``scripts/export_app_artifacts.py``)."""

    info: dict[str, Any]
    global_mean: np.ndarray
    language_means: dict[str, np.ndarray]
    pca_mean: np.ndarray
    projection: np.ndarray
    pca_scale: float
    sent_mean: np.ndarray
    sent_std: np.ndarray
    sent_factor: float
    centers: np.ndarray

    @property
    def cluster_sentiment(self) -> dict[int, str]:
        return {int(k): v for k, v in self.info["cluster_sentiment"].items()}


def load_artifacts(directory: Path = ARTIFACTS_DIR) -> Artifacts:
    info = json.loads((directory / "inference.json").read_text(encoding="utf-8"))
    with np.load(directory / "inference.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    langs = list(info["languages"])
    return Artifacts(
        info=info,
        global_mean=arrays["global_mean"],
        language_means={g: arrays["language_means"][i] for i, g in enumerate(langs)},
        pca_mean=arrays["pca_mean"],
        projection=arrays["projection"],
        pca_scale=float(arrays["pca_scale"]),
        sent_mean=arrays["sent_mean"],
        sent_std=arrays["sent_std"],
        sent_factor=float(arrays["sent_factor"]),
        centers=arrays["centers"],
    )


def load_encoder(model_name: str, max_seq_length: int = 128) -> Encoder:
    """Load the sentence-transformers model once and return an encode function."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = max_seq_length

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, batch_size=1, convert_to_numpy=True, normalize_embeddings=True))

    return encode


# --------------------------------------------------------------------------- #
# Indicator words, with their positions (for highlighting)
# --------------------------------------------------------------------------- #
@dataclass
class IndicatorMatch:
    start: int          # position in the normalised text
    end: int
    word: str
    listed_as: str      # "positive" or "negative" in the word list
    counted_as: str     # after the negation rule
    negated: bool


def find_indicator_words(norm_text: str, res: dict[str, Any]) -> list[IndicatorMatch]:
    """The matches that ``src.preprocess.count_sentiment_words`` counts, with positions.

    Same patterns and the same negation rule (the project's own compiled
    patterns and negator lists are reused). ``tests/test_app_inference.py``
    checks that the counts equal ``count_sentiment_words`` exactly.
    """
    out: list[IndicatorMatch] = []
    for polarity, other in (("positive", "negative"), ("negative", "positive")):
        pattern = res["lex_pos" if polarity == "positive" else "lex_neg"]
        for match in pattern.finditer(norm_text):
            clause = _CLAUSE_END_RE.split(norm_text[: match.start()])[-1]
            before = clause.split()[-2:]
            after = " ".join(norm_text[match.end():].split()[:3])
            negated = any(tok in _EN_NEGATIONS or tok.endswith("n't") for tok in before) or any(
                neg in after for neg in _AM_NEGATORS
            )
            out.append(IndicatorMatch(match.start(), match.end(), match.group(0), polarity,
                                      other if negated else polarity, negated))
    return sorted(out, key=lambda m: m.start)


# --------------------------------------------------------------------------- #
# One comment
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    text: str
    language: str
    language_confidence: float
    code_mixed: bool
    supported: bool
    reason: str = ""
    normalised_text: str = ""
    matches: list[IndicatorMatch] = field(default_factory=list)
    positive_words: int = 0
    negative_words: int = 0
    positive_emojis: list[str] = field(default_factory=list)
    negative_emojis: list[str] = field(default_factory=list)
    n_tokens: int = 0
    distances: dict[int, float] = field(default_factory=dict)
    cluster: int | None = None
    sentiment: str | None = None
    features: np.ndarray | None = None

    @property
    def positive_total(self) -> int:
        return self.positive_words + len(self.positive_emojis)

    @property
    def negative_total(self) -> int:
        return self.negative_words + len(self.negative_emojis)


def analyse_text(text: str, res: dict[str, Any], art: Artifacts) -> Prediction:
    """Everything except the embedding: language, indicator words, emojis, token count."""
    text = str(text).strip()
    lang = detect_language(text)
    norm = normalize_for_matching(text)
    language = str(lang["language"])
    pred = Prediction(text=text, language=language, language_confidence=float(lang["lang_confidence"]),
                      code_mixed=bool(lang["is_code_mixed"]), supported=True, normalised_text=norm)
    pred.matches = find_indicator_words(norm, res)
    pos, neg = count_sentiment_words(norm, res)
    pred.positive_words, pred.negative_words = pos, neg
    emojis = find_emojis(text)
    pred.positive_emojis = [e for e in emojis if e in res["emoji_pos"]]
    pred.negative_emojis = [e for e in emojis if e in res["emoji_neg"]]
    pred.n_tokens = len(remove_stopwords(tokenize(norm), language, res))

    min_tokens = int(art.info.get("min_tokens", 1))
    if language not in art.language_means:
        pred.supported = False
        pred.reason = (f"The detected language is '{language}'. Only comments in "
                       f"{', '.join(art.info['languages'])} were clustered, so this comment cannot be placed.")
    elif pred.n_tokens < min_tokens:
        pred.supported = False
        pred.reason = ("Too few words are left after removing stop words. The pipeline does not cluster "
                       f"such comments (min_tokens = {min_tokens}).")
    return pred


def featurize(embedding: np.ndarray, language: str, positive_total: float, negative_total: float,
              art: Artifacts) -> np.ndarray:
    """52 features of one comment (language centring only - no video centring)."""
    e = np.asarray(embedding, dtype=np.float64).reshape(-1)
    e = e - art.global_mean - art.language_means[language]
    norm = np.linalg.norm(e)
    if norm > 0:
        e = e / norm
    block = ((e - art.pca_mean) @ art.projection) / art.pca_scale
    s = np.log1p(np.array([positive_total, negative_total], dtype=np.float64))
    s = (s - art.sent_mean) / art.sent_std * art.sent_factor
    return np.concatenate([block, s])


def assign(features: np.ndarray, art: Artifacts) -> tuple[int, dict[int, float]]:
    d = np.sqrt(((art.centers - features[None, :]) ** 2).sum(axis=1))
    return int(d.argmin()), {i: float(v) for i, v in enumerate(d)}


def predict(text: str, encoder: Encoder, res: dict[str, Any], art: Artifacts) -> Prediction:
    """Full path for one comment."""
    pred = analyse_text(text, res, art)
    if not pred.supported:
        return pred
    prefix = str(art.info.get("text_prefix", ""))
    emb = encoder([prefix + make_text_embed(pred.text)])[0]
    pred.features = featurize(emb, pred.language, pred.positive_total, pred.negative_total, art)
    pred.cluster, pred.distances = assign(pred.features, art)
    pred.sentiment = art.cluster_sentiment[pred.cluster]
    return pred


__all__ = [
    "Artifacts", "IndicatorMatch", "Prediction", "analyse_text", "assign", "featurize",
    "find_indicator_words", "load_artifacts", "load_encoder", "load_resources", "predict",
]
