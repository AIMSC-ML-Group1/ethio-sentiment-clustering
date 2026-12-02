"""Stage 5 - turn comments into numbers (the feature matrix).

Takes in : the analysis table (preprocessed comments in the chosen languages).
Returns  : a matrix X with one row per comment. ALL three clustering
           algorithms use this same matrix, so the comparison is fair.

Five representations ("variants") can be built. One is the main one; the
others are compared in an ablation table (an ablation removes one idea at a
time to see what each idea contributes).

    tfidf              TF-IDF on character n-grams, reduced with SVD (baseline)
    tfidf_nostem       the same on the tokens BEFORE stemming (shows what stemming adds)
    emb_raw           sentence embeddings, reduced with PCA
    emb_centered       embeddings minus the language mean and the video mean
    emb_centered_sent  emb_centered plus sentiment indicator features  (main)

Key ideas (and why)
-------------------
* Sentence embedding: a list of numbers that represents the meaning of a
  whole comment. A multilingual model puts Amharic and English comments in
  one shared space.
* Centering. Raw embeddings group comments by LANGUAGE and by TOPIC, because
  these are the biggest differences between texts. Subtracting the average
  embedding of each language and of each video removes what the comments of
  a group share, and keeps how they differ inside the group (tone, opinion).
  Cost: real sentiment differences BETWEEN videos are also reduced. The
  sentiment features below are not centered, so they keep that information.
* Sentiment features: counts of positive / negative words and emojis
  (a question flag is optional, see :func:`sentiment_block`). They are
  "sentiment indicators", not labels - the method stays unsupervised.
* PCA: reduces 768 numbers to about 50. Distances in very high dimensions
  are almost equal for all pairs, which hurts clustering.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .utils import get_logger

logger = get_logger("vectorize")

VARIANTS = ("tfidf", "tfidf_nostem", "emb_raw", "emb_centered", "emb_centered_sent")
TFIDF_COLUMNS = {"tfidf": "text_tfidf", "tfidf_nostem": "text_tokens"}  # variants without embeddings
Encoder = Callable[[list[str]], np.ndarray]


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
def embed_texts(texts: list[str], cfg: dict[str, Any], encoder: Encoder | None = None) -> np.ndarray:
    """Compute one embedding per text with a sentence-transformers model.

    Args:
        texts: the ``text_embed`` column.
        cfg: full config; the ``vectorize`` section is used.
        encoder: optional replacement function (used by the offline tests).

    Returns:
        Array of shape (number of texts, embedding size), rows have length 1.
    """
    v = cfg["vectorize"]
    if encoder is not None:
        return normalize(np.asarray(encoder(texts), dtype=np.float32))

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as err:
        raise ImportError(
            "The package 'sentence-transformers' is missing. Run: pip install sentence-transformers  "
            "(or set vectorize.main_variant to 'tfidf' in config.yaml to work without it)."
        ) from err

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading embedding model '%s' on %s ...", v["embedding_model"], device)
    model = SentenceTransformer(v["embedding_model"], device=device)
    model.max_seq_length = int(v.get("max_seq_length", 128))  # comments are short
    # The E5 models expect a short prefix before every text.
    prefix = str(v.get("text_prefix", ""))
    embeddings = model.encode(
        [prefix + t for t in texts],
        batch_size=int(v.get("batch_size", 64)),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def load_or_compute_embeddings(
    df: pd.DataFrame, cfg: dict[str, Any], processed_dir: Path, encoder: Encoder | None = None
) -> np.ndarray:
    """Return embeddings for ``df``; reuse the saved file when it still matches.

    The saved file is reused only if the model name and the exact list of
    comment IDs are the same. Embedding is the slowest step, so this saves
    minutes on every re-run and makes the live demo fast.
    """
    emb_path = processed_dir / "embeddings.npy"
    meta_path = processed_dir / "embeddings_meta.json"
    ids = df["comment_id"].astype(str).tolist()
    model_name = "custom-encoder" if encoder is not None else cfg["vectorize"]["embedding_model"]

    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") == model_name and meta.get("comment_ids") == ids:
            logger.info("Using saved embeddings (%s).", emb_path.name)
            return np.load(emb_path)

    embeddings = embed_texts(df["text_embed"].astype(str).tolist(), cfg, encoder)
    np.save(emb_path, embeddings)
    meta_path.write_text(json.dumps({"model": model_name, "comment_ids": ids}), encoding="utf-8")
    logger.info("Saved embeddings: shape %s.", embeddings.shape)
    return embeddings


def center_embeddings(
    embeddings: np.ndarray, df: pd.DataFrame, by_language: bool, by_video: bool, min_group_size: int
) -> np.ndarray:
    """Subtract group averages so that language and topic stop dominating.

    Groups smaller than ``min_group_size`` are left alone, because the
    average of a few comments is too noisy to be a good "topic" estimate.
    """
    E = embeddings.astype(np.float64) - embeddings.mean(axis=0)
    for use, column in ((by_language, "language"), (by_video, "video_id")):
        if not use:
            continue
        codes = df[column].astype(str).to_numpy()
        for group in np.unique(codes):
            idx = np.flatnonzero(codes == group)
            if len(idx) >= min_group_size:
                E[idx] -= E[idx].mean(axis=0)
    return normalize(E).astype(np.float32)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def _pca_block(E: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    """PCA, then scale the block so that its total variance is 1."""
    k = int(min(n_components, E.shape[1], max(E.shape[0] - 1, 1)))
    Z = PCA(n_components=k, random_state=seed).fit_transform(E)
    total_var = float(Z.var(axis=0).sum())
    return Z / np.sqrt(total_var) if total_var > 0 else Z


SENTIMENT_FEATURES = ("positive", "negative", "question")


def sentiment_block(df: pd.DataFrame, weight: float, features: tuple[str, ...] | list[str] = ("positive", "negative")) -> np.ndarray:
    """Sentiment indicator features, scaled to total variance = ``weight``.

    Features: ``positive`` (sentiment words + emojis), ``negative``, and
    optionally ``question`` (question flag). Counts are log-scaled (the 5th
    heart adds less than the 1st) and standardized. ``weight`` is the
    importance of this block relative to the embedding block (total variance 1).

    The question flag is left out by default. On the real data it is true
    for only ~10% of comments, and a rare yes/no feature becomes a huge
    jump after standardizing, so all three algorithms split off "comments
    with a question mark" as one cluster - including angry rhetorical
    questions. The flag is still used to describe clusters.
    """
    unknown = set(features) - set(SENTIMENT_FEATURES)
    if unknown or not features:
        raise ValueError(f"sentiment_features must be a non-empty subset of {SENTIMENT_FEATURES}, got {list(features)}")
    columns = {
        "positive": lambda: np.log1p(df["lex_pos"].to_numpy(float) + df["emoji_pos"].to_numpy(float)),
        "negative": lambda: np.log1p(df["lex_neg"].to_numpy(float) + df["emoji_neg"].to_numpy(float)),
        "question": lambda: df["is_question"].to_numpy(float),
    }
    F = np.column_stack([columns[f]() for f in features])
    std = F.std(axis=0)
    std[std == 0] = 1.0
    F = (F - F.mean(axis=0)) / std
    return F * np.sqrt(weight / F.shape[1])


def tfidf_features(df: pd.DataFrame, cfg: dict[str, Any], seed: int, column: str = "text_tfidf") -> np.ndarray:
    """Baseline: TF-IDF on character n-grams, then SVD (this pair is called LSA).

    Character n-grams (2 to 4 letters) are used instead of words because
    Amharic words change form a lot; n-grams match the shared word parts.
    ``column`` is ``text_tfidf`` (stemmed if stemming is on) or
    ``text_tokens`` (never stemmed). Tables made before stemming existed
    have only ``text_tfidf``, which is then used for both.
    """
    t = cfg["vectorize"].get("tfidf", {})
    texts = df[column if column in df.columns else "text_tfidf"].fillna("").astype(str)
    n_docs = len(texts)
    min_df = int(t.get("min_df", 5)) if n_docs >= 200 else 1
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(int(t.get("ngram_min", 2)), int(t.get("ngram_max", 4))),
        min_df=min_df,
        max_df=float(t.get("max_df", 0.5)),
        max_features=int(t.get("max_features", 30000)),
        sublinear_tf=True,
    )
    M = vec.fit_transform(texts)
    k = int(min(int(t.get("svd_components", 100)), M.shape[1] - 1, n_docs - 1))
    Z = TruncatedSVD(n_components=max(k, 2), random_state=seed).fit_transform(M)
    Z = normalize(Z)
    total_var = float(Z.var(axis=0).sum())
    return (Z / np.sqrt(total_var) if total_var > 0 else Z).astype(np.float32)


# --------------------------------------------------------------------------- #
# Main function
# --------------------------------------------------------------------------- #
def build_features(
    df: pd.DataFrame, cfg: dict[str, Any], variant: str, embeddings: np.ndarray | None = None
) -> np.ndarray:
    """Build the feature matrix for one variant.

    Args:
        df: analysis table (row order = row order of the matrix).
        cfg: full config.
        variant: one of :data:`VARIANTS`.
        embeddings: needed for every variant except ``tfidf`` and
            ``tfidf_nostem``.

    Returns:
        float32 matrix, one row per comment.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose one of {VARIANTS}.")
    v = cfg["vectorize"]
    seed = int(cfg["project"]["seed"])

    if variant in TFIDF_COLUMNS:
        return tfidf_features(df, cfg, seed, TFIDF_COLUMNS[variant])
    if embeddings is None:
        raise ValueError(f"Variant '{variant}' needs embeddings.")
    if len(embeddings) != len(df):
        raise ValueError("Embeddings and table have different numbers of rows.")

    n_comp = int(v.get("pca_components", 50))
    if variant == "emb_raw":
        return _pca_block(normalize(embeddings), n_comp, seed).astype(np.float32)

    centered = center_embeddings(
        embeddings,
        df,
        by_language=bool(v.get("center_by_language", True)),
        by_video=bool(v.get("center_by_video", True)),
        min_group_size=int(v.get("min_group_size", 20)),
    )
    block = _pca_block(centered, n_comp, seed)
    if variant == "emb_centered":
        return block.astype(np.float32)
    features = tuple(v.get("sentiment_features", ("positive", "negative")))
    return np.hstack([block, sentiment_block(df, float(v.get("sentiment_weight", 0.5)), features)]).astype(np.float32)


def needs_embeddings(variants: list[str]) -> bool:
    """True if at least one of the variants uses the embedding model."""
    return any(v not in TFIDF_COLUMNS for v in variants)
