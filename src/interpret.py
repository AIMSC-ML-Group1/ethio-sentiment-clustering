"""Stage 7 - cluster analysis and sentiment identification.

Takes in : the analysis table, the feature matrix and the cluster labels.
Returns  : tables for the report: cluster sizes, dominant words, example
           comments, separation, cluster -> sentiment mapping, aspects of
           the institute per cluster, and sentiment by source, source type
           (official / media / other), topic, month and language.

How a cluster gets its sentiment name
-------------------------------------
Clusters are only numbers (0, 1, 2). The mapping uses sentiment indicators:
for each cluster we compute the share of comments with more positive than
negative indicators (words + emojis), and the opposite share.
    highest (positive share - negative share)  -> Positive
    lowest                                     -> Negative
    the remaining cluster                      -> Neutral
You must then READ the representative comments and confirm or correct the
mapping. Your manual labels validate it afterwards (evaluate module).

One institute, many channels
----------------------------
All comments are about one institute (Ethio Telecom), but they come from
its official channels, from media channels and from channels found by
YouTube search. Search can add many small channels with only a few
comments each. A percentage of 7 comments says nothing and makes the
figure unreadable, so ``sentiment_by_source`` pools every source with
fewer than ``interpret.min_comments_per_source`` comments into one group,
"Other channels (< N comments each)". The column ``source_type`` (official
/ media / other) gives a second, coarser comparison that needs no pooling.

Topic (video) and aspect (comment)
----------------------------------
``assign_topics`` gives a comment the topic of its VIDEO (from the title).
With one institute, the comment itself often talks about something else
than the video (a price video gets comments about the network).
``aspect_table`` therefore counts, per cluster, how many comments mention
each topic group's keywords in the COMMENT text. It is a rough keyword
count (a comment can mention several aspects, and a short keyword can
appear inside another word), meant to describe the clusters, not to
classify comments.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import pairwise_distances, silhouette_samples

from .preprocess import normalize_amharic
from .utils import get_logger

logger = get_logger("interpret")

# YouTube category numbers (the most common ones for media channels).
YOUTUBE_CATEGORIES = {
    "1": "Film & Animation", "2": "Autos & Vehicles", "10": "Music", "15": "Pets & Animals", "17": "Sports",
    "19": "Travel & Events", "20": "Gaming", "22": "People & Blogs", "23": "Comedy", "24": "Entertainment",
    "25": "News & Politics", "26": "Howto & Style", "27": "Education", "28": "Science & Technology",
    "29": "Nonprofits & Activism",
}

# Columns added by the institute rule (collect + clean). Older files do not
# have them; they are then filled with "" so nothing crashes.
INSTITUTE_COLUMNS = ("source_type", "about_match", "about_terms")


def ensure_institute_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure ``source_type``, ``about_match`` and ``about_terms`` exist (as text, "" if missing)."""
    for col in INSTITUTE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    return df


def other_sources_label(min_comments: int) -> str:
    """Name of the group that holds the small sources."""
    return f"Other channels (< {min_comments} comments each)"


def cluster_sizes(labels: np.ndarray, k: int) -> pd.DataFrame:
    """Number and percentage of comments in each cluster."""
    counts = np.bincount(labels, minlength=k)
    return pd.DataFrame({"cluster": range(k), "comments": counts, "percent": (100 * counts / max(counts.sum(), 1)).round(2)})


def top_terms(df: pd.DataFrame, labels: np.ndarray, k: int, n_terms: int = 15, script: str | None = None) -> pd.DataFrame:
    """Dominant words and two-word phrases per cluster.

    Method: class-based TF-IDF. All comments of a cluster are treated as one
    long document; a term scores high if it is frequent in this cluster and
    rare in the others. Plain frequency would show the same common words in
    every cluster.

    Args:
        script: None = all tokens; "ethiopic" or "latin" = only that script.
    """
    texts = df["text_tfidf"].fillna("").astype(str)
    if script == "ethiopic":
        texts = texts.map(lambda t: " ".join(w for w in t.split() if w[0] >= "\u1200"))
    elif script == "latin":
        texts = texts.map(lambda t: " ".join(w for w in t.split() if w[0] < "\u1200"))
    min_df = 3 if len(texts) >= 300 else 1
    try:
        vec = CountVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=min_df, lowercase=False)
        M = vec.fit_transform(texts)
    except ValueError:  # empty vocabulary
        return pd.DataFrame(columns=["cluster", "rank", "term", "score", "count"])
    vocab = np.array(vec.get_feature_names_out())
    per_cluster = np.vstack([np.asarray(M[labels == c].sum(axis=0)).ravel() for c in range(k)]).astype(float)
    tf = per_cluster / np.maximum(per_cluster.sum(axis=1, keepdims=True), 1)
    avg_words = per_cluster.sum() / k
    idf = np.log(1 + avg_words / np.maximum(per_cluster.sum(axis=0), 1))
    scores = tf * idf
    rows = []
    for c in range(k):
        for rank, j in enumerate(np.argsort(-scores[c])[:n_terms], start=1):
            if per_cluster[c, j] > 0:
                rows.append({"cluster": c, "rank": rank, "term": vocab[j], "score": round(float(scores[c, j]), 5),
                             "count": int(per_cluster[c, j])})
    return pd.DataFrame(rows)


def term_frequencies(df: pd.DataFrame, labels: np.ndarray, cluster: int, script: str, top: int = 80) -> dict[str, int]:
    """Word counts of one cluster for one script (input for the word clouds)."""
    counts: dict[str, int] = {}
    for text in df.loc[labels == cluster, "text_tfidf"].fillna("").astype(str):
        for word in text.split():
            if (word[0] >= "\u1200") == (script == "ethiopic"):
                counts[word] = counts.get(word, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1])[:top])


def representative_comments(
    df: pd.DataFrame, X: np.ndarray, labels: np.ndarray, k: int, n: int = 10, medoid_rows: np.ndarray | None = None
) -> pd.DataFrame:
    """The comments closest to each cluster centre (most typical members).

    For K-Medoids the medoid itself (a real comment) is listed first.
    """
    rows = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            continue
        centre = X[medoid_rows[c]] if medoid_rows is not None else X[members].mean(axis=0)
        dist = np.linalg.norm(X[members] - centre, axis=1)
        for rank, j in enumerate(np.argsort(dist)[:n], start=1):
            row = df.iloc[members[j]]
            source_type = row.get("source_type", "")
            rows.append({"cluster": c, "rank": rank, "distance_to_centre": round(float(dist[j]), 4),
                         "source": row["source"], "source_type": "" if pd.isna(source_type) else source_type,
                         "language": row["language"], "text": row["text"]})
    return pd.DataFrame(rows)


def separation_tables(X: np.ndarray, labels: np.ndarray, k: int, seed: int, max_points: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster similarity and separation.

    Returns:
        centre_distances: k x k table of distances between cluster centres
            (larger = more different clusters).
        cohesion: per cluster, the mean distance to its own centre (smaller
            = tighter) and the mean silhouette of its members.
    """
    centres = np.vstack([X[labels == c].mean(axis=0) for c in range(k)])
    names = [f"cluster_{c}" for c in range(k)]
    centre_distances = pd.DataFrame(pairwise_distances(centres), index=names, columns=names).round(4)

    idx = np.arange(len(X))
    if len(X) > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), size=max_points, replace=False))
    sil = silhouette_samples(X[idx], labels[idx]) if len(np.unique(labels[idx])) > 1 else np.zeros(len(idx))
    rows = []
    for c in range(k):
        members = labels == c
        rows.append({
            "cluster": c,
            "mean_distance_to_own_centre": round(float(np.linalg.norm(X[members] - centres[c], axis=1).mean()), 4),
            "mean_silhouette": round(float(sil[labels[idx] == c].mean()), 4) if np.any(labels[idx] == c) else np.nan,
            "share_negative_silhouette": round(float((sil[labels[idx] == c] < 0).mean()), 4) if np.any(labels[idx] == c) else np.nan,
        })
    return centre_distances, pd.DataFrame(rows)


def indicator_profile(df: pd.DataFrame, labels: np.ndarray, k: int) -> pd.DataFrame:
    """Sentiment indicator statistics per cluster (the basis of the mapping)."""
    pos = df["lex_pos"].to_numpy() + df["emoji_pos"].to_numpy()
    neg = df["lex_neg"].to_numpy() + df["emoji_neg"].to_numpy()
    question = df["is_question"].to_numpy()
    rows = []
    for c in range(k):
        m = labels == c
        n = max(int(m.sum()), 1)
        share_pos, share_neg = float((pos[m] > neg[m]).sum() / n), float((neg[m] > pos[m]).sum() / n)
        rows.append({
            "cluster": c,
            "comments": int(m.sum()),
            "share_positive_indicators": round(share_pos, 4),
            "share_negative_indicators": round(share_neg, 4),
            "share_no_indicator": round(float(((pos[m] == 0) & (neg[m] == 0)).sum() / n), 4),
            "share_questions": round(float(question[m].sum() / n), 4),
            "net_score": round(share_pos - share_neg, 4),
            "mean_tokens": round(float(df["n_tokens"].to_numpy()[m].mean()) if m.any() else 0.0, 2),
        })
    return pd.DataFrame(rows)


def map_clusters_to_sentiment(profile: pd.DataFrame, min_gap: float = 0.05) -> tuple[dict[int, str], str]:
    """Give each cluster a sentiment name from its indicator profile.

    Returns:
        mapping: cluster number -> "positive" / "negative" / "neutral".
        note: a warning text if the clusters hardly differ in sentiment
            indicators (then the mapping is weak and must be said so).
    """
    ordered = profile.sort_values("net_score", ascending=False)
    clusters = ordered["cluster"].astype(int).tolist()
    if len(clusters) != 3:
        raise ValueError("The sentiment mapping is defined for exactly 3 clusters.")
    mapping = {clusters[0]: "positive", clusters[2]: "negative", clusters[1]: "neutral"}
    nets = ordered["net_score"].tolist()
    gap = min(nets[0] - nets[1], nets[1] - nets[2])
    note = ""
    if gap < min_gap:
        note = (f"WEAK MAPPING: the smallest difference in net indicator score between clusters is {gap:.3f} "
                f"(< {min_gap}). The clusters are probably NOT separated by sentiment. Read the representative "
                f"comments and report this honestly.")
        logger.warning(note)
    return mapping, note


def assign_topics(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Give every comment the topic of its video.

    A video's topic is the first keyword group (config ``interpret.topics``)
    that matches its title; otherwise its YouTube category name.
    """
    keyword_groups: dict[str, list[str]] = cfg.get("interpret", {}).get("topics", {}) or {}

    def topic_of(title: Any, category: Any) -> str:
        t = normalize_amharic(str(title).lower())
        for topic, keywords in keyword_groups.items():
            if any(normalize_amharic(str(kw).lower()) in t for kw in keywords):
                return topic
        cat = str(category).split(".")[0]
        return YOUTUBE_CATEGORIES.get(cat, "Other")

    return pd.Series([topic_of(t, c) for t, c in zip(df["video_title"], df["video_category_id"])], index=df.index, name="topic")


def aspect_table(df: pd.DataFrame, cfg: dict[str, Any], cluster_col: str = "cluster",
                 mapping: dict[int, str] | None = None) -> pd.DataFrame:
    """Which aspects of the institute do the comments of each cluster talk about?

    Uses the same keyword groups as :func:`assign_topics` (config
    ``interpret.topics``), but looks in the COMMENT text, not in the video
    title. A comment can mention several aspects, so the columns do not add
    up to 100%. The last row counts comments with no aspect keyword.

    Args:
        df: comments with the columns ``text`` and ``cluster_col``.
        mapping: optional cluster -> sentiment name (used in column names).

    Returns:
        One row per aspect. For every cluster two columns: the number of its
        comments that mention the aspect, and that number as % of the
        cluster. The last two columns are for all comments together.
    """
    keyword_groups: dict[str, list[str]] = cfg.get("interpret", {}).get("topics", {}) or {}
    texts = df["text"].fillna("").astype(str).map(lambda t: normalize_amharic(t.lower()))
    groups = {aspect: [normalize_amharic(str(kw).lower()) for kw in kws] for aspect, kws in keyword_groups.items()}
    hits = pd.DataFrame({aspect: texts.map(lambda t, kws=kws: any(kw in t for kw in kws))
                         for aspect, kws in groups.items()}, index=df.index)
    hits["(no aspect keyword)"] = ~hits.any(axis=1)
    clusters = df[cluster_col].to_numpy()

    table = pd.DataFrame({"aspect": hits.columns})
    for c in sorted(pd.unique(clusters)):
        m = clusters == c
        name = f"cluster_{int(c)}" + (f"_{mapping[int(c)]}" if mapping and int(c) in mapping else "")
        counts = hits[m].sum(axis=0).to_numpy(int)
        table[f"{name}_comments"] = counts
        table[f"{name}_percent"] = (100 * counts / max(int(m.sum()), 1)).round(2)
    counts = hits.sum(axis=0).to_numpy(int)
    table["all_comments"] = counts
    table["all_percent"] = (100 * counts / max(len(df), 1)).round(2)
    return table


def pool_small_groups(values: pd.Series, min_comments: int, other_label: str) -> pd.Series:
    """Replace every value that occurs fewer than ``min_comments`` times by ``other_label``.

    Nothing is pooled when only one value is small (a group of one is no
    better than the value itself).
    """
    counts = values.value_counts()
    small = counts.index[counts < min_comments]
    if len(small) < 2:
        return values
    return values.where(~values.isin(small), other_label)


def sentiment_by_source(df: pd.DataFrame, min_comments: int = 100, by: str = "source",
                        sentiment_col: str = "sentiment") -> tuple[pd.DataFrame, pd.Series]:
    """Sentiment per source, with the small sources pooled into one group.

    Returns:
        (table, pooled source column). The table is sorted by the number of
        comments, largest first; the pooled group is always the last row.
        Use the pooled column for the association test too, so that tiny
        groups do not break the chi-square test.
    """
    other = other_sources_label(min_comments)
    pooled = pool_small_groups(df[by].fillna("").astype(str), min_comments, other)
    table = sentiment_distribution(df.assign(**{by: pooled}), by, sentiment_col)
    table["_other"] = table[by] == other
    table = table.sort_values(["_other", "comments"], ascending=[True, False]).drop(columns="_other")
    return table.reset_index(drop=True), pooled


def sentiment_distribution(df: pd.DataFrame, by: str, sentiment_col: str = "sentiment") -> pd.DataFrame:
    """Percentage of positive / negative / neutral comments for each value of ``by``."""
    counts = pd.crosstab(df[by], df[sentiment_col]).reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    percent = (100 * counts.div(counts.sum(axis=1).replace(0, 1), axis=0)).round(2)
    percent.insert(0, "comments", counts.sum(axis=1))
    return percent.reset_index()


def association_test(df: pd.DataFrame, by: str, sentiment_col: str = "sentiment") -> dict[str, Any]:
    """Chi-square test: is sentiment related to ``by`` (e.g. the media source)?

    Cramer's V measures the strength of the relation: 0 = none, 1 = perfect.
    With thousands of comments the p-value is almost always tiny, so report
    Cramer's V as well.
    """
    table = pd.crosstab(df[by], df[sentiment_col])
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"by": by, "chi2": None, "p_value": None, "cramers_v": None, "note": "not enough groups"}
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
    return {"by": by, "chi2": round(float(chi2), 3), "dof": int(dof), "p_value": float(p), "cramers_v": round(v, 4)}
