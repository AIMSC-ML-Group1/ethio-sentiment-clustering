"""Stage 7 - evaluation: annotation sample, metrics, timing, comparisons.

Takes in : feature matrix, cluster labels, and your manual labels.
Returns  : tables (pandas DataFrames) that go directly into the report.

Metrics (and how to read them)
------------------------------
Internal metrics use only the data and the clusters:
* Silhouette score: -1 to 1. Higher = points are closer to their own
  cluster than to the next one. For short texts values below 0.15 are normal.
* Davies-Bouldin index: 0 and up. LOWER is better (compact, far apart).
* Calinski-Harabasz index: 0 and up. Higher is better.

External metrics compare clusters with your manual labels:
* ARI (Adjusted Rand Index): 0 = random agreement, 1 = identical.
* NMI (Normalized Mutual Information): 0 to 1, higher is better.
Both ignore cluster names, so they do not depend on the sentiment mapping.

Honest validation
-----------------
The annotation sample is drawn at random BEFORE clustering and does not
show any cluster number, so your labels cannot be influenced by the clusters.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from .cluster import ALGORITHMS, run_algorithm, run_kmeans
from .utils import get_logger, load_csv, save_csv
from .vectorize import build_features, needs_embeddings

logger = get_logger("evaluate")

SENTIMENTS = ("positive", "negative", "neutral")
# What you may type in the label column -> the standard label.
_LABEL_ALIASES = {
    "positive": "positive", "pos": "positive", "p": "positive", "+": "positive", "1": "positive",
    "negative": "negative", "neg": "negative", "n": "negative", "-": "negative", "-1": "negative",
    "neutral": "neutral", "neu": "neutral", "0": "neutral", "o": "neutral",
    "skip": "skip", "s": "skip", "unclear": "skip", "mixed": "skip", "sarcasm": "skip", "?": "skip",
}
ANNOTATION_COLUMNS = ["comment_id", "source", "language", "text", "label", "true_language", "notes"]


# --------------------------------------------------------------------------- #
# Manual annotation
# --------------------------------------------------------------------------- #
def draw_annotation_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw a random sample for manual labelling, balanced by source and language.

    Each (source, language) group gets a share of the sample equal to its
    share of the data ("stratified" sampling), so the sample represents the
    whole dataset. No cluster information is included.
    """
    n = min(n, len(df))
    groups = df.groupby(["source", "language"], sort=True)
    quota = (groups.size() / len(df) * n).round().astype(int).clip(lower=1)
    parts = [g.sample(n=min(int(quota[key]), len(g)), random_state=seed) for key, g in groups]
    sample = pd.concat(parts)
    if len(sample) > n:
        sample = sample.sample(n=n, random_state=seed)
    elif len(sample) < n:
        rest = df.drop(index=sample.index)
        sample = pd.concat([sample, rest.sample(n=min(n - len(sample), len(rest)), random_state=seed)])
    sample = sample.sample(frac=1.0, random_state=seed)  # shuffle the order
    out = sample[["comment_id", "source", "language", "text"]].copy()
    out["label"] = ""           # fill in: positive / negative / neutral / skip
    out["true_language"] = ""   # fill in ONLY if the language column is wrong
    out["notes"] = ""           # optional: sarcasm, mixed sentiment, code-mixed ...
    return out.reset_index(drop=True)


def create_annotation_file(df: pd.DataFrame, path: Path, n: int, seed: int, force: bool = False) -> pd.DataFrame:
    """Create the annotation CSV. An existing file is NEVER overwritten
    (unless ``force=True``), so finished labels cannot be lost by accident."""
    if path.exists() and not force:
        logger.info("Annotation file already exists and is kept: %s", path)
        return load_csv(path)
    sample = draw_annotation_sample(df, n, seed)
    save_csv(sample, path)
    logger.info("Annotation file created with %d comments: %s", len(sample), path)
    return sample


def load_annotations(path: Path) -> pd.DataFrame:
    """Read your labels and standardize them.

    Accepted labels: positive/pos/p, negative/neg/n, neutral/neu/0, and
    skip/unclear/mixed/sarcasm for comments without one clear sentiment.

    Returns:
        Table with standard labels. Rows without a label get ``label = ""``.
    """
    if not Path(path).exists():
        return pd.DataFrame(columns=ANNOTATION_COLUMNS)
    ann = load_csv(path)
    for col in ANNOTATION_COLUMNS:
        if col not in ann.columns:
            ann[col] = ""
    raw = ann["label"].fillna("").astype(str).str.strip().str.lower()
    ann["label"] = raw.map(lambda x: _LABEL_ALIASES.get(x, "" if x == "" else "invalid"))
    n_invalid = int((ann["label"] == "invalid").sum())
    if n_invalid:
        logger.warning("%d labels are not understood and are ignored. Use: positive, negative, neutral, skip.", n_invalid)
        ann.loc[ann["label"] == "invalid", "label"] = ""
    ann["comment_id"] = ann["comment_id"].astype(str)
    return ann


def annotation_summary(ann: pd.DataFrame) -> pd.DataFrame:
    """Table: how many comments got each manual label."""
    labels = ann["label"].replace("", "not labelled yet") if len(ann) else pd.Series(dtype=str)
    counts = labels.value_counts()
    table = pd.DataFrame({"label": counts.index, "comments": counts.values})
    table["percent"] = (100 * table["comments"] / max(len(ann), 1)).round(1)
    return table


def language_id_accuracy(ann: pd.DataFrame) -> dict[str, Any]:
    """Accuracy of the language stage on the labelled rows.

    A row counts as correct if ``true_language`` was left empty (or equals
    the predicted language).
    """
    done = ann[ann["label"] != ""]
    if done.empty:
        return {"checked": 0, "accuracy": None}
    truth = done["true_language"].fillna("").astype(str).str.strip().str.lower()
    correct = (truth == "") | (truth == done["language"].astype(str).str.lower())
    return {"checked": int(len(done)), "accuracy": round(float(correct.mean()), 4)}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def internal_metrics(X: np.ndarray, labels: np.ndarray, seed: int, silhouette_sample: int = 10000) -> dict[str, float]:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz for one clustering."""
    if len(np.unique(labels)) < 2:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
    sample = silhouette_sample if len(X) > silhouette_sample else None
    return {
        "silhouette": float(silhouette_score(X, labels, metric="euclidean", sample_size=sample, random_state=seed)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def best_one_to_one_mapping(clusters: np.ndarray, truth: np.ndarray, k: int) -> dict[int, str]:
    """Cluster -> sentiment mapping that agrees most with the manual labels.

    This mapping USES the manual labels, so its accuracy is an upper bound
    ("best case"), not an honest validation.
    """
    table = np.zeros((k, len(SENTIMENTS)), dtype=int)
    for c, t in zip(clusters, truth):
        table[int(c), SENTIMENTS.index(t)] += 1
    rows, cols = linear_sum_assignment(-table)
    return {int(r): SENTIMENTS[c] for r, c in zip(rows, cols)}


def external_metrics(
    clusters: np.ndarray, truth: np.ndarray, k: int, indicator_mapping: dict[int, str] | None = None
) -> dict[str, float]:
    """Compare cluster numbers with manual labels (rows labelled 'skip' must be removed before).

    Returns ARI and NMI (mapping-free), accuracy and macro-F1 under the
    indicator-based mapping (honest), accuracy under the best mapping (upper
    bound) and the majority baseline (always guessing the most common label).
    """
    out: dict[str, float] = {
        "n_labelled": int(len(truth)),
        "ari": float(adjusted_rand_score(truth, clusters)),
        "nmi": float(normalized_mutual_info_score(truth, clusters)),
        "majority_baseline_accuracy": float(pd.Series(truth).value_counts(normalize=True).iloc[0]),
    }
    if indicator_mapping:
        pred = np.array([indicator_mapping[int(c)] for c in clusters])
        out["accuracy_indicator_mapping"] = float(accuracy_score(truth, pred))
        out["macro_f1_indicator_mapping"] = float(f1_score(truth, pred, labels=list(SENTIMENTS), average="macro", zero_division=0))
    best = best_one_to_one_mapping(clusters, truth, k)
    out["accuracy_best_mapping"] = float(accuracy_score(truth, np.array([best[int(c)] for c in clusters])))
    return out


def confusion_table(clusters: np.ndarray, truth: np.ndarray, k: int) -> pd.DataFrame:
    """Table: rows = clusters, columns = manual labels, cells = number of comments."""
    table = pd.crosstab(pd.Series(clusters, name="cluster"), pd.Series(truth, name="manual_label"))
    return table.reindex(index=range(k), columns=list(SENTIMENTS), fill_value=0)


def algorithm_agreement(labels: dict[str, np.ndarray]) -> pd.DataFrame:
    """ARI between every pair of algorithms (1 = they found the same clusters)."""
    names = list(labels)
    data = [[round(float(adjusted_rand_score(labels[a], labels[b])), 4) for b in names] for a in names]
    return pd.DataFrame(data, index=names, columns=names)


# --------------------------------------------------------------------------- #
# Timing and scalability
# --------------------------------------------------------------------------- #
def scalability_experiment(X: np.ndarray, cfg: dict[str, Any]) -> pd.DataFrame:
    """Time each algorithm on growing random subsets of the data.

    Returns:
        Table with columns n_comments, algorithm, seconds.
    """
    seed = int(cfg["project"]["seed"])
    sizes = sorted({int(s) for s in cfg["evaluation"].get("scalability_sizes", [1000, 2000, 5000]) if int(s) < len(X)} | {len(X)})
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        idx = np.arange(len(X)) if n == len(X) else np.sort(rng.choice(len(X), size=n, replace=False))
        for name in ALGORITHMS:
            start = time.perf_counter()
            run_algorithm(name, X[idx], cfg)
            rows.append({"n_comments": n, "algorithm": name, "seconds": round(time.perf_counter() - start, 4)})
        logger.info("Timed all algorithms on %d comments.", n)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Ablation: which representation works best?
# --------------------------------------------------------------------------- #
def compare_representations(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    embeddings: np.ndarray | None,
    ann: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run K-Means on every representation variant and compare the results.

    Report ALL rows of this table. Choosing a variant because of its ARI
    uses the manual labels for tuning, so it must be done openly.
    """
    seed = int(cfg["project"]["seed"])
    k = int(cfg["clustering"].get("n_clusters", 3))
    ids = df["comment_id"].astype(str).to_numpy()
    truth_by_id = {}
    if ann is not None and len(ann):
        valid = ann[ann["label"].isin(SENTIMENTS)]
        truth_by_id = dict(zip(valid["comment_id"].astype(str), valid["label"]))
    mask = np.array([i in truth_by_id for i in ids])
    truth = np.array([truth_by_id[i] for i in ids[mask]])

    rows = []
    for variant in cfg["vectorize"].get("ablation_variants", []):
        if needs_embeddings([variant]) and embeddings is None:
            continue
        X = build_features(df, cfg, variant, embeddings)
        labels = run_kmeans(X, k, seed, int(cfg["clustering"].get("kmeans_n_init", 10))).labels
        row: dict[str, Any] = {"variant": variant, "n_features": X.shape[1]}
        row.update(internal_metrics(X, labels, seed, int(cfg["evaluation"].get("silhouette_sample", 10000))))
        # Do the clusters simply copy the languages? (1 = yes, 0 = no)
        row["nmi_with_language"] = float(normalized_mutual_info_score(df["language"].astype(str), labels))
        row["nmi_with_video"] = float(normalized_mutual_info_score(df["video_id"].astype(str), labels))
        if len(truth) >= 10:
            row["ari_manual"] = float(adjusted_rand_score(truth, labels[mask]))
            row["nmi_manual"] = float(normalized_mutual_info_score(truth, labels[mask]))
        rows.append(row)
        logger.info("Ablation '%s' done.", variant)
    return pd.DataFrame(rows).round(4)
