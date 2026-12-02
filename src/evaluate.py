"""Stage 8 - evaluation: annotation sample, metrics, timing, comparisons.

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
ARI and NMI are computed twice: on ALL sentiment-labelled comments (the main
result) and on the labelled comments you marked as about the institute
(``ari_about`` / ``nmi_about``). The second pair shows the result on the
data the instructor asked for, without the comments that passed the keyword
filter by mistake.

Checking the relevance filter (rule 6 of the cleaning)
-------------------------------------------------------
The keyword filter that keeps only comments about the institute can make
two kinds of mistakes, and we check both by hand:
* precision: of the KEPT comments, how many are really about the institute?
  Measured with the ``about_institute`` column of the annotation sample.
* missed share: of the REMOVED comments, how many were about the institute
  after all? Measured with ``relevance_check.csv``, a random sample of the
  removed comments.
With the numbers of kept and removed comments, these two give an estimated
recall: the share of all comments about the institute that the filter kept.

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
ANNOTATION_COLUMNS = [
    "comment_id", "source", "source_type", "language", "text", "label", "about_institute", "true_language", "notes",
]
RELEVANCE_CHECK_COLUMNS = ["comment_id", "source", "video_title", "text", "about_institute", "notes"]
# What you may type in the about_institute column -> "yes" / "no".
_ABOUT_ALIASES = {
    "yes": "yes", "y": "yes", "1": "yes", "true": "yes", "1.0": "yes",
    "no": "no", "n": "no", "0": "no", "false": "no", "0.0": "no",
}


# --------------------------------------------------------------------------- #
# Manual annotation
# --------------------------------------------------------------------------- #
def draw_annotation_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw a random sample for manual labelling, balanced by source and language.

    Each (source, language) group gets a share of the sample equal to its
    share of the data ("stratified" sampling), so the sample represents the
    whole dataset. No cluster information is included.

    Columns to fill by hand: ``label`` (sentiment TOWARDS THE INSTITUTE),
    ``about_institute`` ("no" if the comment is not about the institute and
    passed the keyword filter by mistake), ``true_language`` and ``notes``.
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
    # Older files have no source_type column.
    out["source_type"] = sample["source_type"].fillna("").astype(str) if "source_type" in sample else ""
    out["label"] = ""            # fill in: positive / negative / neutral / skip
    out["about_institute"] = ""  # fill in: yes / no (is the comment about the institute?)
    out["true_language"] = ""    # fill in ONLY if the language column is wrong
    out["notes"] = ""            # optional: sarcasm, mixed sentiment, code-mixed ...
    return out[ANNOTATION_COLUMNS].reset_index(drop=True)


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


def standardize_about(values: pd.Series) -> pd.Series:
    """Turn what you typed in ``about_institute`` into "yes", "no" or "".

    yes / y / 1 / true -> "yes";  no / n / 0 / false -> "no";
    anything else (also empty) -> "" (= not checked).
    """
    raw = values.fillna("").astype(str).str.strip().str.lower()
    return raw.map(lambda x: _ABOUT_ALIASES.get(x, ""))


def load_annotations(path: Path) -> pd.DataFrame:
    """Read your labels and standardize them.

    Accepted labels: positive/pos/p, negative/neg/n, neutral/neu/0, and
    skip/unclear/mixed/sarcasm for comments without one clear sentiment.
    ``about_institute`` becomes "yes", "no" or "" (not checked). Old files
    without this column still load (the column is then empty).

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
    ann["about_institute"] = standardize_about(ann["about_institute"])
    ann["comment_id"] = ann["comment_id"].astype(str)
    return ann


def create_relevance_check_file(
    removed_df: pd.DataFrame | None, path: Path, n: int, seed: int, force: bool = False
) -> pd.DataFrame:
    """Create ``relevance_check.csv``: a random sample of the REMOVED comments.

    You read each comment and write in ``about_institute`` whether it is
    about the institute after all ("yes") or not ("no"). This measures how
    many good comments the keyword filter (rule 6) threw away.

    Like the annotation file, an existing file is NEVER overwritten (unless
    ``force=True``). If there are no removed comments, no file is written
    and an empty table is returned.
    """
    path = Path(path)
    if path.exists() and not force:
        logger.info("Relevance check file already exists and is kept: %s", path)
        return load_relevance_check(path)
    if removed_df is None or len(removed_df) == 0:
        logger.info("No removed comments: the relevance check file is not created.")
        return pd.DataFrame(columns=RELEVANCE_CHECK_COLUMNS)
    sample = removed_df.sample(n=min(int(n), len(removed_df)), random_state=seed)
    out = pd.DataFrame({"comment_id": sample["comment_id"].astype(str)})
    for col in ("source", "video_title", "text"):
        out[col] = sample[col].fillna("").astype(str) if col in sample else ""
    out["about_institute"] = ""  # fill in: yes / no
    out["notes"] = ""
    out = out.reset_index(drop=True)
    save_csv(out, path)
    logger.info("Relevance check file created with %d removed comments: %s", len(out), path)
    return out


def load_relevance_check(path: Path) -> pd.DataFrame:
    """Read ``relevance_check.csv``; ``about_institute`` becomes "yes" / "no" / ""."""
    if not Path(path).exists():
        return pd.DataFrame(columns=RELEVANCE_CHECK_COLUMNS)
    check = load_csv(path)
    for col in RELEVANCE_CHECK_COLUMNS:
        if col not in check.columns:
            check[col] = ""
    check["about_institute"] = standardize_about(check["about_institute"])
    check["comment_id"] = check["comment_id"].astype(str)
    return check


PRECISION_MEASURE = "precision (kept comments that are about the institute)"
MISSED_MEASURE = "missed share (removed comments that were about the institute)"
RECALL_MEASURE = "estimated recall"


def relevance_check(
    ann: pd.DataFrame | None, check: pd.DataFrame | None, n_kept: int | None = None, n_removed: int | None = None
) -> pd.DataFrame:
    """How good is the "about the institute" filter? One row per measure.

    Args:
        ann: annotation sample (kept comments), from :func:`load_annotations`.
        check: relevance check (removed comments), from :func:`load_relevance_check`.
        n_kept: number of comments kept by rule 6 (None = unknown).
        n_removed: number of comments removed by rule 6 (None = unknown).

    Returns:
        Columns measure, checked, yes, no, value, meaning. Rows:
        precision (share of checked KEPT comments that are about the
        institute) and missed share (share of checked REMOVED comments that
        are about the institute) are always there; ``value`` is empty when
        nothing was checked yet. The third row, estimated recall
        ``kept*precision / (kept*precision + removed*missed_share)``, is
        added only when both samples were checked and both counts are known
        (its checked / yes / no are the two samples added together).
    """
    def count(table: pd.DataFrame | None) -> tuple[int, int]:
        if table is None or len(table) == 0 or "about_institute" not in table:
            return 0, 0
        about = standardize_about(table["about_institute"])
        return int((about == "yes").sum()), int((about == "no").sum())

    rows: list[dict[str, Any]] = []
    shares: dict[str, float] = {}
    for measure, table, meaning in (
        (PRECISION_MEASURE, ann,
         "Of the checked comments the filter KEPT, this share is really about the institute (higher is better)."),
        (MISSED_MEASURE, check,
         "Of the checked comments the filter REMOVED, this share was about the institute after all (lower is better)."),
    ):
        yes, no = count(table)
        checked = yes + no
        value = round(yes / checked, 4) if checked else None
        if value is not None:
            shares[measure] = value
        rows.append({"measure": measure, "checked": checked, "yes": yes, "no": no, "value": value, "meaning": meaning})

    if len(shares) == 2 and n_kept is not None and n_removed is not None:
        good_kept = n_kept * shares[PRECISION_MEASURE]
        good_removed = n_removed * shares[MISSED_MEASURE]
        total = good_kept + good_removed
        # checked / yes / no of this row = both samples together.
        rows.append({
            "measure": RECALL_MEASURE,
            "checked": rows[0]["checked"] + rows[1]["checked"],
            "yes": rows[0]["yes"] + rows[1]["yes"],
            "no": rows[0]["no"] + rows[1]["no"],
            "value": round(good_kept / total, 4) if total > 0 else None,
            "meaning": (f"Estimated share of ALL comments about the institute that the filter kept "
                        f"({n_kept:,} kept, {n_removed:,} removed; higher is better)."),
        })
    return pd.DataFrame(rows, columns=["measure", "checked", "yes", "no", "value", "meaning"])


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


def about_only_metrics(clusters: np.ndarray, truth: np.ndarray, about: np.ndarray, min_rows: int = 10) -> dict[str, float]:
    """ARI and NMI on the labelled comments that are about the institute only.

    ``about`` holds the ``about_institute`` value ("yes" / "no" / "") of
    each labelled row; only rows with "yes" are used. Returns
    ``n_labelled_about`` always, and ``ari_about`` / ``nmi_about`` only when
    at least ``min_rows`` such rows exist. Compare them with ``ari`` /
    ``nmi`` (all labelled rows): if they are similar, the comments that
    passed the keyword filter by mistake do not change the conclusion.
    """
    clusters, truth = np.asarray(clusters), np.asarray(truth)
    mask = np.asarray(about).astype(str) == "yes"
    out: dict[str, float] = {"n_labelled_about": int(mask.sum())}
    if mask.sum() >= min_rows:
        out["ari_about"] = float(adjusted_rand_score(truth[mask], clusters[mask]))
        out["nmi_about"] = float(normalized_mutual_info_score(truth[mask], clusters[mask]))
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
