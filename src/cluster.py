"""Stage 6 - K-Means, K-Medoids and Agglomerative Hierarchical Clustering.

Takes in : the feature matrix X (same matrix for all three algorithms).
Returns  : for each algorithm a :class:`ClusterResult` with the labels, the
           running time and algorithm-specific extras.

Fair comparison
---------------
All three use k = 3 and the Euclidean distance on the same matrix:
* K-Means minimizes squared Euclidean distance to cluster means.
* K-Medoids (PAM) minimizes Euclidean distance to medoids. A medoid is a
  real comment that is the most central member of its cluster.
* Hierarchical clustering uses Ward linkage, which also minimizes variance
  inside clusters and requires Euclidean distance. Rejected: average and
  complete linkage, which on text data often give one huge cluster plus a
  few tiny ones.

Scalability
-----------
K-Medoids and hierarchical clustering need all pairwise distances: memory
grows with n squared (10,000 comments = 100 million distances). Above
``clustering.max_points_pairwise`` they are fitted on a random sample and
the other comments are assigned to the nearest medoid / cluster centre.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin

from .utils import get_logger

logger = get_logger("cluster")

ALGORITHMS = ("kmeans", "kmedoids", "agglomerative")


@dataclass
class ClusterResult:
    """Output of one clustering run."""

    algorithm: str
    labels: np.ndarray                     # cluster number (0..k-1) for every row
    seconds: float                         # total running time
    extra: dict[str, Any] = field(default_factory=dict)  # centres, medoids, linkage, ...


def _centroids(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([X[labels == c].mean(axis=0) if np.any(labels == c) else np.zeros(X.shape[1]) for c in range(k)])


def _subsample(n: int, max_points: int, seed: int) -> np.ndarray | None:
    """Row numbers of a random sample, or None if all rows can be used."""
    if n <= max_points:
        return None
    return np.sort(np.random.default_rng(seed).choice(n, size=max_points, replace=False))


# --------------------------------------------------------------------------- #
# The three algorithms
# --------------------------------------------------------------------------- #
def run_kmeans(X: np.ndarray, k: int, seed: int, n_init: int = 10) -> ClusterResult:
    """K-Means with k-means++ starts; the best of ``n_init`` runs is kept."""
    start = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
    seconds = time.perf_counter() - start
    return ClusterResult("kmeans", model.labels_.astype(int), seconds,
                         {"centers": model.cluster_centers_, "inertia": float(model.inertia_), "n_iter": int(model.n_iter_)})


def _alternating_kmedoids(D: np.ndarray, k: int, seed: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Simple fallback K-Medoids (used only if the ``kmedoids`` package is missing).

    Works like K-Means: assign each point to the nearest medoid, then move
    each medoid to the cluster member with the smallest total distance.
    It is weaker than PAM, so install ``kmedoids`` for the real results.
    """
    rng = np.random.default_rng(seed)
    medoids = rng.choice(D.shape[0], size=k, replace=False)
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new = medoids.copy()
        for c in range(k):
            members = np.flatnonzero(labels == c)
            if len(members):
                new[c] = members[np.argmin(D[np.ix_(members, members)].sum(axis=0))]
        if np.array_equal(new, medoids):
            break
        medoids = new
    return np.argmin(D[:, medoids], axis=1), medoids


def run_kmedoids(X: np.ndarray, k: int, seed: int, max_points: int = 12000) -> ClusterResult:
    """K-Medoids with the FasterPAM algorithm on a Euclidean distance matrix."""
    start = time.perf_counter()
    sample = _subsample(len(X), max_points, seed)
    Xs = X if sample is None else X[sample]

    t0 = time.perf_counter()
    D = pairwise_distances(Xs, metric="euclidean").astype(np.float32)
    distance_seconds = time.perf_counter() - t0

    try:
        import kmedoids

        result = kmedoids.fasterpam(D, k, random_state=seed)
        medoids_local, method, loss = np.asarray(result.medoids, dtype=int), "FasterPAM", float(result.loss)
    except ImportError:
        logger.warning("Package 'kmedoids' not installed: using the simple fallback algorithm.")
        _, medoids_local = _alternating_kmedoids(D, k, seed)
        method, loss = "alternating (fallback)", float(D[:, medoids_local].min(axis=1).sum())
    del D

    medoid_rows = medoids_local if sample is None else sample[medoids_local]
    # Assign EVERY comment to its nearest medoid (also those outside the sample).
    labels = pairwise_distances_argmin(X, X[medoid_rows], metric="euclidean").astype(int)
    seconds = time.perf_counter() - start
    return ClusterResult("kmedoids", labels, seconds,
                         {"medoid_rows": medoid_rows, "method": method, "loss": loss,
                          "distance_seconds": distance_seconds, "fitted_on": len(Xs)})


def run_agglomerative(X: np.ndarray, k: int, seed: int, method: str = "ward", max_points: int = 12000) -> ClusterResult:
    """Agglomerative clustering; the full merge tree is kept for the dendrogram.

    The tree starts with every comment as its own cluster and merges the two
    closest clusters again and again. Cutting the tree at 3 clusters gives
    the labels.
    """
    start = time.perf_counter()
    sample = _subsample(len(X), max_points, seed)
    Xs = X if sample is None else X[sample]
    Z = linkage(Xs.astype(np.float64), method=method, metric="euclidean")
    labels_s = fcluster(Z, t=k, criterion="maxclust") - 1
    if sample is None:
        labels = labels_s.astype(int)
    else:
        labels = pairwise_distances_argmin(X, _centroids(Xs, labels_s, k), metric="euclidean").astype(int)
    seconds = time.perf_counter() - start
    return ClusterResult("agglomerative", labels, seconds, {"linkage": Z, "linkage_method": method, "fitted_on": len(Xs)})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def align_labels(reference: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, dict[int, int]]:
    """Rename cluster numbers so they match the reference as well as possible.

    Cluster numbers are arbitrary: cluster 0 of K-Means may be cluster 2 of
    K-Medoids. This finds the one-to-one renaming with the largest overlap
    (Hungarian algorithm), so "cluster 0" means roughly the same in all tables.

    Returns:
        (renamed labels, mapping old number -> new number)
    """
    overlap = np.zeros((k, k), dtype=int)
    for old, ref in zip(labels, reference):
        overlap[old, ref] += 1
    rows, cols = linear_sum_assignment(-overlap)
    mapping = {int(r): int(c) for r, c in zip(rows, cols)}
    return np.array([mapping[int(x)] for x in labels], dtype=int), mapping


def run_algorithm(name: str, X: np.ndarray, cfg: dict[str, Any]) -> ClusterResult:
    """Run one algorithm by name with the settings from the config."""
    c = cfg["clustering"]
    k, seed = int(c.get("n_clusters", 3)), int(cfg["project"]["seed"])
    max_points = int(c.get("max_points_pairwise", 12000))
    if name == "kmeans":
        return run_kmeans(X, k, seed, int(c.get("kmeans_n_init", 10)))
    if name == "kmedoids":
        return run_kmedoids(X, k, seed, max_points)
    if name == "agglomerative":
        return run_agglomerative(X, k, seed, str(c.get("linkage", "ward")), max_points)
    raise ValueError(f"Unknown algorithm '{name}'. Choose one of {ALGORITHMS}.")


def run_all(X: np.ndarray, cfg: dict[str, Any]) -> dict[str, ClusterResult]:
    """Run the three algorithms and align their cluster numbers to K-Means."""
    k = int(cfg["clustering"].get("n_clusters", 3))
    if len(X) < k:
        raise ValueError(f"Need at least {k} comments to form {k} clusters, got {len(X)}.")
    results: dict[str, ClusterResult] = {}
    for name in ALGORITHMS:
        res = run_algorithm(name, X, cfg)
        if name != "kmeans":
            res.labels, mapping = align_labels(results["kmeans"].labels, res.labels, k)
            res.extra["renamed"] = mapping
            if "medoid_rows" in res.extra:  # keep medoids in the new cluster order
                order = np.argsort([mapping[i] for i in range(k)])
                res.extra["medoid_rows"] = np.asarray(res.extra["medoid_rows"])[order]
        sizes = np.bincount(res.labels, minlength=k).tolist()
        logger.info("%-14s %7.2f s   cluster sizes: %s", name, res.seconds, sizes)
        results[name] = res
    return results
