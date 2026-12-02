"""Stage 9 - figures for the report and the presentation.

Takes in : results of the earlier stages.
Returns  : every function saves one PNG file and returns its path.

Amharic letters need a font that contains them. The project ships
"Noto Sans Ethiopic" in resources/fonts; without it the figures would show
empty boxes instead of Amharic words. That font has no Latin letters, so
word clouds are drawn separately for Amharic and for English words.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from .config import PROJECT_ROOT
from .utils import get_logger

logger = get_logger("visualize")

CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
SENTIMENT_COLORS = {"positive": "#2ca02c", "neutral": "#9e9e9e", "negative": "#d62728"}
_ETHIOPIC_FONT: str | None = None


def setup_fonts() -> str | None:
    """Register an Ethiopic font with matplotlib. Returns the font file path (or None)."""
    global _ETHIOPIC_FONT
    if _ETHIOPIC_FONT:
        return _ETHIOPIC_FONT
    candidates = sorted((PROJECT_ROOT / "resources" / "fonts").glob("*.ttf"))
    if not candidates:  # look for a system font
        for f in font_manager.findSystemFonts():
            if any(name in Path(f).name.lower() for name in ("ethiopic", "abyssinica", "nyala")):
                candidates.append(Path(f))
    if not candidates:
        logger.warning("No Ethiopic font found: Amharic text in figures will show as boxes.")
        return None
    path = str(candidates[0])
    font_manager.fontManager.addfont(path)
    name = font_manager.FontProperties(fname=path).get_name()
    # Font fallback list: Latin letters from DejaVu, Amharic from the Ethiopic font.
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", name]
    matplotlib.rcParams["axes.unicode_minus"] = False
    _ETHIOPIC_FONT = path
    return path


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _cluster_name(c: int, mapping: dict[int, str] | None) -> str:
    return f"Cluster {c}" + (f" ({mapping[c]})" if mapping and c in mapping else "")


# --------------------------------------------------------------------------- #
def plot_cluster_sizes(labels: dict[str, np.ndarray], k: int, path: Path, dpi: int = 150) -> Path:
    """Grouped bars: share of comments per cluster for each algorithm."""
    setup_fonts()
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(labels)
    for i, (name, lab) in enumerate(labels.items()):
        share = 100 * np.bincount(lab, minlength=k) / len(lab)
        bars = ax.bar(np.arange(k) + i * width, share, width, label=name)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8)
    ax.set_xticks(np.arange(k) + width * (len(labels) - 1) / 2, [f"Cluster {c}" for c in range(k)])
    ax.set_ylabel("Share of comments (%)")
    ax.set_title("Cluster sizes by algorithm")
    ax.legend()
    return _save(fig, path, dpi)


def plot_wordclouds(freqs: dict[tuple[int, str], dict[str, int]], k: int, path: Path,
                    mapping: dict[int, str] | None = None, dpi: int = 150) -> Path:
    """Word clouds: one column per cluster, one row per script (Amharic, English).

    Args:
        freqs: (cluster, "ethiopic" | "latin") -> {word: count}.
    """
    from wordcloud import WordCloud

    font = setup_fonts()
    scripts = [s for s in ("ethiopic", "latin") if any(freqs.get((c, s)) for c in range(k))] or ["latin"]
    fig, axes = plt.subplots(len(scripts), k, figsize=(5 * k, 3.6 * len(scripts)), squeeze=False)
    for r, script in enumerate(scripts):
        for c in range(k):
            ax = axes[r][c]
            ax.axis("off")
            words = freqs.get((c, script)) or {}
            title = f"{_cluster_name(c, mapping)} - {'Amharic' if script == 'ethiopic' else 'English'} words"
            ax.set_title(title, fontsize=11)
            if not words:
                ax.text(0.5, 0.5, "no words", ha="center", va="center")
                continue
            cloud = WordCloud(width=800, height=500, background_color="white", colormap="viridis",
                              font_path=font if script == "ethiopic" else None, random_state=0,
                              prefer_horizontal=1.0).generate_from_frequencies(words)
            ax.imshow(cloud, interpolation="bilinear")
    return _save(fig, path, dpi)


def _scatter_panels(points: np.ndarray, labels: dict[str, np.ndarray], k: int, title: str, axis_names: tuple[str, str],
                    path: Path, dpi: int) -> Path:
    setup_fonts()
    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 4.6), squeeze=False)
    for ax, (name, lab) in zip(axes[0], labels.items()):
        for c in range(k):
            m = lab == c
            ax.scatter(points[m, 0], points[m, 1], s=5, alpha=0.45, color=CLUSTER_COLORS[c], label=f"Cluster {c}")
        ax.set_title(name)
        ax.set_xlabel(axis_names[0])
        ax.set_ylabel(axis_names[1])
        ax.legend(markerscale=3, fontsize=8)
    fig.suptitle(title)
    return _save(fig, path, dpi)


def plot_pca(X: np.ndarray, labels: dict[str, np.ndarray], k: int, path: Path, seed: int, dpi: int = 150) -> Path:
    """2-D PCA map of all comments, coloured by cluster, one panel per algorithm.

    PCA keeps the two directions with the most variance. It is linear, so
    distances on the map are honest but clusters may overlap.
    """
    pca = PCA(n_components=2, random_state=seed)
    points = pca.fit_transform(X)
    var = 100 * pca.explained_variance_ratio_
    return _scatter_panels(points, labels, k, "PCA projection of the feature matrix",
                           (f"PC1 ({var[0]:.1f}% variance)", f"PC2 ({var[1]:.1f}% variance)"), path, dpi)


def plot_tsne(X: np.ndarray, labels: dict[str, np.ndarray], k: int, path: Path, seed: int,
              sample: int = 4000, perplexity: float = 30.0, dpi: int = 150) -> Path:
    """2-D t-SNE map (on a random sample, because t-SNE is slow).

    t-SNE keeps neighbours together, so local groups are easy to see, but
    distances BETWEEN groups and group sizes on the map have no meaning.
    """
    idx = np.arange(len(X))
    if len(X) > sample:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), size=sample, replace=False))
    perplexity = float(min(perplexity, max((len(idx) - 1) / 3, 2)))
    points = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(X[idx])
    sub = {name: lab[idx] for name, lab in labels.items()}
    return _scatter_panels(points, sub, k, f"t-SNE projection ({len(idx)} comments)", ("t-SNE 1", "t-SNE 2"), path, dpi)


def plot_dendrogram(Z: np.ndarray, k: int, path: Path, shown_merges: int = 40, dpi: int = 150) -> Path:
    """Dendrogram (merge tree) of the hierarchical clustering.

    Only the last ``shown_merges`` merges are drawn; numbers in brackets
    are the number of comments inside a branch. The dashed line is the cut
    that gives k clusters. Tall vertical lines mean well separated groups.
    """
    setup_fonts()
    fig, ax = plt.subplots(figsize=(11, 5))
    cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2 if len(Z) >= k else None
    dendrogram(Z, truncate_mode="lastp", p=min(shown_merges, len(Z) + 1), color_threshold=cut,
               show_contracted=True, leaf_rotation=90, leaf_font_size=7, ax=ax)
    if cut is not None:
        ax.axhline(cut, color="black", linestyle="--", linewidth=1, label=f"cut for {k} clusters")
        ax.legend()
    ax.set_title("Hierarchical clustering dendrogram (Ward linkage)")
    ax.set_xlabel("Branch (number of comments)")
    ax.set_ylabel("Merge distance")
    return _save(fig, path, dpi)


def plot_metrics(metrics: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    """One small bar chart per metric, comparing the three algorithms."""
    setup_fonts()
    wanted = [("silhouette", "Silhouette (higher = better)"), ("davies_bouldin", "Davies-Bouldin (lower = better)"),
              ("calinski_harabasz", "Calinski-Harabasz (higher = better)"), ("ari", "ARI vs manual labels"),
              ("nmi", "NMI vs manual labels"), ("seconds", "Running time (s)")]
    cols = [(c, t) for c, t in wanted if c in metrics.columns and metrics[c].notna().any()]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.6), squeeze=False)
    for ax, (col, title) in zip(axes[0], cols):
        bars = ax.bar(metrics["algorithm"], metrics[col], color=CLUSTER_COLORS[: len(metrics)])
        ax.bar_label(bars, fmt="%.3g", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    return _save(fig, path, dpi)


def plot_scalability(timing: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    """Running time against the number of comments (both axes logarithmic)."""
    setup_fonts()
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, grp in timing.groupby("algorithm", sort=False):
        ax.plot(grp["n_comments"], grp["seconds"].clip(lower=1e-3), marker="o", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of comments")
    ax.set_ylabel("Seconds")
    ax.set_title("Scalability: running time vs data size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return _save(fig, path, dpi)


def plot_sentiment_distribution(table: pd.DataFrame, by: str, path: Path, title: str, dpi: int = 150) -> Path:
    """Stacked horizontal bars: % positive / neutral / negative for each group.

    Groups are drawn in the order of the table (top to bottom). Long names
    (channel titles found by search can be long) are cut to 40 characters.
    Many groups make the figure tall; for sources the interpret stage pools
    the small ones into one group first.
    """
    setup_fonts()
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(table) + 1.8))
    left = np.zeros(len(table))

    def short(name: str, limit: int = 40) -> str:
        return name if len(name) <= limit else name[: limit - 3] + "..."

    names = [f"{short(g)}  (n={n})" for g, n in zip(table[by].astype(str), table["comments"])]
    rows = np.arange(len(table))  # numbers, not names: two cut names may look the same
    for sentiment in ("positive", "neutral", "negative"):
        values = table[sentiment].to_numpy(float)
        ax.barh(rows, values, left=left, color=SENTIMENT_COLORS[sentiment], label=sentiment)
        for y, (v, l) in enumerate(zip(values, left)):
            if v >= 6:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
        left += values
    ax.set_yticks(rows, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of comments (%)")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02 - 0.9 / (0.5 * len(table) + 1.8)), frameon=False)
    return _save(fig, path, dpi)


def plot_sentiment_over_time(table: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    """Lines: % positive / neutral / negative per month."""
    setup_fonts()
    fig, ax = plt.subplots(figsize=(8, 4))
    for sentiment in ("positive", "neutral", "negative"):
        ax.plot(table["month"].astype(str), table[sentiment], marker="o", color=SENTIMENT_COLORS[sentiment], label=sentiment)
    ax.set_ylabel("Share of comments (%)")
    ax.set_xlabel("Month of the comment")
    ax.set_title("Sentiment by publication month")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path, dpi)


def plot_confusion(table: pd.DataFrame, path: Path, title: str, mapping: dict[int, str] | None = None, dpi: int = 150) -> Path:
    """Heat map: clusters (rows) against manual labels (columns)."""
    setup_fonts()
    fig, ax = plt.subplots(figsize=(5, 4))
    data = table.to_numpy()
    ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), [_cluster_name(int(c), mapping) for c in table.index])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, int(data[i, j]), ha="center", va="center",
                    color="white" if data[i, j] > data.max() / 2 else "black")
    ax.set_xlabel("Manual label")
    ax.set_title(title)
    return _save(fig, path, dpi)


def plot_language_distribution(table: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    """Bars: number of clean comments per detected language."""
    setup_fonts()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(table["language"].astype(str), table["comments"], color="#4c72b0")
    ax.bar_label(bars, labels=[f"{p:.1f}%" for p in table["percent"]], fontsize=8)
    ax.set_ylabel("Comments")
    ax.set_title("Detected language of the clean comments")
    return _save(fig, path, dpi)
