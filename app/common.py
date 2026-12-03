"""Shared helpers for every page: data loading, colours, chart style, explanations.

Rules for the pages
-------------------
* Every number comes from a file in ``app/data`` or ``app/artifacts``
  (read with :func:`table`, :func:`settings`, :func:`inference_info`).
  Never type a result number into a page.
* One chart library: Altair. Sentiment colours come from
  :data:`SENTIMENT_COLORS` via :func:`sentiment_color` - the same everywhere.
* Explain an ML term in one line the first time a page uses it:
  :func:`explain` (a caption) or :data:`GLOSSARY` (for ``help=`` tooltips).
* Never show a real comment, comment ID, video ID or author name.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ARTIFACTS_DIR = APP_DIR / "artifacts"

# --------------------------------------------------------------------------- #
# Colours (from the project's slides)
# --------------------------------------------------------------------------- #
TITLE_TEAL = "#0E4D4A"
TEAL = "#0E7C6B"
LIGHT_TEAL = "#EAF2F0"
TEXT = "#1B2A2F"
SENTIMENT_ORDER = ["positive", "neutral", "negative"]
SENTIMENT_COLORS = {"positive": "#2E9E5B", "neutral": "#8A9A9B", "negative": "#D0504A"}
# Algorithms are not sentiments, so they get non-sentiment colours.
ALGORITHM_ORDER = ["kmeans", "kmedoids", "agglomerative"]
ALGORITHM_LABELS = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "agglomerative": "Agglomerative (Ward)"}
ALGORITHM_COLORS = {"K-Means": TEAL, "K-Medoids": "#5B6B6C", "Agglomerative (Ward)": "#E89B2D"}
LANGUAGE_LABELS = {"am": "Amharic", "en": "English", "am_latn": "Amharic in Latin letters",
                   "om": "Afaan Oromo", "und": "Undetermined", "ti": "Tigrinya"}

# Fonts: Streamlit's default font has no Ethiopic letters, so Noto Sans
# Ethiopic is loaded as the fallback for Amharic text (pages and charts).
FONT_STACK = '"Source Sans", "Noto Sans Ethiopic", "Nyala", sans-serif'  # "Source Sans" = Streamlit's own font

GLOSSARY: dict[str, str] = {
    "silhouette": "Silhouette: how much closer each comment is to its own cluster than to the next one "
                  "(-1 to 1, higher = better separated).",
    "davies_bouldin": "Davies-Bouldin index: average similarity between each cluster and its most similar "
                      "cluster (lower = better separated).",
    "calinski_harabasz": "Calinski-Harabasz index: spread between clusters divided by spread inside them "
                         "(higher = better separated).",
    "ari": "ARI (Adjusted Rand Index): agreement between two groupings, corrected for chance "
           "(0 = chance level, 1 = identical).",
    "nmi": "NMI (Normalised Mutual Information): how much knowing the cluster tells you about the label "
           "(0 = nothing, 1 = everything).",
    "accuracy": "Accuracy: share of hand-labelled comments whose cluster's sentiment name equals their label.",
    "baseline": "Majority baseline: the accuracy of always guessing the most common label.",
    "macro_f1": "Macro F1: the F1 score (balance of precision and recall) averaged over the three sentiments, "
                "so the small positive class counts as much as the large neutral one.",
    "embedding": "Sentence embedding: a list of 768 numbers that represents the meaning of a whole comment.",
    "pca": "PCA (principal component analysis): keeps the 50 directions in which the comments differ most.",
    "centring": "Centring: subtracting the average embedding of a language (and of a video) so that clusters "
                "do not simply follow language or topic.",
    "kmeans": "K-Means: puts each comment in the group with the nearest centre (average point) and moves the "
              "centres until nothing changes.",
    "kmedoids": "K-Medoids: like K-Means, but each centre must be a real comment (a medoid).",
    "agglomerative": "Agglomerative (Ward): starts with every comment alone and repeatedly merges the two groups "
                     "whose merge adds the least spread.",
    "cramers_v": "Cramér's V: strength of the link between two categories (0 = none, 1 = complete).",
    "ablation": "Ablation study: remove one idea at a time and measure what it contributed.",
    "precision": "Precision: of the comments the filter kept, the share that really is about the institute.",
    "recall": "Recall: of all comments about the institute, the share that the filter kept.",
    "indicator": "Sentiment indicator: a positive or negative word from the project's word list, or an emoji "
                 "with a known polarity. Indicators are features, not labels.",
}


def explain(term: str) -> None:
    """Show the one-line explanation of an ML term as a caption."""
    st.caption(GLOSSARY[term])


# --------------------------------------------------------------------------- #
# Page set-up and chart style
# --------------------------------------------------------------------------- #
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Ethiopic:wght@400;600;700&display=swap');
/* Text elements only: a broad selector would also replace the Material icon font. */
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stMetricLabel"],
[data-testid="stMetricValue"], [data-testid="stTable"], textarea, input {{
  font-family: {FONT_STACK};
}}
h1, h2, h3, h4 {{ color: {TITLE_TEAL} !important; }}
.ethio-flow {{ display: flex; flex-wrap: wrap; gap: .5rem; align-items: stretch; margin: .5rem 0 1rem; }}
.ethio-flow .step {{ flex: 1 1 9rem; background: {LIGHT_TEAL}; border-left: 4px solid {TEAL};
  border-radius: .4rem; padding: .6rem .8rem; }}
.ethio-flow .step b {{ display: block; font-size: 1.6rem; color: {TITLE_TEAL}; line-height: 1.2; }}
.ethio-flow .arrow {{ align-self: center; color: {TEAL}; font-size: 1.4rem; }}
@media (max-width: 640px) {{ .ethio-flow .arrow {{ display: none; }} .ethio-flow .step {{ flex-basis: 100%; }} }}
mark.pos {{ background: {SENTIMENT_COLORS['positive']}33; border-bottom: 3px solid {SENTIMENT_COLORS['positive']};
  padding: 0 .15rem; border-radius: .2rem; }}
mark.neg {{ background: {SENTIMENT_COLORS['negative']}33; border-bottom: 3px solid {SENTIMENT_COLORS['negative']};
  padding: 0 .15rem; border-radius: .2rem; }}
</style>
"""


@alt.theme.register("ethio", enable=True)
def _altair_theme() -> alt.theme.ThemeConfig:
    return {
        "config": {
            "font": FONT_STACK.replace('"', ""),
            "axis": {"labelFontSize": 13, "titleFontSize": 14, "titleFontWeight": 600, "labelLimit": 260},
            "legend": {"labelFontSize": 13, "titleFontSize": 13, "orient": "bottom"},
            "header": {"labelFontSize": 13, "titleFontSize": 14},
            "title": {"fontSize": 15, "color": TITLE_TEAL, "anchor": "start"},
            "view": {"stroke": None},
        }
    }


def setup_page() -> None:
    """Call once at the top of every page (fonts, title colour, layout helpers)."""
    st.html(_CSS)


def show_chart(chart: alt.Chart | alt.LayerChart | alt.FacetChart | alt.HConcatChart | alt.VConcatChart) -> None:
    """Render an Altair chart at the full container width (works on phones)."""
    st.altair_chart(chart, width="stretch")


def sentiment_color(field: str = "sentiment", title: str = "Sentiment", legend: bool = True) -> alt.Color:
    """The one sentiment colour scale used across the app."""
    return alt.Color(
        f"{field}:N",
        title=title,
        scale=alt.Scale(domain=SENTIMENT_ORDER, range=[SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]),
        sort=SENTIMENT_ORDER,
        legend=alt.Legend(title=title) if legend else None,
    )


def algorithm_color(field: str = "algorithm_label", title: str = "Algorithm") -> alt.Color:
    labels = list(ALGORITHM_COLORS)
    return alt.Color(f"{field}:N", title=title, sort=labels,
                     scale=alt.Scale(domain=labels, range=[ALGORITHM_COLORS[a] for a in labels]))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    """Read ``app/data/<name>.csv`` (aggregate tables only)."""
    path = DATA_DIR / (name if name.endswith(".csv") else f"{name}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_data(show_spinner=False)
def settings() -> dict[str, Any]:
    """Settings copied from config.yaml by ``scripts/build_app_data.py``."""
    return json.loads((DATA_DIR / "app_settings.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def inference_info() -> dict[str, Any]:
    """``app/artifacts/inference.json``: mapping, verification and consistency results."""
    return json.loads((ARTIFACTS_DIR / "inference.json").read_text(encoding="utf-8"))


def cluster_sentiment(algorithm: str = "kmeans") -> dict[int, str]:
    """Cluster number -> sentiment name, from sentiment_mapping.csv (never hard-coded)."""
    m = table("sentiment_mapping")
    m = m[m["algorithm"] == algorithm]
    return {int(c): str(s) for c, s in zip(m["cluster"], m["sentiment"])}


def metric_row(algorithm: str = "kmeans") -> pd.Series:
    m = table("metrics")
    return m[m["algorithm"] == algorithm].iloc[0]


def cleaning_counts() -> dict[str, int]:
    """raw / clean (about the institute) counts from cleaning_report.csv."""
    c = table("cleaning_report")
    return {"raw": int(c["remaining"].iloc[0]), "clean": int(c["remaining"].iloc[-1])}


def n_clustered(algorithm: str = "kmeans") -> int:
    s = table("cluster_sizes")
    return int(s.loc[s["algorithm"] == algorithm, "comments"].sum())


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def fmt_int(n: float) -> str:
    return f"{int(round(n)):,}"


def fmt_pct(share: float, digits: int = 1) -> str:
    """0.517 -> '51.7%'."""
    return f"{100 * float(share):.{digits}f}%"


def fmt_num(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}f}"


def page_footer() -> None:
    st.divider()
    st.caption(
        "All numbers on this page are read from the project's aggregate result files. "
        "No real comment, comment ID or user name is published."
    )
