"""Shared helpers for every page: data loading, colours, chart style, explanations.

Rules for the pages
-------------------
* Every number comes from a file in ``app/data`` or ``app/artifacts``
  (read with :func:`table`, :func:`settings`, :func:`inference_info`).
  Never type a result number into a page.
* One chart library: Altair. Sentiment colours come from
  :data:`SENTIMENT_COLORS` via :func:`sentiment_color` - the same everywhere.
* Explain ML terms with ``help=`` tooltips (:data:`GLOSSARY`) and one
  :func:`terms_expander` per page - not many stacked :func:`explain` captions.
* Page layout: :func:`hero` at the top, :func:`section` for headings,
  :func:`kpi_cards` for numbers, :func:`callout` for one key message,
  :func:`info_cards` for findings, :func:`page_footer` at the bottom.
* Never show a real comment, comment ID, video ID or author name.
"""
from __future__ import annotations

import html
import json
import re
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
MUTED = "#4E6266"
BORDER = "#D5E3DF"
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
.ethio-flow {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr)); gap: .6rem;
  margin: .5rem 0 1rem; counter-reset: flowstep; }}
.ethio-flow .step {{ background: {LIGHT_TEAL}; border-top: 4px solid {TEAL}; border-radius: .5rem;
  padding: .55rem .75rem .65rem; min-width: 0; font-size: .92rem; line-height: 1.4; color: {TEXT}; }}
.ethio-flow .step::before {{ counter-increment: flowstep; content: "Step " counter(flowstep);
  display: block; font-size: .72rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
  color: {TEAL}; }}
.ethio-flow .step b {{ display: block; font-size: clamp(1.2rem, 3.6vw, 1.55rem); color: {TITLE_TEAL};
  line-height: 1.2; margin: .1rem 0 .15rem; overflow-wrap: anywhere; }}
mark.pos {{ background: {SENTIMENT_COLORS['positive']}33; border-bottom: 3px solid {SENTIMENT_COLORS['positive']};
  padding: 0 .15rem; border-radius: .2rem; }}
mark.neg {{ background: {SENTIMENT_COLORS['negative']}33; border-bottom: 3px solid {SENTIMENT_COLORS['negative']};
  padding: 0 .15rem; border-radius: .2rem; }}

/* ---- Reusable components (hero, kpi_cards, section, callout, cards) ---- */
.eh, .eh * {{ box-sizing: border-box; }}
.eh {{ font-family: {FONT_STACK}; color: {TEXT}; max-width: 100%; overflow-wrap: anywhere; }}
.eh-hero {{ background: linear-gradient(135deg, {LIGHT_TEAL} 0%, #FFFFFF 100%); border: 1px solid {BORDER};
  border-left: 6px solid {TEAL}; border-radius: .8rem; padding: 1.1rem 1.3rem; margin: .2rem 0 1.2rem; }}
.eh-hero .eyebrow {{ font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: {TEAL}; margin: 0 0 .3rem; }}
.eh-hero h1 {{ font-size: clamp(1.5rem, 4.5vw, 2.2rem); line-height: 1.2; margin: 0; padding: 0;
  font-weight: 700; color: {TITLE_TEAL}; }}
.eh-hero .sub {{ font-size: clamp(1rem, 2.6vw, 1.15rem); color: {MUTED}; margin: .45rem 0 0; line-height: 1.45; }}
.eh-section {{ margin: 1.6rem 0 .4rem; }}
.eh-section h2 {{ font-size: clamp(1.25rem, 3.4vw, 1.55rem); line-height: 1.25; margin: 0; padding: 0 0 .35rem;
  font-weight: 700; color: {TITLE_TEAL}; border-bottom: 2px solid {LIGHT_TEAL}; }}
.eh-section .intro {{ color: {MUTED}; margin: .45rem 0 0; line-height: 1.5; }}
.eh-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(10.5rem, 1fr)); gap: .75rem;
  margin: .5rem 0 1rem; }}
.eh-kpi {{ background: #FFFFFF; border: 1px solid {BORDER}; border-top: 4px solid {TEAL}; border-radius: .7rem;
  padding: .8rem .95rem; min-width: 0; }}
.eh-kpi .label {{ font-size: .85rem; font-weight: 600; color: {MUTED}; line-height: 1.3; }}
.eh-kpi .value {{ font-size: clamp(1.45rem, 4vw, 1.9rem); font-weight: 700; color: {TITLE_TEAL};
  line-height: 1.15; margin: .25rem 0 .2rem; }}
.eh-kpi .note {{ font-size: .82rem; color: {MUTED}; line-height: 1.35; }}
.eh-kpi[title] {{ cursor: help; }}
.eh-callout {{ border-radius: .6rem; padding: .75rem 1rem; margin: .5rem 0 1rem; line-height: 1.5;
  border-left: 5px solid {TEAL}; background: {LIGHT_TEAL}; }}
.eh-callout .ttl {{ font-weight: 700; display: block; margin-bottom: .15rem; color: {TITLE_TEAL}; }}
.eh-callout.good {{ border-color: {SENTIMENT_COLORS['positive']}; background: {SENTIMENT_COLORS['positive']}14; }}
.eh-callout.warn {{ border-color: #E89B2D; background: #E89B2D17; }}
.eh-callout.bad {{ border-color: {SENTIMENT_COLORS['negative']}; background: {SENTIMENT_COLORS['negative']}12; }}
.eh-callout.note {{ border-color: {SENTIMENT_COLORS['neutral']}; background: #F4F6F6; }}
.eh-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: .8rem;
  margin: .5rem 0 1rem; }}
.eh-card {{ background: #FFFFFF; border: 1px solid {BORDER}; border-radius: .7rem; padding: .95rem 1.05rem;
  min-width: 0; display: flex; flex-direction: column; gap: .4rem; }}
.eh-card .head {{ display: flex; align-items: flex-start; gap: .6rem; }}
.eh-card .badge {{ flex: 0 0 auto; width: 1.8rem; height: 1.8rem; border-radius: 50%; background: {TEAL};
  color: #FFFFFF; font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: .95rem; }}
.eh-card h3 {{ font-size: 1.05rem; line-height: 1.3; margin: 0; padding: 0; color: {TITLE_TEAL}; font-weight: 700; }}
.eh-card p {{ margin: 0; line-height: 1.5; font-size: .95rem; }}
.eh-chips {{ display: flex; flex-wrap: wrap; gap: .4rem; margin-top: auto; padding-top: .3rem; }}
.eh-chip {{ background: {LIGHT_TEAL}; border-radius: 999px; padding: .2rem .65rem; font-size: .82rem; color: {TEXT}; }}
.eh-chip b {{ color: {TITLE_TEAL}; }}
.eh-table {{ width: 100%; border-collapse: collapse; overflow-wrap: break-word; font-size: .92rem; line-height: 1.4; margin: .3rem 0 1rem;
  table-layout: auto; }}
.eh-table th {{ text-align: left; font-weight: 700; color: {TITLE_TEAL}; border-bottom: 2px solid {BORDER};
  padding: .4rem .45rem; vertical-align: bottom; }}
.eh-table td {{ border-bottom: 1px solid {LIGHT_TEAL}; padding: .38rem .45rem; vertical-align: top;
  overflow-wrap: break-word; }}
.eh-table th.num {{ text-align: right; }}
.eh-table td.num {{ text-align: right; white-space: nowrap; }}
.eh-table td.muted {{ color: {MUTED}; }}
.eh-table th[title] {{ cursor: help; text-decoration: underline dotted {MUTED}; }}
.eh-bar {{ display: flex; align-items: center; gap: .4rem; min-width: 4.5rem; }}
.eh-bar .track {{ flex: 1 1 auto; height: .5rem; background: {LIGHT_TEAL}; border-radius: 999px; overflow: hidden;
  min-width: 1.5rem; }}
.eh-bar .fill {{ height: 100%; background: {TEAL}; border-radius: 999px; }}
.eh-bar .v {{ flex: 0 0 auto; font-variant-numeric: tabular-nums; }}
.eh-footer {{ text-align: center; color: {MUTED}; font-size: .85rem; line-height: 1.5; padding: .2rem 0 .6rem; }}
.eh-footer b {{ color: {TITLE_TEAL}; }}
@media (max-width: 640px) {{
  .eh-hero {{ padding: .9rem 1rem; }}
  .eh-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .55rem; }}
  .eh-kpi {{ padding: .65rem .7rem; }}
  .eh-cards {{ grid-template-columns: 1fr; }}
  .eh-table {{ font-size: .85rem; }}
  .eh-table th, .eh-table td {{ padding: .32rem .3rem; }}
  .ethio-flow {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .45rem; }}
}}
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
            "axisQuantitative": {"tickCount": 6},
            "title": {"fontSize": 15, "color": TITLE_TEAL, "anchor": "start"},
            "view": {"stroke": None},
        }
    }


def setup_page() -> None:
    """Call once at the top of every page (fonts, title colour, layout helpers)."""
    st.html(_CSS)


def show_chart(chart: alt.Chart | alt.LayerChart | alt.FacetChart | alt.HConcatChart | alt.VConcatChart) -> None:
    """Render an Altair chart at the full container width (works on phones).

    Streamlit's default sizing ("fit") squeezes title, axes, legend AND the bars
    into the chart's height, so a 3-bar chart collapsed into a thin line.
    "fit-x" fits only the width: the chart's ``height`` is the height of the
    plotting area, and the title, axes and legend are added around it.
    """
    if chart.autosize is alt.Undefined:
        chart = chart.properties(autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))
    st.altair_chart(chart, width="stretch")


def rows_height(n_rows: int, per_row: int = 44, minimum: int = 90) -> int:
    """Plot height for a horizontal bar chart with ``n_rows`` bars (or bar groups)."""
    return max(minimum, per_row * int(n_rows))


def room_scale(max_value: float, room: float = 1.3, **kwargs: Any) -> alt.Scale:
    """An x scale from 0 that leaves room at the right for the value written after each bar."""
    return alt.Scale(domain=[0, float(max_value) * room], nice=False, **kwargs)


def sentiment_color(field: str = "sentiment", title: str = "Sentiment", legend: bool = True) -> alt.Color:
    """The one sentiment colour scale used across the app."""
    return alt.Color(
        f"{field}:N",
        title=title,
        scale=alt.Scale(domain=SENTIMENT_ORDER, range=[SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]),
        sort=SENTIMENT_ORDER,
        legend=alt.Legend(title=title) if legend else None,
    )


def algorithm_color(field: str = "algorithm_label", title: str = "Algorithm", legend: bool = True) -> alt.Color:
    """Algorithm colours; ``legend=False`` when the algorithms are already named on the axis."""
    labels = list(ALGORITHM_COLORS)
    return alt.Color(f"{field}:N", title=title, sort=labels,
                     scale=alt.Scale(domain=labels, range=[ALGORITHM_COLORS[a] for a in labels]),
                     legend=alt.Legend(title=title) if legend else None)


# --------------------------------------------------------------------------- #
# Layout components (phone-friendly HTML cards; styles live in _CSS)
# --------------------------------------------------------------------------- #
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _inline(text: Any) -> str:
    """Escape text for HTML and turn **bold** into <b>bold</b> (the only markup allowed)."""
    return _BOLD_RE.sub(r"<b>\1</b>", html.escape(str(text)))


def hero(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    """Page header: a large title with a one-line subtitle (and an optional small label above)."""
    parts = ['<div class="eh eh-hero">']
    if eyebrow:
        parts.append(f'<div class="eyebrow">{_inline(eyebrow)}</div>')
    parts.append(f"<h1>{_inline(title)}</h1>")
    if subtitle:
        parts.append(f'<p class="sub">{_inline(subtitle)}</p>')
    parts.append("</div>")
    st.html("".join(parts))


def section(title: str, intro: str | None = None) -> None:
    """A section heading with an optional one- or two-sentence intro underneath."""
    intro_html = f'<p class="intro">{_inline(intro)}</p>' if intro else ""
    st.html(f'<div class="eh eh-section"><h2>{_inline(title)}</h2>{intro_html}</div>')


def kpi_cards(cards: list[tuple], accent: str | None = None) -> None:
    """A wrapping row of number cards.

    Each card is ``(label, value)``, ``(label, value, note)`` or
    ``(label, value, note, tooltip)``; ``note`` is a short line under the
    number, ``tooltip`` shows on hover (e.g. a GLOSSARY entry). Values must
    come from the data files, already formatted (fmt_num / fmt_pct / fmt_int).
    ``accent`` overrides the top-border colour of every card.
    """
    style = f' style="border-top-color:{html.escape(accent)}"' if accent else ""
    items = []
    for card in cards:
        label, value, note, tip = (tuple(card) + (None, None))[:4]
        title = f' title="{html.escape(str(tip), quote=True)}"' if tip else ""
        note_html = f'<div class="note">{_inline(note)}</div>' if note else ""
        items.append(f'<div class="eh-kpi"{style}{title}><div class="label">{_inline(label)}</div>'
                     f'<div class="value">{_inline(value)}</div>{note_html}</div>')
    st.html('<div class="eh eh-kpis">' + "".join(items) + "</div>")


def callout(text: str, kind: str = "info", title: str | None = None) -> None:
    """A tinted box for one key message. kind: info (teal), good, warn, bad, note (grey)."""
    kind = kind if kind in {"info", "good", "warn", "bad", "note"} else "info"
    ttl = f'<span class="ttl">{_inline(title)}</span>' if title else ""
    st.html(f'<div class="eh eh-callout {kind}">{ttl}{_inline(text)}</div>')


def info_cards(cards: list[tuple], numbered: bool = True) -> None:
    """Cards in a wrapping grid (one column on phones), e.g. key findings.

    Each card is ``(title, text)`` or ``(title, text, chips)`` where ``chips`` is
    a list of ``(label, value)`` pairs shown as small number pills.
    """
    items = []
    for i, card in enumerate(cards, start=1):
        title, text, chips = (tuple(card) + (None,))[:3]
        badge = f'<span class="badge">{i}</span>' if numbered else ""
        chip_html = ""
        if chips:
            chip_html = '<div class="eh-chips">' + "".join(
                f'<span class="eh-chip">{_inline(lbl)} <b>{_inline(val)}</b></span>' for lbl, val in chips
            ) + "</div>"
        items.append(f'<div class="eh-card"><div class="head">{badge}<h3>{_inline(title)}</h3></div>'
                     f"<p>{_inline(text)}</p>{chip_html}</div>")
    st.html('<div class="eh eh-cards">' + "".join(items) + "</div>")


def flow(steps: list[tuple[str, str]]) -> None:
    """Numbered pipeline boxes of equal width (wrap into tidy rows; two per row on phones).

    Each step is (big number or word, short text).
    """
    parts = [f'<div class="step"><b>{html.escape(str(big))}</b>{_inline(text)}</div>' for big, text in steps]
    st.html('<div class="eh ethio-flow">' + "".join(parts) + "</div>")


def view_switch(options: list[str], key: str, label: str = "Show") -> str:
    """A wrapping row of buttons that picks one view (used instead of st.tabs, whose
    tab strip is cut off on phones). Always returns one of ``options``."""
    choice = st.segmented_control(label, options, default=options[0], required=True, key=key,
                                  label_visibility="collapsed", wrap=True)
    return choice if choice in options else options[0]


def html_table(df: pd.DataFrame, columns: dict[str, str], *, num: tuple[str, ...] = (),
               bar: str | None = None, muted: tuple[str, ...] = (), tips: dict[str, str] | None = None,
               formats: dict[str, Any] | None = None) -> None:
    """A small, phone-friendly table (text wraps, no inner scrolling).

    ``columns`` maps data column -> header. ``num`` columns are right-aligned,
    ``bar`` is drawn as a number with a bar (scaled to the column's maximum),
    ``muted`` columns are grey, ``tips`` add a hover help to headers, and
    ``formats`` maps a column to a function that formats its value.
    """
    tips, formats = tips or {}, formats or {}
    head = []
    for col, header in columns.items():
        cls = ' class="num"' if col in num else ""
        tip = f' title="{html.escape(tips[col], quote=True)}"' if col in tips else ""
        head.append(f"<th{cls}{tip}>{html.escape(header)}</th>")
    bar_max = float(df[bar].max()) if bar and len(df) else 0.0
    body = []
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            val = row[col]
            shown = formats[col](val) if col in formats else val
            if col == bar:
                width = 100 * float(val) / bar_max if bar_max > 0 else 0
                cells.append(f'<td><div class="eh-bar"><span class="v">{html.escape(str(shown))}</span>'
                             f'<span class="track"><span class="fill" style="display:block; width:{width:.1f}%">'
                             '</span></span></div></td>')
            else:
                cls = "num" if col in num else ("muted" if col in muted else "")
                cls_attr = f' class="{cls}"' if cls else ""
                cells.append(f"<td{cls_attr}>{html.escape(str(shown))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.html('<div class="eh"><table class="eh-table"><thead><tr>' + "".join(head) + "</tr></thead><tbody>"
            + "".join(body) + "</tbody></table></div>")


def terms_expander(keys: list[str], extra: list[tuple[str, str]] | None = None,
                   label: str = "Terms used on this page") -> None:
    """One collapsed list of the GLOSSARY terms a page uses (instead of many captions).

    ``extra`` adds page-specific ``(term, definition)`` pairs.
    """
    lines = []
    for key in keys:
        term, _, definition = GLOSSARY[key].partition(": ")
        lines.append(f"- **{term}**: {definition}")
    for term, definition in extra or []:
        lines.append(f"- **{term}**: {definition}")
    with st.expander(label, icon=":material/menu_book:"):
        st.markdown("\n".join(lines))


def explore_links(items: list[tuple[str, str, str, str]], per_row: int | None = None) -> None:
    """Links to other pages as bordered tiles of equal width (stacked on phones).

    Each item is ``(page_path, label, icon, description)``, e.g.
    ``("views/results.py", "Results", ":material/bar_chart:", "Quality scores ...")``.
    By default all tiles share one row, so no tile is left alone on a last row.
    """
    per_row = per_row or len(items)
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (page, label, icon, desc) in zip(cols, items[start:start + per_row]):
            with col.container(border=True, height="stretch"):
                st.page_link(page, label=f"**{label}**", icon=icon)
                st.caption(desc)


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


FOOTER_LINE = "AIMSC ML Group 1 · Ethio Telecom sentiment clustering"


def page_footer() -> None:
    """Divider plus the project line and the data note, at the bottom of every page."""
    st.divider()
    st.html(
        f'<div class="eh eh-footer"><b>{html.escape(FOOTER_LINE)}</b><br>'
        "All numbers are read from the project's aggregate result files. "
        "No real comment, comment ID or user name is published.</div>"
    )
