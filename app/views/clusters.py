"""Clusters page: what is inside each cluster of the main algorithm (K-Means).

Every number is read from app/data (aggregate tables). No comment text is shown.
"""
from __future__ import annotations

import html
import math

import altair as alt
import pandas as pd
import streamlit as st

import common

SETTINGS = common.settings()
INSTITUTE = str(SETTINGS.get("institute", "Ethio Telecom"))
MAIN = str(SETTINGS["main_algorithm"])
MAIN_LABEL = common.ALGORITHM_LABELS.get(MAIN, MAIN)
K = int(SETTINGS["n_clusters"])
NAMES = common.cluster_sentiment(MAIN)  # cluster number -> sentiment name
SENT_RANK = {s: i for i, s in enumerate(common.SENTIMENT_ORDER)}
# Clusters in the app's sentiment order: positive, neutral, negative.
CLUSTERS = sorted(NAMES, key=lambda c: SENT_RANK.get(NAMES[c], 99))
TOP_N = 12  # words shown per cluster and language


# --------------------------------------------------------------------------- #
# Small helpers (local to this page)
# --------------------------------------------------------------------------- #
def cluster_label(cluster: int, sentiment: str | None = None) -> str:
    """'Positive (cluster 0)'."""
    s = sentiment if sentiment is not None else NAMES.get(int(cluster), "?")
    return f"{s.capitalize()} (cluster {int(cluster)})"


CLUSTER_LABELS = [cluster_label(c) for c in CLUSTERS]


def bar_height(n_rows: int, per_row: int = 40) -> int:
    return common.rows_height(n_rows, per_row=per_row)


def coloured_cards(cards: list[tuple[str, str, str, str, str]]) -> None:
    """KPI cards (same style as common.kpi_cards) with one accent colour per card.

    Each card is ``(label, value, note, tooltip, colour)``.
    """
    items = []
    for label, value, note, tip, colour in cards:
        title = f' title="{html.escape(tip, quote=True)}"' if tip else ""
        items.append(
            f'<div class="eh-kpi" style="border-top-color:{html.escape(colour)}"{title}>'
            f'<div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>'
            f'<div class="note">{html.escape(note)}</div></div>'
        )
    st.html('<div class="eh eh-kpis">' + "".join(items) + "</div>")


def stacked_sentiment_chart(df: pd.DataFrame, group_col: str, group_title: str, title: str,
                            sort: list[str] | None = None) -> alt.Chart:
    """100%-stacked horizontal bars: share of positive / neutral / negative per group."""
    d = df.copy()
    d["group"] = d[group_col].astype(str)
    order = [g for g in sort if g in set(d["group"])] if sort is not None else d["group"].tolist()
    long = d.melt(id_vars=["group", "comments"], value_vars=common.SENTIMENT_ORDER,
                  var_name="sentiment", value_name="percent")
    long["stack_order"] = long["sentiment"].map(SENT_RANK)
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=160)),
            x=alt.X("percent:Q", stack="normalize", title="Share of the group's comments",
                    axis=alt.Axis(format="%")),
            color=common.sentiment_color(),
            order=alt.Order("stack_order:Q"),
            tooltip=[alt.Tooltip("group:N", title=group_title),
                     alt.Tooltip("comments:Q", title="Comments in the group", format=","),
                     alt.Tooltip("sentiment:N", title="Sentiment"),
                     alt.Tooltip("percent:Q", title="Percent", format=".1f")],
        )
        .properties(title=title, height=bar_height(len(order), per_row=36))
    )


def p_value_text(p: float) -> str:
    """9.46e-76 -> '9.5 × 10⁻⁷⁶' (plain reading of a tiny p-value)."""
    if p <= 0:
        return "0"
    if p >= 0.001:
        return f"{p:.3f}"
    exp = math.floor(math.log10(p))
    mant = p / 10 ** exp
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant:.1f} × 10{sup}"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
n_total = common.n_clustered(MAIN)

sizes = common.table("cluster_sizes").copy()
sizes["sentiment"] = [common.cluster_sentiment(a).get(int(c), "?") for a, c in zip(sizes["algorithm"], sizes["cluster"])]
sizes["label"] = [cluster_label(c, s) for c, s in zip(sizes["cluster"], sizes["sentiment"])]
main_sizes = sizes[sizes["algorithm"] == MAIN].copy()
main_sizes["text"] = [f"{p:.1f}%" for p in main_sizes["percent"]]  # counts are on the cards above

prof = common.table("sentiment_mapping")
prof = prof[prof["algorithm"] == MAIN].copy()
prof["Cluster"] = [cluster_label(c, s) for c, s in zip(prof["cluster"], prof["sentiment"])]
prof["order"] = prof["sentiment"].map(SENT_RANK)
prof = prof.sort_values("order")
prof_by_cluster = prof.set_index("cluster")

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
common.hero(
    "What is inside each cluster",
    f"How {MAIN_LABEL} split {common.fmt_int(n_total)} {INSTITUTE} comments into {K} groups: "
    "their size, words, aspects and where they come from.",
    eyebrow=f"Clusters · {MAIN_LABEL}",
)

# --------------------------------------------------------------------------- #
# 1. Size
# --------------------------------------------------------------------------- #
common.section("How big is each cluster?",
               "Each card is one cluster, named by its sentiment. No comment text is shown on this page.")
size_cards = []
for c in CLUSTERS:
    row = main_sizes[main_sizes["cluster"] == c].iloc[0]
    size_cards.append((
        cluster_label(c), common.fmt_int(row["comments"]),
        f"{row['percent']:.1f}% of all comments · net score {common.fmt_num(prof_by_cluster.loc[c, 'net_score'], 3)}",
        "Net score: share of the cluster's comments with more positive indicators minus the share with "
        "more negative ones.",
        common.SENTIMENT_COLORS.get(NAMES[c], common.TEAL),
    ))
coloured_cards(size_cards)

base = alt.Chart(main_sizes).encode(
    y=alt.Y("label:N", sort=CLUSTER_LABELS, title=None),
    x=alt.X("percent:Q", title="Share of all comments (%)", scale=common.room_scale(main_sizes["percent"].max())),
)
size_chart = (
    base.mark_bar().encode(
        color=common.sentiment_color(legend=False),
        tooltip=[alt.Tooltip("label:N", title="Cluster"), alt.Tooltip("comments:Q", title="Comments", format=","),
                 alt.Tooltip("percent:Q", title="Percent", format=".2f")],
    )
    + base.mark_text(align="left", dx=4, fontSize=13).encode(text="text:N")
).properties(title=f"Cluster sizes ({MAIN_LABEL})", height=bar_height(len(CLUSTERS), per_row=44))
common.show_chart(size_chart)
common.callout("Most comments carry no clear opinion word, so the **neutral** cluster is by far the largest.",
               kind="note")

with st.expander("Compare with K-Medoids and Agglomerative", icon=":material/compare_arrows:"):
    comp = sizes.copy()
    comp["algorithm_label"] = comp["algorithm"].map(common.ALGORITHM_LABELS)
    comp["stack_order"] = comp["sentiment"].map(SENT_RANK)
    algo_order = [common.ALGORITHM_LABELS[a] for a in common.ALGORITHM_ORDER if a in set(comp["algorithm"])]
    comp_chart = (
        alt.Chart(comp)
        .mark_bar()
        .encode(
            y=alt.Y("algorithm_label:N", sort=algo_order, title=None),
            x=alt.X("percent:Q", stack="normalize", title="Share of all comments", axis=alt.Axis(format="%")),
            color=common.sentiment_color(),
            order=alt.Order("stack_order:Q"),
            tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"), alt.Tooltip("label:N", title="Cluster"),
                     alt.Tooltip("comments:Q", title="Comments", format=","),
                     alt.Tooltip("percent:Q", title="Percent", format=".2f")],
        )
        .properties(title="Cluster sizes of the three algorithms", height=bar_height(len(algo_order), per_row=44))
    )
    common.show_chart(comp_chart)
    agree = common.table("algorithm_agreement").set_index("algorithm")
    others = [a for a in common.ALGORITHM_ORDER if a != MAIN and a in agree.index]
    common.kpi_cards([
        (f"{MAIN_LABEL} vs {common.ALGORITHM_LABELS[a]}", common.fmt_num(agree.loc[MAIN, a], 3),
         "ARI, 1 = identical groups", common.GLOSSARY["ari"])
        for a in others
    ])

# --------------------------------------------------------------------------- #
# 2. Indicator profile
# --------------------------------------------------------------------------- #
common.section(
    "Why is a cluster called positive, neutral or negative?",
    "The algorithm only returns cluster numbers. We name each cluster afterwards from its sentiment "
    "indicators: the highest **net score** becomes positive, the lowest negative, the middle one neutral.",
)
MEASURES = {
    "share_positive_indicators": "More positive indicators",
    "share_negative_indicators": "More negative indicators",
    "share_no_indicator": "No indicator at all",
    "share_questions": "Contains a question",
}
prof_long = prof.melt(id_vars=["Cluster", "sentiment", "comments"], value_vars=list(MEASURES),
                      var_name="measure", value_name="share")
prof_long["measure"] = prof_long["measure"].map(MEASURES)
prof_chart = (
    alt.Chart(prof_long)
    .mark_bar()
    .encode(
        y=alt.Y("measure:N", sort=list(MEASURES.values()), title=None),
        yOffset=alt.YOffset("Cluster:N", sort=prof["Cluster"].tolist()),
        x=alt.X("share:Q", title="Share of the cluster's comments", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=common.sentiment_color(title="Cluster"),
        tooltip=[alt.Tooltip("Cluster:N"), alt.Tooltip("measure:N", title="Measure"),
                 alt.Tooltip("share:Q", title="Share", format=".2%")],
    )
    .properties(title="Sentiment indicator profile of each cluster",
                height=bar_height(len(MEASURES), per_row=20 * len(CLUSTERS)))
)
common.show_chart(prof_chart)

profile_cards = []
for _, r in prof.iterrows():
    length = ("Average length", f"{r['mean_tokens']:.1f} words")
    if r["sentiment"] == "positive":
        profile_cards.append((r["Cluster"], "Comments with more positive than negative indicators.",
                              [("More positive", common.fmt_pct(r["share_positive_indicators"])), length]))
    elif r["sentiment"] == "negative":
        profile_cards.append((r["Cluster"], "Comments with more negative indicators; the longest comments.",
                              [("More negative", common.fmt_pct(r["share_negative_indicators"])), length]))
    else:
        profile_cards.append((r["Cluster"], "Short comments with no sentiment word or emoji; many are questions.",
                              [("No indicator", common.fmt_pct(r["share_no_indicator"])),
                               ("Questions", common.fmt_pct(r["share_questions"])), length]))
common.info_cards(profile_cards, numbered=False)
common.callout(
    "The clusters follow the indicator words very closely, so they are only as good as the word list. "
    "A complaint that uses no listed word (for example a short report that the network is down) lands in "
    "the **neutral** cluster, which therefore also holds many hidden complaints.",
    kind="warn", title="What this means",
)

with st.expander("Full indicator profile table", icon=":material/table:"):
    prof_table = prof[["Cluster", "comments", *MEASURES, "net_score", "mean_tokens"]].rename(
        columns={"comments": "Comments", **MEASURES, "net_score": "Net score", "mean_tokens": "Average length (words)"})
    pct_cfg = {m: st.column_config.ProgressColumn(m, format="percent", min_value=0.0, max_value=1.0)
               for m in MEASURES.values()}
    st.dataframe(prof_table, hide_index=True, width="stretch", column_config={
        **pct_cfg,
        "Comments": st.column_config.NumberColumn(format="localized"),
        "Net score": st.column_config.NumberColumn(
            format="%.4f", help="Share with more positive indicators minus share with more negative ones."),
        "Average length (words)": st.column_config.NumberColumn(
            format="%.1f", help="Average number of tokens (words after cleaning) per comment."),
    })

# --------------------------------------------------------------------------- #
# 3. Top words
# --------------------------------------------------------------------------- #
common.section(
    "Which words does each cluster use most?",
    f"The {TOP_N} most typical words per cluster and language: frequent in this cluster, rare in the "
    "other two. Two-word items are word pairs that often appear together.",
)
am = common.table("top_terms_amharic")
en = common.table("top_terms_english")
gloss = common.table("term_glosses")
gloss_map = dict(zip(gloss["term"].astype(str), gloss["gloss"].astype(str)))
used_help = "How often the word appears in this cluster's comments (after cleaning and stemming)."

word_view = common.view_switch(CLUSTER_LABELS, key="clusters_word_view", label="Cluster")
c = CLUSTERS[CLUSTER_LABELS.index(word_view)]
a = am[am["cluster"] == c].sort_values("rank").head(TOP_N).copy()
a["meaning"] = a["term"].astype(str).map(gloss_map).fillna("-")
e = en[en["cluster"] == c].sort_values("rank").head(TOP_N).copy()
col_am, col_en = st.columns([3, 2], gap="large")
with col_am:
    st.markdown("**Amharic words**")
    common.html_table(a, {"rank": "#", "term": "Word", "meaning": "English meaning", "count": "Times used"},
                      num=("rank",), bar="count", muted=("meaning",), tips={"count": used_help})
with col_en:
    st.markdown("**English words**")
    common.html_table(e, {"rank": "#", "term": "Word", "count": "Times used"},
                      num=("rank",), bar="count", tips={"count": used_help})
common.info_cards([
    ("Positive", "Thanks and praise."),
    ("Neutral", "Products and practical matters: Wi-Fi, telebirr, packages, accounts."),
    ("Negative", "Accusations and politics; in English also religious words, a sign that some off-topic "
                 "arguments passed the relevance filter."),
], numbered=False)

# --------------------------------------------------------------------------- #
# 4. Aspects
# --------------------------------------------------------------------------- #
asp = common.table("aspects_by_cluster")
no_aspect = asp[asp["aspect"].str.startswith("(")]
asp = asp[~asp["aspect"].str.startswith("(")].copy()
common.section(
    f"Which aspects of {INSTITUTE} does each cluster talk about?",
    f"Keyword search for {len(asp)} aspect groups. A comment can mention several aspects. "
    "The dark tick is the share among all comments.",
)
rows = []
for c in CLUSTERS:
    prefix = f"cluster_{c}_{NAMES[c]}"
    for _, r in asp.iterrows():
        rows.append({"aspect": r["aspect"], "Cluster": cluster_label(c), "sentiment": NAMES[c],
                     "percent": r[f"{prefix}_percent"], "comments": r[f"{prefix}_comments"],
                     "all_percent": r["all_percent"]})
asp_long = pd.DataFrame(rows)
aspect_order = asp.sort_values("all_percent", ascending=False)["aspect"].tolist()
asp_bars = (
    alt.Chart(asp_long)
    .mark_bar()
    .encode(
        y=alt.Y("aspect:N", sort=aspect_order, title=None),
        yOffset=alt.YOffset("Cluster:N", sort=CLUSTER_LABELS),
        x=alt.X("percent:Q", title="Comments mentioning it (%)"),
        color=common.sentiment_color(title="Cluster"),
        tooltip=[alt.Tooltip("aspect:N", title="Aspect"), alt.Tooltip("Cluster:N"),
                 alt.Tooltip("percent:Q", title="Percent", format=".2f"),
                 alt.Tooltip("comments:Q", title="Comments", format=",")],
    )
)
asp_all = (
    alt.Chart(asp)
    .mark_tick(color=common.TEXT, thickness=2)
    .encode(
        y=alt.Y("aspect:N", sort=aspect_order, title=None),
        x=alt.X("all_percent:Q"),
        tooltip=[alt.Tooltip("aspect:N", title="Aspect"),
                 alt.Tooltip("all_percent:Q", title="All comments (%)", format=".2f")],
    )
)
common.show_chart((asp_bars + asp_all).properties(
    title="Aspects mentioned per cluster", height=bar_height(len(aspect_order), per_row=16 * len(CLUSTERS))))
if not no_aspect.empty:
    st.caption(f"{no_aspect['all_percent'].iloc[0]:.1f}% of all comments contain none of the aspect keywords. "
               "This is a rough keyword count, not a classifier.")

aspect_cards = []
for s in common.SENTIMENT_ORDER:
    c = next((k for k in CLUSTERS if NAMES[k] == s), None)
    if c is None:
        continue
    col = f"cluster_{c}_{s}_percent"
    r = asp.loc[(asp[col] - asp["all_percent"]).idxmax()]
    aspect_cards.append((
        f"{s.capitalize()}: {r['aspect']}",
        "The aspect this cluster mentions most above average.",
        [("This cluster", f"{r[col]:.1f}%"), ("All comments", f"{r['all_percent']:.1f}%")],
    ))
common.info_cards(aspect_cards, numbered=False)

# --------------------------------------------------------------------------- #
# 5. Sentiment by group
# --------------------------------------------------------------------------- #
common.section(
    "Where do the positive and negative comments come from?",
    f"Each comment's {MAIN_LABEL} cluster name (not our hand labels). Many complaints sit in the neutral "
    "cluster, so **compare the groups with each other** rather than reading exact percentages.",
)
group_view = common.view_switch(["Source type", "Video topic", "Month", "Language"], key="clusters_group_view",
                                label="Group comments by")
if group_view == "Source type":
    src_t = common.table("sentiment_by_source_type").copy()
    common.show_chart(stacked_sentiment_chart(src_t, "source_type", "Source type", "Sentiment by source type"))
    st.caption("**official** = the institute's own channels · **media** = Ethiopian media houses · "
               "**other** = channels found by search. Own channels are the most positive; media videos draw "
               "the highest negative share. Single channels are not shown.")
elif group_view == "Video topic":
    top_t = common.table("sentiment_by_topic").sort_values("comments", ascending=False)
    common.show_chart(stacked_sentiment_chart(top_t, "topic", "Video topic", "Sentiment by video topic"))
    st.caption("Topic comes from the video title (or YouTube category). Topics with few comments are too "
               "small for conclusions.")
elif group_view == "Month":
    min_month = int(SETTINGS["min_comments_per_month"])
    mon = common.table("sentiment_by_month")
    mon_kept = mon[mon["comments"] >= min_month].sort_values("month")
    common.show_chart(stacked_sentiment_chart(mon_kept, "month", "Month", "Sentiment by month", sort=None))
    st.caption(f"Months with at least {min_month} comments ({len(mon_kept)} of {len(mon)}). A few videos "
               "dominate each month, so changes may reflect which videos were collected rather than opinion.")
else:
    lang = common.table("sentiment_by_language").copy()
    lang["language"] = lang["language"].map(lambda l: common.LANGUAGE_LABELS.get(l, l))
    common.show_chart(stacked_sentiment_chart(lang, "language", "Language", "Sentiment by language"))
    st.caption("Language was removed from the embeddings by centring, so this difference comes from the "
               "indicator words: either a real difference between writers or uneven word-list coverage.")

# --------------------------------------------------------------------------- #
# 6. Association tests
# --------------------------------------------------------------------------- #
assoc = common.table("association_tests").copy()
var_names = {"source": "Source channel (small channels pooled)", "source_type": "Source type",
             "topic": "Video topic", "month": "Month of the comment", "language": "Language"}
v_min, v_max = float(assoc["cramers_v"].min()), float(assoc["cramers_v"].max())
n_sig = int((assoc["p_value"] < 0.05).sum())
n_tests = len(assoc)
strongest_by = assoc.loc[assoc["cramers_v"].idxmax(), "by"]
strongest = var_names.get(strongest_by, str(strongest_by))
short_names = {"source": "Channel", "source_type": "Source type", "topic": "Topic", "month": "Month",
               "language": "Language"}

common.section(
    "Are these differences real?",
    "A chi-square test checks whether the shares differ more than chance; Cramér's V says how strong the link is.",
)
common.kpi_cards([
    ("Significant tests", f"{n_sig} of {n_tests}", "p-value below 0.05",
     "p-value: the chance of a difference this large if there were no real link."),
    ("Cramér's V range", f"{v_min:.2f} to {v_max:.2f}", "0 = no link, 1 = complete", common.GLOSSARY["cramers_v"]),
    ("Strongest link", short_names.get(strongest_by, strongest), f"Cramér's V {assoc['cramers_v'].max():.2f}",
     common.GLOSSARY["cramers_v"]),
])
assoc_show = pd.DataFrame({
    "by": assoc["by"].map(lambda b: var_names.get(b, b)),
    "chi2": assoc["chi2"].map(lambda x: f"{x:,.1f}"),
    "dof": assoc["dof"].astype(int),
    "p": assoc["p_value"].map(p_value_text),
    "v": assoc["cramers_v"],
})
common.html_table(
    assoc_show, {"by": "Compared with", "chi2": "Chi-square", "dof": "df", "p": "p-value", "v": "Cramér's V"},
    num=("chi2", "dof", "p"), bar="v", formats={"v": lambda x: f"{x:.3f}"},
    tips={"dof": "Degrees of freedom: number of independent comparisons in the test (more groups = more).",
          "p": "The chance of a difference this large if there were no real link.",
          "v": common.GLOSSARY["cramers_v"]},
)
plain = (f"All {n_tests} differences are real (p-values far below 0.05), " if n_sig == n_tests
         else f"{n_sig} of {n_tests} differences pass the test, ")
plain += f"but they are weak to moderate (Cramér's V {v_min:.2f} to {v_max:.2f})."
if str(strongest_by) == "month":
    plain += (" The strongest link is with the month, but many months have few comments and a few videos "
              "dominate each month, so read it with care.")
else:
    plain += f" The strongest link is with the {strongest.lower()}."
common.callout(plain, kind="info", title="In plain words")

# --------------------------------------------------------------------------- #
# 7. Cohesion and centre distances
# --------------------------------------------------------------------------- #
dist = common.table("centre_distances").set_index("index")
pairs = []
for i, a in enumerate(CLUSTERS):
    for b in CLUSTERS[i + 1:]:
        pairs.append((float(dist.loc[f"cluster_{a}", f"cluster_{b}"]), a, b))
pairs.sort()
(d_lo, a_lo, b_lo), (d_hi, a_hi, b_hi) = pairs[0], pairs[-1]
overall_sil = common.metric_row(MAIN)["silhouette"]

common.section("How tight and how far apart are the clusters?",
               "Geometry of the clusters in the feature space; this says nothing about whether the sentiment is right.")
common.kpi_cards([
    ("Overall silhouette", common.fmt_num(overall_sil, 3), "-1 to 1, higher = better separated",
     common.GLOSSARY["silhouette"]),
    ("Closest centres", f"{NAMES[a_lo].capitalize()} · {NAMES[b_lo].capitalize()}",
     f"distance {common.fmt_num(d_lo, 3)}", "Euclidean distance between the cluster centres."),
    ("Farthest apart", f"{NAMES[a_hi].capitalize()} · {NAMES[b_hi].capitalize()}",
     f"distance {common.fmt_num(d_hi, 3)}", "Euclidean distance between the cluster centres."),
])
common.callout(
    "The clusters overlap rather than forming separate clouds, but almost no comment is closer to another "
    "cluster than to its own, and the order of the centres makes sense for sentiment. Our hand labels still "
    "show many complaints in the neutral cluster (see Results).",
    kind="note",
)
coh = common.table("cluster_cohesion").copy()
coh["Cluster"] = coh["cluster"].map(lambda c: cluster_label(int(c)))
coh["order"] = coh["cluster"].map(lambda c: SENT_RANK.get(NAMES.get(int(c), ""), 99))
coh = coh.sort_values("order")
common.html_table(
    coh.assign(neg=coh["share_negative_silhouette"].map(lambda x: common.fmt_pct(x, 1))),
    {"Cluster": "Cluster", "mean_distance_to_own_centre": "Avg. distance to own centre",
     "mean_silhouette": "Avg. silhouette", "neg": "Negative silhouette"},
    num=("mean_distance_to_own_centre", "mean_silhouette", "neg"),
    formats={"mean_distance_to_own_centre": lambda x: common.fmt_num(x, 3),
             "mean_silhouette": lambda x: common.fmt_num(x, 3)},
    tips={"mean_distance_to_own_centre": "Smaller = the comments of the cluster lie closer together.",
          "mean_silhouette": common.GLOSSARY["silhouette"],
          "neg": "Share of comments that are closer to another cluster than to their own."},
)
with st.expander("Distance between the cluster centres", icon=":material/straighten:"):
    dist_show = dist.loc[[f"cluster_{c}" for c in CLUSTERS], [f"cluster_{c}" for c in CLUSTERS]]
    dist_show.index = CLUSTER_LABELS
    dist_show.columns = CLUSTER_LABELS
    st.dataframe(dist_show, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f")
                                                            for c in CLUSTER_LABELS})
    st.caption(f"Euclidean distance in the {int(SETTINGS['pca_components']) + 2}-number feature space "
               "(larger = more different).")

common.terms_expander(
    ["kmeans", "kmedoids", "agglomerative", "ari", "indicator", "embedding", "centring", "silhouette", "cramers_v"],
    extra=[
        ("Net score", "share of a cluster's comments with more positive indicators minus the share with more "
                      "negative ones."),
        ("Class-based TF-IDF", "ranks a word high if it is frequent in one cluster and rare in the others."),
        ("Stemming and stop words", "word endings are removed so forms of a word count together, and very "
                                    "common words such as 'the' or 'and' are dropped."),
        ("Chi-square test and p-value", "checks whether shares differ between groups more than chance; "
                                        "p below 0.05 means the difference is unlikely to be chance."),
    ],
)

common.page_footer()
