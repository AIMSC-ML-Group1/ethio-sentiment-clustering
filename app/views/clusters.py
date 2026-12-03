"""Clusters page: what is inside each cluster of the main algorithm (K-Means).

Every number is read from app/data (aggregate tables). No comment text is shown.
"""
from __future__ import annotations

import math

import altair as alt
import pandas as pd
import streamlit as st

import common

SETTINGS = common.settings()
MAIN = str(SETTINGS["main_algorithm"])
MAIN_LABEL = common.ALGORITHM_LABELS.get(MAIN, MAIN)
NAMES = common.cluster_sentiment(MAIN)  # cluster number -> sentiment name
SENT_RANK = {s: i for i, s in enumerate(common.SENTIMENT_ORDER)}
# Clusters in the app's sentiment order: positive, neutral, negative.
CLUSTERS = sorted(NAMES, key=lambda c: SENT_RANK.get(NAMES[c], 99))
TOP_N = 12  # same length as the report's Tables 18 and 19


# --------------------------------------------------------------------------- #
# Small helpers (local to this page)
# --------------------------------------------------------------------------- #
def cluster_label(cluster: int, sentiment: str | None = None) -> str:
    """'Positive (cluster 0)'."""
    s = sentiment if sentiment is not None else NAMES.get(int(cluster), "?")
    return f"{s.capitalize()} (cluster {int(cluster)})"


CLUSTER_LABELS = [cluster_label(c) for c in CLUSTERS]


def bar_height(n_rows: int, per_row: int = 34, minimum: int = 120) -> int:
    return max(minimum, per_row * n_rows)


def stacked_sentiment_chart(df: pd.DataFrame, group_col: str, group_title: str,
                            sort: list[str] | None = None) -> alt.Chart:
    """100%-stacked horizontal bars: share of positive / neutral / negative per group.

    ``df`` has the columns ``group_col``, ``comments``, ``positive``, ``neutral``,
    ``negative`` (percent of the group's comments).
    """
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
            y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=140)),
            x=alt.X("percent:Q", stack="normalize", title="Share of the group's comments",
                    axis=alt.Axis(format="%")),
            color=common.sentiment_color(),
            order=alt.Order("stack_order:Q"),
            tooltip=[alt.Tooltip("group:N", title=group_title),
                     alt.Tooltip("comments:Q", title="Comments in the group", format=","),
                     alt.Tooltip("sentiment:N", title="Sentiment"),
                     alt.Tooltip("percent:Q", title="Percent", format=".1f")],
        )
        .properties(height=bar_height(len(order), per_row=26))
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
# Page
# --------------------------------------------------------------------------- #
st.title("Clusters")
n_total = common.n_clustered(MAIN)
st.markdown(
    f"The main algorithm, **{MAIN_LABEL}**, split the **{common.fmt_int(n_total)}** comments into "
    f"**{SETTINGS['n_clusters']}** groups (clusters). This page shows how big each cluster is, why it got its "
    "sentiment name, which words and aspects it talks about, and how its share changes between sources, "
    "topics, months and languages. No comment text is shown."
)
common.explain(MAIN)

# 1. Size ------------------------------------------------------------------- #
st.header("1. How big is each cluster?")
sizes = common.table("cluster_sizes")
sizes["sentiment"] = [common.cluster_sentiment(a).get(int(c), "?") for a, c in zip(sizes["algorithm"], sizes["cluster"])]
sizes["label"] = [cluster_label(c, s) for c, s in zip(sizes["cluster"], sizes["sentiment"])]
main_sizes = sizes[sizes["algorithm"] == MAIN].copy()
main_sizes["text"] = [f"{p:.1f}%  ({common.fmt_int(n)})" for p, n in zip(main_sizes["percent"], main_sizes["comments"])]

metric_cols = st.columns(len(CLUSTERS))
for col, c in zip(metric_cols, CLUSTERS):
    row = main_sizes[main_sizes["cluster"] == c].iloc[0]
    col.metric(cluster_label(c), common.fmt_int(row["comments"]))
    col.caption(f"{row['percent']:.2f}% of all comments")

x_max = float(main_sizes["percent"].max()) * 1.35
base = alt.Chart(main_sizes).encode(
    y=alt.Y("label:N", sort=CLUSTER_LABELS, title=None),
    x=alt.X("percent:Q", title="Share of all comments (%)", scale=alt.Scale(domain=[0, x_max])),
)
size_chart = (
    base.mark_bar().encode(
        color=common.sentiment_color(legend=False),
        tooltip=[alt.Tooltip("label:N", title="Cluster"), alt.Tooltip("comments:Q", title="Comments", format=","),
                 alt.Tooltip("percent:Q", title="Percent", format=".2f")],
    )
    + base.mark_text(align="left", dx=4, fontSize=13).encode(text="text:N")
).properties(height=bar_height(len(CLUSTERS), per_row=48))
common.show_chart(size_chart)
st.caption("Most comments carry no clear opinion word, so the neutral cluster is by far the largest.")

with st.expander("Compare with the other two algorithms"):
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
        .properties(height=bar_height(len(algo_order), per_row=44))
    )
    common.show_chart(comp_chart)
    agree = common.table("algorithm_agreement").set_index("algorithm")
    others = [a for a in common.ALGORITHM_ORDER if a != MAIN and a in agree.index]
    parts = [f"{common.ALGORITHM_LABELS[a]} {common.fmt_num(agree.loc[MAIN, a])}" for a in others]
    st.markdown(
        "All three algorithms find almost the same three groups. Agreement of "
        f"{MAIN_LABEL} with the others (ARI): " + ", ".join(parts) + "."
    )
    common.explain("kmedoids")
    common.explain("agglomerative")
    common.explain("ari")

# 2. Indicator profile -------------------------------------------------------- #
st.header("2. Why is a cluster called positive, negative or neutral?")
st.markdown(
    "The algorithm itself only gives numbers (cluster 0, 1, 2). We name each cluster afterwards from its "
    "**sentiment indicator profile**: what share of its comments contain more positive than negative "
    "indicators, more negative than positive ones, or none at all. The cluster with the highest "
    "*net score* (positive share minus negative share) is called **positive**, the lowest **negative**, "
    "and the one in between **neutral**."
)
common.explain("indicator")

prof = common.table("sentiment_mapping")
prof = prof[prof["algorithm"] == MAIN].copy()
prof["Cluster"] = [cluster_label(c, s) for c, s in zip(prof["cluster"], prof["sentiment"])]
prof["order"] = prof["sentiment"].map(SENT_RANK)
prof = prof.sort_values("order")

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
    .properties(height=bar_height(len(MEASURES) * len(CLUSTERS), per_row=18))
)
common.show_chart(prof_chart)

prof_table = prof[["Cluster", "comments", *MEASURES, "net_score", "mean_tokens"]].rename(
    columns={"comments": "Comments", **MEASURES, "net_score": "Net score", "mean_tokens": "Average length (words)"})
pct_cfg = {m: st.column_config.ProgressColumn(m, format="percent", min_value=0.0, max_value=1.0) for m in MEASURES.values()}
st.dataframe(
    prof_table, hide_index=True, width="stretch",
    column_config={
        **pct_cfg,
        "Comments": st.column_config.NumberColumn(format="localized"),
        "Net score": st.column_config.NumberColumn(format="%.4f",
                                                   help="Share with more positive indicators minus share with more negative ones."),
        "Average length (words)": st.column_config.NumberColumn(
            format="%.1f", help="Average number of tokens (words after cleaning) per comment."),
    },
)

bullets = []
for _, r in prof.iterrows():
    if r["sentiment"] == "positive":
        bullets.append(f"- **{r['Cluster']}**: {common.fmt_pct(r['share_positive_indicators'], 2)} of its comments "
                       "have more positive indicators than negative ones.")
    elif r["sentiment"] == "negative":
        bullets.append(f"- **{r['Cluster']}**: {common.fmt_pct(r['share_negative_indicators'], 2)} of its comments "
                       f"have more negative indicators. Its comments are the longest "
                       f"({r['mean_tokens']:.1f} words on average).")
    else:
        bullets.append(f"- **{r['Cluster']}**: {common.fmt_pct(r['share_no_indicator'], 2)} of its comments have "
                       f"no sentiment word or emoji at all. Its comments are short ({r['mean_tokens']:.1f} words) "
                       f"and {common.fmt_pct(r['share_questions'])} contain a question.")
st.markdown("\n".join(bullets))
st.info(
    "So the clusters follow the sentiment indicators very closely. The clusters can only be as good as the "
    "word list: a complaint that uses no listed word (for example a short report that the network is down) "
    "lands in the neutral cluster. That is why the neutral cluster also holds many hidden complaints.",
    icon=":material/info:",
)

# 3. Top words --------------------------------------------------------------- #
st.header("3. Which words does each cluster use most?")
st.markdown(
    f"The {TOP_N} most typical words of each cluster, separately for Amharic and English. A word ranks high "
    "if it is frequent in this cluster and rare in the other two (class-based TF-IDF), so words typical of "
    "one cluster rank higher, although a few very common words still appear in every list. Words were "
    "**stemmed** (endings removed, so different forms of a word are counted together) and **stop words** "
    "(very common words such as 'the' or 'and') were removed. Items with **two words**, such as ኢትዮ ቴሌኮም, are word pairs "
    "that often appear together."
)
am = common.table("top_terms_amharic")
en = common.table("top_terms_english")
gloss = common.table("term_glosses")
gloss_map = dict(zip(gloss["term"].astype(str), gloss["gloss"].astype(str)))

tabs = st.tabs(CLUSTER_LABELS)
for tab, c in zip(tabs, CLUSTERS):
    with tab:
        a = am[am["cluster"] == c].sort_values("rank").head(TOP_N).copy()
        a["English meaning"] = a["term"].astype(str).map(gloss_map).fillna("-")
        a = a[["rank", "term", "English meaning", "count"]].rename(
            columns={"rank": "Rank", "term": "Amharic word", "count": "Times used"})
        e = en[en["cluster"] == c].sort_values("rank").head(TOP_N)[["rank", "term", "count"]].rename(
            columns={"rank": "Rank", "term": "English word", "count": "Times used"})
        used_help = "How often the word appears in this cluster's comments (after cleaning and stemming)."
        st.subheader("Amharic words")
        st.dataframe(a, hide_index=True, width="stretch", column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "English meaning": st.column_config.TextColumn(width="large"),
            "Times used": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                          max_value=int(max(a["Times used"].max(), 1)),
                                                          help=used_help),
        })
        st.subheader("English words")
        st.dataframe(e, hide_index=True, width="stretch", column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Times used": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                          max_value=int(max(e["Times used"].max(), 1)),
                                                          help=used_help),
        })
st.caption(
    "Reading the lists: the positive cluster is full of thanks and praise, the negative cluster of accusations "
    "and politics (in English also religious words, a sign that some off-topic arguments passed the relevance "
    "filter), and the neutral cluster of products and practical matters such as Wi-Fi, telebirr, packages "
    "and accounts."
)

# 4. Aspects ----------------------------------------------------------------- #
st.header("4. Which aspects of Ethio Telecom does each cluster talk about?")
asp = common.table("aspects_by_cluster")
no_aspect = asp[asp["aspect"].str.startswith("(")]
asp = asp[~asp["aspect"].str.startswith("(")].copy()
st.markdown(
    f"Each comment is searched for the keywords of {len(asp)} aspect groups. A comment can mention several "
    "aspects, so the shares do not add up to 100%. Each bar is the share of the cluster's comments that "
    "mention the aspect. This is a rough keyword count, not a classifier. The black "
    "tick shows the share among **all** comments, for comparison."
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
        x=alt.X("percent:Q", title="Comments mentioning the aspect (%)"),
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
common.show_chart((asp_bars + asp_all).properties(height=bar_height(len(aspect_order) * len(CLUSTERS), per_row=16)))
if not no_aspect.empty:
    st.caption(f"{no_aspect['all_percent'].iloc[0]:.1f}% of all comments contain none of the aspect keywords.")


def _aspect_extreme(sent: str) -> str:
    c = next(k for k in CLUSTERS if NAMES[k] == sent)
    col = f"cluster_{c}_{sent}_percent"
    lift = asp[col] - asp["all_percent"]
    r = asp.loc[lift.idxmax()]
    return (f"the **{sent}** cluster mentions **{r['aspect']}** most above average "
            f"({r[col]:.1f}% versus {r['all_percent']:.1f}% of all comments)")


st.markdown("Compared with all comments, " + "; ".join(_aspect_extreme(s) for s in common.SENTIMENT_ORDER
                                                     if s in NAMES.values()) + ".")

# 5. Sentiment by group ------------------------------------------------------- #
st.header("5. Where do the positive and negative comments come from?")
st.markdown(
    f"These charts use the {MAIN_LABEL} cluster name of every clustered comment (not the hand labels). "
    "Because many complaints sit in the neutral cluster, the negative shares are too low and the neutral "
    "shares too high. **Compare the groups with each other** rather than reading the exact percentages."
)
t_src, t_topic, t_month, t_lang = st.tabs(["Source type", "Video topic", "Month", "Language"])
with t_src:
    src_t = common.table("sentiment_by_source_type").copy()
    common.show_chart(stacked_sentiment_chart(src_t, "source_type", "Source type"))
    st.caption("**official** = the institute's own channels; **media** = known Ethiopian media houses; "
               "**other** = channels found by YouTube search. Tap or hover a bar to see the number of comments.")
    st.caption("Comments under the institute's own videos are the most positive; media videos attract the "
               "highest negative share. The breakdown by single channel is in the report (Table 25) and is not "
               "shown here.")
with t_topic:
    top_t = common.table("sentiment_by_topic").sort_values("comments", ascending=False)
    common.show_chart(stacked_sentiment_chart(top_t, "topic", "Video topic"))
    st.caption("The topic comes from the video title (or the YouTube category if no keyword matches). "
               "Topics with only a few comments are too small for conclusions.")
with t_month:
    min_month = int(SETTINGS["min_comments_per_month"])
    mon = common.table("sentiment_by_month")
    mon_kept = mon[mon["comments"] >= min_month].sort_values("month")
    common.show_chart(stacked_sentiment_chart(mon_kept, "month", "Month", sort=None))
    st.caption(
        f"Only months with at least {min_month} comments are shown ({len(mon_kept)} of {len(mon)} months). "
        "A few videos dominate each month, so a change over time may reflect which videos were collected "
        "(for example a prize draw or a price change) rather than a general change of opinion."
    )
with t_lang:
    lang = common.table("sentiment_by_language").copy()
    lang["language"] = lang["language"].map(lambda l: common.LANGUAGE_LABELS.get(l, l))
    common.show_chart(stacked_sentiment_chart(lang, "language", "Language"))
    common.explain("embedding")
    st.caption("Language was removed from the embeddings by centring, so this difference comes from the "
               "sentiment indicators. It may be a real difference between the writers, or the word list may "
               "cover the two languages differently; the data cannot tell these apart.")
    common.explain("centring")

# 6. Association tests -------------------------------------------------------- #
st.header("6. Are these differences real?")
st.markdown(
    "A **chi-square test** checks whether the sentiment shares differ between the groups more than chance "
    "would allow; a small **p-value** (below 0.05) means the difference is unlikely to be chance. With "
    "thousands of comments almost any difference is 'significant', so we also report **Cramér's V**, which "
    "says how *strong* the link is."
)
common.explain("cramers_v")
assoc = common.table("association_tests").copy()
var_names = {"source": "Source channel (small channels pooled)", "source_type": "Source type",
             "topic": "Video topic", "month": "Month of the comment", "language": "Language"}
assoc_show = pd.DataFrame({
    "Compared with": assoc["by"].map(lambda b: var_names.get(b, b)),
    "Chi-square": assoc["chi2"],
    "Degrees of freedom": assoc["dof"].astype(int),
    "p-value": assoc["p_value"].map(p_value_text),
    "Cramér's V": assoc["cramers_v"],
})
st.dataframe(assoc_show, hide_index=True, width="stretch", column_config={
    "Chi-square": st.column_config.NumberColumn(format="%.1f"),
    "Degrees of freedom": st.column_config.NumberColumn(
        help="Number of independent comparisons in the test (more groups = more degrees of freedom)."),
    "Cramér's V": st.column_config.ProgressColumn(format="%.4f", min_value=0.0, max_value=1.0,
                                                  help=common.GLOSSARY["cramers_v"]),
})
v_min, v_max = float(assoc["cramers_v"].min()), float(assoc["cramers_v"].max())
all_sig = bool((assoc["p_value"] < 0.05).all())
strongest = var_names.get(assoc.loc[assoc["cramers_v"].idxmax(), "by"], "")
n_tests = len(assoc)
plain = (f"**In plain words:** all {n_tests} differences are real (p-values far below 0.05), " if all_sig
         else "**In plain words:** not every difference passes the test; ")
plain += f"but they are weak to moderate (Cramér's V between {v_min:.2f} and {v_max:.2f})."
if strongest.startswith("Month"):
    plain += (" The strongest link is with the month, but this must be read with care because many months "
              "have only a few comments and a few videos dominate each month.")
elif strongest:
    plain += f" The strongest link is with the {strongest.lower()}."
st.markdown(plain)

# 7. Optional: cohesion and centre distances ---------------------------------- #
st.header("7. How tight and how far apart are the clusters?")
coh = common.table("cluster_cohesion").copy()
coh["Cluster"] = coh["cluster"].map(lambda c: cluster_label(int(c)))
coh["order"] = coh["cluster"].map(lambda c: SENT_RANK.get(NAMES.get(int(c), ""), 99))
coh = coh.sort_values("order")
st.dataframe(
    coh[["Cluster", "mean_distance_to_own_centre", "mean_silhouette", "share_negative_silhouette"]].rename(columns={
        "mean_distance_to_own_centre": "Average distance to own centre",
        "mean_silhouette": "Average silhouette",
        "share_negative_silhouette": "Share with negative silhouette"}),
    hide_index=True, width="stretch",
    column_config={
        "Average distance to own centre": st.column_config.NumberColumn(
            format="%.4f", help="Smaller = the comments of the cluster lie closer together."),
        "Average silhouette": st.column_config.NumberColumn(format="%.4f", help=common.GLOSSARY["silhouette"]),
        "Share with negative silhouette": st.column_config.NumberColumn(
            format="percent", help="Comments that are closer to another cluster than to their own."),
    },
)
common.explain("silhouette")

dist = common.table("centre_distances").set_index("index")
pairs = []
for i, a in enumerate(CLUSTERS):
    for b in CLUSTERS[i + 1:]:
        pairs.append((float(dist.loc[f"cluster_{a}", f"cluster_{b}"]), a, b))
pairs.sort()
(d_lo, a_lo, b_lo), (d_hi, a_hi, b_hi) = pairs[0], pairs[-1]
overall_sil = common.metric_row(MAIN)["silhouette"]
st.markdown(
    f"- Closest centres: **{NAMES[a_lo]}** and **{NAMES[b_lo]}** (distance {common.fmt_num(d_lo)}); "
    f"farthest apart: **{NAMES[a_hi]}** and **{NAMES[b_hi]}** ({common.fmt_num(d_hi)}). This order makes "
    "sense for sentiment.\n"
    f"- The overall silhouette of {MAIN_LABEL} is {common.fmt_num(overall_sil)}: the clusters overlap and are "
    "not well-separated 'clouds', but by this geometric measure almost no comment is closer to another "
    "cluster than to its own. This says nothing about whether the sentiment is right: the hand labels show "
    "many complaints in the neutral cluster (see Results)."
)
with st.expander("Distance between the cluster centres"):
    dist_show = dist.loc[[f"cluster_{c}" for c in CLUSTERS], [f"cluster_{c}" for c in CLUSTERS]]
    dist_show.index = CLUSTER_LABELS
    dist_show.columns = CLUSTER_LABELS
    st.dataframe(dist_show, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f")
                                                            for c in CLUSTER_LABELS})
    st.caption(f"Euclidean distance between the cluster centres in the {int(SETTINGS['pca_components']) + 2}-number feature space "
               "(larger = more different).")

common.page_footer()
