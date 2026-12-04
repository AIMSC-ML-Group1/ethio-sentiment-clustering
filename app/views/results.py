"""Results page: how good are the clusters, and how do the three algorithms compare?

Every number on this page is read at runtime from app/data (metrics.csv,
timing.csv, algorithm_agreement.csv, confusion_<alg>.csv, ablation.csv,
scalability.csv, annotation_summary.csv) through the helpers in common.py.
Numbers inside sentences are computed from those tables, never typed in.
"""
from __future__ import annotations

import math

import altair as alt
import pandas as pd
import streamlit as st

import common

ALG_SORT = list(common.ALGORITHM_COLORS)  # display labels in the standard order
MAIN_ALG = str(common.settings().get("main_algorithm", "kmeans"))
K = int(common.settings().get("n_clusters", 3))

# Plain-word names for the five ablation variants (names only, no numbers).
VARIANTS = {
    "tfidf_nostem": ("Word pieces (TF-IDF), no stemming",
                     "letter sequences of 2 to 4 letters weighted by TF-IDF, compressed to 100 numbers "
                     "per comment with truncated SVD."),
    "tfidf": ("Word pieces (TF-IDF), with stemming",
              "the same, but words are first cut to their stem (Amharic prefixes and suffixes such as የ- "
              "and በ-; English plurals, -ed and -ing)."),
    "emb_raw": ("Meaning vectors, raw",
                "multilingual-e5-base sentence embeddings reduced with PCA, nothing else."),
    "emb_centered": ("Meaning vectors, centred",
                     "the same embeddings after subtracting the average of each language and each video."),
    "emb_centered_sent": ("Centred + sentiment indicators (main)",
                          "the centred embeddings plus the positive and negative indicator counts. "
                          "This is the representation behind every other result in the app."),
}
MAIN_VARIANT = "emb_centered_sent"
# Short names for chart axes (phone width); the full names stay in the tooltip.
VARIANT_SHORT = {
    "tfidf_nostem": "TF-IDF",
    "tfidf": "TF-IDF + stemming",
    "emb_raw": "Embeddings, raw",
    "emb_centered": "Centred",
    "emb_centered_sent": "Centred + indicators (main)",
}
ALG_SHORT = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "agglomerative": "Agglom."}

# Non-sentiment colours (sentiment colours are reserved for sentiments).
OTHER_GRAY = "#B8C4C4"
LIGHT_ACCENT = "#9CC9C0"
SKIP_COLOR = "#E3E8E8"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _sentiment_plus_skip_color(field: str) -> alt.Color:
    """common.sentiment_color extended with a light 'skip' category (labels that were not usable)."""
    scale = common.sentiment_color(field, title="Team label", legend=False).to_dict()["scale"]
    domain = list(scale["domain"]) + ["skip"]
    colours = list(scale["range"]) + [SKIP_COLOR]
    return alt.Color(f"{field}:N", legend=None, sort=domain, scale=alt.Scale(domain=domain, range=colours))


def _with_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["algorithm_label"] = df["algorithm"].map(common.ALGORITHM_LABELS)
    return df


def _alg_label(alg: str) -> str:
    return common.ALGORITHM_LABELS[alg]


def _metric_bar(df: pd.DataFrame, field: str, title: str, fmt: str, better: str) -> alt.LayerChart:
    """Horizontal bars, one per algorithm, with the value written at the end of the bar."""
    base = alt.Chart(df, title=f"{title} ({better} is better)").encode(
        y=alt.Y("algorithm_label:N", title=None, sort=ALG_SORT),
        x=alt.X(f"{field}:Q", title=title, scale=common.room_scale(df[field].max())),
        tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
                 alt.Tooltip(f"{field}:Q", title=title, format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(color=common.algorithm_color(legend=False))
    labels = base.mark_text(align="left", dx=4, fontSize=13).encode(text=alt.Text(f"{field}:Q", format=fmt))
    return (bars + labels).properties(height=common.rows_height(len(df)))


def _best(df: pd.DataFrame, field: str, higher: bool) -> str:
    row = df.loc[df[field].idxmax() if higher else df[field].idxmin()]
    return _alg_label(str(row["algorithm"]))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
metrics = _with_labels(common.table("metrics"))
metrics = metrics.set_index("algorithm").loc[common.ALGORITHM_ORDER].reset_index()
main = common.metric_row(MAIN_ALG)
main_label = _alg_label(MAIN_ALG)
n_total = common.n_clustered(MAIN_ALG)

ann = common.table("annotation_summary")
n_sample = int(ann["comments"].sum())
n_skip = int(ann.loc[ann["label"] == "skip", "comments"].sum())
n_lab = int(main["n_labelled"])
n_about = int(main["n_labelled_about"])
baseline = float(metrics["majority_baseline_accuracy"].iloc[0])
main_acc = float(main["accuracy_indicator_mapping"])
gap_pts = 100 * (main_acc - baseline)

agree = common.table("algorithm_agreement")
agree_long = agree.melt(id_vars="algorithm", var_name="other", value_name="ari")
agree_long["a"] = agree_long["algorithm"].map(common.ALGORITHM_LABELS)
agree_long["b"] = agree_long["other"].map(common.ALGORITHM_LABELS)
pairs = agree_long[agree_long["algorithm"] < agree_long["other"]].sort_values("ari", ascending=False)
top_pair, low_pair = pairs.iloc[0], pairs.iloc[-1]

# --------------------------------------------------------------------------- #
# Hero + headline numbers
# --------------------------------------------------------------------------- #
common.hero(
    "Results",
    f"How well the three algorithms grouped {common.fmt_int(n_total)} comments into k = {K} clusters, "
    "and how far those groups match sentiment.",
    eyebrow="Evaluation",
)

common.kpi_cards([
    (f"Silhouette ({main_label})", common.fmt_num(main["silhouette"], 3), "higher = better separated",
     common.GLOSSARY["silhouette"]),
    ("ARI with team labels", common.fmt_num(main["ari"], 3), "0 = chance, 1 = identical", common.GLOSSARY["ari"]),
    ("NMI with team labels", common.fmt_num(main["nmi"], 3), "0 = nothing shared, 1 = identical",
     common.GLOSSARY["nmi"]),
    ("Accuracy", common.fmt_pct(main_acc), f"baseline {common.fmt_pct(baseline)} ({gap_pts:+.1f} points)",
     common.GLOSSARY["accuracy"]),
    ("Algorithms agree", common.fmt_num(top_pair["ari"], 3), f"ARI, {top_pair['a']} vs {top_pair['b']}",
     common.GLOSSARY["ari"]),
])
common.callout(
    "All three algorithms used the same feature matrix (one row of numbers per comment); only the algorithm "
    "changes. The groups are found reliably, but they match sentiment **only a little better than chance**.",
    kind="info", title="In short",
)

VIEWS = ["Separation", "Team labels", "Confusion", "Algorithms", "Ablation", "Time & scale"]
view = common.view_switch(VIEWS, key="results_view", label="Part of the results")

# --------------------------------------------------------------------------- #
# 1. Internal measures
# --------------------------------------------------------------------------- #
if view == "Separation":
    common.section("Are the clusters well separated?",
                   "Internal measures use only the feature matrix and the clusters, no labels.")
    common.show_chart(_metric_bar(metrics, "silhouette", "Silhouette", ".4f", "higher"))
    common.show_chart(_metric_bar(metrics, "davies_bouldin", "Davies-Bouldin index", ".4f", "lower"))
    common.show_chart(_metric_bar(metrics, "calinski_harabasz", "Calinski-Harabasz index", ".1f", "higher"))

    best_sil = _best(metrics, "silhouette", True)
    best_db = _best(metrics, "davies_bouldin", False)
    best_ch = _best(metrics, "calinski_harabasz", True)
    sil_lo, sil_hi = metrics["silhouette"].min(), metrics["silhouette"].max()
    best_text = (f"**{best_sil}** is best on all three measures, but only just."
                 if best_sil == best_db == best_ch else
                 f"Best silhouette: **{best_sil}**; best Davies-Bouldin: **{best_db}**; "
                 f"best Calinski-Harabasz: **{best_ch}**.")
    common.info_cards([
        ("Practically a tie",
         f"{best_text} The three algorithms are equally well separated.",
         [("Silhouette range", f"{common.fmt_num(sil_lo, 3)} to {common.fmt_num(sil_hi, 3)}")]),
        ("One continuous cloud",
         "The silhouette is low: the groups are regions of one cloud of comments, with many comments near a "
         "border. This is common for short social-media texts.",
         [("Best silhouette", common.fmt_num(sil_hi, 3))]),
    ])
    with st.expander("Show the table"):
        st.dataframe(
            metrics[["algorithm_label", "silhouette", "davies_bouldin", "calinski_harabasz"]],
            hide_index=True, width="stretch",
            column_config={
                "algorithm_label": "Algorithm",
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f",
                                                            help=common.GLOSSARY["silhouette"]),
                "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f",
                                                                help=common.GLOSSARY["davies_bouldin"]),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%.1f",
                                                                   help=common.GLOSSARY["calinski_harabasz"]),
            },
        )

# --------------------------------------------------------------------------- #
# 2. Agreement with the team's labels
# --------------------------------------------------------------------------- #
if view == "Team labels":
    common.section(
        "Do the clusters match the team's labels?",
        f"Before clustering we drew {common.fmt_int(n_sample)} comments and labelled them positive, neutral or "
        f"negative ({common.fmt_int(n_sample // 3)} per team member). The labels are a reference, not a perfect truth.",
    )
    common.kpi_cards([
        ("Labelled sample", common.fmt_int(n_sample), "drawn before clustering"),
        ("Marked 'skip'", common.fmt_int(n_skip), "not usable"),
        ("Used for scoring", common.fmt_int(n_lab), "positive, neutral or negative"),
        ("About the institute", common.fmt_int(n_about), "subset that is truly on topic"),
    ])
    lab_base = alt.Chart(ann, title="The labelled sample").encode(
        y=alt.Y("label:N", title=None, sort=common.SENTIMENT_ORDER + ["skip"]),
        x=alt.X("comments:Q", title="Number of comments", scale=common.room_scale(ann["comments"].max())),
        tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("comments:Q", title="Comments"),
                 alt.Tooltip("percent:Q", title="Percent", format=".1f")],
    )
    lab_chart = (lab_base.mark_bar(cornerRadiusEnd=3).encode(color=_sentiment_plus_skip_color("label"))
                 + lab_base.mark_text(align="left", dx=4, fontSize=13).encode(text="comments:Q"))
    common.show_chart(lab_chart.properties(height=common.rows_height(len(ann), per_row=40)))

    common.section("ARI and NMI",
                   "Both ignore cluster names. Each is computed on all labelled comments and on the "
                   "'about the institute only' subset.")
    subset_all = f"All labelled (n = {n_lab})"
    subset_about = f"About the institute (n = {n_about})"
    ext = pd.concat([
        pd.DataFrame({"algorithm_label": metrics["algorithm_label"], "subset": subset_all,
                      "ARI": metrics["ari"], "NMI": metrics["nmi"]}),
        pd.DataFrame({"algorithm_label": metrics["algorithm_label"], "subset": subset_about,
                      "ARI": metrics["ari_about"], "NMI": metrics["nmi_about"]}),
    ])
    subset_color = alt.Color("subset:N", title="Comments used", sort=[subset_all, subset_about],
                             scale=alt.Scale(domain=[subset_all, subset_about], range=[common.TEAL, LIGHT_ACCENT]),
                             legend=alt.Legend(direction="vertical"))

    def _ext_chart(measure: str) -> alt.LayerChart:
        base = alt.Chart(ext, title=f"{measure} with the team labels (0 = chance, 1 = perfect)").encode(
            y=alt.Y("algorithm_label:N", title=None, sort=ALG_SORT),
            yOffset=alt.YOffset("subset:N", sort=[subset_all, subset_about]),
            x=alt.X(f"{measure}:Q", title=measure, scale=common.room_scale(ext[measure].max(), 1.35)),
            tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
                     alt.Tooltip("subset:N", title="Comments used"),
                     alt.Tooltip(f"{measure}:Q", format=".4f")],
        )
        bars = base.mark_bar(cornerRadiusEnd=3).encode(color=subset_color)
        text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{measure}:Q", format=".4f"))
        return (bars + text).properties(height=common.rows_height(len(ALG_SORT), per_row=64))

    common.show_chart(_ext_chart("ARI"))
    common.show_chart(_ext_chart("NMI"))

    lo_ari, hi_ari = metrics["ari"].min(), metrics["ari"].max()
    lo_nmi, hi_nmi = metrics["nmi"].min(), metrics["nmi"].max()
    tie_text = ""
    for labels in metrics.groupby(["ari", "nmi"])["algorithm_label"].apply(list):
        if len(labels) > 1:
            tie_text = f" {' and '.join(labels)} have exactly the same values."
    worst = metrics.loc[metrics["ari"].idxmin(), "algorithm_label"]
    common.callout(
        f"ARI {common.fmt_num(lo_ari, 2)} to {common.fmt_num(hi_ari, 2)} and NMI "
        f"{common.fmt_num(lo_nmi, 2)} to {common.fmt_num(hi_nmi, 2)}: the clusters agree with the labels only "
        f"a little better than chance.{tie_text} {worst} is slightly lower, a difference of a few comments "
        "(no significance test was run). On the 'about the institute' subset the picture is the same.",
        kind="warn", title="Weak agreement",
    )

    common.section("Accuracy against a simple baseline",
                   "Each cluster is named by its sentiment indicators, chosen before the labels were used, "
                   "so this is a fair test.")
    majority = ann[ann["label"] != "skip"].sort_values("comments", ascending=False).iloc[0]
    acc_df = metrics[["algorithm_label", "accuracy_indicator_mapping", "macro_f1_indicator_mapping",
                      "accuracy_best_mapping"]].copy()
    acc_base = alt.Chart(acc_df, title="Accuracy against always guessing the most common label").encode(
        y=alt.Y("algorithm_label:N", title=None, sort=ALG_SORT),
        x=alt.X("accuracy_indicator_mapping:Q", title="Accuracy", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
                 alt.Tooltip("accuracy_indicator_mapping:Q", title="Accuracy", format=".1%"),
                 alt.Tooltip("macro_f1_indicator_mapping:Q", title="Macro F1", format=".4f")],
    )
    acc_bars = acc_base.mark_bar(cornerRadiusEnd=3).encode(color=common.algorithm_color(legend=False))
    acc_text = acc_base.mark_text(align="left", dx=4, fontSize=13).encode(
        text=alt.Text("accuracy_indicator_mapping:Q", format=".1%"))
    rule_df = pd.DataFrame({"baseline": [baseline], "label": [f"Baseline {common.fmt_pct(baseline)}"]})
    rule = alt.Chart(rule_df).mark_rule(color=common.TEXT, strokeDash=[6, 4], size=2).encode(
        x="baseline:Q", tooltip=[alt.Tooltip("label:N", title="Majority baseline")])
    rule_text = alt.Chart(rule_df).mark_text(align="right", dx=-4, dy=-8, fontSize=12, baseline="bottom",
                                             color=common.TEXT).encode(x="baseline:Q", y=alt.value(0), text="label:N")
    common.show_chart((acc_bars + acc_text + rule + rule_text).properties(height=common.rows_height(len(acc_df))))

    same_as_best = bool((metrics["accuracy_indicator_mapping"] == metrics["accuracy_best_mapping"]).all())
    acc_cards = [
        ("Small gain over the baseline",
         f"The baseline always guesses **{majority['label']}**. {main_label} beats it by only "
         f"{gap_pts:.1f} percentage points; with {n_lab} comments this gain is small and uncertain.",
         [("Accuracy", common.fmt_pct(main_acc)), ("Baseline", common.fmt_pct(baseline))]),
        ("Macro F1 is the fairer summary",
         "The classes are unbalanced (few positive comments), so the score averaged over the three "
         "sentiments says more than accuracy.",
         [("Macro F1", common.fmt_num(main["macro_f1_indicator_mapping"]))]),
    ]
    if same_as_best:
        acc_cards.append((
            "The naming is not the problem",
            "Naming the clusters by their indicators gives the same accuracy as the best possible naming found "
            "with the labels. The weakness is in the clusters themselves.", None))
    common.info_cards(acc_cards)

    with st.expander("Show the table"):
        st.dataframe(
            acc_df.assign(baseline=baseline), hide_index=True, width="stretch",
            column_config={
                "algorithm_label": "Algorithm",
                "accuracy_indicator_mapping": st.column_config.NumberColumn("Accuracy", format="percent",
                                                                            help=common.GLOSSARY["accuracy"]),
                "macro_f1_indicator_mapping": st.column_config.NumberColumn("Macro F1", format="%.4f",
                                                                            help=common.GLOSSARY["macro_f1"]),
                "accuracy_best_mapping": st.column_config.NumberColumn(
                    "Accuracy, best naming", format="percent",
                    help="Upper bound: the cluster naming that gives the highest accuracy, found using the labels."),
                "baseline": st.column_config.NumberColumn("Majority baseline", format="percent",
                                                          help=common.GLOSSARY["baseline"]),
            },
        )

# --------------------------------------------------------------------------- #
# 3. Confusion tables
# --------------------------------------------------------------------------- #
if view == "Confusion":
    common.section("Where do the labelled comments end up?",
                   "Each row is a cluster (named by its indicators), each column a team label. "
                   "Hover a cell for shares.")
    alg = st.selectbox("Algorithm", common.ALGORITHM_ORDER, format_func=_alg_label,
                       index=common.ALGORITHM_ORDER.index(MAIN_ALG), key="results_confusion_alg")
    names = common.cluster_sentiment(alg)
    conf = common.table(f"confusion_{alg}")
    conf_long = conf.melt(id_vars="cluster", var_name="label", value_name="comments")
    conf_long["cluster"] = conf_long["cluster"].astype(int)
    conf_long["cluster_name"] = conf_long["cluster"].map(lambda c: f"Cluster {c} ({names.get(c, '?')})")
    conf_long["share_of_cluster"] = conf_long["comments"] / conf_long.groupby("cluster")["comments"].transform("sum")
    conf_long["share_of_label"] = conf_long["comments"] / conf_long.groupby("label")["comments"].transform("sum")
    row_order = [f"Cluster {c} ({s})" for s in common.SENTIMENT_ORDER for c, n in names.items() if n == s]
    vmax = float(conf_long["comments"].max())

    heat_base = alt.Chart(conf_long, title=f"{_alg_label(alg)}: clusters against team labels "
                                           f"({int(conf_long['comments'].sum())} comments)").encode(
        x=alt.X("label:N", title="Team label", sort=common.SENTIMENT_ORDER,
                axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("cluster_name:N", title=None, sort=row_order),
        tooltip=[alt.Tooltip("cluster_name:N", title="Cluster"), alt.Tooltip("label:N", title="Team label"),
                 alt.Tooltip("comments:Q", title="Comments"),
                 alt.Tooltip("share_of_cluster:Q", title="Share of the cluster", format=".1%"),
                 alt.Tooltip("share_of_label:Q", title="Share of this label", format=".1%")],
    )
    heat = heat_base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("comments:Q", title="Comments", scale=alt.Scale(scheme="tealblues"), legend=None))
    heat_text = heat_base.mark_text(fontSize=16, fontWeight=600).encode(
        text="comments:Q",
        color=alt.condition(alt.datum.comments > vmax / 2, alt.value("white"), alt.value(common.TEXT)))
    common.show_chart((heat + heat_text).properties(height=230))

    def _cell(cluster_sent: str, label: str) -> int:
        c = [c for c, s in names.items() if s == cluster_sent][0]
        return int(conf.loc[conf["cluster"].astype(int) == c, label].iloc[0])

    def _row_total(cluster_sent: str) -> int:
        return sum(_cell(cluster_sent, lab) for lab in common.SENTIMENT_ORDER)

    neg_in_neg, neg_rows = _cell("negative", "negative"), _row_total("negative")
    pos_in_neg = _cell("negative", "positive")
    neg_total = int(conf["negative"].sum())
    neg_in_neu = _cell("neutral", "negative")
    pos_in_pos, pos_rows, pos_total = _cell("positive", "positive"), _row_total("positive"), int(conf["positive"].sum())
    common.info_cards([
        ("The negative cluster is small but precise",
         f"{neg_in_neg} of its {neg_rows} labelled comments are negative"
         + (", and none is positive." if pos_in_neg == 0 else f", and {pos_in_neg} are positive."),
         [("Precision", common.fmt_pct(neg_in_neg / neg_rows))]),
        ("Most negative comments are missed",
         f"Only {neg_in_neg} of {neg_total} negative comments are there; {neg_in_neu} fall into the neutral "
         "cluster. Many complaints (a missing network, a failed transfer) use no word from the indicator list.",
         [("Found", common.fmt_pct(neg_in_neg / neg_total)), ("In neutral", common.fmt_pct(neg_in_neu / neg_total))]),
        ("The positive cluster is mixed",
         f"Only {pos_in_pos} of its {pos_rows} labelled comments are positive, though it holds {pos_in_pos} of "
         f"the {pos_total} positive comments. A polite word such as 'thank you' often comes with a complaint.",
         [("Precision", common.fmt_pct(pos_in_pos / pos_rows))]),
    ])

# --------------------------------------------------------------------------- #
# 4. Agreement between algorithms
# --------------------------------------------------------------------------- #
if view == "Algorithms":
    common.section("Do the three algorithms find the same groups?",
                   "ARI between two algorithms' clusterings (1 = exactly the same groups).")
    agree_long["a_short"] = agree_long["algorithm"].map(ALG_SHORT)
    agree_long["b_short"] = agree_long["other"].map(ALG_SHORT)
    alg_short_sort = [ALG_SHORT[a] for a in common.ALGORITHM_ORDER]
    ag_base = alt.Chart(agree_long, title="Agreement between algorithms (ARI)").encode(
        x=alt.X("b_short:N", title=None, sort=alg_short_sort,
                axis=alt.Axis(orient="top", labelAngle=0, labelLimit=90)),
        y=alt.Y("a_short:N", title=None, sort=alg_short_sort, axis=alt.Axis(labelLimit=90)),
        tooltip=[alt.Tooltip("a:N", title="Algorithm"), alt.Tooltip("b:N", title="Compared with"),
                 alt.Tooltip("ari:Q", title="ARI", format=".4f")],
    )
    ag_heat = ag_base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("ari:Q", title="ARI", scale=alt.Scale(scheme="tealblues", domain=[0, 1]), legend=None))
    ag_text = ag_base.mark_text(fontSize=15, fontWeight=600).encode(
        text=alt.Text("ari:Q", format=".4f"),
        color=alt.condition(alt.datum.ari > 0.5, alt.value("white"), alt.value(common.TEXT)))
    common.show_chart((ag_heat + ag_text).properties(height=210))
    st.caption("Agglom. = Agglomerative (Ward).")

    common.kpi_cards([
        ("Most similar pair", common.fmt_num(top_pair["ari"], 3), f"{top_pair['a']} vs {top_pair['b']}"),
        ("Least similar pair", common.fmt_num(low_pair["ari"], 3), f"{low_pair['a']} vs {low_pair['b']}"),
    ])
    common.callout(
        "The two sentiment-indicator features create a strong structure, and all three algorithms find it. "
        "**The representation matters much more than the algorithm** (see the Ablation tab).",
        kind="info", title="Why they agree",
    )

# --------------------------------------------------------------------------- #
# 5. Ablation
# --------------------------------------------------------------------------- #
if view == "Ablation":
    common.section("Ablation study: which representation works?",
                   f"K-Means (k = {K}) on five ways of turning a comment into numbers. The main one was "
                   "fixed before the labels existed.")
    abl = common.table("ablation")
    abl["name"] = abl["variant"].map(lambda v: VARIANTS.get(v, (v, ""))[0])
    abl["short"] = abl["variant"].map(lambda v: VARIANT_SHORT.get(v, v))
    abl["is_main"] = abl["variant"].eq(MAIN_VARIANT).map({True: "Main representation", False: "Other variants"})
    var_order = [VARIANT_SHORT[v] for v in VARIANTS if v in set(abl["variant"])]

    with st.expander("The five representations", icon=":material/layers:"):
        lines = []
        for v, (name, desc) in VARIANTS.items():
            if v in set(abl["variant"]):
                nf = int(abl.loc[abl["variant"] == v, "n_features"].iloc[0])
                lines.append(f"- **{name}** ({nf} features): {desc}")
        st.markdown("\n".join(lines))

    main_color = alt.Color("is_main:N", title=None, sort=["Main representation", "Other variants"],
                           scale=alt.Scale(domain=["Main representation", "Other variants"],
                                           range=[common.TEAL, OTHER_GRAY]),
                           legend=alt.Legend(direction="vertical"))

    def _abl_chart(field: str, title: str, axis_title: str) -> alt.LayerChart:
        base = alt.Chart(abl, title=title).encode(
            y=alt.Y("short:N", title=None, sort=var_order, axis=alt.Axis(labelLimit=200)),
            x=alt.X(f"{field}:Q", title=axis_title, scale=common.room_scale(abl[field].max(), 1.35)),
            tooltip=[alt.Tooltip("name:N", title="Representation"), alt.Tooltip(f"{field}:Q", format=".4f")],
        )
        bars = base.mark_bar(cornerRadiusEnd=3).encode(color=main_color)
        text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{field}:Q", format=".4f"))
        return (bars + text).properties(height=common.rows_height(len(abl), per_row=40))

    common.show_chart(_abl_chart("silhouette", "Separation: silhouette (higher = better)", "Silhouette"))
    common.show_chart(_abl_chart("nmi_with_language", "Do clusters just follow the language? (lower = better)",
                                 "NMI with language"))

    abl_manual = abl.melt(id_vars=["name", "short", "is_main"], value_vars=["ari_manual", "nmi_manual"],
                          var_name="measure", value_name="value")
    abl_manual["measure"] = abl_manual["measure"].map({"ari_manual": "ARI", "nmi_manual": "NMI"})
    m_base = alt.Chart(abl_manual, title="Agreement with the team labels").encode(
        y=alt.Y("short:N", title=None, sort=var_order, axis=alt.Axis(labelLimit=200)),
        yOffset=alt.YOffset("measure:N", sort=["ARI", "NMI"]),
        x=alt.X("value:Q", title="Score (0 = chance, 1 = perfect)",
                scale=common.room_scale(abl_manual["value"].max(), 1.35)),
        tooltip=[alt.Tooltip("name:N", title="Representation"), alt.Tooltip("measure:N", title="Measure"),
                 alt.Tooltip("value:Q", title="Score", format=".4f")],
    )
    m_bars = m_base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color("measure:N", title="Measure", sort=["ARI", "NMI"],
                        scale=alt.Scale(domain=["ARI", "NMI"], range=[common.TEAL, "#E89B2D"]),
                        legend=alt.Legend(title="Measure", orient="top", direction="horizontal")))
    m_text = m_base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("value:Q", format=".4f"))
    common.show_chart((m_bars + m_text).properties(height=common.rows_height(len(abl), per_row=56)))

    def _a(v: str, col: str) -> float:
        return float(abl.loc[abl["variant"] == v, col].iloc[0])

    lang_before = [_a(v, "nmi_with_language") for v in ("tfidf_nostem", "tfidf", "emb_raw")]
    common.info_cards([
        ("Without centring, clusters follow the language",
         f"TF-IDF and raw embeddings split Amharic from English (NMI with language "
         f"{min(lang_before):.2f} to {max(lang_before):.2f}), not positive from negative.",
         [("Raw", common.fmt_num(_a("emb_raw", "nmi_with_language"), 3)),
          ("Centred", common.fmt_num(_a("emb_centered", "nmi_with_language"), 3)),
          ("Main", common.fmt_num(_a(MAIN_VARIANT, "nmi_with_language"), 3))]),
        ("The indicators create the structure",
         "Two indicator features lift the silhouette sharply. The clusters then become 'has a positive "
         "indicator', 'has a negative indicator' and 'has none'.",
         [("Centred", common.fmt_num(_a("emb_centered", "silhouette"), 3)),
          ("+ indicators", common.fmt_num(_a(MAIN_VARIANT, "silhouette"), 3))]),
        ("Stemming helps only a little",
         "Both TF-IDF variants are weak on agreement with the team labels.",
         [("ARI without", common.fmt_num(_a("tfidf_nostem", "ari_manual"), 3)),
          ("with", common.fmt_num(_a("tfidf", "ari_manual"), 3))]),
        ("We did not switch variants",
         f"Centred embeddings alone have a slightly higher ARI but a lower NMI and silhouette. Choosing by ARI "
         f"would mean tuning on the labels, and with {n_lab} labels such small gaps are not reliable.",
         [("ARI centred", common.fmt_num(_a("emb_centered", "ari_manual"), 3)),
          ("main", common.fmt_num(_a(MAIN_VARIANT, "ari_manual"), 3))]),
    ])
    with st.expander("Show the full ablation table"):
        st.dataframe(
            abl[["name", "n_features", "silhouette", "davies_bouldin", "calinski_harabasz", "nmi_with_language",
                 "nmi_with_video", "ari_manual", "nmi_manual"]],
            hide_index=True, width="stretch",
            column_config={
                "name": "Representation", "n_features": "Features",
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%.1f"),
                "nmi_with_language": st.column_config.NumberColumn("NMI with language", format="%.4f"),
                "nmi_with_video": st.column_config.NumberColumn(
                    "NMI with video", format="%.4f", help="Like NMI with language, but for the source video."),
                "ari_manual": st.column_config.NumberColumn("ARI with labels", format="%.4f"),
                "nmi_manual": st.column_config.NumberColumn("NMI with labels", format="%.4f"),
            },
        )

# --------------------------------------------------------------------------- #
# 6. Running time and scalability
# --------------------------------------------------------------------------- #
if view == "Time & scale":
    timing = _with_labels(common.table("timing"))
    scal = _with_labels(common.table("scalability"))
    sizes = sorted(scal["n_comments"].unique())
    n_max, n_prev = int(sizes[-1]), int(sizes[-2])

    def _secs(a: str, n: int) -> float:
        return float(scal.loc[(scal["algorithm"] == a) & (scal["n_comments"] == n), "seconds"].iloc[0])

    km_main = float(timing.loc[timing["algorithm"] == "kmeans", "seconds"].iloc[0])
    km_scal = _secs("kmeans", n_max)
    t_max = float(timing["seconds"].max())

    common.section("Running time",
                   "Wall clock, one run each, on a laptop without a GPU.")
    common.show_chart(_metric_bar(timing, "seconds", "Seconds for the main run", ".2f", "lower"))
    common.callout(
        f"Every algorithm finishes in about {t_max:.0f} second{'s' if round(t_max) != 1 else ''} or less. "
        f"K-Means looks slowest here ({km_main:.2f} s), but on the same {common.fmt_int(n_max)} comments in the "
        f"scalability test it took {km_scal:.2f} s: it ran first, so the extra time is most likely a one-time "
        "library start-up cost (not measured separately).",
        kind="note", title="Time is not a problem here",
    )

    common.section("Scalability: what if there were more comments?",
                   "Each algorithm timed on random subsets of growing size. Both axes use a log scale.")
    lo_pow = math.floor(math.log10(float(scal["seconds"].min())))
    hi_pow = math.ceil(math.log10(float(scal["seconds"].max())))
    sec_ticks = [10.0 ** e for e in range(lo_pow, hi_pow + 1)]
    scal_base = alt.Chart(scal, title="Running time against number of comments").encode(
        x=alt.X("n_comments:Q", title="Comments (log scale)",
                scale=alt.Scale(type="log", domain=[int(sizes[0]), int(sizes[-1])], nice=False),
                axis=alt.Axis(values=[int(s) for s in sizes], format=",")),
        y=alt.Y("seconds:Q", title="Seconds (log scale)",
                scale=alt.Scale(type="log", domain=[sec_ticks[0], sec_ticks[-1]], nice=False),
                axis=alt.Axis(values=sec_ticks, format="~g")),
        color=common.algorithm_color().legend(direction="vertical"),
        tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
                 alt.Tooltip("n_comments:Q", title="Comments", format=","),
                 alt.Tooltip("seconds:Q", title="Seconds", format=".4f")],
    )
    common.show_chart((scal_base.mark_line(strokeWidth=2.5) + scal_base.mark_point(filled=True, size=70))
                      .properties(height=320))

    km_times = scal.loc[scal["algorithm"] == "kmeans", "seconds"]
    grow = {a: _secs(a, n_max) / _secs(a, n_prev) for a in ("kmedoids", "agglomerative")}
    speedup = [_secs(a, n_max) / km_scal for a in ("kmedoids", "agglomerative")]
    common.info_cards([
        ("K-Medoids and Agglomerative grow fast",
         f"From {common.fmt_int(n_prev)} to {common.fmt_int(n_max)} comments (about {n_max / n_prev:.1f}× more "
         "data). Both need the distance between every pair of comments, so cost grows roughly with n².",
         [("K-Medoids", f"{grow['kmedoids']:.1f}× slower"), ("Agglomerative", f"{grow['agglomerative']:.1f}× slower")]),
        ("K-Means stays fast",
         f"Its cost grows only linearly with n (about n × k × d operations). At {common.fmt_int(n_max)} "
         f"comments it was {min(speedup):.0f} to {max(speedup):.0f} times faster than the other two.",
         [("Range", f"{float(km_times.min()):.2f} to {float(km_times.max()):.2f} s")]),
        ("Ready for more data",
         "For a much larger data set the code fits K-Medoids and Agglomerative on a random sample and assigns "
         "the rest to the nearest centre (the size limit was not reached here). Each size was timed once, "
         "so small differences should not be over-read.", None),
    ])

# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
common.section("In one sentence")
common.callout(
    f"The three algorithms find nearly the same {K} groups; {main_label} is very slightly best and scales best, "
    "but the groups match sentiment only a little better than chance, because they follow the sentiment "
    "indicator words more than the meaning of the comments.",
    kind="info",
)

common.terms_expander(
    ["silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi", "accuracy", "baseline", "macro_f1",
     "indicator", "embedding", "pca", "centring", "ablation"],
    extra=[("NMI with language", "NMI between the clusters and the comment's language; 1 = the clusters copy "
                                 "the language, 0 = they do not depend on it (lower is better here)."),
           ("Confusion table", "counts of labelled comments for each cluster and each team label.")],
)

common.page_footer()
