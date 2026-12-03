"""Results page: how good are the clusters, and how do the three algorithms compare?

Every number on this page is read at runtime from app/data (metrics.csv,
timing.csv, algorithm_agreement.csv, confusion_<alg>.csv, ablation.csv,
scalability.csv, annotation_summary.csv) through the helpers in common.py.
Numbers inside sentences are computed from those tables, never typed in.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import common

ALG_SORT = list(common.ALGORITHM_COLORS)  # display labels in the standard order
MAIN_ALG = str(common.settings().get("main_algorithm", "kmeans"))

# Plain-word names for the five ablation variants (names only, no numbers).
VARIANTS = {
    "tfidf_nostem": ("Word pieces (TF-IDF), no stemming",
                     "Each word is cut into short letter sequences of 2 to 4 letters, and each comment is described "
                     "by how important these pieces are in it (TF-IDF: a piece counts more when it is frequent in the "
                     "comment but rare in the whole collection). The result is then compressed to 100 numbers per "
                     "comment (truncated SVD). Words are not shortened before they are cut into pieces."),
    "tfidf": ("Word pieces (TF-IDF), with stemming",
              "The same, but words are first shortened to their stem (stemming), so that forms of one word count "
              "as one. The stemmer mainly removes Amharic prefixes and suffixes such as የ- and በ-; for "
              "English it handles plurals, -ed and -ing (for example 'telecom' and 'telecoms')."),
    "emb_raw": ("Meaning vectors, raw",
                "Sentence embeddings from the multilingual-e5-base model, reduced with PCA. Nothing else is done."),
    "emb_centered": ("Meaning vectors, centred",
                     "The same embeddings, after subtracting the average of each language and of each video, so that "
                     "clusters cannot simply follow the language or the video."),
    "emb_centered_sent": ("Centred + sentiment indicators (main)",
                          "The centred embeddings plus the two sentiment-indicator features (positive and negative "
                          "word and emoji counts). This is the representation used for every other result in the app."),
}
MAIN_VARIANT = "emb_centered_sent"
# Short names for chart axes (phone width); the full names stay in the tooltip and the text.
VARIANT_SHORT = {
    "tfidf_nostem": "TF-IDF",
    "tfidf": "TF-IDF + stemming",
    "emb_raw": "Embeddings, raw",
    "emb_centered": "Centred",
    "emb_centered_sent": "Centred + indicators (main)",
}
# Short algorithm names for the 3 x 3 agreement matrix (full names in the tooltip).
ALG_SHORT = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "agglomerative": "Agglom."}

# Non-sentiment colours (sentiment colours are reserved for sentiments).
OTHER_GRAY = "#B8C4C4"
BASELINE_COLOR = common.TEXT
SKIP_COLOR = "#E3E8E8"


def _sentiment_plus_skip_color(field: str) -> alt.Color:
    """common.sentiment_color extended with a light 'skip' category (hand labels that were not usable)."""
    scale = common.sentiment_color(field, title="Hand label", legend=False).to_dict()["scale"]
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
        x=alt.X(f"{field}:Q", title=title),
        tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"), alt.Tooltip(f"{field}:Q", title=title, format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(color=common.algorithm_color())
    labels = base.mark_text(align="left", dx=4, fontSize=13).encode(text=alt.Text(f"{field}:Q", format=fmt))
    return (bars + labels).properties(height=130)


def _best(df: pd.DataFrame, field: str, higher: bool) -> str:
    row = df.loc[df[field].idxmax() if higher else df[field].idxmin()]
    return _alg_label(str(row["algorithm"]))


# --------------------------------------------------------------------------- #
st.title("Results")
st.write(
    "How well did the three algorithms group the comments? This page answers two different questions: "
    "**are the groups well separated?** (internal measures, which look only at the data) and "
    "**do the groups match sentiment as a person reads it?** (external measures, which compare with "
    "hand-reviewed labels). It ends with running time, an ablation study and scalability."
)

metrics = _with_labels(common.table("metrics"))
metrics = metrics.set_index("algorithm").loc[common.ALGORITHM_ORDER].reset_index()
main = common.metric_row(MAIN_ALG)
n_total = common.n_clustered(MAIN_ALG)
k = int(common.settings().get("n_clusters", 3))

st.info(
    f"All three algorithms clustered the same **{common.fmt_int(n_total)}** comments into **k = {k}** groups, "
    "using the same feature matrix. Only the algorithm changes between them."
)
st.caption("Feature matrix: the table the algorithms see, with one row of numbers per comment (50 meaning "
           "dimensions plus 2 sentiment-indicator features).")

# --------------------------------------------------------------------------- #
# 1. Internal measures
# --------------------------------------------------------------------------- #
st.header("1. Are the clusters well separated?")
st.write("Three standard internal measures. They use only the feature matrix and the clusters, no labels.")
common.explain("silhouette")
common.explain("davies_bouldin")
common.explain("calinski_harabasz")

common.show_chart(_metric_bar(metrics, "silhouette", "Silhouette", ".4f", "higher"))
common.show_chart(_metric_bar(metrics, "davies_bouldin", "Davies-Bouldin index", ".4f", "lower"))
common.show_chart(_metric_bar(metrics, "calinski_harabasz", "Calinski-Harabasz index", ".1f", "higher"))

best_sil = _best(metrics, "silhouette", True)
best_db = _best(metrics, "davies_bouldin", False)
best_ch = _best(metrics, "calinski_harabasz", True)
same_best = best_sil == best_db == best_ch
sil_lo, sil_hi = metrics["silhouette"].min(), metrics["silhouette"].max()
st.markdown(
    (f"- **{best_sil}** has the best value on all three measures, " if same_best else
     f"- Best silhouette: **{best_sil}**; best Davies-Bouldin: **{best_db}**; best Calinski-Harabasz: **{best_ch}**. ")
    + f"but the differences are tiny: the silhouette only ranges from {common.fmt_num(sil_lo)} to "
      f"{common.fmt_num(sil_hi)}. In practice the three algorithms are **equally well separated**.\n"
    f"- A silhouette of about {common.fmt_num(sil_hi, 2)} is **low**. The three groups are not separate "
    "'islands'; they are regions of one continuous cloud of comments, with many comments near a border. "
    "This is common for short social-media texts."
)

with st.expander("Show the table"):
    st.dataframe(
        metrics[["algorithm_label", "silhouette", "davies_bouldin", "calinski_harabasz"]],
        hide_index=True, width="stretch",
        column_config={
            "algorithm_label": "Algorithm",
            "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f", help=common.GLOSSARY["silhouette"]),
            "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f",
                                                            help=common.GLOSSARY["davies_bouldin"]),
            "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%.1f",
                                                               help=common.GLOSSARY["calinski_harabasz"]),
        },
    )

# --------------------------------------------------------------------------- #
# 2. Agreement with the hand-reviewed labels
# --------------------------------------------------------------------------- #
st.header("2. Do the clusters match the hand-reviewed labels?")

ann = common.table("annotation_summary")
n_sample = int(ann["comments"].sum())
n_skip = int(ann.loc[ann["label"] == "skip", "comments"].sum())
n_lab = int(main["n_labelled"])
n_about = int(main["n_labelled_about"])
st.write(
    f"A sample of **{common.fmt_int(n_sample)}** comments was drawn before clustering and labelled positive, "
    f"negative or neutral. The labels were drafted by an AI assistant in two independent passes and then "
    f"reviewed by the team. **{n_skip}** comments were marked 'skip' (not usable), so the measures below use "
    f"**{n_lab}** labelled comments. They measure agreement with these reviewed labels, not with an "
    "independent human gold standard."
)

c1, c2 = st.columns(2)
with c1:
    lab_chart = alt.Chart(ann, title="The labelled sample").mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("label:N", title="Hand label", sort=common.SENTIMENT_ORDER + ["skip"]),
        x=alt.X("comments:Q", title="Number of comments"),
        color=_sentiment_plus_skip_color("label"),
        tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("comments:Q", title="Comments"),
                 alt.Tooltip("percent:Q", title="Percent", format=".1f")],
    ).properties(height=170)
    common.show_chart(lab_chart)
with c2:
    st.metric(f"ARI ({_alg_label(MAIN_ALG)})", common.fmt_num(main["ari"]), help=common.GLOSSARY["ari"])
    st.metric(f"NMI ({_alg_label(MAIN_ALG)})", common.fmt_num(main["nmi"]), help=common.GLOSSARY["nmi"])

st.subheader("ARI and NMI")
common.explain("ari")
common.explain("nmi")
st.caption(
    "Both ignore the cluster names, so they do not depend on which cluster we call 'positive'. "
    f"Each was computed twice: on all {n_lab} labelled comments, and only on the {n_about} labelled comments "
    "that are really about the institute ('about the institute only'), which removes comments that passed the "
    "keyword filter by mistake."
)

subset_all = f"All labelled comments (n = {n_lab})"
subset_about = f"About the institute only (n = {n_about})"
ext = pd.concat([
    pd.DataFrame({"algorithm_label": metrics["algorithm_label"], "subset": subset_all,
                  "ARI": metrics["ari"], "NMI": metrics["nmi"]}),
    pd.DataFrame({"algorithm_label": metrics["algorithm_label"], "subset": subset_about,
                  "ARI": metrics["ari_about"], "NMI": metrics["nmi_about"]}),
])
subset_color = alt.Color("subset:N", title="Comments used", sort=[subset_all, subset_about],
                         scale=alt.Scale(domain=[subset_all, subset_about], range=[common.TEAL, "#9CC9C0"]))


def _ext_chart(measure: str) -> alt.LayerChart:
    base = alt.Chart(ext, title=f"{measure} with the labels (0 = chance, 1 = perfect)").encode(
        y=alt.Y("algorithm_label:N", title=None, sort=ALG_SORT),
        yOffset=alt.YOffset("subset:N", sort=[subset_all, subset_about]),
        x=alt.X(f"{measure}:Q", title=measure),
        tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"), alt.Tooltip("subset:N", title="Comments used"),
                 alt.Tooltip(f"{measure}:Q", format=".4f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(color=subset_color)
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{measure}:Q", format=".4f"))
    return (bars + text).properties(height=220)


common.show_chart(_ext_chart("ARI"))
common.show_chart(_ext_chart("NMI"))

lo_ari, hi_ari = metrics["ari"].min(), metrics["ari"].max()
lo_nmi, hi_nmi = metrics["nmi"].min(), metrics["nmi"].max()
tie = metrics.groupby(["ari", "nmi"])["algorithm_label"].apply(list)
tie_text = ""
for labels in tie:
    if len(labels) > 1:
        tie_text = f"- **{' and '.join(labels)}** have exactly the same values.\n"
worst = metrics.loc[metrics["ari"].idxmin(), "algorithm_label"]
st.markdown(
    f"- All values are **low** (ARI {common.fmt_num(lo_ari, 2)}-{common.fmt_num(hi_ari, 2)}, "
    f"NMI {common.fmt_num(lo_nmi, 2)}-{common.fmt_num(hi_nmi, 2)}). The clusters agree with the labels only "
    "a little better than chance.\n"
    + tie_text
    + f"- **{worst}** is slightly lower. The difference comes from a few comments, and no significance test "
      "was run.\n"
    "- On the 'about the institute only' comments the values change only a little; the conclusion stays the same."
)

st.subheader("Accuracy against a simple baseline")
common.explain("accuracy")
common.explain("baseline")
common.explain("macro_f1")
st.caption(
    "To compute accuracy each cluster needs a name. The names come from the sentiment indicators "
    "(the cluster with the most positive indicators is 'positive', and so on), chosen before the labels were used, "
    "so this is a fair test."
)

baseline = float(metrics["majority_baseline_accuracy"].iloc[0])
majority = ann[ann["label"] != "skip"].sort_values("comments", ascending=False).iloc[0]
acc_df = metrics[["algorithm_label", "accuracy_indicator_mapping", "macro_f1_indicator_mapping",
                  "accuracy_best_mapping"]].copy()
acc_base = alt.Chart(acc_df, title="Accuracy (bars) against always guessing the most common label (line)").encode(
    y=alt.Y("algorithm_label:N", title=None, sort=ALG_SORT),
    x=alt.X("accuracy_indicator_mapping:Q", title="Accuracy (share of labelled comments named correctly)",
            axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
             alt.Tooltip("accuracy_indicator_mapping:Q", title="Accuracy", format=".1%"),
             alt.Tooltip("macro_f1_indicator_mapping:Q", title="Macro F1", format=".4f")],
)
acc_bars = acc_base.mark_bar(cornerRadiusEnd=3).encode(color=common.algorithm_color())
acc_text = acc_base.mark_text(align="left", dx=4, fontSize=13).encode(
    text=alt.Text("accuracy_indicator_mapping:Q", format=".1%"))
rule_df = pd.DataFrame({"baseline": [baseline], "label": [f"Majority baseline {common.fmt_pct(baseline)}"]})
rule = alt.Chart(rule_df).mark_rule(color=BASELINE_COLOR, strokeDash=[6, 4], size=2).encode(
    x="baseline:Q", tooltip=[alt.Tooltip("label:N", title="Baseline")])
rule_text = alt.Chart(rule_df).mark_text(align="right", dx=-4, dy=-8, fontSize=12, baseline="bottom",
                                         color=BASELINE_COLOR).encode(
    x="baseline:Q", y=alt.value(0), text="label:N")
common.show_chart((acc_bars + acc_text + rule + rule_text).properties(height=150))

main_acc = float(main["accuracy_indicator_mapping"])
gap_pts = 100 * (main_acc - baseline)
same_as_best = bool((metrics["accuracy_indicator_mapping"] == metrics["accuracy_best_mapping"]).all())
st.markdown(
    f"- The baseline always guesses **{majority['label']}**, the most common label, and is right "
    f"{common.fmt_pct(baseline)} of the time.\n"
    f"- {_alg_label(MAIN_ALG)} reaches {common.fmt_pct(main_acc)}: only **{gap_pts:.1f} percentage points** above "
    f"the baseline. With {n_lab} comments this is a small and uncertain gain.\n"
    f"- Macro F1 for {_alg_label(MAIN_ALG)} is {common.fmt_num(main['macro_f1_indicator_mapping'])}. It is a fairer "
    "summary than accuracy here because the classes are unbalanced (few positive comments)."
    + ("\n- The indicator names give the **same accuracy as the best possible naming** of the clusters (found "
       "using the labels). So the naming is not the problem; the clusters themselves are." if same_as_best else "")
)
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
                "Accuracy, best possible naming", format="percent",
                help="Upper bound: the cluster naming that gives the highest accuracy, found using the labels."),
            "baseline": st.column_config.NumberColumn("Majority baseline", format="percent",
                                                      help=common.GLOSSARY["baseline"]),
        },
    )

# --------------------------------------------------------------------------- #
# 3. Confusion tables
# --------------------------------------------------------------------------- #
st.header("3. Where do the labelled comments end up?")
st.write(
    "A confusion table counts, for each cluster, how many labelled comments got each hand label. "
    "Each row is a cluster (named by its sentiment indicators); each column is the hand label."
)
alg = st.selectbox("Algorithm", common.ALGORITHM_ORDER, format_func=_alg_label,
                   index=common.ALGORITHM_ORDER.index(MAIN_ALG), key="results_confusion_alg")
names = common.cluster_sentiment(alg)
conf = common.table(f"confusion_{alg}")
conf_long = conf.melt(id_vars="cluster", var_name="label", value_name="comments")
conf_long["cluster"] = conf_long["cluster"].astype(int)
conf_long["cluster_name"] = conf_long["cluster"].map(lambda c: f"Cluster {c} ({names.get(c, '?')})")
row_tot = conf_long.groupby("cluster")["comments"].transform("sum")
col_tot = conf_long.groupby("label")["comments"].transform("sum")
conf_long["share_of_cluster"] = conf_long["comments"] / row_tot
conf_long["share_of_label"] = conf_long["comments"] / col_tot
row_order = [f"Cluster {c} ({s})" for s in common.SENTIMENT_ORDER for c, n in names.items() if n == s]
vmax = float(conf_long["comments"].max())

heat_base = alt.Chart(conf_long, title=f"{_alg_label(alg)}: clusters against hand labels "
                                       f"({int(conf_long['comments'].sum())} comments)").encode(
    x=alt.X("label:N", title="Hand label", sort=common.SENTIMENT_ORDER, axis=alt.Axis(orient="top", labelAngle=0)),
    y=alt.Y("cluster_name:N", title="Cluster", sort=row_order),
    tooltip=[alt.Tooltip("cluster_name:N", title="Cluster"), alt.Tooltip("label:N", title="Hand label"),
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


def _col_total(label: str) -> int:
    return int(conf[label].sum())


neg_in_neg, neg_rows = _cell("negative", "negative"), _row_total("negative")
pos_in_neg = _cell("negative", "positive")
neg_total = _col_total("negative")
neg_in_neu = _cell("neutral", "negative")
pos_in_pos, pos_rows, pos_total = _cell("positive", "positive"), _row_total("positive"), _col_total("positive")
st.markdown(
    f"- **The negative cluster is small but precise.** {neg_in_neg} of its {neg_rows} labelled comments "
    f"({common.fmt_pct(neg_in_neg / neg_rows)}) are negative"
    + (", and none is positive" if pos_in_neg == 0 else f", and {pos_in_neg} are positive") + ".\n"
    f"- **But most negative comments are not in it.** Only {neg_in_neg} of the {neg_total} negative comments "
    f"({common.fmt_pct(neg_in_neg / neg_total)}) are there; {neg_in_neu} "
    f"({common.fmt_pct(neg_in_neu / neg_total)}) fall into the neutral cluster. This is the main weakness: the "
    "neutral cluster is the group of comments with no sentiment indicator, and many telecom complaints "
    "(for example about a missing network or a failed transfer) use words that are not in the word list.\n"
    f"- **The positive cluster is mixed.** Only {pos_in_pos} of its {pos_rows} labelled comments "
    f"({common.fmt_pct(pos_in_pos / pos_rows)}) are positive, although it holds {pos_in_pos} of the {pos_total} "
    "positive comments. A polite or praising word (such as 'thank you') often comes with a complaint."
)

# --------------------------------------------------------------------------- #
# 4. Agreement between algorithms
# --------------------------------------------------------------------------- #
st.header("4. Do the three algorithms find the same groups?")
st.caption("This uses ARI again, but now between two algorithms' clusterings instead of against the labels "
           "(1 = exactly the same groups).")
agree = common.table("algorithm_agreement")
agree_long = agree.melt(id_vars="algorithm", var_name="other", value_name="ari")
agree_long["a"] = agree_long["algorithm"].map(common.ALGORITHM_LABELS)
agree_long["b"] = agree_long["other"].map(common.ALGORITHM_LABELS)
agree_long["a_short"] = agree_long["algorithm"].map(ALG_SHORT)
agree_long["b_short"] = agree_long["other"].map(ALG_SHORT)
alg_short_sort = [ALG_SHORT[a] for a in common.ALGORITHM_ORDER]
ag_base = alt.Chart(agree_long, title="Agreement between algorithms (ARI)").encode(
    x=alt.X("b_short:N", title=None, sort=alg_short_sort, axis=alt.Axis(orient="top", labelAngle=0, labelLimit=90)),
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

pairs = agree_long[agree_long["algorithm"] < agree_long["other"]].sort_values("ari", ascending=False)
top, low = pairs.iloc[0], pairs.iloc[-1]
st.markdown(
    f"- **{top['a']}** and **{top['b']}** found almost the same groups (ARI {common.fmt_num(top['ari'])}). "
    f"The least similar pair is {low['a']} and {low['b']} (ARI {common.fmt_num(low['ari'])}), which is still "
    "very high.\n"
    "- The reason is the feature matrix: the two sentiment-indicator features create a strong structure, and all "
    "three algorithms find it. **The choice of representation matters much more than the choice of algorithm** "
    "(see the ablation study below)."
)

# --------------------------------------------------------------------------- #
# 5. Running time
# --------------------------------------------------------------------------- #
st.header("5. Running time")
timing = _with_labels(common.table("timing"))
common.show_chart(_metric_bar(timing, "seconds", "Seconds for the main run", ".2f", "lower"))
scal = _with_labels(common.table("scalability"))
n_max = int(scal["n_comments"].max())
km_scal = float(scal.loc[(scal["n_comments"] == n_max) & (scal["algorithm"] == "kmeans"), "seconds"].iloc[0])
km_main = float(timing.loc[timing["algorithm"] == "kmeans", "seconds"].iloc[0])
st.markdown(
    f"- Measured with a wall clock, one run each, on a laptop without a GPU. Every algorithm finishes in about "
    f"{timing['seconds'].max():.0f} second{'s' if round(timing['seconds'].max()) != 1 else ''} or less, so time "
    "is not a problem for this data set.\n"
    f"- K-Means looks slowest here ({km_main:.2f} s), but on the same {common.fmt_int(n_max)} comments in the "
    f"scalability test it took only {km_scal:.2f} s. K-Means was the first algorithm called in the main run, so the "
    "extra time is most likely a one-time start-up cost of the library (such as starting worker threads), not the "
    "algorithm itself. This start-up cost was not measured separately."
)

# --------------------------------------------------------------------------- #
# 6. Ablation
# --------------------------------------------------------------------------- #
st.header("6. Ablation study: which representation works?")
common.explain("ablation")
st.write("K-Means (k = 3) was run on five ways of turning a comment into numbers. "
         "The last one is the main representation; it was fixed before the labels existed.")
common.explain("embedding")
common.explain("pca")
abl = common.table("ablation")
abl["name"] = abl["variant"].map(lambda v: VARIANTS.get(v, (v, ""))[0])
abl["short"] = abl["variant"].map(lambda v: VARIANT_SHORT.get(v, v))
abl["is_main"] = abl["variant"].eq(MAIN_VARIANT).map({True: "Main representation", False: "Other variants"})
var_order = [VARIANT_SHORT[v] for v in VARIANTS if v in set(abl["variant"])]

for v, (name, desc) in VARIANTS.items():
    if v in set(abl["variant"]):
        nf = int(abl.loc[abl["variant"] == v, "n_features"].iloc[0])
        st.markdown(f"**{name}** ({nf} features). {desc}")

main_color = alt.Color("is_main:N", title=None, sort=["Main representation", "Other variants"],
                       scale=alt.Scale(domain=["Main representation", "Other variants"], range=[common.TEAL, OTHER_GRAY]))


def _abl_chart(field: str, title: str, axis_title: str) -> alt.LayerChart:
    base = alt.Chart(abl, title=title).encode(
        y=alt.Y("short:N", title=None, sort=var_order, axis=alt.Axis(labelLimit=140)),
        x=alt.X(f"{field}:Q", title=axis_title),
        tooltip=[alt.Tooltip("name:N", title="Representation"), alt.Tooltip(f"{field}:Q", format=".4f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(color=main_color)
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{field}:Q", format=".4f"))
    return (bars + text).properties(height=200)


common.show_chart(_abl_chart("silhouette", "Separation: silhouette (higher = better separated)", "Silhouette"))
st.caption("NMI with language: 1 means the clusters simply copy the language (Amharic vs English); "
           "0 means they do not depend on it. Here lower is better.")
common.show_chart(_abl_chart("nmi_with_language", "Do the clusters just follow the language? (lower = better)",
                             "NMI with language"))

abl_manual = abl.melt(id_vars=["name", "short", "is_main"], value_vars=["ari_manual", "nmi_manual"],
                      var_name="measure", value_name="value")
abl_manual["measure"] = abl_manual["measure"].map({"ari_manual": "ARI with labels", "nmi_manual": "NMI with labels"})
m_base = alt.Chart(abl_manual, title="Agreement with the hand-reviewed labels").encode(
    y=alt.Y("short:N", title=None, sort=var_order, axis=alt.Axis(labelLimit=140)),
    yOffset=alt.YOffset("measure:N", sort=["ARI with labels", "NMI with labels"]),
    x=alt.X("value:Q", title="Score (0 = chance, 1 = perfect)"),
    tooltip=[alt.Tooltip("name:N", title="Representation"), alt.Tooltip("measure:N", title="Measure"),
             alt.Tooltip("value:Q", title="Score", format=".4f")],
)
m_bars = m_base.mark_bar(cornerRadiusEnd=3).encode(
    color=alt.Color("measure:N", title="Measure", sort=["ARI with labels", "NMI with labels"],
                    scale=alt.Scale(domain=["ARI with labels", "NMI with labels"], range=[common.TEAL, "#E89B2D"])))
m_text = m_base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("value:Q", format=".4f"))
common.show_chart((m_bars + m_text).properties(height=320))


def _a(v: str, col: str) -> float:
    return float(abl.loc[abl["variant"] == v, col].iloc[0])


lang_before = [_a(v, "nmi_with_language") for v in ("tfidf_nostem", "tfidf", "emb_raw")]
st.markdown(
    f"1. **Without centring, the clusters follow the language.** The TF-IDF and raw-embedding variants have an NMI with "
    f"language of about {min(lang_before):.2f}-{max(lang_before):.2f}: the algorithm splits Amharic from English, "
    f"not positive from negative. Centring brings it down from {common.fmt_num(_a('emb_raw', 'nmi_with_language'))} "
    f"to {common.fmt_num(_a('emb_centered', 'nmi_with_language'))}, and to "
    f"{common.fmt_num(_a(MAIN_VARIANT, 'nmi_with_language'))} in the main variant.\n"
    f"2. **The sentiment indicators create the structure.** Centred embeddings alone have a silhouette of only "
    f"{common.fmt_num(_a('emb_centered', 'silhouette'))}. Adding just two indicator features raises it to "
    f"{common.fmt_num(_a(MAIN_VARIANT, 'silhouette'))}. The clusters then become almost exactly 'has a positive "
    "indicator', 'has a negative indicator' and 'has none'. The embeddings alone did not separate sentiment well.\n"
    f"3. **Shortening words (stemming) helps only a little** (ARI {common.fmt_num(_a('tfidf_nostem', 'ari_manual'))} "
    f"without, {common.fmt_num(_a('tfidf', 'ari_manual'))} with); both TF-IDF variants are weak.\n"
    f"4. **Honest note.** The centred embeddings without indicators have a slightly higher ARI "
    f"({common.fmt_num(_a('emb_centered', 'ari_manual'))} vs {common.fmt_num(_a(MAIN_VARIANT, 'ari_manual'))}) but "
    f"a lower NMI ({common.fmt_num(_a('emb_centered', 'nmi_manual'))} vs "
    f"{common.fmt_num(_a(MAIN_VARIANT, 'nmi_manual'))}) and a much lower silhouette. We did **not** switch "
    f"variants after seeing these numbers: choosing by ARI would mean tuning on the labels, and with {n_lab} labels "
    "such small differences are not reliable."
)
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
                "NMI with video", format="%.4f", help="Like NMI with language, but for the video a comment came from."),
            "ari_manual": st.column_config.NumberColumn("ARI with labels", format="%.4f"),
            "nmi_manual": st.column_config.NumberColumn("NMI with labels", format="%.4f"),
        },
    )

# --------------------------------------------------------------------------- #
# 7. Scalability
# --------------------------------------------------------------------------- #
st.header("7. Scalability: what if there were more comments?")
st.write("Each algorithm was timed on random subsets of growing size. Both axes use a log scale, so "
         "'twice as many' or 'twice as slow' always looks like the same step, however big the numbers are.")
scal_base = alt.Chart(scal, title="Running time against number of comments").encode(
    x=alt.X("n_comments:Q", title="Number of comments (log scale)", scale=alt.Scale(type="log"),
            axis=alt.Axis(values=sorted(scal["n_comments"].unique().tolist()), format=",")),
    y=alt.Y("seconds:Q", title="Seconds (log scale)", scale=alt.Scale(type="log")),
    color=common.algorithm_color(),
    tooltip=[alt.Tooltip("algorithm_label:N", title="Algorithm"),
             alt.Tooltip("n_comments:Q", title="Comments", format=","),
             alt.Tooltip("seconds:Q", title="Seconds", format=".4f")],
)
common.show_chart((scal_base.mark_line(strokeWidth=2.5) + scal_base.mark_point(filled=True, size=70))
                  .properties(height=320))

sizes = sorted(scal["n_comments"].unique())
n_prev = int(sizes[-2])


def _secs(a: str, n: int) -> float:
    return float(scal.loc[(scal["algorithm"] == a) & (scal["n_comments"] == n), "seconds"].iloc[0])


km_times = scal.loc[scal["algorithm"] == "kmeans", "seconds"]
km_lo, km_hi = float(km_times.min()), float(km_times.max())
grow = {a: _secs(a, n_max) / _secs(a, n_prev) for a in ("kmedoids", "agglomerative")}
speedup = [_secs(a, n_max) / _secs("kmeans", n_max) for a in ("kmedoids", "agglomerative")]
st.markdown(
    f"- **K-Medoids and Agglomerative grow fast.** From {common.fmt_int(n_prev)} to {common.fmt_int(n_max)} "
    f"comments (about {n_max / n_prev:.1f} times more data) their time grew about {grow['kmedoids']:.1f} times "
    f"(K-Medoids) and {grow['agglomerative']:.1f} times (Agglomerative). Both need the distance between every pair "
    "of comments, so time and memory grow roughly with n² (n = number of comments).\n"
    f"- **K-Means stays fast.** In this test it took between {km_lo:.2f} and {km_hi:.2f} s at every size; in theory "
    "its cost grows only linearly with n (about n x k x d operations, d = number of features). "
    f"At {common.fmt_int(n_max)} comments it was about "
    f"{min(speedup):.0f} to {max(speedup):.0f} times faster than the other two.\n"
    "- On this data set time is not a problem. For a much larger data set only K-Means would run directly; "
    "K-Medoids and Agglomerative would need a sample. The code already does this above a size limit (not reached "
    "here): it fits on a random sample and assigns the other comments to the nearest centre.\n"
    "- Each size was timed only once, so small differences between sizes should not be over-read."
)

st.divider()
st.subheader("In one sentence")
st.write(
    f"The three algorithms find nearly the same three groups; {_alg_label(MAIN_ALG)} is very slightly best and scales "
    "best, but the groups match hand-read sentiment only a little better than chance, because they follow the "
    "sentiment word list more than the meaning of the comments."
)

common.page_footer()
