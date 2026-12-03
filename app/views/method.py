"""Method & limitations: how the data was collected, cleaned, filtered and
labelled, how each comment became numbers, and what the method cannot do.

Every result number is read from app/data or app/artifacts at runtime.
All example comments on this page are invented for illustration.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import altair as alt
import numpy as np
import streamlit as st

import common

TEAL = common.TEAL
ORANGE = "#E89B2D"
TEAM_SIZE = 3  # three team members labelled an equal share each

# Short chart labels for the cleaning rules (phone width); the full names are in the table.
_STEP_SHORT = {
    "1": "1. empty",
    "2": "2. repeated ID",
    "3": "3. no content",
    "4": "4. spam",
    "4b": "4b. owner replies",
    "5": "5. duplicates",
    "6": "6. not about institute",
}


def _short_step(step: str) -> str:
    """'4b. written by the channel owner (...)' -> '4b. owner replies'."""
    key = str(step).split(".")[0].strip()
    return _STEP_SHORT.get(key, re.sub(r"\s*\(.*\)\s*$", "", str(step)).strip())


@st.cache_data(show_spinner=False)
def _embedding_dim() -> int | None:
    """Length of one sentence embedding, read from the exported PCA projection."""
    try:
        with np.load(Path(__file__).resolve().parents[1] / "artifacts" / "inference.npz", allow_pickle=False) as z:
            return int(z["projection"].shape[0])
    except Exception:
        return None


def _approx(share: float) -> str:
    """0.8733 -> 'about 9 in 10'."""
    return f"about {int(round(10 * float(share)))} in 10"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
s = common.settings()
info = common.inference_info()
institute = str(s.get("institute", "Ethio Telecom"))
counts = common.cleaning_counts()
clean_rep = common.table("cleaning_report")
rel = common.table("relevance_check")
lang = common.table("language_distribution")
lang_acc = common.table("language_id_accuracy")
ann = common.table("annotation_summary")
mapping = common.table("sentiment_mapping")
conf = common.table("confusion_kmeans")
by_src = common.table("sentiment_by_source_type")
assoc = common.table("association_tests")
abl = common.table("ablation")

main_alg = s.get("main_algorithm", "kmeans")
main_label = common.ALGORITHM_LABELS.get(main_alg, main_alg)
n_clust = common.n_clustered(main_alg)
n_sample = int(s["annotation_sample_size"])

about_clean = counts["clean"]
before_rule6 = int(clean_rep["remaining"].iloc[-2])
removed_rule6 = int(clean_rep["removed"].iloc[-1])
lang_counts = dict(zip(lang["language"], lang["comments"]))
am_en = int(sum(lang_counts.get(c, 0) for c in s.get("languages", ["am", "en"])))

# --------------------------------------------------------------------------- #
# Hero + headline numbers
# --------------------------------------------------------------------------- #
common.hero(
    "Method & limitations",
    "How the comments were collected, cleaned, checked and turned into numbers - and what this method cannot do.",
    eyebrow="How we did it",
)
common.kpi_cards([
    ("Raw comments", common.fmt_int(counts["raw"]), f"collected from {s['platform']}"),
    (f"About {institute}", common.fmt_int(about_clean), "after cleaning and the relevance filter"),
    ("Clustered", common.fmt_int(n_clust), "Amharic and English comments"),
    ("Labelled by the team", common.fmt_int(n_sample),
     f"{common.fmt_int(n_sample // TEAM_SIZE)} per team member, for evaluation only"),
])

# --------------------------------------------------------------------------- #
# 1. Data collection
# --------------------------------------------------------------------------- #
common.section(
    "1. Data collection",
    f"Public {s['platform']} comments only, collected with the official YouTube Data API v3. "
    "Replies were kept, because under complaint videos they also discuss the institute.",
)
src_n = dict(zip(by_src["source_type"], by_src["comments"]))


def _chip(key: str) -> list[tuple[str, str]] | None:
    return [("clustered comments", common.fmt_int(src_n[key]))] if key in src_n else None


common.info_cards([
    ("Official channels", "The institute's two official channels: every upload with at least one comment.",
     _chip("official")),
    ("Media channels", f"Four Ethiopian media channels: only videos whose title names {institute}.",
     _chip("media")),
    ("YouTube search", f"Searches in Amharic and English: again only videos whose title names {institute}.",
     _chip("other")),
])
common.callout(
    "Author names and author channel IDs were never stored. YouTube's rules say stored comment text must be "
    "refreshed or deleted after 30 days, so the dataset itself is not published. Facebook Page comments need "
    "business verification, and Telegram's terms forbid using its data for machine-learning models, so we "
    "used YouTube only.",
    kind="note",
    title="Privacy and platform choice",
)

# --------------------------------------------------------------------------- #
# 2. Cleaning
# --------------------------------------------------------------------------- #
common.section(
    "2. Cleaning",
    "Seven rules run in a fixed order; each removed comment is counted once, under the first rule that "
    "removed it. The original file is never changed.",
)
common.flow([
    (common.fmt_int(counts["raw"]), "raw comments"),
    (common.fmt_int(before_rule6), "after rules 1-5 (empty, no content, spam, owner replies, duplicates)"),
    (common.fmt_int(about_clean), f"about {institute} (relevance filter)"),
    (common.fmt_int(n_clust), "Amharic + English comments clustered"),
])

steps = clean_rep.iloc[1:].copy()
steps["step_short"] = steps["step"].map(_short_step)
steps["order"] = range(len(steps))
cleaning_chart = (
    alt.Chart(steps)
    .mark_bar(color=TEAL)
    .encode(
        y=alt.Y("step_short:N", sort=alt.SortField("order"), title=None),
        x=alt.X("removed:Q", title="Comments removed",
                scale=common.room_scale(steps["removed"].max(), 1.2)),
        tooltip=[alt.Tooltip("step:N", title="Rule"),
                 alt.Tooltip("removed:Q", title="Removed", format=","),
                 alt.Tooltip("remaining:Q", title="Remaining", format=",")],
    )
)
cleaning_labels = cleaning_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(
    text=alt.Text("removed:Q", format=",")
)
common.show_chart((cleaning_chart + cleaning_labels).properties(
    height=common.rows_height(len(steps), per_row=34), title="Comments removed by each cleaning rule"))

with st.expander("Cleaning table and rule notes", icon=":material/table:"):
    st.dataframe(
        clean_rep.rename(columns={"step": "Rule", "removed": "Removed", "remaining": "Remaining"}),
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        "- **Rule 4b** removes answers written by the channel owner, e.g. customer service replying "
        "\"Dear customer...\". That is the institute speaking, not an opinion about it.\n"
        "- **Rule 5** keeps each repeated text once, so short repeated praise counts once.\n"
        "- **Emoji-only comments are kept**: a heart or an angry face carries sentiment."
    )

# --------------------------------------------------------------------------- #
# 3. Scope and relevance filter
# --------------------------------------------------------------------------- #
common.section(
    "3. Scope: comments about the institute",
    f"We focused on one institute, **{institute}**, and kept only comments about the institute itself "
    "(its network, prices, services, staff), not about the content of the videos.",
)
common.info_cards([
    ("Names it", f"The comment names {institute} or one of its products (Ethio Telecom, Tele, telebirr, ...)."),
    ("Names a service", "It names a service the institute sells (network, internet, package, SIM, data, "
                        "customer service, ...). All collected videos are about the institute."),
    ("Speaks to it", "On the official channels only: it addresses the institute (\"your\", \"keep it up\", "
                     "the Amharic -ችሁ ending)."),
])
common.callout("A comment is kept if **any one** of the three rules matches. Keyword rules can be checked by anyone; "
               "a trained classifier would need labelled examples and break the unsupervised design.",
               kind="note", title="Why keyword rules")

rel_idx = {str(m).split(" (")[0].strip().lower(): r for m, r in zip(rel["measure"], rel.to_dict("records"))}
prec = rel_idx.get("precision")
missed = rel_idx.get("missed share")
recall = rel_idx.get("estimated recall")

if prec is not None and missed is not None and recall is not None:
    common.kpi_cards([
        ("Precision", common.fmt_pct(prec["value"]),
         f"{common.fmt_int(prec['yes'])} of {common.fmt_int(prec['checked'])} kept comments checked",
         common.GLOSSARY["precision"]),
        ("Missed share", common.fmt_pct(missed["value"]),
         f"{common.fmt_int(missed['yes'])} of {common.fmt_int(missed['checked'])} removed comments were relevant"),
        ("Estimated recall", common.fmt_pct(recall["value"]),
         f"{_approx(recall['value'])} relevant comments kept", common.GLOSSARY["recall"]),
    ])
    common.callout(
        f"Precision is acceptable: {_approx(prec['value'])} kept comments really are about {institute}. "
        f"Recall is low: the filter removed far more comments ({common.fmt_int(removed_rule6)}) than it kept "
        f"({common.fmt_int(about_clean)}), so it misses comments that talk about the institute without naming it "
        "or a service (invented example: \"They took my money again and nobody answers.\"). The dataset leans "
        "towards comments that name the institute.",
        kind="warn",
        title="What this means",
    )
    p, mshare = float(prec["value"]), float(missed["value"])
    margin = 1.96 * math.sqrt(mshare * (1 - mshare) / float(missed["checked"]))
    with st.expander("How recall is estimated", icon=":material/calculate:"):
        st.markdown(
            f"recall = (kept × precision) / (kept × precision + removed × missed share) = "
            f"({common.fmt_int(about_clean)} × {common.fmt_num(p)}) / ({common.fmt_int(about_clean)} × "
            f"{common.fmt_num(p)} + {common.fmt_int(removed_rule6)} × {common.fmt_num(mshare, 2)}) = "
            f"**{common.fmt_num(recall['value'])}**.\n\n"
            f"The estimate is rough: the missed share comes from only {common.fmt_int(missed['checked'])} "
            f"comments, so its 95% margin is about ±{round(100 * margin):.0f} percentage points."
        )

# --------------------------------------------------------------------------- #
# 4. Languages
# --------------------------------------------------------------------------- #
common.section(
    "4. Languages and code-mixing",
    "Two simple rules detect the language: the script (Ethiopic or Latin letters) and common small words "
    "(such as ነው, the, fi, betam). A comment is code-mixed when it mixes two scripts or languages.",
)
acc = float(lang_acc["accuracy"].iloc[0])
acc_n = int(lang_acc["checked"].iloc[0])
lang_long = lang.copy()
lang_long["Language"] = lang_long["language"].map(lambda c: common.LANGUAGE_LABELS.get(c, c))
lang_long["single"] = lang_long["comments"] - lang_long["code_mixed"]
mixed_total = int(lang_long["code_mixed"].sum())

common.kpi_cards([
    ("Language ID accuracy", common.fmt_pct(acc), f"{common.fmt_int(acc_n)} comments hand-checked"),
    ("Amharic + English", common.fmt_int(am_en),
     f"{common.fmt_int(n_clust)} clustered; {common.fmt_int(am_en - n_clust)} had no words left after cleaning"),
    ("Code-mixed", common.fmt_int(mixed_total), "comments mixing scripts or languages"),
])

lang_melt = lang_long.melt(
    id_vars=["Language", "comments", "percent"], value_vars=["single", "code_mixed"],
    var_name="kind", value_name="n",
)
lang_melt["Kind"] = lang_melt["kind"].map({"single": "One language", "code_mixed": "Code-mixed"})
lang_melt["k_order"] = lang_melt["kind"].map({"single": 0, "code_mixed": 1})
lang_chart = (
    alt.Chart(lang_melt)
    .mark_bar()
    .encode(
        y=alt.Y("Language:N", sort=alt.EncodingSortField("comments", order="descending"), title=None),
        x=alt.X("n:Q", stack="zero", title="Comments about the institute"),
        color=alt.Color("Kind:N", title="Comment", sort=["One language", "Code-mixed"],
                        scale=alt.Scale(domain=["One language", "Code-mixed"], range=[TEAL, ORANGE])),
        order=alt.Order("k_order:Q"),
        tooltip=[alt.Tooltip("Language:N"), alt.Tooltip("Kind:N"), alt.Tooltip("n:Q", title="Comments", format=","),
                 alt.Tooltip("percent:Q", title="Share of comments about the institute (%)")],
    )
    .properties(height=common.rows_height(len(lang), per_row=36),
                title="Detected language of the comments about the institute")
)
common.show_chart(lang_chart)
common.callout(
    f"Only Amharic and English are clustered, because the team must be able to read a comment to check its "
    f"cluster; {common.fmt_int(am_en - n_clust)} of them had no word left after preprocessing. Amharic in Latin "
    "letters, Afaan Oromo and undetermined comments stay in the dataset but are not analysed. The main "
    "language-ID error is Amharic in Latin letters taken for another language.",
    kind="note",
)

# --------------------------------------------------------------------------- #
# 5. Labels
# --------------------------------------------------------------------------- #
common.section(
    "5. Our evaluation labels",
    "The labels are used only to evaluate the clusters, never to build them.",
)
ann_idx = dict(zip(ann["label"], ann.to_dict("records")))
skip = ann_idx.get("skip")
common.info_cards([
    ("Blind random sample",
     f"{common.fmt_int(n_sample)} clustered comments drawn at random before clustering (seed {s['seed']}), in "
     "proportion to each source and language. The label file shows no cluster numbers."),
    ("Team labelling",
     f"Our three team members labelled {common.fmt_int(n_sample // TEAM_SIZE)} comments each, following our "
     "written guideline: sentiment towards the institute, and skip for sarcasm, mixed or unreadable comments."),
    ("Relevance check",
     f"We also checked {common.fmt_int(s['relevance_check_size'])} comments removed by the relevance filter "
     "(section 3)."),
])

ann3 = ann[ann["label"].isin(common.SENTIMENT_ORDER)].copy()
ann3["text"] = [f"{common.fmt_int(n)} ({p:.1f}%)" for n, p in zip(ann3["comments"], ann3["percent"])]
ann_chart = (
    alt.Chart(ann3)
    .mark_bar()
    .encode(
        y=alt.Y("label:N", sort=common.SENTIMENT_ORDER, title=None),
        x=alt.X("comments:Q", title="Labelled comments", scale=common.room_scale(ann3["comments"].max(), 1.45)),
        color=common.sentiment_color("label", legend=False),
        tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("comments:Q", title="Comments"),
                 alt.Tooltip("percent:Q", title="Percent")],
    )
)
ann_text = ann_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(
    text="text:N"
)
ann_title = alt.TitleParams(
    "Our labels in the sample",
    subtitle=[f"{common.fmt_int(skip['comments'])} comments marked 'skip' are not shown"] if skip is not None else [],
    subtitleColor=common.MUTED,
)
common.show_chart((ann_chart + ann_text).properties(height=common.rows_height(len(ann3), per_row=40),
                                                    title=ann_title))
common.callout(
    "Each comment was labelled by one team member, and sarcasm, Amharic idioms and Amharic in Latin letters are "
    "hard to judge. The labels are a reference, not a perfect truth.",
    kind="note",
)

# --------------------------------------------------------------------------- #
# 6. Representation
# --------------------------------------------------------------------------- #
common.section(
    "6. How a comment becomes numbers",
    f"The same matrix goes into K-Means, K-Medoids and Agglomerative (Ward), so the comparison is fair "
    f"(random seed {s['seed']}).",
)
n_feat = int(info.get("n_features", s["pca_components"] + 2))
n_train = int(info.get("n_training_comments", n_clust))
emb_dim = _embedding_dim()
common.flow([
    (str(emb_dim) if emb_dim else "Embedding", f"numbers per comment from {s['embedding_model']}"),
    ("Centre", f"subtract the average of each language and each video (groups of {s['min_group_size']}+)"),
    (str(s["pca_components"]), "PCA dimensions"),
    (f"+{n_feat - int(s['pca_components'])}", f"indicator features (positive, negative), weight {s['sentiment_weight']}"),
    (f"{common.fmt_int(n_train)} × {n_feat}", f"matrix, k = {s['n_clusters']} clusters"),
])
common.info_cards([
    ("Embeddings", "One multilingual model puts Amharic and English comments in one shared space. No supervised "
                   "fine-tuning, so the method stays unsupervised."),
    ("Centring", "Raw embeddings group comments mainly by language and topic. Subtracting the language and video "
                 f"averages keeps the differences inside a group (tone, opinion). Groups under {s['min_group_size']} "
                 "comments are not centred."),
    ("PCA", "In very high dimensions all distances become almost equal, which hurts clustering."),
    ("Indicator features", "Log-scaled counts of positive and negative words and emojis, standardised and given "
                           f"weight {s['sentiment_weight']} (fixed before any result was seen). They are counts, "
                           "not labels."),
], numbered=False)

abl_idx = abl.set_index("variant")
if {"emb_raw", "emb_centered", "emb_centered_sent"} <= set(abl_idx.index):
    st.markdown("**Does centring work?**", help="NMI between the clusters and the comment's language. "
                "Lower is better here: the clusters should not simply copy the language.")
    common.kpi_cards([
        ("Raw embeddings", common.fmt_num(abl_idx.loc["emb_raw", "nmi_with_language"]), "NMI with language",
         common.GLOSSARY["nmi"]),
        ("After centring", common.fmt_num(abl_idx.loc["emb_centered", "nmi_with_language"]), "lower = less language-driven",
         common.GLOSSARY["nmi"]),
        ("+ indicator features", common.fmt_num(abl_idx.loc["emb_centered_sent", "nmi_with_language"]),
         "clusters no longer split Amharic from English", common.GLOSSARY["nmi"]),
    ])
common.callout(
    "The cluster with the highest net score of indicators is called positive, the lowest negative, the other "
    "neutral. This uses the same indicators as the features, so it is not an independent check; our hand "
    "labels are.",
    kind="note", title="How the clusters get their names",
)

# --------------------------------------------------------------------------- #
# 7. Limitations
# --------------------------------------------------------------------------- #
common.section("7. Limitations", "What the clusters cannot capture, and why the numbers describe this sample only.")

mk = mapping[mapping["algorithm"] == main_alg].copy()
mk["none_pct"] = 100 * mk["share_no_indicator"]
mk["Cluster"] = mk["sentiment"].str.capitalize() + " (cluster " + mk["cluster"].astype(int).astype(str) + ")"
mk["s_order"] = mk["sentiment"].map({k: i for i, k in enumerate(common.SENTIMENT_ORDER)})

neu = mk.loc[mk["sentiment"] == "neutral"]
sent_of = common.cluster_sentiment(main_alg)
conf_named = conf.copy()
conf_named["cluster_sentiment"] = conf_named["cluster"].astype(int).map(sent_of)
neg_chips = None
neg_where = "Many hand-labelled negative comments miss the negative cluster"
if "negative" in conf_named.columns:
    neg_total = int(conf_named["negative"].sum())
    neg_in = {r["cluster_sentiment"]: int(r["negative"]) for r in conf_named.to_dict("records")}
    neg_chips = [("labelled negative", common.fmt_int(neg_total)),
                 ("in negative cluster", common.fmt_int(neg_in.get("negative", 0))),
                 ("in neutral cluster", common.fmt_int(neg_in.get("neutral", 0)))]
    if neg_in.get("neutral", 0) > neg_total / 2:
        neg_where = "Most hand-labelled negative comments land in the neutral cluster"
wl_chips = None
if len(neu):
    wl_chips = [("neutral cluster with no indicator", common.fmt_pct(neu.iloc[0]["share_no_indicator"]))]

src = by_src.copy()
src_total = float(src["comments"].sum())
off = src.loc[src["source_type"] == "official"]
bias_chips = None
if len(off):
    o = off.iloc[0]
    bias_chips = [("from official channels", common.fmt_pct(o["comments"] / src_total)),
                  ("positive there", f"{float(o['positive']):.1f}%"), ("negative there", f"{float(o['negative']):.1f}%")]

common.info_cards([
    ("Word-list coverage",
     "The clusters largely follow the sentiment indicators, so they cannot be better than the word list. Many "
     "complaints use no list word (invented: \"There is no network in our area for three days.\"); the Amharic "
     "ውድ (expensive) also means \"dear\", so it was left out.", wl_chips),
    ("Negatives are missed",
     f"{neg_where} of {main_label}: angry questions and "
     "negation inside an Amharic verb are not seen by the simple rules.", neg_chips),
    ("Sarcasm and mixed sentiment",
     "Invented: \"Wow, amazing network - I only lost signal five times today.\" Positive words can say something "
     "negative, and a comment with praise and criticism can belong to only one cluster.",
     [("skipped labels", common.fmt_int(skip["comments"]))] if skip is not None else None),
    ("Low filter recall", "The relevance filter keeps mainly comments that name the institute or a service, so "
                          "short emotional replies are more often lost (section 3).",
     [("estimated recall", common.fmt_pct(recall["value"]))] if recall is not None else None),
    ("Code-mixing and context", "The Amharic word list cannot match Amharic in Latin letters, and each comment is "
                                "read alone, without its video or the comment it answers."),
    ("Selection bias", "The institute's own channels had no comment cap and dominate the sample. Comments under "
                       "promotions and prize draws tend to be positive, and owners can hide complaints.",
     bias_chips),
])

cov_chart = (
    alt.Chart(mk)
    .mark_bar()
    .encode(
        y=alt.Y("Cluster:N", sort=alt.EncodingSortField("s_order", order="ascending"), title=None),
        x=alt.X("none_pct:Q", title="No sentiment word or emoji (%)",
                scale=alt.Scale(domain=[0, 120], nice=False), axis=alt.Axis(values=[0, 25, 50, 75, 100])),
        color=common.sentiment_color(legend=False),
        tooltip=[alt.Tooltip("Cluster:N"), alt.Tooltip("comments:Q", title="Comments in cluster", format=","),
                 alt.Tooltip("none_pct:Q", title="No indicator (%)", format=".2f")],
    )
)
cov_text = cov_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(text=alt.Text("none_pct:Q", format=".1f"))
common.show_chart((cov_chart + cov_text).properties(
    height=common.rows_height(len(mk)), title=f"No sentiment indicator ({main_label} clusters)"))

src_names = {"official": "Official channels", "media": "Media channels", "other": "Other (search)"}
src["Source"] = src["source_type"].map(lambda x: src_names.get(x, x))
src_melt = src.melt(id_vars=["Source", "comments"], value_vars=common.SENTIMENT_ORDER,
                    var_name="sentiment", value_name="pct")
src_melt["s_order"] = src_melt["sentiment"].map({k: i for i, k in enumerate(common.SENTIMENT_ORDER)})
src_chart = (
    alt.Chart(src_melt)
    .mark_bar()
    .encode(
        y=alt.Y("Source:N", sort=[src_names[k] for k in ["official", "media", "other"]], title=None),
        x=alt.X("pct:Q", stack="zero", title="Share of the source's comments (%)", scale=alt.Scale(domain=[0, 100])),
        color=common.sentiment_color(),
        order=alt.Order("s_order:Q"),
        tooltip=[alt.Tooltip("Source:N"), alt.Tooltip("sentiment:N", title="Cluster sentiment"),
                 alt.Tooltip("pct:Q", title="Percent"), alt.Tooltip("comments:Q", title="Comments in source", format=",")],
    )
    .properties(height=common.rows_height(len(src), per_row=40), title=f"Cluster sentiment by source ({main_label})")
)
common.show_chart(src_chart)

a_row = assoc.loc[assoc["by"] == "source_type"]
assoc_txt = ""
if len(a_row):
    a = a_row.iloc[0]
    p_txt = "p < 0.001" if float(a["p_value"]) < 0.001 else f"p = {common.fmt_num(a['p_value'], 3)}"
    assoc_txt = (f" The link between source type and cluster sentiment is clear but weak "
                 f"(chi-square {p_txt}, Cramér's V = {common.fmt_num(a['cramers_v'])}).")
common.callout(
    f"The percentages in this app describe **this collected sample of YouTube comments**, not what all "
    f"Ethiopians think of {institute}. Because most negative comments fall into the neutral cluster, the "
    f"cluster shares also **under-estimate** negative opinion.{assoc_txt}",
    kind="info",
    title="Read the numbers with care",
)

common.terms_expander(
    ["precision", "recall", "indicator", "embedding", "centring", "pca", "nmi", "cramers_v"],
    extra=[("Code-mixed", "a comment that mixes two scripts or two languages."),
           ("Missed share", "of the checked comments the filter removed, the share that was about the institute.")],
)
common.page_footer()
