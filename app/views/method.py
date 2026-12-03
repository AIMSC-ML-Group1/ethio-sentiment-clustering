"""Method & limitations: how the data was collected, cleaned, filtered and
labelled, how the features were built, and what the method cannot do.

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
GREY = "#B9C4C5"


# Short chart labels for the cleaning rules (phone width); the full names are in the table below the chart.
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
    """'4b. written by the channel owner (...)' -> '4b. owner replies' (the full rule is shown in the table)."""
    key = str(step).split(".")[0].strip()
    return _STEP_SHORT.get(key, re.sub(r"\s*\(.*\)\s*$", "", str(step)).strip())


@st.cache_data(show_spinner=False)
def _embedding_dim() -> int | None:
    """Length of one sentence embedding, read from the exported PCA projection (rows = embedding size)."""
    try:
        with np.load(Path(__file__).resolve().parents[1] / "artifacts" / "inference.npz", allow_pickle=False) as z:
            return int(z["projection"].shape[0])
    except Exception:
        return None


def _lang(code: str) -> str:
    return common.LANGUAGE_LABELS.get(code, code)


def _approx(share: float) -> str:
    """0.8733 -> 'about 9 in 10'; 0.3861 -> 'about 4 in 10'."""
    n = int(round(10 * float(share)))
    return f"about {n} in 10"


s = common.settings()
info = common.inference_info()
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

st.title("Method & limitations")
st.markdown(
    "How the comments were collected, cleaned and checked, how each comment was turned into numbers, "
    "and - just as important - what this method **cannot** do. The written report gives the full details."
)

# --------------------------------------------------------------------------- #
# 1. Data collection
# --------------------------------------------------------------------------- #
st.header("1. Data collection")
st.markdown(
    f"""
- **Platform:** {s['platform']} only, through the official **YouTube Data API v3** (public comments only).
- **Where the videos came from:**
  - the institute's **two official channels** (every upload with at least one comment);
  - **four Ethiopian media channels** (only videos whose title names the institute);
  - **YouTube search** in Amharic and English (again, only videos whose title names the institute).
- **Replies** under comments were kept, because under complaint videos they also discuss the institute.
- **When:** the final collection ran on **2 December 2026**, in several rounds on the same day.
- **Raw size:** {common.fmt_int(counts['raw'])} comments.
- **Privacy:** author names and author channel IDs were never stored. YouTube's rules say stored comment text must be
  refreshed or deleted after 30 days, so the dataset is not published.
"""
)
st.caption(
    "Why only YouTube? Reading public Facebook Page comments needs business verification and app review, "
    "and Telegram's terms forbid collecting its data to build machine-learning models."
)

# --------------------------------------------------------------------------- #
# 2. Cleaning
# --------------------------------------------------------------------------- #
st.header("2. Cleaning")
st.markdown(
    "Seven rules run in a fixed order. Each removed comment is counted once, under the **first** rule that "
    "removed it. The original file is never changed."
)

about_clean = counts["clean"]
lang_counts = dict(zip(lang["language"], lang["comments"]))
am_en = int(sum(lang_counts.get(c, 0) for c in s.get("languages", ["am", "en"])))
before_rule6 = int(clean_rep["remaining"].iloc[-2])
st.html(
    f"""
<div class="ethio-flow">
  <div class="step"><b>{common.fmt_int(counts['raw'])}</b>raw comments</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>{common.fmt_int(before_rule6)}</b>after cleaning rules 1-5 (empty, no content, spam,
    the institute's own replies, duplicates)</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>{common.fmt_int(about_clean)}</b>about Ethio Telecom (relevance filter)</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>{common.fmt_int(n_clust)}</b>Amharic + English comments clustered</div>
</div>
"""
)

steps = clean_rep.iloc[1:].copy()
steps["step_short"] = steps["step"].map(_short_step)
steps["order"] = range(len(steps))
cleaning_chart = (
    alt.Chart(steps)
    .mark_bar(color=TEAL)
    .encode(
        y=alt.Y("step_short:N", sort=alt.SortField("order"), title=None),
        x=alt.X("removed:Q", title="Comments removed",
                scale=alt.Scale(domainMax=float(steps["removed"].max()) * 1.2)),
        tooltip=[alt.Tooltip("step:N", title="Rule"),
                 alt.Tooltip("removed:Q", title="Removed", format=","),
                 alt.Tooltip("remaining:Q", title="Remaining", format=",")],
    )
)
cleaning_labels = cleaning_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(
    text=alt.Text("removed:Q", format=",")
)
common.show_chart((cleaning_chart + cleaning_labels).properties(height=34 * len(steps), title="Comments removed by each rule"))

with st.expander("Cleaning table (all rules)"):
    st.dataframe(
        clean_rep.rename(columns={"step": "Rule", "removed": "Removed", "remaining": "Remaining"}),
        hide_index=True,
        width="stretch",
    )
st.markdown(
    "- **Rule 4b** removes answers written by the channel owner - for example the institute's customer service "
    "replying *\"Dear customer...\"*. That is the institute speaking, not an opinion about it.\n"
    "- **Rule 5** keeps each repeated text only once, so short repeated praise counts once.\n"
    "- **Emoji-only comments are kept**: a heart or an angry face carries sentiment."
)

# --------------------------------------------------------------------------- #
# 3. Relevance filter
# --------------------------------------------------------------------------- #
st.header("3. The relevance filter: is the comment about the institute?")
st.markdown(
    "The instructor's rule: every comment must be about the one chosen institute. We used a **transparent "
    "keyword rule**. A comment is kept if it:\n"
    "1. **names** the institute or one of its products (Ethio Telecom, Tele, telebirr, ...), or\n"
    "2. names a **service** it sells (network, internet, package, SIM, data, customer service, ...) - all "
    "collected videos are about the institute, so here these words mean Ethio Telecom, or\n"
    "3. on the **official channels only**, **speaks to** the institute (\"your\", \"keep it up\", the Amharic "
    "*-ችሁ* ending).\n\n"
    "A trained classifier would need labelled examples and break the unsupervised design; a keyword rule can be "
    "checked by anyone."
)

rel_idx = {str(m).split(" (")[0].strip().lower(): r for m, r in zip(rel["measure"], rel.to_dict("records"))}
prec = rel_idx.get("precision")
missed = rel_idx.get("missed share")
recall = rel_idx.get("estimated recall")
removed_rule6 = int(clean_rep["removed"].iloc[-1])

c1, c2 = st.columns(2)
if prec is not None:
    c1.metric("Precision", common.fmt_pct(prec["value"]), help=common.GLOSSARY["precision"])
if recall is not None:
    c2.metric("Estimated recall", common.fmt_pct(recall["value"]), help=common.GLOSSARY["recall"])
common.explain("precision")
common.explain("recall")

if prec is not None and missed is not None and recall is not None:
    st.markdown(
        f"""
**What this means in plain words**

- **Precision is acceptable.** We hand-checked {common.fmt_int(prec['checked'])} kept comments:
  {common.fmt_int(prec['yes'])} were really about Ethio Telecom ({_approx(prec['value'])}). The rest passed
  only because they contain a matching word.
- **Recall is low - a strong limitation.** We also checked {common.fmt_int(missed['checked'])} *removed*
  comments: {common.fmt_int(missed['yes'])} were about the institute after all. Because the filter removed far
  more comments ({common.fmt_int(removed_rule6)}) than it kept ({common.fmt_int(about_clean)}), it probably
  keeps only {_approx(recall['value'])} of all comments about the institute.
- **Who is missed?** Comments that talk about the institute without naming it or a service - for example an
  invented reply such as *"They took my money again and nobody answers."* So the dataset leans towards
  comments that name the institute, and short emotional comments are more often lost.
"""
    )
    p, m = float(prec["value"]), float(missed["value"])
    margin = 1.96 * math.sqrt(m * (1 - m) / float(missed["checked"]))
    st.caption(
        f"How recall is estimated: recall = (kept x precision) / (kept x precision + removed x missed share) = "
        f"({common.fmt_int(about_clean)} x {common.fmt_num(p)}) / ({common.fmt_int(about_clean)} x "
        f"{common.fmt_num(p)} + {common.fmt_int(removed_rule6)} x {common.fmt_num(m, 2)}) = "
        f"{common.fmt_num(recall['value'])}. The estimate is rough: the missed share comes from only "
        f"{common.fmt_int(missed['checked'])} comments, so its 95% margin is about "
        f"+/-{round(100 * margin):.0f} percentage points."
    )

# --------------------------------------------------------------------------- #
# 4. Language identification
# --------------------------------------------------------------------------- #
st.header("4. Language identification and code-mixing")
st.markdown(
    "Short comments are hard for standard language detectors, so we used two simple rules: the **script** "
    "(Ethiopic letters mean Amharic; Latin letters mean English, Afaan Oromo or Amharic in Latin letters) and "
    "**common small words** (such as *ነው*, *the*, *fi*, *betam*). A comment is **code-mixed** when it mixes two "
    "scripts or two languages."
)

lang_long = lang.copy()
lang_long["Language"] = lang_long["language"].map(_lang)
lang_long["single"] = lang_long["comments"] - lang_long["code_mixed"]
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
                        scale=alt.Scale(domain=["One language", "Code-mixed"], range=[TEAL, "#E89B2D"])),
        order=alt.Order("k_order:Q"),
        tooltip=[alt.Tooltip("Language:N"), alt.Tooltip("Kind:N"), alt.Tooltip("n:Q", title="Comments", format=","),
                 alt.Tooltip("percent:Q", title="Share of all comments about the institute (%)")],
    )
    .properties(height=40 * len(lang), title="Detected language of the comments about the institute")
)
common.show_chart(lang_chart)

acc = float(lang_acc["accuracy"].iloc[0])
acc_n = int(lang_acc["checked"].iloc[0])
am_row = lang_long.loc[lang_long["language"] == "am"]
en_row = lang_long.loc[lang_long["language"] == "en"]
mix_txt = ""
if len(am_row) and len(en_row):
    mix_txt = (
        f" Code-mixing was found in {common.fmt_int(am_row['code_mixed'].iloc[0])} Amharic and "
        f"{common.fmt_int(en_row['code_mixed'].iloc[0])} English comments."
    )
st.markdown(
    f"- **Accuracy check:** the detected language was correct for **{common.fmt_pct(acc)}** of "
    f"{common.fmt_int(acc_n)} hand-checked comments. The main error is Amharic written in Latin letters taken "
    f"for another language. The check covers only comments detected as Amharic or English.\n"
    f"- **Only Amharic and English are clustered** ({common.fmt_int(n_clust)} comments), because the team must be "
    f"able to read a comment to check its cluster. {common.fmt_int(am_en - n_clust)} of the "
    f"{common.fmt_int(am_en)} Amharic and English comments had no word left after preprocessing. Amharic in "
    f"Latin letters, Afaan Oromo and undetermined comments stay in the dataset but are not analysed.\n"
    f"- **Code-mixing is a limitation.**{mix_txt} The Amharic word list cannot match Amharic written in Latin "
    f"letters, and the embedding model was trained mostly on standard text."
)

# --------------------------------------------------------------------------- #
# 5. Word-list coverage
# --------------------------------------------------------------------------- #
st.header("5. Word-list coverage")
common.explain("indicator")
mk = mapping[mapping["algorithm"] == main_alg].copy()
mk["none_pct"] = 100 * mk["share_no_indicator"]
mk["Cluster"] = mk["sentiment"].str.capitalize() + " (cluster " + mk["cluster"].astype(int).astype(str) + ")"
mk["s_order"] = mk["sentiment"].map({k: i for i, k in enumerate(common.SENTIMENT_ORDER)})
cov_chart = (
    alt.Chart(mk)
    .mark_bar()
    .encode(
        y=alt.Y("Cluster:N", sort=alt.EncodingSortField("s_order", order="ascending"), title=None),
        x=alt.X("none_pct:Q", title="Comments with no sentiment word or emoji (%)",
                scale=alt.Scale(domain=[0, 120], nice=False), axis=alt.Axis(values=[0, 25, 50, 75, 100])),
        color=common.sentiment_color(legend=False),
        tooltip=[alt.Tooltip("Cluster:N"), alt.Tooltip("comments:Q", title="Comments in cluster", format=","),
                 alt.Tooltip("none_pct:Q", title="No indicator (%)", format=".2f")],
    )
)
cov_text = cov_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(
    text=alt.Text("none_pct:Q", format=".2f")
)
common.show_chart((cov_chart + cov_text).properties(
    height=40 * len(mk), title=f"Share of each {main_label} cluster with no indicator (report Table 17)"))

neu = mk.loc[mk["sentiment"] == "neutral"]
if len(neu):
    nr = neu.iloc[0]
    st.markdown(
        f"In the neutral cluster ({common.fmt_int(nr['comments'])} of the {common.fmt_int(mk['comments'].sum())} "
        f"clustered comments), **{common.fmt_pct(nr['share_no_indicator'], 2)}** contain no word or emoji from the "
        "sentiment lists at all (report Table 17). The clusters largely follow these indicators, so **they cannot "
        "be better than the word list**. The list was first built on comments about news stories; people complain "
        "about a telecom company with other words."
    )

sent_of = common.cluster_sentiment(main_alg)
conf_named = conf.copy()
conf_named["cluster_sentiment"] = conf_named["cluster"].astype(int).map(sent_of)
if "negative" in conf_named.columns:
    neg_total = int(conf_named["negative"].sum())
    neg_in = {r["cluster_sentiment"]: int(r["negative"]) for r in conf_named.to_dict("records")}
    st.markdown(
        f"**What is missed.** Of the {common.fmt_int(neg_total)} hand-labelled **negative** comments, only "
        f"{common.fmt_int(neg_in.get('negative', 0))} landed in the negative cluster of {main_label}; "
        f"{common.fmt_int(neg_in.get('neutral', 0))} landed in the neutral cluster. Typical misses (invented "
        "examples):\n"
        "- *\"There is no network in our area for three days.\"* - no list word;\n"
        "- *\"It is expensive.\"* in Amharic uses *ውድ*, which also means \"dear\" (as in \"dear customer\"), "
        "so it was left out of the list;\n"
        "- angry questions such as *\"Why does my transfer always fail?\"*;\n"
        "- negation inside an Amharic verb, which the simple negation rule cannot see."
    )

# --------------------------------------------------------------------------- #
# 6. Sarcasm and mixed sentiment
# --------------------------------------------------------------------------- #
st.header("6. Sarcasm and mixed sentiment")
ann_idx = dict(zip(ann["label"], ann.to_dict("records")))
skip = ann_idx.get("skip")
skip_txt = ""
if skip is not None:
    skip_txt = (
        f" Annotators could mark unclear cases as *skip*; {common.fmt_int(skip['comments'])} of "
        f"{common.fmt_int(ann['comments'].sum())} labelled comments ({skip['percent']}%) were skipped, so the "
        "evaluation partly avoids the hardest cases."
    )
st.markdown(
    "- **Sarcasm:** positive words used to say something negative, e.g. the invented *\"Wow, amazing network - "
    "I only lost signal five times today.\"* The word list counts \"amazing\", and the embedding also mostly "
    "encodes the words, so such a comment can land in the positive cluster." + skip_txt + "\n"
    "- **Mixed sentiment:** praise and criticism in one comment, e.g. the invented *\"The new telebirr app is good, "
    "but the network in our town is still terrible.\"* A comment can belong to only one cluster, and the labelling "
    "guideline says \"choose the stronger sentiment\" - another annotator could choose differently.\n"
    "- **Context:** each comment is read alone, without its video or the comment it answers."
)

# --------------------------------------------------------------------------- #
# 7. Labels
# --------------------------------------------------------------------------- #
st.header("7. How the evaluation labels were made")
st.markdown(
    f"""
The labels are used **only to evaluate** the clusters, never to build them.

1. **Sample:** {common.fmt_int(s['annotation_sample_size'])} comments drawn at random from the clustered
   comments **before** clustering (seed {s['seed']}), in proportion to each source and language. The label file
   shows no cluster numbers ("blind" labelling).
2. **AI-drafted labels:** an AI assistant drafted every label in **two independent passes**. Where the passes
   disagreed, a third pass decided; a few comments missed by one pass were labelled by a third annotator.
3. **Team review:** the three team members reviewed every label, one third of the rows each. The reviewer of
   each row is recorded in the label file.
4. A separate check of {common.fmt_int(s['relevance_check_size'])} comments **removed** by the relevance filter
   was made the same way (Section 3 above).

The agreement between the two AI passes (agreement share and Cohen's kappa) is given in the written report
(Table 13).
"""
)
st.caption(
    "Important: two passes of a similar AI model can share the same mistakes (sarcasm, Amharic idioms, Amharic "
    "in Latin letters). The labels are therefore a reviewed reference, not an independent human gold standard."
)

ann3 = ann[ann["label"].isin(common.SENTIMENT_ORDER)].copy()
ann_chart = (
    alt.Chart(ann3)
    .mark_bar()
    .encode(
        y=alt.Y("label:N", sort=common.SENTIMENT_ORDER, title=None),
        x=alt.X("comments:Q", title="Labelled comments"),
        color=common.sentiment_color("label", legend=False),
        tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("comments:Q", title="Comments"),
                 alt.Tooltip("percent:Q", title="Percent")],
    )
)
ann_text = ann_chart.mark_text(align="left", dx=3, color=common.TEXT).encode(
    text=alt.Text("percent:Q", format=".1f")
)
common.show_chart((ann_chart + ann_text).properties(height=120, title="Reviewed labels in the sample (number, % shown)"))
if skip is not None:
    st.caption(f"Not shown: {common.fmt_int(skip['comments'])} comments marked *skip*.")

# --------------------------------------------------------------------------- #
# 8. Selection bias
# --------------------------------------------------------------------------- #
st.header("8. Selection bias: the official channels")
src = by_src.copy()
src_total = float(src["comments"].sum())
off = src.loc[src["source_type"] == "official"]
src_names = {"official": "Official channels", "media": "Media channels", "other": "Other channels (search)"}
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
    .properties(height=46 * len(src), title=f"Cluster sentiment by source type ({main_label})")
)
common.show_chart(src_chart)

if len(off):
    o = off.iloc[0]
    st.markdown(
        f"- **Official channels dominate:** {common.fmt_int(o['comments'])} of {common.fmt_int(src_total)} "
        f"clustered comments ({common.fmt_pct(o['comments'] / src_total)}) come from the institute's own channels, "
        "which had no comment cap.\n"
        f"- **They are more positive:** {o['positive']}% positive and {o['negative']}% negative there. Comments "
        "under the institute's own promotions and prize draws tend to be positive, and the channel owner can also "
        "hide or delete complaints.\n"
        "- **The institute's own replies were removed** (cleaning rule 4b), so customer-service answers do not "
        "count as opinions.\n"
        "- **Search ranking:** YouTube search returns what it ranks high, and the most-commented videos were taken "
        "first. YouTube commenters are also not typical of all customers."
    )
a_row = assoc.loc[assoc["by"] == "source_type"]
if len(a_row):
    a = a_row.iloc[0]
    p_txt = "p < 0.001" if float(a["p_value"]) < 0.001 else f"p = {common.fmt_num(a['p_value'], 3)}"
    st.markdown(
        f"The link between source type and cluster sentiment is statistically clear but weak "
        f"(chi-square {p_txt}, Cramér's V = {common.fmt_num(a['cramers_v'])})."
    )
    common.explain("cramers_v")
st.info(
    "So the percentages in this app describe **this collected sample of YouTube comments**, not what all "
    "Ethiopians think of Ethio Telecom. Because most negative comments fall into the neutral cluster, the cluster "
    "shares also **under-estimate** negative opinion."
)

# --------------------------------------------------------------------------- #
# 9. Representation design
# --------------------------------------------------------------------------- #
st.header("9. How a comment becomes numbers")
n_feat = int(info.get("n_features", s["pca_components"] + 2))
n_train = int(info.get("n_training_comments", n_clust))
emb_dim = _embedding_dim()
emb_txt = f"<b>{emb_dim}</b>numbers per comment" if emb_dim else "<b>embedding</b>one list of numbers per comment"
st.html(
    f"""
<div class="ethio-flow">
  <div class="step">{emb_txt} from <code>{s['embedding_model']}</code></div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>centre</b>subtract the average of each language and each video
    (groups of at least {s['min_group_size']} comments)</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>{s['pca_components']}</b>PCA dimensions</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>+2</b>indicator features (positive, negative), weight {s['sentiment_weight']}</div>
  <div class="arrow">&rarr;</div>
  <div class="step"><b>{common.fmt_int(n_train)} &times; {n_feat}</b>matrix, k = {s['n_clusters']} clusters</div>
</div>
"""
)
for term in ("embedding", "centring", "pca"):
    common.explain(term)
st.markdown(
    f"""
- **Embeddings:** one multilingual model puts Amharic and English comments in one shared space. Models that need
  supervised fine-tuning were rejected, because that would break the unsupervised rule.
- **Centring:** raw embeddings group comments mainly by language and topic. Subtracting the language and video
  averages keeps the differences *inside* a group (tone, opinion). Groups smaller than {s['min_group_size']}
  comments are not centred (their average is too noisy).
- **PCA:** in very high dimensions all distances become almost equal, which hurts clustering.
- **Indicator features:** counts of positive and negative words and emojis, log-scaled (a fifth heart adds less
  than the first) and standardised, then given weight {s['sentiment_weight']} (the embedding block has weight 1).
  The weight was fixed before any result was seen. They are counts, not labels, so the method stays unsupervised.
- **The same matrix** goes into K-Means, K-Medoids and Agglomerative (Ward), so the comparison is fair
  (random seed {s['seed']}).
"""
)

abl_idx = abl.set_index("variant")
if {"emb_raw", "emb_centered", "emb_centered_sent"} <= set(abl_idx.index):
    st.markdown(
        "**Does centring work?** The clusters' agreement with the comment's language (NMI) falls from "
        f"{common.fmt_num(abl_idx.loc['emb_raw', 'nmi_with_language'])} with raw embeddings to "
        f"{common.fmt_num(abl_idx.loc['emb_centered', 'nmi_with_language'])} after centring, and to "
        f"{common.fmt_num(abl_idx.loc['emb_centered_sent', 'nmi_with_language'])} with the indicator features "
        "added - the clusters no longer simply split Amharic from English."
    )
    common.explain("nmi")
st.caption(
    "Cluster names come from the indicators: the cluster with the highest net score (share of comments with more "
    "positive than negative indicators, minus the reverse) is called positive, the lowest negative, and the other "
    "neutral. This uses the same indicators as the features, so it is not an independent check - the hand labels are."
)

common.page_footer()
