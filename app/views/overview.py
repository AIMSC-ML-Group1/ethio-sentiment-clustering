"""Overview page: the problem, the one-institute rule, the pipeline and the three headline results.

Every result number is read from app/data via common.py helpers; nothing is typed in.
"""
from __future__ import annotations

import html

import streamlit as st

import common

cfg = common.settings()
institute = str(cfg.get("institute", "Ethio Telecom"))
k = int(cfg["n_clusters"])
n_pca = int(cfg["pca_components"])
main_alg = str(cfg.get("main_algorithm", "kmeans"))

counts = common.cleaning_counts()
n_clustered = common.n_clustered(main_alg)

st.title(f"Grouping YouTube comments about {institute} by sentiment")

# --------------------------------------------------------------------------- #
# The problem
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
People write thousands of comments about {institute} on YouTube, in Amharic and in English.
Reading them all by hand is slow, and nobody has labelled them as positive, negative or neutral.
We asked: **can a computer group these comments by sentiment on its own, without any labels to
learn from** (unsupervised clustering)? We then checked the groups against a small set of labelled
comments. Those labels were first drafted by an AI assistant, then checked by the three team members,
who changed none of them.
"""
)

st.info(
    f"""
**The instructor's rule: one institute.** Dr Fantahun added one rule to the assignment: all comments
must come from **one institute** and must be **about the institute itself**, not about the content of
the video (for example, not about the singer in an advert or the news story). Our group chose
**{institute}**, the national telecom operator, because almost everyone in Ethiopia uses its services
and has an opinion about its network, prices, customer service and telebirr.
""",
    icon=":material/rule:",
)

# --------------------------------------------------------------------------- #
# Pipeline flow
# --------------------------------------------------------------------------- #
st.header("From raw comments to three groups")

alg_names = ", ".join(common.ALGORITHM_LABELS[a] for a in common.ALGORITHM_ORDER)
steps = [
    (common.fmt_int(counts["raw"]), "raw comments collected with the YouTube API"),
    (common.fmt_int(counts["clean"]),
     f"left after cleaning: no spam or duplicates, and about {institute} itself (keyword rule)"),
    (common.fmt_int(n_clustered), "Amharic and English comments that were clustered"),
    ("Embedding", "each comment becomes a sentence embedding (meaning as numbers)"),
    ("Centring", "remove the average of each language and each video"),
    (f"PCA {n_pca}", f"keep the {n_pca} most important directions, plus 2 sentiment-indicator features"),
    (f"k = {k}", f"three algorithms ({alg_names}) each make {k} groups"),
]
parts = []
for i, (big, text) in enumerate(steps):
    if i:
        parts.append('<div class="arrow">→</div>')
    parts.append(f'<div class="step"><b>{html.escape(big)}</b>{html.escape(text)}</div>')
st.html('<div class="ethio-flow">' + "".join(parts) + "</div>")

st.caption(common.GLOSSARY["embedding"])
st.caption(common.GLOSSARY["centring"])
st.caption(common.GLOSSARY["pca"])
st.caption(common.GLOSSARY["indicator"])
st.caption(common.GLOSSARY["kmeans"])
st.caption(common.GLOSSARY["kmedoids"])
st.caption(common.GLOSSARY["agglomerative"])
st.caption(
    "The groups are then named positive, negative or neutral from the sentiment words and emojis they "
    "contain, and compared with the AI-drafted labels that the team reviewed."
)

# --------------------------------------------------------------------------- #
# Headline results
# --------------------------------------------------------------------------- #
st.header("Three main findings")

# (a) The three algorithms agree
agree = common.table("algorithm_agreement").set_index("algorithm")
ari_km_ag = float(agree.loc["kmeans", "agglomerative"])
ari_km_kmed = float(agree.loc["kmeans", "kmedoids"])
ari_kmed_ag = float(agree.loc["kmedoids", "agglomerative"])

st.subheader("1. The three algorithms find almost the same groups")
st.markdown(
    "K-Means and Agglomerative clustering are nearly identical, and K-Medoids differs only a little, "
    "so the groups are not an accident of one method."
)
c1, c2 = st.columns(2)
c1.metric("K-Means vs Agglomerative (ARI)", common.fmt_num(ari_km_ag), help=common.GLOSSARY["ari"])
c2.metric("K-Medoids vs the other two (ARI)",
          f"{common.fmt_num(min(ari_km_kmed, ari_kmed_ag))} – {common.fmt_num(max(ari_km_kmed, ari_kmed_ag))}",
          help=common.GLOSSARY["ari"])
common.explain("ari")

# (b) Centring is needed
abl = common.table("ablation").set_index("variant")
nmi_raw = float(abl.loc["emb_raw", "nmi_with_language"])
nmi_final = float(abl.loc["emb_centered_sent", "nmi_with_language"])

st.subheader("2. Without centring, the groups just follow language")
st.markdown(
    "With raw embeddings the clusters mostly separate Amharic from English comments; after centring by "
    "language and video, language says almost nothing about the cluster. Below, NMI measures the link "
    "between the cluster and the comment's language, first with raw embeddings, then with the final features."
)
c1, c2 = st.columns(2)
NMI_LANGUAGE = ("NMI (Normalised Mutual Information): how much knowing the cluster tells you about another "
                "grouping, here the comment's language (0 = nothing, 1 = everything).")
c1.metric("Language link, raw (NMI)", common.fmt_num(nmi_raw), help=NMI_LANGUAGE)
c2.metric("Language link, final (NMI)", common.fmt_num(nmi_final, 3),
          delta=common.fmt_num(nmi_final - nmi_raw, 3), delta_color="off", help=NMI_LANGUAGE)
st.caption(NMI_LANGUAGE)
st.caption(common.GLOSSARY["ablation"] + " Full table on the Results page.")

# (c) Weak agreement with the reviewed AI-drafted labels
m = common.metric_row(main_alg)
n_labelled = int(m["n_labelled"])
acc = float(m["accuracy_indicator_mapping"])
base = float(m["majority_baseline_accuracy"])

st.subheader("3. Agreement with the reviewed labels is weak")
st.markdown(
    f"On the {common.fmt_int(n_labelled)} usable labelled comments, the "
    f"{common.ALGORITHM_LABELS[main_alg]} groups match the sentiment labels only a little better than "
    "always guessing the most common label - the groups mainly follow the word list, and many negative "
    "comments use none of its words. The labels were first drafted by an AI assistant, then checked by "
    "the three team members (they changed none), so they are a reference, not a perfect truth."
)
c1, c2 = st.columns(2)
c1.metric("ARI with labels", common.fmt_num(m["ari"], 3), help=common.GLOSSARY["ari"])
c2.metric("NMI with labels", common.fmt_num(m["nmi"], 3), help=common.GLOSSARY["nmi"])
c1, c2 = st.columns(2)
c1.metric("Accuracy", common.fmt_pct(acc), delta=f"{100 * (acc - base):+.1f} points vs baseline",
          delta_color="off", help=common.GLOSSARY["accuracy"])
c2.metric("Majority baseline", common.fmt_pct(base), help=common.GLOSSARY["baseline"])
common.explain("accuracy")
common.explain("baseline")

# --------------------------------------------------------------------------- #
# How to read this app
# --------------------------------------------------------------------------- #
st.header("How to read this app")
st.markdown(
    """
- **Results** - quality scores of the three algorithms, the comparison with the reviewed labels, the ablation study
  and how the running time grows with more comments.
- **Clusters** - what is inside each group: sizes, typical words, topics and languages.
- **Try a comment** - type your own comment and see which group the model puts it in, and which words it noticed.
- **Method & limitations** - each step of the pipeline in more detail, and what the project cannot claim.
- **About** - the team, the course and the instructor.
"""
)

common.page_footer()
