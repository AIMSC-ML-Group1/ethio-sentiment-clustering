"""Overview page: what the project did, the pipeline, the headline numbers and the key findings.

Every result number is read from app/data via common.py helpers; nothing is typed in.
"""
from __future__ import annotations

import common

cfg = common.settings()
institute = str(cfg.get("institute", "Ethio Telecom"))
k = int(cfg["n_clusters"])
n_pca = int(cfg["pca_components"])
main_alg = str(cfg.get("main_algorithm", "kmeans"))
main_label = common.ALGORITHM_LABELS[main_alg]
n_sample = int(cfg.get("annotation_sample_size", 0))
TEAM_SIZE = 3  # three team members labelled an equal share each

counts = common.cleaning_counts()
n_clustered = common.n_clustered(main_alg)

m = common.metric_row(main_alg)
n_labelled = int(m["n_labelled"])
acc = float(m["accuracy_indicator_mapping"])
base = float(m["majority_baseline_accuracy"])

agree = common.table("algorithm_agreement").set_index("algorithm")
ari_km_ag = float(agree.loc["kmeans", "agglomerative"])
kmed_pair = [float(agree.loc["kmeans", "kmedoids"]), float(agree.loc["kmedoids", "agglomerative"])]
kmed_range = f"{common.fmt_num(min(kmed_pair), 3)} to {common.fmt_num(max(kmed_pair), 3)}"

abl = common.table("ablation").set_index("variant")
nmi_lang_raw = float(abl.loc["emb_raw", "nmi_with_language"])
nmi_lang_final = float(abl.loc["emb_centered_sent", "nmi_with_language"])
n_extra = int(abl.loc["emb_centered_sent", "n_features"]) - n_pca

NMI_LANGUAGE = ("how much knowing the cluster tells you about the comment's language "
                "(0 = nothing, 1 = everything).")

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
common.hero(
    f"Sentiment clustering of {institute} YouTube comments",
    f"Can unsupervised clustering sort {common.fmt_int(n_clustered)} Amharic and English comments "
    "into positive, neutral and negative groups, without any labels to learn from?",
    eyebrow="AIMSC ML Group 1 · Unsupervised learning",
)

# --------------------------------------------------------------------------- #
# What we did
# --------------------------------------------------------------------------- #
common.section("What we did")
common.callout(
    f"We focused on one institute, **{institute}**, and kept only comments about the institute itself "
    "(its network, prices, services, staff), not about the content of the videos. We turned each comment "
    f"into numbers, grouped the comments with three clustering algorithms ({main_label}, K-Medoids and "
    f"Agglomerative), and checked the groups against {common.fmt_int(n_sample)} comments that our team "
    f"labelled by hand ({common.fmt_int(n_sample // TEAM_SIZE)} each).",
    kind="info",
)

# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
common.section("From raw comments to three groups",
               "Each box is one step of the pipeline; the numbers are comment counts.")
common.flow([
    (common.fmt_int(counts["raw"]), "raw comments collected with the YouTube API"),
    (common.fmt_int(counts["clean"]), f"left after removing spam, duplicates and comments not about {institute}"),
    (common.fmt_int(n_clustered), "Amharic and English comments clustered"),
    ("Embedding", "each comment becomes numbers that capture its meaning; language and video averages are "
                  "removed (centring)"),
    (f"PCA {n_pca}", f"keep {n_pca} main directions, plus {n_extra} sentiment-indicator features"),
    (f"k = {k}", f"three algorithms each make {k} groups, named by their sentiment words"),
])

# --------------------------------------------------------------------------- #
# Headline numbers
# --------------------------------------------------------------------------- #
common.section(
    "Headline results",
    f"{main_label} groups compared with {common.fmt_int(n_labelled)} usable hand-labelled comments. "
    "Hover a card for what the measure means.",
)
common.kpi_cards([
    ("Accuracy", common.fmt_pct(acc),
     f"vs {common.fmt_pct(base)} majority baseline ({100 * (acc - base):+.1f} points)",
     common.GLOSSARY["accuracy"]),
    ("ARI with labels", common.fmt_num(m["ari"], 3), "0 = chance, 1 = identical", common.GLOSSARY["ari"]),
    ("NMI with labels", common.fmt_num(m["nmi"], 3), "0 = nothing shared, 1 = identical", common.GLOSSARY["nmi"]),
    ("Silhouette", common.fmt_num(m["silhouette"], 3), "-1 to 1, higher = better separated",
     common.GLOSSARY["silhouette"]),
    ("Algorithm agreement", common.fmt_num(ari_km_ag, 3), "ARI, K-Means vs Agglomerative",
     common.GLOSSARY["ari"]),
])

# --------------------------------------------------------------------------- #
# Key findings
# --------------------------------------------------------------------------- #
common.section("Three key findings")
common.info_cards([
    (
        "The three algorithms find almost the same groups",
        "K-Means and Agglomerative are nearly identical and K-Medoids differs only a little, "
        "so the groups are not an accident of one method.",
        [("K-Means vs Agglomerative", common.fmt_num(ari_km_ag, 3)), ("K-Medoids vs others", kmed_range)],
    ),
    (
        "Centring is needed",
        "With raw embeddings the clusters mostly split Amharic from English. After centring by language "
        "and video, language says almost nothing about the cluster.",
        [("Language NMI, raw", common.fmt_num(nmi_lang_raw, 3)),
         ("final", common.fmt_num(nmi_lang_final, 3))],
    ),
    (
        "Weak agreement with sentiment",
        "The clusters follow the sentiment indicator words, and many negative comments use none of them, "
        "so the groups match our labels only a little better than always guessing the most common label.",
        [("ARI", common.fmt_num(m["ari"], 3)), ("Accuracy", common.fmt_pct(acc)),
         ("Baseline", common.fmt_pct(base))],
    ),
])
common.callout(
    "Our labels come from the three team members, one person per comment, so they are a reference, "
    "not a perfect truth.",
    kind="note",
)

# --------------------------------------------------------------------------- #
# Explore
# --------------------------------------------------------------------------- #
common.section("Explore the app")
common.explore_links([
    ("views/results.py", "Results", ":material/bar_chart:",
     "Quality scores of the three algorithms, the comparison with our labels, the ablation study and scalability."),
    ("views/clusters.py", "Clusters", ":material/bubble_chart:",
     "What is inside each group: sizes, typical words, aspects and languages."),
    ("views/try_comment.py", "Try a comment", ":material/edit_note:",
     "Type your own comment and see which group the model puts it in."),
    ("views/method.py", "Method & limitations", ":material/rule:",
     "Each step of the pipeline in detail, and what the project cannot claim."),
    ("views/about.py", "About", ":material/info:", "The team and where the numbers come from."),
])

common.terms_expander(
    ["embedding", "centring", "pca", "indicator", "kmeans", "kmedoids", "agglomerative",
     "ari", "nmi", "silhouette", "accuracy", "baseline"],
    extra=[("Language NMI", NMI_LANGUAGE)],
)

common.page_footer()
