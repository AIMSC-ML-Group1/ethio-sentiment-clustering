"""About: the project, the team, the data and privacy, and where the app's numbers come from."""
from __future__ import annotations

import streamlit as st

import common

cfg = common.settings()
info = common.inference_info()
counts = common.cleaning_counts()
n_clustered = common.n_clustered(cfg["main_algorithm"])
consistency = info["consistency"]
verification = info["verification"]

common.hero(
    "About this project",
    f"Unsupervised sentiment clustering of {cfg['platform']} comments about **{cfg['institute']}**, "
    "written in Amharic and English.",
    eyebrow="AIMSC ML Group 1",
)

common.callout(
    f"We focused on one institute, **{cfg['institute']}**, and kept only comments about the institute itself "
    "(its network, prices, services, staff), not about the content of the videos. The comments were then "
    f"grouped into {cfg['n_clusters']} clusters without using any labels.",
    title="The project in short",
)

# --------------------------------------------------------------------------- #
common.section("Team")
common.info_cards(
    [
        ("AIMSC ML Group 1", "Abel Marie · Ahmed Hibet · Amanuel Fentahun"),
        ("Addis Ababa University",
         "College of Technology and Built Environment · Machine Learning course, 2026-27, Semester I"),
    ],
    numbered=False,
)

# --------------------------------------------------------------------------- #
common.section("The data", f"Public {cfg['platform']} comments, collected on **2 December 2026** "
                           "with the official YouTube Data API v3.")
common.flow([
    (common.fmt_int(counts["raw"]), "raw comments collected"),
    (common.fmt_int(counts["clean"]), "clean comments about the institute"),
    (common.fmt_int(n_clustered), "Amharic and English comments clustered"),
])
common.callout(
    "The comments are **personal data** of YouTube users. YouTube's API policies require stored comment text "
    "to be refreshed or deleted after 30 days, and data that identifies users must not be stored without "
    "consent, so the dataset is **not published**. Author names and channel IDs were never stored. "
    "This app shows **aggregate results only**: no real comment, comment ID, video ID or author name. "
    "Example comments in the app are invented.",
    kind="note",
    title="Data availability and privacy",
)

# --------------------------------------------------------------------------- #
common.section(
    "The model behind the app",
    f"Each comment becomes a sentence embedding from **{cfg['embedding_model']}**, a free multilingual "
    "model that reads Amharic and English. It runs on the CPU.",
)
common.flow([
    ("Embed", "turn the comment into a sentence embedding"),
    (str(cfg["pca_components"]), "numbers kept by the saved PCA"),
    (f"+{len(info['sentiment_features'])}", "sentiment-indicator features added"),
    (str(cfg["n_clusters"]), "saved K-Means clusters: the nearest one wins"),
])
common.kpi_cards([
    ("Training comments re-checked", common.fmt_int(consistency["n_comments"]),
     "sent through the app's own path"),
    ("Same cluster as K-Means", common.fmt_pct(consistency["share_same_cluster"], 2),
     "without video centring", common.GLOSSARY["centring"]),
    ("Agreement (ARI)", common.fmt_num(consistency["ari"]),
     "app path vs. real result", common.GLOSSARY["ari"]),
])
st.caption(
    "A new comment has no video, so the app skips the video-centring step. "
    "The cards above show what that costs."
)

# --------------------------------------------------------------------------- #
common.section(
    "Where the numbers come from",
    "Every result number in this app is read at runtime from the project's own result files; "
    "none is typed into a page.",
)
common.info_cards([
    ("Aggregate result tables",
     "Counts, quality scores, cluster sizes and top words from the final pipeline run. Only aggregates are "
     "kept: no comment text, comment ID, video ID, channel ID or author name."),
    ("Saved model parameters",
     "What is needed to place a new comment in a cluster: the language averages, the PCA, the scaling of the "
     "indicator features and the K-Means centres, checked against the pipeline's own features."),
])
if verification["reproduces_features_npy"]:
    common.callout(
        "The exported parameters reproduce the pipeline's features to within float32 rounding "
        f"(largest difference **{verification['max_abs_difference']:.1e}**, "
        f"allowed {verification['atol']:.0e}).",
        kind="good",
        title="Reproduction check passed",
    )
else:
    common.callout("The exported parameters did not pass the reproduction check.", kind="bad")

common.terms_expander(["embedding", "pca", "indicator", "kmeans", "centring", "ari"])

common.page_footer()
