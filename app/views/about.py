"""About: team, course, data policy, model and where the app's numbers come from."""
from __future__ import annotations

import streamlit as st

import common

cfg = common.settings()
info = common.inference_info()
counts = common.cleaning_counts()
n_clustered = common.n_clustered(cfg["main_algorithm"])

st.title("About this project")
st.markdown(
    f"Unsupervised sentiment clustering of {cfg['platform']} comments about one institute, "
    f"**{cfg['institute']}**, written in Amharic and English."
)

# --------------------------------------------------------------------------- #
st.header("Team and course")
left, right = st.columns(2)
with left:
    st.subheader("AIMSC ML Group 1")
    st.markdown(
        "- Amanuel Fentahun\n"
        "- Ahmed Hibet\n"
        "- Abel Marie"
    )
with right:
    st.subheader("Course")
    st.markdown(
        "**Machine Learning**, Assignment 2 (2026-27, Semester I)  \n"
        "Addis Ababa University  \n"
        "College of Technology and Built Environment  \n"
        "Instructor: **Dr Fantahun Bogale Gereme**  \n"
        "Report date: December 2026"
    )

# --------------------------------------------------------------------------- #
st.header("The data")
st.markdown(
    f'<div class="ethio-flow">'
    f'<div class="step"><b>{common.fmt_int(counts["raw"])}</b>raw comments collected</div>'
    f'<div class="arrow">&rarr;</div>'
    f'<div class="step"><b>{common.fmt_int(counts["clean"])}</b>clean comments about the institute</div>'
    f'<div class="arrow">&rarr;</div>'
    f'<div class="step"><b>{common.fmt_int(n_clustered)}</b>Amharic and English comments clustered</div>'
    f"</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "- Source: public comments, downloaded with the official YouTube Data API v3.\n"
    "- Collected on **2 December 2026** (download time, UTC).\n"
    "- Author names and author channel IDs were never stored; they are not needed for clustering."
)

st.subheader("Why the dataset is not published")
st.info(
    "The comments are **personal data** of YouTube users. YouTube's API developer policies say that "
    "stored API data, such as comment text, must be **refreshed or deleted after 30 days**, and that data "
    "which identifies users must not be stored without their consent. For this reason the dataset is not "
    "published: it was given only to the instructor, inside the submission package.\n\n"
    "This app shows **aggregate results only**. It never shows a single real comment, comment ID, "
    "video ID or author name. The example comments used elsewhere in the app are invented.",
    icon=":material/lock:",
)

# --------------------------------------------------------------------------- #
st.header("The model")
st.markdown(
    f"Each comment is turned into a sentence embedding by **`{cfg['embedding_model']}`**, "
    "a free multilingual model that reads both Amharic and English."
)
common.explain("embedding")
st.markdown(
    f"The app runs this model on the **CPU** (no graphics card needed). When you type a comment on the "
    f"*Try a comment* page, the app embeds it, reduces it with the saved PCA to "
    f"{cfg['pca_components']} numbers, adds the {len(info['sentiment_features'])} sentiment-indicator "
    f"features and puts it in the nearest of the {cfg['n_clusters']} saved K-Means clusters."
)
common.explain("pca")
common.explain("indicator")
common.explain("kmeans")
consistency = info["consistency"]
st.markdown(
    "A new comment has no video, so the app cannot do the video centring step. To measure what this "
    f"costs, a check made for this app (it is not part of the report) sent all "
    f"{common.fmt_int(consistency['n_comments'])} training comments through the app's path: "
    f"**{common.fmt_pct(consistency['share_same_cluster'], 2)}** landed in the same cluster "
    f"as in the real K-Means result (ARI {common.fmt_num(consistency['ari'])})."
)
common.explain("centring")
common.explain("ari")

# --------------------------------------------------------------------------- #
st.header("Where the numbers come from")
st.markdown(
    "Every result number in this app is read at runtime from the project's own result files; no result "
    "is typed into a page. Two scripts prepare those files after the pipeline has finished:\n\n"
    "- **`scripts/build_app_data.py`** copies the *aggregate* result tables (counts, metrics, "
    "cluster sizes, top words, ...) into `app/data/`. It refuses any table with comment text, comment "
    "IDs, video IDs, channel IDs or author names, and writes the few settings the app shows.\n"
    "- **`scripts/export_app_artifacts.py`** exports the numbers needed to place a new comment in a "
    "cluster (mean vectors, PCA, scales, K-Means centres) into `app/artifacts/`. It first checks that "
    "these numbers reproduce the pipeline's own feature matrix to within float32 rounding, and stops "
    "if they do not."
)
verification = info["verification"]
verified = verification["reproduces_features_npy"]
if verified:
    st.success(
        "Check passed: the exported parameters reproduce the pipeline's features to within float32 "
        f"rounding (largest difference {verification['max_abs_difference']:.1e}, "
        f"allowed {verification['atol']:.0e}).",
        icon=":material/check_circle:",
    )
else:
    st.warning("The exported parameters did not pass the reproduction check.", icon=":material/warning:")

common.page_footer()
