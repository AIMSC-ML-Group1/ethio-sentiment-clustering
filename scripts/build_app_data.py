"""Copy the AGGREGATE result tables the Streamlit app needs into ``app/data/``.

Run from the project folder, after the pipeline has finished:

    python scripts/build_app_data.py

Only the tables in ``ALLOWED`` are copied. Tables that hold comment text,
comment IDs, video IDs, channel IDs or author names are never copied, for
example ``representative_comments.csv`` (real comments) and
``relevance_summary.csv`` (one row per channel, including small personal
channels). Every copied table is checked: it must have none of the
``FORBIDDEN_COLUMNS`` and no YouTube comment ID in any cell.

It also writes ``app/data/app_settings.json`` with the few settings from
config.yaml that the app displays (so the app never reads config.yaml).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402

# Aggregate tables only: counts, percentages, metrics and top-word lists.
ALLOWED = (
    "ablation.csv",
    "algorithm_agreement.csv",
    "annotation_summary.csv",
    "aspects_by_cluster.csv",
    "association_tests.csv",
    "centre_distances.csv",
    "cleaning_report.csv",
    "cluster_cohesion.csv",
    "cluster_sizes.csv",
    "confusion_agglomerative.csv",
    "confusion_kmeans.csv",
    "confusion_kmedoids.csv",
    "language_distribution.csv",
    "language_id_accuracy.csv",
    "metrics.csv",
    "relevance_check.csv",
    "scalability.csv",
    "sentiment_by_language.csv",
    "sentiment_by_month.csv",
    "sentiment_by_source_type.csv",
    "sentiment_by_topic.csv",
    "sentiment_mapping.csv",
    "timing.csv",
    "top_terms_amharic.csv",
    "top_terms_english.csv",
)
# Never copied, whatever happens to ALLOWED (documented here on purpose).
EXCLUDED = (
    "representative_comments.csv",  # real comment text
    "relevance_summary.csv",        # one row per channel, many small personal channels
    "sentiment_by_source.csv",      # channel names; the app shows source TYPE instead
    "stemming_groups.csv",          # not needed
    "top_terms.csv",                # mixed-script duplicate of the two top-term tables
)
FORBIDDEN_COLUMNS = {
    "text", "text_embed", "text_tokens", "text_stem", "text_tfidf", "comment_id", "parent_id",
    "video_id", "video_url", "video_title", "channel_id", "author", "author_name", "author_channel_id",
}
COMMENT_ID_RE = re.compile(r"Ug[A-Za-z0-9_-]{18,}")


def check_table(path: Path) -> None:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cols = {c.strip().lower() for c in df.columns}
    bad = (FORBIDDEN_COLUMNS & cols) | {c for c in cols if c.startswith(("text", "author"))}
    if bad:
        raise SystemExit(f"{path.name}: has forbidden column(s) {sorted(bad)} - not copied.")
    raw = path.read_text(encoding="utf-8-sig")
    if COMMENT_ID_RE.search(raw):
        raise SystemExit(f"{path.name}: contains a YouTube comment ID - not copied.")


def main() -> None:
    cfg = load_config()
    tables = cfg["paths"]["tables_dir"]
    out = PROJECT_ROOT / "app" / "data"
    out.mkdir(parents=True, exist_ok=True)
    overlap = set(ALLOWED) & set(EXCLUDED)
    if overlap:
        raise SystemExit(f"A table is both allowed and excluded: {sorted(overlap)}")
    for name in ALLOWED:
        src = tables / name
        if not src.exists():
            raise SystemExit(f"Missing table {src}. Run the pipeline first.")
        check_table(src)
        shutil.copyfile(src, out / name)
        print(f"copied {name}")

    settings = {
        "institute": cfg["institute"]["name"],
        "platform": cfg["collection"]["platform"],
        "languages": list(cfg["analysis"]["languages"]),
        "n_clusters": int(cfg["clustering"]["n_clusters"]),
        "embedding_model": cfg["vectorize"]["embedding_model"],
        "pca_components": int(cfg["vectorize"]["pca_components"]),
        "sentiment_weight": float(cfg["vectorize"]["sentiment_weight"]),
        "min_group_size": int(cfg["vectorize"]["min_group_size"]),
        "main_algorithm": cfg["interpret"]["main_algorithm"],
        "min_comments_per_month": int(cfg["visualize"]["min_comments_per_month"]),
        "annotation_sample_size": int(cfg["evaluation"]["annotation_sample_size"]),
        "relevance_check_size": int(cfg["evaluation"]["relevance_check_size"]),
        "seed": int(cfg["project"]["seed"]),
    }
    (out / "app_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote app_settings.json")
    stale = sorted(p.name for p in out.iterdir() if p.is_file()
                   and p.name not in ALLOWED and p.name not in KEEP_HAND_WRITTEN and p.name != "app_settings.json")
    if stale:
        raise SystemExit(f"app/data has files that are not on the allow list: {stale}. Remove them.")


# Hand-written files in app/data that this script does not produce.
KEEP_HAND_WRITTEN = ("term_glosses.csv",)

if __name__ == "__main__":
    main()
