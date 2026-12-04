"""Build the submission package (deliverables 1-3 and the files for 4-5).

Takes in : the files written by the pipeline, the annotation file, and the
           report / slides if they are saved in ``reports/``.
Saves    : submission/
             dataset/comments_dataset.csv   one row per clean comment, with
                                            source, video link, language and,
                                            for analysed comments, cluster and
                                            sentiment (deliverable 1)
             dataset/comments_raw.csv       the original download, never edited
             dataset/annotation_sample.csv  the manual labels
             dataset/relevance_check.csv    hand check of the removed comments
                                            (recall of the "about the
                                            institute" filter)
             data_collection.md             deliverable 2
             tables/, figures/              all results
             code/                          the source code (deliverable 3)
             report/                        report and slides, if present
             READINESS.md                   checks against the assignment
           submission.zip                   everything above in one file

The folder is in .gitignore: it contains collected comments, which must
not be published (README section 6).
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from .evaluate import SENTIMENTS, load_annotations
from .utils import add_video_urls, get_logger, load_csv, save_csv, utc_now

logger = get_logger("export")

DATASET_COLUMNS = [
    "comment_id", "text", "published_at", "platform", "source", "source_type", "channel_id", "video_id", "video_url",
    "video_title", "video_published_at", "like_count", "reply_count", "is_reply", "parent_id", "collected_at",
    "about_match", "about_terms",
    "script", "language", "lang_confidence", "lang_method", "is_code_mixed",
]
RESULT_COLUMNS = [
    "cluster_kmeans", "sentiment_kmeans", "cluster_kmedoids", "sentiment_kmedoids",
    "cluster_agglomerative", "sentiment_agglomerative", "sentiment", "topic",
]
CODE_ITEMS = [
    "src", "notebooks", "tests", "resources", "config.yaml", "run_pipeline.py",
    "requirements.txt", "requirements-frozen.txt", "README.md", ".env.example",
]
# .html = the saved notebook run (main_pipeline_run.html), which shows real comments,
# so it is git-ignored and goes only into the zip.
ANNOTATION_DROP_COLUMNS = ("draft_reason",)  # working column, left out of the package
REPORT_SUFFIXES = {".pdf", ".docx", ".pptx", ".odt", ".odp", ".html"}
HOW_TO_RUN = [
    "## How to re-run the analysis from this package (no API key needed)",
    "",
    "1. `cd code` and `pip install -r requirements-frozen.txt` (exact versions; Python 3.14).",
    "2. Copy `dataset/comments_raw.csv` to `code/data/raw/`, and `dataset/annotation_sample.csv` and",
    "   `dataset/relevance_check.csv` to `code/data/annotation/`.",
    "3. `python run_pipeline.py --from clean --to visualize` (about 8 minutes on a laptop CPU), or run",
    "   all cells of `notebooks/main_pipeline.ipynb`. A saved run with all outputs is in",
    "   `report/main_pipeline_run.html` / `.pdf`.",
    "",
    "The new tables equal `tables/` except the running times. Details: `code/README.md`, section 1.",
    "",
]


def build_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per clean comment; result columns are filled for analysed comments."""
    interim, processed = Path(cfg["paths"]["interim_dir"]), Path(cfg["paths"]["processed_dir"])
    lang_path = interim / "comments_lang.csv"
    if not lang_path.exists():
        raise FileNotFoundError(f"Missing {lang_path}. Run the pipeline up to the 'langid' stage first.")
    df = add_video_urls(load_csv(lang_path))
    df = df[[c for c in DATASET_COLUMNS if c in df.columns]].copy()

    final_path = processed / "final_dataset.csv"
    if final_path.exists():
        final = load_csv(final_path)
        results = final[["comment_id"] + [c for c in RESULT_COLUMNS if c in final.columns]]
        df = df.merge(results, on="comment_id", how="left")
        df.insert(df.columns.get_loc("language") + 1, "analysed", df["comment_id"].isin(final["comment_id"]))
    else:
        logger.warning("No final_dataset.csv yet: the dataset is exported without cluster columns.")
    return df


def readiness_checks(cfg: dict[str, Any], dataset: pd.DataFrame, raw: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Check the assignment's measurable requirements. Returns one row per check."""
    tables, ann_path = Path(cfg["paths"]["tables_dir"]), Path(cfg["paths"]["annotation_dir"]) / "annotation_sample.csv"
    figures = Path(cfg["paths"]["figures_dir"])
    checks: list[dict[str, Any]] = []

    def add(requirement: str, ok: bool, detail: str) -> None:
        checks.append({"requirement": requirement, "ok": bool(ok), "detail": detail})

    n_raw = 0 if raw is None else len(raw)
    add("At least 5,000 comments collected", n_raw >= 5000, f"{n_raw:,} raw, {len(dataset):,} after cleaning")

    # One-institute rule: all comments come from one institute and are about it.
    report_path = tables / "cleaning_report.csv"
    rule6 = pd.DataFrame()
    if report_path.exists():
        report = load_csv(report_path)
        if "step" in report.columns:
            rule6 = report[report["step"].astype(str).str.startswith("6. not about")]
    add("All comments are about one institute (rule 6 applied)", len(rule6) > 0,
        f"{int(rule6['removed'].iloc[-1]):,} removed, {int(rule6['remaining'].iloc[-1]):,} kept" if len(rule6)
        else "cleaning_report.csv has no step '6. not about ...': re-run 'clean'")
    add("At least 5,000 clean comments about the institute", len(dataset) >= 5000, f"{len(dataset):,} clean comments")
    n_src = dataset["source"].nunique() if "source" in dataset else 0
    add("At least 3 sources / channels", n_src >= 3, f"{n_src} sources: {', '.join(sorted(dataset['source'].astype(str).unique()))}")
    needed = {"text", "published_at", "source", "platform", "video_id", "video_url", "language"}
    missing = needed - set(dataset.columns)
    add("Dataset has text, date, source, platform, video ID / URL, language", not missing,
        "all present" if not missing else f"missing: {sorted(missing)}")
    if "analysed" in dataset:
        n_an = int(dataset["analysed"].sum())
        add("At least 5,000 comments analysed (recommended)", n_an >= 5000, f"{n_an:,} comments clustered")
    else:
        add("Clustering results in the dataset", False, "run the pipeline up to 'interpret'")

    n_labels = 0
    if ann_path.exists():
        ann = load_annotations(ann_path)
        n_labels = int(ann["label"].isin(SENTIMENTS).sum()) if len(ann) else 0
    add("Manual annotation (at least 200 sentiment labels)", n_labels >= 200, f"{n_labels} usable labels")
    checked = {}
    rel_path = tables / "relevance_check.csv"
    if rel_path.exists():
        rel = load_csv(rel_path)
        if {"measure", "checked"} <= set(rel.columns):
            counts = pd.to_numeric(rel["checked"], errors="coerce").fillna(0)
            checked = {str(m).split(" (")[0]: int(c) for m, c in zip(rel["measure"], counts)}
    n_prec, n_miss = checked.get("precision", 0), checked.get("missed share", 0)
    add("Relevance filter checked by hand (precision and recall samples)", n_prec > 0 and n_miss > 0,
        f"{n_prec} kept and {n_miss} removed comments checked (relevance_check.csv)")
    metrics = tables / "metrics.csv"
    has_ari = metrics.exists() and "ari" in load_csv(metrics).columns
    add("ARI / NMI computed against manual labels", has_ari, "metrics.csv" if has_ari else "re-run 'evaluate' after labelling")
    for name in ("stemming_groups", "ablation", "scalability", "sentiment_by_source", "representative_comments"):
        add(f"Table {name}.csv", (tables / f"{name}.csv").exists(), "")
    n_fig = len(list(figures.glob("*.png"))) if figures.exists() else 0
    add("Figures (word clouds, PCA/t-SNE, dendrogram, metrics ...)", n_fig >= 10, f"{n_fig} PNG files")
    doc = Path(cfg["paths"]["tables_dir"]).parent / "data_collection.md"
    add("Data collection documentation", doc.exists(), doc.name)
    root = Path(cfg["project_root"])
    add("Exact package versions (requirements-frozen.txt)", (root / "requirements-frozen.txt").exists(),
        "written by the last notebook step")
    reports = [p.name for p in doc.parent.glob("*") if p.suffix.lower() in REPORT_SUFFIXES]
    add("Report and slides saved in reports/ (pdf/docx/pptx)", len(reports) >= 2, ", ".join(reports) or "none yet")
    return checks


# The presentation app (app/, README section 8) is not part of the package,
# so its tests are left out too (they would fail without app/).
EXCLUDE_PATTERNS = ("__pycache__", "*.pyc", ".ipynb_checkpoints", "test_app_*.py")


def _copy_tree(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*EXCLUDE_PATTERNS))
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def export_submission(cfg: dict[str, Any], out_dir: str | Path | None = None) -> Path:
    """Create the submission folder and zip. Returns the path of the zip file."""
    root = Path(cfg["project_root"])
    out = Path(out_dir) if out_dir else root / "submission"
    if out.exists():
        shutil.rmtree(out)
    (out / "dataset").mkdir(parents=True)

    dataset = build_dataset(cfg)
    save_csv(dataset, out / "dataset" / "comments_dataset.csv")
    raw_path = Path(cfg["paths"]["raw_dir"]) / "comments_raw.csv"
    raw = load_csv(raw_path) if raw_path.exists() else None
    if raw is not None:
        save_csv(add_video_urls(raw), out / "dataset" / "comments_raw.csv")
    for name in ("annotation_sample.csv", "relevance_check.csv"):
        src = Path(cfg["paths"]["annotation_dir"]) / name
        if src.exists():  # working notes are not part of the submitted dataset
            labels = load_csv(src)
            save_csv(labels.drop(columns=[c for c in ANNOTATION_DROP_COLUMNS if c in labels.columns]),
                     out / "dataset" / name)

    reports = Path(cfg["paths"]["tables_dir"]).parent  # = reports/ with the default config
    _copy_tree(reports / "data_collection.md", out / "data_collection.md")
    _copy_tree(Path(cfg["paths"]["tables_dir"]), out / "tables")
    _copy_tree(Path(cfg["paths"]["figures_dir"]), out / "figures")
    for item in CODE_ITEMS:
        _copy_tree(root / item, out / "code" / item)
    for p in reports.glob("*"):
        if p.suffix.lower() in REPORT_SUFFIXES:
            _copy_tree(p, out / "report" / p.name)

    checks = readiness_checks(cfg, dataset, raw)
    lines = [f"# Submission readiness ({utc_now()})", "", *HOW_TO_RUN,
             "## Checks against the assignment", "", "| | Requirement | Detail |", "|---|---|---|"]
    lines += [f"| {'OK' if c['ok'] else 'TODO'} | {c['requirement']} | {c['detail']} |" for c in checks]
    lines += ["", "Not checked automatically: the report discusses sarcasm, mixed sentiment, multilingual and",
              "context-dependent comments; the cluster -> sentiment mapping was confirmed by reading the comments."]
    (out / "READINESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for c in checks:
        (logger.info if c["ok"] else logger.warning)("%-4s %s  %s", "OK" if c["ok"] else "TODO", c["requirement"], c["detail"])

    zip_path = out.parent / f"{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out.parent))
    todo = sum(not c["ok"] for c in checks)
    logger.info("Submission package: %s (%d checks still TODO).", zip_path, todo)
    return zip_path
