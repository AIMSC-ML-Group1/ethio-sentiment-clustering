"""Write the data collection documentation (deliverable 2) from the saved logs.

Takes in : data/raw/collection_log.json and the tables of the cleaning and
           language stages.
Saves    : reports/data_collection.md - a text file you can paste into the
           report or submit as it is.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import get_logger, load_csv

logger = get_logger("document")


def _md_table(df: pd.DataFrame) -> str:
    """Turn a table into Markdown text (no extra package needed)."""
    def cell(x: Any) -> str:
        return str(x).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_data_collection_doc(cfg: dict[str, Any]) -> Path:
    """Create ``reports/data_collection.md`` and return its path."""
    raw_dir, tables = Path(cfg["paths"]["raw_dir"]), Path(cfg["paths"]["tables_dir"])
    out_path = tables.parent / "data_collection.md"
    log_path = raw_dir / "collection_log.json"
    log: dict[str, Any] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    parts: list[str] = ["# Data Collection Documentation", ""]

    parts += ["## 1. Platform and method", "",
              f"- **Platform:** {log.get('platform', 'YouTube')}",
              f"- **Method:** {log.get('method', 'YouTube Data API v3 (official API)')}",
              f"- **Personal data:** {log.get('personal_data', 'No author names or author IDs are stored.')}",
              "- **Not collected:** private messages, user profiles, any content that is not publicly visible.",
              f"- **Video selection rule:** {log.get('video_selection_rule', 'see config.yaml')}", ""]

    period, dates, totals = log.get("collection_period_utc", {}), log.get("comment_dates_utc", {}), log.get("totals", {})
    parts += ["## 2. Collection period", "",
              f"- Comments were downloaded between **{period.get('first', '?')}** and **{period.get('last', '?')}** (UTC).",
              f"- The comments themselves were posted between {dates.get('earliest', '?')} and {dates.get('latest', '?')}.", ""]

    channels = [c for c in log.get("last_run", {}).get("channels", []) if c.get("status") == "ok"]
    per_source = totals.get("comments_per_source", {})
    parts += ["## 3. Sources", ""]
    if channels:
        src = pd.DataFrame([{"Source": c["name"], "YouTube channel": c.get("title", ""), "URL": c.get("url", ""),
                             "Raw comments": per_source.get(c["name"], 0)} for c in channels])
        parts += [_md_table(src), ""]
    parts += [f"Total: **{totals.get('comments', '?')}** raw comments from **{totals.get('videos', '?')}** videos "
              f"and **{totals.get('sources', '?')}** sources.", ""]

    videos = log.get("videos", [])
    if videos:
        vid = pd.DataFrame(videos)[["source", "video_id", "video_url", "video_title", "video_published_at", "comments_collected"]]
        parts += ["## 4. Videos", "", _md_table(vid), ""]

    parts += ["## 5. Settings used", "", "```json",
              json.dumps(log.get("settings", cfg.get("collection", {})), ensure_ascii=False, indent=2, default=str), "```", ""]

    for title, name in (("## 6. Cleaning operations (rows removed by each rule)", "cleaning_report"),
                        ("## 7. Detected languages of the clean comments", "language_distribution")):
        path = tables / f"{name}.csv"
        if path.exists():
            parts += [title, "", _md_table(load_csv(path)), ""]

    parts += ["## 8. Files", "",
              "- `data/raw/comments_raw.csv` - original dataset, never edited.",
              "- `data/interim/comments_clean.csv` - after removing empty rows, spam, irrelevant content and duplicates.",
              "- `data/interim/comments_preprocessed.csv` - with language and preprocessing columns.",
              "- `data/processed/final_dataset.csv` - analysed comments with cluster and sentiment columns.", ""]
    out_path.write_text("\n".join(parts), encoding="utf-8")
    logger.info("Data collection document written: %s", out_path)
    return out_path
