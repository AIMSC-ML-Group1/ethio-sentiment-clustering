"""Write the data collection documentation (deliverable 2) from the saved logs.

Takes in : data/raw/collection_log.json, config.yaml and the tables of the
           cleaning and language stages.
Saves    : reports/data_collection.md - a text file you can paste into the
           report or submit as it is.

Design notes
------------
* The instructor's rule (one institute, comments about the institute
  itself) is explained first, because it decides everything after it:
  which videos were downloaded and which comments were kept.
* Videos were found in two ways (configured channels and YouTube search).
  Both are documented, and every video shows how it was found
  (``found_by``).
* Old collection logs (made before the institute rule) lack some keys
  (``institute``, ``search_queries``, ``source_type``, ``found_by``). The
  document then takes the value from config.yaml or leaves the cell empty;
  it never crashes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import get_logger, load_csv

logger = get_logger("document")

# Order and plain meaning of the source types.
SOURCE_TYPES = {
    "official": "the institute's own YouTube channels",
    "media": "known Ethiopian media houses (only videos whose title names the institute)",
    "other": "other channels, found by YouTube search (only videos whose title names the institute)",
}


def _md_table(df: pd.DataFrame) -> str:
    """Turn a table into Markdown text (no extra package needed)."""
    def cell(x: Any) -> str:
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return ""
        return str(x).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _type_order(source_type: str) -> int:
    order = list(SOURCE_TYPES)
    return order.index(source_type) if source_type in order else len(order)


def _institute_section(log: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Section: which institute, and the instructor's rule."""
    name = log.get("institute") or (cfg.get("institute") or {}).get("name") or "(not set)"
    return ["## 2. The institute and the instructor's rule", "",
            f"- **Institute:** {name}",
            "- **Rule (Dr Fantahun):** all comments come from ONE institute and must be about the institute "
            "itself (its services, prices, network, mobile money, staff and management), NOT about the content "
            "presented in the video (a song in an advert, a news story, a prize draw).",
            "- **Other dataset rules (unchanged):** at least 5,000 comments, from at least 3 different "
            "sources / channels.",
            "- **How the rule is applied:** (1) only videos that are about the institute are downloaded "
            "(section 3); (2) every comment is checked with keyword rules, and comments that are not about the "
            "institute are removed (section 6, cleaning rule 6); (3) both steps are checked by hand on random "
            "samples (`data/annotation/annotation_sample.csv` and `data/annotation/relevance_check.csv`).", ""]


def _discovery_section(log: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Section: the two ways videos were found (configured channels + search)."""
    settings = log.get("settings") or cfg.get("collection", {})
    channels = settings.get("channels") or []
    parts = ["## 3. How the videos were found", "",
             "Videos were found in two ways (both through the official API):", "",
             "1. **Configured channels.** The newest uploads of the channels below. On the institute's official "
             "channels every upload is about the institute, so every upload with at least one comment is used. On media channels only "
             "uploads whose title names the institute are used.", ""]
    if channels:
        table = pd.DataFrame([{
            "Source": c.get("name", ""),
            "Channel ID": c.get("channel_id", "") or c.get("handle", ""),
            "Source type": c.get("source_type", ""),
            "Videos used": "only titles that name the institute" if c.get("title_filter", True) else "all uploads with comments",
        } for c in channels])
        parts += [_md_table(table), ""]
    search = settings.get("search") or {}
    queries = log["search_queries"] if "search_queries" in log else (
        list(search.get("queries") or []) if search.get("enabled", False) else [])
    if queries:
        orders = ", ".join(str(o) for o in (search.get("orders") or [])) or "relevance"
        parts += [f"2. **YouTube search** (search.list, result orders: {orders}) for the "
                  f"{len(queries)} {'query' if len(queries) == 1 else 'queries'} below. A found video is kept only if its title names the institute. Channels found this way "
                  "(and not configured above) have source type `other`.", ""]
        parts += [f"   - `{q}`" for q in queries] + [""]
    else:
        parts += ["2. **YouTube search:** not used in this collection.", ""]
    parts += [f"Video selection rule: {log.get('video_selection_rule', 'see config.yaml')}", ""]
    return parts


def _sources_section(log: dict[str, Any]) -> list[str]:
    """Section: sources grouped by source type, with comment counts."""
    totals = log.get("totals", {})
    per_source = totals.get("comments_per_source", {})
    # One row per source name. A configured channel can appear twice (its own
    # uploads and again through search); the rows are joined.
    rows: dict[str, dict[str, Any]] = {}
    for c in log.get("last_run", {}).get("channels", []):
        if c.get("status") != "ok":
            continue
        row = rows.setdefault(c["name"], {
            "Source type": c.get("source_type", "") or "(not recorded)", "Source": c["name"],
            "YouTube channel": c.get("title", ""), "URL": c.get("url", ""), "Found by": [],
            "Raw comments": int(per_source.get(c["name"], 0))})
        if c.get("found_by") and c["found_by"] not in row["Found by"]:
            row["Found by"].append(c["found_by"])
    parts = ["## 5. Sources", ""]
    if rows:
        src = pd.DataFrame(list(rows.values()))
        src["Found by"] = src["Found by"].map(lambda v: " + ".join(v))
        src["_order"] = src["Source type"].map(_type_order)
        src = src.sort_values(["_order", "Raw comments"], ascending=[True, False]).drop(columns="_order")
        if (src["Found by"] == "").all():
            src = src.drop(columns="Found by")

        per_type = totals.get("comments_per_source_type") or {}
        summary = src.groupby("Source type", sort=False).agg(
            Sources=("Source", "size"), comments=("Raw comments", "sum")).reset_index()
        if per_type:  # the log's own count (also includes sources not in the run list)
            summary["comments"] = [int(per_type.get(t, n)) for t, n in zip(summary["Source type"], summary["comments"])]
        summary["Meaning"] = summary["Source type"].map(lambda t: SOURCE_TYPES.get(t, ""))
        summary = summary.rename(columns={"comments": "Raw comments"})
        parts += ["### 5.1 By source type", "", _md_table(summary), "",
                  "### 5.2 Every source", "", _md_table(src), ""]
    parts += [f"Total: **{totals.get('comments', '?')}** raw comments from **{totals.get('videos', '?')}** videos "
              f"and **{totals.get('sources', '?')}** sources.", ""]
    return parts


def _relevance_section(cfg: dict[str, Any], tables: Path) -> list[str]:
    """Section: the keyword rule that decides if a comment is about the institute."""
    inst = cfg.get("institute") or {}
    name = inst.get("name") or "the institute"
    parts = ["## 6. Which comments are about the institute (cleaning rule 6)", "",
             "Each comment is checked with three lists of keywords (regular expressions in `config.yaml`, "
             "section `institute`; code in `src/relevance.py`). Before matching, the text is put in lower case "
             "and Amharic letters with the same sound are written one way (for example ሐ and ኀ become ሀ).", "",
             f"- **Name words** (`name_terms`): words that NAME {name} or its own products. A comment with one "
             f"of them is about {name}, whatever video it was posted under.",
             f"- **Service words** (`service_terms`): services {name} sells (network, internet, package, SIM "
             f"card ...). They count because every collected video is itself about {name}: \"there is no "
             f"network\" under such a video is a comment about {name}'s network.",
             f"- **Address words** (`address_terms`): words that speak TO {name} (\"your staff\", \"keep it up\", "
             f"Amharic second person plural -ችሁ as in ስራችሁ \"your work\"). They count only on {name}'s OWN "
             f"channels (source types: {', '.join(inst.get('address_source_types') or ['official'])}), where "
             f"\"you\" can only mean {name}. Holiday greetings (እንኳን አደረሳችሁ) and \"all of you\" (ሁላችሁ) "
             "do not count.",
             "- **Everything else is removed** (greetings, prayers, comments on the singer in an advert, on the "
             "news story, \"pick me\" under a prize draw). The removed comments are saved in "
             "`data/interim/comments_not_about_institute.csv`.",
             "- The columns `about_match` (\"name\", \"service\" or \"address\") and `about_terms` (the matched words) show "
             "for every kept comment why it was kept.", ""]
    for title, key in (("Name words", "name_terms"), ("Service words", "service_terms"),
                       ("Address words", "address_terms")):
        terms = inst.get(key) or []
        if terms:
            parts += [f"{title}:", ""] + [f"- `{t}`" for t in terms] + [""]
    path = tables / "relevance_summary.csv"
    if path.exists():
        parts += ["Comments per source and rule (after rules 1-5, before rule 6):", "", _md_table(load_csv(path)), ""]
    path = tables / "relevance_check.csv"
    if path.exists():
        parts += ["Hand check of the rule (precision on kept comments, missed share on removed comments):", "",
                  _md_table(load_csv(path)), ""]
    return parts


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
              "- **Not collected:** private messages, user profiles, any content that is not publicly visible.", ""]

    parts += _institute_section(log, cfg)
    parts += _discovery_section(log, cfg)

    period, dates = log.get("collection_period_utc", {}), log.get("comment_dates_utc", {})
    parts += ["## 4. Collection period", "",
              f"- Comments were downloaded between **{period.get('first', '?')}** and **{period.get('last', '?')}** (UTC).",
              f"- The comments themselves were posted between {dates.get('earliest', '?')} and {dates.get('latest', '?')}.", ""]

    parts += _sources_section(log)
    parts += _relevance_section(cfg, tables)

    videos = log.get("videos", [])
    if videos:
        cols = ["source", "source_type", "found_by", "video_id", "video_url", "video_title", "video_published_at",
                "comments_collected"]
        vid = pd.DataFrame(videos).reindex(columns=cols).fillna("")
        parts += ["## 7. Videos", "",
                  "`found_by` says how the video was found: `uploads` (an upload of an official channel), "
                  "`uploads, title names the institute` (media channel), `manual list`, or the search query "
                  "that found it.", "", _md_table(vid), ""]

    parts += ["## 8. Settings used", "", "```json",
              json.dumps(log.get("settings", cfg.get("collection", {})), ensure_ascii=False, indent=2, default=str), "```", ""]

    for title, name in (("## 9. Cleaning operations (rows removed by each rule)", "cleaning_report"),
                        ("## 10. Detected languages of the clean comments", "language_distribution")):
        path = tables / f"{name}.csv"
        if path.exists():
            parts += [title, "", _md_table(load_csv(path)), ""]

    parts += ["## 11. Files", "",
              "- `data/raw/comments_raw.csv` - original dataset, never edited.",
              "- `data/raw/collection_log.json` - the collection log this document is made from.",
              "- `data/interim/comments_clean.csv` - after removing empty rows, spam, irrelevant content, "
              "duplicates and comments that are not about the institute.",
              "- `data/interim/comments_not_about_institute.csv` - the comments removed by rule 6 (kept for the "
              "hand check).",
              "- `data/interim/comments_preprocessed.csv` - with language and preprocessing columns.",
              "- `data/annotation/annotation_sample.csv` and `data/annotation/relevance_check.csv` - the hand-checked "
              "samples.",
              "- `data/processed/final_dataset.csv` - analysed comments with cluster and sentiment columns.", ""]
    out_path.write_text("\n".join(parts), encoding="utf-8")
    logger.info("Data collection document written: %s", out_path)
    return out_path
