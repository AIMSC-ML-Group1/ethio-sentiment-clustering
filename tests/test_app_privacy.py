"""Privacy checks for everything under app/ (the Streamlit app that is deployed publicly).

The app must never contain a real YouTube comment, comment ID or video ID.

(a) no YouTube comment-ID pattern in any app file;
(b) no real video ID from data/raw (skipped when data/ is absent, e.g. on the deploy server);
(c) no run of 8+ consecutive words shared with a real comment (skipped when data/ is absent);
(d) .npz files hold only numeric arrays; app/artifacts/*.json hold no long free text;
(e) app/data CSVs have no text / ID / author columns, and the comment-level tables are absent.

Assertion messages name only the file and position, never the matching text,
so that comment text cannot leak into test logs.
"""

from __future__ import annotations

import csv
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
RAW = ROOT / "data" / "raw"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import normalize_amharic  # noqa: E402

TEXT_SUFFIXES = {".py", ".csv", ".json", ".md", ".toml", ".txt", ".html", ".css", ".js"}
# Real IDs start with Ug + 18 more characters (Ugw/Ugx/Ugy/Ugz most often, but also Ugg, Ugi, Ugj ...).
COMMENT_ID_RE = re.compile(r"Ug[A-Za-z0-9_-]{18,}")
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
# Whole-token candidate: an 11-char ID-like run not glued to other ID characters.
VIDEO_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])")
WORD_RE = re.compile(r"\w+", re.UNICODE)
TAG_RE = re.compile(r"<[^>]+>")
NGRAM = 8
# Shorter real comments cannot form an 8-word run, so whole comments of
# SHORT_MIN..NGRAM-1 words are also matched exactly.
SHORT_MIN = 5
SHORT_MAX_COMMENTS = 2  # a phrase written in 3+ separate comments is a stock phrase
MAX_JSON_STRING = 300

FORBIDDEN_COLUMNS = {
    "text", "text_embed", "comment_id", "parent_id", "video_id",
    "video_url", "video_title", "channel_id",
}
FORBIDDEN_TABLES = {"representative_comments.csv", "relevance_summary.csv"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _app_files() -> list[Path]:
    """Every file under app/, skipping __pycache__."""
    return sorted(
        p for p in APP.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


def _test_files() -> list[Path]:
    """Test code is published too, so its example texts are checked as well."""
    return sorted(p for p in (ROOT / "tests").glob("*.py") if p.is_file())


def _scanned_files() -> list[Path]:
    """Files whose contents are scanned as text: app/ (except .npz) and tests/*.py."""
    return [p for p in _app_files() if p.suffix.lower() != ".npz"] + _test_files()


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        return data.decode("utf-8-sig", errors="replace")
    return data.decode("utf-8", errors="ignore")


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _tokens(text: str) -> list[str]:
    return WORD_RE.findall(normalize_amharic(text.lower()))


def _gram_hashes(tokens: list[str]) -> set[int]:
    return {hash(" ".join(tokens[i:i + NGRAM])) for i in range(len(tokens) - NGRAM + 1)}


def _raw_csv_files() -> list[Path]:
    files = []
    if (RAW / "comments_raw.csv").exists():
        files.append(RAW / "comments_raw.csv")
    if (RAW / "by_video").is_dir():
        files.extend(sorted((RAW / "by_video").glob("*.csv")))
    return files


def _iter_raw_column(column: str):
    """Yield values of one column from every raw comment CSV (no printing)."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    for path in _raw_csv_files():
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or column not in reader.fieldnames:
                continue
            for row in reader:
                value = row.get(column)
                if value:
                    yield value


@pytest.fixture(scope="module")
def raw_required():
    if not RAW.is_dir() or not _raw_csv_files():
        pytest.skip("data/raw is absent (deploy server); raw-data checks skipped")


@pytest.fixture(scope="module")
def real_video_ids(raw_required) -> set[str]:
    ids: set[str] = set()
    # 1) per-video file names
    if (RAW / "by_video").is_dir():
        ids.update(p.stem for p in (RAW / "by_video").glob("*.csv"))
    # 2) video_id column of the comment files
    ids.update(_iter_raw_column("video_id"))
    # 3) collection log and search results (keys video_id only)
    log = RAW / "collection_log.json"
    if log.exists():
        for v in json.loads(log.read_text(encoding="utf-8")).get("videos", []):
            if isinstance(v, dict) and v.get("video_id"):
                ids.add(v["video_id"])
    search = RAW / "search_results.json"
    if search.exists():
        searches = json.loads(search.read_text(encoding="utf-8")).get("searches", {})
        for entry in (searches.values() if isinstance(searches, dict) else searches):
            for item in (entry.get("items", []) if isinstance(entry, dict) else []):
                if isinstance(item, dict) and item.get("video_id"):
                    ids.add(item["video_id"])
    ids = {i for i in ids if VIDEO_ID_RE.match(i)}
    assert ids, "no video IDs found in data/raw (structure changed?)"
    return ids


@pytest.fixture(scope="module")
def real_comment_grams(raw_required) -> set[int]:
    grams: set[int] = set()
    seen: set[str] = set()
    for text in _iter_raw_column("text"):
        if text in seen:
            continue
        seen.add(text)
        variants = {text, TAG_RE.sub(" ", html.unescape(text))}
        for variant in variants:
            grams |= _gram_hashes(_tokens(variant))
    assert seen, "no comment texts found in data/raw (structure changed?)"
    return grams


def _iter_raw_id_text():
    """Yield (comment_id, text) from every raw comment CSV (no printing)."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    for path in _raw_csv_files():
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or not {"comment_id", "text"} <= set(reader.fieldnames):
                continue
            for row in reader:
                if row.get("text"):
                    yield row.get("comment_id", ""), row["text"]


@pytest.fixture(scope="module")
def real_short_comments(raw_required) -> dict[int, set[int]]:
    """Hashes of whole real comments with SHORT_MIN..NGRAM-1 words, by length.

    Stock phrases that many different people wrote ("keep up the good work",
    the institute's "dear customer, thank you for your feedback") are not
    personal and would block ordinary test sentences, so only short texts
    written in at most SHORT_MAX_COMMENTS distinct comments count.
    """
    ids_by_text: dict[str, set[str]] = {}
    for cid, text in _iter_raw_id_text():
        for variant in {text, TAG_RE.sub(" ", html.unescape(text))}:
            tokens = _tokens(variant)
            if SHORT_MIN <= len(tokens) < NGRAM:
                ids_by_text.setdefault(" ".join(tokens), set()).add(cid)
    by_len: dict[int, set[int]] = {n: set() for n in range(SHORT_MIN, NGRAM)}
    for joined, ids in ids_by_text.items():
        if len(ids) <= SHORT_MAX_COMMENTS:
            by_len[len(joined.split(" "))].add(hash(joined))
    return by_len


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_app_folder_has_files():
    files = _app_files()
    assert files, "app/ has no files to scan"


def test_a_no_comment_ids():
    hits = []
    for path in _scanned_files():
        for m in COMMENT_ID_RE.finditer(_read_text(path)):
            hits.append(f"{_rel(path)} @ char {m.start()}")
    assert not hits, "YouTube comment-ID pattern found in: " + "; ".join(hits)


def test_b_no_real_video_ids(real_video_ids):
    hits = []
    for path in _scanned_files():
        for m in VIDEO_TOKEN_RE.finditer(_read_text(path)):
            if m.group(0) in real_video_ids:
                hits.append(f"{_rel(path)} @ char {m.start()}")
    assert not hits, "real video ID found in: " + "; ".join(hits)


def test_c_no_eight_word_overlap_with_real_comments(real_comment_grams):
    hits = []
    for path in _scanned_files():
        text = _read_text(path)
        for variant in {text, html.unescape(text)}:
            tokens = _tokens(variant)
            for i in range(len(tokens) - NGRAM + 1):
                if hash(" ".join(tokens[i:i + NGRAM])) in real_comment_grams:
                    hits.append(f"{_rel(path)} @ word {i}")
                    break  # one report per file variant is enough
    assert not hits, (
        f"run of {NGRAM}+ words shared with a real comment in: " + "; ".join(sorted(set(hits)))
    )


def test_c_no_short_real_comment_copied(real_short_comments):
    hits = []
    for path in _scanned_files():
        tokens = _tokens(html.unescape(_read_text(path)))
        for n, hashes in real_short_comments.items():
            if any(hash(" ".join(tokens[i:i + n])) in hashes for i in range(len(tokens) - n + 1)):
                hits.append(f"{_rel(path)} ({n} words)")
    assert not hits, "a whole short real comment appears in: " + "; ".join(sorted(set(hits)))


def test_d_npz_numeric_only():
    for path in [p for p in _app_files() if p.suffix.lower() == ".npz"]:
        with np.load(path, allow_pickle=False) as npz:
            for key in npz.files:
                arr = npz[key]
                assert arr.dtype.kind in "biuf", (
                    f"{_rel(path)}: array '{key}' has non-numeric dtype {arr.dtype}"
                )


def _long_strings(obj, where="$"):
    if isinstance(obj, str):
        if len(obj) > MAX_JSON_STRING:
            yield where, len(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and len(k) > MAX_JSON_STRING:
                yield f"{where}.<key>", len(k)
            yield from _long_strings(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _long_strings(v, f"{where}[{i}]")


def test_d_artifact_json_no_long_text():
    for path in sorted((APP / "artifacts").glob("**/*.json")):
        if "__pycache__" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        long = list(_long_strings(data))
        assert not long, (
            f"{_rel(path)}: string values longer than {MAX_JSON_STRING} chars at "
            + ", ".join(f"{w} ({n} chars)" for w, n in long)
        )


def test_e_app_data_csv_columns():
    data_dir = APP / "data"
    present = {p.name for p in data_dir.glob("*.csv")}
    leaked_tables = sorted(present & FORBIDDEN_TABLES)
    assert not leaked_tables, f"comment-level tables must not be in app/data: {leaked_tables}"

    problems = []
    for path in sorted(data_dir.rglob("*.csv")):
        if "__pycache__" in path.parts:
            continue
        with open(path, encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), [])
        cols = {c.strip().lower() for c in header}
        bad = sorted(c for c in cols if c in FORBIDDEN_COLUMNS or c.startswith(("author", "text")))
        if bad:
            problems.append(f"{_rel(path)}: {bad}")
    assert not problems, "forbidden columns in app/data CSVs: " + "; ".join(problems)


def test_e_app_data_matches_allow_list():
    """app/data holds only the tables scripts/build_app_data.py is allowed to copy."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_app_data as bad  # noqa: PLC0415

    allowed = set(bad.ALLOWED) | set(bad.KEEP_HAND_WRITTEN) | {"app_settings.json"}
    present = {p.name for p in (APP / "data").iterdir() if p.is_file()}
    assert not present & set(bad.EXCLUDED), f"excluded tables in app/data: {sorted(present & set(bad.EXCLUDED))}"
    assert present <= allowed, f"files in app/data that are not on the allow list: {sorted(present - allowed)}"
