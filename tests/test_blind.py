"""Offline test of src/blind.py with INVENTED comments in a temporary folder."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import blind  # noqa: E402
from src.utils import save_csv  # noqa: E402

pytest.importorskip("openpyxl")

LABELS = ["positive", "negative", "neutral", "neutral", "negative", "skip"] * 10


@pytest.fixture()
def cfg(tmp_path: Path) -> dict:
    ann, tables = tmp_path / "annotation", tmp_path / "tables"
    ann.mkdir()
    tables.mkdir()
    sample = pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(len(LABELS))],
        "source": "invented", "source_type": "other",
        "language": ["en", "am"] * (len(LABELS) // 2),
        "text": [f"invented comment number {i}" for i in range(len(LABELS))],
        "label": LABELS, "about_institute": "yes", "true_language": "", "notes": "",
        "draft_reason": "SECRET-REASON", "labelled_by": "SECRET-NAME",
    })
    save_csv(sample, ann / "annotation_sample.csv")
    return {"paths": {"annotation_dir": ann, "tables_dir": tables}, "project": {"seed": 42}}


def _fill(path: Path, labels: list[str]) -> None:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    ws = wb["comments"]
    for row, lab in zip(ws.iter_rows(min_row=2), labels):
        row[3].value, row[4].value = lab, "yes"
    wb.save(path)


def test_make_hides_drafts_and_refuses_overwrite(cfg):
    paths = blind.make_blind_workbooks(cfg, n=30, members=("Member One", "Member Two"))
    assert len(paths) == 2
    df = pd.read_excel(paths[0], sheet_name="comments", dtype=str).fillna("")
    assert list(df.columns) == ["blind_id", "language", "text", "label", "about_institute", "notes"]
    assert len(df) == 30 and (df["label"] == "").all()
    raw = paths[0].read_bytes()
    assert b"SECRET" not in raw  # the drafted reason and reviewer are not in the workbook
    second = pd.read_excel(paths[1], sheet_name="comments", dtype=str)
    assert df["text"].tolist() == second["text"].tolist()  # same comments, same order
    with pytest.raises(FileExistsError):
        blind.make_blind_workbooks(cfg, n=30, members=("Member One", "Member Two"))


def test_score_agreement_and_kappa(cfg):
    paths = blind.make_blind_workbooks(cfg, n=30, members=("Member One", "Member Two"))
    key = pd.read_csv(cfg["paths"]["annotation_dir"] / "blind" / "blind_key.csv", encoding="utf-8-sig")
    truth = [LABELS[int(cid[1:])] for cid in key["comment_id"]]
    _fill(paths[0], truth)                              # agrees with the reviewed label
    flipped = [("positive" if t == "negative" else t) for t in truth]
    _fill(paths[1], flipped)                            # differs on the negative rows
    table = blind.score_blind_labels(cfg)
    by_pair = {(r.rater_a, r.rater_b): r for r in table.itertuples()}
    perfect = by_pair[(blind.REFERENCE, "Member One")]
    assert perfect.agreement == 1.0 and perfect.kappa == 1.0 and perfect.comments == 30
    partial = by_pair[(blind.REFERENCE, "Member Two")]
    expected = sum(t == f for t, f in zip(truth, flipped)) / 30
    assert partial.agreement == pytest.approx(expected, abs=1e-4)
    assert partial.kappa < 1.0
    assert (cfg["paths"]["tables_dir"] / "blind_agreement.csv").exists()


def test_unknown_label_is_rejected(cfg):
    paths = blind.make_blind_workbooks(cfg, n=30, members=("Member One", "Member Two"))
    _fill(paths[0], ["good"] * 30)
    with pytest.raises(ValueError):
        blind.score_blind_labels(cfg)
