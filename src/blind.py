"""Blind re-labelling check of the annotation sample (human vs human, human vs AI draft).

Why: the 300 sentiment labels in ``data/annotation/annotation_sample.csv``
were drafted by an AI assistant and then reviewed by the team, who changed
none. That review was not blind: the reviewers saw the drafted label. This
module measures how well INDEPENDENT human labels agree with each other and
with the reviewed labels.

Steps (from the project folder):

    python -m src.blind make          # 1. one workbook per team member
    (each member fills the yellow cells of their own workbook, alone)
    python -m src.blind score         # 2. agreement table

``make`` draws ``N_BLIND`` comments at random (seed from config.yaml) from the
annotation sample and writes ``data/annotation/blind/blind_<Name>.xlsx``.
The workbooks show only a blind ID, the language and the comment text: the
drafted label, its reason and the reviewer names are NOT shown. All members
get the same comments in the same shuffled order. The key that links the
blind IDs to the comments is written to ``blind_key.csv`` (members should not
open it). Existing workbooks are never overwritten.

``score`` reads the filled workbooks, computes percent agreement and Cohen's
kappa for every pair of members and for every member against the reviewed
label, and writes ``reports/tables/blind_agreement.csv``. Cohen's kappa is
agreement corrected for chance (0 = chance level, 1 = perfect; above about
0.6 is usually called substantial).

Everything stays in ``data/`` and ``reports/tables/`` (git-ignored): the
workbooks contain real comments.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .utils import get_logger, load_csv, save_csv

logger = get_logger("blind")

N_BLIND = 80
TEAM = ("Amanuel Fentahun", "Ahmed Hibet", "Abel Marie")
LABELS = ("positive", "negative", "neutral", "skip")
ABOUT = ("yes", "no")
REFERENCE = "reviewed label (AI draft)"

INSTRUCTIONS = [
    ("What to do", "Label every comment on the sheet 'comments' ALONE. Do not look at "
                   "annotation_sample.csv, blind_key.csv, the report or the other members' workbooks, "
                   "and do not discuss the comments until everyone has finished."),
    ("label", "The sentiment TOWARDS ETHIO TELECOM (its services, prices, network, telebirr, staff, "
              "management): positive, negative or neutral. Not the sentiment towards a singer in an "
              "advert, a news story or a prize."),
    ("skip", "Use 'skip' for sarcasm you cannot resolve, clearly mixed feelings, or text you cannot read."),
    ("about_institute", "yes = the comment is about Ethio Telecom; no = it is not (still give a label or skip)."),
    ("notes", "Optional: a few words when you were unsure."),
    ("When finished", "Save the file under the same name and tell the team. Then run: python -m src.blind score"),
]


def _blind_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["annotation_dir"]) / "blind"


def _workbook_path(cfg: dict[str, Any], member: str) -> Path:
    return _blind_dir(cfg) / f"blind_{member.replace(' ', '_')}.xlsx"


def draw_blind_sample(sample: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Random rows of the annotation sample in a shuffled order, with blind IDs B01, B02, ..."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sample), size=min(n, len(sample)), replace=False)
    blind = sample.iloc[idx].reset_index(drop=True)
    blind.insert(0, "blind_id", [f"B{i + 1:02d}" for i in range(len(blind))])
    return blind


def _write_workbook(path: Path, rows: pd.DataFrame, member: str) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "comments"
    header = ["blind_id", "language", "text", "label", "about_institute", "notes"]
    ws.append(header)
    for _, r in rows.iterrows():
        ws.append([r["blind_id"], r["language"], r["text"], "", "", ""])
    yellow = PatternFill("solid", fgColor="FFF4B3")
    wrap = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap
        for cell in row[3:6]:
            cell.fill = yellow
    for col, width in zip("ABCDEF", (9, 9, 80, 12, 15, 30)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "D2"
    last = len(rows) + 1
    for col, options in (("D", LABELS), ("E", ABOUT)):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.add(f"{col}2:{col}{last}")
        ws.add_data_validation(dv)

    info = wb.create_sheet("instructions")
    info.append(["Labeller", member])
    info.append([])
    for key, text in INSTRUCTIONS:
        info.append([key, text])
    info.column_dimensions["A"].width = 18
    info.column_dimensions["B"].width = 110
    for row in info.iter_rows():
        for cell in row:
            cell.alignment = wrap
    wb.save(path)


def make_blind_workbooks(cfg: dict[str, Any], n: int = N_BLIND, members: tuple[str, ...] = TEAM) -> list[Path]:
    """Write the key and one workbook per member. Never overwrites existing files."""
    out = _blind_dir(cfg)
    key_path = out / "blind_key.csv"
    targets = [_workbook_path(cfg, m) for m in members]
    existing = [p for p in [key_path, *targets] if p.exists()]
    if existing:
        raise FileExistsError(
            "Blind files already exist (people may have started labelling): "
            + ", ".join(p.name for p in existing) + ". Delete them by hand only if nobody has started."
        )
    sample = load_csv(Path(cfg["paths"]["annotation_dir"]) / "annotation_sample.csv")
    blind = draw_blind_sample(sample, n, int(cfg["project"]["seed"]))
    out.mkdir(parents=True, exist_ok=True)
    save_csv(blind[["blind_id", "comment_id"]], key_path)
    for member, path in zip(members, targets):
        _write_workbook(path, blind, member)
        logger.info("Wrote %s (%d comments).", path, len(blind))
    return targets


def _read_workbook(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="comments", dtype=str).fillna("")
    for col in ("label", "about_institute"):
        df[col] = df[col].str.strip().str.lower()
    return df


def _kappa(a: pd.Series, b: pd.Series) -> float:
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b, labels=list(LABELS)))


def score_blind_labels(cfg: dict[str, Any], min_rows: int = 20) -> pd.DataFrame:
    """Agreement between every pair of finished labellers and the reviewed label."""
    out = _blind_dir(cfg)
    key = load_csv(out / "blind_key.csv")
    sample = load_csv(Path(cfg["paths"]["annotation_dir"]) / "annotation_sample.csv")
    reference = key.merge(sample[["comment_id", "label", "about_institute"]], on="comment_id", how="left")
    raters: dict[str, pd.DataFrame] = {
        REFERENCE: reference.set_index("blind_id")[["label", "about_institute"]].astype(str).apply(
            lambda s: s.str.strip().str.lower())
    }
    for path in sorted(out.glob("blind_*.xlsx")):
        name = path.stem.removeprefix("blind_").replace("_", " ")
        df = _read_workbook(path)
        bad = sorted(set(df["label"]) - set(LABELS) - {""})
        if bad:
            raise ValueError(f"{path.name}: unknown label(s) {bad}; use {LABELS}.")
        done = df[df["label"] != ""]
        logger.info("%s: %d of %d comments labelled.", name, len(done), len(df))
        if len(done) >= min_rows:
            raters[name] = done.set_index("blind_id")[["label", "about_institute"]]
        else:
            logger.warning("%s left out: fewer than %d comments labelled.", name, min_rows)

    rows = []
    for a, b in itertools.combinations(raters, 2):
        common = raters[a].index.intersection(raters[b].index)
        if len(common) < min_rows:
            continue
        la, lb = raters[a].loc[common, "label"], raters[b].loc[common, "label"]
        both = (la != "skip") & (lb != "skip")
        aa, ab = raters[a].loc[common, "about_institute"], raters[b].loc[common, "about_institute"]
        filled = (aa != "") & (ab != "")
        rows.append({
            "rater_a": a,
            "rater_b": b,
            "comments": len(common),
            "agreement": round(float((la == lb).mean()), 4),
            "kappa": round(_kappa(la, lb), 4),
            "comments_no_skip": int(both.sum()),
            "agreement_no_skip": round(float((la[both] == lb[both]).mean()), 4) if both.any() else np.nan,
            "kappa_no_skip": round(_kappa(la[both], lb[both]), 4) if both.sum() >= 2 else np.nan,
            "about_agreement": round(float((aa[filled] == ab[filled]).mean()), 4) if filled.any() else np.nan,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        logger.warning("Not enough finished workbooks to compare (need two with at least %d labels).", min_rows)
        return table
    save_csv(table, Path(cfg["paths"]["tables_dir"]) / "blind_agreement.csv")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind re-labelling check of the annotation sample")
    parser.add_argument("action", choices=["make", "score"])
    parser.add_argument("--n", type=int, default=N_BLIND, help="number of comments (make)")
    args = parser.parse_args()
    cfg = load_config()
    if args.action == "make":
        for p in make_blind_workbooks(cfg, args.n):
            print("Written:", p)
        print("Key (do not show to the labellers):", _blind_dir(cfg) / "blind_key.csv")
    else:
        table = score_blind_labels(cfg)
        if not table.empty:
            print(table.to_string(index=False))
            print("Saved:", Path(cfg["paths"]["tables_dir"]) / "blind_agreement.csv")


if __name__ == "__main__":
    main()
