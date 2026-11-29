"""Manual annotation helper: label the sample with buttons inside the notebook.

You can also open ``data/annotation/annotation_sample.csv`` in Excel or
Google Sheets and type the labels there. This helper is faster and avoids
encoding problems with Amharic text.

Labelling rules (from the assignment text)
    positive : satisfaction, support, appreciation, favourable opinion
    negative : dissatisfaction, criticism, disagreement, unfavourable opinion
    neutral  : facts or questions without clear positive or negative sentiment
    skip     : you cannot decide (sarcasm, both sentiments equally, unreadable)
If a comment has both sentiments, choose the stronger one.
Label the SENTIMENT OF THE COMMENT, not whether you agree with it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import load_csv, save_csv


class AnnotationSession:
    """Keeps track of the position in the file and saves after every label."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.table = load_csv(self.path)
        for col in ("label", "true_language", "notes"):
            if col not in self.table.columns:
                self.table[col] = ""
            self.table[col] = self.table[col].fillna("").astype(str)
        self.position = self._first_open()

    def _first_open(self) -> int:
        open_rows = self.table.index[self.table["label"] == ""]
        return int(open_rows[0]) if len(open_rows) else len(self.table)

    @property
    def finished(self) -> bool:
        return self.position >= len(self.table)

    @property
    def n_done(self) -> int:
        return int((self.table["label"] != "").sum())

    def current(self) -> pd.Series | None:
        """The comment to label now (None when everything is labelled)."""
        return None if self.finished else self.table.iloc[self.position]

    def set_label(self, label: str, note: str = "") -> None:
        """Store a label for the current comment, save the file, move on."""
        if self.finished:
            return
        self.table.at[self.position, "label"] = label
        if note:
            self.table.at[self.position, "notes"] = note
        save_csv(self.table, self.path)
        self.position += 1

    def back(self) -> None:
        """Go one comment back (to correct a mistake)."""
        self.position = max(self.position - 1, 0)


def annotate_in_notebook(path: str | Path) -> None:
    """Show labelling buttons in a Jupyter / Colab notebook cell.

    Every click is saved at once, so you can stop at any time and continue
    later by running the cell again.
    """
    import html

    import ipywidgets as widgets
    from IPython.display import display

    session = AnnotationSession(path)
    progress = widgets.HTML()
    comment = widgets.HTML()
    note = widgets.Text(placeholder="optional note: sarcasm, mixed sentiment, code-mixed ...", layout=widgets.Layout(width="60%"))
    buttons = {
        "positive": widgets.Button(description="Positive", button_style="success"),
        "negative": widgets.Button(description="Negative", button_style="danger"),
        "neutral": widgets.Button(description="Neutral"),
        "skip": widgets.Button(description="Skip (unclear)", button_style="warning"),
    }
    back = widgets.Button(description="Back", icon="arrow-left")

    def refresh() -> None:
        progress.value = f"<b>{session.n_done} of {len(session.table)} labelled</b>"
        row = session.current()
        if row is None:
            comment.value = "<h3>Finished. All comments are labelled.</h3>"
            return
        comment.value = (
            f"<div style='font-size:12px;color:gray'>source: {html.escape(str(row['source']))} | "
            f"detected language: {html.escape(str(row['language']))}</div>"
            f"<div style='font-size:20px;padding:12px;border:1px solid #ccc;margin:6px 0'>{html.escape(str(row['text']))}</div>"
        )
        note.value = ""

    def make_handler(label: str):
        def handler(_button) -> None:
            session.set_label(label, note.value.strip())
            refresh()
        return handler

    for label, button in buttons.items():
        button.on_click(make_handler(label))
    back.on_click(lambda _b: (session.back(), refresh()))
    refresh()
    display(widgets.VBox([progress, comment, note, widgets.HBox(list(buttons.values()) + [back])]))
