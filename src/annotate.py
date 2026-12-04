"""Manual annotation helper: label the sample with buttons inside the notebook.

You can also open ``data/annotation/annotation_sample.csv`` in Excel or
Google Sheets and type the labels there. This helper is faster and avoids
encoding problems with Amharic text.

Two modes
---------
* ``mode="sentiment"`` (default) for ``annotation_sample.csv``: one button
  per sentiment, plus a checkbox "about the institute" (checked by default).
  Clear the checkbox when the comment is NOT about the institute; it is
  then stored as ``about_institute = "no"``.
* ``mode="relevance"`` for ``relevance_check.csv`` (comments REMOVED by the
  keyword filter): two buttons, "About the institute" (yes) and "Not about
  it" (no). This measures how many good comments the filter threw away.

Labelling rules (from the assignment text and the one-institute rule)
    Label the sentiment the comment expresses TOWARDS THE INSTITUTE (for
    us Ethio Telecom): its services, prices, network, telebirr, staff,
    management. Not the sentiment towards other things in the video.
    positive : satisfaction, support, appreciation, favourable opinion
    negative : dissatisfaction, criticism, disagreement, unfavourable opinion
    neutral  : facts or questions without clear positive or negative sentiment
    skip     : you cannot decide (sarcasm, both sentiments equally, unreadable)
If a comment has both sentiments, choose the stronger one.
Label the SENTIMENT OF THE COMMENT, not whether you agree with it.
If the comment is not about the institute at all (it passed the keyword
filter by mistake), clear the "about" checkbox. Still give it a sentiment
label if it has one, or "skip".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import load_csv, save_csv

MODES = ("sentiment", "relevance")


class AnnotationSession:
    """Keeps track of the position in the file and saves after every label.

    In ``sentiment`` mode a row is done when ``label`` is filled; in
    ``relevance`` mode when ``about_institute`` is filled.
    """

    def __init__(self, path: str | Path, mode: str = "sentiment") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.path = Path(path)
        self.mode = mode
        self.column = "label" if mode == "sentiment" else "about_institute"
        self.table = load_csv(self.path)
        for col in ("label", "about_institute", "true_language", "notes"):
            if col not in self.table.columns:
                self.table[col] = ""
            self.table[col] = self.table[col].fillna("").astype(str)
        self.position = self._first_open()

    def _first_open(self) -> int:
        open_rows = self.table.index[self.table[self.column] == ""]
        return int(open_rows[0]) if len(open_rows) else len(self.table)

    @property
    def finished(self) -> bool:
        return self.position >= len(self.table)

    @property
    def n_done(self) -> int:
        return int((self.table[self.column] != "").sum())

    def current(self) -> pd.Series | None:
        """The comment to label now (None when everything is labelled)."""
        return None if self.finished else self.table.iloc[self.position]

    def set_label(self, label: str, note: str = "", about: str | None = None) -> None:
        """Store a value for the current comment, save the file, move on.

        Args:
            label: in sentiment mode the sentiment (positive / negative /
                neutral / skip); in relevance mode "yes" or "no".
            note: optional note (kept if empty).
            about: sentiment mode only: "yes" / "no" for ``about_institute``
                (None = do not change it).
        """
        if self.finished:
            return
        self.table.at[self.position, self.column] = label
        if about is not None and self.mode == "sentiment":
            self.table.at[self.position, "about_institute"] = about
        if note:
            self.table.at[self.position, "notes"] = note
        save_csv(self.table, self.path)
        self.position += 1

    def back(self) -> None:
        """Go one comment back (to correct a mistake)."""
        self.position = max(self.position - 1, 0)


def annotate_in_notebook(path: str | Path, mode: str = "sentiment", institute_name: str = "the institute") -> None:
    """Show labelling buttons in a Jupyter / Colab notebook cell.

    Args:
        path: ``annotation_sample.csv`` (mode "sentiment") or
            ``relevance_check.csv`` (mode "relevance").
        mode: "sentiment" or "relevance" (see the module docstring).
        institute_name: shown on the checkbox / buttons, for example
            ``cfg["institute"]["name"]``.

    Every click is saved at once, so you can stop at any time and continue
    later by running the cell again.
    """
    import html

    import ipywidgets as widgets
    from IPython.display import display

    session = AnnotationSession(path, mode)
    name = institute_name if institute_name == "the institute" else f"{institute_name} (the institute)"
    progress = widgets.HTML()
    comment = widgets.HTML()
    note = widgets.Text(placeholder="optional note: sarcasm, mixed sentiment, code-mixed ...", layout=widgets.Layout(width="60%"))
    about = widgets.Checkbox(value=True, description=f"about {name}", indent=False)
    if mode == "sentiment":
        buttons = {
            "positive": widgets.Button(description="Positive", button_style="success"),
            "negative": widgets.Button(description="Negative", button_style="danger"),
            "neutral": widgets.Button(description="Neutral"),
            "skip": widgets.Button(description="Skip (unclear)", button_style="warning"),
        }
    else:
        buttons = {
            "yes": widgets.Button(description=f"About {institute_name}", button_style="success",
                                  layout=widgets.Layout(width="auto")),
            "no": widgets.Button(description="Not about it", button_style="danger"),
        }
    back = widgets.Button(description="Back", icon="arrow-left")

    def refresh() -> None:
        word = "labelled" if mode == "sentiment" else "checked"
        progress.value = f"<b>{session.n_done} of {len(session.table)} {word}</b>"
        row = session.current()
        if row is None:
            comment.value = f"<h3>Finished. All comments are {word}.</h3>"
            return
        if mode == "sentiment":
            info = (f"source: {html.escape(str(row.get('source', '')))} | "
                    f"detected language: {html.escape(str(row.get('language', '')))}")
            # Show the stored value when you go back; a new row starts as "about".
            about.value = str(row.get("about_institute", "")) != "no"
        else:
            info = (f"source: {html.escape(str(row.get('source', '')))} | "
                    f"video: {html.escape(str(row.get('video_title', '')))}")
        comment.value = (
            f"<div style='font-size:12px;color:gray'>{info}</div>"
            f"<div style='font-size:20px;padding:12px;border:1px solid #ccc;margin:6px 0'>{html.escape(str(row['text']))}</div>"
        )
        note.value = ""

    def make_handler(label: str):
        def handler(_button) -> None:
            flag = ("yes" if about.value else "no") if mode == "sentiment" else None
            session.set_label(label, note.value.strip(), about=flag)
            refresh()
        return handler

    for label, button in buttons.items():
        button.on_click(make_handler(label))
    back.on_click(lambda _b: (session.back(), refresh()))
    refresh()
    rows = [progress, comment]
    if mode == "sentiment":
        rows.append(about)
    rows += [note, widgets.HBox(list(buttons.values()) + [back])]
    display(widgets.VBox(rows))
