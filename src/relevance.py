"""Is a comment (or a video title) about the institute?

The one-institute rule: all comments must come from ONE institute (here:
Ethio Telecom) and must be about the institute itself (its network,
prices, telebirr, customer service, management), NOT about the content of
the video (a song in an advert, the news story, a prize draw).

Takes in : the ``institute`` section of config.yaml (three lists of patterns:
           ``name_terms``, ``service_terms`` and ``address_terms``).
Used by  : collect.py (which videos to download: the title must name the
           institute) and clean.py (rule 6: which comments to keep).

How a comment is judged (transparent keyword rules, no model, no labels)
------------------------------------------------------------------------
* ``name_terms`` name the institute or one of its own products
  (ኢትዮ ቴሌኮም, ቴሌ, ቴሌብር, telebirr ...). A comment with one of them is
  about the institute wherever it was posted.
* ``service_terms`` name a service the institute sells (network, internet,
  package, SIM card, Wi-Fi ...). They count only because every collected
  video is itself about the institute (official channel, or the title names
  the institute), so "ኔትወርክ የለም" ("there is no network") under such a
  video is a comment about the institute's network.
* ``address_terms`` speak TO the institute ("your staff", "keep it up",
  Amharic second person plural -ችሁ as in ስራችሁ "your work"). They count
  only on the institute's OWN channels (``address_source_types``), where
  "you" can only mean the institute. Under a news video "you" could be the
  journalist, so there they do not count.
  Holiday greetings (እንኳን አደረሳችሁ) and "all of you" (ሁላችሁ, said to the
  other commenters) are not counted as speaking to the institute.
* Everything else (prayers, greetings, comments on the singer in an advert,
  on the news story, "pick me" under a prize draw) is removed.

The rule is checked by hand afterwards (see evaluate.relevance_check):
the annotation sample measures how many KEPT comments are really about the
institute (precision), and a random sample of REMOVED comments measures
how many relevant comments the rule missed (recall).

All patterns are Python regular expressions matched on normalized text
(lower case, one spelling per sound: ሐ/ኀ -> ሀ, ዐ -> አ ...), so write them
with the standard letters. ``\\b`` is a word edge for Ethiopic words too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .preprocess import normalize_amharic, normalize_for_matching
from .utils import get_logger

logger = get_logger("relevance")


@dataclass
class InstituteMatcher:
    """Compiled patterns of one institute."""

    name: str
    name_res: list[tuple[str, re.Pattern[str]]]
    service_res: list[tuple[str, re.Pattern[str]]]
    address_res: list[tuple[str, re.Pattern[str]]] = field(default_factory=list)
    address_source_types: tuple[str, ...] = ("official",)

    @property
    def active(self) -> bool:
        """False when the config defines no institute (then nothing is filtered)."""
        return bool(self.name_res)

    def _hits(self, norm: str, patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
        hits = []
        for _source, rx in patterns:
            m = rx.search(norm)
            if m:
                hits.append(m.group(0).strip())
        return hits

    def match(self, text: Any, source_type: Any = None) -> tuple[str, list[str]]:
        """Return (kind, matched words).

        kind is "name", "service", "address" or "" (not about the institute).
        "address" is possible only when ``source_type`` is one of
        ``address_source_types`` (the institute's own channels).
        """
        norm = normalize_for_matching(str(text or ""))
        names = self._hits(norm, self.name_res)
        if names:
            return "name", names
        services = self._hits(norm, self.service_res)
        if services:
            return "service", services
        if str(source_type or "") in self.address_source_types:
            spoken_to = self._hits(norm, self.address_res)
            if spoken_to:
                return "address", spoken_to
        return "", []

    def names_institute(self, text: Any) -> bool:
        """True if the text names the institute (used for video titles)."""
        norm = normalize_for_matching(str(text or ""))
        return any(rx.search(norm) for _s, rx in self.name_res)


def _compile(patterns: list[str], what: str) -> list[tuple[str, re.Pattern[str]]]:
    out = []
    for p in patterns or []:
        try:
            # Map same-sound letters in the pattern too, so a pattern written
            # with "ሕ" still matches the normalized text (which has "ህ").
            # Not lower-cased: that would turn \B or \W into other commands.
            out.append((p, re.compile(normalize_amharic(str(p)), re.IGNORECASE)))
        except re.error as err:
            raise ValueError(f"institute.{what}: invalid pattern {p!r} ({err})") from None
    return out


def build_matcher(cfg: dict[str, Any]) -> InstituteMatcher:
    """Create the matcher from ``cfg['institute']`` (empty matcher if missing)."""
    inst = cfg.get("institute") or {}
    return InstituteMatcher(
        name=str(inst.get("name", "")),
        name_res=_compile(list(inst.get("name_terms") or []), "name_terms"),
        service_res=_compile(list(inst.get("service_terms") or []), "service_terms"),
        address_res=_compile(list(inst.get("address_terms") or []), "address_terms"),
        address_source_types=tuple(str(t) for t in (inst.get("address_source_types") or ["official"])),
    )


def add_relevance_columns(df: pd.DataFrame, matcher: InstituteMatcher) -> pd.DataFrame:
    """Add ``about_match`` ("name" / "service" / "address" / "") and ``about_terms`` (matched words)."""
    out = df.copy()
    types = out["source_type"] if "source_type" in out.columns else pd.Series("", index=out.index)
    results = [matcher.match(t, st) for t, st in zip(out["text"], types)]
    out["about_match"] = [kind for kind, _ in results]
    out["about_terms"] = ["; ".join(dict.fromkeys(words)) for _, words in results]
    return out


def relevance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Table: how many comments each rule kept, per source (for the report)."""
    kind = df["about_match"].replace("", "not about the institute (removed)")
    kind = kind.replace({"name": "names the institute or its products", "service": "mentions a service only",
                         "address": "speaks to the institute (official channel)"})
    table = pd.crosstab(df["source"], kind, margins=True, margins_name="all sources")
    return table.reset_index()
