"""Offline test of the collection module - needs NO API key and NO internet.

A fake YouTube client returns invented answers in the same shape as the real
API. This checks the two ways videos are found (configured channels and
search), the title filter for the institute, paging, error handling, the
search cache, resume, and that no author data is saved.

The test config has its own ``institute`` section, so the test does not
depend on config.yaml.

Run from the project folder:
    python tests/test_collect_offline.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import httplib2
from googleapiclient.errors import HttpError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import collect  # noqa: E402
from src.utils import load_csv, setup_logging  # noqa: E402


def _http_error(status: int, reason: str) -> HttpError:
    body = json.dumps({"error": {"code": status, "errors": [{"reason": reason}]}}).encode()
    return HttpError(httplib2.Response({"status": status}), body)


class _Request:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class _Resource:
    def __init__(self, fn):
        self._fn = fn

    def list(self, **kwargs):
        return _Request(lambda: self._fn(**kwargs))


# Every invented video: id -> (channel ID, channel title, video title).
# "names it" in the comments below = the title names the institute.
VIDEOS = {
    "a_v1": ("UC_a", "Channel A", "ርዕስ a_v1"),          # channel A uses a manual video list
    "a_v2": ("UC_a", "Channel A", "ርዕስ a_v2"),
    "a_v3": ("UC_a", "Channel A", "ርዕስ a_v3"),
    "b_v1": ("UC_b", "Channel B", "ኢትዮ ቴሌኮም አዲስ ጥቅል"),  # names it
    "b_v2": ("UC_b", "Channel B", "የስፖርት ዜና"),          # media channel, title does NOT name it
    "b_v3": ("UC_b", "Channel B", "telebirr news"),       # names it
    "c_v1": ("UC_c", "Channel C", "ርዕስ c_v1"),          # official channel: no title filter
    "c_v2": ("UC_c", "Channel C", "ርዕስ c_v2"),
    "c_v3": ("UC_c", "Channel C", "ርዕስ c_v3"),
    "s_v1": ("UC_x", "Channel X", "Ethio telecom network problem"),  # search, names it
    "s_v2": ("UC_x", "Channel X", "Funny cats compilation"),         # search, does NOT name it
    "s_v3": ("UC_b", "Channel B on YouTube", "ኢትዮ ቴሌኮም ዋጋ"),       # search, a CONFIGURED channel
    "s_v4": ("UC_y", "Channel Y", "ቴሌብር ማጭበርበር"),                  # search, names it
    "s_v5": ("UC_z", "Channel Z", "ethio telecom song"),             # search, excluded channel
}
UPLOADS = {"a": ["a_v1", "a_v2", "a_v3"], "b": ["b_v1", "b_v2", "b_v3"], "c": ["c_v1", "c_v2", "c_v3"]}
SEARCH_RESULTS = {
    "ethio telecom": ["s_v1", "s_v2", "s_v3", "b_v1", "s_v5"],  # b_v1 is already taken from channel B
    "ቴሌብር": ["s_v4", "s_v1"],                                  # s_v1 is found twice
}


class FakeYouTube:
    """Invented channels, videos and comments. Special cases:
    a_v1 has 150 comments (2 pages); a_v2 has comments disabled;
    b_v1 fails once with a temporary 503 error; other videos have 8 comments.
    """

    SPECIAL_TEXTS = ["በጣም ጥሩ ነው 👏👏", "NA", "", "line one\nline two, with comma", "Baay'ee gaarii dha", "null"]

    def __init__(self, quota_after: int | None = None):
        self.calls = {"channels": 0, "playlistItems": 0, "videos": 0, "commentThreads": 0, "search": 0}
        self.failed_once = False
        self.quota_after = quota_after  # raise quotaExceeded after this many comment calls

    def channels(self):
        return _Resource(self._channels)

    def playlistItems(self):
        return _Resource(self._playlist_items)

    def videos(self):
        return _Resource(self._videos)

    def commentThreads(self):
        return _Resource(self._comment_threads)

    def search(self):
        return _Resource(self._search)

    def _channels(self, part, forHandle=None, id=None):
        self.calls["channels"] += 1
        key = (forHandle or id or "").lstrip("@")
        if key not in UPLOADS:
            return {"items": []}
        return {"items": [{"id": f"UC_{key}", "snippet": {"title": f"Channel {key.upper()}"},
                           "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{key}"}}}]}

    def _playlist_items(self, part, playlistId, maxResults, pageToken=None):
        self.calls["playlistItems"] += 1
        assert "snippet" in part and "contentDetails" in part
        key = playlistId.split("_")[1]
        return {"items": [{"snippet": {"title": VIDEOS[v][2]}, "contentDetails": {"videoId": v}}
                          for v in UPLOADS[key]]}

    def _videos(self, part, id):
        self.calls["videos"] += 1
        items = []
        for vid in id.split(","):
            channel_id, channel_title, title = VIDEOS[vid]
            # a_v2 still shows a comment count, but comments are turned off (this
            # happens: the count is not updated when the owner disables comments).
            stats = {"commentCount": "150" if vid == "a_v1" else "8"}
            items.append({"id": vid, "statistics": stats,
                          "snippet": {"title": title, "channelId": channel_id, "channelTitle": channel_title,
                                      "publishedAt": "2026-11-01T10:00:00Z", "categoryId": "25"}})
        return {"items": items}

    def _search(self, part, q, type, maxResults, order, relevanceLanguage=None, pageToken=None):
        self.calls["search"] += 1
        if getattr(self, "search_rate_limited", False):
            raise _http_error(429, "rateLimitExceeded")
        # The first result is a channel, not a video: it must be ignored.
        items = [{"id": {"kind": "youtube#channel", "channelId": "UC_q"}, "snippet": {"title": "a channel"}}]
        for vid in SEARCH_RESULTS.get(q, []):
            channel_id, channel_title, title = VIDEOS[vid]
            items.append({"id": {"kind": "youtube#video", "videoId": vid},
                          "snippet": {"title": title, "channelId": channel_id, "channelTitle": channel_title}})
        return {"items": items}

    def _comment_threads(self, part, videoId, maxResults, order, textFormat, pageToken=None):
        self.calls["commentThreads"] += 1
        assert textFormat == "plainText" and maxResults == 100
        if self.quota_after is not None and self.calls["commentThreads"] > self.quota_after:
            raise _http_error(403, "quotaExceeded")
        if videoId == "a_v2":
            raise _http_error(403, "commentsDisabled")
        if videoId == "b_v1" and not self.failed_once:
            self.failed_once = True
            raise _http_error(503, "backendError")
        total = 150 if videoId == "a_v1" else 8
        start = int(pageToken or 0)
        end = min(start + 100, total)
        items = []
        for i in range(start, end):
            text = self.SPECIAL_TEXTS[i] if i < len(self.SPECIAL_TEXTS) else f"comment {i}"
            items.append({"snippet": {"totalReplyCount": 1 if i == 0 else 0, "topLevelComment": {
                "id": f"{videoId}_c{i}",
                "snippet": {"textDisplay": text, "publishedAt": "2026-11-02T08:00:00Z", "likeCount": i,
                            "authorDisplayName": "SECRET NAME", "authorChannelId": {"value": "UC_secret"}}}}})
        response = {"items": items}
        if end < total:
            response["nextPageToken"] = str(end)
        return response


def _make_cfg(tmp: Path, budget: int = 1000, search: bool = True) -> dict:
    return {
        "paths": {"raw_dir": tmp / "raw"},
        # Explicit institute, so the test does not depend on config.yaml.
        "institute": {
            "name": "Ethio Telecom",
            "name_terms": [r"ኢ[ትቲ]ዮ\s*-?\s*ቴ[ሌሊ]", r"ቴሌ\s?ብር", r"ethio\s*-?\s*tel", r"tele\s?birr"],
            "service_terms": [r"ኔት\s?[ወዎ]ር[ክኩ]", r"\bnetwork"],
        },
        "collection": {
            "platform": "YouTube",
            "channels": [
                # Channel A uses a manual video list, so the "comments disabled" video is tried.
                {"name": "A", "handle": "@a", "video_ids": ["a_v1", "a_v2", "a_v3"], "source_type": "media"},
                {"name": "B", "handle": "@b", "source_type": "media", "title_filter": True},
                {"name": "C", "channel_id": "c", "source_type": "official", "title_filter": False,
                 "max_comments_per_channel": None},
                {"name": "Missing", "handle": "@nobody"},
                {"name": "Template", "handle": "@PUT_HANDLE_HERE"},
            ],
            "search": {"enabled": search, "queries": ["ethio telecom", "ቴሌብር"], "orders": ["relevance"],
                       "max_results": 50, "exclude_channel_ids": ["UC_z"]},
            "scan_recent_videos": 100, "videos_per_channel": 10, "min_comments_per_video": 5,
            "max_comments_per_video": 120, "include_replies": False, "comment_order": "time",
            "quota_budget": budget, "max_retries": 3,
        },
    }


# a_v1 (150, capped at 120) + a_v3; b_v1 + b_v3; c_v1-3; s_v1, s_v3, s_v4 -> 8 comments each.
EXPECTED_ROWS = 120 + 9 * 8
EXPECTED_VIDEOS = {"a_v1", "a_v3", "b_v1", "b_v3", "c_v1", "c_v2", "c_v3", "s_v1", "s_v3", "s_v4"}


def run_tests() -> None:
    setup_logging(None)
    real_sleep = time.sleep
    time.sleep = lambda s: None  # do not really wait during retries
    try:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            cfg = _make_cfg(tmp)
            fake = FakeYouTube()
            df = collect.collect_comments(cfg, youtube=fake)

            assert set(df["video_id"]) == EXPECTED_VIDEOS, sorted(set(df["video_id"]))
            assert len(df) == EXPECTED_ROWS, len(df)
            assert list(df.columns) == collect.RAW_COLUMNS
            assert "source_type" in df.columns
            assert fake.failed_once, "the temporary error should have been retried"

            # Official channel (no title filter): all uploads. Media channel: only titles that name it.
            assert "b_v2" not in set(df["video_id"]), "media channel: title does not name the institute"
            assert "s_v2" not in set(df["video_id"]), "search: title does not name the institute"
            assert "s_v5" not in set(df["video_id"]), "search: excluded channel"
            src = df.drop_duplicates("video_id").set_index("video_id")
            assert (src.loc[["c_v1", "c_v2", "c_v3"], "source_type"] == "official").all()
            assert (src.loc[["a_v1", "b_v1", "b_v3"], "source_type"] == "media").all()
            # Search results are grouped by channel; unknown channels get "other" and their title.
            assert src.loc["s_v1", "source"] == "Channel X" and src.loc["s_v1", "source_type"] == "other"
            assert src.loc["s_v4", "source"] == "Channel Y" and src.loc["s_v4", "source_type"] == "other"
            # A configured channel found by search keeps its config name and type.
            assert src.loc["s_v3", "source"] == "B" and src.loc["s_v3", "source_type"] == "media"
            assert src.loc["s_v3", "channel_id"] == "UC_b"
            assert df["source"].nunique() == 5
            per_type = df.drop_duplicates("video_id")["source_type"].value_counts().to_dict()
            assert per_type == {"official": 3, "media": 5, "other": 2}, per_type

            # Search: one call per query and order (100 units each), saved in the cache.
            assert fake.calls["search"] == 2
            cache = json.loads((tmp / "raw" / "search_results.json").read_text(encoding="utf-8"))
            assert set(cache["searches"]) == {"relevance|ethio telecom", "relevance|ቴሌብር"}

            # No personal data anywhere in the saved file.
            raw_text = (tmp / "raw" / "comments_raw.csv").read_text(encoding="utf-8-sig")
            assert "SECRET NAME" not in raw_text and "UC_secret" not in raw_text

            # Amharic, emojis, new lines and the word "NA" survive saving and loading.
            back = load_csv(tmp / "raw" / "comments_raw.csv")
            a1 = back[back["video_id"] == "a_v1"].set_index("comment_id")["text"]
            assert a1["a_v1_c0"] == "በጣም ጥሩ ነው 👏👏"
            assert a1["a_v1_c1"] == "NA" and a1["a_v1_c5"] == "null"
            assert a1["a_v1_c3"] == "line one\nline two, with comma"
            assert back["comment_id"].is_unique
            assert set(back["source_type"]) == {"official", "media", "other"}

            log = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log["totals"]["comments"] == len(df) and log["totals"]["sources"] == 5
            assert log["institute"] == "Ethio Telecom"
            assert log["search_queries"] == ["ethio telecom", "ቴሌብር"]
            assert log["totals"]["comments_per_source_type"]["official"] == 24
            assert log["last_run"]["quota_units_used"] >= 200
            statuses = {v["video_id"]: v["status"] for v in log["last_run"]["video_status"]}
            assert statuses["a_v2"] == "comments_disabled"
            found_by = {v["video_id"]: v["found_by"] for v in log["videos"]}
            assert found_by["s_v1"].startswith("search (relevance)")
            assert found_by["s_v3"].startswith("search (relevance)")
            assert found_by["b_v1"] == "uploads, title names the institute"
            assert found_by["c_v1"] == "uploads" and found_by["a_v1"] == "manual list"

            # Resume: a second run must not download finished videos again,
            # and must reuse the saved search results (no new 100-unit calls).
            before = fake.calls["commentThreads"]
            df2 = collect.collect_comments(cfg, youtube=fake)
            assert len(df2) == len(df)
            assert fake.calls["commentThreads"] == before + 1  # only a_v2 (disabled) is tried again
            assert fake.calls["search"] == 2, "the search cache must be reused"
            log2 = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log2["last_run"]["quota_units_used"] < 100

        # Quota exhausted in the middle: no crash, finished videos are kept.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            df3 = collect.collect_comments(_make_cfg(tmp), youtube=FakeYouTube(quota_after=3))
            assert set(df3["video_id"]) == {"a_v1"}  # a_v1 finished before the quota stop
            assert (tmp / "raw" / "by_video" / "a_v1.csv").exists()
            log = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log["last_run"]["stopped_early"]

        # Own budget too small for a search call (100 units): stop cleanly, keep the channel videos.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fake5 = FakeYouTube()
            df5 = collect.collect_comments(_make_cfg(tmp, budget=100), youtube=fake5)
            assert fake5.calls["search"] == 0
            assert set(df5["video_id"]) == EXPECTED_VIDEOS - {"s_v1", "s_v3", "s_v4"}
            log = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log["last_run"]["stopped_early"]

        # Our own budget also stops the run cleanly.
        with tempfile.TemporaryDirectory() as d:
            df4 = collect.collect_comments(_make_cfg(Path(d), budget=6), youtube=FakeYouTube())
            assert len(df4) < EXPECTED_ROWS

        # Search switched off: only the configured channels.
        with tempfile.TemporaryDirectory() as d:
            fake6 = FakeYouTube()
            df6 = collect.collect_comments(_make_cfg(Path(d), search=False), youtube=fake6)
            assert fake6.calls["search"] == 0 and set(df6["source_type"]) == {"official", "media"}

        # Search refused (429 rate limit): the run does not crash, it stops
        # searching after the first failed call and still downloads the
        # configured channels.
        with tempfile.TemporaryDirectory() as d:
            fake7 = FakeYouTube()
            fake7.search_rate_limited = True
            df7 = collect.collect_comments(_make_cfg(Path(d)), youtube=fake7)
            assert set(df7["source_type"]) == {"official", "media"}
            # one failed search call, retried max_retries times, then no more searches
            assert fake7.calls["search"] <= 5, fake7.calls["search"]

        # Video selection: minimum, most commented first, per-channel cap.
        vids = [{"video_id": f"v{i}", "comment_count": c} for i, c in enumerate([900, 500, 150, 60, 30, 10])]
        assert [v["video_id"] for v in collect.select_videos(vids, 10, 20)] == ["v0", "v1", "v2", "v3", "v4"]
        assert [v["video_id"] for v in collect.select_videos(vids, 2, 20)] == ["v0", "v1"]
        # Each video counts as at most 200: 200 + 200 + 150 = 550 >= 500 -> stop after three.
        capped = collect.select_videos(vids, 10, 20, max_per_video=200, max_per_channel=500)
        assert [v["video_id"] for v in capped] == ["v0", "v1", "v2"]
    finally:
        time.sleep = real_sleep
    print("\nALL OFFLINE TESTS PASSED")


def test_collect_offline() -> None:  # so that `pytest` also finds it
    run_tests()


if __name__ == "__main__":
    run_tests()
