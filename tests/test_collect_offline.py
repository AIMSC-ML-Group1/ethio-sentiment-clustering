"""Offline test of the collection module - needs NO API key and NO internet.

A fake YouTube client returns invented answers in the same shape as the real
API. This checks paging, error handling, resume, and that no author data is
saved.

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


class FakeYouTube:
    """Three channels with three videos each. Special cases:
    a_v1 has 150 comments (2 pages); a_v2 has comments disabled;
    b_v1 fails once with a temporary 503 error; small videos have 8 comments.
    """

    SPECIAL_TEXTS = ["በጣም ጥሩ ነው 👏👏", "NA", "", "line one\nline two, with comma", "Baay'ee gaarii dha", "null"]

    def __init__(self, quota_after: int | None = None):
        self.calls = {"channels": 0, "playlistItems": 0, "videos": 0, "commentThreads": 0}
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

    def _channels(self, part, forHandle=None, id=None):
        self.calls["channels"] += 1
        key = (forHandle or id or "").lstrip("@")
        if key not in {"a", "b", "c"}:
            return {"items": []}
        return {"items": [{"id": f"UC_{key}", "snippet": {"title": f"Channel {key.upper()}"},
                           "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{key}"}}}]}

    def _playlist_items(self, part, playlistId, maxResults, pageToken=None):
        self.calls["playlistItems"] += 1
        key = playlistId.split("_")[1]
        return {"items": [{"contentDetails": {"videoId": f"{key}_v{i}"}} for i in (1, 2, 3)]}

    def _videos(self, part, id):
        self.calls["videos"] += 1
        items = []
        for vid in id.split(","):
            stats = {} if vid == "a_v2" else {"commentCount": "150" if vid == "a_v1" else "8"}
            items.append({"id": vid, "statistics": stats,
                          "snippet": {"title": f"ርዕስ {vid}", "publishedAt": "2026-11-01T10:00:00Z", "categoryId": "25"}})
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


def _make_cfg(tmp: Path, budget: int = 500) -> dict:
    return {
        "paths": {"raw_dir": tmp / "raw"},
        "collection": {
            "platform": "YouTube",
            # Channel A uses a manual video list, so the "comments disabled" video is tried.
            "channels": [{"name": "A", "handle": "@a", "video_ids": ["a_v1", "a_v2", "a_v3"]},
                         {"name": "B", "handle": "@b"},
                         {"name": "C", "channel_id": "c"}, {"name": "Missing", "handle": "@nobody"},
                         {"name": "Template", "handle": "@PUT_HANDLE_HERE"}],
            "scan_recent_videos": 100, "videos_per_channel": 10, "min_comments_per_video": 5,
            "max_comments_per_video": 120, "include_replies": False, "comment_order": "time",
            "quota_budget": budget, "max_retries": 3,
        },
    }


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

            # a_v1: 150 available, capped at 120. Eight other videos with 8 each. a_v2 disabled.
            assert len(df) == 120 + 7 * 8, len(df)
            assert df["source"].nunique() == 3
            assert list(df.columns) == collect.RAW_COLUMNS
            assert "a_v2" not in set(df["video_id"])
            assert fake.failed_once, "the temporary error should have been retried"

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

            log = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log["totals"]["comments"] == len(df) and log["totals"]["sources"] == 3
            statuses = {v["video_id"]: v["status"] for v in log["last_run"]["video_status"]}
            assert statuses["a_v2"] == "comments_disabled"

            # Resume: a second run must not download finished videos again.
            before = fake.calls["commentThreads"]
            df2 = collect.collect_comments(cfg, youtube=fake)
            assert len(df2) == len(df)
            assert fake.calls["commentThreads"] == before + 1  # only a_v2 (disabled) is tried again

        # Quota exhausted in the middle: no crash, finished videos are kept.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            df3 = collect.collect_comments(_make_cfg(tmp), youtube=FakeYouTube(quota_after=3))
            assert 0 < len(df3) < 176
            log = json.loads((tmp / "raw" / "collection_log.json").read_text(encoding="utf-8"))
            assert log["last_run"]["stopped_early"]

        # Our own budget also stops the run cleanly.
        with tempfile.TemporaryDirectory() as d:
            df4 = collect.collect_comments(_make_cfg(Path(d), budget=6), youtube=FakeYouTube())
            assert len(df4) < 176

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
