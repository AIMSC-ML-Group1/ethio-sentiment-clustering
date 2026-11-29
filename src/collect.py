"""Stage 1 - collect public YouTube comments with the official Data API v3.

Takes in : settings from config.yaml (channel list, limits) and the API key.
Returns  : one table (pandas DataFrame) with one row per comment.
Saves    : data/raw/by_video/<video_id>.csv   one file per video (for resume)
           data/raw/comments_raw.csv          all comments, never edited later
           data/raw/collection_log.json       sources, URLs, dates, counts

Design decisions
----------------
* Only the official API is used (no web scraping), as the assignment and
  YouTube's terms require.
* Author names and author channel IDs are NOT saved. We do not need personal
  data for sentiment clustering, and YouTube's developer policies forbid
  storing information that identifies users without consent.
* Videos are found through each channel's "uploads" playlist (1 quota unit
  per call). We avoid ``search.list``, which has a much smaller daily limit.
* Every video is saved to its own file as soon as it is finished. If the
  run stops (network problem, quota), run it again: finished videos are
  skipped and no quota is wasted.

Quota: every API call in this module costs 1 unit. About 25 units per channel.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httplib2
import pandas as pd
from googleapiclient.errors import HttpError

from .config import get_api_key
from .utils import add_video_urls, get_logger, load_csv, save_csv, save_json, utc_now, video_url

logger = get_logger("collect")

# Column order of the raw dataset.
RAW_COLUMNS: list[str] = [
    "comment_id",           # YouTube ID of the comment
    "text",                 # the comment text (plain text)
    "published_at",         # when the comment was posted (UTC)
    "platform",             # always "YouTube" in this project
    "source",               # media channel name, e.g. "EBC"
    "channel_id",           # ID of the MEDIA channel (not of the commenter)
    "video_id",             # ID of the video the comment belongs to
    "video_url",            # link to the video (source information for the dataset)
    "video_title",
    "video_published_at",
    "video_category_id",    # YouTube category number, e.g. 25 = News & Politics
    "like_count",
    "reply_count",
    "is_reply",             # True if the row is a reply to another comment
    "parent_id",            # for replies: ID of the top-level comment
    "collected_at",         # when we downloaded it (UTC)
]

_QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded"}
_RETRY_REASONS = {"rateLimitExceeded", "userRateLimitExceeded", "backendError", "processingFailure"}
_RETRY_STATUS = {500, 502, 503, 504}


# --------------------------------------------------------------------------- #
# Errors and quota tracking
# --------------------------------------------------------------------------- #
class QuotaExceededError(RuntimeError):
    """Our own budget, or YouTube's daily quota, is used up."""


class YouTubeApiError(RuntimeError):
    """An API call failed. The message never contains the URL or the key."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(f"YouTube API error (status={status}, reason={reason or 'unknown'})")
        self.status = status
        self.reason = reason


@dataclass
class QuotaTracker:
    """Counts the API units we spend and stops us before we pass the budget."""

    budget: int
    used: int = 0

    def spend(self, units: int = 1) -> None:
        if self.used + units > self.budget:
            raise QuotaExceededError(f"Own quota budget reached ({self.used}/{self.budget} units).")
        self.used += units


# --------------------------------------------------------------------------- #
# Low-level API helpers
# --------------------------------------------------------------------------- #
def build_youtube_client(api_key: str) -> Any:
    """Create the official YouTube API client object."""
    from googleapiclient.discovery import build

    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)


def _http_error_info(err: HttpError) -> tuple[int, str]:
    """Extract (HTTP status, reason word) from an API error, e.g. (403, 'commentsDisabled')."""
    status = int(getattr(err.resp, "status", 0) or 0)
    reason = ""
    try:
        content = err.content.decode("utf-8") if isinstance(err.content, bytes) else str(err.content)
        errors = json.loads(content).get("error", {}).get("errors", [])
        if errors:
            reason = str(errors[0].get("reason", ""))
    except Exception:
        pass
    return status, reason


def _execute(make_request: Callable[[], Any], quota: QuotaTracker, max_retries: int) -> dict[str, Any]:
    """Run one API call with retries for temporary problems.

    Args:
        make_request: function that builds a NEW request object each time.
        quota: tracker; 1 unit is counted for every attempt (failed calls
            also cost quota at YouTube).
        max_retries: how many times to try before giving up.

    Raises:
        QuotaExceededError: quota is used up (do not retry today).
        YouTubeApiError: any other failure (after retries, if retryable).
    """
    last = YouTubeApiError(0, "unknown")
    for attempt in range(max_retries):
        quota.spend(1)
        try:
            return make_request().execute()
        except HttpError as err:
            status, reason = _http_error_info(err)
            if reason in _QUOTA_REASONS:
                raise QuotaExceededError("YouTube daily quota exceeded. Try again after midnight Pacific Time.") from None
            last = YouTubeApiError(status, reason)
            if status not in _RETRY_STATUS and reason not in _RETRY_REASONS:
                raise last from None  # permanent error: retrying will not help
        except (OSError, httplib2.HttpLib2Error) as err:  # network problems, timeouts
            last = YouTubeApiError(0, f"network_error:{type(err).__name__}")
        wait = min(2**attempt + random.random(), 60)
        logger.warning("Temporary problem (%s). Retry %d/%d in %.1f s.", last, attempt + 1, max_retries, wait)
        time.sleep(wait)
    raise last


# --------------------------------------------------------------------------- #
# Channels and videos
# --------------------------------------------------------------------------- #
def resolve_channel(youtube: Any, channel_cfg: dict[str, Any], quota: QuotaTracker, max_retries: int) -> dict[str, str]:
    """Turn a handle (``@EBCworld``) or channel ID into channel details.

    Returns:
        dict with name, handle, channel_id, title, uploads_playlist_id, url.

    Raises:
        ValueError: config entry is incomplete, or the channel does not exist.
    """
    name = str(channel_cfg.get("name", "")).strip()
    handle = str(channel_cfg.get("handle", "") or "").strip()
    channel_id = str(channel_cfg.get("channel_id", "") or "").strip()
    if not name or not (handle or channel_id):
        raise ValueError(f"Channel entry needs 'name' and 'handle' or 'channel_id': {channel_cfg}")
    if "PUT_HANDLE_HERE" in handle:
        raise ValueError(f"Channel '{name}': replace PUT_HANDLE_HERE with the real handle.")

    selector = {"id": channel_id} if channel_id else {"forHandle": handle}
    response = _execute(
        lambda: youtube.channels().list(part="snippet,contentDetails", **selector), quota, max_retries
    )
    items = response.get("items", [])
    if not items:
        raise ValueError(f"Channel '{name}' not found on YouTube ({handle or channel_id}).")
    item = items[0]
    return {
        "name": name,
        "handle": handle,
        "channel_id": item["id"],
        "title": item.get("snippet", {}).get("title", ""),
        "uploads_playlist_id": item["contentDetails"]["relatedPlaylists"]["uploads"],
        "url": f"https://www.youtube.com/channel/{item['id']}",
    }


def list_recent_video_ids(youtube: Any, playlist_id: str, limit: int, quota: QuotaTracker, max_retries: int) -> list[str]:
    """Return the IDs of the newest ``limit`` uploads of a channel."""
    video_ids: list[str] = []
    page_token: str | None = None
    while len(video_ids) < limit:
        response = _execute(
            lambda: youtube.playlistItems().list(
                part="contentDetails", playlistId=playlist_id, maxResults=50, pageToken=page_token
            ),
            quota,
            max_retries,
        )
        for item in response.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                video_ids.append(vid)
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return video_ids[:limit]


def get_video_details(youtube: Any, video_ids: list[str], quota: QuotaTracker, max_retries: int) -> list[dict[str, Any]]:
    """Fetch title, date, category and comment count for videos (50 per call)."""
    videos: list[dict[str, Any]] = []
    for start in range(0, len(video_ids), 50):
        chunk = video_ids[start : start + 50]
        response = _execute(
            lambda: youtube.videos().list(part="snippet,statistics", id=",".join(chunk)),
            quota,
            max_retries,
        )
        for item in response.get("items", []):
            snippet = item.get("snippet", {})
            # "commentCount" is missing when comments are turned off.
            count = item.get("statistics", {}).get("commentCount")
            videos.append(
                {
                    "video_id": item["id"],
                    "title": snippet.get("title", ""),
                    "published_at": snippet.get("publishedAt", ""),
                    "category_id": str(snippet.get("categoryId", "")),
                    "comment_count": int(count) if count is not None else 0,
                }
            )
    return videos


def select_videos(
    videos: list[dict[str, Any]],
    n: int,
    min_comments: int,
    max_per_video: int | None = None,
    max_per_channel: int | None = None,
) -> list[dict[str, Any]]:
    """Keep videos with enough comments and return up to ``n`` of the most commented.

    ``max_per_channel`` stops adding videos once the expected number of
    comments (each video counted as at most ``max_per_video``) reaches the
    cap. Without it, one very active channel can make up most of the data
    and dominate the sentiment-by-source comparison.
    """
    enough = sorted((v for v in videos if v["comment_count"] >= min_comments),
                    key=lambda v: v["comment_count"], reverse=True)[:n]
    if not max_per_channel:
        return enough
    chosen, expected = [], 0
    for v in enough:
        if expected >= max_per_channel:
            break
        chosen.append(v)
        expected += min(v["comment_count"], max_per_video) if max_per_video else v["comment_count"]
    return chosen


# --------------------------------------------------------------------------- #
# Comments
# --------------------------------------------------------------------------- #
def _comment_row(
    comment: dict[str, Any],
    video: dict[str, Any],
    channel: dict[str, str],
    platform: str,
    reply_count: int,
    parent_id: str | None,
    collected_at: str,
) -> dict[str, Any]:
    """Convert one API comment into one row. Author fields are left out on purpose."""
    snippet = comment.get("snippet", {})
    # With textFormat=plainText, textDisplay is plain text. textOriginal is a fallback.
    text = snippet.get("textDisplay") or snippet.get("textOriginal") or ""
    return {
        "comment_id": comment.get("id", ""),
        "text": text,
        "published_at": snippet.get("publishedAt", ""),
        "platform": platform,
        "source": channel["name"],
        "channel_id": channel["channel_id"],
        "video_id": video["video_id"],
        "video_url": video_url(video["video_id"]),
        "video_title": video.get("title", ""),
        "video_published_at": video.get("published_at", ""),
        "video_category_id": video.get("category_id", ""),
        "like_count": int(snippet.get("likeCount", 0) or 0),
        "reply_count": int(reply_count or 0),
        "is_reply": parent_id is not None,
        "parent_id": parent_id,
        "collected_at": collected_at,
    }


def fetch_video_comments(
    youtube: Any,
    video: dict[str, Any],
    channel: dict[str, str],
    quota: QuotaTracker,
    *,
    platform: str = "YouTube",
    max_comments: int = 200,
    include_replies: bool = False,
    order: str = "time",
    max_retries: int = 5,
) -> tuple[list[dict[str, Any]], str]:
    """Download the comments of one video with ``commentThreads.list``.

    Returns:
        (rows, status). Status is one of: "ok", "empty", "comments_disabled",
        "not_found", "partial" (error after some pages), "error".

    Raises:
        QuotaExceededError: passed up so the caller can stop the whole run.
    """
    rows: list[dict[str, Any]] = []
    page_token: str | None = None
    part = "snippet,replies" if include_replies else "snippet"
    collected_at = utc_now()

    while len(rows) < max_comments:
        try:
            response = _execute(
                lambda: youtube.commentThreads().list(
                    part=part,
                    videoId=video["video_id"],
                    maxResults=100,          # the API maximum per page
                    order=order,
                    textFormat="plainText",  # no HTML tags in the text
                    pageToken=page_token,
                ),
                quota,
                max_retries,
            )
        except YouTubeApiError as err:
            if err.reason == "commentsDisabled":
                return [], "comments_disabled"
            if err.status == 404:
                return [], "not_found"
            logger.warning("Video %s: %s", video["video_id"], err)
            return rows[:max_comments], ("partial" if rows else "error")

        for thread in response.get("items", []):
            thread_snippet = thread.get("snippet", {})
            top = thread_snippet.get("topLevelComment")
            if not top:
                continue
            rows.append(
                _comment_row(top, video, channel, platform, thread_snippet.get("totalReplyCount", 0), None, collected_at)
            )
            if include_replies:
                # Note: the API returns only some replies here, not always all.
                for reply in thread.get("replies", {}).get("comments", []):
                    rows.append(_comment_row(reply, video, channel, platform, 0, top.get("id"), collected_at))

        page_token = response.get("nextPageToken")
        if not page_token:
            break

    rows = rows[:max_comments]
    return rows, ("ok" if rows else "empty")


# --------------------------------------------------------------------------- #
# Merging and documentation
# --------------------------------------------------------------------------- #
def merge_raw_files(by_video_dir: Path) -> pd.DataFrame:
    """Join all per-video files into one table and drop repeated comment IDs."""
    files = sorted(by_video_dir.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = pd.concat([load_csv(f) for f in files], ignore_index=True)
    df = add_video_urls(df.reindex(columns=RAW_COLUMNS))  # files saved before video_url existed
    return df.drop_duplicates(subset="comment_id", keep="first").reset_index(drop=True)


def build_collection_log(df: pd.DataFrame, cfg: dict[str, Any], run_info: dict[str, Any]) -> dict[str, Any]:
    """Create the documentation of the collection (deliverable 2 uses this)."""
    videos: list[dict[str, Any]] = []
    for video_id, group in df.groupby("video_id", sort=False):
        videos.append(
            {
                "video_id": video_id,
                "video_url": video_url(video_id),
                "source": group["source"].iloc[0],
                "video_title": group["video_title"].iloc[0],
                "video_published_at": group["video_published_at"].iloc[0],
                "comments_collected": int(len(group)),
            }
        )
    has_rows = len(df) > 0
    return {
        "platform": cfg["collection"].get("platform", "YouTube"),
        "method": "YouTube Data API v3 (official API, API key, public data only). "
        "Endpoints: channels.list, playlistItems.list, videos.list, commentThreads.list.",
        "personal_data": "Author names and author channel IDs were not requested for storage and are not saved.",
        "video_selection_rule": "Newest `scan_recent_videos` uploads per channel; keep videos with at least "
        "`min_comments_per_video` comments; take the most commented, up to `videos_per_channel` videos and "
        "about `max_comments_per_channel` comments per channel (each video gives at most "
        "`max_comments_per_video`).",
        "collection_period_utc": {
            "first": df["collected_at"].min() if has_rows else None,
            "last": df["collected_at"].max() if has_rows else None,
        },
        "comment_dates_utc": {
            "earliest": df["published_at"].min() if has_rows else None,
            "latest": df["published_at"].max() if has_rows else None,
        },
        "totals": {
            "comments": int(len(df)),
            "videos": int(df["video_id"].nunique()),
            "sources": int(df["source"].nunique()),
            "comments_per_source": {k: int(v) for k, v in df["source"].value_counts().items()},
        },
        "settings": cfg["collection"],
        "last_run": run_info,
        "videos": videos,
    }


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def collect_comments(cfg: dict[str, Any], youtube: Any | None = None, overwrite: bool = False) -> pd.DataFrame:
    """Run the whole collection stage.

    Args:
        cfg: settings from :func:`src.config.load_config`.
        youtube: an API client. Default: built from the API key. (Tests pass
            a fake client here, so the code can be checked without a key.)
        overwrite: True = download again even if a video file already exists.

    Returns:
        The raw dataset (also saved as data/raw/comments_raw.csv).
    """
    col = cfg["collection"]
    raw_dir: Path = Path(cfg["paths"]["raw_dir"])
    by_video_dir = raw_dir / "by_video"
    by_video_dir.mkdir(parents=True, exist_ok=True)

    channels_cfg = col.get("channels") or []
    if len(channels_cfg) < 3:
        logger.warning("Only %d channel(s) in config. The assignment requires at least 3.", len(channels_cfg))

    if youtube is None:
        youtube = build_youtube_client(get_api_key())

    quota = QuotaTracker(budget=int(col.get("quota_budget", 2000)))
    max_retries = int(col.get("max_retries", 5))
    run_info: dict[str, Any] = {"started_utc": utc_now(), "channels": [], "video_status": [], "stopped_early": None}

    try:
        for channel_cfg in channels_cfg:
            # ---- 1. find the channel ------------------------------------- #
            try:
                channel = resolve_channel(youtube, channel_cfg, quota, max_retries)
            except (ValueError, YouTubeApiError) as err:
                logger.error("Skipping channel: %s", err)
                run_info["channels"].append({"name": channel_cfg.get("name"), "status": f"skipped: {err}"})
                continue
            logger.info("Channel '%s' = YouTube channel '%s' (%s)", channel["name"], channel["title"], channel["channel_id"])

            # ---- 2. choose the videos ------------------------------------ #
            try:
                manual_ids = [str(v) for v in (channel_cfg.get("video_ids") or [])]
                if manual_ids:
                    videos = get_video_details(youtube, manual_ids, quota, max_retries)
                else:
                    recent = list_recent_video_ids(
                        youtube, channel["uploads_playlist_id"], int(col.get("scan_recent_videos", 100)), quota, max_retries
                    )
                    details = get_video_details(youtube, recent, quota, max_retries)
                    videos = select_videos(
                        details,
                        int(col.get("videos_per_channel", 10)),
                        int(col.get("min_comments_per_video", 50)),
                        max_per_video=int(col.get("max_comments_per_video", 200)),
                        max_per_channel=int(col.get("max_comments_per_channel") or 0) or None,
                    )
            except YouTubeApiError as err:
                logger.error("Channel '%s': could not list videos (%s). Skipping.", channel["name"], err)
                run_info["channels"].append({**channel, "status": f"skipped: {err}"})
                continue
            run_info["channels"].append({**channel, "status": "ok", "videos_selected": len(videos)})
            if not videos:
                logger.warning("Channel '%s': no video has enough comments. Lower min_comments_per_video?", channel["name"])

            # ---- 3. download the comments, one file per video ------------ #
            for video in videos:
                out_file = by_video_dir / f"{video['video_id']}.csv"
                if out_file.exists() and not overwrite:
                    logger.info("  %s already downloaded - skipped.", video["video_id"])
                    run_info["video_status"].append({"video_id": video["video_id"], "source": channel["name"], "status": "cached"})
                    continue
                rows, status = fetch_video_comments(
                    youtube,
                    video,
                    channel,
                    quota,
                    platform=str(col.get("platform", "YouTube")),
                    max_comments=int(col.get("max_comments_per_video", 200)),
                    include_replies=bool(col.get("include_replies", False)),
                    order=str(col.get("comment_order", "time")),
                    max_retries=max_retries,
                )
                if rows:
                    save_csv(pd.DataFrame(rows, columns=RAW_COLUMNS), out_file)
                logger.info("  %s: %d comments (%s)", video["video_id"], len(rows), status)
                run_info["video_status"].append(
                    {"video_id": video["video_id"], "source": channel["name"], "status": status, "comments": len(rows)}
                )
    except QuotaExceededError as err:
        # Not a crash: keep what we have. Run again later to continue.
        logger.error("Stopped early: %s Finished videos are saved.", err)
        run_info["stopped_early"] = str(err)

    # ---- 4. merge, save, document ---------------------------------------- #
    df = merge_raw_files(by_video_dir)
    save_csv(df, raw_dir / "comments_raw.csv")
    run_info["finished_utc"] = utc_now()
    run_info["quota_units_used"] = quota.used
    save_json(build_collection_log(df, cfg, run_info), raw_dir / "collection_log.json")

    n_sources = int(df["source"].nunique()) if len(df) else 0
    logger.info("Raw dataset: %d comments, %d videos, %d sources. Quota used: %d units.",
                len(df), df["video_id"].nunique() if len(df) else 0, n_sources, quota.used)
    if len(df) < 5000:
        logger.warning("Fewer than 5,000 comments. Add channels or raise videos_per_channel / max_comments_per_video.")
    if n_sources < 3:
        logger.warning("Fewer than 3 sources in the data. The assignment requires at least 3.")
    return df


if __name__ == "__main__":  # run as a script:  python -m src.collect
    from .config import load_config
    from .utils import set_seed, setup_logging

    _cfg = load_config()
    setup_logging(_cfg["paths"]["log_file"])
    set_seed(int(_cfg["project"]["seed"]))
    collect_comments(_cfg)
