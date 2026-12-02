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
* ONE institute (config ``institute``, here Ethio Telecom). Videos come from
  (1) the "uploads" playlist of each configured channel (1 quota unit per
  50 videos): every upload (with comments) of the institute's official channels, and only
  uploads whose TITLE names the institute on media channels; and (2)
  ``search.list`` for the configured queries, keeping only videos whose
  title names the institute. Which comments are about the institute is
  decided later, in the cleaning stage (src/relevance.py).
* Search results are saved in ``data/raw/search_results.json`` and reused,
  because one search call costs 100 quota units.
* Every video is saved to its own file as soon as it is finished. If the
  run stops (network problem, quota), run it again: finished videos are
  skipped and no quota is wasted.

Quota: every API call costs 1 unit, except search.list (100 units).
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
from .relevance import InstituteMatcher, build_matcher
from .utils import add_video_urls, get_logger, load_csv, save_csv, save_json, utc_now, video_url

logger = get_logger("collect")

# Column order of the raw dataset.
RAW_COLUMNS: list[str] = [
    "comment_id",           # YouTube ID of the comment
    "text",                 # the comment text (plain text)
    "published_at",         # when the comment was posted (UTC)
    "platform",             # always "YouTube" in this project
    "source",               # channel name, e.g. "Ethio telecom (official)" or "EBC"
    "source_type",          # official (the institute's own channel) / media / other
    "channel_id",           # ID of the channel that posted the video (not of the commenter)
    "video_id",             # ID of the video the comment belongs to
    "video_url",            # link to the video (source information for the dataset)
    "video_title",
    "video_published_at",
    "video_category_id",    # YouTube category number, e.g. 25 = News & Politics
    "like_count",
    "reply_count",
    "is_reply",             # True if the row is a reply to another comment
    "by_channel_owner",     # True if the channel that posted the video wrote this comment
                            # (e.g. Ethio Telecom answering a customer). Only this yes/no is
                            # kept; the author's ID itself is not stored.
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


def _execute(make_request: Callable[[], Any], quota: QuotaTracker, max_retries: int, units: int = 1) -> dict[str, Any]:
    """Run one API call with retries for temporary problems.

    Args:
        make_request: function that builds a NEW request object each time.
        quota: tracker; ``units`` are counted for every attempt (failed
            calls also cost quota at YouTube).
        max_retries: how many times to try before giving up.
        units: quota cost of one call (100 for search.list, else 1).

    Raises:
        QuotaExceededError: quota is used up (do not retry today).
        YouTubeApiError: any other failure (after retries, if retryable).
    """
    last = YouTubeApiError(0, "unknown")
    for attempt in range(max_retries):
        quota.spend(units)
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
        "source_type": str(channel_cfg.get("source_type", "media")),
    }


def list_recent_uploads(youtube: Any, playlist_id: str, limit: int, quota: QuotaTracker, max_retries: int) -> list[dict[str, str]]:
    """Return ``{"video_id", "title"}`` of the newest ``limit`` uploads of a channel.

    The title comes free with the playlist page, so title filtering costs
    no extra quota.
    """
    uploads: list[dict[str, str]] = []
    page_token: str | None = None
    while len(uploads) < limit:
        response = _execute(
            lambda: youtube.playlistItems().list(
                part="snippet,contentDetails", playlistId=playlist_id, maxResults=50, pageToken=page_token
            ),
            quota,
            max_retries,
        )
        for item in response.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                uploads.append({"video_id": vid, "title": str(item.get("snippet", {}).get("title", ""))})
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return uploads[:limit]


def list_recent_video_ids(youtube: Any, playlist_id: str, limit: int, quota: QuotaTracker, max_retries: int) -> list[str]:
    """Return the IDs of the newest ``limit`` uploads of a channel."""
    return [u["video_id"] for u in list_recent_uploads(youtube, playlist_id, limit, quota, max_retries)]


def search_videos(
    youtube: Any,
    search_cfg: dict[str, Any],
    quota: QuotaTracker,
    max_retries: int,
    cache_path: Path,
    refresh: bool = False,
) -> list[dict[str, str]]:
    """Find videos with ``search.list`` (100 units per call); results are cached.

    Returns:
        One entry per found video (first query that found it wins):
        ``{"video_id", "channel_id", "channel_title", "title", "found_by"}``.
    """
    cache: dict[str, Any] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    searches = cache.setdefault("searches", {})
    found: dict[str, dict[str, str]] = {}
    max_results = int(search_cfg.get("max_results", 50))
    # False after a search call failed, or with search.saved_only: true. Then only
    # the saved results are used (no new search calls, so quota goes to comments).
    api_ok = not bool(search_cfg.get("saved_only", False))
    try:
        for entry in search_cfg.get("queries") or []:
            # A query is text, or {"q": text, "orders": [...], "pages": n} to change
            # the orders or the number of result pages (50 videos each) for it.
            query = entry.get("q", "") if isinstance(entry, dict) else entry
            orders = (entry.get("orders") if isinstance(entry, dict) else None) or search_cfg.get("orders") or ["relevance"]
            pages = int((entry.get("pages") if isinstance(entry, dict) else None) or search_cfg.get("pages", 1))
            for order in orders:
                token: str | None = None
                for page in range(1, pages + 1):
                    key = f"{order}|{query}" + (f"|page{page}" if page > 1 else "")
                    if page > 1 and not token:
                        break  # the previous page was the last one
                    # Saved pages from before paging existed have no next_page_token: search again
                    # (once) when more pages are wanted, to learn where the next page starts.
                    stale = page < pages and "next_page_token" not in searches.get(key, {})
                    if (key not in searches or stale) and api_ok:
                        language = "am" if any("ሀ" <= ch <= "፿" for ch in str(query)) else "en"
                        try:
                            response = _execute(
                                lambda: youtube.search().list(
                                    part="snippet", q=str(query), type="video", maxResults=max_results,
                                    order=order, relevanceLanguage=language, pageToken=token,
                                ),
                                quota,
                                max_retries,
                                units=100,
                            )
                        except YouTubeApiError as err:
                            # e.g. 429 rateLimitExceeded: stop searching, but keep the
                            # saved results and go on to download comments.
                            logger.warning("Search stopped (%s). Saved search results are still used.", err)
                            api_ok = False
                        else:
                            items = []
                            for item in response.get("items", []):
                                vid = item.get("id", {}).get("videoId")
                                if not vid:
                                    continue  # a channel or playlist result
                                sn = item.get("snippet", {})
                                items.append({"video_id": vid, "channel_id": sn.get("channelId", ""),
                                              "channel_title": sn.get("channelTitle", ""), "title": sn.get("title", "")})
                            searches[key] = {"searched_utc": utc_now(), "items": items,
                                             "next_page_token": response.get("nextPageToken")}
                            save_json(cache, cache_path)  # save after every call: never pay twice
                            logger.info("Search %-8s %r page %d: %d videos", order, query, page, len(items))
                    if key not in searches:
                        break  # not searched (search stopped): no later pages either
                    token = searches[key].get("next_page_token")
                    label = f"search ({order}): {query}" + (f" (page {page})" if page > 1 else "")
                    for item in searches[key]["items"]:
                        found.setdefault(item["video_id"], {**item, "found_by": label})
    finally:
        if searches:
            save_json(cache, cache_path)
    return list(found.values())


def get_video_details(youtube: Any, video_ids: list[str], quota: QuotaTracker, max_retries: int) -> list[dict[str, Any]]:
    """Fetch title, channel, date, category and comment count for videos (50 per call)."""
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
                    "channel_id": snippet.get("channelId", ""),
                    "channel_title": snippet.get("channelTitle", ""),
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
        "source_type": channel.get("source_type", ""),
        "channel_id": channel["channel_id"],
        "video_id": video["video_id"],
        "video_url": video_url(video["video_id"]),
        "video_title": video.get("title", ""),
        "video_published_at": video.get("published_at", ""),
        "video_category_id": video.get("category_id", ""),
        "like_count": int(snippet.get("likeCount", 0) or 0),
        "reply_count": int(reply_count or 0),
        "is_reply": parent_id is not None,
        "by_channel_owner": bool(channel.get("channel_id"))
        and str(snippet.get("authorChannelId", {}).get("value", "")) == str(channel.get("channel_id")),
        "parent_id": parent_id,
        "collected_at": collected_at,
    }


def fetch_all_replies(youtube: Any, parent_id: str, quota: QuotaTracker, max_retries: int) -> list[dict[str, Any]]:
    """All replies of one comment thread (comments.list, 100 per call).

    Returns an empty list if the call fails (the caller then keeps the
    replies it already has). QuotaExceededError is passed up.
    """
    replies: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        try:
            response = _execute(
                lambda: youtube.comments().list(
                    part="snippet", parentId=parent_id, maxResults=100, textFormat="plainText", pageToken=page_token
                ),
                quota,
                max_retries,
            )
        except YouTubeApiError as err:
            logger.warning("Replies of %s: %s", parent_id, err)
            return []
        replies.extend(response.get("items", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            return replies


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
                # commentThreads gives at most 5 replies per thread. If the
                # thread has more, get all of them with comments.list (1 unit
                # per 100 replies): long threads under complaint videos are
                # discussions about the institute.
                replies = thread.get("replies", {}).get("comments", [])
                total = int(thread_snippet.get("totalReplyCount", 0) or 0)
                if total > len(replies):
                    replies = fetch_all_replies(youtube, top.get("id", ""), quota, max_retries) or replies
                for reply in replies:
                    rows.append(_comment_row(reply, video, channel, platform, 0, top.get("id"), collected_at))

        page_token = response.get("nextPageToken")
        if not page_token:
            break

    rows = rows[:max_comments]
    return rows, ("ok" if rows else "empty")


# --------------------------------------------------------------------------- #
# Merging and documentation
# --------------------------------------------------------------------------- #
def merge_raw_files(by_video_dir: Path, exclude_channel_ids: set[str] | None = None) -> pd.DataFrame:
    """Join all per-video files into one table and drop repeated comment IDs.

    Files of channels in ``exclude_channel_ids`` are left out, so adding a
    channel to ``search.exclude_channel_ids`` also removes comments that an
    earlier run already downloaded from it.
    """
    files = sorted(by_video_dir.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = pd.concat([load_csv(f) for f in files], ignore_index=True)
    df = add_video_urls(df.reindex(columns=RAW_COLUMNS))  # files saved before video_url existed
    if exclude_channel_ids:
        dropped = df["channel_id"].astype(str).isin(exclude_channel_ids)
        if dropped.any():
            logger.info("Left out %d comments of excluded channels.", int(dropped.sum()))
        df = df[~dropped]
    return df.drop_duplicates(subset="comment_id", keep="first").reset_index(drop=True)


def build_collection_log(df: pd.DataFrame, cfg: dict[str, Any], run_info: dict[str, Any]) -> dict[str, Any]:
    """Create the documentation of the collection (deliverable 2 uses this)."""
    found_by = {v["video_id"]: v.get("found_by", "") for v in run_info.get("video_status", [])}
    videos: list[dict[str, Any]] = []
    for video_id, group in df.groupby("video_id", sort=False):
        videos.append(
            {
                "video_id": video_id,
                "video_url": video_url(video_id),
                "source": group["source"].iloc[0],
                "source_type": group["source_type"].iloc[0] if "source_type" in group else "",
                "video_title": group["video_title"].iloc[0],
                "video_published_at": group["video_published_at"].iloc[0],
                "found_by": found_by.get(video_id, ""),
                "comments_collected": int(len(group)),
            }
        )
    has_rows = len(df) > 0
    inst = cfg.get("institute") or {}
    search = cfg["collection"].get("search") or {}
    return {
        "platform": cfg["collection"].get("platform", "YouTube"),
        "institute": inst.get("name", ""),
        "method": "YouTube Data API v3 (official API, API key, public data only). "
        "Endpoints: channels.list, playlistItems.list, search.list, videos.list, commentThreads.list, comments.list (replies).",
        "personal_data": "Author names and author channel IDs were not requested for storage and are not saved.",
        "video_selection_rule": "(1) Configured channels: newest `scan_recent_videos` uploads; on the institute's "
        "official channels every upload, on media channels only uploads whose title names the institute "
        "(`institute.name_terms`). (2) YouTube search (search.list) for the `search.queries`; a found video is kept "
        "only if its title names the institute. For every channel: keep videos with at least "
        "`min_comments_per_video` comments; take the most commented, up to `videos_per_channel` videos and about "
        "`max_comments_per_channel` comments (each video gives at most `max_comments_per_video`). "
        "Which comments are about the institute is decided in the cleaning stage (rule 6).",
        "search_queries": [q.get("q", "") if isinstance(q, dict) else str(q) for q in (search.get("queries") or [])]
        if search.get("enabled", False) else [],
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
            "comments_per_source_type": (
                {k: int(v) for k, v in df["source_type"].value_counts().items()} if "source_type" in df else {}
            ),
        },
        "settings": cfg["collection"],
        "last_run": run_info,
        "videos": videos,
    }


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def _limits(col: dict[str, Any], channel_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Video selection limits; a channel entry may override the global values."""
    over = channel_cfg or {}

    def get(key: str, default: Any) -> Any:
        return over[key] if key in over else col.get(key, default)

    cap = get("max_comments_per_channel", None)
    return {
        "scan": int(get("scan_recent_videos", 100)),
        "n": int(get("videos_per_channel", 10)),
        "min_comments": int(get("min_comments_per_video", 50)),
        "max_per_video": int(col.get("max_comments_per_video", 200)),
        "max_per_channel": int(cap) if cap else None,
    }


def collect_comments(cfg: dict[str, Any], youtube: Any | None = None, overwrite: bool = False) -> pd.DataFrame:
    """Run the whole collection stage.

    Args:
        cfg: settings from :func:`src.config.load_config`.
        youtube: an API client. Default: built from the API key. (Tests pass
            a fake client here, so the code can be checked without a key.)
        overwrite: True = download again even if a video file already exists
            (and search again instead of using the saved search results).

    Returns:
        The raw dataset (also saved as data/raw/comments_raw.csv).
    """
    col = cfg["collection"]
    raw_dir: Path = Path(cfg["paths"]["raw_dir"])
    by_video_dir = raw_dir / "by_video"
    by_video_dir.mkdir(parents=True, exist_ok=True)
    matcher: InstituteMatcher = build_matcher(cfg)
    if not matcher.active:
        logger.warning("No institute.name_terms in config: videos are not filtered by title.")

    channels_cfg = col.get("channels") or []
    search_cfg = col.get("search") or {}
    if len(channels_cfg) < 3 and not search_cfg.get("enabled", False):
        logger.warning("Only %d channel(s) in config. The assignment requires at least 3.", len(channels_cfg))

    if youtube is None:
        youtube = build_youtube_client(get_api_key())

    quota = QuotaTracker(budget=int(col.get("quota_budget", 2000)))
    max_retries = int(col.get("max_retries", 5))
    run_info: dict[str, Any] = {"started_utc": utc_now(), "channels": [], "video_status": [], "stopped_early": None}
    taken: set[str] = set()                         # videos already chosen (download each once)
    known: dict[str, dict[str, Any]] = {}           # channel_id -> configured channel details

    def download(videos: list[dict[str, Any]], channel: dict[str, Any]) -> None:
        for video in videos:
            out_file = by_video_dir / f"{video['video_id']}.csv"
            status_row = {"video_id": video["video_id"], "source": channel["name"], "found_by": video.get("found_by", "")}
            if out_file.exists() and not overwrite:
                logger.info("  %s already downloaded - skipped.", video["video_id"])
                run_info["video_status"].append({**status_row, "status": "cached"})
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
            run_info["video_status"].append({**status_row, "status": status, "comments": len(rows)})

    used: dict[str, list[int]] = {}               # channel_id -> [videos chosen, expected comments]

    def choose(details: list[dict[str, Any]], lim: dict[str, Any], channel_id: str) -> list[dict[str, Any]]:
        """Select videos; a channel's limits count what it already got (configured AND search)."""
        n_used, expected_used = used.setdefault(channel_id, [0, 0])
        n_left = lim["n"] - n_used
        cap = lim["max_per_channel"]
        cap_left = None if cap is None else cap - expected_used
        if n_left <= 0 or (cap_left is not None and cap_left <= 0):
            return []
        fresh = [v for v in details if v["video_id"] not in taken]
        chosen = select_videos(fresh, n_left, lim["min_comments"],
                               max_per_video=lim["max_per_video"], max_per_channel=cap_left)
        taken.update(v["video_id"] for v in chosen)
        used[channel_id][0] += len(chosen)
        used[channel_id][1] += sum(min(v["comment_count"], lim["max_per_video"]) for v in chosen)
        return chosen

    try:
        # ---- A. configured channels -------------------------------------- #
        for channel_cfg in channels_cfg:
            try:
                channel = resolve_channel(youtube, channel_cfg, quota, max_retries)
            except (ValueError, YouTubeApiError) as err:
                logger.error("Skipping channel: %s", err)
                run_info["channels"].append({"name": channel_cfg.get("name"), "status": f"skipped: {err}"})
                continue
            known[channel["channel_id"]] = {**channel, "cfg": channel_cfg}
            logger.info("Channel '%s' = YouTube channel '%s' (%s)", channel["name"], channel["title"], channel["channel_id"])
            lim = _limits(col, channel_cfg)
            title_filter = bool(channel_cfg.get("title_filter", True)) and matcher.active
            manual_ids = [str(v) for v in (channel_cfg.get("video_ids") or [])]
            try:
                if manual_ids:
                    details = get_video_details(youtube, manual_ids, quota, max_retries)
                else:
                    uploads = list_recent_uploads(youtube, channel["uploads_playlist_id"], lim["scan"], quota, max_retries)
                    if title_filter:
                        uploads = [u for u in uploads if matcher.names_institute(u["title"])]
                    details = get_video_details(youtube, [u["video_id"] for u in uploads], quota, max_retries)
                for v in details:
                    v["found_by"] = ("manual list" if manual_ids
                                     else "uploads, title names the institute" if title_filter else "uploads")
                if manual_ids:  # a hand-picked list is used as it is (no selection rules)
                    videos = [v for v in details if v["video_id"] not in taken]
                    taken.update(v["video_id"] for v in videos)
                    known_ids = {v["video_id"] for v in details}
                    # Videos the API did not return (e.g. deleted) are still tried, so their status is logged.
                    videos += [{"video_id": vid, "title": "", "comment_count": 0, "found_by": "manual list"}
                               for vid in manual_ids if vid not in known_ids and vid not in taken]
                    taken.update(manual_ids)
                else:
                    videos = choose(details, lim, channel["channel_id"])
            except YouTubeApiError as err:
                logger.error("Channel '%s': could not list videos (%s). Skipping.", channel["name"], err)
                run_info["channels"].append({**channel, "status": f"skipped: {err}"})
                continue
            run_info["channels"].append({**channel, "status": "ok", "found_by": "configured",
                                         "title_filter": title_filter, "videos_selected": len(videos)})
            if not videos:
                logger.warning("Channel '%s': no video qualifies (title / min_comments_per_video).", channel["name"])
            download(videos, channel)

        # ---- B. YouTube search ------------------------------------------- #
        if search_cfg.get("enabled", False):
            found = search_videos(youtube, search_cfg, quota, max_retries, raw_dir / "search_results.json",
                                  refresh=overwrite)
            excluded = {str(c) for c in (search_cfg.get("exclude_channel_ids") or [])}
            candidates = [f for f in found if f["video_id"] not in taken and f["channel_id"] not in excluded
                          and (not matcher.active or matcher.names_institute(f["title"]))]
            logger.info("Search: %d videos found, %d new with a title that names the institute.",
                        len(found), len(candidates))
            first_query = {f["video_id"]: f["found_by"] for f in candidates}
            details = get_video_details(youtube, [f["video_id"] for f in candidates], quota, max_retries)
            groups: dict[str, list[dict[str, Any]]] = {}
            for v in details:
                v["found_by"] = first_query.get(v["video_id"], "search")
                groups.setdefault(v["channel_id"], []).append(v)
            # Channels with the most comments first, so a quota stop loses the small ones.
            per_video = _limits(col)["max_per_video"]
            order = sorted(groups, key=lambda c: -sum(min(v["comment_count"], per_video) for v in groups[c]))
            for cid in order:
                if cid in known:  # a configured channel (e.g. an older EBS video found by search)
                    channel = {k: v for k, v in known[cid].items() if k != "cfg"}
                    lim = _limits(col, known[cid]["cfg"])
                else:
                    title = groups[cid][0].get("channel_title", "") or cid
                    channel = {"name": title, "handle": "", "channel_id": cid, "title": title,
                               "url": f"https://www.youtube.com/channel/{cid}", "source_type": "other"}
                    lim = _limits(col)
                videos = choose(groups[cid], lim, cid)
                if not videos:
                    continue
                run_info["channels"].append({**channel, "status": "ok", "found_by": "search",
                                             "videos_selected": len(videos)})
                download(videos, channel)
    except QuotaExceededError as err:
        # Not a crash: keep what we have. Run again later to continue.
        logger.error("Stopped early: %s Finished videos are saved.", err)
        run_info["stopped_early"] = str(err)

    # ---- C. merge, save, document ---------------------------------------- #
    df = merge_raw_files(by_video_dir, {str(c) for c in (search_cfg.get("exclude_channel_ids") or [])})
    save_csv(df, raw_dir / "comments_raw.csv")
    run_info["finished_utc"] = utc_now()
    run_info["quota_units_used"] = quota.used
    save_json(build_collection_log(df, cfg, run_info), raw_dir / "collection_log.json")

    n_sources = int(df["source"].nunique()) if len(df) else 0
    logger.info("Raw dataset: %d comments, %d videos, %d sources. Quota used: %d units.",
                len(df), df["video_id"].nunique() if len(df) else 0, n_sources, quota.used)
    if len(df) < 5000:
        logger.warning("Fewer than 5,000 comments. Add channels or search queries, or raise the limits.")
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
