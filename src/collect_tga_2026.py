"""Capture a TGA snapshot with established YouTube ingestion and approved Reddit OAuth."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from src.scraper_youtube import (
    YOUTUBE_VIDEOS_ENDPOINT,
    fetch_youtube_comments,
)

EVENT_ID = "tga_2026_december"
REGISTRY = Path(__file__).resolve().parents[1] / "data/reference" / f"{EVENT_ID}.json"


def now() -> datetime:
    return datetime.now(timezone.utc)


def request_json(endpoint, params, headers=None):
    request = Request(f"{endpoint}?{urlencode(params)}", headers=headers or {})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def error_status(error):
    # Exception URLs/bodies can contain API keys or other private details.
    if isinstance(error, HTTPError):
        if error.code == 403:
            try:
                reasons = json.load(error)["error"]["errors"]
                if any(reason["reason"] == "commentsDisabled" for reason in reasons):
                    return "comments_disabled"
            except (ValueError, KeyError, TypeError):
                pass
        return f"http_{error.code}"
    return type(error).__name__


def snapshot_youtube(video, destination, key, cap):
    video_id = video["video_id"]
    result = {"video_id": video_id, "started_at": now().isoformat()}
    if not key:
        return result | {"status": "missing_youtube_api_key", "ended_at": now().isoformat()}

    try:
        stats = request_json(YOUTUBE_VIDEOS_ENDPOINT, {
            "part": "snippet,contentDetails,statistics", "id": video_id, "key": key,
        })
        result["statistics_observed_at"] = now().isoformat()
        write_json(destination / f"youtube_video_{video_id}.json", stats)
        result["metadata_status"] = "ok" if stats.get("items") else "not_returned"
        if stats.get("items"):
            item = stats["items"][0]
            result["api_published_at"] = item.get("snippet", {}).get("publishedAt")
            result["statistics"] = item.get("statistics", {})
    except (URLError, OSError, ValueError) as error:
        result["metadata_status"] = error_status(error)

    result["comments_started_at"] = now().isoformat()
    try:
        rows = fetch_youtube_comments(video_id, max_results=cap, output_dir=destination)
        result.update(
            comments_status="ok" if rows else "empty",
            top_level_rows=len(rows),
            missing_created_at=sum(row.timestamp is None for row in rows),
            cap_reached=len(rows) == cap,
        )
    except (URLError, OSError, ValueError) as error:
        result["comments_status"] = error_status(error)
    return result | {"ended_at": now().isoformat()}


def snapshot_reddit(thread, destination, headers):
    thread_id = thread["id"]
    result = {"thread_id": thread_id, "role": thread["role"], "started_at": now().isoformat()}
    if headers:
        try:
            payload = request_json(
                f"https://oauth.reddit.com/r/{thread['subreddit']}/comments/{thread_id}",
                {"sort": "new", "limit": 500, "raw_json": 1},
                headers,
            )
            result["observed_at"] = now().isoformat()
            write_json(destination / f"reddit_thread_{thread_id}.json", payload)
            post_listing, comment_listing = payload
            posts = post_listing["data"]["children"]
            comments = comment_listing["data"]["children"]
            result["status"] = "listing_saved"
            if posts:
                post = posts[0]["data"]
                result["thread_statistics"] = {
                    field: post.get(field)
                    for field in ("created_utc", "score", "num_comments", "upvote_ratio")
                }
            result["top_level_rows_returned"] = sum(
                child["kind"] == "t1" for child in comments
            )
            result["unexpanded_top_level_placeholders"] = sum(
                child["kind"] == "more" for child in comments
            )
        except (URLError, OSError, ValueError, KeyError, TypeError) as error:
            result["status"] = error_status(error)
    else:
        result["status"] = "missing_approved_reddit_token_or_user_agent"
    return result | {"ended_at": now().isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, choices=(
        "earliest", "1h", "3h", "6h", "12h", "24h", "48h", "72h", "168h",
    ))
    parser.add_argument("--video-id", help="Collect only this upload at its own offset")
    parser.add_argument("--youtube-cap", type=int, default=20000)
    parser.add_argument("--include-reddit", action="store_true")
    args = parser.parse_args()
    if args.youtube_cap < 1:
        parser.error("--youtube-cap must be positive")

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    videos = [
        video for video in registry["youtube_videos"]
        if args.video_id is None or video["video_id"] == args.video_id
    ]
    if not videos:
        parser.error("Unknown video ID")

    load_dotenv()
    os.umask(0o077)
    started = now()
    destination = REGISTRY.parents[1] / "private/raw" / EVENT_ID / started.strftime(
        "%Y%m%dT%H%M%S.%fZ",
    )
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        "event_id": EVENT_ID,
        "requested_snapshot": args.snapshot,
        "started_at": started.isoformat(),
        "youtube_top_level_cap_per_video": args.youtube_cap,
        "youtube": [],
        "reddit": [],
    }
    key = os.getenv("YOUTUBE_API_KEY")
    for video in videos:
        result = snapshot_youtube(video, destination, key, args.youtube_cap)
        result["target_at"] = video["planned_snapshots"].get(args.snapshot)
        manifest["youtube"].append(result)
        write_json(destination / "manifest.json", manifest)

    if args.include_reddit:
        token = os.getenv("REDDIT_ACCESS_TOKEN")
        agent = os.getenv("REDDIT_USER_AGENT")
        headers = (
            {"Authorization": f"Bearer {token}", "User-Agent": agent}
            if token and agent else None
        )
        reddit_clock = next(
            video for video in registry["youtube_videos"]
            if video["video_id"] == registry["reddit_clock_video_id"]
        )
        for thread in registry["reddit_threads"]:
            result = snapshot_reddit(thread, destination, headers)
            result["target_at"] = reddit_clock["planned_snapshots"].get(args.snapshot)
            manifest["reddit"].append(result)
            write_json(destination / "manifest.json", manifest)

    manifest["ended_at"] = now().isoformat()
    write_json(destination / "manifest.json", manifest)
    print(destination / "manifest.json")
    if not any(
        row.get("metadata_status") == "ok" or row.get("comments_status") in {"ok", "empty"}
        for row in manifest["youtube"]
    ) and not any(row["status"] == "listing_saved" for row in manifest["reddit"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
