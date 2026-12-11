"""Collect current public replies for parents in an existing TGA snapshot."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError

from dotenv import load_dotenv

from src.collect_tga_2026 import EVENT_ID, REGISTRY, error_status, now, request_json, write_json

COMMENTS_ENDPOINT = "https://www.googleapis.com/youtube/v3/comments"


def fetch_parent(parent_id, key):
    started_at = now().isoformat()
    params = {"part": "snippet", "parentId": parent_id, "maxResults": 100,
              "textFormat": "plainText", "key": key}
    items = {}
    status = "ok"
    pages = 0
    try:
        while True:
            payload = request_json(COMMENTS_ENDPOINT, params)
            observed_at = now().isoformat()
            for item in payload.get("items", []):
                items[item["id"]] = {"observed_at": observed_at, "comment": item}
            pages += 1
            if not payload.get("nextPageToken"):
                break
            params["pageToken"] = payload["nextPageToken"]
    except (URLError, OSError, ValueError, KeyError) as error:
        status = error_status(error)
    return {
        "parent_id": parent_id,
        "status": status,
        "started_at": started_at,
        "ended_at": now().isoformat(),
        "pages": pages,
        "returned": len(items),
    }, items.values()


def collect(source, destination, key):
    totals = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for source_file in sorted(source.glob("youtube_comments_*.csv")):
            with source_file.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                parents = {}
                for row in reader:
                    reply_count = int(json.loads(row["metadata"])["reply_count"])
                    if reply_count:
                        parents[row["id"]] = reply_count
            video_id = source_file.stem.removeprefix("youtube_comments_")
            statuses = []
            with (destination / f"youtube_replies_{video_id}.jsonl").open(
                "w", encoding="utf-8",
            ) as stream:
                for status, replies in executor.map(lambda parent: fetch_parent(parent, key), parents):
                    statuses.append(status | {"previous_reply_count": parents[status["parent_id"]]})
                    for reply in replies:
                        stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
            totals.append({
                "video_id": video_id,
                "parents_selected": len(parents),
                "prior_snapshot_reply_count_sum": sum(parents.values()),
                "replies_returned": sum(status["returned"] for status in statuses),
                "parent_requests_failed": sum(status["status"] != "ok" for status in statuses),
                "parents": statuses,
            })
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-directory", required=True, type=Path)
    args = parser.parse_args()

    root = REGISTRY.parents[1] / "private/raw" / EVENT_ID
    source = args.snapshot_directory.resolve()
    if source.parent != root.resolve() or not source.is_dir():
        parser.error("Choose an existing direct child of the private TGA snapshot directory")

    load_dotenv()
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        parser.error("Missing YOUTUBE_API_KEY")

    os.umask(0o077)
    started = now()
    destination = root / started.strftime("replies_%Y%m%dT%H%M%S.%fZ")
    destination.mkdir()
    videos = collect(source, destination, key)
    write_json(destination / "manifest.json", {
        "event_id": EVENT_ID,
        "source_snapshot": source.name,
        "started_at": started.isoformat(),
        "ended_at": now().isoformat(),
        "sampling": "parents with positive reply_count in the source snapshot",
        "videos": videos,
    })
    print(destination / "manifest.json")
    if not videos or any(video["parent_requests_failed"] for video in videos):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
