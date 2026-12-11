"""Build an aggregate-only preliminary readout from a private TGA API snapshot."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.collect_tga_2026 import EVENT_ID, REGISTRY, write_json
from src.intent import add_intent_columns
from src.preprocess import clean_dataframe
from src.sentiment import score_dataframe
from src.temporal import ACTIONABLE_INTENTS

WINDOW_MINUTES = (5, 15, 20, 120, 1440, 10080)


def metrics(rows, window):
    n = len(rows)
    actionable = int(rows["intent_label"].isin(ACTIONABLE_INTENTS).sum()) if n else 0
    positive = int(rows["sentiment_label"].eq("positive").sum()) if n else 0
    return {
        "window": window,
        "scored_rows": n,
        "positive_rows": positive,
        "positive_share": round(positive / n, 6) if n else None,
        "mean_vader_compound": round(float(rows["vader_compound"].mean()), 6) if n else None,
        "rule_actionable_rows": actionable,
        "rule_actionable_share": round(actionable / n, 6) if n else None,
    }


def summarise_video(snapshot, video, observation):
    video_id = video["video_id"]
    result = {
        "video_id": video_id,
        "upload_language": video["upload_language"],
        "published_at": video["published_at"],
        "statistics_observed_at": observation.get("statistics_observed_at"),
        "statistics": {
            field: int(observation["statistics"][field])
            for field in ("viewCount", "likeCount", "commentCount")
            if field in observation.get("statistics", {})
        },
        "comments_status": observation.get("comments_status", observation.get("status")),
    }
    if result["comments_status"] != "ok":
        return result

    raw = pd.read_csv(snapshot / f"youtube_comments_{video_id}.csv", dtype={"id": str})
    if len(raw) != observation["top_level_rows"]:
        raise ValueError(f"CSV row count differs from the acquisition manifest for {video_id}")
    if video["upload_language"] != "en":
        return result | {"top_level_rows_collected": len(raw), "nlp_status": "separate_validation_required"}
    published_at = pd.Timestamp(video["published_at"])
    if pd.Timestamp(observation["api_published_at"]) != published_at:
        raise ValueError(f"Publication timestamp differs from the acquisition manifest for {video_id}")
    collection_start = pd.Timestamp(observation["comments_started_at"])
    collection_end = pd.Timestamp(observation["ended_at"])
    rows = clean_dataframe(raw)
    rows = rows[rows["text"].ne("")]
    rows = rows[rows["timestamp"].between(published_at, collection_end)]
    if not rows.empty:
        rows = add_intent_columns(score_dataframe(rows))
    age = rows["timestamp"] - published_at
    windows = []
    for minutes in WINDOW_MINUTES:
        width = pd.Timedelta(minutes=minutes)
        if collection_start >= published_at + width and not observation["cap_reached"]:
            windows.append(metrics(rows[age.lt(width)], f"{minutes}m"))
        else:
            windows.append({
                "window": f"{minutes}m",
                "status": "cap_reached" if observation["cap_reached"] else "window_open_at_fetch",
            })

    return result | {
        "comments_started_at": observation["comments_started_at"],
        "comments_finished_at": observation["ended_at"],
        "top_level_rows_collected": len(raw),
        "rows_excluded_from_scoring": len(raw) - len(rows),
        "first_capture": metrics(rows, "all_eligible_snapshot_rows"),
        "windows": windows,
    }


def build_summary(snapshot):
    source = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if source["event_id"] != EVENT_ID:
        raise ValueError("Expected a TGA snapshot manifest")
    videos = {video["video_id"]: video for video in registry["youtube_videos"]}
    return {
        "event_id": EVENT_ID,
        "snapshot": source["requested_snapshot"],
        "started_at": source["started_at"],
        "ended_at": source["ended_at"],
        "nlp_baseline_commit": registry["nlp_freeze"]["baseline_commit"],
        "vader_version": version("vaderSentiment"),
        "method": "Deduplicated top-level rows, grouped by upload and elapsed time; English heuristics",
        "videos": [
            summarise_video(snapshot, videos[row["video_id"]], row)
            for row in source["youtube"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, build_summary(args.snapshot_directory))


if __name__ == "__main__":
    main()
