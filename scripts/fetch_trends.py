"""Fetch weekly Google Trends interest for the H1 experiment.

    python scripts/fetch_trends.py --start 2021-12-13 --end 2026-12-12

Writes ``data/reference/trends/kh4_trends_weekly.csv`` (``date,index``) and a
``.meta.json`` sidecar recording the request. Ranges from about nine months
to five years return Sunday-start weekly values on one 0-100 scale; longer
ranges return monthly values, which the script refuses.

Google Trends values are sampled, so a repeat request can differ slightly. The
sidecar records when the request was made; re-fetching is a new input with a
new hash, not a correction.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecasting.incremental import TRENDS_KEYWORD  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "data/reference/trends/kh4_trends_weekly.csv"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keyword", default=TRENDS_KEYWORD)
    parser.add_argument("--start", default="2021-12-13")
    parser.add_argument("--end", required=True)
    parser.add_argument("--geo", default="", help="Empty for worldwide")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    from pytrends.request import TrendReq

    timeframe = f"{args.start} {args.end}"
    client = TrendReq(hl="en-US", tz=0)
    client.build_payload([args.keyword], timeframe=timeframe, geo=args.geo, gprop="")
    frame = client.interest_over_time()
    if frame.empty:
        raise SystemExit("Google Trends returned no data")
    spacing = frame.index.to_series().diff().dropna().dt.days
    if not spacing.eq(7).all():
        raise SystemExit(
            f"Google returned {int(spacing.median())}-day spacing, not weekly. Weekly values "
            "come only for ranges of at most five years; shorten --start."
        )
    partial = bool(frame.get("isPartial", False).astype(bool).any())
    frame = frame[~frame["isPartial"].astype(bool)] if "isPartial" in frame else frame
    out = frame[[args.keyword]].rename(columns={args.keyword: "index"})
    out.index.name = "date"
    out.index = out.index.strftime("%Y-%m-%d")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output)
    meta = {
        "source": "Google Trends via pytrends interest_over_time",
        "keyword": args.keyword,
        "timeframe": timeframe,
        "geo": args.geo or "worldwide",
        "property": "web search",
        "tz": 0,
        "rows": len(out),
        "dropped_partial_final_period": partial,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(out)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
