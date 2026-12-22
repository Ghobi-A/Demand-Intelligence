"""Small read-only API over the published recommendations.

    RECSYS_DB=data/private/recsys/service/recommendations.sqlite uvicorn src.recsys.service:app

It never fits or loads a model: each request is one lookup by primary key. Unknown players
get the recent-popularity list, and the response says which source was used.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel

DEFAULT_DATABASE = "data/private/recsys/service/recommendations.sqlite"
MAX_AGE_HOURS = 36  # one nightly run may be missed before the results count as stale

app = FastAPI(title="Steam recommender", version="1.0.0",
              description="Serves precomputed recommendations from public Steam reviews.")


class Recommendations(BaseModel):
    player_id: str
    source: str
    items: list[str]


class Health(BaseModel):
    status: str
    age_hours: float
    max_age_hours: int
    run: dict


def _connect() -> sqlite3.Connection:
    path = Path(os.environ.get("RECSYS_DB", DEFAULT_DATABASE)).resolve()
    if not path.is_file():
        raise HTTPException(503, "No recommendations have been published yet.")
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


@app.get("/recommendations/{player_id}")
def recommendations(player_id: str, k: int = Query(10, ge=1, le=20)) -> Recommendations:
    with closing(_connect()) as connection:
        row = connection.execute("SELECT items FROM players WHERE player_id = ?",
                                 (player_id,)).fetchone()
        source = "personalised" if row else "popular"
        if row is None:
            row = connection.execute("SELECT popular FROM run").fetchone()
    return Recommendations(player_id=player_id, source=source, items=json.loads(row[0])[:k])


@app.get("/health")
def health(response: Response) -> Health:
    """Returns 503 when the published results are too old, so a monitor can alert on it."""
    with closing(_connect()) as connection:
        run = json.loads(connection.execute("SELECT details FROM run").fetchone()[0])
    age = datetime.now(timezone.utc) - datetime.fromisoformat(run["generated_at"])
    hours = age.total_seconds() / 3600
    stale = hours > MAX_AGE_HOURS
    if stale:
        response.status_code = 503
    return Health(status="stale" if stale else "ok", age_hours=round(hours, 2),
                  max_age_hours=MAX_AGE_HOURS, run=run)
