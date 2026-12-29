"""Nightly batch job: fit the chosen blend, score known players and publish the results.

    python -m src.recsys.batch_score --config configs/recsys/service.yaml

The job retrains on every interaction before the cutoff, ranks the full catalogue for each
player with enough history, checks the output and writes one SQLite file. The file is
replaced only after every check passes, so a failed run leaves yesterday's results in place.
Players with little or no history get a recent-popularity list from the API instead.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive import WeightedBlend
from .evaluation import build_train_context, rank_catalogue
from .experiment import load_config, prepare
from .models import ImplicitALS, ItemKNN, RecencyPopularity


class QualityCheckError(RuntimeError):
    """The new recommendations look wrong and must not be published."""


def fit_blend(ctx, model_cfg: dict) -> tuple[WeightedBlend, RecencyPopularity]:
    """Fit ALS, recent popularity and item similarity, then combine them with fixed weights."""
    recency = RecencyPopularity(**model_cfg["recency_popularity"]).fit(ctx)
    components = [
        ImplicitALS(**model_cfg["als"]).fit(ctx),
        recency,
        ItemKNN(**model_cfg["item_knn"]).fit(ctx),
    ]
    return WeightedBlend(components, model_cfg["blend_weights"]), recency


def check_recommendations(recs: np.ndarray, ctx, users: np.ndarray, limits: dict) -> dict:
    """Reject output that is empty, repeats an item, shows owned games or is too narrow."""
    if recs.ndim != 2 or recs.shape[0] != len(users) or not recs.size:
        raise QualityCheckError("expected a nonempty recommendation list for each player")
    if len(recs) < limits["min_players"]:
        raise QualityCheckError(f"only {len(recs)} players scored")
    ordered = np.sort(recs, axis=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise QualityCheckError("a player has the same game twice")
    rows = np.repeat(np.arange(len(users)), recs.shape[1])
    if np.asarray(ctx.X[users][rows, recs.ravel()]).any():
        raise QualityCheckError("a player was shown a game already in their history")
    coverage = len(np.unique(recs)) / ctx.X.shape[1]
    if coverage < limits["min_coverage"]:
        raise QualityCheckError(f"catalogue coverage {coverage:.1%} is below the limit")
    return {"players_scored": len(recs), "catalogue_coverage": round(coverage, 4)}


def publish(path: Path, players: Iterable[tuple[str, list[str]]], popular: list[str],
            run: dict) -> None:
    """Write to a temporary file, then swap it in, so readers never see a partial run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("CREATE TABLE players (player_id TEXT PRIMARY KEY, items TEXT NOT NULL)")
        connection.execute("CREATE TABLE run (popular TEXT NOT NULL, details TEXT NOT NULL)")
        connection.executemany("INSERT INTO players VALUES (?, ?)",
                               ((player, json.dumps(items)) for player, items in players))
        connection.execute("INSERT INTO run VALUES (?, ?)", (json.dumps(popular), json.dumps(run)))
        connection.commit()
    finally:
        connection.close()
    os.replace(temporary, path)


def run_batch(cfg: dict) -> dict:
    """Run one full job and return the details stored with the published results."""
    started = time.perf_counter()
    interactions, _, _ = prepare(cfg)
    cutoff = pd.Timestamp(cfg["as_of"] or interactions["timestamp"].max() + pd.DateOffset(days=1))
    history = interactions[interactions["timestamp"] < cutoff]
    ctx, encoded = build_train_context(history, cutoff, cfg["seed"])

    model, recency = fit_blend(ctx, cfg["model"])
    users = np.flatnonzero(np.diff(ctx.X.indptr) >= cfg["min_history"])
    top_k = min(cfg["top_k"], ctx.X.shape[1] - 1)
    recs = rank_catalogue(model, ctx, users, top_k)
    checks = check_recommendations(recs, ctx, users, cfg["checks"])

    items = np.asarray(encoded.item_index, dtype=object)
    players = np.asarray(encoded.user_index, dtype=object)[users]
    popular = items[np.argsort(-recency.pop, kind="stable")[: cfg["top_k"]]].tolist()
    run = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_cutoff": str(cutoff.date()),
        "history_interactions": len(history),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        **checks,
    }
    publish(Path(cfg["output"]["database"]),
            ((player, items[row].tolist()) for player, row in zip(players, recs)), popular, run)
    return run


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/recsys/service.yaml")
    print(json.dumps(run_batch(load_config(parser.parse_args(argv).config)), indent=2))


if __name__ == "__main__":
    main()
