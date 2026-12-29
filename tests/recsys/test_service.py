"""Batch job and API tests on the synthetic fixture."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.recsys import batch_score
from src.recsys.batch_score import QualityCheckError, publish, run_batch
from src.recsys.experiment import load_config, prepare

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pyarrow")

from fastapi.testclient import TestClient  # noqa: E402

from src.recsys.service import MAX_AGE_HOURS, app  # noqa: E402


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    config = load_config("configs/recsys/service_demo.yaml")
    config["data"]["processed_dir"] = str(tmp_path / "processed")
    config["output"]["database"] = str(tmp_path / "out" / "recommendations.sqlite")
    monkeypatch.setenv("RECSYS_DB", config["output"]["database"])
    return config


@pytest.fixture
def client():
    return TestClient(app)


def test_known_player_gets_unseen_personalised_games(cfg, client):
    run = run_batch(cfg)
    interactions, _, _ = prepare(cfg)
    history = interactions.groupby("user_id")["item_id"].agg(set)
    player = history[history.map(len) >= 2].index[0]

    body = client.get(f"/recommendations/{player}", params={"k": 5}).json()

    assert body["source"] == "personalised"
    assert len(set(body["items"])) == 5
    assert not set(body["items"]) & history[player]
    assert run["players_scored"] == (history.map(len) >= 2).sum()


def test_unknown_player_gets_recent_popular_games(cfg, client):
    run_batch(cfg)
    body = client.get("/recommendations/nobody").json()
    assert body["source"] == "popular" and len(body["items"]) == 10


def test_interactions_after_the_cutoff_are_ignored(cfg):
    interactions, _, _ = prepare(cfg)
    cutoff = interactions["timestamp"].quantile(0.5).normalize()
    cfg["as_of"] = str(cutoff.date())
    run = run_batch(cfg)
    assert run["history_interactions"] == (interactions["timestamp"] < cutoff).sum()


def test_failed_check_keeps_the_previous_results(cfg, client):
    first = run_batch(cfg)
    cfg["checks"]["min_coverage"] = 1.01
    with pytest.raises(QualityCheckError, match="coverage"):
        run_batch(cfg)
    assert client.get("/health").json()["run"] == first


def test_repeated_or_owned_games_are_rejected(cfg):
    interactions, _, _ = prepare(cfg)
    ctx, _ = batch_score.build_train_context(
        interactions, interactions["timestamp"].max(), cfg["seed"])
    users = np.array([0])
    owned, unseen = ctx.X[0].indices[0], np.setdiff1d(np.arange(ctx.X.shape[1]), ctx.X[0].indices)
    limits = {"min_players": 1, "min_coverage": 0}
    with pytest.raises(QualityCheckError, match="nonempty"):
        batch_score.check_recommendations(np.empty((1, 0), dtype=int), ctx, users, limits)
    with pytest.raises(QualityCheckError, match="twice"):
        batch_score.check_recommendations(np.array([[unseen[0], unseen[0]]]), ctx, users, limits)
    with pytest.raises(QualityCheckError, match="history"):
        batch_score.check_recommendations(np.array([[owned, unseen[0]]]), ctx, users, limits)


def test_health_reports_missing_fresh_and_stale_results(cfg, client):
    assert client.get("/health").status_code == 503
    run_batch(cfg)
    assert client.get("/health").json()["status"] == "ok"

    old = datetime.now(timezone.utc) - timedelta(hours=MAX_AGE_HOURS + 1)
    with sqlite3.connect(cfg["output"]["database"]) as connection:
        connection.execute("UPDATE run SET details = ?",
                           (json.dumps({"generated_at": old.isoformat()}),))
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["status"] == "stale"


def test_publish_leaves_no_partial_file(tmp_path):
    target = tmp_path / "recommendations.sqlite"
    publish(target, [("p1", ["10"])], ["10"], {"generated_at": "2026-01-01T00:00:00+00:00"})

    def broken():
        yield "p2", ["20"]
        raise RuntimeError("scoring stopped")

    with pytest.raises(RuntimeError):
        publish(target, broken(), ["20"], {})
    with sqlite3.connect(target) as connection:
        assert connection.execute("SELECT player_id FROM players").fetchall() == [("p1",)]
