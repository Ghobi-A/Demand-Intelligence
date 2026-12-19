"""Tests for the H1 incremental-value experiment (search interest vs intent)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from src.forecasting.incremental import (
    IDEALISED,
    H1Config,
    build_panel,
    calendar_features,
    compare,
    design_matrix,
    diebold_mariano,
    load_trends,
    run_h1,
    simulate_panel,
    target_event_features,
    to_sunday_weeks,
    walk_forward,
)

FAST = H1Config(horizons=(1, 2), min_train=30, n_bootstrap=200, min_origins=20)


def _panel(n_weeks=120, seed=3):
    trends, weekly = simulate_panel(n_weeks, effect=0.0, seed=seed)
    return trends, weekly


def test_trends_week_is_paired_with_the_comment_week_ending_on_its_first_day() -> None:
    trends, weekly = _panel()
    panel = build_panel(trends, weekly)
    first = panel.index[0]
    assert first.dayofweek == 6  # Sunday
    assert panel.loc[first, "comment_week_start"] == first - pd.Timedelta(days=6)
    assert panel.loc[first, "comment_week_start"].dayofweek == 0  # Monday


def test_forecasts_do_not_change_when_data_after_the_origin_changes() -> None:
    trends, weekly = _panel()
    config = H1Config(horizons=(1,), min_train=30)
    horizon = 1
    base = walk_forward(design_matrix(build_panel(trends, weekly), None, horizon), horizon, config)
    origin_row = base.iloc[10]
    origin_week = origin_row["origin_week"]

    tampered_trends = trends.copy()
    after = tampered_trends.index > origin_week
    tampered_trends[after] = 100 - tampered_trends[after]
    tampered_weekly = weekly.copy()
    later = pd.to_datetime(tampered_weekly["period_start"]).dt.tz_localize(None) > (
        pd.Timestamp(origin_week) - pd.Timedelta(days=6)
    )
    tampered_weekly.loc[later, "total_comments"] *= 50
    tampered_weekly.loc[later, "actionable_count"] *= 50

    tampered = walk_forward(
        design_matrix(build_panel(tampered_trends, tampered_weekly), None, horizon),
        horizon,
        config,
    )
    match = tampered[tampered["origin_week"] == origin_week].iloc[0]
    for model in ("naive", "search", "attention", "intent"):
        assert match[model] == pytest.approx(origin_row[model])


def test_training_rows_only_use_targets_observed_by_the_origin() -> None:
    trends, weekly = _panel()
    config = H1Config(horizons=(3,), min_train=30)
    forecasts = walk_forward(design_matrix(build_panel(trends, weekly), None, 3), 3, config)
    # Rows with all features start after the longest lag; each origin trains on
    # positions p with p + 3 <= origin, so n_train grows by one per origin.
    assert forecasts["n_train"].diff().dropna().eq(1).all()
    gaps = pd.to_datetime(forecasts["target_week"]) - pd.to_datetime(forecasts["origin_week"])
    assert gaps.eq(pd.Timedelta(weeks=3)).all()


def test_unannounced_events_are_invisible_at_the_origin() -> None:
    weeks = pd.DatetimeIndex(pd.date_range("2026-01-04", periods=10, freq="7D"))
    events = pd.DataFrame(
        {
            "event_date": [pd.Timestamp("2026-01-25", tz="UTC")],
            "announced_date": [pd.Timestamp("2026-01-25", tz="UTC")],
            "event_name": ["Reveal"],
            "event_window": ["post_reveal"],
            "major_announcement_flag": [1],
            "trailer_flag": [1],
            "event_type": ["trailer"],
        }
    )
    before = target_event_features(weeks, events, origin_pos=1, horizon=2)  # origin ends Jan 17
    after = target_event_features(weeks, events, origin_pos=3, horizon=1)  # origin ends Jan 31
    assert before.tolist() == [0.0, 0.0]
    assert after[0] == 1.0


def test_daily_trends_are_averaged_into_complete_sunday_weeks() -> None:
    days = pd.date_range("2026-05-01", "2026-05-31", freq="D")  # Friday to Sunday
    series = pd.Series(np.arange(len(days), dtype=float), index=days)
    weekly = to_sunday_weeks(series)
    assert (weekly.index.dayofweek == 6).all()
    assert weekly.index[0] == pd.Timestamp("2026-05-03")  # first complete week
    assert weekly.iloc[0] == pytest.approx(np.mean(np.arange(2, 9)))
    assert weekly.index[-1] == pd.Timestamp("2026-05-24")


def test_load_trends_reads_browser_exports_and_below_one(tmp_path) -> None:
    path = tmp_path / "multiTimeline.csv"
    path.write_text(
        "Category: All categories\n\nWeek,Kingdom Hearts 4: (Worldwide)\n"
        "2026-01-04,<1\n2026-01-11,3\n2026-01-18,100\n",
        encoding="utf-8",
    )
    series = load_trends(path, keyword="Kingdom Hearts 4")
    assert series.tolist() == [0.5, 3.0, 100.0]
    assert series.index[0] == pd.Timestamp("2026-01-04")


def test_diebold_mariano_direction() -> None:
    rng = np.random.default_rng(0)
    base = rng.gamma(2.0, 1.0, 200)
    better = diebold_mariano(base * 0.7, base, horizon=1)
    same = diebold_mariano(base + rng.normal(0, 0.01, 200), base, horizon=1)
    assert better["p_one_sided"] < 0.01
    assert 0.05 < same["p_one_sided"] < 0.95


def test_short_series_is_reported_but_not_tested() -> None:
    trends, weekly = _panel(n_weeks=45)
    result = run_h1(trends, weekly, None, H1Config(min_train=20, n_bootstrap=100))
    assert result.status == "insufficient_evidence"
    assert result.verdict == "not_tested"
    assert result.summary["gate_reasons"]


def test_intent_features_help_when_intent_truly_leads_search() -> None:
    trends, weekly = simulate_panel(220, effect=0.6, seed=11, regime=IDEALISED)
    panel = build_panel(trends, weekly)
    forecasts = walk_forward(design_matrix(panel, None, 1), 1, FAST)
    forecasts["spike"] = False
    comparisons = compare(forecasts, FAST)
    primary = comparisons[
        (comparisons["challenger"] == "intent")
        & (comparisons["incumbent"] == "attention")
        & (comparisons["stratum"] == "all")
    ].iloc[0]
    assert primary["relative_mae"] < 0.95
    assert primary["diff_ci_high"] < 0


def _calendar(rows):
    frame = pd.DataFrame(rows, columns=["event_date", "announced_date", "event_class"])
    frame["event_date"] = pd.to_datetime(frame["event_date"])
    frame["announced_date"] = pd.to_datetime(frame["announced_date"])
    return frame


def test_calendar_counts_a_midweek_showcase_in_its_own_week() -> None:
    weeks = pd.DatetimeIndex(pd.date_range("2026-11-01", periods=8, freq="7D"))  # Sundays
    calendar = _calendar([("2026-12-10", "2026-08-11", "showcase")])  # Thursday
    # Origin week 2026-11-29..12-05, target week 2026-12-06..12-12 at h=1.
    features = calendar_features(weeks, calendar, origin_pos=4, horizon=1)
    assert features.tolist() == [1.0, 0.0, 0.0]
    after = calendar_features(weeks, calendar, origin_pos=4, horizon=2)
    assert after.tolist() == [0.0, 1.0, 0.0]


def test_calendar_hides_events_not_yet_announced_at_the_origin() -> None:
    weeks = pd.DatetimeIndex(pd.date_range("2026-11-01", periods=8, freq="7D"))
    calendar = _calendar([("2026-12-10", "2026-12-02", "showcase")])
    # Origin week ends Saturday 2026-11-28: the announcement on 12-02 is in the future.
    assert calendar_features(weeks, calendar, origin_pos=3, horizon=2).tolist() == [0, 0, 0]
    # Origin week ends 2026-12-05: now it is known.
    assert calendar_features(weeks, calendar, origin_pos=4, horizon=1)[0] == 1.0


def test_calendar_rejects_announcements_after_the_event(tmp_path) -> None:
    from src.forecasting.incremental import load_calendar

    path = tmp_path / "calendar.csv"
    path.write_text("event_date,announced_date,event_class\n2026-12-10,2026-12-11,showcase\n")
    with pytest.raises(ValueError):
        load_calendar(path)


def test_committed_calendar_gives_every_event_enough_lead_for_all_horizons() -> None:
    from src.forecasting.incremental import load_calendar

    calendar = load_calendar(Path("data/reference/showcase_calendar.csv"))
    lead = (calendar["event_date"] - calendar["announced_date"]).dt.days
    # Horizon 4 plus the six days of the origin week.
    assert (lead >= 34).all()
    assert calendar["source"].str.startswith("https://").all()
