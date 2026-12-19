"""H1: does community behavioural intent add forecast value beyond search history?

The experiment forecasts weekly Google Trends interest ``h`` weeks ahead with
three nested feature sets and compares their out-of-sample errors:

* ``search``    - own search history (log lags) plus event features known at the origin
* ``attention`` - ``search`` plus comment volume (conventional social attention)
* ``intent``    - ``attention`` plus behavioural-intent features from the comment rules

The primary comparison is ``intent`` against ``attention``: does the *meaning*
of discussion add anything once its *volume* is already in the model?

Every forecast is made walk-forward. At origin ``t`` a model is trained only on
rows whose target week ``t' + h`` had been observed by ``t``, and its features
use only weeks up to ``t``. All three feature sets share the same estimator,
penalty, origins and horizons, so the comparison isolates the features.

Week alignment is deliberately conservative. Google reports weekly Trends on
Sunday-to-Saturday weeks; the comment table uses Monday-to-Sunday weeks. A
Trends week starting on Sunday ``S`` is paired with the comment week that ends
on ``S``. Comment features for an origin therefore end six days before the
search features do, and never overlap the target week. Any leakage from the
alignment would favour the search-only model, not the hypothesis.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.events import event_features_for_periods

LOGGER = logging.getLogger(__name__)

TRENDS_KEYWORD = "Kingdom Hearts 4"

SEARCH_LAGS = (0, 1, 2)
ATTENTION_LAGS = (0, 1)
EVENT_COLUMNS = ("event_active", "event_decay")

INTENT_COLUMNS = (
    "log_actionable_l0",
    "log_actionable_l1",
    "actionable_rate_l0",
    "high_intent_rate_l0",
    "frustrated_demand_rate_l0",
)


@dataclass(frozen=True)
class FeatureSet:
    name: str
    description: str
    columns: tuple[str, ...]


SEARCH_COLUMNS = tuple(f"ylog_l{lag}" for lag in SEARCH_LAGS) + tuple(
    f"target_{column}" for column in EVENT_COLUMNS
)
ATTENTION_COLUMNS = tuple(f"log_comments_l{lag}" for lag in ATTENTION_LAGS)

FEATURE_SETS: tuple[FeatureSet, ...] = (
    FeatureSet("search", "Search history + events known at origin", SEARCH_COLUMNS),
    FeatureSet(
        "attention",
        "search + comment volume",
        SEARCH_COLUMNS + ATTENTION_COLUMNS,
    ),
    FeatureSet(
        "intent",
        "attention + behavioural-intent features",
        SEARCH_COLUMNS + ATTENTION_COLUMNS + INTENT_COLUMNS,
    ),
)

# Scheduled-event calendar (exploratory, added after the H1 result; see
# docs/EVENT_CALENDAR_ANALYSIS.md). Features describe the target week as known at
# the origin: only events whose date had been announced by then count.
CALENDAR_COLUMNS = ("showcase_in_target_week", "showcase_in_prior_week", "franchise_in_target_week")

CALENDAR_FEATURE_SETS: tuple[FeatureSet, ...] = (
    FeatureSet("search", "Search history + events known at origin", SEARCH_COLUMNS),
    FeatureSet(
        "search_calendar",
        "search + scheduled showcases known at origin",
        SEARCH_COLUMNS + CALENDAR_COLUMNS,
    ),
    FeatureSet(
        "attention_calendar",
        "search_calendar + comment volume",
        SEARCH_COLUMNS + CALENDAR_COLUMNS + ATTENTION_COLUMNS,
    ),
    FeatureSet(
        "intent_calendar",
        "attention_calendar + behavioural-intent features",
        SEARCH_COLUMNS + CALENDAR_COLUMNS + ATTENTION_COLUMNS + INTENT_COLUMNS,
    ),
)

CALENDAR_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("search_calendar", "search"),
    ("intent_calendar", "attention_calendar"),
    ("attention_calendar", "search_calendar"),
    ("search_calendar", "naive"),
)

# (challenger, incumbent). The first pair is the pre-specified primary test.
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("intent", "attention"),
    ("attention", "search"),
    ("intent", "search"),
    ("search", "naive"),
)


@dataclass(frozen=True)
class H1Config:
    horizons: tuple[int, ...] = (1, 2, 3, 4)
    primary_horizon: int = 1
    min_train: int = 52
    ridge_alpha: float = 1.0
    block_length: int = 4
    n_bootstrap: int = 2000
    alpha_level: float = 0.05
    seed: int = 20261218
    # The evidence gate: below these the run is reported, but not as a test of H1.
    min_origins: int = 52
    min_test_spikes: int = 3
    spike_multiple: float = 2.0
    spike_baseline_weeks: int = 8


# --------------------------------------------------------------------------- data


def load_trends(path: Path, keyword: str | None = None) -> pd.Series:
    """Load a Google Trends export as a numeric series indexed by date.

    Accepts the repo's ``date,index`` layout, pytrends ``interest_over_time``
    output, or a browser CSV export. ``<1`` is read as 0.5, the midpoint of
    the values Google rounds away.
    """
    path = Path(path)
    raw_text = path.read_text(encoding="utf-8-sig").splitlines()
    # Browser exports start with "Category: ..." and a blank line.
    skip = 0
    for i, line in enumerate(raw_text[:5]):
        if line.lower().startswith(("week,", "day,", "month,", "date,")):
            skip = i
            break
    frame = pd.read_csv(path, skiprows=skip, encoding="utf-8-sig")
    date_column = frame.columns[0]
    value_columns = [c for c in frame.columns[1:] if str(c).lower() != "ispartial"]
    if keyword is not None:
        matches = [c for c in value_columns if str(c).split(":")[0].strip() == keyword]
        value_columns = matches or value_columns
    if not value_columns:
        raise ValueError(f"{path} has no Trends value column")
    values = frame[value_columns[0]].astype(str).str.strip().replace({"<1": "0.5"})
    series = pd.Series(
        pd.to_numeric(values, errors="coerce").to_numpy(),
        index=pd.to_datetime(frame[date_column]).dt.tz_localize(None),
        name="trends",
    ).sort_index()
    if series.isna().any():
        raise ValueError(f"{path} has non-numeric Trends values")
    return series


def to_sunday_weeks(series: pd.Series) -> pd.Series:
    """Return Sunday-start weekly values, averaging daily data if needed."""
    index = pd.DatetimeIndex(series.index)
    spacing = pd.Series(index).diff().dropna().dt.days
    if spacing.empty:
        raise ValueError("Trends series needs at least two observations")
    if spacing.median() >= 7:
        if not (index.dayofweek == 6).all():
            raise ValueError("Weekly Trends dates must be Sundays (Google's week start)")
        return series
    # W-SAT bins are (Saturday, Saturday], i.e. Sunday to Saturday, labelled Saturday.
    weekly = series.resample("W-SAT", label="right", closed="right").agg(["mean", "count"])
    weekly.index = weekly.index - pd.Timedelta(days=6)  # label = Sunday the week starts
    complete = weekly[weekly["count"] == 7]["mean"]
    return complete.rename(series.name)


def build_panel(trends: pd.Series, weekly: pd.DataFrame) -> pd.DataFrame:
    """Join weekly Trends to the comment table under the conservative alignment.

    The Trends week starting Sunday ``S`` is paired with the comment week that
    starts on Monday ``S - 6`` and ends on ``S``.
    """
    trends_weekly = to_sunday_weeks(trends)
    comment = weekly.copy()
    comment["period_start"] = pd.to_datetime(comment["period_start"], utc=True).dt.tz_localize(
        None
    )
    comment = comment.set_index("period_start").sort_index()

    panel = pd.DataFrame({"trends": trends_weekly})
    panel.index.name = "trends_week_start"
    panel["comment_week_start"] = panel.index - pd.Timedelta(days=6)

    joined = panel.join(comment, on="comment_week_start", how="left")
    counts = ["total_comments", "actionable_count", "high_intent_count", "frustrated_demand_count"]
    observed = joined["comment_week_start"].between(comment.index.min(), comment.index.max())
    joined = joined[observed].copy()
    for column in counts:
        joined[column] = pd.to_numeric(joined.get(column), errors="coerce").fillna(0.0)
    if len(joined) < len(panel):
        LOGGER.info(
            "Kept %s of %s Trends weeks inside the comment table's range", len(joined), len(panel)
        )
    return joined


def feature_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """All candidate features at each origin week (no target, no event features)."""
    out = pd.DataFrame(index=panel.index)
    ylog = np.log1p(panel["trends"].astype(float))
    for lag in SEARCH_LAGS:
        out[f"ylog_l{lag}"] = ylog.shift(lag)

    comments = panel["total_comments"].astype(float)
    for lag in ATTENTION_LAGS:
        out[f"log_comments_l{lag}"] = np.log1p(comments).shift(lag)

    actionable = panel["actionable_count"].astype(float)
    out["log_actionable_l0"] = np.log1p(actionable)
    out["log_actionable_l1"] = np.log1p(actionable).shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        has = comments > 0
        out["actionable_rate_l0"] = np.where(has, actionable / comments, 0.0)
        out["high_intent_rate_l0"] = np.where(
            has, panel["high_intent_count"].astype(float) / comments, 0.0
        )
        out["frustrated_demand_rate_l0"] = np.where(
            has, panel["frustrated_demand_count"].astype(float) / comments, 0.0
        )
    return out


def target_event_features(
    week_starts: pd.DatetimeIndex, events: pd.DataFrame | None, origin_pos: int, horizon: int
) -> np.ndarray:
    """Event features for the target week ``origin + h`` as known at the origin.

    Events count only if ``announced_date`` is on or before the end of the
    origin week, so an unannounced reveal is invisible to every model.
    """
    if events is None or events.empty:
        return np.zeros(len(EVENT_COLUMNS))
    origin_end = pd.Timestamp(week_starts[origin_pos]) + pd.Timedelta(days=6)
    target_start = pd.Timestamp(week_starts[origin_pos]) + pd.Timedelta(weeks=horizon)
    features = event_features_for_periods(
        [pd.Timestamp(target_start, tz="UTC")],
        events,
        origin=pd.Timestamp(origin_end, tz="UTC"),
    )
    return features.loc[0, list(EVENT_COLUMNS)].astype(float).to_numpy()


def load_calendar(path: Path) -> pd.DataFrame:
    """Load the scheduled-event calendar (``event_date``, ``announced_date``, ``event_class``)."""
    calendar = pd.read_csv(path, parse_dates=["event_date", "announced_date"])
    missing = {"event_date", "announced_date", "event_class"} - set(calendar.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    if (calendar["announced_date"] > calendar["event_date"]).any():
        raise ValueError("An event cannot be announced after it happens")
    unknown = set(calendar["event_class"]) - {"showcase", "franchise"}
    if unknown:
        raise ValueError(f"Unknown event_class values: {sorted(unknown)}")
    return calendar


def calendar_features(
    week_starts: pd.DatetimeIndex, calendar: pd.DataFrame | None, origin_pos: int, horizon: int
) -> np.ndarray:
    """Scheduled events in and just before the target week, as known at the origin.

    An event counts only if its ``announced_date`` is on or before the last day
    of the origin week. Events are matched to the Sunday-to-Saturday week that
    contains them, so a Thursday showcase counts in its own week.
    """
    if calendar is None or calendar.empty:
        return np.zeros(len(CALENDAR_COLUMNS))
    origin_end = pd.Timestamp(week_starts[origin_pos]) + pd.Timedelta(days=6)
    target_start = pd.Timestamp(week_starts[origin_pos]) + pd.Timedelta(weeks=horizon)
    known = calendar[calendar["announced_date"] <= origin_end]

    def in_week(start: pd.Timestamp, event_class: str) -> float:
        rows = known[known["event_class"] == event_class]
        inside = (rows["event_date"] >= start) & (rows["event_date"] <= start + pd.Timedelta(days=6))
        return float(inside.any())

    return np.array(
        [
            in_week(target_start, "showcase"),
            in_week(target_start - pd.Timedelta(weeks=1), "showcase"),
            in_week(target_start, "franchise"),
        ]
    )


def design_matrix(
    panel: pd.DataFrame,
    events: pd.DataFrame | None,
    horizon: int,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per origin week: all features plus the target ``h`` weeks ahead."""
    base = feature_frame(panel)
    weeks = pd.DatetimeIndex(panel.index)
    event_rows = np.vstack(
        [target_event_features(weeks, events, pos, horizon) for pos in range(len(weeks))]
    )
    for i, column in enumerate(EVENT_COLUMNS):
        base[f"target_{column}"] = event_rows[:, i]
    calendar_rows = np.vstack(
        [calendar_features(weeks, calendar, pos, horizon) for pos in range(len(weeks))]
    )
    for i, column in enumerate(CALENDAR_COLUMNS):
        base[column] = calendar_rows[:, i]
    base["y_origin"] = panel["trends"].astype(float)
    base["y_target"] = panel["trends"].astype(float).shift(-horizon)
    base["target_week"] = pd.Series(weeks, index=panel.index).shift(-horizon)
    base["position"] = np.arange(len(base))
    return base


# ------------------------------------------------------------------------ models


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Ridge on standardised features with an unpenalised intercept."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Z = (X - mean) / scale
    y_mean = y.mean()
    gram = Z.T @ Z + alpha * np.eye(Z.shape[1])
    beta = np.linalg.solve(gram, Z.T @ (y - y_mean))
    coef = beta / scale
    intercept = y_mean - mean @ coef
    return coef, mean, float(intercept)


def walk_forward(
    design: pd.DataFrame,
    horizon: int,
    config: H1Config,
    feature_sets: tuple[FeatureSet, ...] = FEATURE_SETS,
) -> pd.DataFrame:
    """Forecasts from every feature set at every eligible origin."""
    needed = sorted({column for fs in feature_sets for column in fs.columns})
    usable = design.dropna(subset=needed)
    rows = []
    for origin in range(config.min_train + horizon, len(design) - horizon):
        target = design.iloc[origin]["y_target"]
        if not np.isfinite(target) or design.index[origin] not in usable.index:
            continue
        # Targets observed by the end of the origin week: position + h <= origin.
        train = usable[usable["position"] + horizon <= origin]
        if len(train) < config.min_train:
            continue
        x_now = design.iloc[origin]
        record = {
            "origin_week": design.index[origin],
            "target_week": x_now["target_week"],
            "horizon": horizon,
            "actual": float(target),
            "naive": float(x_now["y_origin"]),
            "n_train": len(train),
        }
        y_train = np.log1p(train["y_target"].to_numpy(dtype=float))
        for feature_set in feature_sets:
            cols = list(feature_set.columns)
            coef, _, intercept = fit_ridge(
                train[cols].to_numpy(dtype=float), y_train, config.ridge_alpha
            )
            pred_log = intercept + x_now[cols].to_numpy(dtype=float) @ coef
            record[feature_set.name] = float(np.clip(np.expm1(pred_log), 0.0, 100.0))
        rows.append(record)
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- statistics


def _hac_variance(d: np.ndarray, lag: int) -> float:
    n = d.size
    centred = d - d.mean()
    gamma0 = centred @ centred / n
    total = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1)
        total += 2.0 * weight * (centred[k:] @ centred[:-k]) / n
    return max(total, gamma0 * 1e-6)


def diebold_mariano(loss_challenger, loss_incumbent, horizon: int) -> dict:
    """One-sided DM test that the challenger has lower expected loss.

    Uses a Newey-West variance with ``h - 1`` lags and the Harvey, Leybourne
    and Newbold (1997) small-sample correction with a Student-t reference.
    """
    from scipy import stats

    d = np.asarray(loss_challenger, float) - np.asarray(loss_incumbent, float)
    n = d.size
    if n < 8:
        return {"dm_stat": float("nan"), "p_one_sided": float("nan")}
    lag = max(horizon - 1, 0)
    variance = _hac_variance(d, lag)
    dm = d.mean() / math.sqrt(variance / n)
    correction = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * correction
    p = float(stats.t.cdf(stat, df=n - 1))  # small (negative) stat favours challenger
    return {"dm_stat": float(stat), "p_one_sided": p}


def block_bootstrap_mean(d: np.ndarray, block: int, n_boot: int, seed: int) -> tuple[float, float]:
    """Moving-block bootstrap percentile interval for the mean of ``d``."""
    d = np.asarray(d, float)
    n = d.size
    if n < 2:
        return float("nan"), float("nan")
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def spike_flags(forecasts: pd.DataFrame, trends: pd.Series, config: H1Config) -> pd.Series:
    """Target weeks at or above ``spike_multiple`` x the trailing median (descriptive strata)."""
    weekly = to_sunday_weeks(trends)
    baseline = weekly.shift(1).rolling(config.spike_baseline_weeks, min_periods=4).median()
    ratio = weekly / baseline.clip(lower=1.0)
    flags = ratio >= config.spike_multiple
    return forecasts["target_week"].map(flags).fillna(False).astype(bool)


def count_episodes(flags: pd.Series) -> int:
    """Number of separate runs of spike weeks."""
    values = flags.to_numpy(dtype=bool)
    return int(np.sum(values & ~np.concatenate([[False], values[:-1]])))


def compare(
    forecasts: pd.DataFrame,
    config: H1Config,
    seed_offset: int = 0,
    comparisons: tuple[tuple[str, str], ...] = COMPARISONS,
) -> pd.DataFrame:
    """Paired absolute-error comparisons for every horizon and pair."""
    rows = []
    for horizon, group in forecasts.groupby("horizon"):
        for i, (challenger, incumbent) in enumerate(comparisons):
            for stratum, part in (("all", group), ("spike", group[group["spike"]]),
                                  ("quiet", group[~group["spike"]])):
                if part.empty:
                    continue
                loss_c = (part[challenger] - part["actual"]).abs().to_numpy()
                loss_i = (part[incumbent] - part["actual"]).abs().to_numpy()
                d = loss_c - loss_i
                row = {
                    "horizon": int(horizon),
                    "challenger": challenger,
                    "incumbent": incumbent,
                    "stratum": stratum,
                    "n": int(d.size),
                    "mae_challenger": float(loss_c.mean()),
                    "mae_incumbent": float(loss_i.mean()),
                    "relative_mae": float(loss_c.mean() / loss_i.mean())
                    if loss_i.mean() > 0
                    else float("nan"),
                    "mean_loss_diff": float(d.mean()),
                }
                if stratum == "all":
                    low, high = block_bootstrap_mean(
                        d, config.block_length, config.n_bootstrap,
                        config.seed + seed_offset + 100 * int(horizon) + i,
                    )
                    row.update({"diff_ci_low": low, "diff_ci_high": high})
                    row.update(diebold_mariano(loss_c, loss_i, int(horizon)))
                rows.append(row)
    return pd.DataFrame(rows)


def model_metrics(
    forecasts: pd.DataFrame, feature_sets: tuple[FeatureSet, ...] = FEATURE_SETS
) -> pd.DataFrame:
    rows = []
    for horizon, group in forecasts.groupby("horizon"):
        for model in ("naive",) + tuple(fs.name for fs in feature_sets):
            err = group[model] - group["actual"]
            rows.append(
                {
                    "horizon": int(horizon),
                    "model": model,
                    "n": int(len(group)),
                    "mae": float(err.abs().mean()),
                    "rmse": float(np.sqrt((err**2).mean())),
                    "bias": float(err.mean()),
                    "mae_spike_weeks": float(err[group["spike"]].abs().mean())
                    if group["spike"].any()
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- run


@dataclass
class H1Result:
    status: str
    verdict: str
    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    summary: dict = field(default_factory=dict)


def gate(forecasts: pd.DataFrame, config: H1Config) -> tuple[str, list[str]]:
    primary = forecasts[forecasts["horizon"] == config.primary_horizon]
    reasons = []
    if len(primary) < config.min_origins:
        reasons.append(
            f"{len(primary)} forecast origins at h={config.primary_horizon} "
            f"(< {config.min_origins} required)"
        )
    episodes = count_episodes(primary.sort_values("target_week")["spike"])
    if episodes < config.min_test_spikes:
        reasons.append(
            f"{episodes} spike episodes in the test period (< {config.min_test_spikes} required)"
        )
    return ("insufficient_evidence" if reasons else "evaluable"), reasons


def verdict_for(comparisons: pd.DataFrame, status: str, config: H1Config) -> str:
    if status != "evaluable":
        return "not_tested"
    row = comparisons[
        (comparisons["horizon"] == config.primary_horizon)
        & (comparisons["challenger"] == "intent")
        & (comparisons["incumbent"] == "attention")
        & (comparisons["stratum"] == "all")
    ].iloc[0]
    if row["p_one_sided"] < config.alpha_level and row["diff_ci_high"] < 0:
        return "supported"
    if row["diff_ci_low"] > 0:
        return "intent_features_worse"
    return "not_supported"


def run_h1(
    trends: pd.Series,
    weekly: pd.DataFrame,
    events: pd.DataFrame | None,
    config: H1Config = H1Config(),
) -> H1Result:
    panel = build_panel(trends, weekly)
    frames = []
    for horizon in config.horizons:
        design = design_matrix(panel, events, horizon)
        frames.append(walk_forward(design, horizon, config))
    forecasts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if forecasts.empty:
        raise ValueError(
            f"No forecast origins: {len(panel)} aligned weeks is too short for "
            f"min_train={config.min_train}"
        )
    forecasts["spike"] = spike_flags(forecasts, trends, config).to_numpy()
    comparisons = compare(forecasts, config)
    status, reasons = gate(forecasts, config)
    verdict = verdict_for(comparisons, status, config)
    summary = {
        "status": status,
        "gate_reasons": reasons,
        "verdict": verdict,
        "aligned_weeks": int(len(panel)),
        "first_week": str(panel.index.min().date()),
        "last_week": str(panel.index.max().date()),
        "origins_by_horizon": forecasts.groupby("horizon").size().astype(int).to_dict(),
        "spike_weeks_primary": int(
            forecasts.loc[forecasts["horizon"] == config.primary_horizon, "spike"].sum()
        ),
        "config": asdict(config),
        "feature_sets": {fs.name: list(fs.columns) for fs in FEATURE_SETS},
    }
    return H1Result(status, verdict, forecasts, model_metrics(forecasts), comparisons, summary)


def run_calendar(
    trends: pd.Series,
    weekly: pd.DataFrame,
    events: pd.DataFrame | None,
    calendar: pd.DataFrame,
    config: H1Config | None = None,
) -> H1Result:
    """Exploratory: does a scheduled-showcase calendar improve the search baseline?

    Uses the H1 estimator, origins, horizons and statistics unchanged. It also
    reruns the intent-versus-volume comparison on the calendar baseline.
    """
    config = config or H1Config()
    panel = build_panel(trends, weekly)
    frames = []
    for horizon in config.horizons:
        design = design_matrix(panel, events, horizon, calendar)
        frames.append(walk_forward(design, horizon, config, CALENDAR_FEATURE_SETS))
    forecasts = pd.concat(frames, ignore_index=True)
    forecasts["spike"] = spike_flags(forecasts, trends, config).to_numpy()
    first_week = pd.Timestamp(forecasts["target_week"].min())
    last_week = pd.Timestamp(forecasts["target_week"].max()) + pd.Timedelta(days=6)
    in_test = calendar[calendar["event_date"].between(first_week, last_week)]
    summary = {
        "analysis": "exploratory_after_h1_result",
        "aligned_weeks": len(panel),
        "origins_by_horizon": forecasts.groupby("horizon").size().astype(int).to_dict(),
        "calendar_events": len(calendar),
        "calendar_events_in_test_period": len(in_test),
        "config": asdict(config),
        "feature_sets": {fs.name: list(fs.columns) for fs in CALENDAR_FEATURE_SETS},
    }
    return H1Result(
        "exploratory",
        "n/a",
        forecasts,
        model_metrics(forecasts, CALENDAR_FEATURE_SETS),
        compare(forecasts, config, comparisons=CALENDAR_COMPARISONS),
        summary,
    )


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_outputs(result: H1Result, output_dir: Path, provenance: dict) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    result.comparisons.to_csv(output_dir / "comparisons.csv", index=False)
    result.forecasts.to_csv(output_dir / "forecasts.csv", index=False)
    summary = {**result.summary, "provenance": provenance}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


# ------------------------------------------------------------------ simulation


@dataclass(frozen=True)
class SimulationRegime:
    """How closely a synthetic world resembles the real KH4 inputs."""

    name: str
    log_comment_base: float  # log mean comments in a quiet week
    integer_index: bool  # Google rounds Trends to integers on a 0-100 scale


IDEALISED = SimulationRegime("idealised", log_comment_base=5.0, integer_index=False)
# Quiet weeks in the real table have a median of 3 comments; Trends is integer.
REALISTIC = SimulationRegime("kh4_like", log_comment_base=1.1, integer_index=True)
# Integer index throughout, rising comment volume: how much collection is enough?
VOLUME_REGIMES = (REALISTIC,) + tuple(
    SimulationRegime(f"integer_index_comment_base_{base:g}", base, True)
    for base in (2.0, 3.0, 4.0, 5.0)
) + (IDEALISED,)
INNOVATION_SD = 0.35


def simulate_panel(
    n_weeks: int,
    effect: float,
    seed: int,
    n_events: int = 8,
    regime: SimulationRegime = REALISTIC,
) -> tuple[pd.Series, pd.DataFrame]:
    """Synthetic Trends and comment tables with a known intent effect.

    Search follows a log-AR(1) with event spikes. Comment volume rises with
    contemporaneous search. Next week's search innovation is partly visible in
    this week's actionable rate with strength ``effect``; ``effect=0`` gives a
    world where intent carries no incremental information. ``regime`` sets the
    comment volume and whether the index is rounded as Google rounds it.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2021-09-12", periods=n_weeks, freq="7D")  # Sundays
    event_weeks = rng.choice(np.arange(20, n_weeks - 2), size=n_events, replace=False)
    shock = np.zeros(n_weeks)
    shock[event_weeks] = rng.uniform(2.0, 3.5, size=n_events)

    innovation = rng.normal(0, INNOVATION_SD, n_weeks)
    signal = rng.normal(0, 1, n_weeks)  # the latent intent signal at week t
    ylog = np.zeros(n_weeks)
    level = 1.0
    for t in range(n_weeks):
        lead = effect * signal[t - 1] if t > 0 else 0.0
        prev = ylog[t - 1] if t > 0 else level
        ylog[t] = level + 0.6 * (prev - level) + shock[t] + lead + innovation[t]
    raw = np.expm1(np.maximum(ylog, 0))
    trends = 100 * raw / max(raw.max(), 1e-9)
    if regime.integer_index:
        trends = np.round(trends)

    comments = rng.poisson(
        np.exp(regime.log_comment_base + 1.2 * (ylog - level) + rng.normal(0, 0.5, n_weeks))
    )
    rate = 1 / (1 + np.exp(-(-2.3 + 0.6 * signal)))
    actionable = rng.binomial(comments, rate)
    high_intent = rng.binomial(actionable, 0.3)
    frustrated = rng.binomial(actionable - high_intent, 0.4)

    trends_series = pd.Series(trends, index=weeks, name="trends")
    weekly = pd.DataFrame(
        {
            "period_start": (weeks - pd.Timedelta(days=6)).tz_localize("UTC"),
            "total_comments": comments,
            "actionable_count": actionable,
            "high_intent_count": high_intent,
            "frustrated_demand_count": frustrated,
        }
    )
    return trends_series, weekly


def power_study(
    effects=(0.0, 0.2, 0.4),
    n_weeks: int = 270,
    replications: int = 100,
    config: H1Config | None = None,
    seed: int = 7,
    regimes: tuple[SimulationRegime, ...] = VOLUME_REGIMES,
) -> pd.DataFrame:
    """Share of synthetic worlds in which the primary test rejects, by effect size."""
    config = config or H1Config(horizons=(1,), n_bootstrap=500)
    rows = []
    for regime, effect in [(r, e) for r in regimes for e in effects]:
        rejections = 0
        rel = []
        median_comments = []
        for rep in range(replications):
            trends, weekly = simulate_panel(
                n_weeks, effect, seed=seed + 1000 * rep, regime=regime
            )
            median_comments.append(float(weekly["total_comments"].median()))
            panel = build_panel(trends, weekly)
            design = design_matrix(panel, None, 1)
            forecasts = walk_forward(design, 1, config)
            forecasts["spike"] = False
            comp = compare(forecasts, config, seed_offset=rep)
            row = comp[
                (comp["challenger"] == "intent")
                & (comp["incumbent"] == "attention")
                & (comp["stratum"] == "all")
            ].iloc[0]
            rel.append(row["relative_mae"])
            if row["p_one_sided"] < config.alpha_level and row["diff_ci_high"] < 0:
                rejections += 1
        rows.append(
            {
                "regime": regime.name,
                "integer_index": regime.integer_index,
                "median_weekly_comments": float(np.median(median_comments)),
                "effect": effect,
                # Share of next week's non-event search innovation that intent predicts.
                "explained_innovation_share": effect**2 / (effect**2 + INNOVATION_SD**2),
                "n_weeks": n_weeks,
                "replications": replications,
                "rejection_rate": rejections / replications,
                "median_relative_mae": float(np.median(rel)),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "CALENDAR_COLUMNS",
    "CALENDAR_COMPARISONS",
    "CALENDAR_FEATURE_SETS",
    "COMPARISONS",
    "FEATURE_SETS",
    "H1Config",
    "H1Result",
    "IDEALISED",
    "REALISTIC",
    "SimulationRegime",
    "VOLUME_REGIMES",
    "TRENDS_KEYWORD",
    "build_panel",
    "calendar_features",
    "compare",
    "design_matrix",
    "diebold_mariano",
    "load_calendar",
    "load_trends",
    "power_study",
    "run_calendar",
    "run_h1",
    "simulate_panel",
    "to_sunday_weeks",
    "walk_forward",
    "write_outputs",
]
