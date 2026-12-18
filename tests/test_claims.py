"""Reconcile README claims against committed reports at their displayed precision."""

import csv
import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
ML = "reports/ml/"
EVENT = "reports/event_study/"
REC = "reports/recsys/"
STUDY = REC + "study/"
TABLE_COLUMNS = ("ndcg@10", "ndcg@10_ci_low", "ndcg@10_ci_high", "recall@20", "coverage@20")


@cache
def report(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return json.load(stream) if path.endswith(".json") else list(csv.DictReader(stream))


def only(rows, **criteria):
    matches = [row for row in rows if all(row[k] == v for k, v in criteria.items())]
    assert len(matches) == 1, criteria
    return matches[0]


def signed_range(values, precision=0):
    return f"{min(values):+.{precision}%} to {max(values):+.{precision}%}".replace("-", "−")


def nrange(values, precision, percentage=False):
    code = "%" if percentage else "f"
    return f"{min(values):.{precision}{code}}–{max(values):.{precision}{code}}"


def quarter(date):
    year, month = date.split("-")[:2]
    return f"Q{(int(month) - 1) // 3 + 1} {year}"


def nlp_values():
    labels = report("reports/data_quality/labelled_data_report.json")
    link = report(ML + "leakage_sensitivity/summary.json")["near_duplicate_linking"]
    intent = labels["sentiment_vs_intent"]
    paired = only(report(ML + "leakage_sensitivity/paired_differences.csv"),
                  model="char_word_svm", versus="rules", metric="pr_auc")
    values = {
        "nlp.rows": str(labels["total_rows"]),
        "nlp.groups": str(labels["unique_groups"]),
        "nlp.annotators": str(report("reports/data_quality/dataset_audit.json")["annotators_count"]),
        "nlp.youtube": str(labels["source_distribution"]["youtube"]),
        "nlp.empty": str(len(labels["empty_classes"])),
        "nlp.linked": f"{link['original_groups']} → {link['effective_groups']}",
        "nlp.pairs": str(link["cross_group_pair_count"]),
        "nlp.interval": f"{float(paired['ci_low']):+.3f} to {float(paired['ci_high']):+.3f}"
                        .replace("-", "−"),
    }
    for sign, field in (("positive", "positive_general"), ("negative", "negative_actionable")):
        values[f"nlp.{sign}.numerator"] = str(intent[field])
        values[f"nlp.{sign}.denominator"] = str(intent[sign])
        values[f"nlp.{sign}.share"] = f"{intent[field] / intent[sign]:.0%}"
    for key, folder in (("original", "model_comparison"), ("linked", "leakage_sensitivity")):
        rows = report(ML + folder + "/point_estimates.csv")
        for model in ("rules", "char_word_svm"):
            values[f"nlp.{model}.{key}"] = f"{float(only(rows, model=model)['pr_auc']):.3f}"
    return values


def event_values():
    videos = report(EVENT + "video_window_metrics.csv")
    by_event = defaultdict(list)
    for row in videos:
        by_event["d23" if row["event_name"].startswith("D23") else "june"].append(row)
    weekly = report("data/processed/weekly_demand_signals.csv")
    meta = report("data/processed/weekly_demand_signals.meta.json")["aggregation"]
    snapshots = [r for r in report(EVENT + "survivorship.csv") if r["measurable"] == "True"]
    windows = {"2h": "2-hour", "24h": "24-hour", "7d": "7-day", "28d": "28-day"}
    assert {r["window"] for r in videos} == windows.keys()
    values = {
        "event.total": str(len({r["video_label"] for r in videos})),
        "event.count": str(len(by_event)),
        "event.windows": ", ".join(list(windows.values())[:3]) + " and 28-day",
        "event.snapshot_missing": (
            f"{sum(float(r['missing_later']) for r in snapshots) / sum(float(r['snapshot_comments']) for r in snapshots):.1%}"
        ),
        "event.weekly_count": f"{sum(int(r['total_comments']) for r in weekly):,}",
        "event.weekly_dates": " to ".join(
            meta["timestamp_report"][key][:10] for key in ("earliest", "latest")
        ),
        "event.weekly_gap": str(sum(
            int(r["total_comments"]) == 0
            for r in weekly if "2026-04-27" <= r["period_start"] < "2026-06-08"
        )),
    }
    for event, rows in by_event.items():
        seven_days = [r for r in rows if r["window"] == "7d"]
        values[f"event.{event}.count"] = str(len(seven_days))
        values[f"event.{event}.actionable"] = nrange(
            [float(r["actionable_rate"]) for r in seven_days], 1, percentage=True
        ).replace("%–", "–")
        values[f"event.{event}.sentiment"] = nrange(
            [float(r["mean_compound"]) for r in seven_days], 2
        )
    trends = report(EVENT + "google_trends_summary.csv")
    values["event.trends_peaks"] = " against ".join(f"{float(r['peak_index']):.0f}" for r in trends)
    return values


def benchmark_values():
    eda = report(REC + "eda.json")
    result = report(REC + "results.json")
    test = result["test"]
    paired = report(REC + "paired_vs_strongest_baseline.csv")
    als = only(paired, model="als", metric="ndcg@10")
    blend = only(paired, model="blend_als_recency", metric="ndcg@10")
    strict = test["cold_items"]["strict"]["models"]
    segments = report(REC + "segment_results.csv")
    heavy = only(segments, model="als", segment_type="user_history", segment="20+")
    popularity = only(segments, model="recency_popularity", segment_type="user_history",
                      segment=heavy["segment"])
    assert float(heavy["ndcg@20"]) > float(popularity["ndcg@20"])
    tails = sorted(
        (r for r in segments if r["segment"] == "long-tail items"),
        key=lambda r: float(r["ndcg@20"]), reverse=True,
    )
    assert [r["model"] for r in tails[:2]] == ["item_knn", "content"]
    values = {
        "rec.reviews": f"{eda['interactions'] / 1e6:.2f}M",
        "rec.accounts": f"{eda['users'] / 1e6:.1f}M",
        "rec.games": f"{eda['items'] / 1e3:.0f}k",
        "rec.quarter": quarter(test["diagnostics"]["cutoff"]),
        "rec.users": f"{test['diagnostics']['evaluated_users'] / 1e3:.0f}k",
        "rec.als_loss": f"{abs(float(als['rel_diff'])):.0%}",
        "rec.blend_gain": f"{float(blend['rel_diff']):+.1%}",
        "rec.blend_ci": " to ".join(f"{float(blend[k]):+.4f}" for k in ("ci_low", "ci_high")),
        "rec.history": heavy["segment"],
        "rec.cold_ratio": f"{strict['content']['ndcg@10'] / strict['random']['ndcg@10']:.0f}×",
        "rec.ndcg_cutoff": result["config"]["evaluation"]["selection_metric"].upper(),
    }
    for row in report(REC + "test_results.csv"):
        for column, precision in zip(TABLE_COLUMNS, (".4f", ".4f", ".4f", ".3f", ".1%")):
            values[f"rec.{row['model']}.{column}"] = format(float(row[column]), precision)
    return values


def rolling_values():
    all_pairs = report(STUDY + "rolling_paired.csv")
    adaptive = [r for r in all_pairs if r["model"] == "adaptive_blend" and r["metric"] == "ndcg@10"]
    by_reference = {
        model: [r for r in adaptive if r["reference"] in refs]
        for model, refs in (
            ("fixed", {"fixed_blend_50_50"}), ("learned", {"learned_blend"}),
            ("baseline", {"popularity", "recency_popularity", "item_knn", "content"}),
        )
    }
    data = report(STUDY + "rolling_test_results.csv")
    dates = sorted({r["window"] for r in data})
    first, primary = dates[0], dates[-1]
    selection = report(STUDY + f"windows/{primary}/selection.json")
    tuning = report(STUDY + f"windows/{primary}/validation_tuning.csv")
    assert selection["als"]["params"]["confidence"] == "decay_hours"
    best_confidence = {
        mode: max(float(r["val_ndcg@10"]) for r in tuning
                  if r["family"] == "als" and json.loads(r["params"])["confidence"] == mode)
        for mode in ("decay", "hours")
    }
    als_vs_recency = {}
    for date in dates:
        als = only(data, model="als", window=date)
        recency = only(data, model="recency_popularity", window=date)
        als_vs_recency[date] = tuple(float(r["ndcg@10"]) for r in (als, recency))
    losses = [date for date, (a, b) in als_vs_recency.items() if a < b]
    assert len(losses) == 1
    loss = losses[0]
    a, b = als_vs_recency[loss]
    diverse = [float(r["rel_diff"]) for r in all_pairs if r["model"] == "adaptive_diverse"
               and r["reference"] == "adaptive_blend" and r["metric"] == "ndcg@10"]
    policies = {r["policy"] for r in report(STUDY + "identity_sensitivity.csv")}
    for policy in policies:
        pairs = report(STUDY + f"identity/{policy}/paired.csv")
        for reference in ("fixed_blend_50_50", "recency_popularity"):
            assert float(only(pairs, model="adaptive_blend", reference=reference,
                              metric="ndcg@10")["diff"]) > 0
    for key in ("fixed", "baseline"):
        rows = by_reference[key]
        assert sorted(r["window"] for r in rows) == dates
        assert all(float(r["ci_low"]) > 0 for r in rows)
    adaptive_coverage = [float(r["coverage@20"]) for r in data if r["model"] == "adaptive_blend"]
    diverse_coverage = [float(r["coverage@20"]) for r in data if r["model"] == "adaptive_diverse"]
    als_primary, recency_primary = als_vs_recency[primary]
    return {
        "roll.quarters": str(len(dates)),
        "roll.dates": f"{quarter(first)} – {quarter(primary)}",
        "roll.fixed_weights": f"{selection['fixed_blend_50_50']['params']['weight'] * 100:.0f}/"
                              f"{(1 - selection['fixed_blend_50_50']['params']['weight']) * 100:.0f}",
        "roll.fixed_gain": signed_range([float(r["rel_diff"]) for r in by_reference["fixed"]]),
        "roll.baseline_gain": signed_range([float(r["rel_diff"]) for r in by_reference["baseline"]]),
        "roll.learned_wins": str(sum(float(r["rel_diff"]) > 0 for r in by_reference["learned"])),
        "roll.learned_loss": f"{abs(float(only(by_reference['learned'], window=primary)['rel_diff'])):.1%}",
        "roll.decay_gain": f"{best_confidence['decay'] / best_confidence['hours'] - 1:.0%}",
        "roll.als_gain": f"{als_primary / recency_primary - 1:.0%}",
        "roll.other_quarters": str(len(dates) - 1),
        "roll.other_als_wins": str(sum(a > b for a, b in als_vs_recency.values()) - 1),
        "roll.als_loss_quarter": quarter(loss),
        "roll.als_loss_score": f"{a:.4f}",
        "roll.als_loss_reference": f"{b:.4f}",
        "roll.als_loss": f"{a / b - 1:.0%}".replace("-", "−"),
        "roll.coverage_before": nrange(adaptive_coverage, 0, True).replace("%–", "–"),
        "roll.coverage_after": nrange(diverse_coverage, 0, True).replace("%–", "–"),
        "roll.penalty_ndcg": signed_range(diverse, 1),
        "roll.policies": str(len(policies)),
    }


def matrix():
    doc = (ROOT / "docs/CLAIMS.md").read_text(encoding="utf-8")
    return [tuple(part.strip().strip("`") for part in line.strip("|").split("|"))
            for line in doc.splitlines() if line.startswith("| `")]


def h1_values():
    folder = "reports/h1_trends/"
    primary = only(report(folder + "comparisons.csv"), horizon="1", challenger="intent",
                   incumbent="attention", stratum="all")
    power = [r for r in report(folder + "power.csv") if float(r["effect"]) == 0.4]
    sparse = only(power, regime="kh4_like")
    dense = only(power, regime="integer_index_comment_base_4")
    return {
        "h1.origins": str(report(folder + "summary.json")["origins_by_horizon"]["1"]),
        "h1.relative_mae": f"{float(primary['relative_mae']):.3f}",
        "h1.interval": (f"{float(primary['diff_ci_low']):+.2f} to "
                        f"{float(primary['diff_ci_high']):+.2f}").replace("-", "−"),
        "h1.sparse_comments": f"{float(sparse['median_weekly_comments']):.0f}",
        "h1.power_sparse": f"{float(sparse['rejection_rate']):.0%}",
        "h1.power_dense": f"{float(dense['rejection_rate']):.0%}",
    }


@pytest.fixture(scope="module")
def recomputed():
    return nlp_values() | event_values() | benchmark_values() | rolling_values() | h1_values()


@pytest.mark.parametrize(("claim", "description", "value", "source", "status"), matrix(),
                         ids=[row[0] for row in matrix()])
def test_reconciled_claim(claim, description, value, source, status, recomputed):
    if status == "Untested":
        assert claim not in recomputed
        assert value in README
        return
    assert status == "Reconciled"
    assert all((ROOT / path).is_file() for path in source.split(" · "))
    assert recomputed[claim] == value


def test_matrix_covers_every_computed_claim(recomputed):
    rows = matrix()
    assert len(rows) == len({row[0] for row in rows})
    assert set(recomputed) == {claim for claim, _, _, _, status in rows if status == "Reconciled"}


def test_readme_benchmark_table_displays_the_reconciled_values(recomputed):
    names = dict(zip(
        ("Global popularity", "**Recency-weighted popularity** (validation-selected baseline)",
         "Item-item CF", "Content (genres, specs, developer, publisher)",
         "Implicit ALS (own CG implementation)", "Hybrid ALS + content",
         "**Blend ALS + recency popularity**"),
        ("popularity", "recency_popularity", "item_knn", "content", "als",
         "hybrid_als_content", "blend_als_recency"),
    ))
    for name, model in names.items():
        row, = re.findall(rf"^\| {re.escape(name)} \| (.+) \|$", README, flags=re.M)
        rendered = re.findall(r"\d+\.\d+%?", row)
        assert rendered == [recomputed[f"rec.{model}.{column}"] for column in TABLE_COLUMNS]


def test_readme_prose_displays_reconciled_values(recomputed):
    values = recomputed
    words = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six"}
    assert_readme = [
        f"{values['nlp.rows']} labelled Kingdom Hearts IV comments",
        f"single near-duplicate pair of discussions ({values['nlp.linked']} splitting units)",
        f"The linked evaluation found {words[values['nlp.pairs']]} such pair",
        f"interval was {values['nlp.interval']}",
        f"{values['nlp.positive.numerator']} of {values['nlp.positive.denominator']} VADER-positive "
        f"comments ({values['nlp.positive.share']})",
        f"{values['nlp.negative.numerator']} of {values['nlp.negative.denominator']} VADER-negative "
        f"comments ({values['nlp.negative.share']})",
        f"{values['nlp.rows']} comments across {values['nlp.groups']} discussions, with "
        f"{words[values['nlp.annotators']]} annotator and {values['nlp.youtube']} of "
        f"{values['nlp.rows']} rows from YouTube",
        f"{words[values['nlp.empty']]} intent classes have no labels",
        f"{words[values['event.count']]}-event comparison",
        f"{words[values['event.total']]} selected trailer videos, "
        f"{words[values['event.june.count']]} from the June 2026 Nintendo Direct and "
        f"{words[values['event.d23.count']]} from D23",
        f"matched {values['event.windows']} windows",
        f"{values['event.d23.actionable']} across the D23 videos and "
        f"{values['event.june.actionable']} across the June videos",
        f"{values['event.d23.sentiment']} for D23 and {values['event.june.sentiment']} for June",
        f"peaked higher ({values['event.trends_peaks']})",
        f"{values['event.snapshot_missing']} of June's early snapshot",
        f"a {words[values['event.weekly_gap']]}-week gap",
        f"{values['event.weekly_count']} public comments from {values['event.weekly_dates']}",
        f"{values['rec.reviews']} dated Steam reviews by {values['rec.accounts']} pseudonymous "
        f"accounts on {values['rec.games']} games",
        f"Test quarter ({values['rec.quarter']}, {values['rec.users']} accounts)",
        f"{values['rec.als_loss']} below time-decayed popularity",
        f"{values['rec.blend_gain']} {values['rec.ndcg_cutoff']}, paired CI {values['rec.blend_ci']}",
        f"{values['rec.history']} prior reviews",
        f"{values['rec.cold_ratio']} random on {values['rec.ndcg_cutoff']}",
        f"{words[values['roll.quarters']]} rolling quarters, {values['roll.dates']}",
        f"fixed {values['roll.fixed_weights']} blend in all {words[values['roll.quarters']]}",
        f"by {values['roll.baseline_gain']}",
        f"in {words[values['roll.learned_wins']]} quarters but lost by {values['roll.learned_loss']}",
        f"confidence by about {values['roll.decay_gain']} on primary-quarter validation",
        f"recency popularity by {values['roll.als_gain']} on that quarter",
        f"Across the {words[values['roll.other_quarters']]} other quarters",
        f"in {words[values['roll.other_als_wins']]} and lost in {values['roll.als_loss_quarter']} "
        f"({values['roll.als_loss_score']} against {values['roll.als_loss_reference']}, "
        f"{values['roll.als_loss']})",
        f"from {values['roll.coverage_before']} to {values['roll.coverage_after']} with "
        f"NDCG@10 changes of {values['roll.penalty_ndcg']}",
        f"under all {words[values['roll.policies']]} identity-filter policies",
    ]
    for snippet in assert_readme:
        assert snippet in README, snippet
    for snippet in (values["roll.fixed_gain"], values["roll.baseline_gain"]):
        assert README.count(snippet) == 2, snippet

    for name, model in (("Word-and-character SVM", "char_word_svm"), ("Regex rules", "rules")):
        assert (f"| {name} | {values[f'nlp.{model}.original']} | "
                f"{values[f'nlp.{model}.linked']} |") in README


def test_readme_displays_the_h1_values():
    values = h1_values()
    for claim, value in values.items():
        assert value in README, claim
    assert f"{values['h1.relative_mae']}, a mean difference" in README
    assert f"interval {values['h1.interval']})" in README
