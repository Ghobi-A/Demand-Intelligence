# H1 result: intent did not improve search-interest forecasts, and the test was underpowered

**Verdict: `not_supported`** under the [pre-specified plan](H1_TRENDS_PLAN.md),
which was committed before the Trends data was fetched. A synthetic power
check committed with the plan shows that the current comment table could not
have detected even a large effect. So the result is uninformative about H1
itself. Collection, not modelling, is the binding constraint.

Full tables: [reports/h1_trends/report.md](../reports/h1_trends/report.md).

## What was tested

The test forecast weekly Google Trends interest for "Kingdom Hearts 4"
(worldwide, 261 weeks from December 2021) one to four weeks ahead. Each of 206
walk-forward origins from late December 2022 to November 2026 refitted every
model on data available at that point. Three nested feature sets shared one
estimator:

* **Search + events:** own search history and event features known at the
  origin.
* **+ comment volume:** adds weekly comment counts.
* **+ behavioural intent:** adds actionable, high-intent and frustrated-demand
  counts and rates.

## Results

| One week ahead | MAE (index points) |
| --- | ---: |
| Naive (last week's value) | 1.60 |
| Search + events | 1.34 |
| + comment volume | 1.34 |
| + behavioural intent | 1.36 |

* **Primary test.** Adding intent features to the volume-only model raised MAE
  by a factor of 1.021. The mean difference was +0.03 index points, 95%
  interval −0.02 to +0.07, one-sided Diebold–Mariano p = 0.88.
* **Comment volume added nothing.** Its relative MAE against search + events
  was 1.000.
* **At three and four weeks**, intent features were slightly but detectably
  worse: the intervals lie above zero. This is a secondary comparison, made
  without multiplicity correction.
* **Robustness.** Ridge penalties of 0.1 and 10 gave the same verdict.
* **No model anticipated a reveal.** Errors in the nine spike target weeks
  averaged about 17 index points against about 0.6 in quiet weeks. In the
  weeks when the May 2025, June Direct, D23, September and Game Awards spikes
  began, every model forecast 3–7 index points.

## Why the null does not count against H1

In synthetic worlds with the same length, estimator and decision rule, the
test never produced a false positive. Its power, however, depended almost
entirely on comment volume:

| Median comments in a week | Detected a large planted effect (57% of next week's search variation) |
| ---: | ---: |
| 3 (the current table) | 1 in 100 |
| 23 | 38 in 100 |
| 62 | 71 in 100 |
| 170 | 90 in 100 |

The current table has a median of 3 comments a week. It was assembled from
trailer videos re-collected after the fact, so most weeks are near-empty and
intent rates are mostly noise. Google rounding the index to integers made no
difference to power.

## What it means in practice

* **For forecasting search interest week to week**, a simple model on search
  history had 17% lower MAE than last-week-naive at one week, though the
  interval included no gain (p = 0.16). Neither comment volume nor intent added
  to it.
* **Reveal timing drives search spikes.** Community discussion reacts to that
  timing and does not anticipate it. A follow-up added a calendar of every
  scheduled showcase from 2022 to 2026, built without hindsight. It did not
  improve the forecasts either (relative MAE 1.018), because the schedule says
  when a show happens, not whether KH4 is in it.
  [Exploratory calendar analysis](EVENT_CALENDAR_ANALYSIS.md)
* **To test H1 properly, collect continuously.** Roughly 60 or more comments in
  a typical week, from a fixed set of sources, gathered prospectively rather
  than from trailer snapshots. Freeze this plan and rerun it after 52 more
  weeks.

## Limits

The comment table is not volume-representative, and its videos were chosen
with hindsight. Intent labels come from regex rules. Trends values are sampled
and include all KH4 news. Search interest is not sales.
