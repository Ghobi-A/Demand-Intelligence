# H1 analysis plan: behavioural intent and future search interest

This plan was committed **before** the weekly Google Trends history for the test
was fetched. Its git commit is the timestamp. Anything changed after the data
arrived is listed under [Deviations](#deviations) with a reason.

## Question

**H1.** Lagged community behavioural-intent features improve forecasts of
future search interest beyond historical search interest, known events and
comment volume.

This is the README's H1, made specific. Schaer, Kourentzes and Fildes (2022)
found pre-release search traffic adds accuracy to video-game sales forecasts.
Search interest is therefore the target here: it is public, available weekly,
and already known to carry demand information. The question is whether *what
people say* adds anything once *how much they say* is in the model.

## Data

| Input | Definition |
| --- | --- |
| Target | Weekly Google Trends index for "Kingdom Hearts 4", worldwide web search, one request covering the whole period (one 0–100 scale), fetched with `scripts/fetch_trends.py`. `<1` is read as 0.5. |
| Comments | `data/processed/weekly_demand_signals.csv`: 22,159 public comments, weekly from 2021-09-13. Rule-derived intent counts. |
| Events | `data/reference/events.csv`, gated on `announced_date` at each origin. |

**Week alignment.** Google's weeks run Sunday to Saturday and the comment
table's run Monday to Sunday. The Trends week starting Sunday *S* is paired with
the comment week ending on *S*. Comment features therefore end six days before
the search features at the same origin and never overlap a target week. Any
advantage from this alignment goes to the search-only model.

## Models

One estimator for every feature set: ridge regression on standardised features
with α = 1, an unpenalised intercept, and target log(1 + index). Forecasts are
back-transformed and clipped to 0–100. One model is fitted per horizon (direct
forecasting).

| Name | Features at origin week *t* |
| --- | --- |
| `naive` | Index at *t* (reference only) |
| `search` | log index at *t*, *t*−1, *t*−2; event active and event decay for the target week as known at *t* |
| `attention` | `search` + log(1 + comments) at *t*, *t*−1 |
| `intent` | `attention` + log(1 + actionable) at *t*, *t*−1; actionable, high-intent and frustrated-demand rates at *t* (0 when a week has no comments) |

## Evaluation

* **Walk-forward origins**, step one week. At origin *t*, training uses only rows
  whose target week *t'* + *h* ≤ *t*. Minimum 52 training rows.
* **Horizons:** 1, 2, 3 and 4 weeks. **Primary horizon: 1 week.**
* **Loss:** absolute error in index points. Reported: MAE, RMSE, bias, relative
  MAE.
* **Primary comparison:** `intent` against `attention` at *h* = 1.
* **Tests:** one-sided Diebold–Mariano on the absolute-error differential with
  a Newey–West variance (*h*−1 lags) and the Harvey–Leybourne–Newbold
  correction; a 95% moving-block bootstrap interval (block of 4 weeks, 2,000
  resamples, seed 20261218) for the mean difference.

### Decision rule

| Verdict | Condition |
| --- | --- |
| `supported` | DM p < 0.05 **and** the bootstrap interval lies entirely below 0 |
| `intent_features_worse` | The bootstrap interval lies entirely above 0 |
| `not_supported` | Anything else |
| `not_tested` | The evidence gate fails |

**Evidence gate.** At least 52 forecast origins at *h* = 1 and at least 3
separate spike episodes in the test period. A spike week is one at least 2× the
trailing 8-week median. Spike and quiet strata are reported descriptively. They
are defined from realised search, so they are not separate tests.

Secondary comparisons (`attention` vs `search`, `intent` vs `search`, `search`
vs `naive`, and horizons 2–4) are reported without multiplicity correction and
do not change the verdict.

**Robustness (reported, not decisive):** ridge α of 0.1 and 10.

## Power: what a null result would mean

The test was run on synthetic worlds with known answers before touching the
real target. The synthetic worlds have the same length, estimator and decision
rule as the real run. Search follows a log-AR(1) with eight event spikes.
Comment volume rises with search. Next week's search innovation is partly
visible in this week's actionable-comment rate. The *explained share* is the
fraction of next week's non-event search variation that intent predicts.
Results: [`reports/h1_trends/power.csv`](../reports/h1_trends/power.csv).

| Setting | Median comments/week | Rejection rate when intent explains 0% / 25% / 57% |
| --- | ---: | --- |
| KH4-like (current table) | 3 | 0% / 0% / 1% |
| Rounded index | 9 | 0% / 2% / 10% |
| Rounded index | 23 | 0% / 4% / 38% |
| Rounded index | 62 | 0% / 14% / 71% |
| Rounded index | 170 | 0% / 20% / 90% |
| Unrounded index | 170 | 0% / 22% / 89% |

**Reading.** No setting produced a false positive in 100 null worlds, so the
two-part decision rule is conservative. Power depends on comment volume, not on
Google's rounding: with about 170 comments in a typical week the rounded and
unrounded index give the same power. At the current table's median of 3
comments a week, the test detected a large effect (57% of next week's search
variation) in 1 of 100 worlds. With about 60 comments a week it detected it in
71 of 100.

**So a `not_supported` verdict on the current table would not be evidence
against H1.** It would show that the table is too sparse in quiet weeks to
measure intent. That outcome is recorded in advance here, so it cannot be
reinterpreted after the result. Testing H1 properly needs roughly 60 or more
comments in a typical week, which means continuous collection rather than
trailer-week snapshots.

## Known limitations

* **The comment table is not volume-representative.** It covers comments from 27
  selected YouTube videos (21,796) and Reddit (363), re-collected in December 2026. Video choice was made with
  hindsight, so busy weeks partly reflect which uploads were selected.
* **Intent labels are regex rules.** Their precision on this corpus was
  validated only on the 200-comment development sample.
* **Trends values are sampled and rounded** to integers on one 0–100 scale set
  by the largest spike.
* **Search includes all KH4 news**, not only the events in the calendar. The
  calendar holds only the two 2026 trailers.
* A positive result would show predictive value in search interest. It would
  not show an effect on sales.

## Deviations

Recorded after the data arrived. None changes the model, features, decision
rule or gate.

1. **Trends window.** The first request (2021-09-12 to 2026-12-12) returned
   monthly values, because Google gives weekly values only for ranges of up to
   five years. It was discarded without analysis. The re-request covered
   2021-12-13 to 2026-12-12 and returned 261 weekly values on one scale. The 13
   weeks lost at the start held 1 comment and fall inside the 52-week training
   burn-in. `scripts/fetch_trends.py` now refuses non-weekly output.
2. **Provenance bug.** The run script failed while recording the input path
   (a relative-path error) before writing any output. This was fixed with no
   analytical change.

Result: [docs/H1_TRENDS_RESULT.md](H1_TRENDS_RESULT.md).
