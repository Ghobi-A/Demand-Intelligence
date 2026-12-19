# Exploratory: scheduled-showcase calendar and search-interest forecasts

**Status: exploratory.** This analysis was specified *after* the
[H1 result](H1_TRENDS_RESULT.md) was known. That result showed no model
anticipated reveal spikes. This file and the calendar were committed before the
run below, but the author had already seen the Trends series. Treat any gain as
a hypothesis for a future frozen test, not as a confirmed effect.

## Questions

1. Does knowing which showcases are scheduled improve one- to four-week
   forecasts of search interest for "Kingdom Hearts 4" beyond search history?
2. Does H1's answer change once the baseline includes that calendar?

## Calendar without hindsight

[`data/reference/showcase_calendar.csv`](../data/reference/showcase_calendar.csv)
holds 24 events. The obvious calendar is the dates on which KH4 appeared, but
that is hindsight. A forecaster in May 2026 did not know KH4 would be at the
June Nintendo Direct. So the calendar follows a rule that could have been
applied at the time:

* **Every edition, 2022 to 2026, of the recurring showcases where Square Enix
  or Disney games are presented:** The Game Awards, Summer Game Fest, D23,
  gamescom Opening Night Live and Tokyo Game Show. Editions are included
  whether or not KH4 appeared.
* **Scheduled Kingdom Hearts franchise events:** only the 20th anniversary
  event (April 2022), which was announced in January 2022.
* **Excluded: Nintendo Directs, State of Play and similar shows.** They are
  announced about a day ahead, so a forecast made the previous week can never
  know about them.

**Announcement dates.** An event counts only if its date was public by the end
of the origin week. Eleven rows cite a source showing the date was public
months ahead. The other thirteen are annual fixtures with ticketing; their
`announced_date` is set to 35 days before the event (`assumed_at_least_5_weeks`).
That is the minimum lead the longest horizon needs, so these rows assume
nothing beyond "the date was public five weeks ahead". A test checks every row
has at least that lead.

The `kh4_shown` column is descriptive and is never used as a feature. Its
"no" entries for 2022 to early 2026 rest on reporting that the June 2026
Nintendo Direct was KH4's first showing in over four years
([PC Gamer](https://www.pcgamer.com/games/action/kingdom-hearts-4-shows-first-signs-of-life-after-4-years-of-radio-silence/)).
Two 2026 shows are marked `unknown`.

## Features and models

Each feature describes the target week (Sunday to Saturday) as known at the
origin:

| Feature | Meaning |
| --- | --- |
| `showcase_in_target_week` | A known showcase falls in the target week |
| `showcase_in_prior_week` | A known showcase fell in the week before the target week (the tail) |
| `franchise_in_target_week` | A known Kingdom Hearts franchise event falls in the target week |

These replace nothing. The H1 estimator, origins, horizons, loss, Diebold–Mariano
test and block bootstrap are unchanged. The H1 run reproduces exactly after the
code change.

| Model | Features |
| --- | --- |
| `search` | H1 baseline (search history + event features) |
| `search_calendar` | `search` + calendar |
| `attention_calendar` | `search_calendar` + comment volume |
| `intent_calendar` | `attention_calendar` + intent |

Comparisons reported: `search_calendar` vs `search` (question 1) and
`intent_calendar` vs `attention_calendar` (question 2), at every horizon. There
is no verdict and no multiplicity correction.

## What to expect

The calendar can help only if showcase weeks lift KH4 search on average. KH4
was absent from almost every showcase before 2026. So a model trained on
2022–2025 should learn a small showcase effect and still miss the 2026 spikes.
That would be the honest answer: KH4's reveals were not forecastable from the
schedule. A large gain would more likely come from the 2026 events dominating
the late training windows than from a stable effect.

## Results

Full tables: [reports/h1_trends/event_calendar/report.md](../reports/h1_trends/event_calendar/report.md).
18 calendar events fall inside the forecast period (January 2023 to December 2026).

**1. The calendar did not improve the search baseline.** At one week, relative
MAE was 1.018 (mean difference +0.02 index points, 95% interval −0.02 to
+0.08, one-sided DM p = 0.80). Horizons 2–4 were also within ±3% with
intervals spanning zero.

**2. H1's answer is unchanged.** On the calendar baseline, adding intent to
comment volume gave a one-week relative MAE of 1.016 (interval −0.02 to +0.08).

**Where the calendar did and did not help (descriptive, post hoc).** In the
18 showcase weeks, one-week MAE fell from 3.45 to 3.27 index points. Showcase
weeks did lift KH4 search slightly even without a KH4 appearance: for example,
Tokyo Game Show 2025 reached 7 against a baseline forecast of 4.3
and a calendar forecast of 4.9. In the other weeks,
MAE rose from 1.13 to 1.18. The two effects roughly cancel. The two scheduled
showcases where KH4 *did* appear were still missed by about 20 index points:
D23 2026 (actual 24, calendar model 5.0) and The Game Awards 2026 (actual 25,
calendar model 4.7). The June 2026 Nintendo Direct (actual 61) could not be in
the calendar.

## What this means

* **KH4's reveals were not forecastable from the schedule.** The calendar says
  *when* a showcase happens, not *whether* KH4 will be in it. Before 2026 KH4
  skipped every showcase, so the model rightly learned only a small showcase
  effect.
* **The useful signal would be appearance confirmation,** such as a publisher
  confirming a title for a show, or a lineup announcement like Square Enix's
  Tokyo Game Show list. These are public a few days to weeks ahead. They should
  be collected prospectively as their own dated feature. Adding them now from
  memory would bring back hindsight.
* For a first-party forecaster the equivalent is the internal marketing
  calendar. The publisher knows its own reveal dates, which is exactly the
  information this public test lacks.
