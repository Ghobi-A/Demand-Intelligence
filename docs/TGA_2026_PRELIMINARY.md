# Kingdom Hearts IV at The Game Awards 2026 · Preliminary YouTube results

The first authorised snapshot saved **759 top-level comments** from the official English publisher upload and The Game Awards excerpt. The common first 20 minutes yielded **623 eligible comments on the publisher upload and 26 on the excerpt**. These are surviving comments retrievable from the selected uploads when the collector ran.

## Matched 20-minute comment window

| Upload | Eligible top-level comments | VADER-positive | Mean VADER compound | Regex actionable |
|---|---:|---:|---:|---:|
| KINGDOM HEARTS English | 623 | 245 (39.3%) | +0.133 | 10 (1.6%) |
| The Game Awards excerpt | 26 | 13 (50.0%) | +0.246 | 2 (7.7%) |

The publisher upload accounted for 96% of eligible comments in this matched slice. The excerpt's actionable percentage represents two rule hits. The uploads served different audiences, and the small excerpt sample leaves considerable uncertainty around differences in sentiment or expressed intent. The term *actionable* here denotes a hit on the existing behavioural-intent rules.

The [aggregate output](../reports/tga_2026_december/preliminary.json) includes the 5- and 15-minute slices, first capture totals, and publication and retrieval timestamps. The English upload had 732 raw rows, of which 10 had empty text. Its full first capture scored 722 rows, with 287 positive and 10 actionable. The excerpt scored all 27 rows, with 13 positive and two actionable. Capture durations differ, so the matched slice is the basis for the table.

## Engagement and replies

| Upload | API statistics received (11 Dec UTC) | Views | Likes | Video comment total |
|---|---:|---:|---:|---:|
| KINGDOM HEARTS English | 02:12:12 | 5,599 | 5,791 | 879 |
| The Game Awards excerpt | 02:12:06 | 3,245 | 223 | 30 |
| Square Enix Japanese | 02:12:43 | 3,388 | Unavailable | Unavailable |

The English publisher counters returned more likes than views at that observation. Counter synchronisation is unknown, so the values are retained without a like rate. Video-level comment totals include replies. At 02:17 UTC, a separate API pass captured 141 replies on selected publisher threads and two on selected excerpt threads. The later timestamps and parent-selection rule prevent using those counts to reconcile the earlier totals exactly. Replies are excluded from the matched top-level analysis.

## Interpretation and next comparison

The 20-minute slice uses creation time in the half-open interval from publication through 20 minutes, anchored separately to each upload. The fetch began after both windows closed. The generator uses the existing preprocessing, VADER and rule code pinned at `a6848eb` and reports the VADER package version. The English heuristics were applied to comments on the English-language uploads. Individual comment languages were not verified. No fitted model evaluation was performed.

The first historical benchmark shared by June Direct and D23 is two hours. The first capture precedes that cutoff. The later recapture below supports a surviving-comment slice for that period. Engagement comparisons require totals captured at matching times. Keep each upload separate because dates, channels, audience composition and comment survivorship differ.

The EIDR disclosure is a possible anticipation effect, and this sample cannot identify its effect. Japanese evaluation is blocked because the verified Japanese upload disables comments and no alternate authorised sample was verified. Reddit is discovery only pending approved API access. Views, likes, sentiment and rule hits provide no observed purchase or wishlist outcomes. [Collection method and manifest](TGA_2026_COLLECTION.md)

## Reproduction

Run the following from the repository root with the authorised private snapshot available.

```bash
python -m src.tga_preliminary \
  --snapshot-directory data/private/raw/tga_2026_december/20261211T021159.415400Z \
  --output reports/tga_2026_december/preliminary.json
```

## Supplementary IGN media upload

[IGN’s upload](https://www.youtube.com/watch?v=4_6pQY1diaw) was published at 01:49:00 UTC. At 02:25:01 UTC, the API returned 14,240 views, 868 likes and 118 video comments. The collector saved 100 top-level comments, all timestamped. The first 20 minutes contained 66 eligible comments, with 34 VADER-positive (51.5%), mean compound +0.187, and one actionable regex hit (1.5%). The source is a third-party media upload with its own audience and collection time. The original two-upload comparison retains its original denominator. [IGN aggregate results](../reports/tga_2026_december/ign_earliest.json)

## 11 December recapture and matched two-hour comparison

The API recapture ran from 11:23 to 11:25 UTC, roughly 9½ hours after publication. It returned 2,659 top-level comments. The two-hour slice uses the creation times of comments still retrievable at recapture. It cannot recover comments removed before then. The view counts in the aggregate file are from the recapture, so they cannot be compared as two-hour engagement. [Recapture aggregates](../reports/tga_2026_december/recapture_1123.json)

| Upload | Eligible comments in first two hours | VADER-positive | Mean VADER compound | Regex actionable |
|---|---:|---:|---:|---:|
| KINGDOM HEARTS English | 1,569 | 44.1% | +0.170 | 17 (1.08%) |
| The Game Awards excerpt | 53 | 50.9% | +0.195 | 2 (3.77%) |
| IGN | 176 | 45.5% | +0.159 | 1 (0.57%) |

On the same KINGDOM HEARTS channel, the June Direct teaser had 4,195 eligible comments, mean compound +0.098 and 7.32% actionable. The D23 extended trailer had 559, +0.241 and 3.40% actionable. TGA fell between them on comment volume and average sentiment, and had the lowest regex actionable share of the three. The releases differ in format, timing and audience, and the EIDR leak may have influenced anticipation. These are descriptive differences in available comments. The English rules are unvalidated on these cohorts, and the data contain no purchase or wishlist outcomes. [Historical two-hour benchmarks](https://github.com/Ghobi-A/Demand-Intelligence/blob/main/reports/event_study/video_window_metrics.csv)

The Japanese upload still had comments disabled. Its recapture returned 319,383 views.

## Disney and PlayStation uploads and character mentions

The 12 December recapture, from 08:40 to 08:42 UTC, retrieved 3,290 top-level comments across the three uploads below. The keyword analysis uses comments still retrievable from the first two hours after each upload's own publication time. The Disney and PlayStation uploads went live more than two hours after the KINGDOM HEARTS upload.

| Upload | Published 11 Dec UTC | Top-level comments captured | First two hours | Vincent or Valentine | Final Fantasy or FF | Zootopia | Haunted Mansion |
|---|---:|---:|---:|---:|---:|---:|---:|
| [KINGDOM HEARTS](https://www.youtube.com/watch?v=FBlKkt0Vj3Y) | 01:44:23 | 2,516 | 1,584 | 266 (16.8%) | 152 (9.6%) | 221 | 205 |
| [Disney](https://www.youtube.com/watch?v=sOqoTo8o9NQ) | 04:00:22 | 561 | 185 | 19 (10.3%) | 14 (7.6%) | 30 | 26 |
| [PlayStation](https://www.youtube.com/watch?v=8GQrxFL3PQ8) | 04:18:06 | 213 | 29 | 4 (13.8%) | 1 (3.4%) | 3 | 1 |

On the KINGDOM HEARTS upload, Vincent or Valentine was the most frequent of these four keyword groups. The case-insensitive scan counted each comment once per group and allowed overlap across groups. The Final Fantasy group included variants such as FF7 and FFVII. The counts use retrievable comments before sentiment preprocessing. They measure explicit mentions. Excitement, speculation, implicit references and desire for the wider cast to return need separate annotation. The small PlayStation sample and staggered release times limit comparisons across channels.
