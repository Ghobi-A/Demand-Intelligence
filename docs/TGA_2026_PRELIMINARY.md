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

The first historical benchmark shared by June Direct and D23 is two hours. The TGA first capture precedes that cutoff, so cross-event rankings and deltas remain pending. A later API pull can support a surviving-comment slice for that period. Engagement comparisons require totals captured at matching times. Keep each upload separate because dates, channels, audience composition and comment survivorship differ.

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
