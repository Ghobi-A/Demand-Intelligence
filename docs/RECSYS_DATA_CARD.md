# Data card: Steam review benchmark (Recommendation Intelligence)

This dataset is **separate from the demand-intelligence corpus**. It contains no YouTube, Reddit or
Kingdom Hearts discussion, and nothing on the community-signal tabs is derived from it.

## Source and provenance

| | |
| --- | --- |
| Files | `steam_reviews.json.gz` (1.3 GB, 7.79M lines) and `steam_games.json.gz` (32,135 apps) |
| Publisher | McAuley Lab, UC San Diego: `https://mcauleylab.ucsd.edu/public_datasets/data/steam/` |
| Papers | Kang & McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018; Wan & McAuley, *Item Recommendation on Monotonic Behavior Chains*, RecSys 2018; Pathak, Gupta & McAuley, *Generating and Personalizing Bundle Recommendations on Steam*, SIGIR 2017 |
| Collection | Public Steam community reviews and store pages, crawled around January 2018 |
| Licence | **None stated.** Checked 2026-12-08: the dataset page (`cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data`) gives no licence or terms, only "Please cite the appropriate reference" (Kang & McAuley, ICDM 2018). Its published counts (7,793,069 reviews, 15,474 items) match this pipeline's parse. Without a licence, redistribution and commercial use are not granted. **This repository does not redistribute raw or row-level data.** It commits only aggregate metrics and item-level (game title) summaries, for non-commercial research and portfolio use, with citation. A commercial deployment would need its own data. |
| Local path | `data/private/recsys/raw/` (git-ignored). Downloading needs network access to `mcauleylab.ucsd.edu`. |

## Temporal-leakage audit (`reports/recsys/study/leakage_audit.json`)

* **Playtime (`hours`).** The field's semantics are undocumented. Steam pages show both "hrs on
  record" (a running total, which would include post-review play) and "hrs at review time". Within
  a game, review age and hours have a rank correlation of only 0.03. A crawl-time total would make
  older reviews carry noticeably more hours, so this is weak evidence against heavy leakage, but it
  is not proof. The study therefore evaluates ALS with no playtime (`binary`) and with
  date-decayed confidence (`decay`), which uses only the review date.
* **Metadata.** 8.9% of games have their first review *before* the listed release date (early
  access or re-dated store pages). Release date is therefore not used to define the main
  candidate set, which consists of games with at least one review before the cutoff. The content
  model uses genres, specs, developer and publisher. Tags, sentiment, price and early-access flags
  are excluded because they can change after release.
* **Availability and histories.** At all five study cutoffs: history ends the day before the
  cutoff, targets start on it, no target pair already appears in history, and history contains no
  duplicate pairs.
* **User eligibility.** Evaluated users need history plus at least one target, so the metrics
  describe returning users. This conditioning applies to every model equally.

## What an interaction means

One row is **one public review** of a game by an account, with a date, the reviewer's playtime in
hours at review time, and a flag for free (compensated) copies. A review is a weak proxy for
engagement. It is **not** a purchase, not a full play history, and not a rating: every review in
this extract is flagged `recommended=True`, so there is no negative feedback. Reviewing is a
self-selected behaviour, done more often by engaged and vocal players. It is also prompted by
launches, sales and controversies, which inflates new and popular titles.

## Identity handling and privacy

* About 59% of reviews carry a Steam64 `user_id`; the rest carry only a display name. Display names
  are not unique. The pipeline keys on `id:<steam64>` when it is present and `name:<display name>`
  otherwise. **Display-name keys that review the same game twice are treated as several people
  sharing a name and dropped**: 2.62M rows. An account seen under both keys is split, not merged.
* Keys are replaced at ingestion by a salted SHA-256 pseudonym (`RECSYS_SALT`, default
  `kh4-recsys-v1`). Review text is never loaded. This is pseudonymisation of already-public data,
  not anonymisation.
* Committed outputs hold aggregates and game titles only. The dashboard's personalised examples
  use **synthetic profiles** built from popular games, never a benchmark user's history.

## Cleaning (counts from `reports/recsys/results.json -> preparation`)

| Step | Rows |
| --- | ---: |
| Raw lines | 7,793,069 |
| Unparseable | 4 |
| Ambiguous display-name identities dropped | 2,617,858 |
| Duplicate (user, game) pairs dropped (earliest kept) | 343,701 |
| **Interactions used** | **4,831,506** |

Keeping the *earliest* review of a duplicate pair prevents a later duplicate from reappearing as a
"new" relevant item in a test window.

## Shape (see `reports/recsys/eda.json`)

2.50M accounts, 15,207 games, 2010-10 to 2018-01-05 (density 1.3e-4). The median account has one
review, and 99% have 12 or fewer. Popularity is heavily concentrated: see the EDA section of
`docs/RECOMMENDER_CASE_STUDY.md` for figures.

## Metadata

`steam_games.json.gz` covers essentially every reviewed game (title, genres, user tags, specs,
developer, publisher, release date, price). Two caveats:

* **Tags are user-generated and were scraped in 2018.** They can encode information from after an
  evaluation cutoff. The primary content model uses publisher-supplied fields only (genres, specs,
  developer, publisher). Tags enter only a labelled sensitivity run.
* No game descriptions are included, so description embeddings were **not** evaluated. Franchise
  links are not provided, and none were inferred.

## Known biases relevant to gaming transfer

* Review behaviour over-represents engaged PC players on one storefront. Console, mobile and
  lapsed players are absent.
* 2014–2017 Steam saw rapid catalogue growth, including early access and free-to-play games, so
  the item distribution shifts over time.
* Results describe **which games an account later reviews**, not what a publisher's players buy.
