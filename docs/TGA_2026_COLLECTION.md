# Kingdom Hearts IV at The Game Awards 2026

The event ID is `tga_2026_december`. The Game Awards took place on 10 December in Los Angeles. The three monitored YouTube uploads went public on 11 December UTC. The [collection manifest](../data/reference/tga_2026_december.json) records the upload IDs, time anchors, observations, missing data and exact targets for each upload.

## Scope and clock

The primary series is the official English KINGDOM HEARTS upload. Keep the Japanese Square Enix upload and The Game Awards broadcast excerpt as separate series. Use each upload's own publication time to derive elapsed time. Use the English publication clock for the Reddit study and retain each thread's creation time. Keep the trailer discussion threads, event-wide megathread and pre-event EIDR discussion identifiable by role. The named Reddit threads are selected discussions and may overlap in audience.

Capture the first attainable snapshot, then target +1, +3, +6, +12, +24, +48, +72 and +168 hours. The manifest lists UTC times, which are also London local time in December. Store actual API timestamps and measure deviations from the targets. Leave a missed engagement observation missing. A later comment fetch can recover the creation times of surviving comments, with no recovery of earlier engagement state or missing comments.

## Collection and privacy

Run `python -m src.collect_tga_2026 --snapshot earliest --include-reddit` for the initial collection. For a scheduled upload use `python -m src.collect_tga_2026 --snapshot 1h --video-id VIDEO_ID`, with the actual offset and ID from the manifest. Add `--include-reddit` on the primary English run. The collector expects `YOUTUBE_API_KEY` and, when Reddit is requested, an approved read-scope `REDDIT_ACCESS_TOKEN` with `REDDIT_USER_AGENT`. Inject these through the runner's secret store. The proposed schedule is pending a durable runner and secret configuration.

YouTube uses the existing top-level `commentThreads.list` collector, with default time ordering, pagination and a 20,000-row cap per video per run. A reached cap indicates possible truncation. Companion `videos.list` snapshots preserve the published metadata and available counters. The video-level comment total and the number of fetched top-level rows have different definitions. UI counts are recorded with their own observation timestamps, and displayed view counts are rounded. Hidden metrics, disabled comments, API errors and missing timestamps are recorded as distinct states.

Reddit uses an approved OAuth listing sorted by freshness, with a requested upper bound of 500 items and no expansion of `more` placeholders. The response is a partial listing. Keep its scores and comment totals as observed platform signals, subject to fuzzing, moderation and changes over time. The repository's historical PullPush path is an archive with different coverage and a score-ranked comment sample. It is unsuitable as a substitute for a live OAuth snapshot.

Raw per-run input and manifests go under ignored `data/private/raw/tga_2026_december/`, with private file permissions. Keep access restricted and honour platform retention and deletion requirements. Share only source IDs for public videos and discussions, acquisition metadata and aggregate counts. Never publish account identifiers, comment IDs or permalinks, verbatim comment bodies or credentials.

## First API run

The first run started at 02:11:59 UTC on 11 December and finished at 02:12:49 UTC. API publication timestamps matched the watch-page metadata. It captured 732 top-level comments from KINGDOM HEARTS and 27 from The Game Awards. All 759 rows had API creation timestamps, and IDs were unique within each video. The Square Enix Japanese upload had comments disabled and its video statistics omitted likes and comment totals. The public English publisher counters returned more likes than views at this early observation. Preserve the raw values and avoid computing like-rate ratios from this snapshot because the counter timing is unknown. Reddit has thread discovery only. The workspace has no approved OAuth token.

## June and August comparability

The existing June and D23 comparison uses YouTube top-level comments, per-video publication clocks and matched 2-hour, 24-hour, 7-day and 28-day comment-creation windows. The December collector keeps the same YouTube row schema. Deduplicate across December snapshots using private source and comment IDs while retaining first and last observation timestamps. Count creation windows on the same per-video basis, disclose survivorship and completeness, and mark December 28-day coverage as unavailable at the end of the seven-day schedule. A later snapshot can support a retrospective 2-hour surviving-comment slice. It cannot supply a 2-hour engagement snapshot.

June has an early snapshot from roughly 2.5 hours after publication plus a later re-fetch. D23 relies on retrospective survivors and includes staggered uploads. December is prospective, with a separate engagement series and a pre-publication anticipation period. Compare per video and time window before pooling. Channel audiences, source selection, comment availability, deletion, self-selection and ranking limit cross-event inference.

## Anticipation and evaluation

Contemporaneous coverage reports English EIDR registration on 24 November and registry publication on 7 December, and Japanese registration on 4 December and registry publication on 9 December. Press coverage appeared on 10 December. Preserve these dates at day-level precision. Treat registry exposure and press amplification as possible anticipation effects, and do not use the leak period as a clean pre-trailer control. Registration dates alone establish neither public exposure nor causal effects. [Kingdom Hearts Insider](https://www.khinsider.com/news/Disney-Registers-KH4-The-Game-Awards-Trailer-on-Entertainment-Identifier-Registry-19778)

Freeze the existing English regex and sentiment implementation, evaluation code and training configuration at the baseline commit recorded in the collection manifest. Fitted SVM and related artefacts are absent from this checkout. Before any supervised scoring or evaluation, restore the exact pre-event artefacts and record their checksums, thresholds, class mappings and runtime versions. Keep December out of training and threshold selection. Use independent annotation, group by discussion and check near duplicates. Report Japanese-language evaluation separately with native-language annotations and validation. The official Japanese upload had comments disabled at first inspection.

Views, likes, comment volume and sentiment measure forms of attention or expression. Expressed intent labels require validation and provide no observed purchase or wishlist outcomes.

## Reply capture and reconstruction status

The first English publisher snapshot reported 879 video comments and returned 732 top-level rows. The reply counts on those top-level rows summed to 123 across 30 parents. At 02:17 UTC the authorised `comments.list` pass retrieved 141 public replies to those parents and two replies to two Game Awards parents. The pass used each top-level comment ID as `parentId`, followed pagination and preserved reply timestamps. The selected parents had a positive reply count in the first snapshot. Replies to other parents were outside that selection, and the later result cannot reconcile the original total exactly. Keep the original top-level comparison and the later reply observation as separate datasets.

Japanese evaluation is blocked. The verified Japanese publisher upload did not accept comments, and no alternative authorised Japanese sampling source was verified. The supervised reconstruction is blocked on the pre-event corrected annotation audit (`reports/audits/intent_audit_corrected.csv`). When it is available, run the pinned training entry point from the baseline checkout with that audit only. Record the audit hash, code revision, model family, seed, dependency versions and artefact hashes, and label the resulting model a reconstruction. The synthetic portfolio data and December comments are outside the reconstruction training set.
