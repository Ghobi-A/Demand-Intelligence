# Beyond Search Volume: Evaluating the Incremental Predictive Value of Community Behavioural Signals in Gaming Demand Intelligence

**Research brief.** [Behavioural Signals and Personalisation in Gaming](docs/Behavioural-Signals-and-Personalisation-in-Gaming.pdf) (one-page PDF covering both studies).

> **At a glance.** Independent research on questions a games publisher faces: *which titles should each player see next*, and *what does community discussion reveal about demand that sentiment and search volume miss?*
>
> **Companion project.** KH4 Demand Intel covers sentiment and behavioural intent in Kingdom Hearts IV community discussion. This repository includes the game recommendation benchmark on public Steam reviews. [KH4 Demand Intel](https://github.com/Ghobi-A/kh4-demand-intel)
>
> * **Recommendation benchmark (public Steam reviews, five rolling quarters).** A blend of ALS, recency-weighted popularity and item-kNN, with weights learned on validation, beat a fixed 50/50 blend in all five test quarters (+7% to +24% NDCG@10) and the validation-selected single baseline in all five (+27% to +55%). Single-model ALS was not consistently better than recency popularity. [Section 6](#6-recommendation-intelligence-a-baseline-to-als-benchmark-on-public-steam-data)
> * **Behavioural intent vs sentiment (200 labelled comments).** 73% of VADER-positive comments were general discussion, while 41% of VADER-negative comments carried an actionable signal. A development sample, not population estimates. [Section 1](#1-sentiment-versus-behavioural-intent)
> * **Search-interest forecasting (H1, plan committed before data).** Behavioural-intent features did not improve walk-forward Google Trends forecasts, and neither did comment volume. A power check committed beforehand shows the comment table is too sparse to detect even a large effect, so the fix is collection, not modelling. [Section 3](#3-incremental-information-beyond-attention)
> * **Evaluation robustness.** Regrouping one near-duplicate pair of discussions reversed the NLP model ranking; neither model has an established advantage.
>
> The benchmark and community results are offline. This independent project reports no revenue or retention outcomes. The Steam dataset’s publisher requests citation and lists no explicit licence. The repository shares aggregate findings for research and portfolio use ([data card](docs/RECSYS_DATA_CARD.md)).

**In the NLP evaluation, model rankings are unstable at this sample size.** On a development sample of 200 labelled Kingdom Hearts IV comments, the word-and-character SVM had higher average precision than regex rules for ranking actionable comments on the original discussion-group splits. Regrouping a single near-duplicate pair of discussions (23 → 22 splitting units) before splitting flipped that ordering. [Original evaluation](reports/ml/evaluation_report.md) · [Linked-group evaluation](reports/ml/leakage_sensitivity/report.md)

| Stage 1 average precision | Original discussion groups | Near-duplicate-linked groups |
| --- | ---: | ---: |
| Word-and-character SVM | 0.653 | 0.598 |
| Regex rules | 0.616 | 0.634 |

On the linked splits, the paired SVM-minus-rules 95% interval was −0.157 to +0.088. With 200 labels, evaluation design choices move results as much as model choice does. Linking changed both the separation of repeated wording and the composition of the folds, so the change cannot be attributed entirely to leakage. The interval spans zero, leaving neither model with an established advantage. [Paired differences](reports/ml/leakage_sensitivity/paired_differences.csv) · [Research review](docs/RESEARCH_REVIEW.md)

**Research question.** Does the meaning of community discussion add predictive value beyond search interest, social attention and known events? Could those signals also improve first-party forecasts or help rank titles with little interaction history? This independent project has evaluated how to identify actionable discussion. A pre-specified test of H1 on public search data did not support it but had too little power to rule it out. H2 and H3 remain untested.

## 1. Sentiment versus behavioural intent

Sentiment measures tone. Behavioural intent captures signals such as expressed purchase intent, interest from a newcomer, or frustration with a barrier. In the annotated sample, 98 of 134 VADER-positive comments (73%) were general discussion, while 17 of 41 VADER-negative comments (41%) carried an actionable signal under the taxonomy. This distinction matters when deciding what to review with a limited budget. [Aggregate sentiment and intent counts](reports/data_quality/labelled_data_report.json) · [Annotation guide](docs/ANNOTATION_GUIDE.md)

The development sample contains 200 comments across 23 discussions, with one annotator and 197 of 200 rows from YouTube. Sampling was stratified on rule predictions, and two intent classes have no labels. The results describe this selected sample. The underlying records are private. [Dataset audit](reports/data_quality/dataset_audit.md) · [Data card](docs/DATA_CARD.md)

## 2. Evaluation robustness and correlated observations

Holding out videos and threads accounts for dependence within a discussion. Near-duplicate wording can also appear across discussions. The linked evaluation found one such pair and combined its two discussions, reducing 23 discussion groups to 22 splitting units before assigning folds. The two protocols show why a model comparison depends on the unit of evaluation as well as the metric. The existing cross-validation remains development evidence. [Linked-group summary](reports/ml/leakage_sensitivity/summary.json) · [Research review](docs/RESEARCH_REVIEW.md)

The same issue matters for recommenders. Repeated interactions with a title and related observations within a player session can make randomly split records look more independent than they are. A cold-start evaluation needs later prediction windows, a cohort of new or sparse titles defined at each cutoff, and features built from information available then. Future interactions, popularity totals and later community posts must stay outside earlier feature snapshots. Earlier interactions can remain available when the production task legitimately has that history. [Applied case study](docs/APPLIED_DECISION_SCIENCE.md)

## 3. Incremental information beyond attention

Schaer, Kourentzes and Fildes (2022) studied forecasting competitors’ new video-game sales using pre-release Google Trends search traffic, the forecaster’s historical sales data and product characteristics. They report higher predictive accuracy when adding search traffic to their historical sales and product features. That finding establishes a reason to include search interest in the baseline for the proposed experiment. [“Predictive competitive intelligence with prerelease online search traffic,” *Production and Operations Management*, 31(10), 3823–3839](https://doi.org/10.1111/poms.13790) · [Original article record and abstract](https://eprints.lancs.ac.uk/id/eprint/178567/)

**H1 · Tested: not supported, underpowered.** Lagged community behavioural-intent features improve forecasts of future search interest beyond historical search interest, known events and conventional social-attention features such as views and comment volume.

The [analysis plan](docs/H1_TRENDS_PLAN.md) was committed before the weekly Google Trends series for "Kingdom Hearts 4" was fetched. The test forecast search interest one to four weeks ahead from 206 walk-forward origins (December 2022 to November 2026). Three nested ridge models shared every setting: search history and events, then comment volume, then intent. At one week, adding intent to the volume model gave a relative MAE of 1.021, a mean difference of +0.03 index points (95% block-bootstrap interval −0.02 to +0.07). Comment volume added nothing either. No model anticipated a reveal spike.

The null is not evidence against H1. A synthetic power check, committed with the plan, applied the same test to worlds with a planted intent effect. At the table's median of 3 comments a week it detected a large effect in 1% of worlds; at about 60 comments a week, in 71%. Testing H1 needs continuous comment collection; a better model would not fix this. An exploratory follow-up added a calendar of every scheduled showcase from 2022 to 2026, including editions without KH4 so as to avoid hindsight. It did not improve the forecasts either: the schedule says when a show happens, not whether KH4 is in it. [Calendar analysis](docs/EVENT_CALENDAR_ANALYSIS.md) · [Result memo](docs/H1_TRENDS_RESULT.md) · [Full tables](reports/h1_trends/report.md)

## 4. First-party forecasting and recommendation cold start

Publishers increasingly run first-party customer data platforms that combine game, player and marketing data, and some already use Google Trends as an external aggregate input for marketing analytics. The hypotheses below ask whether community intent adds anything beyond that kind of baseline. This project provides no evidence that it does.

- **H2 · Untested.** Community-intent features improve first-party wishlist or preorder forecasts beyond existing internal and external predictors. The comparison requires permissioned, time-stamped outcome and predictor data unavailable to this project.
- **H3 · Untested.** Aggregate item-level community features improve recommendation ranking for new or sparsely observed titles beyond suitable first-party baselines. The comparison requires permissioned catalogue, exposure and interaction data unavailable to this project.

The [applied case study](docs/APPLIED_DECISION_SCIENCE.md) describes the baseline, feature cutoff and evaluation for each hypothesis. This is independent research with no affiliation with Square Enix or Disney. Its industry context comes from public sources.

## 5. June Direct versus D23 2026: a two-event comparison

This is a descriptive comparison of YouTube comments on five selected trailer videos, two from the June 2026 Nintendo Direct and three from D23 2026. Each window is anchored at its own video's verified publication time. In matched 2-hour, 24-hour, 7-day and 28-day windows, every D23 video was more positive and less often actionable under the regex rules than every June video. Over the first 7 days, actionable rates were 2.9–4.6% across the D23 videos and 7.2–7.7% across the June videos. Mean VADER compound was 0.18–0.25 for D23 and 0.11–0.14 for June. Dropping any single video does not change the direction. Comment-level confidence intervals are reported but understate the uncertainty, because comments cluster within five videos. Most of the actionable gap is June's higher share of `frustrated_demand`. That label comes from a regex rule whose precision on these comments has not been validated. June drew more comments per video, while D23's pooled total is closer because it has an extra video. Comment persistence did not differ consistently between events. In Google Trends, June peaked higher (100 against 62) and D23 held a longer tail, with similar total excess search over 28 days.

These are differences between two events across five chosen videos. They do not generalise to overall KH4 demand. The comparison is limited by different channels, staggered D23 uploads, top-level comments only, rule-derived labels, and survivorship. About 2.6% of June's early snapshot comments were missing at re-fetch, and D23's deletion rate is unknown. The forecasting gate is blocked for substantive use: the weekly table is not volume-representative, the primary target needs an authorised labelled corpus, and coverage since April is five YouTube videos with a six-week gap. No forecast was fitted. [Event-study memo](docs/EVENT_STUDY_MEMO.md) · [Matched-window chart](reports/event_study/matched_windows.png) · [Tables](reports/event_study/)

**December TGA preliminary results.** The first authorised capture yielded 759 top-level comments. The matched 20-minute analysis and its limits are in the [TGA preliminary report](docs/TGA_2026_PRELIMINARY.md).

## 6. Recommendation Intelligence: a baseline-to-ALS benchmark on public Steam data

This section uses a **separate public dataset**: a processed sample of 4.83M dated Steam reviews by 2.5M pseudonymous accounts on 15k games (McAuley Lab, UCSD). A review is a weak engagement proxy. It is not a purchase, and none of this data touches the KH4 discussion corpus. The task is to predict which games an account reviews in the next quarter, using global chronological splits, full-catalogue ranking, history-only preprocessing, validation-only model selection and user-level paired bootstrap intervals.

| Test quarter (Q4 2017, 50k accounts) | NDCG@10 [95% CI] | Recall@20 | Catalogue coverage@20 |
| --- | --- | ---: | ---: |
| Global popularity | 0.0388 [0.0375, 0.0400] | 0.135 | 0.2% |
| **Recency-weighted popularity** (validation-selected baseline) | 0.0511 [0.0497, 0.0524] | 0.159 | 0.2% |
| Item-item CF | 0.0355 [0.0343, 0.0367] | 0.097 | 82.9% |
| Content (genres, specs, developer, publisher) | 0.0099 [0.0092, 0.0106] | 0.023 | 82.0% |
| Implicit ALS (own CG implementation) | 0.0398 [0.0385, 0.0411] | 0.104 | 6.6% |
| Hybrid ALS + content | 0.0401 [0.0388, 0.0414] | 0.106 | 11.1% |
| **Blend ALS + recency popularity** | **0.0560** [0.0547, 0.0574] | 0.177 | 4.9% |

**ALS alone scored 22% below time-decayed popularity.** Only the ALS + recency blend beat the strongest baseline: +9.6% NDCG@10, paired CI +0.0041 to +0.0058, within this one quarter. ALS outperformed recency popularity on NDCG@20 for accounts with 20+ prior reviews. Item-item CF and content had the highest long-tail NDCG@20. For previously released games with no prior reviews, metadata similarity scored about 53× random on NDCG@10. These are offline results on review data and carry no claim about revenue or retention. H3 above (community features for cold-start ranking) remains untested: this benchmark contains no community-discussion features. [Case study and A/B design](docs/RECOMMENDER_CASE_STUDY.md) · [Data card](docs/RECSYS_DATA_CARD.md) · [Results](reports/recsys/)

```bash
pip install -e '.[ml]'
# download steam_reviews.json.gz and steam_games.json.gz from mcauleylab.ucsd.edu/public_datasets/data/steam/
# into data/private/recsys/raw/ (git-ignored), then:
python -m src.recsys.experiment --config configs/recsys/steam.yaml
python -m src.recsys.experiment --config configs/recsys/ci_fixture.yaml   # synthetic fixture, seconds
```

**Pass 3.1 (adaptive blending, five rolling quarters, Q4 2016 – Q4 2017).** A blend of ALS, recency popularity and item-kNN, with weights learned on validation per user-history bucket, beat the fixed 50/50 blend in all five test quarters (+7% to +24% NDCG@10, paired intervals exclude zero) and the validation-selected single baseline by +27% to +55%. It beat a single learned weight set in four quarters but lost by 1.7% in the primary quarter, so per-bucket weighting is not a reliable gain on its own. Date decay alone beat playtime-only confidence by about 25% on primary-quarter validation. The selected ALS combined date decay with playtime and beat recency popularity by 17% on that quarter’s test data. That quarter is the same one Pass 3 reported on, and the Pass 3.1 changes were designed after seeing it, so treat the primary-quarter figures as reused rather than held out. Across the four other quarters, where ALS selected playtime-only confidence from a narrower grid, ALS beat recency popularity in three and lost in Q3 2017 (0.0378 against 0.0481, −21%). The blend results above are the robust finding; single-model ALS is not. A validation-tuned popularity penalty raised coverage from 21–61% to 35–82% with NDCG@10 changes of −1.0% to +1.2%. In the primary quarter the adaptive blend beat the fixed blend and validation-selected baseline under all three identity-filter policies. Many models and windows are compared at 95% without a multiple-comparison correction, so isolated small differences should be read cautiously.

**Data licence.** The McAuley Lab Steam dataset states no licence, only a citation request. This repository commits aggregate metrics and game-level summaries only, never raw or row-level records, and the results are for non-commercial research and portfolio use. The publisher's citation request does not establish redistribution or commercial-use rights. Details and remaining risks: [case study §12](docs/RECOMMENDER_CASE_STUDY.md#12-pass-31-adaptive-blending-temporal-confidence-and-rolling-validation).

### Industry relevance: recommendation and marketing decision science

Square Enix's public write-up of its [Single Gamer View customer data platform](https://cloud.google.com/blog/products/data-analytics/square-enix-builds-a-customer-data-platform-with-google-cloud) (Google Cloud blog, June 2024) describes long-tail catalogue recommendations, behavioural feedback loops and marketing mix modelling as live concerns for a games publisher. This project touches the same questions on public data:

* **Accuracy versus catalogue exposure.** Across five rolling quarters, a validation-tuned popularity penalty raised top-20 catalogue coverage from 21–61% to 35–82%, while NDCG@10 changed by −1.0% to +1.2%. Coverage measures how much of the catalogue is shown, not whether players found those titles relevant or bought them, so this is evidence of broader exposure, not of long-tail engagement or uplift. [Rolling results](reports/recsys/study/rolling_test_results.csv)
* **From offline ranking to incremental impact.** The [proposed A/B design](docs/RECOMMENDER_CASE_STUDY.md#hypothetical-ab-test) sets out how an offline gain would be tested against recommendation-attributed conversion, with guardrails.
* **Demand signals and marketing measurement.** The companion KH4 research studies external demand signals, and this repository includes a marketing mix demonstration on synthetic data.

None of this is an implementation of Single Gamer View or uses Square Enix data, and none of it is a validated commercial outcome.

## Supporting demonstrations

| Demonstration | What the checkout contains |
| --- | --- |
| [Discussion forecasting](docs/FORECASTING.md) | Rolling-origin forecasts and monitoring over weekly aggregates from a private, class-stratified discussion sample. The outputs carry `demo_only` provenance. [Stored forecast report](reports/demo_forecasting/forecast_report.md) |
| [Synthetic marketing mix](docs/MMM_LAB.md) | A Bayesian marketing mix and scenario demonstration using simulated spend and sales with known ground truth. [Stored MMM report](reports/mmm/mmm_report.md) |

The weights in `src/score.py` are subjective exploratory heuristics. The dashboard’s scoring fixture is synthetic and serves software demonstration.

## Technical highlights

The checkout contains the code and aggregate reports. [Claim-to-evidence matrix](docs/CLAIMS.md)

- Real timestamp recovery and weekly temporal aggregation, with provenance metadata (`src/timestamps.py`, `src/temporal.py`). The canonical weekly table covers 22,159 public comments from 2021-09-13 to 2026-12-07.
- Retrospective matched-window event study (2 hours to 28 days) with video-level comparison, survivorship and leave-one-video-out checks (`src/event_study.py`).
- Rolling-origin (walk-forward) forecasting with explicit temporal-leakage tests (`src/forecasting/`). The stored run is a demo.
- Bayesian forecasting in PyMC, with bias, interval-calibration and reliability monitoring (CI runs a PyMC smoke test).
- Event features gated on what was knowable at each forecast origin (`src/events.py`).
- Synthetic Bayesian marketing mix model with adstock, saturation, ground-truth recovery checks and posterior scenarios (`src/mmm/`).
- Implicit ALS (conjugate-gradient, confidence-weighted), item-item CF, content and hybrid recommenders with leakage-controlled chronological evaluation and paired user bootstrap (`src/recsys/`).
- Streamlit dashboard and an optional thin FastAPI service, both reading generated aggregates.
- Modular Python with a cross-version CI matrix.
- Supervised behavioural-intent NLP with group-aware cross-validation and calibrated actionable probabilities (`src/ml/`). The code is here, but retraining or re-evaluating **requires the private labelled corpus**. The stored reports are aggregates.

## Architecture

```mermaid
flowchart LR
    classDef observed fill:#dbeafe,stroke:#1d4ed8,color:#0b1d4d
    classDef proxy fill:#dcfce7,stroke:#15803d,color:#0b3d1d
    classDef model fill:#fef3c7,stroke:#b45309,color:#4a2a00
    classDef synthetic fill:#e5e7eb,stroke:#4b5563,color:#1f2937,stroke-dasharray: 5 3

    SRC["YouTube / Reddit public comments<br/>+ fetch manifest (private raw)"]:::observed
    PIPE["Preprocess, VADER sentiment,<br/>regex intent rules"]:::observed
    WEEK["Weekly aggregates<br/>(committed)"]:::proxy
    ES["Matched-window event study<br/>+ Google Trends (committed aggregates)"]:::proxy
    NLP["Supervised intent NLP<br/>(private labelled corpus)"]:::model
    FC["Rolling-origin and Bayesian<br/>forecasting, monitoring"]:::model
    MMM["Synthetic MMM and scenarios"]:::synthetic
    UI["Streamlit dashboard, FastAPI"]:::model

    SRC --> PIPE --> WEEK --> FC --> UI
    PIPE --> ES --> UI
    PIPE --> NLP --> UI
    MMM --> UI
```

Blue nodes are observed public data, green nodes are derived aggregates, amber nodes are model outputs and grey nodes are synthetic. The full diagram is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Dashboard

The overview leads with the rolling recommender benchmark and community evidence. The panel guide identifies the source and evidence type for each view. Demand, activation and risk scores use exploratory heuristics.

## Run locally

```bash
python -m pip install -e '.[ml,app]'
streamlit run app.py
```

The [hosted dashboard](https://kh4-demand-intel.streamlit.app/) may run an earlier revision. The local dashboard displays the retained aggregate reports and labels its authored synthetic fixtures. Live Inference discloses its rule fallback when a compatible local model and authorised corpus are both unavailable. The [architecture diagram](docs/ARCHITECTURE.md) explains the components. The [release review notes](docs/RELEASE_REVIEW.md) cover private inputs, software checks, the API, and historical repository exposure.
