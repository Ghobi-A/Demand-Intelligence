# Steam game recommender benchmark

**Which games should a store show each player next?** A blend of three simple models, with weights learned on validation data, beat a fixed 50/50 blend in all five test quarters, by +7% to +24% NDCG@10. Matrix factorisation alone was unreliable: it beat recent popularity in four quarters and lost the fifth.

* **Data:** 4.8 million public Steam reviews. A review is a weak sign of interest, not a purchase.
* **Method:** train on the past, test on the next quarter, and rank the full catalogue for every player.
* **Limit:** these are offline results. Revenue or retention effects would need an A/B test ([proposed design](docs/RECOMMENDER_CASE_STUDY.md#hypothetical-ab-test)).
* **Service:** a [nightly scoring job and API](docs/RECOMMENDER_SERVICE.md) with checks, a fallback for new players and a staleness alert. It has run on synthetic data only, and has no live users.

[Case study](docs/RECOMMENDER_CASE_STUDY.md) · [Results](reports/recsys/) · [Every number and its source](docs/CLAIMS.md) · [One-page brief (PDF)](docs/Behavioural-Signals-and-Personalisation-in-Gaming.pdf)

This repository also holds a separate [study of Kingdom Hearts IV community discussion](docs/COMMUNITY_SIGNALS.md). It shares no data with the recommender.

## Results for one quarter

The data is a processed public sample of 4.83M dated Steam reviews by 2.5M pseudonymous accounts on 15k games (McAuley Lab, UCSD). A review is a weak engagement proxy. It is not a purchase, and none of this data touches the KH4 discussion corpus. The task is to predict which games an account reviews in the next quarter, using global chronological splits, full-catalogue ranking, history-only preprocessing, validation-only model selection and user-level paired bootstrap intervals.

| Test quarter (Q4 2017, 50k accounts) | NDCG@10 [95% CI] | Recall@20 | Catalogue coverage@20 |
| --- | --- | ---: | ---: |
| Global popularity | 0.0388 [0.0375, 0.0400] | 0.135 | 0.2% |
| **Recency-weighted popularity** (validation-selected baseline) | 0.0511 [0.0497, 0.0524] | 0.159 | 0.2% |
| Item-item CF | 0.0355 [0.0343, 0.0367] | 0.097 | 82.9% |
| Content (genres, specs, developer, publisher) | 0.0099 [0.0092, 0.0106] | 0.023 | 82.0% |
| Implicit ALS (own CG implementation) | 0.0398 [0.0385, 0.0411] | 0.104 | 6.6% |
| Hybrid ALS + content | 0.0401 [0.0388, 0.0414] | 0.106 | 11.1% |
| **Blend ALS + recency popularity** | **0.0560** [0.0547, 0.0574] | 0.177 | 4.9% |

**ALS alone scored 22% below time-decayed popularity.** Only the ALS + recency blend beat the strongest baseline: +9.6% NDCG@10, paired CI +0.0041 to +0.0058, within this one quarter. ALS outperformed recency popularity on NDCG@20 for accounts with 20+ prior reviews. Item-item CF and content had the highest long-tail NDCG@20. For previously released games with no prior reviews, metadata similarity scored about 53× random on NDCG@10. These are offline results on review data and carry no claim about revenue or retention. H3 in the [community study](docs/COMMUNITY_SIGNALS.md) (community features for cold-start ranking) remains untested: this benchmark contains no community-discussion features. [Case study and A/B design](docs/RECOMMENDER_CASE_STUDY.md) · [Data card](docs/RECSYS_DATA_CARD.md) · [Results](reports/recsys/)

```bash
pip install -e '.[ml]'
# download steam_reviews.json.gz and steam_games.json.gz from mcauleylab.ucsd.edu/public_datasets/data/steam/
# into data/private/recsys/raw/ (git-ignored), then:
python -m src.recsys.experiment --config configs/recsys/steam.yaml
python -m src.recsys.experiment --config configs/recsys/ci_fixture.yaml   # synthetic fixture, seconds
```

## Results across five quarters

**Pass 3.1 (adaptive blending, five rolling quarters, Q4 2016 – Q4 2017).** A blend of ALS, recency popularity and item-kNN, with weights learned on validation per user-history bucket, beat the fixed 50/50 blend in all five test quarters (+7% to +24% NDCG@10, paired intervals exclude zero) and recency-weighted popularity by +17% to +50%. Against whichever single baseline validation had picked for that quarter, it won by +27% to +55%. That second range flatters the blend: in Q3 2017 validation picked item similarity, but recency popularity turned out stronger on test. It beat a single learned weight set in four quarters but lost by 1.7% in the primary quarter, so per-bucket weighting is not a reliable gain on its own. Date decay alone beat playtime-only confidence by about 25% on primary-quarter validation. The selected ALS combined date decay with playtime and beat recency popularity by 17% on that quarter’s test data. That quarter is the same one Pass 3 reported on, and the Pass 3.1 changes were designed after seeing it, so treat the primary-quarter figures as reused rather than held out. Across the four other quarters, where ALS selected playtime-only confidence from a narrower grid, ALS beat recency popularity in three and lost in Q3 2017 (0.0378 against 0.0481, −21%). The blend results above are the robust finding; single-model ALS is not. A validation-tuned popularity penalty raised coverage from 21–61% to 35–82% with NDCG@10 changes of −1.0% to +1.2%. In the primary quarter the adaptive blend beat the fixed blend and validation-selected baseline under all three identity-filter policies. Many models and windows are compared at 95% without a multiple-comparison correction, so isolated small differences should be read cautiously.

## Try the service

The demo uses synthetic reviews, so it needs no download.

```bash
docker build -t steam-recommender .
docker run --rm -v recs:/data steam-recommender python -m src.recsys.batch_score --config configs/recsys/service_docker_demo.yaml
docker run --rm -p 8000:8000 -v recs:/data steam-recommender
curl localhost:8000/recommendations/new-player?k=5
```

[How the service works](docs/RECOMMENDER_SERVICE.md)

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
