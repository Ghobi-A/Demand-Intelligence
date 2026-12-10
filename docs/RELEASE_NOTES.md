# Demand Intelligence v1.0 release notes

Draft for review.

## Recommendation benchmark

- Reports results from five rolling test quarters of public Steam reviews. The adaptive ALS, recency-popularity and item-kNN blend improved NDCG@10 by 7–24% over a fixed blend and 27–55% over the validation-selected single baseline.
- Q4 2017 informed the study design before it was reused for evaluation. Standalone ALS performance varies across quarters. The benchmark measures offline agreement with subsequent reviews.
- The dashboard leads with the rolling comparisons and links the scope of each finding to the underlying report. Single-quarter metrics and illustrative recommendations are available in the detail panel.

## Community demand signals

- The labelled development sample shows that sentiment and behavioural intent capture different information. Linking a near-duplicate discussion pair reversed the SVM and rules ranking.
- The June Direct and D23 comparison describes selected uploads and worldwide search interest. The matched windows use upload times and report collection and moderation limits.
- Discussion forecasting and synthetic marketing mix outputs remain demonstrations. The incremental value of community features for forecasting or recommending titles remains untested.

## Reproducibility and privacy

- [The evidence matrix](CLAIMS.md) links README values to committed aggregates. Recommender results were reconciled from the committed reports.
- CI checks tracked files for common community and account identifiers and verifies the README values against the report data.
- The Steam dataset page requests citation and does not state an explicit licence. This release contains aggregate results and illustrative fixtures. See the [data card](RECSYS_DATA_CARD.md) for scope and provenance.
