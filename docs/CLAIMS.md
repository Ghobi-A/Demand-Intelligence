# Claim-to-evidence matrix

Reconciled means the README value was recomputed or checked against committed aggregate evidence at its stated precision. Reproduced would require rerunning the empirical analysis from its source records. No recommender result was reproduced for this release. Untested describes hypotheses that the project has yet to evaluate. Repeated headline values are recorded once. Section numbers, model or metric names, bibliographic identifiers and dates used as event names are labels.

| Claim ID | README claim | Value | Committed evidence | Status |
| --- | --- | --- | --- | --- |
| `nlp.rows` | Labelled comments | 200 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.groups` | Original discussion groups | 23 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.youtube` | YouTube comments in the development sample | 197 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.empty` | Intent classes without labels | 2 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.positive.numerator` | Positive comments labelled general discussion | 98 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.positive.denominator` | VADER-positive comments | 134 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.positive.share` | Positive comments labelled general discussion, share | 73% | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.negative.numerator` | Negative comments labelled actionable | 17 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.negative.denominator` | VADER-negative comments | 41 | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.negative.share` | Negative comments labelled actionable, share | 41% | `reports/data_quality/labelled_data_report.json` | Reconciled |
| `nlp.annotators` | Annotators | 1 | `reports/data_quality/dataset_audit.json` | Reconciled |
| `nlp.linked` | Original and linked discussion groups | 23 → 22 | `reports/ml/leakage_sensitivity/summary.json` | Reconciled |
| `nlp.pairs` | Cross-group near-duplicate pairs | 1 | `reports/ml/leakage_sensitivity/summary.json` | Reconciled |
| `nlp.rules.original` | Rules average precision, original groups | 0.616 | `reports/ml/model_comparison/point_estimates.csv` | Reconciled |
| `nlp.char_word_svm.original` | SVM average precision, original groups | 0.653 | `reports/ml/model_comparison/point_estimates.csv` | Reconciled |
| `nlp.rules.linked` | Rules average precision, linked groups | 0.634 | `reports/ml/leakage_sensitivity/point_estimates.csv` | Reconciled |
| `nlp.char_word_svm.linked` | SVM average precision, linked groups | 0.598 | `reports/ml/leakage_sensitivity/point_estimates.csv` | Reconciled |
| `nlp.interval` | Linked paired SVM minus rules, 95% interval | −0.157 to +0.088 | `reports/ml/leakage_sensitivity/paired_differences.csv` | Reconciled |
| `event.total` | Selected trailers | 5 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.count` | Compared events | 2 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.windows` | Matched comment windows | 2-hour, 24-hour, 7-day and 28-day | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.june.count` | June trailers | 2 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.d23.count` | D23 trailers | 3 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.june.actionable` | June seven-day actionable range | 7.2–7.7% | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.d23.actionable` | D23 seven-day actionable range | 2.9–4.6% | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.june.sentiment` | June seven-day mean VADER range | 0.11–0.14 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.d23.sentiment` | D23 seven-day mean VADER range | 0.18–0.25 | `reports/event_study/video_window_metrics.csv` | Reconciled |
| `event.snapshot_missing` | June snapshot comments missing later, pooled | 2.6% | `reports/event_study/survivorship.csv` | Reconciled |
| `event.trends_peaks` | June and D23 search peaks on the same scale | 100 against 62 | `reports/event_study/google_trends_summary.csv` | Reconciled |
| `event.weekly_count` | Canonical weekly table comment total | 22,159 | `data/processed/weekly_demand_signals.csv` | Reconciled |
| `event.weekly_gap` | Empty weekly bins from 27 April through 1 June 2026 | 6 | `data/processed/weekly_demand_signals.csv` | Reconciled |
| `event.weekly_dates` | Earliest and latest source comment dates | 2021-09-13 to 2026-12-07 | `data/processed/weekly_demand_signals.meta.json` | Reconciled |
| `rec.reviews` | Processed Steam reviews | 4.83M | `reports/recsys/eda.json` | Reconciled |
| `rec.accounts` | Processed accounts | 2.5M | `reports/recsys/eda.json` | Reconciled |
| `rec.games` | Processed games | 15k | `reports/recsys/eda.json` | Reconciled |
| `rec.quarter` | Original test quarter | Q4 2017 | `reports/recsys/results.json` | Reconciled |
| `rec.users` | Original test sampled accounts | 50k | `reports/recsys/results.json` | Reconciled |
| `rec.cold_ratio` | Strict cold-item content vs random NDCG@10 | 53× | `reports/recsys/results.json` | Reconciled |
| `rec.ndcg_cutoff` | Primary ranking metric | NDCG@10 | `reports/recsys/results.json` | Reconciled |
| `rec.als_loss` | Original ALS relative loss to recency popularity | 22% | `reports/recsys/paired_vs_strongest_baseline.csv` | Reconciled |
| `rec.blend_gain` | Original blend relative gain to recency popularity | +9.6% | `reports/recsys/paired_vs_strongest_baseline.csv` | Reconciled |
| `rec.blend_ci` | Original blend paired interval vs recency popularity | +0.0041 to +0.0058 | `reports/recsys/paired_vs_strongest_baseline.csv` | Reconciled |
| `rec.history` | History segment in which ALS beat recency popularity on NDCG@20 | 20+ | `reports/recsys/segment_results.csv` | Reconciled |
| `rec.popularity.ndcg@10` | Global popularity, NDCG@10 | 0.0388 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.popularity.ndcg@10_ci_low` | Global popularity, NDCG@10 95% lower bound | 0.0375 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.popularity.ndcg@10_ci_high` | Global popularity, NDCG@10 95% upper bound | 0.0400 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.popularity.recall@20` | Global popularity, Recall@20 | 0.135 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.popularity.coverage@20` | Global popularity, catalogue coverage@20 | 0.2% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.recency_popularity.ndcg@10` | Recency-weighted popularity, NDCG@10 | 0.0511 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.recency_popularity.ndcg@10_ci_low` | Recency-weighted popularity, NDCG@10 95% lower bound | 0.0497 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.recency_popularity.ndcg@10_ci_high` | Recency-weighted popularity, NDCG@10 95% upper bound | 0.0524 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.recency_popularity.recall@20` | Recency-weighted popularity, Recall@20 | 0.159 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.recency_popularity.coverage@20` | Recency-weighted popularity, catalogue coverage@20 | 0.2% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.item_knn.ndcg@10` | Item-item CF, NDCG@10 | 0.0355 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.item_knn.ndcg@10_ci_low` | Item-item CF, NDCG@10 95% lower bound | 0.0343 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.item_knn.ndcg@10_ci_high` | Item-item CF, NDCG@10 95% upper bound | 0.0367 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.item_knn.recall@20` | Item-item CF, Recall@20 | 0.097 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.item_knn.coverage@20` | Item-item CF, catalogue coverage@20 | 82.9% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.content.ndcg@10` | Content, NDCG@10 | 0.0099 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.content.ndcg@10_ci_low` | Content, NDCG@10 95% lower bound | 0.0092 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.content.ndcg@10_ci_high` | Content, NDCG@10 95% upper bound | 0.0106 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.content.recall@20` | Content, Recall@20 | 0.023 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.content.coverage@20` | Content, catalogue coverage@20 | 82.0% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.als.ndcg@10` | Implicit ALS, NDCG@10 | 0.0398 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.als.ndcg@10_ci_low` | Implicit ALS, NDCG@10 95% lower bound | 0.0385 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.als.ndcg@10_ci_high` | Implicit ALS, NDCG@10 95% upper bound | 0.0411 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.als.recall@20` | Implicit ALS, Recall@20 | 0.104 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.als.coverage@20` | Implicit ALS, catalogue coverage@20 | 6.6% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.hybrid_als_content.ndcg@10` | Hybrid, NDCG@10 | 0.0401 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.hybrid_als_content.ndcg@10_ci_low` | Hybrid, NDCG@10 95% lower bound | 0.0388 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.hybrid_als_content.ndcg@10_ci_high` | Hybrid, NDCG@10 95% upper bound | 0.0414 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.hybrid_als_content.recall@20` | Hybrid, Recall@20 | 0.106 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.hybrid_als_content.coverage@20` | Hybrid, catalogue coverage@20 | 11.1% | `reports/recsys/test_results.csv` | Reconciled |
| `rec.blend_als_recency.ndcg@10` | ALS and recency blend, NDCG@10 | 0.0560 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.blend_als_recency.ndcg@10_ci_low` | ALS and recency blend, NDCG@10 95% lower bound | 0.0547 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.blend_als_recency.ndcg@10_ci_high` | ALS and recency blend, NDCG@10 95% upper bound | 0.0574 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.blend_als_recency.recall@20` | ALS and recency blend, Recall@20 | 0.177 | `reports/recsys/test_results.csv` | Reconciled |
| `rec.blend_als_recency.coverage@20` | ALS and recency blend, catalogue coverage@20 | 4.9% | `reports/recsys/test_results.csv` | Reconciled |
| `roll.quarters` | Rolling test quarters | 5 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.dates` | First and last rolling test quarters | Q4 2016 – Q4 2017 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.als_gain` | Selected ALS relative gain over recency popularity, reused primary test quarter | 17% | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.other_quarters` | Rolling quarters outside the primary quarter | 4 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.other_als_wins` | ALS wins over recency popularity outside primary quarter | 3 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.als_loss_quarter` | Quarter where ALS lost to recency popularity | Q3 2017 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.als_loss_score` | ALS in the losing quarter | 0.0378 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.als_loss_reference` | Recency popularity in the losing quarter | 0.0481 | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.als_loss` | ALS relative loss over recency popularity in the losing quarter | −21% | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.coverage_before` | Coverage without the popularity penalty | 21–61% | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.coverage_after` | Coverage with the chosen penalty | 35–82% | `reports/recsys/study/rolling_test_results.csv` | Reconciled |
| `roll.fixed_gain` | Adaptive vs fixed blend relative gain across all quarters | +7% to +24% | `reports/recsys/study/rolling_paired.csv` | Reconciled |
| `roll.baseline_gain` | Adaptive vs validation-selected single baseline across all quarters | +27% to +55% | `reports/recsys/study/rolling_paired.csv` | Reconciled |
| `roll.learned_wins` | Quarters where per-bucket adaptive beat globally learned weights | 4 | `reports/recsys/study/rolling_paired.csv` | Reconciled |
| `roll.learned_loss` | Relative loss on primary quarter to globally learned weights | 1.7% | `reports/recsys/study/rolling_paired.csv` | Reconciled |
| `roll.penalty_ndcg` | Relative NDCG change with chosen popularity penalty | −1.0% to +1.2% | `reports/recsys/study/rolling_paired.csv` | Reconciled |
| `roll.fixed_weights` | Fixed ALS and recency blend weights | 50/50 | `reports/recsys/study/windows/2017-10-01/selection.json` | Reconciled |
| `roll.decay_gain` | Date decay alone vs playtime-only confidence, primary validation | 25% | `reports/recsys/study/windows/2017-10-01/validation_tuning.csv` | Reconciled |
| `roll.policies` | Primary-quarter identity policies where blend beat both baselines | 3 | `reports/recsys/study/identity_sensitivity.csv` | Reconciled |
| `h1.origins` | H1 walk-forward origins at one week | 206 | `reports/h1_trends/summary.json` | Reconciled |
| `h1.relative_mae` | H1 intent vs volume-only relative MAE at one week | 1.021 | `reports/h1_trends/comparisons.csv` | Reconciled |
| `h1.interval` | H1 intent vs volume-only mean difference interval at one week | −0.02 to +0.07 | `reports/h1_trends/comparisons.csv` | Reconciled |
| `h1.sparse_comments` | Median weekly comments in the KH4-like power setting | 3 | `reports/h1_trends/power.csv` | Reconciled |
| `h1.power_sparse` | H1 power for a large effect at the KH4-like volume | 1% | `reports/h1_trends/power.csv` | Reconciled |
| `h1.power_dense` | H1 power for a large effect at about 60 comments a week | 71% | `reports/h1_trends/power.csv` | Reconciled |
| `hyp.H2` | First-party wishlist or preorder forecasting | H2 | `docs/APPLIED_DECISION_SCIENCE.md` | Untested |
| `hyp.H3` | Recommendation cold start with community inputs | H3 | `docs/APPLIED_DECISION_SCIENCE.md` | Untested |
