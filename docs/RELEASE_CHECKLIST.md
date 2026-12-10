# Release checklist

## Candidate verification · 10 December 2026

Verified a fresh clone of candidate `ee69204` in a new Python 3.12.16 virtual environment. The checklist was then updated with these results.

| Check | Result |
| --- | --- |
| `python -m pip install -e '.[ml,app,dev,forecast,api]'` | Passed |
| `ruff check src/ tests/ scripts/ app.py` (Ruff 0.15.22) | Passed |
| `python -m pytest -q -ra` (pytest 9.2.0) | 542 passed, 4 skipped, 243 warnings in 111.41 s |
| PyMC (6.4.0) | All 23 marked smoke tests ran as part of the full suite |
| Skipped tests | Four checks require the authorised empirical audit corpus |
| Privacy and claims | All 109 checks passed. CI explicitly runs both gates. The privacy check covers tracked contents and uses two exact synthetic-value exceptions under `tests/`. |
| Dashboard | The Streamlit smoke test rendered all tabs and checked the report-backed recommender headline on the first two tabs. |

The Python checkout produced dependency deprecation and numerical diagnostics warnings during testing. The test totals describe software verification. Empirical benchmark numbers were reconciled against the committed reports.

## Reconciliation notes

- The rolling benchmark comparator was selected on validation. The strongest single model on a given test quarter can differ from that selection.
- The primary-quarter ALS test gain of 17% uses date-decayed playtime. The 25% figure measures date-only confidence against playtime-only confidence on validation. The primary test quarter was reused during development.
- ALS-based models recorded small positive long-tail scores. Item-item CF and content led that segment.
- The README now reports 2.6% missing at re-fetch after pooling the two June snapshots, and the diversity penalty's NDCG@10 range rounds to −1.0% to +1.2%.
- All numeric evidence checks pass at the precision displayed in the README.

## Release approvals

- [ ] Merge PR #1 into main after owner approval.
- [ ] Tag v1.0 after owner approval.
- [ ] Deploy or change repository visibility only with separate owner approval.
