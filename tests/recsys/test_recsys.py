"""Unit, leakage and integration tests for src.recsys (synthetic data only)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.recsys import metrics as M
from src.recsys.data import (
    Encoded,
    clean_interactions,
    log_hours,
    parse_review_line,
    pseudonymise,
    temporal_split,
)
from src.recsys.evaluation import build_eval_set, cold_item_eval, evaluate
from src.recsys.models import (
    Blend,
    ContentBased,
    ImplicitALS,
    ItemKNN,
    Popularity,
    RecencyPopularity,
    TrainContext,
)

FIXTURE = Path("tests/fixtures/recsys")


def _frame(rows):
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "hours"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["identity_source"] = "steam_id"
    return df


# ---------------------------------------------------------------- parsing / privacy
def test_parse_prefers_steam_id_and_reads_fields():
    line = ("{u'username': u'Some Name', u'user_id': u'7656', u'product_id': u'42', "
            "u'hours': 3.5, u'recommended': True, u'date': u'2017-01-02', "
            "u'compensation': u'Product received for free'}")
    rec = parse_review_line(line)
    assert rec["user_raw"] == "id:7656" and rec["item_id"] == "42"
    assert rec["hours"] == 3.5 and rec["compensated"] and rec["date"] == "2017-01-02"


def test_parse_handles_double_quoted_names_and_missing_fields():
    line = "{u'username': u\"O'Brien\", u'product_id': u'7', u'date': u'2016-05-05'}"
    rec = parse_review_line(line)
    assert rec["user_raw"] == "name:O'Brien" and np.isnan(rec["hours"])
    assert parse_review_line("{u'username': u'x'}") is None


def test_pseudonym_is_stable_and_does_not_contain_name():
    a, b = pseudonymise("name:alice", "s"), pseudonymise("name:alice", "s")
    assert a == b and "alice" not in a and pseudonymise("name:alice", "t") != a


def test_clean_drops_ambiguous_display_names_and_keeps_earliest_duplicate():
    df = _frame([("u1", "a", "2017-01-02", 1), ("u1", "a", "2017-01-01", 2),
                 ("n1", "b", "2017-01-01", 1), ("n1", "b", "2017-02-01", 1),
                 ("n1", "c", "2017-02-01", 1)])
    df.loc[df.user_id == "n1", "identity_source"] = "display_name"
    out, stats = clean_interactions(df)
    assert "n1" not in set(out.user_id)            # same name reviewing a game twice
    kept = out[(out.user_id == "u1") & (out.item_id == "a")]
    assert len(kept) == 1 and kept.timestamp.iloc[0] == pd.Timestamp("2017-01-01")
    assert stats["duplicate_user_item"] == 1 and stats["ambiguous_display_name_rows"] == 3


# ---------------------------------------------------------------- leakage
def test_temporal_split_has_no_future_history_and_excludes_seen_pairs():
    df = _frame([("u1", "a", "2017-01-01", 1), ("u1", "b", "2017-03-01", 1),
                 ("u2", "a", "2017-03-02", 1), ("u1", "a", "2017-03-05", 1)])
    s = temporal_split(df, "2017-02-01", "2017-04-01")
    assert s.history.timestamp.max() < pd.Timestamp("2017-02-01")
    assert s.targets.timestamp.min() >= pd.Timestamp("2017-02-01")
    assert not ((s.targets.user_id == "u1") & (s.targets.item_id == "a")).any()


def test_encoding_built_from_history_only():
    df = _frame([("u1", "a", "2017-01-01", 1), ("u2", "new_item", "2017-03-01", 1)])
    s = temporal_split(df, "2017-02-01", "2017-04-01")
    enc = Encoded.from_history(s.history)
    assert "new_item" not in enc.item_index and "u2" not in enc.user_index
    assert enc.items(["new_item"])[0] == -1


def test_confidence_median_imputation_uses_given_partition_only():
    w = log_hours(pd.Series([1.0, np.nan, 3.0]))
    assert np.isclose(w[1], np.log1p(2.0) + 1e-6, atol=1e-6)
    assert (log_hours(pd.Series([0.0])) > 0).all()   # zero-hour reviews stay explicit


@pytest.fixture(scope="module")
def fixture_frames():
    from src.recsys.data import load_game_metadata, load_reviews
    df, _ = load_reviews(FIXTURE / "reviews.json.gz", "test-salt")
    df, _ = clean_interactions(df)
    meta = load_game_metadata(FIXTURE / "games.json.gz")
    return df, meta


def test_eval_set_targets_and_candidates_respect_cutoff(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    hist_pairs = set(zip(es.split.history.user_id, es.split.history.item_id))
    for u, rel in zip(es.user_idx, es.relevant):
        uid = es.enc.user_index[u]
        for i in rel:
            assert (uid, es.enc.item_index[i]) not in hist_pairs
    assert set(es.enc.item_index) == set(es.split.history.item_id)


def test_recommendations_exclude_history_and_are_identical_candidate_sets(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    for model in (Popularity(), ItemKNN(20, 5), ContentBased(), ImplicitALS(4, 1.0, 5, 3)):
        model.fit(es.ctx)
        recs = evaluate(model, es)["recs"]
        assert recs.max() < len(es.enc.item_index)
        hist = es.ctx.X[es.user_idx]
        for row, r in zip(range(len(recs)), recs):
            assert not set(hist[row].indices) & set(r)


def test_strict_cold_item_candidates_released_before_cutoff(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    als = ImplicitALS(4, 1.0, 5, 3).fit(es.ctx)
    out = cold_item_eval(es, als, 0, strict=True)
    known = set(es.enc.item_index)
    cold = meta[~meta.item_id.isin(known) & (meta.release_date < es.split.cutoff)]
    assert out["cold_candidates"] == len(cold)


# ---------------------------------------------------------------- metrics
def test_ranking_metrics_hand_computed():
    recs = np.array([[3, 1, 2], [0, 4, 5]])
    rel = [np.array([1]), np.array([7, 8])]
    m = M.per_user_metrics(recs, rel, ks=(3,))
    assert np.isclose(m["ndcg@3"][0], 1 / np.log2(3))
    assert m["recall@3"].tolist() == [1.0, 0.0] and m["hit@3"].tolist() == [1.0, 0.0]
    assert np.isclose(m["precision@3"][0], 1 / 3) and m["mrr"].tolist() == [0.5, 0.0]


def test_ndcg_ideal_is_one_and_requires_relevant():
    m = M.per_user_metrics(np.array([[5, 6]]), [np.array([5, 6])], ks=(2,))
    assert np.isclose(m["ndcg@2"][0], 1.0)
    with pytest.raises(ValueError):
        M.per_user_metrics(np.array([[1]]), [np.array([], dtype=int)], ks=(1,))


def test_metrics_reject_repeated_items():
    # Counted twice, one correct item would give Recall@2 = 2.0 and NDCG@2 = 1.63.
    with pytest.raises(ValueError, match="recommendation list"):
        M.per_user_metrics(np.array([[7, 7]]), [np.array([7])], ks=(2,))
    with pytest.raises(ValueError, match="relevance array"):
        M.per_user_metrics(np.array([[7, 8]]), [np.array([7, 7])], ks=(2,))
    m = M.per_user_metrics(np.array([[7, 8]]), [np.array([7])], ks=(2,))
    assert m["recall@2"][0] == 1.0 and np.isclose(m["ndcg@2"][0], 1.0)


def test_coverage_gini_and_paired_bootstrap():
    assert M.catalogue_coverage(np.array([[0, 1], [1, 2]]), 10) == 0.3
    assert M.gini(np.ones(5)) == 0 and M.gini(np.array([0, 0, 0, 10])) > 0.7
    a, b = np.ones(200), np.zeros(200)
    res = M.paired_bootstrap(a, b, 100, 0)
    assert res["diff"] == 1 and res["excludes_zero"]
    same = M.paired_bootstrap(b, b, 100, 0)
    assert not same["excludes_zero"]


# ---------------------------------------------------------------- models
def _ctx(seed=0):
    rng = np.random.default_rng(seed)
    X = sparse.random(300, 40, density=0.08, format="csr", random_state=seed, dtype=np.float32)
    X.data[:] = 1
    C = X.copy()
    C.data = (rng.random(X.nnz) + 1e-6).astype(np.float32)
    D = X.copy()
    D.data = rng.integers(1, 400, X.nnz).astype(np.float32)
    return TrainContext(X=X, confidence=C, days_before_cutoff=D, seed=seed)


def test_als_cg_matches_exact_solver_objective():
    ctx = _ctx()
    exact = ImplicitALS(8, 0.5, 5, 10, cg_steps=None).fit(ctx)
    cg = ImplicitALS(8, 0.5, 5, 10, cg_steps=3).fit(ctx)
    s1 = exact.score(ctx.X[:50], ctx.confidence[:50])
    s2 = cg.score(ctx.X[:50], ctx.confidence[:50])
    assert np.corrcoef(s1.ravel(), s2.ravel())[0, 1] > 0.95


def test_als_is_deterministic_given_seed():
    a = ImplicitALS(6, 1.0, 5, 4).fit(_ctx()).item_factors
    b = ImplicitALS(6, 1.0, 5, 4).fit(_ctx()).item_factors
    assert np.array_equal(a, b)


def test_als_exact_fold_in_solves_normal_equations():
    ctx = _ctx()
    m = ImplicitALS(5, 0.3, 4, 3).fit(ctx)
    row, crow = ctx.X[7], ctx.confidence[7]
    u = m.user_factors_for(row, crow)[0]
    Y, items = m.item_factors, row.indices
    c = 1 + 4 * crow.data
    A = Y.T @ Y + Y[items].T @ np.diag(c - 1) @ Y[items] + 0.3 * np.eye(5)
    assert np.allclose(A @ u, Y[items].T @ c, atol=1e-3)


def test_recency_popularity_prefers_recent_items():
    X = sparse.csr_matrix(np.array([[1, 1], [1, 0], [0, 1]], dtype=np.float32))
    D = sparse.csr_matrix(np.array([[400, 1], [400, 0], [0, 2]], dtype=np.float32))
    ctx = TrainContext(X=X, confidence=X, days_before_cutoff=D)
    assert Popularity().fit(ctx).pop.tolist() == [2.0, 2.0]
    rp = RecencyPopularity(30).fit(ctx)
    assert rp.pop[1] > rp.pop[0]


def test_item_knn_is_symmetric_before_pruning_and_blend_shapes():
    ctx = _ctx()
    knn = ItemKNN(k=1000, shrink=0).fit(ctx)
    assert np.allclose(knn.sim.toarray(), knn.sim.toarray().T, atol=1e-6)
    pop = Popularity().fit(ctx)
    s = Blend(knn, pop, 0.5).score(ctx.X[:3])
    assert s.shape == (3, 40) and np.isfinite(s).all()


# ---------------------------------------------------------------- integration
def test_experiment_runs_end_to_end_on_synthetic_fixture(tmp_path):
    import yaml

    from src.recsys.experiment import main

    cfg = yaml.safe_load(Path("configs/recsys/ci_fixture.yaml").read_text())
    cfg["data"]["processed_dir"] = str(tmp_path / "proc")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    cfg["output"]["artifact_dir"] = str(tmp_path / "art")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["--config", str(p)])
    res = json.loads((tmp_path / "reports" / "results.json").read_text())
    assert res["test"]["strongest_baseline"] in {"popularity", "recency_popularity",
                                                 "item_knn", "content"}
    table = pd.read_csv(tmp_path / "reports" / "test_results.csv")
    assert {"als", "item_knn", "hybrid_als_content"} <= set(table.model)
    assert (table["ndcg@10_ci_low"] <= table["ndcg@10"]).all()
    assert (tmp_path / "art" / "als_item_factors.npz").exists()
    # A second run with the same config reproduces the numbers exactly.
    shutil.rmtree(tmp_path / "reports")
    main(["--config", str(p)])
    again = pd.read_csv(tmp_path / "reports" / "test_results.csv")
    cols = [c for c in table.columns if "seconds" not in c and "_ms_" not in c]
    pd.testing.assert_frame_equal(table[cols], again[cols])


def test_dashboard_reads_fixture_reports_and_labels_models(tmp_path):
    import yaml

    from src.recsys import dashboard
    from src.recsys.experiment import main

    assert not dashboard.artefacts_available(tmp_path)
    cfg = yaml.safe_load(Path("configs/recsys/ci_fixture.yaml").read_text())
    cfg["data"]["processed_dir"] = str(tmp_path / "proc")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    cfg["output"]["artifact_dir"] = str(tmp_path / "art")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["--config", str(p)])
    a = dashboard.load(tmp_path / "reports")
    comp = dashboard.comparison_frame(a["table"])
    assert comp["ndcg@10"].is_monotonic_decreasing
    assert "Implicit ALS" in set(comp["model"])
    demo = a["demo"]
    assert all(k.startswith("Synthetic profile") for k in demo["synthetic_profiles"])


def test_every_primary_metric_gives_a_ranked_comparison():
    from src.recsys import dashboard

    table = pd.read_csv("reports/recsys/test_results.csv")
    for metric in dashboard.PRIMARY_METRICS:
        comp = dashboard.comparison_frame(table, metric)
        assert comp.columns.is_unique, metric
        assert comp[metric].is_monotonic_decreasing, metric


# ---------------------------------------------------------------- Pass 3.1
def test_als_confidence_modes_use_expected_weights():
    ctx = _ctx()
    for mode in ("hours", "binary", "decay", "decay_hours"):
        m = ImplicitALS(4, 1.0, 5, 2, confidence=mode, half_life_days=100)
        W = m.weights(ctx.confidence, ctx.days_before_cutoff)
        assert W.nnz == ctx.X.nnz
        if mode == "binary":
            assert np.all(W.data == 1)
        if mode == "decay":
            expected = 0.5 ** (ctx.days_before_cutoff.data / 100)
            assert np.allclose(W.data, expected, atol=1e-6)
    with pytest.raises(ValueError):
        ImplicitALS(confidence="nope")


def test_decay_confidence_never_reads_playtime():
    ctx = _ctx()
    m = ImplicitALS(4, 1.0, 5, 2, confidence="decay")
    W1 = m.weights(ctx.confidence, ctx.days_before_cutoff)
    scrambled = ctx.confidence.copy()
    scrambled.data = np.random.default_rng(1).random(scrambled.nnz).astype(np.float32) + 1e-6
    W2 = m.weights(scrambled, ctx.days_before_cutoff)
    assert np.array_equal(W1.data, W2.data)


def test_als_score_users_matches_fold_in_for_hours_mode():
    ctx = _ctx()
    m = ImplicitALS(5, 0.3, 4, 3).fit(ctx)
    u = np.arange(10)
    assert np.allclose(m.score_users(ctx, u), m.score(ctx.X[u], ctx.confidence[u]), atol=1e-4)


def test_simplex_grid_and_buckets():
    from src.recsys.adaptive import bucket_of, simplex_grid

    g = simplex_grid(3, 0.1)
    assert len(g) == 66 and all(abs(sum(w) - 1) < 1e-9 for w in g)
    assert list(bucket_of(np.array([1, 2, 4, 5, 19, 20, 300]))) == [
        "1", "2-4", "2-4", "5-19", "5-19", "20+", "20+"]


def test_adaptive_blend_applies_bucket_weights():
    from src.recsys.adaptive import WeightedBlend

    ctx = _ctx()
    a, b = Popularity().fit(ctx), ItemKNN(50, 0).fit(ctx)
    per_bucket = {"1": (1.0, 0.0), "2-4": (0.0, 1.0), "5-19": (0.0, 1.0), "20+": (0.0, 1.0)}
    blend = WeightedBlend([a, b], (0.5, 0.5), "adaptive", per_bucket)
    n = np.diff(ctx.X.indptr)
    u = np.where(n == 1)[0][:3]
    if len(u):
        from src.recsys.models import zscore
        assert np.allclose(blend.score_users(ctx, u), zscore(a.score(ctx.X[u])), atol=1e-5)


def test_popularity_penalty_lowers_popular_items():
    from src.recsys.adaptive import PopularityPenalty

    ctx = _ctx()
    pop = Popularity().fit(ctx)
    u = np.arange(5)
    base = PopularityPenalty(pop, pop.pop, 0.0).score_users(ctx, u)
    pen = PopularityPenalty(pop, pop.pop, 2.0).score_users(ctx, u)
    top = int(np.argmax(pop.pop))
    assert np.all(pen[:, top] < base[:, top])


def test_identity_policies():
    df = _frame([("a", "x", "2017-01-01", 1), ("n", "x", "2017-01-01", 1),
                 ("n", "x", "2017-02-01", 1), ("n", "y", "2017-02-01", 1)])
    df.loc[df.user_id == "n", "identity_source"] = "display_name"
    keep, _ = clean_interactions(df, "keep_all_names")
    sid, _ = clean_interactions(df, "steam_id_only")
    drop, _ = clean_interactions(df, "drop_ambiguous_names")
    assert set(keep.user_id) == {"a", "n"} and len(keep) == 3
    assert set(sid.user_id) == {"a"} and set(drop.user_id) == {"a"}
    with pytest.raises(ValueError):
        clean_interactions(df, "bogus")


def test_leakage_audit_on_fixture(fixture_frames):
    from src.recsys.audit import audit

    df, meta = fixture_frames
    res = audit(df, meta, [pd.Timestamp("2017-04-01")])
    row = res["per_cutoff"][0]
    assert row["history_target_pair_overlap"] == 0 and row["duplicate_pairs_in_history"] == 0
    assert row["history_max_date"] < "2017-04-01" <= row["targets_min_date"]


def test_study_runs_on_synthetic_fixture(tmp_path):
    import yaml

    from src.recsys.study import main as study_main

    cfg = yaml.safe_load(Path("configs/recsys/study_ci.yaml").read_text())
    cfg["data"]["processed_dir"] = str(tmp_path / "proc")
    cfg["output"]["study_dir"] = str(tmp_path / "study")
    cfg["output"]["report_dir"] = str(tmp_path / "rep")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    study_main(["--config", str(p), "--skip-identity"])
    t = pd.read_csv(tmp_path / "study" / "rolling_test_results.csv")
    assert {"adaptive_blend", "fixed_blend_50_50", "learned_blend", "adaptive_diverse"} <= set(t.model)
    assert t.window.nunique() == 2
    from src.recsys import dashboard

    study = dashboard.load_study(tmp_path / "study")
    piv = dashboard.rolling_pivot(study["rolling_test_results"])
    assert piv.shape[0] == 2 and "Adaptive blend (weights by history length)" in piv.columns
    assert dashboard.load_study(tmp_path / "missing") is None
    sel = json.loads((tmp_path / "study" / "summary.json").read_text())["selections"]
    for s in sel.values():
        assert s["strongest_baseline"] in {"popularity", "recency_popularity", "item_knn", "content"}
        assert abs(sum(s["blend_weights"]["global"]) - 1) < 1e-9


def test_output_safety_checker_flags_user_level_data(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("chk", "scripts/check_recsys_outputs.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    (tmp_path / "ok.json").write_text(json.dumps({"identity_source_share": {"steam_id": 0.6},
                                                  "ndcg@10": 1.2e-05}))
    assert chk.check(tmp_path) == []
    (tmp_path / "bad.json").write_text(json.dumps({"user_id": "0135cd459bb7032f"}))
    (tmp_path / "bad2.csv").write_text("x\n76561198000000000\n")
    problems = " ".join(chk.check(tmp_path))
    assert "user field" in problems and "pseudonym" in problems and "Steam64" in problems
    assert chk.check(Path("reports/recsys")) == []


def test_mrr_ignores_items_beyond_largest_cutoff():
    scores = M.per_user_metrics(np.array([[2, 3, 4]]), [np.array([4])], ks=(1, 2))
    assert scores["mrr"].tolist() == [0.0]


def test_short_list_uses_all_relevant_items_for_ideal_ranking():
    scores = M.per_user_metrics(np.array([[5]]), [np.array([5, 6])], ks=(1, 3))
    assert scores["ndcg@1"][0] == 1
    assert scores["ndcg@3"][0] == pytest.approx(1 / (1 + 1 / np.log2(3)))


def test_empty_recommendations_score_zero():
    scores = M.per_user_metrics(np.empty((1, 0), dtype=int), [np.array([5])], ks=(3,))
    for values in scores.values():
        assert values.tolist() == [0.0]


def test_study_reports_each_comparison_once_whichever_baseline_is_strongest():
    from src.recsys.study import FIXED_PAIRS, PAIRED_METRICS, _paired_rows

    rng = np.random.default_rng(0)
    names = sorted({name for pair in FIXED_PAIRS for name in pair} | {"recency_popularity"})
    results = {name: {"per_user": {metric: rng.random(30) for metric in PAIRED_METRICS}}
               for name in names}
    cfg = {"evaluation": {"bootstrap": 10}, "seed": 0}
    for strongest in ("item_knn", "recency_popularity"):
        rows = pd.DataFrame(_paired_rows(results, strongest, cfg))
        assert not rows.duplicated(["model", "reference", "metric"]).any(), strongest
        for model, reference in FIXED_PAIRS:
            pair = rows[(rows["model"] == model) & (rows["reference"] == reference)]
            assert len(pair) == len(PAIRED_METRICS), (strongest, model, reference)


def test_committed_study_counts_each_window_once():
    study = Path("reports/recsys/study")
    paired = pd.read_csv(study / "rolling_paired.csv")
    assert not paired.duplicated(["window", "model", "reference", "metric"]).any()
    ndcg = paired[paired["metric"] == "ndcg@10"].groupby(["model", "reference"])
    summary = json.loads((study / "summary.json").read_text())["rolling_summary"]
    assert set(summary) == {f"{model} vs {reference}" for model, reference in ndcg.groups}
    for (model, reference), rows in ndcg:
        entry = summary[f"{model} vs {reference}"]
        assert entry["windows"] == rows["window"].nunique()
        assert entry["mean_rel_diff"] == pytest.approx(rows["rel_diff"].mean())
        assert entry["windows_ci_above_zero"] == (rows["ci_low"] > 0).sum()
