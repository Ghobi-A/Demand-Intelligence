"""Streamlit "Recommendation Intelligence" tab. Reads committed aggregates in reports/recsys/.

Kept separate from the demand-intelligence tabs: nothing here uses YouTube/Reddit discussion,
and nothing on the other tabs uses these user-item interactions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports/recsys"
MODEL_LABELS = {
    "popularity": "Global popularity",
    "recency_popularity": "Recency-weighted popularity",
    "item_knn": "Item-item CF",
    "content": "Content-based (metadata)",
    "als": "Implicit ALS",
    "hybrid_als_content": "Hybrid: ALS + content",
    "blend_als_recency": "Blend: ALS + recency popularity",
    "fixed_blend_50_50": "Fixed 50/50 blend (ALS + recency)",
    "learned_blend": "Learned blend (validation weights)",
    "adaptive_blend": "Adaptive blend (weights by history length)",
    "adaptive_diverse": "Adaptive + popularity penalty",
}
STUDY_DIR = REPORT_DIR / "study"


def load_study(study_dir: Path = STUDY_DIR) -> dict | None:
    """Pass 3.1 rolling-window study outputs, or None if the study has not been run."""
    needed = ["rolling_test_results.csv", "rolling_paired.csv", "summary.json"]
    if not all((study_dir / f).exists() for f in needed):
        return None
    out = {"summary": json.loads((study_dir / "summary.json").read_text())}
    for f in ("rolling_test_results", "rolling_paired", "rolling_segments",
              "rolling_diversity_curve", "identity_sensitivity"):
        p = study_dir / f"{f}.csv"
        out[f] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    p = study_dir / "leakage_audit.json"
    out["audit"] = json.loads(p.read_text()) if p.exists() else {}
    return out


def rolling_pivot(table: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    """Window x model matrix of a metric, models in a fixed reading order."""
    order = [m for m in MODEL_LABELS if m in set(table["model"])]
    piv = table.pivot_table(index="window", columns="model", values=metric)[order]
    return piv.rename(columns=MODEL_LABELS)


def render_study_headline(st, study: dict) -> None:
    """Show the adaptive blend's comparisons using the committed paired rows."""
    table = study["rolling_paired"]
    adaptive = table[(table["metric"] == "ndcg@10") & (table["model"] == "adaptive_blend")]
    fixed = adaptive[adaptive["reference"] == "fixed_blend_50_50"]
    baseline = adaptive[adaptive["reference"].isin(["recency_popularity", "item_knn",
                                                   "popularity", "content"])]
    if fixed.empty or baseline.empty:
        return
    st.subheader("Recommendation benchmark")
    columns = st.columns(2)
    for column, label, comparisons in (
        (columns[0], "Adaptive vs fixed blend", fixed),
        (columns[1], "Adaptive vs validation-selected baseline", baseline),
    ):
        gains = comparisons["rel_diff"]
        column.metric(label, f"{gains.min():+.0%} to {gains.max():+.0%}")
        column.caption(f"Positive paired intervals in {(comparisons['ci_low'] > 0).sum()} "
                       f"of {comparisons['window'].nunique()} quarters.")
    st.caption(
        "Offline NDCG@10 on public Steam reviews. Q4 2017 was reused during development. "
        "Intervals are unadjusted for multiple comparisons."
    )


def render_study(st, study: dict) -> None:
    st.subheader("Rolling-quarter results")
    st.caption("Benchmark result · five quarterly test windows. Every selection (hyperparameters, "
               "blend weights, popularity penalty, strongest baseline) used the preceding "
               "validation quarter only.")
    t = study["rolling_test_results"]
    metric = st.selectbox("Metric", ["ndcg@10", "recall@20", "hit@10", "mrr", "coverage@20",
                                     "tail_share@20", "intra_list_diversity@20"],
                          key="study_metric")
    piv = rolling_pivot(t, metric)
    st.dataframe(piv.style.format("{:.4f}"), width="stretch")

    p = study["rolling_paired"]
    nd = p[p["metric"] == "ndcg@10"].copy()
    st.subheader("Paired differences by window (NDCG@10, 95% user bootstrap)")
    ref = st.selectbox("Comparison", sorted({f"{a} vs {b}" for a, b in zip(nd.model, nd.reference)}),
                       index=0, key="study_cmp")
    a, b = ref.split(" vs ")
    view = nd[(nd.model == a) & (nd.reference == b)][["window", "diff", "ci_low", "ci_high",
                                                       "rel_diff", "excludes_zero"]]
    st.dataframe(view, width="stretch")
    summ = study["summary"].get("rolling_summary", {}).get(ref)
    if summ:
        st.caption(f"Across {summ['windows']} windows: mean relative difference "
                   f"{summ['mean_rel_diff']:+.1%} (range {summ['min_rel_diff']:+.1%} to "
                   f"{summ['max_rel_diff']:+.1%}); CI above zero in "
                   f"{summ['windows_ci_above_zero']}, below zero in "
                   f"{summ['windows_ci_below_zero']}.")

    seg = study["rolling_segments"]
    if not seg.empty:
        st.subheader("Segment-level NDCG@20 with 95% intervals")
        w = st.selectbox("Window", sorted(seg.window.unique()), index=len(seg.window.unique()) - 1,
                         key="study_seg_w")
        s = seg[seg.window == w]
        st.dataframe(s[["segment_type", "segment", "model", "users", "ndcg@20", "ci_low",
                        "ci_high"]], width="stretch")
        st.caption("Rows named `a - b` are paired differences on the same users.")

    curve = study["rolling_diversity_curve"]
    if not curve.empty:
        st.subheader("Accuracy versus diversity: popularity-penalty curve (test)")
        st.scatter_chart(curve, x="tail_share@20", y="ndcg@10", color="window")
        st.dataframe(curve, width="stretch")
        st.caption("The penalty was chosen on validation as the largest value costing at most 2% "
                   "NDCG@10 (`chosen_on_validation`). The rest of the curve is descriptive.")

    ident = study["identity_sensitivity"]
    if not ident.empty:
        st.subheader("Sensitivity to the identity filter (primary window)")
        st.dataframe(ident.pivot_table(index="model", columns="policy", values="ndcg@10")
                     .rename(index=MODEL_LABELS), width="stretch")
        st.caption("`drop_ambiguous_names` is the main analysis; `keep_all_names` restores the "
                   "dropped display-name rows; `steam_id_only` keeps verified Steam64 accounts. "
                   "Evaluated users differ between policies, so these rows are not paired.")


def artefacts_available(report_dir: Path = REPORT_DIR) -> bool:
    return all((report_dir / f).exists() for f in ("results.json", "test_results.csv"))


def load(report_dir: Path = REPORT_DIR) -> dict:
    out = {
        "results": json.loads((report_dir / "results.json").read_text()),
        "table": pd.read_csv(report_dir / "test_results.csv"),
        "paired": pd.read_csv(report_dir / "paired_vs_strongest_baseline.csv"),
        "segments": pd.read_csv(report_dir / "segment_results.csv"),
    }
    for name in ("demo.json", "eda.json"):
        p = report_dir / name
        out[name.split(".")[0]] = json.loads(p.read_text()) if p.exists() else {}
    return out


PRIMARY_METRICS = ["ndcg@10", "ndcg@5", "ndcg@20", "recall@20", "hit@10", "mrr", "precision@10"]


def comparison_frame(table: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    """Model comparison with 95% user-bootstrap intervals, best first."""
    cols = ["model", metric, f"{metric}_ci_low", f"{metric}_ci_high", "recall@20", "hit@10",
            "mrr", "coverage@20", "avg_pop_percentile@20", "intra_list_diversity@20",
            "fit_seconds", "inference_ms_per_user"]
    # The chosen metric can also be one of the standing columns, so keep each column once.
    df = table[[c for c in dict.fromkeys(cols) if c in table.columns]].copy()
    df["model"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df.sort_values(metric, ascending=False).reset_index(drop=True)


def render(st, report_dir: Path = REPORT_DIR) -> None:
    st.header("Recommendation Intelligence")
    st.caption("Offline ranking of later public Steam reviews from McAuley Lab.")
    if not artefacts_available(report_dir):
        st.info("No recommender results found. Run "
                "`python -m src.recsys.experiment --config configs/recsys/steam.yaml`.")
        return
    study = load_study(report_dir / "study")
    if study:
        render_study_headline(st, study)
        with st.expander("Rolling-quarter evidence", expanded=True):
            render_study(st, study)
    with st.expander("Original single-quarter benchmark and examples"):
        render_original_benchmark(st, load(report_dir))


def render_original_benchmark(st, a: dict) -> None:
    res, table = a["results"], a["table"]
    diag = res["test"]["diagnostics"]
    strongest = res["test"]["strongest_baseline"]
    st.caption(
        f"Labels: **Benchmark result** = measured offline on real public data · "
        f"**Item-level aggregate** = derived from many users, no individual shown · "
        f"**Synthetic profile** = invented history, for illustration only. Test window "
        f"{diag['cutoff']} → {diag['end']}, {diag['evaluated_users']:,} sampled warm users, "
        f"full-catalogue ranking over {diag['candidate_items']:,} games."
    )

    st.subheader("Model comparison · Benchmark result")
    metric = st.selectbox("Primary metric", PRIMARY_METRICS, key="rec_metric")
    comp = comparison_frame(table, metric)
    st.dataframe(comp, width="stretch")
    st.caption(f"Intervals: 95% percentile bootstrap over users. Strongest baseline "
               f"(chosen on validation, not test): **{MODEL_LABELS.get(strongest, strongest)}**.")

    paired = a["paired"]
    if not paired.empty:
        st.subheader("Difference from the strongest baseline · Benchmark result")
        view = paired[paired["metric"] == "ndcg@10"].copy()
        view["model"] = view["model"].map(MODEL_LABELS).fillna(view["model"])
        st.dataframe(view[["model", "diff", "ci_low", "ci_high", "rel_diff", "excludes_zero"]],
                     width="stretch")
        st.caption("Paired user-level bootstrap on identical users. `excludes_zero` means the "
                   "95% interval does not contain 0 for this one test window; it is not a "
                   "claim about other periods or about commercial outcomes.")

    st.subheader("Accuracy versus catalogue coverage and diversity · Benchmark result")
    tradeoff = table.assign(model=table["model"].map(MODEL_LABELS).fillna(table["model"]))
    st.scatter_chart(tradeoff, x="coverage@20", y="ndcg@10", color="model")
    st.dataframe(tradeoff[["model", "ndcg@10", "coverage@20", "exposure_gini@20",
                           "head_share@20", "avg_pop_percentile@20",
                           "intra_list_diversity@20"]], width="stretch")

    seg = a["segments"]
    if not seg.empty:
        st.subheader("Performance by segment · Benchmark result")
        kind = st.radio("Segment", ["user_history", "item_popularity"], horizontal=True,
                        key="rec_seg")
        s = seg[seg["segment_type"] == kind]
        pivot = s.pivot_table(index="segment", columns="model", values="ndcg@20")
        st.dataframe(pivot.rename(columns=MODEL_LABELS), width="stretch")
        st.caption("User segments count history reviews before the cutoff. Item segments "
                   "restrict relevance to short-head (items covering 80% of history reviews) or "
                   "long-tail targets, keeping the recommendation list unchanged.")

    st.subheader("Cold start · Benchmark result")
    cu = res["test"].get("cold_users", {})
    if cu:
        st.markdown(
            f"- **New players** (no history before the cutoff, {cu['users']:,} sampled): only "
            f"non-personalised ranking is possible. NDCG@10: popularity "
            f"{cu['popularity']['ndcg@10']:.4f}, recency-weighted "
            f"{cu['recency_popularity']['ndcg@10']:.4f}.")
    ci = res["test"].get("cold_items", {})
    for key, label in (("strict", "Strict: unreviewed games released before the cutoff"),
                       ("announced_catalogue", "Assumes upcoming releases are known at cutoff")):
        block = ci.get(key, {})
        if block.get("models"):
            st.markdown(f"**New games: {label}.** {block['cold_candidates']:,} candidates, "
                        f"{block['users']:,} users.")
            st.dataframe(pd.DataFrame(block["models"]).T[["ndcg@10", "recall@20"]],
                         width="stretch")

    demo = a.get("demo", {})
    if demo.get("similar_games"):
        st.subheader("Similar-game discovery · Item-level aggregate")
        titles = [g["title"] for g in demo["similar_games"]]
        pick = st.selectbox("Game", titles, key="rec_game")
        g = next(x for x in demo["similar_games"] if x["title"] == pick)
        cols = st.columns(3)
        for col, key in zip(cols, ("als", "item_knn", "content")):
            col.markdown(f"**{MODEL_LABELS[key]}**")
            col.dataframe(pd.DataFrame(g[key]), width="stretch")
        st.caption("ALS and item-item neighbours come from co-review patterns; content "
                   "neighbours from genres, specs, developer and publisher.")

    if demo.get("synthetic_profiles"):
        st.subheader("Personalised recommendations · Synthetic profile")
        prof = st.selectbox("Profile", list(demo["synthetic_profiles"]), key="rec_prof")
        p = demo["synthetic_profiles"][prof]
        st.markdown("Invented history: " + ", ".join(p["history"]))
        model = st.selectbox("Model", list(p["recommendations"]),
                             format_func=lambda m: MODEL_LABELS.get(m, m), key="rec_model")
        st.dataframe(pd.DataFrame(p["recommendations"][model]), width="stretch")
        st.caption("`because_you_played` is the history game closest in ALS factor space: a "
                   "post-hoc explanation, not the model's causal reason.")

    st.caption("Offline ranking measures agreement with later public reviews.")
