"""Pass 3.1 validation study: rolling windows, ALS confidence and regularisation search, adaptive
blending, diversity re-ranking and identity-filter sensitivity.

    python -m src.recsys.study --config configs/recsys/study.yaml
    python -m src.recsys.study --config configs/recsys/study_ci.yaml     # synthetic fixture

Each window: validation = [T - 3 months, T) with history before T - 3 months; test = [T, T +
3 months) with history before T. Every selection (hyperparameters, strongest baseline, blend
weights, popularity penalty) uses the validation window; the test window is evaluated once.
Results are written per window and the run resumes from completed windows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .adaptive import (BUCKETS, PopularityPenalty, WeightedBlend, bucket_of, choose_penalty,
                       learn_blend_weights)
from .data import clean_interactions, load_reviews
from .evaluation import beyond_accuracy, build_eval_set, evaluate
from .experiment import (BASELINES, DEFAULT_SALT, PAIRED_METRICS, _json_default, load_config,
                         prepare)
from .models import Blend, ContentBased, ImplicitALS, ItemKNN, Popularity, RecencyPopularity

SEGMENT_COLUMNS = ["segment_type", "segment", "model", "users", "ndcg@20", "ci_low", "ci_high"]
FIXED_PAIRS = [("adaptive_blend", "fixed_blend_50_50"), ("adaptive_blend", "learned_blend"),
               ("learned_blend", "fixed_blend_50_50"), ("adaptive_diverse", "adaptive_blend"),
               ("als", "item_knn")]


def _als(p: dict, a: dict) -> ImplicitALS:
    return ImplicitALS(p["factors"], p["reg"], p["alpha"], a["iterations"],
                       a["min_user_interactions"], a["cg_steps"],
                       confidence=p["confidence"], half_life_days=p.get("half_life_days", 180.0))


def _score(model, es):
    r = evaluate(model, es)
    return float(r["per_user"]["ndcg@10"].mean()), r


def _als_grid(spec: dict) -> list[dict]:
    grid = []
    for conf in spec["confidence"]:
        mode, hl = (conf.split(":") + [None])[:2]
        for reg in spec["reg"]:
            for alpha in spec["alpha"]:
                for f in spec["factors"]:
                    p = {"confidence": mode, "reg": reg, "alpha": alpha, "factors": f}
                    if hl:
                        p["half_life_days"] = float(hl)
                    grid.append(p)
    return grid


def _tuning_row(family: str, params: dict, score: float) -> dict:
    return {"family": family, "params": json.dumps(params), "val_ndcg@10": score}


def _select_baselines(es, search: dict) -> tuple[dict, list[dict]]:
    """Best parameters per baseline family. Ties keep the first candidate in the config."""
    candidates = {
        "popularity": [(Popularity, {})],
        "recency_popularity": [(RecencyPopularity, {"half_life_days": hl})
                               for hl in search["recency_popularity"]["half_life_days"]],
        "item_knn": [(ItemKNN, {"k": k, "shrink": sh}) for k, sh in search["item_knn"]["k_shrink"]],
        "content": [(ContentBased, {})],
    }
    selected, rows = {}, []
    for family, options in candidates.items():
        scored = []
        for model_class, params in options:
            score, _ = _score(model_class(**params).fit(es.ctx), es)
            rows.append(_tuning_row(family, params, score))
            scored.append({"params": params, "score": score})
        selected[family] = max(scored, key=lambda x: x["score"])
    return selected, rows


def _select_als(es, spec: dict, als_cfg: dict, log) -> tuple[dict, ImplicitALS, list[dict]]:
    """Stage 1 grid, then optional stage-2 refinements around the stage-1 winner."""
    best, best_model, rows = {"params": None, "score": -1}, None, []

    def trial(params, stage):
        nonlocal best, best_model
        t0 = time.perf_counter()
        model = _als(params, als_cfg).fit(es.ctx)
        score, _ = _score(model, es)
        extra = {"fit_seconds": round(time.perf_counter() - t0, 1)} if stage == 1 else {}
        rows.append(_tuning_row("als", {**params, "stage": stage, **extra}, score))
        log(f"  val ALS {'refine ' if stage == 2 else ''}{params} ndcg@10={score:.4f}")
        if score > best["score"]:
            best, best_model = {"params": params, "score": score}, model

    stage1 = _als_grid(spec)
    for params in stage1:
        trial(params, 1)
    for change in spec.get("refine", []):
        params = {**best["params"], **change}
        if params not in stage1:
            trial(params, 2)
    return best, best_model, rows


def select_on_validation(cfg, df, meta, T, als_spec, log) -> dict:
    """Choose every hyperparameter, blend weight and penalty using the validation window only."""
    vstart = (T - pd.DateOffset(months=3)).normalize()
    es = build_eval_set(df, vstart, T, meta, cfg["evaluation"]["val_users"], cfg["seed"],
                        tuple(cfg["content_fields"]))
    baselines, rows = _select_baselines(es, cfg["search"])
    best_als, als, als_rows = _select_als(es, als_spec, cfg["search"]["als"], log)
    reg = als_spec["reg"]
    sel = {"val_diag": es.diag, **baselines, "als": best_als,
           "als_at_reg_boundary": best_als["params"]["reg"] in (min(reg), max(reg))}

    rp = RecencyPopularity(**sel["recency_popularity"]["params"]).fit(es.ctx)
    knn = ItemKNN(**sel["item_knn"]["params"]).fit(es.ctx)
    score, _ = _score(Blend(als, rp, 0.5, "fixed_blend"), es)
    sel["fixed_blend_50_50"] = {"params": {"weight": 0.5}, "score": score}

    weights = learn_blend_weights([als, rp, knn], es, cfg["adaptive"]["step"],
                                  cfg["adaptive"]["min_bucket_users"])
    sel["blend_weights"] = weights
    adaptive = WeightedBlend([als, rp, knn], weights["global"], "adaptive_blend",
                             weights["per_bucket"])
    sel["penalty"] = choose_penalty(adaptive, es, cfg["diversity"]["lambdas"],
                                    cfg["diversity"]["tolerance"])
    sel["strongest_baseline"] = max(BASELINES, key=lambda b: sel[b]["score"])
    sel["tuning_rows"] = [*rows, *als_rows,
                          _tuning_row("fixed_blend_50_50", {"weight": 0.5}, score)]
    return sel


def _fit_test_models(es, sel: dict, als_cfg: dict) -> tuple[dict, dict]:
    """Refit the selected models on all history before the test window."""
    fit_s = {}

    def fit(model):
        t0 = time.perf_counter()
        model.fit(es.ctx)
        fit_s[model.name] = time.perf_counter() - t0
        return model

    pop = fit(Popularity())
    rp = fit(RecencyPopularity(**sel["recency_popularity"]["params"]))
    knn = fit(ItemKNN(**sel["item_knn"]["params"]))
    content = fit(ContentBased())
    als = fit(_als(sel["als"]["params"], als_cfg))
    w, components = sel["blend_weights"], [als, rp, knn]
    adaptive = WeightedBlend(components, w["global"], "adaptive_blend", w["per_bucket"])
    models = {
        "popularity": pop, "recency_popularity": rp, "item_knn": knn, "content": content,
        "als": als,
        "fixed_blend_50_50": Blend(als, rp, 0.5, "fixed_blend_50_50"),
        "learned_blend": WeightedBlend(components, w["global"], "learned_blend"),
        "adaptive_blend": adaptive,
        "adaptive_diverse": PopularityPenalty(adaptive, es.item_pop,
                                              sel["penalty"]["chosen_lambda"], "adaptive_diverse"),
    }
    return models, fit_s


def _test_row(name: str, result: dict, es, cfg: dict, fit_seconds: float) -> dict:
    """Accuracy with bootstrap intervals, catalogue measures and timing for one model."""
    row = {"model": name}
    for metric, vals in result["per_user"].items():
        lo, hi = M.bootstrap_ci(vals, cfg["evaluation"]["bootstrap"], cfg["seed"])
        row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = float(vals.mean()), lo, hi
    row.update(beyond_accuracy(result["recs"], es))
    row["tail_share@20"] = 1 - row["head_share@20"]
    row["inference_ms_per_user"] = 1000 * result["sec_per_user"]
    row["fit_seconds"] = fit_seconds
    return row


def _paired_rows(results: dict, strongest: str, cfg: dict) -> list[dict]:
    """Paired user-level differences: each model against the strongest baseline, plus blends."""
    pairs = [(name, strongest) for name in results if name != strongest] + FIXED_PAIRS
    pairs = list(dict.fromkeys(pairs))  # item_knn as the strongest baseline repeats a fixed pair
    return [{"model": model, "reference": ref, "metric": metric,
             **M.paired_bootstrap(results[model]["per_user"][metric],
                                  results[ref]["per_user"][metric],
                                  cfg["evaluation"]["bootstrap"], cfg["seed"])}
            for model, ref in pairs for metric in PAIRED_METRICS]


def _segments(es) -> list[tuple]:
    """(type, label, user mask, relevance restricted to the segment or None)."""
    labels = bucket_of(es.n_hist)
    segments = [("user_history", label, labels == label, None) for _, _, label in BUCKETS]
    for label, items in (("head items", es.head_mask), ("long-tail items", ~es.head_mask)):
        rel = [r[items[r]] for r in es.relevant]
        users = np.array([len(r) > 0 for r in rel])
        segments.append(("item_popularity", label, users, [r for r in rel if len(r)]))
    return segments


def _segment_rows(results: dict, es, strongest: str, cfg: dict) -> list[dict]:
    """NDCG@20 per segment with bootstrap intervals, and paired differences within it."""
    n_boot, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    rows = []
    for kind, label, users, rel in _segments(es):
        if users.sum() < 20:
            continue
        base = {"segment_type": kind, "segment": label, "users": int(users.sum())}
        vals = {}
        for name, r in results.items():
            v = (r["per_user"]["ndcg@20"][users] if rel is None
                 else M.per_user_metrics(r["recs"][users], rel, (20,))["ndcg@20"])
            vals[name] = v
            lo, hi = M.bootstrap_ci(v, n_boot, seed)
            rows.append({**base, "model": name, "ndcg@20": float(v.mean()),
                         "ci_low": lo, "ci_high": hi})
        for name, ref in (("adaptive_blend", strongest), ("adaptive_blend", "fixed_blend_50_50"),
                          ("als", strongest)):
            d = M.paired_bootstrap(vals[name], vals[ref], n_boot, seed)
            rows.append({**base, "model": f"{name} - {ref}", "ndcg@20": d["diff"],
                         "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    return rows


def _diversity_curve(adaptive, es, lambdas, chosen: float) -> list[dict]:
    """Descriptive accuracy/diversity curve on test (the penalty was selected on validation)."""
    curve = []
    for lam in lambdas:
        r = evaluate(PopularityPenalty(adaptive, es.item_pop, lam), es)
        ba = beyond_accuracy(r["recs"], es)
        curve.append({"lambda": lam, "ndcg@10": float(r["per_user"]["ndcg@10"].mean()),
                      "coverage@20": ba["coverage@20"], "tail_share@20": 1 - ba["head_share@20"],
                      "intra_list_diversity@20": ba.get("intra_list_diversity@20"),
                      "chosen_on_validation": lam == chosen})
    return curve


def evaluate_test(cfg, df, meta, T, sel, log) -> dict:
    """Evaluate the selected models once on the three months after ``T``."""
    ev = cfg["evaluation"]
    end = (T + pd.DateOffset(months=3)).normalize()
    es = build_eval_set(df, T, end, meta, ev["test_users"], cfg["seed"],
                        tuple(cfg["content_fields"]))
    models, fit_s = _fit_test_models(es, sel, cfg["search"]["als"])
    results, table = {}, []
    for name, model in models.items():
        results[name] = evaluate(model, es, tuple(ev["ks"]))
        # Blends add no fitting of their own, so they report the ALS fit time.
        row = _test_row(name, results[name], es, cfg, fit_s.get(name, fit_s["als"]))
        table.append(row)
        log(f"  test {name}: ndcg@10={row['ndcg@10']:.4f} cov={row['coverage@20']:.3f}")

    strongest = sel["strongest_baseline"]
    curve = _diversity_curve(models["adaptive_blend"], es, cfg["diversity"]["lambdas"],
                             sel["penalty"]["chosen_lambda"])

    def frame(rows, columns=None):
        out = pd.DataFrame(rows, columns=columns)
        out.insert(0, "window", str(T.date()))
        return out

    return {"diag": es.diag, "table": frame(table),
            "paired": frame(_paired_rows(results, strongest, cfg)),
            "segments": frame(_segment_rows(results, es, strongest, cfg), SEGMENT_COLUMNS),
            "curve": frame(curve)}


def run_window(cfg, df, meta, T, als_spec, out_dir: Path, log) -> dict:
    d = out_dir / str(T.date())
    if (d / "done.json").exists():
        log(f"window {T.date()}: cached")
        return json.loads((d / "selection.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    log(f"window {T.date()}: validation")
    sel = select_on_validation(cfg, df, meta, T, als_spec, log)
    pd.DataFrame(sel.pop("tuning_rows")).to_csv(d / "validation_tuning.csv", index=False)
    (d / "selection.json").write_text(json.dumps(sel, indent=2, default=_json_default))
    log(f"window {T.date()}: test")
    res = evaluate_test(cfg, df, meta, T, sel, log)
    for key in ("table", "paired", "segments", "curve"):
        res[key].to_csv(d / f"{key}.csv", index=False)
    (d / "done.json").write_text(json.dumps({"test_diagnostics": res["diag"]},
                                            default=_json_default))
    return sel


def identity_variants(cfg, policy: str) -> pd.DataFrame:
    p = Path(cfg["data"]["processed_dir"]) / f"interactions_{policy}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    import os
    df, _ = load_reviews(Path(cfg["data"]["reviews"]), os.environ.get("RECSYS_SALT", DEFAULT_SALT))
    df, stats = clean_interactions(df, identity_policy=policy)
    df.to_parquet(p)
    (p.with_suffix(".json")).write_text(json.dumps(stats))
    return df


def summarise(out_dir: Path) -> dict:
    tables, paired, segs, curves = [], [], [], []
    for d in sorted(out_dir.glob("windows/*/done.json")):
        w = d.parent
        tables.append(pd.read_csv(w / "table.csv"))
        paired.append(pd.read_csv(w / "paired.csv"))
        segs.append(pd.read_csv(w / "segments.csv"))
        curves.append(pd.read_csv(w / "curve.csv"))
    if not tables:
        return {}
    t, p = pd.concat(tables), pd.concat(paired)
    s, c = pd.concat(segs), pd.concat(curves)
    t.to_csv(out_dir / "rolling_test_results.csv", index=False)
    p.to_csv(out_dir / "rolling_paired.csv", index=False)
    s.to_csv(out_dir / "rolling_segments.csv", index=False)
    c.to_csv(out_dir / "rolling_diversity_curve.csv", index=False)
    nd = p[p.metric == "ndcg@10"]
    summary = {}
    for (m, ref), g in nd.groupby(["model", "reference"]):
        summary[f"{m} vs {ref}"] = {
            "windows": int(len(g)),
            "mean_rel_diff": float(g["rel_diff"].mean()),
            "min_rel_diff": float(g["rel_diff"].min()), "max_rel_diff": float(g["rel_diff"].max()),
            "windows_ci_above_zero": int((g["ci_low"] > 0).sum()),
            "windows_ci_below_zero": int((g["ci_high"] < 0).sum()),
        }
    return summary


def _primary_als_spec(params: dict) -> dict:
    """A one-point ALS grid that pins the primary window's selected hyperparameters."""
    confidence = params["confidence"]
    if "half_life_days" in params:
        confidence += f":{params['half_life_days']}"
    return {"confidence": [confidence],
            **{key: [params[key]] for key in ("reg", "alpha", "factors")}}


def _run_identity_policy(cfg, df, meta, primary, prim: dict, policy: str, out: Path, log) -> None:
    """Run the primary window under one identity filter, then flatten its output folder."""
    if policy != "drop_ambiguous_names":
        df = identity_variants(cfg, policy)
    pinned = json.loads(json.dumps(cfg))
    knn = prim["item_knn"]["params"]
    pinned["search"]["recency_popularity"]["half_life_days"] = [
        prim["recency_popularity"]["params"]["half_life_days"]]
    pinned["search"]["item_knn"]["k_shrink"] = [[knn["k"], knn["shrink"]]]
    log(f"identity policy {policy}: {len(df):,} interactions")
    run_window(pinned, df, meta, primary, _primary_als_spec(prim["als"]["params"]), out, log)
    src = out / str(primary.date())
    for f in src.iterdir():
        f.rename(out / f.name)
    src.rmdir()


def identity_sensitivity(cfg, df, meta, primary, prim: dict, out: Path, log) -> pd.DataFrame:
    """Identity-filter sensitivity on the primary window with its hyperparameters fixed.

    Blend weights and the penalty are re-learned on each variant's own validation window.
    """
    rows = []
    for policy in cfg["identity_sensitivity"]["policies"]:
        d = out / "identity" / policy
        if not (d / "done.json").exists():
            _run_identity_policy(cfg, df, meta, primary, prim, policy, d, log)
        diag = json.loads((d / "done.json").read_text())["test_diagnostics"]
        for _, r in pd.read_csv(d / "table.csv").iterrows():
            rows.append({"policy": policy, "model": r["model"], "ndcg@10": r["ndcg@10"],
                         "ci_low": r["ndcg@10_ci_low"], "ci_high": r["ndcg@10_ci_high"],
                         "coverage@20": r["coverage@20"],
                         "history_interactions": diag["history_interactions"],
                         "evaluated_users": diag["evaluated_users"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/recsys/study.yaml")
    ap.add_argument("--skip-identity", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["output"]["study_dir"])
    (out / "windows").mkdir(parents=True, exist_ok=True)

    with open(out / "run.log", "a") as logf:
        def log(msg):
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

        df, meta, prov = prepare(cfg)
        primary = pd.Timestamp(cfg["windows"]["primary"])
        selections = {}
        for T in map(pd.Timestamp, cfg["windows"]["test_starts"]):
            spec = cfg["search"]["als"]["primary_grid" if T == primary else "rolling_grid"]
            selections[str(T.date())] = run_window(cfg, df, meta, T, spec, out / "windows", log)
        if not args.skip_identity:
            identity_sensitivity(cfg, df, meta, primary, selections[str(primary.date())], out,
                                 log).to_csv(out / "identity_sensitivity.csv", index=False)

        summary = {"data_type": "public_benchmark_aggregate", "config": cfg,
                   "selections": selections, "rolling_summary": summarise(out),
                   "preparation": prov}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
        log("study complete")


if __name__ == "__main__":
    main()
