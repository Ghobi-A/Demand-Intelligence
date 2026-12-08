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
from .experiment import DEFAULT_SALT, _json_default, load_config, prepare
from .models import Blend, ContentBased, ImplicitALS, ItemKNN, Popularity, RecencyPopularity

BASELINES = ["popularity", "recency_popularity", "item_knn", "content"]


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


def select_on_validation(cfg, df, meta, T, als_spec, log) -> dict:
    ev, s, a = cfg["evaluation"], cfg["search"], cfg["search"]["als"]
    vstart = (T - pd.DateOffset(months=3)).normalize()
    es = build_eval_set(df, vstart, T, meta, ev["val_users"], cfg["seed"],
                        tuple(cfg["content_fields"]))
    sel, rows = {"val_diag": es.diag}, []

    def rec(family, params, score):
        rows.append({"family": family, "params": json.dumps(params), "val_ndcg@10": score})

    sc, _ = _score(Popularity().fit(es.ctx), es)
    rec("popularity", {}, sc)
    sel["popularity"] = {"params": {}, "score": sc}
    best = (-1, None)
    for hl in s["recency_popularity"]["half_life_days"]:
        sc, _ = _score(RecencyPopularity(hl).fit(es.ctx), es)
        rec("recency_popularity", {"half_life_days": hl}, sc)
        best = max(best, (sc, hl), key=lambda x: x[0])
    sel["recency_popularity"] = {"params": {"half_life_days": best[1]}, "score": best[0]}
    best = (-1, None)
    for k, sh in s["item_knn"]["k_shrink"]:
        sc, _ = _score(ItemKNN(k, sh).fit(es.ctx), es)
        rec("item_knn", {"k": k, "shrink": sh}, sc)
        best = max(best, (sc, (k, sh)), key=lambda x: x[0])
    sel["item_knn"] = {"params": {"k": best[1][0], "shrink": best[1][1]}, "score": best[0]}
    sc, _ = _score(ContentBased().fit(es.ctx), es)
    rec("content", {}, sc)
    sel["content"] = {"params": {}, "score": sc}

    # ALS: stage 1 grid, then optional stage-2 refinements around the stage-1 winner.
    best_p, best_sc, best_m = None, -1, None
    stage1 = _als_grid(als_spec)
    for p in stage1:
        t0 = time.perf_counter()
        m = _als(p, a).fit(es.ctx)
        sc, _ = _score(m, es)
        rec("als", {**p, "stage": 1, "fit_seconds": round(time.perf_counter() - t0, 1)}, sc)
        log(f"  val ALS {p} ndcg@10={sc:.4f}")
        if sc > best_sc:
            best_p, best_sc, best_m = p, sc, m
    for ref in als_spec.get("refine", []):
        p = {**best_p, **ref}
        if p in stage1:
            continue
        m = _als(p, a).fit(es.ctx)
        sc, _ = _score(m, es)
        rec("als", {**p, "stage": 2}, sc)
        log(f"  val ALS refine {p} ndcg@10={sc:.4f}")
        if sc > best_sc:
            best_p, best_sc, best_m = p, sc, m
    sel["als"] = {"params": best_p, "score": best_sc}
    sel["als_at_reg_boundary"] = best_p["reg"] in (min(als_spec["reg"]), max(als_spec["reg"]))

    rp = RecencyPopularity(**sel["recency_popularity"]["params"]).fit(es.ctx)
    knn = ItemKNN(**sel["item_knn"]["params"]).fit(es.ctx)
    sc, _ = _score(Blend(best_m, rp, 0.5, "fixed_blend"), es)
    rec("fixed_blend_50_50", {"weight": 0.5}, sc)
    sel["fixed_blend_50_50"] = {"params": {"weight": 0.5}, "score": sc}
    weights = learn_blend_weights([best_m, rp, knn], es, cfg["adaptive"]["step"],
                                  cfg["adaptive"]["min_bucket_users"])
    sel["blend_weights"] = weights
    adaptive = WeightedBlend([best_m, rp, knn], weights["global"], "adaptive_blend",
                             weights["per_bucket"])
    sel["penalty"] = choose_penalty(adaptive, es, cfg["diversity"]["lambdas"],
                                    cfg["diversity"]["tolerance"])
    sel["strongest_baseline"] = max(BASELINES, key=lambda b: sel[b]["score"])
    sel["tuning_rows"] = rows
    return sel


def evaluate_test(cfg, df, meta, T, sel, log) -> dict:
    ev, a = cfg["evaluation"], cfg["search"]["als"]
    end = (T + pd.DateOffset(months=3)).normalize()
    es = build_eval_set(df, T, end, meta, ev["test_users"], cfg["seed"],
                        tuple(cfg["content_fields"]))
    fit_s = {}

    def fit(m):
        t0 = time.perf_counter()
        m.fit(es.ctx)
        fit_s[m.name] = time.perf_counter() - t0
        return m

    pop = fit(Popularity())
    rp = fit(RecencyPopularity(**sel["recency_popularity"]["params"]))
    knn = fit(ItemKNN(**sel["item_knn"]["params"]))
    content = fit(ContentBased())
    als = fit(_als(sel["als"]["params"], a))
    w = sel["blend_weights"]
    comps = [als, rp, knn]
    adaptive = WeightedBlend(comps, w["global"], "adaptive_blend", w["per_bucket"])
    models = {
        "popularity": pop, "recency_popularity": rp, "item_knn": knn, "content": content,
        "als": als,
        "fixed_blend_50_50": Blend(als, rp, 0.5, "fixed_blend_50_50"),
        "learned_blend": WeightedBlend(comps, w["global"], "learned_blend"),
        "adaptive_blend": adaptive,
        "adaptive_diverse": PopularityPenalty(adaptive, es.item_pop,
                                              sel["penalty"]["chosen_lambda"], "adaptive_diverse"),
    }
    per_user, recs, table = {}, {}, []
    for name, m in models.items():
        r = evaluate(m, es, tuple(ev["ks"]))
        per_user[name], recs[name] = r["per_user"], r["recs"]
        row = {"window": str(T.date()), "model": name}
        for metric, vals in r["per_user"].items():
            lo, hi = M.bootstrap_ci(vals, ev["bootstrap"], cfg["seed"])
            row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = float(vals.mean()), lo, hi
        row.update(beyond_accuracy(r["recs"], es))
        row["tail_share@20"] = 1 - row["head_share@20"]
        row["inference_ms_per_user"] = 1000 * r["sec_per_user"]
        row["fit_seconds"] = fit_s.get(name, fit_s["als"] if "blend" in name or "adaptive" in name
                                       else float("nan"))
        table.append(row)
        log(f"  test {name}: ndcg@10={row['ndcg@10']:.4f} cov={row['coverage@20']:.3f}")

    strongest = sel["strongest_baseline"]
    pairs = [(m, strongest) for m in models if m != strongest]
    pairs += [("adaptive_blend", "fixed_blend_50_50"), ("adaptive_blend", "learned_blend"),
              ("learned_blend", "fixed_blend_50_50"), ("adaptive_diverse", "adaptive_blend"),
              ("als", "item_knn")]
    paired = []
    for a_, b_ in pairs:
        for metric in ("ndcg@10", "recall@20", "hit@10", "mrr"):
            paired.append({"window": str(T.date()), "model": a_, "reference": b_,
                           "metric": metric,
                           **M.paired_bootstrap(per_user[a_][metric], per_user[b_][metric],
                                                ev["bootstrap"], cfg["seed"])})

    # Segment-level estimates with user-bootstrap CIs and paired differences.
    seg_rows = []
    labels = bucket_of(es.n_hist)
    seg_defs = [("user_history", lab, labels == lab, None) for _, _, lab in BUCKETS]
    for item_label, mask in (("head items", es.head_mask), ("long-tail items", ~es.head_mask)):
        rel = [r[mask[r]] for r in es.relevant]
        keep = np.array([len(r) > 0 for r in rel])
        seg_defs.append(("item_popularity", item_label, keep, [r for r in rel if len(r)]))
    for kind, label, mask, rel in seg_defs:
        if mask.sum() < 20:
            continue
        vals = {}
        for name in models:
            if rel is None:
                v = per_user[name]["ndcg@20"][mask]
            else:
                v = M.per_user_metrics(recs[name][mask], rel, (20,))["ndcg@20"]
            vals[name] = v
            lo, hi = M.bootstrap_ci(v, ev["bootstrap"], cfg["seed"])
            seg_rows.append({"window": str(T.date()), "segment_type": kind, "segment": label,
                             "model": name, "users": int(mask.sum()), "ndcg@20": float(v.mean()),
                             "ci_low": lo, "ci_high": hi})
        for name, ref in (("adaptive_blend", strongest), ("adaptive_blend", "fixed_blend_50_50"),
                          ("als", strongest)):
            d = M.paired_bootstrap(vals[name], vals[ref], ev["bootstrap"], cfg["seed"])
            seg_rows.append({"window": str(T.date()), "segment_type": kind, "segment": label,
                             "model": f"{name} - {ref}", "users": int(mask.sum()),
                             "ndcg@20": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})

    # Descriptive accuracy/diversity curve on test for the penalty grid (selection was on val).
    curve = []
    for lam in cfg["diversity"]["lambdas"]:
        r = evaluate(PopularityPenalty(adaptive, es.item_pop, lam), es)
        ba = beyond_accuracy(r["recs"], es)
        curve.append({"window": str(T.date()), "lambda": lam,
                      "ndcg@10": float(r["per_user"]["ndcg@10"].mean()),
                      "coverage@20": ba["coverage@20"], "tail_share@20": 1 - ba["head_share@20"],
                      "intra_list_diversity@20": ba.get("intra_list_diversity@20"),
                      "chosen_on_validation": lam == sel["penalty"]["chosen_lambda"]})
    return {"diag": es.diag, "table": pd.DataFrame(table), "paired": pd.DataFrame(paired),
            "segments": pd.DataFrame(seg_rows), "curve": pd.DataFrame(curve)}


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/recsys/study.yaml")
    ap.add_argument("--skip-identity", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["output"]["study_dir"])
    (out / "windows").mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    df, meta, prov = prepare(cfg)
    primary = pd.Timestamp(cfg["windows"]["primary"])
    selections = {}
    for T in [pd.Timestamp(x) for x in cfg["windows"]["test_starts"]]:
        spec = cfg["search"]["als"]["primary_grid" if T == primary else "rolling_grid"]
        selections[str(T.date())] = run_window(cfg, df, meta, T, spec, out / "windows", log)

    # Identity-filter sensitivity on the primary window with the primary hyperparameters fixed
    # (weights and penalty re-learned on each variant's own validation window).
    ident_rows = []
    if not args.skip_identity:
        prim = selections[str(primary.date())]
        fixed = {"confidence": [f"{prim['als']['params']['confidence']}"
                                + (f":{prim['als']['params']['half_life_days']}"
                                   if "half_life_days" in prim["als"]["params"] else "")],
                 "reg": [prim["als"]["params"]["reg"]], "alpha": [prim["als"]["params"]["alpha"]],
                 "factors": [prim["als"]["params"]["factors"]]}
        for policy in cfg["identity_sensitivity"]["policies"]:
            d = out / "identity" / policy
            if not (d / "done.json").exists():
                dfp = df if policy == "drop_ambiguous_names" else identity_variants(cfg, policy)
                c2 = json.loads(json.dumps(cfg))
                c2["search"]["recency_popularity"]["half_life_days"] = [
                    prim["recency_popularity"]["params"]["half_life_days"]]
                c2["search"]["item_knn"]["k_shrink"] = [[prim["item_knn"]["params"]["k"],
                                                         prim["item_knn"]["params"]["shrink"]]]
                log(f"identity policy {policy}: {len(dfp):,} interactions")
                run_window(c2, dfp, meta, primary, fixed, out / "identity" / policy, log)
                src = out / "identity" / policy / str(primary.date())
                for f in src.iterdir():
                    f.rename(d / f.name)
                src.rmdir()
            t = pd.read_csv(d / "table.csv")
            diag = json.loads((d / "done.json").read_text())["test_diagnostics"]
            for _, r in t.iterrows():
                ident_rows.append({"policy": policy, "model": r["model"],
                                   "ndcg@10": r["ndcg@10"], "ci_low": r["ndcg@10_ci_low"],
                                   "ci_high": r["ndcg@10_ci_high"],
                                   "coverage@20": r["coverage@20"],
                                   "history_interactions": diag["history_interactions"],
                                   "evaluated_users": diag["evaluated_users"]})
        pd.DataFrame(ident_rows).to_csv(out / "identity_sensitivity.csv", index=False)

    summary = {"data_type": "public_benchmark_aggregate", "config": cfg,
               "selections": selections, "rolling_summary": summarise(out),
               "preparation": prov}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    log("study complete")


if __name__ == "__main__":
    main()
