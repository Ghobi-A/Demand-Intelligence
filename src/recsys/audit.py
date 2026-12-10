"""Temporal-leakage audit of the Steam benchmark (aggregate outputs only).

    python -m src.recsys.audit --config configs/recsys/study.yaml

Checks playtime, metadata dates, item availability and history construction around each
study cutoff, and writes reports/recsys/study/leakage_audit.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import temporal_split
from .experiment import _json_default, load_config, prepare


def audit(df: pd.DataFrame, meta: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> dict:
    out: dict = {}
    # 1. Playtime: if `hours` were frozen at review time it should not depend on review age
    #    within a game; a crawl-time total would rise with age. Rank correlation within game.
    d = df[df["hours"].notna()].copy()
    d["age"] = (df["timestamp"].max() - d["timestamp"]).dt.days
    d["age_r"] = d.groupby("item_id")["age"].rank(pct=True)
    d["h_r"] = d.groupby("item_id")["hours"].rank(pct=True)
    by_year = d.groupby(d["timestamp"].dt.year)["hours"].median()
    out["playtime"] = {
        "within_game_spearman_age_vs_hours": float(d[["age_r", "h_r"]].corr().iloc[0, 1]),
        "median_hours_by_review_year": {int(k): float(v) for k, v in by_year.items()},
        "share_missing": float(df["hours"].isna().mean()),
        "interpretation": ("Field semantics are undocumented (Steam shows both 'hrs on record' "
                           "and 'hrs at review time'). Treated as potentially post-cutoff; "
                           "ALS variants without playtime are evaluated."),
    }
    # 2. Metadata dates versus observed reviews.
    first = df.groupby("item_id")["timestamp"].min()
    m = meta.set_index("item_id").reindex(first.index)
    rel = m["release_date"]
    gap = (first - rel).dt.days
    out["metadata"] = {
        "items_with_release_date": float(rel.notna().mean()),
        "items_first_review_before_release_date": float((gap < 0).mean()),
        "items_first_review_>30d_before_release": float((gap < -30).mean()),
        "note": ("Reviews before the listed release date indicate early access or re-dated "
                 "store pages; the release date is therefore not a reliable availability "
                 "signal, so the main candidate set uses observed history instead."),
        "fields_used_by_content_model": ["genres", "specs", "developer", "publisher"],
        "fields_excluded_as_possibly_post_cutoff": ["tags", "sentiment", "price",
                                                    "discount_price", "early_access"],
    }
    # 3. Per-cutoff availability and history checks.
    per = []
    for T in cutoffs:
        s = temporal_split(df, T, T + pd.DateOffset(months=3))
        h, t = s.history, s.targets
        hist_items = set(h["item_id"])
        released_after = meta[(meta["release_date"] >= T) & meta["item_id"].isin(hist_items)]
        pairs_h = pd.MultiIndex.from_frame(h[["user_id", "item_id"]])
        pairs_t = pd.MultiIndex.from_frame(t[["user_id", "item_id"]])
        per.append({
            "cutoff": str(T.date()),
            "history_max_date": str(h["timestamp"].max().date()),
            "targets_min_date": str(t["timestamp"].min().date()),
            "history_target_pair_overlap": int(pairs_t.isin(pairs_h).sum()),
            "duplicate_pairs_in_history": int(pairs_h.duplicated().sum()),
            "candidate_items": len(hist_items),
            "candidates_with_listed_release_after_cutoff": len(released_after),
            "target_share_on_items_unseen_in_history": float((~t["item_id"].isin(hist_items)).mean()),
        })
    out["per_cutoff"] = per
    out["user_eligibility"] = ("Evaluated users must have history before the cutoff and at least "
                               "one target in the window. Conditioning on future activity is "
                               "standard for offline top-K evaluation and applies identically "
                               "to every model, but it means metrics describe users who return.")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/recsys/study.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    df, meta, _ = prepare(cfg)
    res = audit(df, meta, [pd.Timestamp(x) for x in cfg["windows"]["test_starts"]])
    p = Path(cfg["output"]["study_dir"]) / "leakage_audit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2, default=_json_default))
    print(json.dumps(res, indent=2, default=_json_default))


if __name__ == "__main__":
    main()



