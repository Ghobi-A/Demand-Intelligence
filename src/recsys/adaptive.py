"""History-aware (adaptive) blending and popularity-penalised re-ranking.

Both are learned on the *validation* window only:

* ``learn_blend_weights`` grid-searches convex weights over z-scored component scores, either
  globally or separately per user-history bucket (adaptive), maximising validation NDCG@10.
  Buckets with fewer than ``min_bucket_users`` validation users fall back to global weights.
* ``choose_penalty`` picks the largest popularity penalty whose validation NDCG@10 stays within
  a pre-declared tolerance of the unpenalised model.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import metrics as M
from .models import Recommender, model_scores, zscore

BUCKETS = [(1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10**9, "20+")]


def bucket_of(n_hist: np.ndarray) -> np.ndarray:
    out = np.empty(len(n_hist), dtype=object)
    for lo, hi, label in BUCKETS:
        out[(n_hist >= lo) & (n_hist <= hi)] = label
    return out


def simplex_grid(n: int, step: float = 0.1) -> list[tuple[float, ...]]:
    m = int(round(1 / step))
    return [tuple(c / m for c in combo) for combo in itertools.product(range(m + 1), repeat=n)
            if sum(combo) == m]


def _ndcg_at(scores: np.ndarray, hist_rows, relevant: list, k: int) -> np.ndarray:
    sc = scores.copy()
    sc[hist_rows.nonzero()] = -np.inf
    top = np.argpartition(-sc, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sc, top, 1), 1, kind="stable")
    return M.per_user_metrics(np.take_along_axis(top, order, 1), relevant, (k,))[f"ndcg@{k}"]


def combo_ndcg(components: list[Recommender], es, combos, k: int = 10,
               batch: int = 2000) -> np.ndarray:
    """(n_users, n_combos) validation NDCG@k for every weight combination."""
    out = np.zeros((len(es.user_idx), len(combos)), dtype=np.float32)
    for s in range(0, len(es.user_idx), batch):
        u = es.user_idx[s: s + batch]
        rel = es.relevant[s: s + batch]
        Z = [zscore(model_scores(c, es.ctx, u)) for c in components]
        rows = es.ctx.X[u]
        for j, w in enumerate(combos):
            sc = sum(wi * z for wi, z in zip(w, Z) if wi)
            out[s: s + batch, j] = _ndcg_at(sc, rows, rel, k)
    return out


def learn_blend_weights(components, es, step: float = 0.1, min_bucket_users: int = 300) -> dict:
    combos = simplex_grid(len(components), step)
    nd = combo_ndcg(components, es, combos)
    mean = nd.mean(0)
    global_w = combos[int(mean.argmax())]
    buckets = bucket_of(es.n_hist)
    per_bucket, detail = {}, {}
    for _, _, label in BUCKETS:
        m = buckets == label
        if m.sum() >= min_bucket_users:
            bm = nd[m].mean(0)
            per_bucket[label] = combos[int(bm.argmax())]
            detail[label] = {"users": int(m.sum()), "best_ndcg@10": float(bm.max()),
                             "global_weights_ndcg@10": float(bm[combos.index(global_w)])}
        else:
            per_bucket[label] = global_w
            detail[label] = {"users": int(m.sum()), "fallback": "global"}
    return {"global": global_w, "global_ndcg@10": float(mean.max()),
            "per_bucket": per_bucket, "bucket_detail": detail}


class WeightedBlend(Recommender):
    """Convex blend of z-scored components; weights may depend on the user's history length."""

    def __init__(self, components, weights, name="learned_blend", per_bucket=None):
        self.components, self.weights, self.name = components, weights, name
        self.per_bucket = per_bucket

    def fit(self, ctx):
        return self

    def score_users(self, ctx, users):
        Z = [zscore(model_scores(c, ctx, users)) for c in self.components]
        if not self.per_bucket:
            return sum(w * z for w, z in zip(self.weights, Z) if w)
        n_hist = np.diff(ctx.X.indptr)[users]
        labels = bucket_of(n_hist)
        W = np.array([self.per_bucket[lab] for lab in labels], dtype=np.float32)  # (B, n_comp)
        return sum(W[:, [j]] * z for j, z in enumerate(Z))


class PopularityPenalty(Recommender):
    """Re-rank ``base`` by ``z(base) - lam * z(log1p(item popularity))``."""

    def __init__(self, base, item_pop: np.ndarray, lam: float, name="penalised"):
        lp = np.log1p(item_pop.astype(np.float32))
        self.pen = (lp - lp.mean()) / (lp.std() + 1e-9)
        self.base, self.lam, self.name = base, lam, name

    def fit(self, ctx):
        return self

    def score_users(self, ctx, users):
        return zscore(model_scores(self.base, ctx, users)) - self.lam * self.pen[None, :]


def choose_penalty(base, es, lams, tolerance: float = 0.02) -> dict:
    """Largest lambda whose validation NDCG@10 >= (1 - tolerance) x the lam=0 value."""
    from .evaluation import evaluate

    res = []
    for lam in lams:
        model = PopularityPenalty(base, es.item_pop, lam)
        r = evaluate(model, es)
        res.append({"lambda": lam, "ndcg@10": float(r["per_user"]["ndcg@10"].mean()),
                    "coverage@20": M.catalogue_coverage(r["recs"], len(es.item_pop)),
                    "tail_share@20": float((~es.head_mask[r["recs"]]).mean())})
    base_ndcg = next(x["ndcg@10"] for x in res if x["lambda"] == 0)
    ok = [x for x in res if x["ndcg@10"] >= (1 - tolerance) * base_ndcg]
    return {"chosen_lambda": max(x["lambda"] for x in ok), "tolerance": tolerance, "curve": res}
