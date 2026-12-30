"""Top-K ranking metrics computed per user, so they can be bootstrapped at user level.

All functions take ``recs`` (n_users x K int array of item indices, ranked) and ``relevant``
(list of 1-D int arrays). Users with no relevant items must be removed before calling.
Items must be unique within each row of ``recs`` and each ``relevant`` array: a repeated item
would be counted as several hits and push Recall and NDCG above 1.
"""

from __future__ import annotations

import numpy as np


def hit_matrix(recs: np.ndarray, relevant: list[np.ndarray]) -> np.ndarray:
    """Boolean (n_users, K): whether the item at each rank is relevant."""
    out = np.zeros(recs.shape, dtype=bool)
    for u, rel in enumerate(relevant):
        if len(rel):
            out[u] = np.isin(recs[u], rel)
    return out


def _require_unique_items(recs: np.ndarray, relevant: list[np.ndarray]) -> None:
    """Reject repeated items, which would inflate or deflate every ranking metric."""
    ordered = np.sort(recs, axis=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("each recommendation list must contain unique items")
    if any(len(np.unique(rel)) != len(rel) for rel in relevant):
        raise ValueError("each relevance array must contain unique items")


def per_user_metrics(recs: np.ndarray, relevant: list[np.ndarray],
                     ks=(5, 10, 20)) -> dict[str, np.ndarray]:
    """NDCG, Recall, Precision, HitRate at each K, plus MRR (truncated at max K)."""
    ks = tuple(ks)
    if not ks or min(ks) < 1:
        raise ValueError("provide at least one positive ranking cutoff")
    if recs.ndim != 2 or len(relevant) != len(recs):
        raise ValueError("provide one relevance array per recommendation row")
    recs = recs[:, :max(ks)]
    hits = hit_matrix(recs, relevant)
    n_rel = np.array([len(r) for r in relevant], dtype=float)
    if np.any(n_rel == 0):
        raise ValueError("every evaluated user needs at least one relevant item")
    _require_unique_items(recs, relevant)
    # Missing ranks earn zero credit but still count toward the ideal list.
    ideal_width = min(max(ks), int(n_rel.max(initial=0)))
    width = max(recs.shape[1], ideal_width)
    discounts = 1.0 / np.log2(np.arange(2, width + 2))
    out: dict[str, np.ndarray] = {}
    for k in ks:
        h = hits[:, :k]
        dcg = (h * discounts[:h.shape[1]]).sum(1)
        ideal = np.array([discounts[: int(min(n, k))].sum() for n in n_rel])
        out[f"ndcg@{k}"] = dcg / ideal
        out[f"recall@{k}"] = h.sum(1) / n_rel
        out[f"precision@{k}"] = h.sum(1) / k
        out[f"hit@{k}"] = h.any(1).astype(float)
    out["mrr"] = np.zeros(len(recs))
    if hits.shape[1]:
        out["mrr"] = np.where(hits.any(1), 1.0 / (hits.argmax(1) + 1), 0.0)
    return out


def catalogue_coverage(recs: np.ndarray, n_candidates: int) -> float:
    """Share of the candidate catalogue that appears in at least one top-K list."""
    return float(len(np.unique(recs)) / n_candidates)


def popularity_stats(recs: np.ndarray, item_pop: np.ndarray, head_mask: np.ndarray) -> dict:
    """Average recommended-item popularity percentile (ARP) and head-item share."""
    pct = item_pop.argsort().argsort() / max(len(item_pop) - 1, 1)
    return {
        "avg_pop_percentile": float(pct[recs].mean()),
        "head_share": float(head_mask[recs].mean()),
    }


def gini(counts: np.ndarray) -> float:
    """Gini of recommendation exposure across the candidate catalogue (0 = equal)."""
    x = np.sort(counts.astype(float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def intra_list_diversity(recs: np.ndarray, item_features, sample: int = 2000,
                         seed: int = 0) -> float:
    """Mean pairwise cosine *distance* within lists, using L2-normalised content vectors."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(recs), size=min(sample, len(recs)), replace=False)
    vals = []
    for u in idx:
        f = item_features[recs[u]]
        sim = (f @ f.T)
        sim = sim.toarray() if hasattr(sim, "toarray") else np.asarray(sim)
        k = sim.shape[0]
        vals.append(1.0 - (sim.sum() - np.trace(sim)) / (k * (k - 1)))
    return float(np.mean(vals))


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile CI for a mean, resampling users with replacement."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, n, n)].mean()
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0,
                     level: float = 0.95) -> dict:
    """Paired user-level bootstrap of mean(a) - mean(b) on the same users and resamples."""
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs per-user values for the same users")
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed, level)
    base = b.mean()
    return {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
            "rel_diff": float(d.mean() / base) if base > 0 else float("nan"),
            "excludes_zero": bool(lo > 0 or hi < 0)}
