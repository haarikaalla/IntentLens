"""Offline decision audit of help predictors against the no-information policy."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .regions import Costs, _as_costs, no_information, realised_cost


def auroc(q, y) -> float:
    q, y = np.asarray(q, float), np.asarray(y).astype(bool)
    r = rankdata(q)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def noinfo_costs(y, pi: float, costs) -> np.ndarray:
    """Per-example realised cost of the best constant action at base rate pi."""
    y = np.asarray(y, float)
    return realised_cost(np.full(len(y), pi), y, costs)


def paired_bootstrap(diff, groups, n_boot: int = 10_000, rng=None, level: float = 0.95) -> dict:
    """Recording-level paired bootstrap of mean(diff); diff < 0 favours the model."""
    rng = np.random.default_rng(rng)
    diff = np.asarray(diff, float)
    ids, inv = np.unique(groups, return_inverse=True)
    G = len(ids)
    s = np.bincount(inv, weights=diff, minlength=G)
    m = np.bincount(inv, minlength=G).astype(float)
    draws = rng.integers(0, G, size=(n_boot, G))
    boot = s[draws].sum(1) / m[draws].sum(1)
    a = (1 - level) / 2
    p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
    return {"mean": float(diff.mean()), "lo": float(np.quantile(boot, a)), "hi": float(np.quantile(boot, 1 - a)),
            "p": float(max(p, 1 / n_boot)), "groups": int(G), "n": int(len(diff))}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


def decision_curve(q, y, thresholds) -> dict:
    """Net benefit of 'intervene iff q >= t' and of 'intervene always' (Vickers & Elkin 2006)."""
    q, y = np.asarray(q, float), np.asarray(y).astype(bool)
    n = len(y)
    nb, nb_all = [], []
    for t in thresholds:
        w = t / (1 - t)
        tp, fp = np.sum((q >= t) & y), np.sum((q >= t) & ~y)
        nb.append(tp / n - fp / n * w)
        nb_all.append(y.mean() - (1 - y.mean()) * w)
    return {"threshold": np.asarray(thresholds), "model": np.array(nb), "treat_all": np.array(nb_all)}


def sensitivity_map(q, y, pi, c_fp, c_fn, rhos, cqs, groups=None, n_boot: int = 0, rng=None) -> dict:
    """Mean cost difference (model minus no-information) over a (rho, c_Q) grid.

    If ``groups`` and ``n_boot`` are given, also returns the bootstrap upper CI bound so that
    cells where the model is *significantly* better can be marked.
    """
    q, y = np.asarray(q, float), np.asarray(y, float)
    D = np.zeros((len(rhos), len(cqs)))
    H = np.full_like(D, np.nan)
    for i, r in enumerate(rhos):
        for j, cq in enumerate(cqs):
            c = Costs(c_fp, c_fn, cq, r)
            d = realised_cost(q, y, c) - noinfo_costs(y, pi, c)
            D[i, j] = d.mean()
            if groups is not None and n_boot:
                H[i, j] = paired_bootstrap(d, groups, n_boot, rng)["hi"]
    return {"rho": np.asarray(rhos), "c_q": np.asarray(cqs), "delta": D, "upper": H}


def cross_fitted(recalibrator_cls, q, y, groups, k: int = 5, rng=None) -> np.ndarray:
    """Group-wise cross-fitted recalibration (no example is recalibrated with its own label)."""
    rng = np.random.default_rng(rng)
    ids, inv = np.unique(groups, return_inverse=True)
    fold = rng.permutation(len(ids)) % k
    out = np.empty(len(q))
    for f in range(k):
        te = fold[inv] == f
        out[te] = recalibrator_cls().fit(q[~te], y[~te]).predict(q[te])
    return out


def audit_summary(q, y, groups, pi, costs, n_boot: int = 10_000, rng=None) -> dict:
    c = _as_costs(costs)
    mc = realised_cost(q, y, c)
    nc = noinfo_costs(y, pi, c)
    action, j_pi = no_information(pi, c)
    return {"model_cost": float(mc.mean()), "noinfo_cost_realised": float(nc.mean()), "noinfo_action": action,
            "noinfo_cost_expected": j_pi, "paired": paired_bootstrap(mc - nc, groups, n_boot, rng),
            "auroc": auroc(q, y)}
