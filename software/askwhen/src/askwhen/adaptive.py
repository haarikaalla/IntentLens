"""User-adaptive clarification with partial feedback (responses are observed only after asking)."""
from __future__ import annotations

import numpy as np

from .fatigue import Fatigue, binary_risk
from .regions import _as_costs, minimax_regret_action

POLICIES = ("oracle", "always_ask", "never_ask", "plugin", "minimax", "greedy", "ucb", "thompson")


def run_policy(name: str, rho_u, p, costs, fatigue: Fatigue = Fatigue(), rng=None,
               prior=(1.0, 1.0), plugin_rho: float = 0.8, rho_interval=(0.1, 0.9), n_grid: int = 201):
    """Simulate a policy for U users over T rounds.

    rho_u: (U,) true baseline response probabilities; p: (U, T) calibrated help probabilities.
    Returns per-round expected cost (U, T) and ask indicators (U, T). Expected cost is computed
    from the true parameters so that regret is a pseudo-regret; responses are sampled to learn.
    """
    c = _as_costs(costs)
    rng = np.random.default_rng(rng)
    rho_u = np.asarray(rho_u, float)
    U, T = p.shape
    grid = np.linspace(0.0005, 0.9995, n_grid)
    logpost = np.tile((prior[0] - 1) * np.log(grid) + (prior[1] - 1) * np.log1p(-grid), (U, 1))
    succ, n_obs = np.zeros(U), np.zeros(U)
    f = np.zeros(U)
    cost, asked = np.empty((U, T)), np.zeros((U, T), bool)
    if name == "minimax":
        mm_ask = lambda pt: minimax_regret_action(pt, c.c_fp, c.c_fn, c.c_q, *rho_interval)[0] == 1
    for t in range(T):
        pt = p[:, t]
        B = binary_risk(pt, c)
        cf = fatigue.cost(c, f)
        decay = np.exp(-fatigue.eta * f)
        if name == "oracle":
            rho_hat = rho_u
        elif name == "plugin":
            rho_hat = np.full(U, plugin_rho)
        elif name == "greedy":
            post = np.exp(logpost - logpost.max(1, keepdims=True))
            rho_hat = (post * grid).sum(1) / post.sum(1)
        elif name == "thompson":
            post = np.exp(logpost - logpost.max(1, keepdims=True))
            cdf = np.cumsum(post, 1)
            cdf /= cdf[:, -1:]
            rho_hat = grid[np.minimum((cdf < rng.random(U)[:, None]).sum(1), n_grid - 1)]
        elif name == "ucb":
            mean = np.where(n_obs > 0, succ / np.maximum(n_obs, 1), 1.0)
            width = np.sqrt(np.log(max(T, 2) ** 2) / (2 * np.maximum(n_obs, 1)))
            rho_hat = np.where(n_obs > 0, np.minimum(1.0, mean + width), 1.0)
        if name == "always_ask":
            a = np.ones(U, bool)
        elif name == "never_ask":
            a = np.zeros(U, bool)
        elif name == "minimax":
            a = mm_ask(pt)
        else:
            a = rho_hat * decay * B > cf
        rho_now = rho_u * decay
        cost[:, t] = np.where(a, cf + (1 - rho_now) * B, B)
        asked[:, t] = a
        r = rng.random(U) < rho_now
        lik = np.where(r[:, None], np.log(grid[None, :] * decay[:, None]),
                       np.log1p(-grid[None, :] * decay[:, None]))
        logpost += np.where(a[:, None], lik, 0.0)
        succ += a & r
        n_obs += a
        f = fatigue.step(f, a)
    return cost, asked


def regret_bound(costs, T: int) -> float:
    """Bayesian-regret bound B_max (5 + 4 sqrt(T log T)) for Thompson sampling without fatigue."""
    c = _as_costs(costs)
    return c.b_max * (5 + 4 * np.sqrt(T * np.log(T)))
