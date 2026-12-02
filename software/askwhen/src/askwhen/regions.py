"""Closed-form decision regions for the silent / ask / act problem.

Costs follow the paper: acting when help is not needed costs ``c_fp``; staying
silent when help is needed costs ``c_fn``; asking costs ``c_q`` and, with
probability ``rho``, reveals the need (no further cost). Otherwise the
assistant falls back to the better binary action *at its own probability*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTIONS = ("silent", "ask", "act")
# Affine cost pieces: silent, ask->silent fallback, ask->act fallback, act.
PIECE_ACTION = np.array([0, 1, 1, 2])


@dataclass(frozen=True)
class Costs:
    c_fp: float
    c_fn: float
    c_q: float
    rho: float

    def __post_init__(self):
        if not (self.c_fp > 0 and self.c_fn > 0):
            raise ValueError("c_fp and c_fn must be positive")
        if self.c_q < 0:
            raise ValueError("c_q must be non-negative")
        if not 0 <= self.rho <= 1:
            raise ValueError("rho must lie in [0, 1]")

    @property
    def t(self) -> float:
        """Binary act/silent threshold."""
        return self.c_fp / (self.c_fp + self.c_fn)

    @property
    def b_max(self) -> float:
        """Maximum of the binary Bayes risk B(p), attained at p = t."""
        return self.c_fp * self.c_fn / (self.c_fp + self.c_fn)


def _as_costs(costs) -> Costs:
    return costs if isinstance(costs, Costs) else Costs(*costs)


def piece_costs(p, costs) -> np.ndarray:
    """Expected cost of the four affine pieces at true help probability ``p``; shape (4, n)."""
    c = _as_costs(costs)
    p = np.atleast_1d(np.asarray(p, float))
    sil, act = c.c_fn * p, c.c_fp * (1 - p)
    return np.stack([sil, c.c_q + (1 - c.rho) * sil, c.c_q + (1 - c.rho) * act, act])


def piece_slopes(costs) -> np.ndarray:
    c = _as_costs(costs)
    return np.array([c.c_fn, (1 - c.rho) * c.c_fn, -(1 - c.rho) * c.c_fp, -c.c_fp])


def risks(p, costs) -> np.ndarray:
    """Conditional risk of silent, ask (best fallback) and act; shape (3, n)."""
    R = piece_costs(p, costs)
    return np.stack([R[0], np.minimum(R[1], R[2]), R[3]])


def bayes_action(p, costs) -> np.ndarray:
    """Index into ACTIONS of the minimum-risk action; ties resolve to the earlier action."""
    return np.argmin(risks(p, costs), axis=0)


def bayes_risk(p, costs) -> np.ndarray:
    return risks(p, costs).min(axis=0)


def plugin_piece(q, costs) -> np.ndarray:
    """Piece chosen by an assistant that plugs its score ``q`` into the cost model."""
    c = _as_costs(costs)
    q = np.atleast_1d(np.asarray(q, float))
    a = bayes_action(q, c)
    fallback_act = q > c.t
    return np.where(a == 0, 0, np.where(a == 2, 3, np.where(fallback_act, 2, 1)))


def plugin_cost(q, p, costs) -> np.ndarray:
    """Expected cost at true probability ``p`` of the plug-in policy using score ``q``."""
    k = plugin_piece(q, costs)
    R = piece_costs(p, costs)
    return R[k, np.arange(R.shape[1])]


def realised_cost(q, y, costs) -> np.ndarray:
    """Per-example offline cost given the binary label ``y`` (response is averaged over rho)."""
    return plugin_cost(q, np.asarray(y, float), costs)


@dataclass(frozen=True)
class Regions:
    t: float
    ask_exists: bool
    lower: float | None
    upper: float | None
    max_gain: float

    @property
    def width(self) -> float:
        return (self.upper - self.lower) if self.ask_exists else 0.0


def ask_exists(costs) -> bool:
    """Theorem 1: a clarification region exists iff rho * c_fp c_fn / (c_fp + c_fn) > c_q."""
    c = _as_costs(costs)
    return c.rho * c.b_max > c.c_q


def regions(costs) -> Regions:
    c = _as_costs(costs)
    ex = ask_exists(c)
    lo = c.c_q / (c.rho * c.c_fn) if ex else None
    hi = 1 - c.c_q / (c.rho * c.c_fp) if ex else None
    return Regions(c.t, ex, lo, hi, max(0.0, c.rho * c.b_max - c.c_q))


def analytic_action(p, costs) -> np.ndarray:
    r = regions(costs)
    p = np.atleast_1d(np.asarray(p, float))
    if r.ask_exists:
        return np.where(p <= r.lower, 0, np.where(p < r.upper, 1, 2))
    return np.where(p <= r.t, 0, 2)


def breakpoints(costs) -> np.ndarray:
    """Kinks of the Bayes risk J (and of the plug-in fallback): l, t, u or just t."""
    r = regions(costs)
    return np.array([r.lower, r.t, r.upper]) if r.ask_exists else np.array([r.t])


def no_information(pi: float, costs) -> tuple[str, float]:
    """Best constant action at base rate ``pi`` and its expected cost J(pi)."""
    a = int(bayes_action(pi, costs)[0])
    return ACTIONS[a], float(bayes_risk(pi, costs)[0])


def kinks(costs) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoints b_i of J and the slope drops kappa_i > 0 at each (they sum to c_fp + c_fn)."""
    c = _as_costs(costs)
    r = regions(c)
    if r.ask_exists:
        return (np.array([r.lower, r.t, r.upper]),
                np.array([c.rho * c.c_fn, (1 - c.rho) * (c.c_fp + c.c_fn), c.rho * c.c_fp]))
    return np.array([r.t]), np.array([c.c_fp + c.c_fn])


def voi_decomposition(q, pi: float, costs) -> dict:
    """Value of a mean-calibrated predictor over the no-information policy, J(pi) - E[J(q)],
    written as a sum over decision boundaries of kink x convex 'option value'."""
    q = np.asarray(q, float)
    b, k = kinks(costs)
    opt = np.array([np.mean(np.maximum(q - bi, 0)) - max(pi - bi, 0.0) for bi in b])
    return {"boundaries": b, "kinks": k, "option_values": opt, "terms": k * opt, "voi": float((k * opt).sum())}


def label_shift_probability(q, pi_source: float, pi_target: float):
    """Saerens et al. (2002) prior correction of a source-calibrated probability."""
    q = np.asarray(q, float)
    w1, w0 = pi_target / pi_source, (1 - pi_target) / (1 - pi_source)
    return w1 * q / (w1 * q + w0 * (1 - q))


def label_shift_boundary(b, pi_source: float, pi_target: float):
    """Source-score value that maps to target boundary ``b`` (Proposition: label shift)."""
    b = np.asarray(b, float)
    w1, w0 = pi_target / pi_source, (1 - pi_target) / (1 - pi_source)
    return b * w0 / (w1 * (1 - b) + w0 * b)


def minimax_regret_action(p, c_fp, c_fn, c_q, rho_lo, rho_hi, n_rho: int = 201):
    """Pointwise minimax-regret action when only rho in [rho_lo, rho_hi] is known."""
    p = np.atleast_1d(np.asarray(p, float))
    grid = np.linspace(rho_lo, rho_hi, n_rho) if rho_hi > rho_lo else np.array([rho_lo])
    reg = np.stack([risks(p, (c_fp, c_fn, c_q, r)) - bayes_risk(p, (c_fp, c_fn, c_q, r)) for r in grid])
    worst = reg.max(axis=0)
    return np.argmin(worst, axis=0), worst.min(axis=0)
