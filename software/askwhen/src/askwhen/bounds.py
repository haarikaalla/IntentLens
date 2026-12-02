"""Calibration-to-cost bounds (global ECE bound and the boundary-local refinement)."""
from __future__ import annotations

import numpy as np

from .regions import _as_costs, bayes_risk, breakpoints, piece_costs, piece_slopes, plugin_cost, plugin_piece


def excess_cost(q, p, costs) -> np.ndarray:
    """Per-example decision regret of acting on ``q`` when the true probability is ``p``."""
    return plugin_cost(q, p, costs) - bayes_risk(p, costs)


def ece_bound(q, p, costs) -> np.ndarray:
    """Per-example global bound (c_fp + c_fn) |q - p| (Theorem: calibration-to-cost)."""
    c = _as_costs(costs)
    return (c.c_fp + c.c_fn) * np.abs(np.asarray(q, float) - np.asarray(p, float))


def first_crossed_boundary(q, p, costs):
    """Breakpoint in the closed segment between q and p that is nearest to q (NaN if none)."""
    q = np.atleast_1d(np.asarray(q, float))
    p = np.atleast_1d(np.asarray(p, float))
    b = breakpoints(costs)
    lo, hi = np.minimum(q, p)[:, None], np.maximum(q, p)[:, None]
    inside = (b[None, :] >= lo) & (b[None, :] <= hi)
    dist = np.where(inside, np.abs(b[None, :] - q[:, None]), np.inf)
    j = np.argmin(dist, axis=1)
    return np.where(np.isfinite(dist[np.arange(len(q)), j]), b[j], np.nan)


def _slope_gap(q, p, costs, tol=1e-12):
    s = piece_slopes(costs)
    k = plugin_piece(q, costs)
    R = piece_costs(p, costs)
    opt = R <= R.min(axis=0, keepdims=True) + tol
    gaps = np.abs(s[k][None, :] - s[:, None])
    return np.where(opt, gaps, 0.0).max(axis=0)


def boundary_local_bound(q, p, costs, exact_gap: bool = True) -> np.ndarray:
    """Per-example boundary-local bound: gap * |p - b| * 1{a boundary b lies between q and p}.

    With ``exact_gap`` the slope gap is that between the plug-in piece and the optimal
    piece at p; otherwise the worst case c_fp + c_fn is used.
    """
    c = _as_costs(costs)
    b = first_crossed_boundary(q, p, costs)
    p = np.atleast_1d(np.asarray(p, float))
    gap = _slope_gap(q, p, costs) if exact_gap else np.full(p.shape, c.c_fp + c.c_fn)
    return np.where(np.isnan(b), 0.0, gap * np.abs(p - np.nan_to_num(b)))


def crossing_ece_bound(q, p, costs) -> np.ndarray:
    """(c_fp + c_fn) |q - p| 1{a boundary lies between q and p}: the boundary-local ECE bound."""
    b = first_crossed_boundary(q, p, costs)
    return np.where(np.isnan(b), 0.0, ece_bound(q, p, costs))


def bound_summary(q, p, costs) -> dict:
    """Population (sample-mean) versions of the excess and of the three nested bounds."""
    return {
        "excess": float(np.mean(excess_cost(q, p, costs))),
        "bl_exact": float(np.mean(boundary_local_bound(q, p, costs, True))),
        "bl_worst": float(np.mean(boundary_local_bound(q, p, costs, False))),
        "crossing_ece": float(np.mean(crossing_ece_bound(q, p, costs))),
        "ece": float(np.mean(ece_bound(q, p, costs))),
    }
