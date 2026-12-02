"""Fatigue-aware and budgeted clarification policies.

State: decayed ask count f_{t+1} = gamma * (f_t + 1{ask_t}), f_0 = 0, so f <= gamma / (1 - gamma).
Ask cost c(f) = c0 (1 + beta f); response probability rho(f) = rho0 exp(-eta f).
Help probabilities P_t are exogenous, i.i.d. draws from a distribution given by atoms/weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .regions import Costs, _as_costs


@dataclass(frozen=True)
class Fatigue:
    beta: float = 0.0
    gamma: float = 0.0
    eta: float = 0.0

    @property
    def f_max(self) -> float:
        return self.gamma / (1 - self.gamma) if self.gamma < 1 else np.inf

    def cost(self, costs: Costs, f):
        return costs.c_q * (1 + self.beta * np.asarray(f, float))

    def rho(self, costs: Costs, f):
        return costs.rho * np.exp(-self.eta * np.asarray(f, float))

    def step(self, f, asked):
        return self.gamma * (np.asarray(f, float) + np.asarray(asked, float))


def binary_risk(p, costs) -> np.ndarray:
    c = _as_costs(costs)
    p = np.asarray(p, float)
    return np.minimum(c.c_fn * p, c.c_fp * (1 - p))


@dataclass
class DPSolution:
    f_grid: np.ndarray
    V: np.ndarray
    c_eff: np.ndarray  # effective question cost at each f (incl. lambda and future fatigue)
    rho_f: np.ndarray
    iterations: int

    def interp(self, f):
        return np.interp(f, self.f_grid, self.V)

    def ask(self, p, f, costs) -> np.ndarray:
        ce = np.interp(f, self.f_grid, self.c_eff)
        rf = np.interp(f, self.f_grid, self.rho_f)
        return np.atleast_1d(rf * binary_risk(p, costs) > ce)

    def interval(self, f, costs):
        """Ask interval (lower, upper) at fatigue f, or None (Theorem 1 with effective cost)."""
        c = _as_costs(costs)
        ce = float(np.interp(f, self.f_grid, self.c_eff))
        rf = float(np.interp(f, self.f_grid, self.rho_f))
        if rf * c.b_max <= ce:
            return None
        return ce / (rf * c.c_fn), 1 - ce / (rf * c.c_fp)


def solve_dp(costs, fatigue: Fatigue, p_atoms, p_weights=None, discount: float = 0.99,
             lam: float = 0.0, n_grid: int = 401, tol: float = 1e-10, max_iter: int = 200_000) -> DPSolution:
    """Discounted value iteration over the fatigue state (Theorem: fatigue-aware structure)."""
    c = _as_costs(costs)
    ps = np.atleast_1d(np.asarray(p_atoms, float))
    w = np.full(len(ps), 1 / len(ps)) if p_weights is None else np.asarray(p_weights, float) / np.sum(p_weights)
    fmax = fatigue.f_max if np.isfinite(fatigue.f_max) else 1e6
    fg = np.linspace(0, fmax, n_grid) if fmax > 0 else np.zeros(1)
    B = binary_risk(ps, c)[None, :]
    cf = (fatigue.cost(c, fg) + lam)[:, None]
    rf = fatigue.rho(c, fg)[:, None]
    f_no, f_ask = fatigue.step(fg, 0), fatigue.step(fg, 1)
    V = np.zeros(len(fg))
    for it in range(1, max_iter + 1):
        v_no = np.interp(f_no, fg, V)[:, None]
        v_ask = np.interp(f_ask, fg, V)[:, None]
        Vn = (np.minimum(B + discount * v_no, cf + (1 - rf) * B + discount * v_ask) * w[None, :]).sum(1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    delta_v = discount * (np.interp(f_ask, fg, V) - np.interp(f_no, fg, V))
    return DPSolution(fg, V, fatigue.cost(c, fg) + lam + delta_v, fatigue.rho(c, fg), it)


def simulate(policy, costs, fatigue: Fatigue, p_stream) -> dict:
    """Average expected cost and ask rate of ``policy(p, f) -> bool(ask)`` on a probability stream."""
    c = _as_costs(costs)
    f, tot, asks = 0.0, 0.0, 0
    B = binary_risk(p_stream, c)
    for t, p in enumerate(p_stream):
        if policy(p, f):
            tot += float(fatigue.cost(c, f)) + (1 - float(fatigue.rho(c, f))) * B[t]
            asks += 1
            f = fatigue.gamma * (f + 1)
        else:
            tot += B[t]
            f = fatigue.gamma * f
    n = len(p_stream)
    return {"cost": tot / n, "ask_rate": asks / n}


# ---------------------------------------------------------------- budgeted (no fatigue) ---
def lagrangian_interval(costs, lam: float):
    """Ask interval for effective question cost c_q + lam (shrinks monotonically in lam)."""
    c = _as_costs(costs)
    ce = c.c_q + lam
    if c.rho * c.b_max <= ce:
        return None
    return ce / (c.rho * c.c_fn), 1 - ce / (c.rho * c.c_fp)


def budgeted_policy(costs, p_atoms, p_weights, kappa: float) -> dict:
    """Constrained optimum under an ask-rate budget kappa for i.i.d. help probabilities.

    Returns lambda*, the boundary mixing probability theta and the resulting rate/cost.
    """
    c = _as_costs(costs)
    ps = np.asarray(p_atoms, float)
    w = np.asarray(p_weights, float) / np.sum(p_weights)
    gain = c.rho * binary_risk(ps, c) - c.c_q
    B = binary_risk(ps, c)
    base = float((w * B).sum())
    open_rate = lambda lam: float(w[gain > lam].sum())
    if open_rate(0.0) <= kappa:
        x = (gain > 0).astype(float)
        return {"lambda": 0.0, "theta": 0.0, "ask_prob": x, "rate": float((w * x).sum()),
                "cost": base - float((w * x * gain).sum()), "active": False}
    cand = np.sort(np.unique(gain[gain > 0]))
    lam = next(g for g in cand if open_rate(g) <= kappa)
    tie = np.isclose(gain, lam)
    A, Abar = open_rate(lam), float(w[(gain > lam) | tie].sum())
    theta = 0.0 if Abar == A else (kappa - A) / (Abar - A)
    x = (gain > lam).astype(float) + theta * tie
    return {"lambda": float(lam), "theta": float(theta), "ask_prob": x, "rate": float((w * x).sum()),
            "cost": base - float((w * x * gain).sum()), "active": True}


def budgeted_lp(costs, p_atoms, p_weights, kappa: float) -> float:
    """Independent LP solution of the budgeted problem (used to verify ``budgeted_policy``)."""
    c = _as_costs(costs)
    w = np.asarray(p_weights, float) / np.sum(p_weights)
    B = binary_risk(np.asarray(p_atoms, float), c)
    gain = c.rho * B - c.c_q
    res = linprog(-(w * gain), A_ub=[w], b_ub=[kappa], bounds=[(0, 1)] * len(w), method="highs")
    return float((w * B).sum() + res.fun)


# ---------------------------------------------------------- no-information schedules ---
def ask_gain(pi: float, costs, fatigue: Fatigue, f):
    """Net expected gain of asking at fatigue f when the help probability is pi."""
    c = _as_costs(costs)
    return fatigue.rho(c, f) * binary_risk(pi, c) - fatigue.cost(c, f)


def periodic_cost(k: int, pi: float, costs, fatigue: Fatigue) -> float:
    """Long-run average cost of asking every k-th round (pre-ask fatigue g^k / (1 - g^k))."""
    g = fatigue.gamma
    f_pre = g ** k / (1 - g ** k) if g > 0 else 0.0
    return float(binary_risk(pi, costs) - ask_gain(pi, costs, fatigue, f_pre) / k)


def always_ask_threshold(costs, fatigue: Fatigue) -> float:
    """Smallest rho * B(pi) for which always-ask beats asking every other round (eta = 0)."""
    c = _as_costs(costs)
    g = fatigue.gamma
    return c.c_q * (1 + fatigue.beta * g * (2 + g) / (1 - g ** 2))
