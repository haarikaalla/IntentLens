"""Calibration metrics and post-hoc recalibration maps (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

EPS = 1e-6


def _clip(q):
    return np.clip(np.asarray(q, float), EPS, 1 - EPS)


def brier(q, y) -> float:
    return float(np.mean((np.asarray(q, float) - np.asarray(y, float)) ** 2))


def log_loss(q, y) -> float:
    q, y = _clip(q), np.asarray(y, float)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def _bins(q, n_bins, strategy):
    q = np.asarray(q, float)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.unique(np.quantile(q, np.linspace(0, 1, n_bins + 1)))
    return np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(edges) - 2)


def ece_binned(q, y, n_bins: int = 10, strategy: str = "uniform") -> float:
    """Plug-in l1 expected calibration error with equal-width or equal-mass bins."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    idx = _bins(q, n_bins, strategy)
    tot = 0.0
    for b in np.unique(idx):
        m = idx == b
        tot += m.sum() * abs(q[m].mean() - y[m].mean())
    return float(tot / len(q))


def ece_debiased(q, y, n_bins: int = 10, strategy: str = "quantile") -> float:
    """Debiased l2 calibration error (Kumar, Liang & Ma 2019), reported as a square root."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    idx = _bins(q, n_bins, strategy)
    tot = 0.0
    for b in np.unique(idx):
        m = idx == b
        nb = int(m.sum())
        if nb < 2:
            continue
        yb = y[m].mean()
        tot += nb / len(q) * ((q[m].mean() - yb) ** 2 - yb * (1 - yb) / (nb - 1))
    return float(np.sqrt(max(tot, 0.0)))


class Identity:
    name = "raw"

    def fit(self, q, y):
        return self

    def predict(self, q):
        return np.asarray(q, float)


class Temperature:
    """Single-parameter temperature scaling of the score log-odds (Guo et al. 2017)."""
    name = "temperature"

    def __init__(self, prior_sd: float | None = None):
        self.prior_sd = prior_sd  # Gaussian prior on log-temperature gives a regularised fit
        self.T = 1.0

    def fit(self, q, y):
        z, y = logit(_clip(q)), np.asarray(y, float)

        def nll(v):
            s = z * np.exp(-v[0])
            pen = 0.0 if self.prior_sd is None else 0.5 * (v[0] / self.prior_sd) ** 2 / len(z)
            return np.mean(np.logaddexp(0, s) - y * s) + pen

        self.T = float(np.exp(minimize(nll, [0.0], method="L-BFGS-B", bounds=[(-4, 4)]).x[0]))
        return self

    def predict(self, q):
        return expit(logit(_clip(q)) / self.T)


class Platt:
    """Two-parameter logistic recalibration on the score log-odds (Platt 1999)."""
    name = "platt"

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, q, y):
        z, y = logit(_clip(q)), np.asarray(y, float)
        f = lambda v: np.mean(np.logaddexp(0, v[0] * z + v[1]) - y * (v[0] * z + v[1]))
        self.a, self.b = minimize(f, [1.0, 0.0], method="L-BFGS-B").x
        return self

    def predict(self, q):
        return expit(self.a * logit(_clip(q)) + self.b)


class Isotonic:
    """Pool-adjacent-violators isotonic regression (Zadrozny & Elkan 2002)."""
    name = "isotonic"

    def fit(self, q, y):
        q, y = np.asarray(q, float), np.asarray(y, float)
        o = np.argsort(q, kind="mergesort")
        xs, ys = q[o], y[o]
        vals, wts, ends = [], [], []
        for i, v in enumerate(ys):
            vals.append(v); wts.append(1.0); ends.append(i)
            while len(vals) > 1 and vals[-2] > vals[-1]:
                w = wts[-2] + wts[-1]
                vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
                wts[-2] = w; ends[-2] = ends[-1]
                vals.pop(); wts.pop(); ends.pop()
        starts = [0] + [e + 1 for e in ends[:-1]]
        self.x_ = np.array([(xs[s] + xs[e]) / 2 for s, e in zip(starts, ends)])
        self.y_ = np.clip(np.array(vals), EPS, 1 - EPS)
        return self

    def predict(self, q):
        if len(self.x_) == 1:
            return np.full(np.shape(q), self.y_[0])
        return np.interp(np.asarray(q, float), self.x_, self.y_)


class HistogramBinning:
    """Equal-mass histogram binning (Zadrozny & Elkan 2001) with Laplace smoothing."""
    name = "histogram"

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins

    def fit(self, q, y):
        q, y = np.asarray(q, float), np.asarray(y, float)
        self.edges_ = np.unique(np.quantile(q, np.linspace(0, 1, self.n_bins + 1)))
        idx = np.clip(np.searchsorted(self.edges_, q, side="right") - 1, 0, len(self.edges_) - 2)
        self.v_ = np.array([(y[idx == b].sum() + 1) / ((idx == b).sum() + 2) for b in range(len(self.edges_) - 1)])
        return self

    def predict(self, q):
        idx = np.clip(np.searchsorted(self.edges_, np.asarray(q, float), side="right") - 1, 0, len(self.v_) - 1)
        return self.v_[idx]


RECALIBRATORS = {"raw": Identity, "platt": Platt, "temperature": Temperature,
                 "isotonic": Isotonic, "histogram": HistogramBinning}


def cv_select(q, y, candidates=("raw", "temperature"), score=log_loss, k: int = 5, rng=None):
    """Choose a recalibrator by k-fold cross-validated score on the validation sample."""
    rng = np.random.default_rng(rng)
    q, y = np.asarray(q, float), np.asarray(y, float)
    folds = rng.permutation(len(q)) % k
    best, best_s = None, np.inf
    for name in candidates:
        out = np.empty(len(q))
        for f in range(k):
            tr, te = folds != f, folds == f
            out[te] = RECALIBRATORS[name]().fit(q[tr], y[tr]).predict(q[te])
        s = score(out, y)
        if s < best_s - 1e-12:
            best, best_s = name, s
    return best, RECALIBRATORS[best]().fit(q, y)
