"""Group-level conformal risk control (expected) and Learn-then-Test (high probability)."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def group_means(loss: np.ndarray, groups) -> np.ndarray:
    """Per-group mean of each row of ``loss`` (K x n) -> (K x G)."""
    loss = np.atleast_2d(loss)
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    out = np.zeros((loss.shape[0], G))
    np.add.at(out.T, inv, loss.T)
    return out / np.bincount(inv, minlength=G)[None, :]


def nested_group_means(loss: np.ndarray, recordings, participants) -> np.ndarray:
    """Average within recordings, then across each participant's recordings."""
    rec_ids, inv = np.unique(recordings, return_inverse=True)
    part_of_rec = np.empty(len(rec_ids), dtype=np.asarray(participants).dtype)
    part_of_rec[inv] = np.asarray(participants)
    return group_means(group_means(loss, recordings), part_of_rec)


def candidate_thresholds(q) -> np.ndarray:
    return np.r_[np.sort(np.unique(q)), 1.0 + 1e-9]


def intervention_losses(q, y, lambdas):
    """False-intervention and missed-help indicators for 'intervene iff q >= lambda'."""
    q, y = np.asarray(q, float), np.asarray(y)
    act = q[None, :] >= np.asarray(lambdas)[:, None]
    return (act & (y[None, :] == 0)).astype(float), (~act & (y[None, :] == 1)).astype(float)


def crc_threshold(unit_loss: np.ndarray, lambdas, alpha: float, B: float = 1.0):
    """Smallest lambda whose CRC-adjusted risk is <= alpha (loss non-increasing in lambda)."""
    n = unit_loss.shape[1]
    ok = n / (n + 1) * unit_loss.mean(axis=1) + B / (n + 1) <= alpha
    suffix = np.logical_and.accumulate(ok[::-1])[::-1]
    return lambdas[int(np.argmax(suffix))] if suffix.any() else lambdas[-1]


def hb_pvalue(risk_hat, n: int, alpha: float):
    """Hoeffding-Bentkus p-value for H0: risk > alpha with [0,1] losses (Bates et al. 2021)."""
    risk_hat = np.asarray(risk_hat, float)
    hoeff = np.exp(-2 * n * np.clip(alpha - risk_hat, 0, None) ** 2)
    bent = np.e * binom.cdf(np.ceil(n * risk_hat), n, alpha)
    return np.minimum(1.0, np.minimum(hoeff, bent))


def ltt_threshold(unit_loss: np.ndarray, lambdas, alpha: float, delta: float):
    """Learn-then-Test with fixed-sequence testing from the most conservative lambda.

    Returns the smallest lambda certified so that P(risk(lambda_hat) > alpha) <= delta,
    assuming i.i.d. calibration units and a loss non-increasing in lambda.
    """
    n = unit_loss.shape[1]
    p = hb_pvalue(unit_loss.mean(axis=1), n, alpha)
    chosen = lambdas[-1]
    for i in range(len(lambdas) - 1, -1, -1):
        if p[i] <= delta:
            chosen = lambdas[i]
        else:
            break
    return chosen


def joint_ltt(fi_loss: np.ndarray, mh_loss: np.ndarray, lambdas, alpha_fi: float, alpha_mh: float, delta: float):
    """Certify lambdas with both false-intervention and missed-help risk below targets.

    Uses p = max(p_FI, p_MH) per lambda and Bonferroni across the grid. Returns the
    boolean mask of certified lambdas (possibly empty).
    """
    n = fi_loss.shape[1]
    p = np.maximum(hb_pvalue(fi_loss.mean(1), n, alpha_fi), hb_pvalue(mh_loss.mean(1), n, alpha_mh))
    return p <= delta / len(lambdas)
