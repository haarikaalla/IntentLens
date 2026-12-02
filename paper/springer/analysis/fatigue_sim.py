"""Fatigue-aware and budgeted clarification: structure, budgets and the always-ask condition."""
import numpy as np
from scipy.stats import norm

from askwhen import Costs, regions
from askwhen.fatigue import (Fatigue, always_ask_threshold, binary_risk, budgeted_lp, budgeted_policy,
                             lagrangian_interval, periodic_cost, simulate, solve_dp)
from common import C, LS, MAIN, MARK, OUT, PI, TAB, calibrated_binormal_p, num, plt, save

D70 = np.sqrt(2) * norm.ppf(0.70)


def atoms(n=400, seed=2035):
    p = np.sort(calibrated_binormal_p(D70, 200_000, np.random.default_rng(seed)))
    return np.quantile(p, (np.arange(n) + 0.5) / n)


def structure():
    ps = atoms()
    fat = Fatigue(beta=1.0, gamma=0.8, eta=0.1)
    sol = solve_dp(MAIN, fat, ps, discount=0.99, n_grid=401)
    fs = sol.f_grid
    stat = regions(MAIN)
    my, dp = [], []
    for f in fs:
        cf, rf = float(fat.cost(MAIN, f)), float(fat.rho(MAIN, f))
        my.append((cf / (rf * MAIN.c_fn), 1 - cf / (rf * MAIN.c_fp)) if rf * MAIN.b_max > cf else (np.nan, np.nan))
        iv = sol.interval(f, MAIN)
        dp.append(iv if iv else (np.nan, np.nan))
    my, dp = np.array(my), np.array(dp)
    ok = ~np.isnan(dp[:, 0])
    nested_dp_in_my = bool(np.all((dp[ok, 0] >= my[ok, 0] - 1e-9) & (dp[ok, 1] <= my[ok, 1] + 1e-9)))
    nested_my_in_static = bool(np.all((my[~np.isnan(my[:, 0]), 0] >= stat.lower - 1e-9)))
    mono_v = bool(np.all(np.diff(sol.V) >= -1e-9))
    w = np.where(ok, dp[:, 1] - dp[:, 0], 0.0)
    mono_width = bool(np.all(np.diff(w) <= 1e-9))
    OUT["fatigue_structure"] = {"nested_dp_in_myopic": nested_dp_in_my, "nested_myopic_in_static": nested_my_in_static,
                                "V_monotone": mono_v, "dp_width_nonincreasing_in_f": mono_width,
                                "dp_interval_f0": dp[0].tolist(), "iterations": sol.iterations}
    num("FatDpLoZero", dp[0, 0])
    num("FatDpHiZero", dp[0, 1])
    fstop = fs[np.argmax(~ok)] if (~ok).any() else np.nan
    OUT["fatigue_structure"]["f_stop"] = float(fstop)
    num("FatStopF", fstop, "{:.2f}")

    # budget: Lagrangian intervals and the two-policy mixture on a 10-atom (histogram-binned) model
    p = np.sort(calibrated_binormal_p(D70, 200_000, np.random.default_rng(2036)))
    bins = np.array_split(p, 10)
    a10, w10 = np.array([b.mean() for b in bins]), np.array([len(b) for b in bins], float)
    w10 /= w10.sum()
    kap = np.linspace(0, 1, 101)
    mix = np.array([budgeted_policy(MAIN, a10, w10, k)["cost"] for k in kap])
    lp = np.array([budgeted_lp(MAIN, a10, w10, k) for k in kap])
    gain = MAIN.rho * binary_risk(a10, MAIN) - MAIN.c_q
    order = np.argsort(-gain)
    det = []
    for k in kap:
        cum = np.cumsum(w10[order])
        take = order[(cum <= k + 1e-12) & (gain[order] > 0)]
        det.append(float((w10 * binary_risk(a10, MAIN)).sum() - (w10[take] * gain[take]).sum()))
    det = np.array(det)
    OUT["budget"] = {"max_abs_mix_minus_lp": float(np.max(np.abs(mix - lp))),
                     "max_det_minus_mix": float(np.max(det - mix))}
    num("BudgetLpGap", float(np.max(np.abs(mix - lp))), "{:.1e}")
    num("BudgetDetGap", float(np.max(det - mix)))
    k30 = budgeted_policy(MAIN, a10, w10, 0.30)
    num("BudgetThirtyLambda", k30["lambda"])
    num("BudgetThirtyTheta", k30["theta"], "{:.2f}")

    lams = np.linspace(0, 0.3, 121)
    ivs = np.array([lagrangian_interval(MAIN, l) or (np.nan, np.nan) for l in lams])
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax = axs[0]
    ax.fill_between(fs, stat.lower, stat.upper, color=C[4], alpha=.25, label="static (Thm 1)")
    ax.plot(fs, my[:, 0], color=C[1], ls="--", label="myopic fatigue")
    ax.plot(fs, my[:, 1], color=C[1], ls="--")
    ax.plot(fs, dp[:, 0], color=C[5], lw=1.6, label="fatigue-optimal (DP)")
    ax.plot(fs, dp[:, 1], color=C[5], lw=1.6)
    ax.axhline(PI, color="k", ls=":", lw=1)
    ax.set_xlabel("Fatigue state $f$")
    ax.set_ylabel("Ask interval on $p$")
    ax.set_ylim(0, 1)
    ax.set_title("(a) ask interval vs fatigue")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax = axs[1]
    ax.plot(lams, ivs[:, 0], color=C[0], label=r"lower $\ell(\lambda)$")
    ax.plot(lams, ivs[:, 1], color=C[2], ls="--", label=r"upper $u(\lambda)$")
    ax.set_xlabel(r"Shadow price of attention $\lambda$")
    ax.set_title("(b) Lagrangian ask interval")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6.5)
    ax = axs[2]
    ax.plot(kap, det, color=C[1], ls="--", drawstyle="steps-post", label="best deterministic")
    ax.plot(kap, mix, color=C[0], lw=1.4, label="two-policy mixture")
    ax.plot(kap[::10], lp[::10], "k.", ms=4, label="LP optimum")
    ax.set_xlabel(r"Ask-rate budget $\kappa$")
    ax.set_ylabel("Expected cost")
    ax.set_title("(c) budgeted optimum")
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, "fig_fatigue_structure")


def always_ask_phase():
    gamma = 0.7
    betas = np.linspace(0, 2, 33)
    rhos = np.linspace(0.3, 1.0, 36)
    Bpi = float(binary_risk(PI, MAIN))
    dp_always = np.zeros((len(rhos), len(betas)), bool)
    pred = np.zeros_like(dp_always)
    for i, r in enumerate(rhos):
        c = Costs(MAIN.c_fp, MAIN.c_fn, MAIN.c_q, r)
        for j, b in enumerate(betas):
            fat = Fatigue(beta=b, gamma=gamma)
            sol = solve_dp(c, fat, [PI], discount=0.995, n_grid=301)
            f, asks = 0.0, []
            for t in range(600):
                a = bool(sol.ask(PI, f, c)[0])
                asks.append(a)
                f = gamma * (f + a)
            dp_always[i, j] = all(asks[100:])
            pred[i, j] = r * Bpi >= always_ask_threshold(c, fat)
    agree = float(np.mean(dp_always == pred))
    OUT["always_ask"] = {"agreement": agree, "gamma": gamma, "cells": int(dp_always.size)}
    num("AlwaysAgree", 100 * agree, "{:.1f}")
    num("AlwaysCells", int(dp_always.size), "{:d}")
    # periodic check of the closed form for a single cell
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.contourf(betas, rhos, dp_always.astype(float), levels=[-0.5, 0.5, 1.5], colors=[C[4], C[1]], alpha=.55)
    bb = np.linspace(0, 2, 200)
    thr = MAIN.c_q * (1 + bb * gamma * (2 + gamma) / (1 - gamma ** 2)) / Bpi
    ax.plot(bb, thr, "k--", lw=1.2, label=r"$\rho B(\pi)=c_0[1+\beta\gamma(2+\gamma)/(1-\gamma^2)]$")
    ax.axhline(MAIN.c_q / Bpi, color=C[5], ls=":", lw=1.2, label=r"no-fatigue condition $\rho B(\pi)=c_0$")
    ax.set_ylim(rhos[0], rhos[-1])
    ax.set_xlabel(r"Fatigue sensitivity $\beta$ ($\gamma$=0.7)")
    ax.set_ylabel(r"Response probability $\rho$")
    ax.annotate("always ask optimal", xy=(0.08, 0.9), xytext=(0.55, 0.93), fontsize=7,
                arrowprops=dict(arrowstyle="->", lw=.7))
    ax.text(1.0, 0.62, "ask intermittently", fontsize=7)
    ax.text(1.0, 0.33, "never ask", fontsize=7)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    save(fig, "fig_always_ask")


def policy_table():
    rng = np.random.default_rng(2037)
    stream_model = calibrated_binormal_p(D70, 20_000, rng)
    ps = atoms()
    stat = regions(MAIN)
    rows = []
    for beta, gamma, eta in ((0.0, 0.0, 0.0), (0.5, 0.7, 0.0), (1.0, 0.8, 0.0), (1.0, 0.8, 0.2)):
        fat = Fatigue(beta, gamma, eta)
        for label, stream, atoms_ in (("no information", np.full(20_000, PI), [PI]), ("AUROC 0.70", stream_model, ps)):
            sol = solve_dp(MAIN, fat, atoms_, discount=0.99, n_grid=301)
            pol = {"always ask": lambda p, f: True,
                   "never ask": lambda p, f: False,
                   "static Thm 1": lambda p, f: stat.ask_exists and stat.lower < p < stat.upper,
                   "myopic fatigue": lambda p, f: fat.rho(MAIN, f) * binary_risk(p, MAIN) > fat.cost(MAIN, f),
                   "fatigue DP": lambda p, f: bool(sol.ask(p, f, MAIN)[0])}
            for name, fn in pol.items():
                s = simulate(fn, MAIN, fat, stream)
                rows.append({"beta": beta, "gamma": gamma, "eta": eta, "predictor": label, "policy": name, **s})
    OUT["fatigue_policies"] = rows
    with open(TAB / "fatigue.tex", "w") as f:
        for (beta, gamma, eta) in ((0.0, 0.0, 0.0), (0.5, 0.7, 0.0), (1.0, 0.8, 0.0), (1.0, 0.8, 0.2)):
            for label in ("no information", "AUROC 0.70"):
                sel = [r for r in rows if (r["beta"], r["gamma"], r["eta"], r["predictor"]) == (beta, gamma, eta, label)]
                best = min(r["cost"] for r in sel)
                cells = []
                for name in ("always ask", "never ask", "static Thm 1", "myopic fatigue", "fatigue DP"):
                    r = next(x for x in sel if x["policy"] == name)
                    v = f"{r['cost']:.3f}"
                    v = f"\\textbf{{{v}}}" if r["cost"] <= best + 5e-4 else v
                    cells.append(f"{v} ({r['ask_rate']:.2f})")
                f.write(f"{beta:g} & {gamma:g} & {eta:g} & {'none' if label == 'no information' else 'AUC .70'} & "
                        + " & ".join(cells) + " \\\\\n")
    g = {(r["beta"], r["gamma"], r["eta"], r["predictor"], r["policy"]): r for r in rows}
    num("FatAlwaysCostB", g[(1.0, 0.8, 0.0, "no information", "always ask")]["cost"])
    num("FatDpCostB", g[(1.0, 0.8, 0.0, "no information", "fatigue DP")]["cost"])
    num("FatDpRateB", g[(1.0, 0.8, 0.0, "no information", "fatigue DP")]["ask_rate"], "{:.2f}")
    num("FatStaticCostM", g[(1.0, 0.8, 0.2, "AUROC 0.70", "static Thm 1")]["cost"])
    num("FatDpCostM", g[(1.0, 0.8, 0.2, "AUROC 0.70", "fatigue DP")]["cost"])
    num("FatDpRateM", g[(1.0, 0.8, 0.2, "AUROC 0.70", "fatigue DP")]["ask_rate"], "{:.2f}")
    num("FatStaticRateM", g[(1.0, 0.8, 0.2, "AUROC 0.70", "static Thm 1")]["ask_rate"], "{:.2f}")
    dp_best = all(g[k[:4] + ("fatigue DP",)]["cost"] <= min(g[k[:4] + (p,)]["cost"] for p in
                  ("always ask", "never ask", "static Thm 1", "myopic fatigue")) + 1e-3 for k in g)
    OUT["fatigue_dp_best_within_1e-3"] = dp_best


def run():
    structure()
    always_ask_phase()
    policy_table()
