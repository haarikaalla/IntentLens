"""Decision-theoretic analyses, simulations and reanalysis of reported IntentLens v2 metrics.

Every number written to results/ and tables/ is computed here. Reported v2 metrics are
copied verbatim from the v2 manuscript tables and labelled as such; simulations are synthetic.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FIG, RES, TAB = ROOT / "figures", ROOT / "results", ROOT / "tables"
for d in (FIG, RES, TAB):
    d.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.dpi": 150})
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
PI = 287 / 441  # help prevalence of the v2 cohort (v2 Table 1)
MAIN = (2.0, 1.0, 0.25, 0.8)  # v2 Table 5 cost setting
OUT = {}

# Reported v2 metrics (verbatim from v2 Tables 4 and 5).
V2_TABLE5 = {"Logistic regression": (.005, .964, .030, .004, .024, .386),
             "Gradient boosting": (.011, .972, .017, .000, .010, .365),
             "GRU": (.036, .957, .007, .035, .008, .393),
             "Temporal Transformer": (.032, .964, .004, .032, .002, .389),
             "Majority": (1.0, 0.0, 0.0, 1.0, 0.0, .698)}
V2_TABLE4 = {"Logistic regression": (.201, .058, .604, .495),
             "Gradient boosting": (.154, .021, .503, .463),
             "GRU": (.036, .058, .478, .482),
             "Temporal Transformer": (.043, .043, .465, .465)}


def risks(p, cfp, cfn, cq, rho):
    p = np.asarray(p, float)
    act, sil = cfp * (1 - p), cfn * p
    ask = cq + (1 - rho) * np.minimum(act, sil)
    return np.stack([sil, ask, act])  # silent, ask, act; argmin keeps silence on ties


def bayes_action(p, *c):
    return np.argmin(risks(p, *c), axis=0)


def bayes_risk(p, *c):
    return risks(p, *c).min(axis=0)


def regions(cfp, cfn, cq, rho):
    t = cfp / (cfp + cfn)
    exists = rho > 0 and rho > cq * (cfp + cfn) / (cfp * cfn)
    lo, hi = (cq / (rho * cfn), 1 - cq / (rho * cfp)) if exists else (None, None)
    return {"t_bin": t, "ask_exists": bool(exists), "ask_lo": lo, "ask_hi": hi,
            "width": hi - lo if exists else 0.0,
            "max_gain": max(0.0, rho * cfp * cfn / (cfp + cfn) - cq)}


def analytic_action(p, cfp, cfn, cq, rho):
    r = regions(cfp, cfn, cq, rho)
    if r["ask_exists"]:
        return np.where(p <= r["ask_lo"], 0, np.where(p < r["ask_hi"], 1, 2))
    return np.where(p <= r["t_bin"], 0, 2)


ACTIONS = ["silent", "ask", "act"]
COST_GRID = [(a, b, q) for a in (.5, 1, 2, 4) for b in (1, 2) for q in (.1, .25, .5)]


# 1. Analytic regions, grid verification and no-information policy on the full cost grid.
def analytic_grid():
    p = np.linspace(0, 1, 10001)
    rows, mism = [], 0
    for rho in (0.5, 0.8):
        for cfp, cfn, cq in COST_GRID:
            c = (cfp, cfn, cq, rho)
            R = risks(p, *c)
            srt = np.sort(R, axis=0)
            nontie = (srt[1] - srt[0]) > 1e-9
            mism += int(np.sum((bayes_action(p, *c) != analytic_action(p, *c)) & nontie))
            r = regions(*c)
            a0 = int(bayes_action(np.array([PI]), *c)[0])
            rows.append({"cfp": cfp, "cfn": cfn, "cq": cq, "rho": rho, **r,
                         "noinfo_action": ACTIONS[a0], "noinfo_cost": float(bayes_risk(np.array([PI]), *c)[0])})
    OUT["grid"] = {"tuples": len(rows), "grid_points": 10001, "nontie_mismatches": mism,
                   "ask_exists": sum(r["ask_exists"] for r in rows),
                   "prior_in_ask": sum(r["noinfo_action"] == "ask" for r in rows)}
    with open(TAB / "grid.tex", "w") as f:
        for r in rows:
            iv = f"({r['ask_lo']:.3f}, {r['ask_hi']:.3f})" if r["ask_exists"] else "--"
            f.write(f"{r['rho']:.1f} & {r['cfp']:g} & {r['cfn']:g} & {r['cq']:g} & {r['t_bin']:.3f} & {iv} & "
                    f"{r['max_gain']:.3f} & {r['noinfo_action']} & {r['noinfo_cost']:.3f} \\\\\n")
    return rows


# 2. Reanalysis of v2 Table 5 against the no-information Bayes policy.
def reanalysis_table5():
    noinfo = float(bayes_risk(np.array([PI]), *MAIN)[0])
    a0 = ACTIONS[int(bayes_action(np.array([PI]), *MAIN)[0])]
    rows = {}
    for m, v in V2_TABLE5.items():
        rows[m] = {"mean_cost": v[5], "delta_vs_noinfo": v[5] - noinfo, "rel": (noinfo - v[5]) / noinfo}
    OUT["table5_reanalysis"] = {"noinfo_cost": noinfo, "noinfo_action": a0, "prevalence": PI, "rows": rows}
    with open(TAB / "reanalysis.tex", "w") as f:
        f.write(f"No-information Bayes policy (always {a0}) & -- & {noinfo:.3f} & 0.000 & 0.0 \\\\\n")
        for m, r in rows.items():
            f.write(f"{m} & {V2_TABLE5[m][1]:.3f} & {r['mean_cost']:.3f} & {r['delta_vs_noinfo']:+.3f} & {100*r['rel']:+.1f} \\\\\n")
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    names = list(rows)
    vals = [rows[n]["mean_cost"] for n in names]
    cols = [C[2] if v < noinfo else C[5] for v in vals]
    ax.barh(names, vals, color=cols)
    ax.axvline(noinfo, color="k", ls="--", lw=1)
    ax.text(noinfo + .005, -0.6, f"no-information policy = {noinfo:.3f}", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(v + .005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Mean offline cost (lower is better)")
    ax.set_xlim(0, .78)
    ax.invert_yaxis()
    fig.savefig(FIG / "fig_reanalysis_noinfo.pdf")
    plt.close(fig)


# 3. Calibration-to-cost bounds from reported v2 ECE values.
def calibration_bounds():
    rows = {}
    for m, (er, es, br, bs) in V2_TABLE4.items():
        rows[m] = {"ece_raw": er, "ece_scaled": es,
                   "bound_raw_main": (MAIN[0] + MAIN[1]) * er, "bound_scaled_main": (MAIN[0] + MAIN[1]) * es,
                   "bound_scaled_unit": 2 * es}
    OUT["calibration_bounds"] = rows
    with open(TAB / "bounds.tex", "w") as f:
        for m, r in rows.items():
            f.write(f"{m} & {r['ece_raw']:.3f} & {r['ece_scaled']:.3f} & {r['bound_raw_main']:.3f} & "
                    f"{r['bound_scaled_main']:.3f} & {r['bound_scaled_unit']:.3f} \\\\\n")


def binormal(d, n, rng, pi=PI):
    y = (rng.random(n) < pi).astype(int)
    s = d * y + rng.standard_normal(n)
    return y, logit(pi) + d * s - d * d / 2  # exact posterior log-odds


# 4. Simulation: excess decision cost versus true calibration error (Theorem 2 check).
def sim_bound():
    rng = np.random.default_rng(2026)
    pts = []
    for d in (0.5, 1.0, 1.5):
        y, lp = binormal(d, 200_000, rng)
        p = expit(lp)
        for T in np.geomspace(0.25, 4, 13):
            for b in np.linspace(-1.5, 1.5, 11):
                q = expit(lp / T + b)
                ece = float(np.mean(np.abs(q - p)))
                for name, c in (("three-action", MAIN), ("binary", (2.0, 1.0, 10.0, 0.0))):
                    a = bayes_action(q, *c)
                    R = risks(p, *c)
                    ex = float(np.mean(R[a, np.arange(len(p))] - R.min(0)))
                    pts.append((d, T, b, name, ece, ex))
    arr = np.array([(p[4], p[5]) for p in pts])
    ratio = arr[:, 1] / np.maximum(3 * arr[:, 0], 1e-12)
    OUT["sim_bound"] = {"configs": len(pts), "max_ratio_excess_to_bound": float(ratio.max()),
                        "violations": int(np.sum(arr[:, 1] > 3 * arr[:, 0] + 1e-9)),
                        "median_ratio": float(np.median(ratio[arr[:, 0] > .01]))}
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, name in zip(axs, ("binary", "three-action")):
        for j, d in enumerate((0.5, 1.0, 1.5)):
            sel = [(e, x) for (dd, T, b, nm, e, x) in pts if dd == d and nm == name]
            e, x = np.array(sel).T
            ax.scatter(e, x, s=6, color=C[j], alpha=.7, label=f"AUROC={norm.cdf(d/np.sqrt(2)):.2f}")
        g = np.linspace(0, .45, 10)
        ax.plot(g, 3 * g, "k--", lw=1, label=r"bound $(c_{FP}+c_{FN})\,\mathrm{ECE}$")
        ax.set_title(name)
        ax.set_xlabel("True calibration error E|q - p|")
        ax.set_ylim(0, .5)
    axs[0].set_ylabel("Excess expected cost")
    axs[0].legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "fig_sim_bound.pdf")
    plt.close(fig)


def fit_temperature(z, y):
    f = lambda lt: np.mean(np.logaddexp(0, z / np.exp(lt)) - y * z / np.exp(lt))
    return float(np.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded").x))


# 5. Simulation: finite-sample temperature scaling can worsen calibrated models.
def sim_temperature():
    rng = np.random.default_rng(2027)
    d = 0.75
    _, lp_pop = binormal(d, 100_000, rng)
    p_pop = expit(lp_pop)
    res = []
    for T0, lab in ((0.5, "overconfident"), (1.0, "calibrated"), (2.0, "underconfident")):
        ece0 = float(np.mean(np.abs(expit(lp_pop / T0) - p_pop)))
        for n in (44, 88, 176, 441, 2000):
            deltas = []
            for _ in range(500):
                y, lp = binormal(d, n, rng)
                tau = fit_temperature(lp / T0, y)
                deltas.append(float(np.mean(np.abs(expit(lp_pop / T0 / tau) - p_pop))) - ece0)
            deltas = np.array(deltas)
            res.append({"start": lab, "T0": T0, "n_val": n, "ece_before": ece0,
                        "median_delta": float(np.median(deltas)), "q10": float(np.quantile(deltas, .1)),
                        "q90": float(np.quantile(deltas, .9)), "p_worse": float(np.mean(deltas > 0))})
    OUT["sim_temperature"] = res
    with open(TAB / "temperature.tex", "w") as f:
        for r in res:
            f.write(f"{r['start']} & {r['n_val']} & {r['ece_before']:.3f} & {r['median_delta']:+.3f} & "
                    f"[{r['q10']:+.3f}, {r['q90']:+.3f}] & {r['p_worse']:.2f} \\\\\n")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, lab in enumerate(("overconfident", "calibrated", "underconfident")):
        rr = [r for r in res if r["start"] == lab]
        ax.plot([r["n_val"] for r in rr], [r["p_worse"] for r in rr], "o-", color=C[j], label=lab)
    ax.axvline(88, color="grey", ls=":", lw=1)
    ax.text(92, .9, "one validation fold", fontsize=7, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("Validation examples used to fit temperature")
    ax.set_ylabel("P(temperature scaling worsens ECE)")
    ax.set_ylim(-.03, 1.03)
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "fig_sim_temperature.pdf")
    plt.close(fig)


def clustered(rng, R, d, su, sv, pi=PI):
    sizes = np.maximum(1, rng.poisson(441 / 95, R))
    rec = np.repeat(np.arange(R), sizes)
    u, v = rng.normal(0, su, R)[rec], rng.normal(0, sv, R)[rec]
    y = (rng.random(len(rec)) < expit(logit(pi) + u)).astype(int)
    s = d * y + v + rng.standard_normal(len(rec))
    return rec, y, expit(logit(pi) + d * s - d * d / 2)


def rec_means(loss, rec):
    """Per-recording mean of each row of `loss` (K x n)."""
    ids, inv = np.unique(rec, return_inverse=True)
    W = np.zeros((len(rec), len(ids)))
    W[np.arange(len(rec)), inv] = 1.0
    W /= W.sum(0, keepdims=True)
    return loss @ W


def crc_threshold(q, y, rec, alpha, level):
    cand = np.r_[np.sort(np.unique(q)), 1.0 + 1e-9]
    L = ((q[None, :] >= cand[:, None]) & (y[None, :] == 0)).astype(float)
    unit = rec_means(L, rec) if level == "recording" else L
    n = unit.shape[1]
    ok = n / (n + 1) * unit.mean(1) + 1 / (n + 1) <= alpha  # monotone in lambda
    return cand[np.argmax(ok)] if ok.any() else cand[-1]


# 6. Simulation: recording-level conformal risk control of the false-intervention rate.
def sim_crc():
    rng = np.random.default_rng(2028)
    res = []
    for setting, su, sv in (("i.i.d.", 0.0, 0.0), ("clustered", 1.0, 0.75)):
        for alpha in (0.05, 0.10, 0.15, 0.20):
            for level in ("example", "recording"):
                fir, firr, recall = [], [], []
                for _ in range(400):
                    rec, y, q = clustered(rng, 95, 1.0, su, sv)
                    perm = rng.permutation(95)
                    cal = np.isin(rec, perm[:38])
                    lam = crc_threshold(q[cal], y[cal], rec[cal], alpha, level)
                    te = ~cal
                    loss = ((q[te] >= lam) & (y[te] == 0)).astype(float)
                    fir.append(loss.mean())
                    firr.append(float(rec_means(loss[None, :], rec[te]).mean()))
                    pos = y[te] == 1
                    recall.append(float(np.mean(q[te][pos] >= lam)) if pos.any() else 0.0)
                res.append({"setting": setting, "alpha": alpha, "level": level,
                            "mean_fir": float(np.mean(fir)), "mean_fir_rec": float(np.mean(firr)),
                            "p_exceed": float(np.mean(np.array(firr) > alpha)),
                            "q90_fir_rec": float(np.quantile(firr, .9)), "help_recall": float(np.mean(recall))})
    OUT["sim_crc"] = res
    with open(TAB / "crc.tex", "w") as f:
        for r in res:
            f.write(f"{r['setting']} & {r['alpha']:.2f} & {r['level']} & {r['mean_fir']:.3f} & "
                    f"{r['mean_fir_rec']:.3f} & {r['q90_fir_rec']:.3f} & {r['p_exceed']:.2f} & {r['help_recall']:.3f} \\\\\n")
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    for ax, setting in zip(axs, ("i.i.d.", "clustered")):
        for j, level in enumerate(("example", "recording")):
            rr = [r for r in res if r["setting"] == setting and r["level"] == level]
            ax.plot([r["alpha"] for r in rr], [r["mean_fir_rec"] for r in rr], "o-", color=C[j], label=f"{level}-level CRC: mean")
            ax.plot([r["alpha"] for r in rr], [r["q90_fir_rec"] for r in rr], "s:", color=C[j], label=f"{level}-level CRC: 90th pct")
        ax.plot([0, .22], [0, .22], "k--", lw=1, label="target $\\alpha$")
        ax.set_title(setting)
        ax.set_xlabel(r"Target false-intervention rate $\alpha$")
    axs[0].set_ylabel("Realised recording-averaged FIR")
    axs[1].legend(fontsize=6.5, frameon=False)
    fig.savefig(FIG / "fig_sim_crc.pdf")
    plt.close(fig)


# 7. Robust policy when the clarification-response probability is only bounded.
def robust_rho():
    cfp, cfn, cq = MAIN[:3]
    p = np.linspace(0, 1, 2001)
    rhos = np.linspace(0, 1, 201)
    out, curves = [], {}
    for lo, hi in ((0.8, 0.8), (0.6, 0.9), (0.3, 0.9), (0.1, 0.9)):
        grid = rhos[(rhos >= lo - 1e-12) & (rhos <= hi + 1e-12)]
        reg = np.stack([risks(p, cfp, cfn, cq, r) - bayes_risk(p, cfp, cfn, cq, r) for r in grid])
        worst = reg.max(0)
        a = np.argmin(worst, axis=0)
        curves[(lo, hi)] = a
        ask = p[a == 1]
        plug = bayes_action(p, cfp, cfn, cq, 0.8)
        plug_reg = np.max(reg[:, plug, np.arange(len(p))], axis=0)
        out.append({"rho_lo": lo, "rho_hi": hi,
                    "ask_interval": [float(ask.min()), float(ask.max())] if len(ask) else None,
                    "minimax_regret": float(worst.min(0).max()),
                    "plugin_rho08_worst_regret": float(plug_reg.max())})
    OUT["robust_rho"] = out
    with open(TAB / "robust.tex", "w") as f:
        for r in out:
            iv = f"[{r['ask_interval'][0]:.3f}, {r['ask_interval'][1]:.3f}]" if r["ask_interval"] else "--"
            f.write(f"[{r['rho_lo']:.1f}, {r['rho_hi']:.1f}] & {iv} & {r['minimax_regret']:.3f} & {r['plugin_rho08_worst_regret']:.3f} \\\\\n")
    fig, ax = plt.subplots(figsize=(6, 2.4))
    for j, ((lo, hi), a) in enumerate(curves.items()):
        ax.step(p, a + 3.4 * j, where="post", color=C[j], label=rf"$\rho\in[{lo},{hi}]$")
    ax.set_yticks([v + 3.4 * j for j in range(4) for v in range(3)])
    ax.set_yticklabels(ACTIONS * 4, fontsize=7)
    ax.axvline(PI, color="grey", ls=":", lw=1)
    ax.text(PI + .01, 12.6, "GUIDE prevalence", fontsize=7, color="grey")
    ax.set_xlabel("Calibrated help probability")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(FIG / "fig_robust_rho.pdf")
    plt.close(fig)


# 8. Existence of a clarification region over (rho, c_Q).
def ask_phase():
    rho = np.linspace(0.01, 1, 400)
    fig, ax = plt.subplots(figsize=(4.6, 3))
    for j, (cfp, cfn) in enumerate(((0.5, 1), (1, 1), (2, 1), (4, 1), (4, 2))):
        ax.plot(rho, rho * cfp * cfn / (cfp + cfn), color=C[j], label=rf"$c_{{FP}}={cfp:g},\ c_{{FN}}={cfn:g}$")
    for cq in (.1, .25, .5):
        ax.axhline(cq, color="grey", lw=.6, ls=":")
    ax.plot([MAIN[3]], [MAIN[2]], "k*", ms=9, label="reported setting")
    ax.set_xlabel(r"Clarification response probability $\rho$")
    ax.set_ylabel(r"Maximum useful question cost $c_Q$")
    ax.text(0.03, 1.2, "ask region exists below each curve", fontsize=7)
    ax.set_ylim(0, 1.4)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.savefig(FIG / "fig_ask_phase.pdf")
    plt.close(fig)


# 9. Prior shift: where the action boundaries move in source-probability space.
def prior_shift():
    pt = np.linspace(0.2, 0.9, 141)
    r = regions(*MAIN)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    vals = {}
    for j, (name, t) in enumerate((("silent/ask", r["ask_lo"]), ("binary threshold", r["t_bin"]), ("ask/act", r["ask_hi"]))):
        w1, w0 = pt / PI, (1 - pt) / (1 - PI)
        qs = t * w0 / (w1 * (1 - t) + w0 * t)
        vals[name] = qs
        ax.plot(pt, qs, color=C[j], label=name)
    ax.axvline(PI, color="grey", ls=":", lw=1)
    ax.set_xlabel("Help prevalence in deployment application")
    ax.set_ylabel("Boundary on source-calibrated q")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "fig_prior_shift.pdf")
    plt.close(fig)
    i3, i8 = np.argmin(np.abs(pt - .3)), np.argmin(np.abs(pt - .8))
    OUT["prior_shift"] = {k: {"pi_t=0.30": float(v[i3]), "pi_t=0.80": float(v[i8])} for k, v in vals.items()}


# 10. Cost frontier of perfectly calibrated binormal predictors.
def cost_frontier():
    rng = np.random.default_rng(2029)
    ds = np.linspace(0, 3, 31)
    auc = norm.cdf(ds / np.sqrt(2))
    cost = []
    for d in ds:
        _, lp = binormal(d, 400_000, rng)
        cost.append(float(np.mean(bayes_risk(expit(lp), *MAIN))))
    cost = np.array(cost)
    noinfo = OUT["table5_reanalysis"]["noinfo_cost"]
    gb = V2_TABLE5["Gradient boosting"][5]
    implied = float(np.interp(-gb, -cost, auc))
    OUT["frontier"] = {"auc": auc.tolist(), "cost": cost.tolist(), "implied_auc_gb": implied,
                       "cost_auc_0.70": float(np.interp(0.70, auc, cost)), "cost_auc_0.80": float(np.interp(0.80, auc, cost))}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(auc, cost, "k-", label="calibrated binormal predictor")
    ax.axhline(noinfo, color="grey", ls="--", lw=1, label="no-information policy")
    for j, m in enumerate(("Gradient boosting", "Logistic regression", "GRU", "Temporal Transformer")):
        ax.axhline(V2_TABLE5[m][5], color=C[j], lw=.8, ls=":", label=f"reported {m}")
    ax.plot([implied], [gb], "o", color=C[0])
    ax.set_xlabel("AUROC")
    ax.set_ylabel("Expected cost at reported setting")
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(FIG / "fig_cost_frontier.pdf")
    plt.close(fig)


def decision_regions_figure():
    p = np.linspace(0, 1, 2001)
    settings = [(1, 1, .1, .8), (2, 1, .25, .8), (4, 1, .5, .5), (4, 2, .1, .8), (.5, 1, .25, .8)]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    for j, c in enumerate(settings):
        ax.step(p, bayes_action(p, *c) + 3.4 * j, where="post", color=C[j],
                label=rf"$c_{{FP}}={c[0]:g}, c_{{FN}}={c[1]:g}, c_Q={c[2]:g}, \rho={c[3]:g}$")
    ax.set_yticks([v + 3.4 * j for j in range(len(settings)) for v in range(3)])
    ax.set_yticklabels(ACTIONS * len(settings), fontsize=6)
    ax.axvline(PI, color="grey", ls=":", lw=1)
    ax.set_xlabel("Calibrated help probability")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(FIG / "fig_regions.pdf")
    plt.close(fig)


def architecture_figure():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [(0.1, "GUI frames\n8 chronological\nno audio/transcript", "#DCEAF7"),
             (2.05, "Representation\nthumbnail | SigLIP\n(frozen)", "#E2F0D9"),
             (4.0, "Predictors\nbehaviour | intent | help\nrecording-grouped CV", "#FFF2CC"),
             (5.95, "Calibration\nfold-local temperature\n+ cost-bound audit", "#FBE5D6"),
             (7.9, "Decision layer\nanalytic regions\nrobust-$\\rho$ | CRC", "#E4DFEC")]
    for x, t, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.5), 1.85, 1.3, boxstyle="round,pad=0.04", fc=col, ec="#444"))
        ax.text(x + .925, 2.15, t, ha="center", va="center", fontsize=7)
    for x in (1.95, 3.9, 5.85, 7.8):
        ax.annotate("", (x + .1, 2.15), (x - .02, 2.15), arrowprops=dict(arrowstyle="->"))
    ax.text(5.0, 0.95, "New in this work: Theorem 1 (closed-form ask region)  |  Theorem 2 (calibration-to-cost bound)  |"
            "\nno-information baseline audit  |  minimax-regret policy over $\\rho$  |  recording-level conformal risk control",
            ha="center", fontsize=7, color="#7A1F1F")
    ax.text(9.75, 1.3, "silent | ask | act", ha="right", fontsize=7.5, weight="bold")
    fig.savefig(FIG / "fig_architecture.pdf")
    plt.close(fig)


def extract_v2_figures(pdf):
    import pymupdf
    doc = pymupdf.open(pdf)
    want = {33: "v2_macro_f1_ci", 39: "v2_confusion", 41: "v2_feature_sets", 46: "v2_temporal_ablation",
            48: "v2_app_heldout", 53: "v2_reliability", 55: "v2_coverage_risk", 66: "v2_error_strips"}
    got = []
    for xref, name in want.items():
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n - pix.alpha >= 4:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        pix.save(str(FIG / f"{name}.png"))
        got.append(name)
    OUT["extracted_v2_figures"] = got


if __name__ == "__main__":
    import sys
    analytic_grid()
    reanalysis_table5()
    calibration_bounds()
    sim_bound()
    sim_temperature()
    sim_crc()
    robust_rho()
    ask_phase()
    prior_shift()
    cost_frontier()
    decision_regions_figure()
    architecture_figure()
    if len(sys.argv) > 1:
        extract_v2_figures(sys.argv[1])
    OUT["main_setting_regions"] = regions(*MAIN)
    (RES / "analysis_results.json").write_text(json.dumps(OUT, indent=2))
    print(json.dumps({k: v for k, v in OUT.items() if k not in ("frontier",)}, indent=1)[:6000])
    print("implied_auc_gb", OUT["frontier"]["implied_auc_gb"], OUT["frontier"]["cost_auc_0.70"], OUT["frontier"]["cost_auc_0.80"])
