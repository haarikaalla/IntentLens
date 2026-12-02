"""Decision geometry: Theorem 1 grid, regions, robust rho, label shift and value of information."""
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import norm

from askwhen import (ACTIONS, Costs, analytic_action, bayes_action, bayes_risk, label_shift_boundary,
                     minimax_regret_action, no_information, regions, voi_decomposition)
from common import C, MAIN, OUT, PI, TAB, binormal, num, plt, save
from scipy.special import expit

ACOL = {0: C[4], 1: C[1], 2: C[5]}
AHATCH = {0: "", 1: "///", 2: "xx"}
COST_GRID = [(a, b, q) for a in (.5, 1, 2, 4) for b in (1, 2) for q in (.1, .25, .5)]


def analytic_grid():
    p = np.linspace(0, 1, 10001)
    rows, mism = [], 0
    for rho in (0.5, 0.8):
        for cfp, cfn, cq in COST_GRID:
            c = Costs(cfp, cfn, cq, rho)
            R = np.stack([cfn * p, cq + (1 - rho) * np.minimum(cfn * p, cfp * (1 - p)), cfp * (1 - p)])
            srt = np.sort(R, axis=0)
            nontie = (srt[1] - srt[0]) > 1e-9
            mism += int(np.sum((bayes_action(p, c) != analytic_action(p, c)) & nontie))
            r = regions(c)
            a0, j0 = no_information(PI, c)
            rows.append(dict(cfp=cfp, cfn=cfn, cq=cq, rho=rho, t=r.t, ex=r.ask_exists, lo=r.lower, hi=r.upper,
                             gain=r.max_gain, a0=a0, j0=j0))
    OUT["grid"] = {"tuples": len(rows), "nontie_mismatches": mism, "ask_exists": sum(r["ex"] for r in rows),
                   "prior_in_ask": sum(r["a0"] == "ask" for r in rows)}
    num("GridTuples", len(rows), "{:d}")
    num("GridMismatch", mism, "{:d}")
    num("GridAskExists", OUT["grid"]["ask_exists"], "{:d}")
    num("GridPriorAsk", OUT["grid"]["prior_in_ask"], "{:d}")

    def line(r):
        iv = f"({r['lo']:.3f}, {r['hi']:.3f})" if r["ex"] else "--"
        return (f"{r['rho']:.1f} & {r['cfp']:g} & {r['cfn']:g} & {r['cq']:g} & {r['t']:.3f} & {iv} & "
                f"{r['gain']:.3f} & {r['a0']} & {r['j0']:.3f} \\\\\n")
    (TAB / "grid_full.tex").write_text("".join(line(r) for r in rows))
    (TAB / "grid.tex").write_text("".join(line(r) for r in rows if r["rho"] == 0.8 and r["cfn"] == 1))
    r = regions(MAIN)
    num("MainLo", r.lower)
    num("MainHi", r.upper)
    num("MainT", r.t)
    a0, j0 = no_information(PI, MAIN)
    num("NoinfoCost", j0)
    num("Prevalence", PI)
    num("AskThreshold", MAIN.c_q * (MAIN.c_fp + MAIN.c_fn) / (MAIN.c_fp * MAIN.c_fn))


def _bars(ax, p, actions_rows, labels):
    for j, a in enumerate(actions_rows):
        edges = np.r_[0, np.flatnonzero(np.diff(a)) + 1, len(a)]
        for s, e in zip(edges[:-1], edges[1:]):
            k = int(a[s])
            ax.barh(j, p[min(e, len(p) - 1)] - p[s], left=p[s], height=0.62, color=ACOL[k], hatch=AHATCH[k],
                    edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(PI, color="k", ls=":", lw=1)
    ax.legend(handles=[Patch(facecolor=ACOL[k], hatch=AHATCH[k], edgecolor="white", label=ACTIONS[k]) for k in range(3)],
              ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)


def regions_figure():
    p = np.linspace(0, 1, 2001)
    settings = [(1, 1, .1, .8), (2, 1, .25, .8), (4, 1, .5, .5), (4, 2, .1, .8), (.5, 1, .25, .8)]
    labels = [rf"$c_{{FP}}$={a:g}, $c_{{FN}}$={b:g}, $c_Q$={q:g}, $\rho$={r:g}" for a, b, q, r in settings]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    _bars(ax, p, [bayes_action(p, Costs(*s)) for s in settings], labels)
    ax.set_xlabel("Calibrated help probability $p$ (dotted line: cohort base rate)")
    save(fig, "fig_regions")


def ask_phase():
    rho = np.linspace(0.0, 1, 400)
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for j, (cfp, cfn) in enumerate(((0.5, 1), (1, 1), (2, 1), (4, 1), (4, 2))):
        ax.plot(rho, rho * cfp * cfn / (cfp + cfn), color=C[j], ls=["-", "--", "-.", ":", "-"][j], lw=1.4,
                label=rf"$c_{{FP}}$={cfp:g}, $c_{{FN}}$={cfn:g}")
    for cq in (.1, .25, .5):
        ax.axhline(cq, color="grey", lw=.6, ls=":")
        ax.text(0.005, cq + 0.012, rf"$c_Q$={cq:g}", fontsize=6.5, color="grey")
    ax.plot([MAIN.rho], [MAIN.c_q], "k*", ms=9, label="reported setting")
    ax.set_xlabel(r"Clarification response probability $\rho$")
    ax.set_ylabel(r"Largest useful question cost")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.4)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, title="ask region exists\nbelow each curve",
              title_fontsize=7)
    save(fig, "fig_ask_phase")


def robust_rho():
    cfp, cfn, cq = MAIN.c_fp, MAIN.c_fn, MAIN.c_q
    p = np.linspace(0, 1, 2001)
    rows, acts = [], []
    for lo, hi in ((0.8, 0.8), (0.6, 0.9), (0.3, 0.9), (0.1, 0.9)):
        a, worst = minimax_regret_action(p, cfp, cfn, cq, lo, hi)
        grid = np.linspace(lo, hi, 201) if hi > lo else np.array([lo])
        plug = bayes_action(p, Costs(cfp, cfn, cq, 0.8))
        reg = np.stack([np.stack([cfn * p, cq + (1 - r) * np.minimum(cfn * p, cfp * (1 - p)), cfp * (1 - p)])
                        - bayes_risk(p, Costs(cfp, cfn, cq, r)) for r in grid])
        plug_reg = reg[:, plug, np.arange(len(p))].max(0)
        ask = p[a == 1]
        rows.append(dict(lo=lo, hi=hi, ask=[float(ask.min()), float(ask.max())] if len(ask) else None,
                         mm=float(worst.max()), plug=float(plug_reg.max())))
        acts.append(a)
    OUT["robust_rho"] = rows
    with open(TAB / "robust.tex", "w") as f:
        for r in rows:
            iv = f"[{r['ask'][0]:.3f}, {r['ask'][1]:.3f}]" if r["ask"] else "--"
            f.write(f"$[{r['lo']:.1f}, {r['hi']:.1f}]$ & {iv} & {r['mm']:.3f} & {r['plug']:.3f} \\\\\n")
    num("RobustWideLo", rows[-1]["ask"][0])
    num("RobustWideHi", rows[-1]["ask"][1])
    num("RobustWideRegret", rows[-1]["mm"])
    num("RobustWidePlug", rows[-1]["plug"])
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    _bars(ax, p, acts, [rf"$\rho\in[{r['lo']:.1f},{r['hi']:.1f}]$" for r in rows])
    ax.set_xlabel("Calibrated help probability $p$")
    save(fig, "fig_robust_rho")


def prior_shift():
    pt = np.linspace(0.2, 0.9, 141)
    r = regions(MAIN)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    vals = {}
    for j, (name, t) in enumerate((("silent/ask boundary", r.lower), ("binary threshold $t$", r.t),
                                   ("ask/act boundary", r.upper))):
        vals[name] = label_shift_boundary(t, PI, pt)
        ax.plot(pt, vals[name], color=C[j], ls=["-", "--", "-."][j], label=name)
    ax.axvline(PI, color="grey", ls=":", lw=1)
    ax.set_xlabel("Help prevalence in deployment application")
    ax.set_ylabel("Boundary on source-calibrated score")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "fig_prior_shift")
    lo30 = float(label_shift_boundary(r.lower, PI, 0.30))
    hi30 = float(label_shift_boundary(r.upper, PI, 0.30))
    lo80 = float(label_shift_boundary(r.lower, PI, 0.80))
    OUT["prior_shift"] = {"lo_0.30": lo30, "hi_0.30": hi30, "lo_0.80": lo80}
    num("ShiftLoThirty", lo30)
    num("ShiftHiThirty", hi30)
    num("ShiftLoEighty", lo80)


def voi():
    """Value-of-information decomposition for calibrated binormal predictors (Proposition VOI)."""
    rng = np.random.default_rng(2030)
    aucs = np.linspace(0.5, 0.95, 19)
    terms, tot = [], []
    for a in aucs:
        d = np.sqrt(2) * norm.ppf(a)
        q = expit(binormal(d, 400_000, rng)[1])
        dec = voi_decomposition(q, PI, MAIN)
        terms.append(dec["terms"])
        tot.append(dec["voi"])
    terms = np.array(terms)
    OUT["voi"] = {"auc": aucs, "terms": terms, "total": tot}
    _, j0 = no_information(PI, MAIN)
    i60 = int(np.argmin(np.abs(aucs - 0.6)))
    i70 = int(np.argmin(np.abs(aucs - 0.7)))
    num("VoiSixty", tot[i60])
    num("VoiSeventy", tot[i70])
    num("VoiSixtyShareT", 100 * terms[i60, 1] / tot[i60], "{:.0f}")
    num("VoiSeventyShareT", 100 * terms[i70, 1] / tot[i70], "{:.0f}")
    num("KinkL", MAIN.rho * MAIN.c_fn)
    num("KinkT", (1 - MAIN.rho) * (MAIN.c_fp + MAIN.c_fn))
    num("KinkU", MAIN.rho * MAIN.c_fp)

    # relative VOI over (rho, c_Q) for two discrimination levels
    rhos, cqs = np.linspace(0.05, 1, 40), np.linspace(0.0, 0.7, 36)
    maps = {}
    for a in (0.6, 0.7):
        d = np.sqrt(2) * norm.ppf(a)
        q = expit(binormal(d, 100_000, np.random.default_rng(2031))[1])
        M = np.zeros((len(rhos), len(cqs)))
        for i, r in enumerate(rhos):
            for j, cq in enumerate(cqs):
                c = Costs(2.0, 1.0, cq, r)
                M[i, j] = voi_decomposition(q, PI, c)["voi"] / max(no_information(PI, c)[1], 1e-12)
        maps[a] = M
    OUT["voi_map"] = {"rho": rhos, "cq": cqs, "maps": {str(k): v for k, v in maps.items()}}
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.2, 1, 1], "wspace": 0.45})
    lab = [r"boundary $\ell$ (silent/ask)", r"threshold $t$ (fallback switch)", r"boundary $u$ (ask/act)"]
    axs[0].stackplot(aucs, terms.T, colors=[C[4], C[1], C[5]], labels=lab, alpha=.9)
    axs[0].axhline(0.380 - 0.365, color="k", ls="--", lw=1)
    axs[0].text(0.505, 0.380 - 0.365 + 0.004, "best reported gain (0.015)", fontsize=6.5)
    axs[0].set_xlabel("AUROC of a calibrated predictor")
    axs[0].set_ylabel(r"Value over always-ask")
    axs[0].set_title("(a) decomposition by boundary")
    axs[0].legend(loc="upper left", frameon=False, fontsize=6.3)
    for ax, a, lab in zip(axs[1:], (0.6, 0.7), ("(b)", "(c)")):
        im = ax.pcolormesh(cqs, rhos, 100 * maps[a], cmap="cividis", vmin=0, vmax=60, shading="auto", rasterized=True)
        cs = ax.contour(cqs, rhos, 100 * maps[a], levels=[5, 10, 20], colors="w", linewidths=.7)
        ax.clabel(cs, fmt="%d%%", fontsize=6)
        ax.plot([MAIN.c_q], [MAIN.rho], "w*", ms=8, mec="k")
        ax.set_title(f"{lab} AUROC {a:.2f}")
        ax.set_xlabel(r"Question cost $c_Q$")
        ax.set_ylabel(r"Response probability $\rho$", labelpad=1)
    fig.colorbar(im, ax=axs[1:], label="% of $J(\\pi)$ saved", shrink=.9)
    save(fig, "fig_voi")
    i = int(np.argmin(np.abs(rhos - 0.8)))
    j = int(np.argmin(np.abs(cqs - 0.25)))
    num("VoiRelSixtyMain", 100 * maps[0.6][i, j], "{:.1f}")
    num("VoiRelSeventyMain", 100 * maps[0.7][i, j], "{:.1f}")


def run():
    analytic_grid()
    regions_figure()
    ask_phase()
    robust_rho()
    prior_shift()
    voi()
