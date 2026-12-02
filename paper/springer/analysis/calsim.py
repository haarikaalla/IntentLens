"""Calibration simulations: nested calibration-to-cost bounds and when recalibration helps."""
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from askwhen import Costs, bayes_risk, plugin_cost
from askwhen.bounds import bound_summary
from askwhen.calibration import Temperature, cv_select
from common import C, LS, MAIN, MARK, OUT, PI, TAB, binormal, num, plt, save

BINARY = Costs(2.0, 1.0, 10.0, 0.0)


def sim_bounds():
    rng = np.random.default_rng(2026)
    pts = []
    for d in (0.5, 1.0, 1.5):
        _, lp = binormal(d, 200_000, rng)
        p = expit(lp)
        for T in np.geomspace(0.25, 4, 13):
            for b in np.linspace(-1.5, 1.5, 11):
                q = expit(lp / T + b)
                for name, c in (("three-action", MAIN), ("binary", BINARY)):
                    s = bound_summary(q, p, c)
                    pts.append(dict(d=d, auc=float(norm.cdf(d / np.sqrt(2))), T=float(T), b=float(b), policy=name, **s))
    ex = np.array([r["excess"] for r in pts])
    ece = np.array([r["ece"] for r in pts])
    bl = np.array([r["bl_exact"] for r in pts])
    cr = np.array([r["crossing_ece"] for r in pts])
    nz = ece > 0.01
    tight = bl[nz] / np.maximum(ece[nz], 1e-12)
    res = {"configs": len(pts), "viol_ece": int(np.sum(ex > ece + 1e-9)), "viol_bl": int(np.sum(ex > bl + 1e-9)),
           "viol_cross": int(np.sum(ex > cr + 1e-9)),
           "max_ratio_ece": float(np.max(ex[nz] / ece[nz])), "median_ratio_ece": float(np.median(ex[nz] / ece[nz])),
           "median_ratio_bl": float(np.median(ex[nz & (bl > 0)] / bl[nz & (bl > 0)])),
           "min_ratio_bl": float(np.min(ex[nz & (bl > 0)] / bl[nz & (bl > 0)])),
           "median_bl_over_ece": float(np.median(tight)),
           "median_cross_over_ece": float(np.median(cr[nz] / ece[nz])),
           "binary_exact": bool(np.allclose([r["excess"] for r in pts if r["policy"] == "binary"],
                                            [r["bl_exact"] for r in pts if r["policy"] == "binary"], atol=1e-9))}
    for pol in ("binary", "three-action"):
        sel = np.array([r["policy"] == pol for r in pts]) & nz
        res[f"median_ratio_ece_{pol}"] = float(np.median(ex[sel] / ece[sel]))
        pos = sel & (bl > 0)
        res[f"median_ratio_bl_{pol}"] = float(np.median(ex[pos] / bl[pos]))
    OUT["sim_bounds"] = res
    num("BoundConfigs", res["configs"], "{:d}")
    num("BoundViolEce", res["viol_ece"], "{:d}")
    num("BoundViolBl", res["viol_bl"], "{:d}")
    num("BoundMaxRatioEce", res["max_ratio_ece"])
    num("BoundMedRatioEce", res["median_ratio_ece"])
    num("BoundMedRatioBl", res["median_ratio_bl"])
    num("BoundMedRatioBlThree", res["median_ratio_bl_three-action"])
    num("BoundMedRatioEceThree", res["median_ratio_ece_three-action"])
    num("BoundMedRatioEceBinary", res["median_ratio_ece_binary"])
    num("BoundMedTightening", res["median_bl_over_ece"])
    num("BoundMedCross", res["median_cross_over_ece"])

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for j, d in enumerate((0.5, 1.0, 1.5)):
        for pol, mk in (("binary", "o"), ("three-action", "^")):
            sel = [r for r in pts if r["d"] == d and r["policy"] == pol]
            e = np.array([r["ece"] for r in sel]); x = np.array([r["excess"] for r in sel])
            b2 = np.array([r["bl_exact"] for r in sel])
            lab = f"AUROC {sel[0]['auc']:.2f}" if pol == "binary" else None
            axs[0].scatter(e, x, s=5, color=C[j], marker=mk, alpha=.6, label=lab, lw=0)
            axs[1].scatter(b2, x, s=5, color=C[j], marker=mk, alpha=.6, lw=0)
    g = np.linspace(0, 1.4, 10)
    axs[0].plot(g, g, "k--", lw=1)
    axs[1].plot(g, g, "k--", lw=1)
    axs[0].set_xlabel(r"Global bound $(c_{FP}+c_{FN})\,\mathrm{ECE}$")
    axs[1].set_xlabel("Boundary-local bound")
    axs[0].set_ylabel("True excess cost")
    axs[0].set_xlim(0, 1.4); axs[0].set_ylim(0, 0.5)
    axs[1].set_xlim(0, 0.5); axs[1].set_ylim(0, 0.5)
    axs[1].legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="lower right", markerscale=2, fontsize=6.5)
    r1 = ex[nz] / ece[nz]
    r2 = ex[nz & (bl > 0)] / bl[nz & (bl > 0)]
    bins = np.linspace(0, 1, 26)
    axs[2].hist(r1, bins=bins, color=C[1], alpha=.75, label="excess / global", hatch="//", edgecolor="white")
    axs[2].hist(r2, bins=bins, color=C[0], alpha=.75, label="excess / boundary-local", edgecolor="white")
    axs[2].set_xlabel("Ratio (1 = bound is tight)")
    axs[2].set_ylabel("Configurations")
    axs[2].legend(frameon=False, loc="upper center")
    axs[0].set_title("(a) global ECE bound")
    axs[1].set_title("(b) boundary-local bound")
    axs[2].set_title("(c) tightness")
    save(fig, "fig_sim_bound")


# ------------------------------------------------------------ recalibration selection study
def _pop_metrics(q, p):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return {"ece": float(np.mean(np.abs(q - p))),
            "logloss": float(np.mean(-p * np.log(q) - (1 - p) * np.log(1 - q))),
            "brier": float(np.mean((q - p) ** 2 + p * (1 - p))),
            "cost": float(np.mean(plugin_cost(q, p, MAIN) - bayes_risk(p, MAIN)))}


def sim_temperature():
    rng = np.random.default_rng(2027)
    d = np.sqrt(2) * norm.ppf(0.70)
    _, lp_pop = binormal(d, 100_000, rng)
    p_pop = expit(lp_pop)
    rules = ("always", "cv", "regularised")
    res = []
    for T0, start in ((0.5, "overconfident"), (1.0, "calibrated"), (2.0, "underconfident")):
        q_pop = expit(lp_pop / T0)
        base = _pop_metrics(q_pop, p_pop)
        for n in (44, 88, 441):
            deltas = {r: {m: [] for m in base} for r in rules}
            for rep in range(300):
                y, lp = binormal(d, n, rng)
                qv = expit(lp / T0)
                maps = {"always": Temperature().fit(qv, y),
                        "regularised": Temperature(prior_sd=0.25).fit(qv, y),
                        "cv": cv_select(qv, y, ("raw", "temperature"), rng=rep)[1]}
                for r in rules:
                    m = _pop_metrics(maps[r].predict(q_pop), p_pop)
                    for k in base:
                        deltas[r][k].append(m[k] - base[k])
            for r in rules:
                row = {"start": start, "n": n, "rule": r, **{f"base_{k}": v for k, v in base.items()}}
                for k in base:
                    a = np.array(deltas[r][k])
                    row[f"med_{k}"] = float(np.median(a))
                    row[f"worse_{k}"] = float(np.mean(a > 1e-12))
                    row[f"better_{k}"] = float(np.mean(a < -1e-12))
                res.append(row)
    OUT["sim_temperature"] = res
    with open(TAB / "temperature.tex", "w") as f:
        last = None
        for r in res:
            if r["n"] not in (88, 441):
                continue
            lab = r["start"] if r["start"] != last else ""
            last = r["start"]
            cells = []
            for k in ("ece", "logloss", "cost"):
                v = f"{r['med_' + k]:+.3f}".replace("-", "$-$")
                cells.append(f"{v} ({r['worse_' + k]:.2f})")
            f.write(f"{lab} & {r['n']} & {r['rule']} & " + " & ".join(cells) + " \\\\\n")
    g = {(r["start"], r["n"], r["rule"]): r for r in res}
    num("TempCalAlwaysEceWorse", g[("calibrated", 88, "always")]["worse_ece"], "{:.2f}")
    num("TempCalAlwaysCostWorse", g[("calibrated", 88, "always")]["worse_cost"], "{:.2f}")
    num("TempCalAlwaysCostMed", g[("calibrated", 88, "always")]["med_cost"])
    num("TempCalAlwaysEceMed", g[("calibrated", 88, "always")]["med_ece"])
    num("TempCalCvCostWorse", g[("calibrated", 88, "cv")]["worse_cost"], "{:.2f}")
    num("TempCalRegCostWorse", g[("calibrated", 88, "regularised")]["worse_cost"], "{:.2f}")
    num("TempOverCvCostBetter", g[("overconfident", 88, "cv")]["better_cost"], "{:.2f}")
    num("TempOverAlwaysCostBetter", g[("overconfident", 88, "always")]["better_cost"], "{:.2f}")
    num("TempOverRegCostBetter", g[("overconfident", 88, "regularised")]["better_cost"], "{:.2f}")
    num("TempUnderCvCostBetter", g[("underconfident", 88, "cv")]["better_cost"], "{:.2f}")
    num("TempUnderAlwaysCostBetter", g[("underconfident", 88, "always")]["better_cost"], "{:.2f}")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, start in zip(axs, ("overconfident", "calibrated", "underconfident")):
        for j, r in enumerate(rules):
            rr = [g[(start, n, r)] for n in (44, 88, 441)]
            ax.plot([44, 88, 441], [x["med_cost"] for x in rr], marker=MARK[j], color=C[j], ls=LS[j], label=r)
        ax.axhline(0, color="grey", lw=.8)
        ax.set_xscale("log")
        ax.set_xticks([44, 88, 441]); ax.set_xticklabels(["44", "88", "441"])
        ax.set_title(start)
        ax.set_xlabel("Validation examples")
    axs[0].set_ylabel("Median change in excess\ndecision cost (negative = better)")
    axs[0].legend(frameon=False, title="recalibration rule", title_fontsize=7)
    save(fig, "fig_sim_temperature")


def run():
    sim_bounds()
    sim_temperature()
