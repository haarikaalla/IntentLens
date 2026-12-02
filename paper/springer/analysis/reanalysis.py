"""No-information audit of the reported IntentLens costs, frontier robustness and power."""
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from askwhen import bayes_risk, no_information, realised_cost
from common import C, LS, MAIN, N_HELP, OUT, PI, TAB, binormal, num, plt, save

# Reported IntentLens metrics at the reported setting (copied verbatim from the earlier evaluation):
# act rate, ask rate, silent rate, FIR, missed-help rate, mean cost. Not recomputable here: the
# out-of-fold probabilities were not saved (see TODO.md and analysis/oof_audit.py).
REPORTED = {"Logistic regression": (.005, .964, .030, .004, .024, .386),
            "Gradient boosting": (.011, .972, .017, .000, .010, .365),
            "GRU": (.036, .957, .007, .035, .008, .393),
            "Temporal Transformer": (.032, .964, .004, .032, .002, .389),
            "Majority (always act)": (1.0, 0.0, 0.0, 1.0, 0.0, .698)}
REPORTED_CAL = {"Logistic regression": (.201, .058, .604, .495), "Gradient boosting": (.154, .021, .503, .463),
                "GRU": (.036, .058, .478, .482), "Temporal Transformer": (.043, .043, .465, .465)}


def reanalysis():
    a0, j0 = no_information(PI, MAIN)
    rows = {m: {"cost": v[5], "ask": v[1], "delta": v[5] - j0, "rel": (j0 - v[5]) / j0} for m, v in REPORTED.items()}
    OUT["reanalysis"] = {"noinfo_action": a0, "noinfo_cost": j0, "rows": rows}
    with open(TAB / "reanalysis.tex", "w") as f:
        f.write(f"No-information (always {a0}) & 1.000 & {j0:.3f} & 0.000 & 0.0 \\\\\n")
        for m, r in rows.items():
            rel = f"{100 * r['rel']:+.1f}".replace("-", "$-$")
            d = f"{r['delta']:+.3f}".replace("-", "$-$")
            f.write(f"{m} & {r['ask']:.3f} & {r['cost']:.3f} & {d} & {rel} \\\\\n")
    gb = rows["Gradient boosting"]
    num("GBGain", -gb["delta"])
    num("GBRel", 100 * gb["rel"], "{:.1f}")
    num("MajorityCost", MAIN.c_fp * (1 - PI))
    # Standard error of the always-ask realised cost with cost given Y (response averaged over rho).
    sd = (1 - MAIN.rho) * MAIN.c_fn * np.sqrt(PI * (1 - PI))
    num("NoinfoSE", sd / np.sqrt(N_HELP))

    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    names = list(rows)
    vals = [rows[n]["cost"] for n in names]
    ax.barh(names, vals, color=[C[2] if v < j0 else C[5] for v in vals],
            hatch=["" if v < j0 else "//" for v in vals], edgecolor="white")
    ax.axvline(j0, color="k", ls="--", lw=1)
    ax.text(j0 + .008, -0.75, f"always ask = {j0:.3f}", fontsize=7, va="center")
    for i, v in enumerate(vals):
        ax.text(v + .006, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("Reported mean offline cost (lower is better)")
    ax.set_xlim(0, .8)
    ax.invert_yaxis()
    save(fig, "fig_reanalysis_noinfo")


def bounds_table():
    s = MAIN.c_fp + MAIN.c_fn
    with open(TAB / "bounds.tex", "w") as f:
        for m, (er, es, br, bs) in REPORTED_CAL.items():
            f.write(f"{m} & {er:.3f} & {es:.3f} & {br:.3f} & {bs:.3f} & {s * er:.3f} & {s * es:.3f} & {2 * es:.3f} \\\\\n")


# ----------------------------------------------------------------- frontier families
def _cost_auc_from_q(q):
    """Expected cost and AUROC of a perfectly calibrated predictor with score distribution q."""
    cost = float(bayes_risk(q, MAIN).mean())
    w1, w0 = q / q.sum(), (1 - q) / (1 - q).sum()
    o = np.argsort(q)
    qs, a1, a0 = q[o], w1[o], w0[o]
    # AUROC = P(Q1 > Q0) + 0.5 P(tie) with Q_y ~ q weighted by P(Y=y|q)
    c0 = np.cumsum(a0) - a0
    return cost, float(np.sum(a1 * (c0 + 0.5 * a0)))


def frontier():
    rng = np.random.default_rng(2029)
    fam = {}
    # (a) equal-variance binormal
    ds = np.linspace(0, 3, 31)
    fam["binormal, equal variance"] = [(_cost_auc_from_q(expit(binormal(d, 300_000, rng)[1]))) for d in ds]
    # (b) unequal-variance binormal, sd ratio s for positives
    for s in (0.5, 2.0):
        pts = []
        for d in np.linspace(0, 3, 31):
            y = (rng.random(300_000) < PI)
            x = np.where(y, d + s * rng.standard_normal(len(y)), rng.standard_normal(len(y)))
            l1, l0 = norm.logpdf(x, d, s), norm.logpdf(x, 0, 1)
            pts.append(_cost_auc_from_q(expit(logit(PI) + l1 - l0)))
        fam[f"binormal, sd ratio {s:g}"] = pts
    # (c) Beta-distributed calibrated probabilities with mean PI
    pts = []
    for k in np.geomspace(0.3, 200, 40)[::-1]:
        q = rng.beta(PI * k, (1 - PI) * k, 300_000)
        pts.append(_cost_auc_from_q(q))
    fam["beta-calibrated"] = pts
    target = REPORTED["Gradient boosting"][5]
    res = {}
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for j, (name, pts) in enumerate(fam.items()):
        cost, auc = np.array(pts).T
        o = np.argsort(auc)
        auc, cost = auc[o], cost[o]
        ax.plot(auc, cost, color=C[j], ls=LS[j], lw=1.3 if j < 3 else 1.0, label=name,
                marker="o" if j == 3 else None, ms=2.5, markevery=3)
        oc = np.argsort(cost)
        implied = float(np.interp(target, cost[oc], auc[oc]))
        res[name] = {"implied_auc": implied, "cost_070": float(np.interp(0.70, auc, cost)),
                     "cost_080": float(np.interp(0.80, auc, cost))}
    _, j0 = no_information(PI, MAIN)
    ax.axhline(j0, color="grey", ls="--", lw=1, label="always ask (no information)")
    ax.axhline(target, color="k", ls=":", lw=1, label="reported gradient boosting")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC of a perfectly calibrated predictor")
    ax.set_ylabel("Expected cost at reported setting")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig_cost_frontier")
    OUT["frontier"] = res
    imp = [v["implied_auc"] for v in res.values()]
    c70 = [v["cost_070"] for v in res.values()]
    num("FrontierAucBinormal", res["binormal, equal variance"]["implied_auc"], "{:.2f}")
    num("FrontierAucMin", min(imp), "{:.2f}")
    num("FrontierAucMax", max(imp), "{:.2f}")
    num("FrontierCostSeventy", res["binormal, equal variance"]["cost_070"])
    num("FrontierCostEighty", res["binormal, equal variance"]["cost_080"])
    num("FrontierCostSeventyMin", min(c70))
    num("FrontierCostSeventyMax", max(c70))


# ----------------------------------------------------------------- power of the paired test
def _cohort(rng, R, n_rows, d, su=0.5, sv=0.5, conc=2.0):
    w = rng.dirichlet(np.full(R, conc))
    sizes = rng.multinomial(n_rows - R, w) + 1
    rec = np.repeat(np.arange(R), sizes)
    u, v = rng.normal(0, su, R)[rec], rng.normal(0, sv, R)[rec]
    y = (rng.random(len(rec)) < expit(logit(PI) + u)).astype(int)
    s = d * y + v + rng.standard_normal(len(rec))
    return rec, y, expit(logit(PI) + d * s - d * d / 2)


def power():
    """Power of the recording-clustered paired comparison with always-ask (synthetic GUIDE-like cohorts)."""
    rng = np.random.default_rng(2032)
    out = []
    for R in (45, 95):
        for a in (0.55, 0.60, 0.65, 0.70, 0.75):
            d = np.sqrt(2) * norm.ppf(a)
            diffs, z = [], []
            for _ in range(1000):
                rec, y, q = _cohort(rng, R, N_HELP, d)
                dd = realised_cost(q, y, MAIN) - realised_cost(np.full(len(y), PI), y, MAIN)
                s, m = np.bincount(rec, dd), np.bincount(rec).astype(float)
                mean = s.sum() / m.sum()
                se = np.sqrt(R / (R - 1) * np.sum((s - m * mean) ** 2)) / m.sum()
                diffs.append(mean)
                z.append(mean / se if se > 0 else 0)
            diffs, z = np.array(diffs), np.array(z)
            out.append({"R": R, "auc": a, "mean_diff": float(diffs.mean()), "sd_diff": float(diffs.std()),
                        "power": float(np.mean(z < -1.96))})
    OUT["power"] = out
    with open(TAB / "power.tex", "w") as f:
        for r in out:
            f.write(f"{r['R']} & {r['auc']:.2f} & {r['mean_diff']:+.3f} & {r['sd_diff']:.3f} & {r['power']:.2f} \\\\\n"
                    .replace("+-", "-").replace("-0.", "$-$0."))
    pick = {(r["R"], r["auc"]): r for r in out}
    num("PowerSdNinetyFive", pick[(95, 0.60)]["sd_diff"])
    num("PowerSdFortyFive", pick[(45, 0.60)]["sd_diff"])
    num("PowerSixtyNinetyFive", pick[(95, 0.60)]["power"], "{:.2f}")
    num("PowerSixtyFortyFive", pick[(45, 0.60)]["power"], "{:.2f}")
    num("PowerMeanSixty", -pick[(95, 0.60)]["mean_diff"])
    num("MDEApprox", 2.8 * pick[(95, 0.60)]["sd_diff"])
    num("MDEApproxFortyFive", 2.8 * pick[(45, 0.60)]["sd_diff"])
    OUT["power_gb_delta"] = REPORTED["Gradient boosting"][5] - no_information(PI, MAIN)[1]


def run():
    reanalysis()
    bounds_table()
    frontier()
    power()
