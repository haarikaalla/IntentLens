"""Conformal simulations: recording-level CRC vs LTT, joint FI/MH control, participant-level units."""
import numpy as np
from scipy.special import expit, logit

from askwhen.conformal import (crc_threshold, group_means, hb_pvalue, intervention_losses, ltt_threshold,
                               nested_group_means)
from common import C, LS, MARK, N_HELP, OUT, PI, TAB, num, plt, save

D_SCORE = 1.0
GRID = np.linspace(0, 1.0 + 1e-9, 401)


def cohort(rng, R, n_rows, su, sv, P=None, sp=0.0, conc=2.0):
    """Help rows for R recordings (sizes ~ Dirichlet-multinomial, total n_rows), optional participants.

    Random effects: participant (sp) and recording (su on prevalence, sv on score location).
    """
    w = rng.dirichlet(np.full(R, conc))
    sizes = rng.multinomial(n_rows - R, w) + 1
    rec = np.repeat(np.arange(R), sizes)
    part = (np.arange(R) % P) if P else np.arange(R)
    up = rng.normal(0, sp, P or R)[part][rec] if sp > 0 else 0.0
    u, v = rng.normal(0, su, R)[rec], rng.normal(0, sv, R)[rec]
    y = (rng.random(len(rec)) < expit(logit(PI) + u + up)).astype(int)
    s = D_SCORE * y + v + up + rng.standard_normal(len(rec))
    q = expit(logit(PI) + D_SCORE * s - D_SCORE ** 2 / 2)
    return rec, part[rec], y, q


def population_curves(su, sv, sp=0.0, P=None, R=4000, n_rows=None, seed=99):
    """Expected per-recording FI and MH rate curves over GRID for a fresh population."""
    rng = np.random.default_rng(seed)
    n_rows = n_rows or int(R * N_HELP / 95)
    rec, part, y, q = cohort(rng, R, n_rows, su, sv, P=P, sp=sp)
    fi, mh = intervention_losses(q, y, GRID)
    return group_means(fi, rec).mean(1), group_means(mh, rec).mean(1)


def risk_at(curve, lam):
    return float(np.interp(lam, GRID, curve))


def sim_crc_ltt(delta=0.1, reps=400):
    settings = (("i.i.d.", 0.0, 0.0), ("clustered", 1.0, 0.75))
    res = []
    rng = np.random.default_rng(2028)
    for setting, su, sv in settings:
        pop_fi, pop_mh = population_curves(su, sv)
        for R in (45, 95):
            for alpha in (0.05, 0.10, 0.20):
                acc = {m: {"pop": [], "split": [], "recall": []} for m in ("example CRC", "recording CRC", "recording LTT")}
                for _ in range(reps):
                    rec, _, y, q = cohort(rng, R, N_HELP, su, sv)
                    perm = rng.permutation(R)
                    cal = np.isin(rec, perm[: int(0.4 * R)])
                    fi, _ = intervention_losses(q[cal], y[cal], GRID)
                    unit_rec = group_means(fi, rec[cal])
                    lam = {"example CRC": crc_threshold(fi, GRID, alpha),
                           "recording CRC": crc_threshold(unit_rec, GRID, alpha),
                           "recording LTT": ltt_threshold(unit_rec, GRID, alpha, delta)}
                    te = ~cal
                    for m, l in lam.items():
                        loss = ((q[te] >= l) & (y[te] == 0)).astype(float)
                        acc[m]["split"].append(float(group_means(loss[None, :], rec[te]).mean()))
                        acc[m]["pop"].append(risk_at(pop_fi, l))
                        pos = y[te] == 1
                        acc[m]["recall"].append(float(np.mean(q[te][pos] >= l)) if pos.any() else 0.0)
                for m, a in acc.items():
                    pop = np.array(a["pop"])
                    res.append({"setting": setting, "R": R, "alpha": alpha, "method": m,
                                "mean_pop": float(pop.mean()), "p_pop_exceed": float(np.mean(pop > alpha)),
                                "mean_split": float(np.mean(a["split"])),
                                "p_split_exceed": float(np.mean(np.array(a["split"]) > alpha)),
                                "recall": float(np.mean(a["recall"]))})
    OUT["sim_crc"] = res
    g = {(r["setting"], r["R"], r["alpha"], r["method"]): r for r in res}
    with open(TAB / "crc.tex", "w") as f:
        for setting in ("i.i.d.", "clustered"):
            for alpha in (0.05, 0.10, 0.20):
                for m in ("example CRC", "recording CRC", "recording LTT"):
                    cells = []
                    for R in (45, 95):
                        r = g[(setting, R, alpha, m)]
                        cells += [f"{r['mean_pop']:.3f}", f"{r['p_pop_exceed']:.2f}", f"{r['recall']:.3f}"]
                    f.write(f"{setting} & {alpha:.2f} & {m} & " + " & ".join(cells) + " \\\\\n")
    for R, tag in ((45, "FortyFive"), (95, "NinetyFive")):
        r = g[("clustered", R, 0.10, "recording CRC")]
        num(f"CrcRecExceed{tag}", r["p_pop_exceed"], "{:.2f}")
        num(f"CrcRecMean{tag}", r["mean_pop"])
        num(f"CrcRecRecall{tag}", r["recall"])
        r = g[("clustered", R, 0.10, "recording LTT")]
        num(f"LttExceed{tag}", r["p_pop_exceed"], "{:.2f}")
        num(f"LttMean{tag}", r["mean_pop"])
        num(f"LttRecall{tag}", r["recall"])
        r = g[("clustered", R, 0.10, "example CRC")]
        num(f"CrcExExceed{tag}", r["p_pop_exceed"], "{:.2f}")
    worst_ltt = max(r["p_pop_exceed"] for r in res if r["method"] == "recording LTT")
    num("LttWorstExceed", worst_ltt, "{:.2f}")
    num("LttDelta", delta, "{:.1f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, setting in zip(axs, ("i.i.d.", "clustered")):
        for j, m in enumerate(("example CRC", "recording CRC", "recording LTT")):
            rr = [g[(setting, 95, a, m)] for a in (0.05, 0.10, 0.20)]
            ax.plot([0.05, 0.10, 0.20], [r["p_pop_exceed"] for r in rr], marker=MARK[j], color=C[j], ls=LS[j], label=m)
        ax.axhline(delta, color="k", ls=":", lw=1)
        ax.text(0.205, delta + 0.015, rf"$\delta$={delta:g}", fontsize=7, ha="right")
        ax.set_title(f"{setting} recordings")
        ax.set_xlabel(r"Target false-intervention rate $\alpha$")
        ax.set_xticks([0.05, 0.10, 0.20])
    axs[0].set_ylabel(r"P(population FIR $>\alpha$)")
    axs[0].legend(frameon=False, loc="upper left")
    save(fig, "fig_sim_crc")


def sim_joint(delta=0.1, reps=200):
    """Joint certification of false-intervention and missed-help rates (clustered, 95 recordings)."""
    su, sv = 1.0, 0.75
    pop_fi, pop_mh = population_curves(su, sv)
    rng = np.random.default_rng(2033)
    a_fi = np.linspace(0.02, 0.30, 15)
    a_mh_grid = np.linspace(0.0, 0.7, 141)
    lam_grid = np.linspace(0, 1, 101)
    cert = np.full((reps, len(a_fi)), np.nan)
    thr = delta / len(lam_grid)
    for rep in range(reps):
        rec, _, y, q = cohort(rng, 95, N_HELP, su, sv)
        fi, mh = intervention_losses(q, y, lam_grid)
        F, M = group_means(fi, rec).mean(1), group_means(mh, rec).mean(1)
        n = len(np.unique(rec))
        ok_mh = hb_pvalue(M[None, :], n, a_mh_grid[:, None]) <= thr          # (alpha_mh, lambda)
        min_a2 = np.where(ok_mh.any(0), a_mh_grid[np.argmax(ok_mh, 0)], np.inf)
        ok_fi = hb_pvalue(F[None, :], n, a_fi[:, None]) <= thr                # (alpha_fi, lambda)
        best = np.where(ok_fi, min_a2[None, :], np.inf).min(1)
        cert[rep] = np.where(np.isfinite(best), best, np.nan)
    med = np.nanmedian(cert, 0)
    lo, hi = np.nanquantile(cert, 0.1, 0), np.nanquantile(cert, 0.9, 0)
    OUT["sim_joint"] = {"alpha_fi": a_fi, "median_cert_mh": med, "q10": lo, "q90": hi,
                        "pop_fi": pop_fi, "pop_mh": pop_mh}
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.plot(pop_fi, pop_mh, color=C[6], lw=1.4, label="population trade-off (oracle)")
    ax.plot(a_fi, med, color=C[0], marker="o", ms=3, label=rf"certified by joint LTT ($\delta$={delta:g}), median")
    ax.fill_between(a_fi, lo, hi, color=C[0], alpha=.2, label="10th-90th percentile")
    ax.set_xlim(0, 0.32); ax.set_ylim(0, 0.7)
    ax.set_xlabel("False-intervention rate (per recording)")
    ax.set_ylabel("Missed-help rate (per recording)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig_joint_tradeoff")
    i10 = int(np.argmin(np.abs(a_fi - 0.10)))
    num("JointMhAtTen", med[i10])
    num("JointPopMhAtTen", float(np.interp(0.10, pop_fi[::-1], pop_mh[::-1])))


def sim_participants(alpha=0.10, delta=0.1, reps=400):
    """What breaks when several recordings share a participant and the unit is the recording."""
    rng = np.random.default_rng(2034)
    res = []
    R = 96
    for m_per in (1, 2, 4):
        P = R // m_per
        for sp in (0.0, 1.0):
            pop_fi, _ = population_curves(0.3, 0.3, sp=sp, P=4000 // m_per, R=4000, seed=100 + m_per)
            acc = {k: [] for k in ("recording CRC", "recording LTT", "participant CRC", "participant LTT")}
            for _ in range(reps):
                rec, part, y, q = cohort(rng, R, N_HELP, 0.3, 0.3, P=P, sp=sp)
                fi, _ = intervention_losses(q, y, GRID)
                U_rec = group_means(fi, rec)
                U_par = nested_group_means(fi, rec, part)
                lam = {"recording CRC": crc_threshold(U_rec, GRID, alpha),
                       "recording LTT": ltt_threshold(U_rec, GRID, alpha, delta),
                       "participant CRC": crc_threshold(U_par, GRID, alpha),
                       "participant LTT": ltt_threshold(U_par, GRID, alpha, delta)}
                for k, l in lam.items():
                    acc[k].append(risk_at(pop_fi, l))
            for k, v in acc.items():
                v = np.array(v)
                res.append({"m": m_per, "sp": sp, "method": k, "mean": float(v.mean()),
                            "p_exceed": float(np.mean(v > alpha))})
    OUT["sim_participants"] = res
    with open(TAB / "participants.tex", "w") as f:
        for sp in (0.0, 1.0):
            for m_per in (1, 2, 4):
                cells = []
                for k in ("recording CRC", "recording LTT", "participant CRC", "participant LTT"):
                    r = next(x for x in res if x["m"] == m_per and x["sp"] == sp and x["method"] == k)
                    cells.append(f"{r['mean']:.3f} ({r['p_exceed']:.2f})")
                f.write(f"{sp:.1f} & {m_per} & {R // m_per} & " + " & ".join(cells) + " \\\\\n")
    g = {(r["m"], r["sp"], r["method"]): r for r in res}
    num("PartRecLttExceed", g[(4, 1.0, "recording LTT")]["p_exceed"], "{:.2f}")
    num("PartParLttExceed", g[(4, 1.0, "participant LTT")]["p_exceed"], "{:.2f}")
    num("PartRecCrcExceed", g[(4, 1.0, "recording CRC")]["p_exceed"], "{:.2f}")
    num("PartRecCrcMean", g[(4, 1.0, "recording CRC")]["mean"])
    num("PartParCrcMean", g[(4, 1.0, "participant CRC")]["mean"])
    num("PartRecCrcExceedOne", g[(1, 1.0, "recording CRC")]["p_exceed"], "{:.2f}")
    num("PartParCrcExceed", g[(4, 1.0, "participant CRC")]["p_exceed"], "{:.2f}")
    num("PartParLttMean", g[(4, 1.0, "participant LTT")]["mean"])


def run():
    sim_crc_ltt()
    sim_joint()
    sim_participants()
