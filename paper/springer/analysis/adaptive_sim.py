"""User-adaptive clarification: Thompson sampling with partial feedback on heterogeneous users."""
import numpy as np
from scipy.stats import norm

from askwhen.adaptive import regret_bound, run_policy
from askwhen.fatigue import Fatigue
from common import C, LS, MAIN, OUT, TAB, calibrated_binormal_p, num, plt, save

D70 = np.sqrt(2) * norm.ppf(0.70)
NAMES = {"always_ask": "always ask", "plugin": r"plug-in $\rho$=0.8", "minimax": r"minimax $\rho\in[0.1,0.9]$",
         "greedy": "greedy (posterior mean)", "ucb": "UCB", "thompson": "Thompson sampling"}


def users(rng, U):
    responsive = rng.random(U) < 0.5
    return np.where(responsive, rng.beta(8, 2, U), rng.beta(2, 6, U)), responsive


def run_setting(fat, label, U=400, T=2000, seed=2038, policies=tuple(NAMES)):
    rng = np.random.default_rng(seed)
    rho, responsive = users(rng, U)
    p = calibrated_binormal_p(D70, U * T, rng).reshape(U, T)
    oracle = run_policy("oracle", rho, p, MAIN, fat, rng=1)[0]
    out = {}
    for j, name in enumerate(policies):
        if name in ("ucb", "minimax") and fat.eta > 0:
            continue
        cost, asked = run_policy(name, rho, p, MAIN, fat, rng=10 + j)
        reg = np.cumsum(cost - oracle, 1)
        out[name] = {"mean": reg.mean(0), "se": reg.std(0) / np.sqrt(U), "final": reg[:, -1],
                     "final_resp": float(reg[responsive, -1].mean()), "final_unresp": float(reg[~responsive, -1].mean()),
                     "ask_rate": float(asked.mean())}
    OUT[f"adaptive_{label}"] = {k: {kk: (vv[[99, 499, 999, T - 1]].tolist() if kk in ("mean", "se")
                                         else float(np.mean(vv)) if isinstance(vv, np.ndarray) else vv)
                                    for kk, vv in v.items()} for k, v in out.items()}
    return out


def run():
    T = 2000
    base = run_setting(Fatigue(), "nofatigue", T=T)
    fat = run_setting(Fatigue(beta=0.5, gamma=0.8, eta=0.2), "fatigue", T=T)
    with open(TAB / "adaptive.tex", "w") as f:
        for name in NAMES:
            cells = []
            for res in (base, fat):
                if name in res:
                    r = res[name]
                    cells += [f"{r['final'].mean():.1f}", f"{r['final_resp']:.1f}", f"{r['final_unresp']:.1f}"]
                else:
                    cells += ["--", "--", "--"]
            f.write(f"{NAMES[name]} & " + " & ".join(cells) + " \\\\\n")
    num("TsRegret", base["thompson"]["final"].mean(), "{:.1f}")
    num("UcbRegret", base["ucb"]["final"].mean(), "{:.1f}")
    num("AlwaysRegret", base["always_ask"]["final"].mean(), "{:.1f}")
    num("PluginRegret", base["plugin"]["final"].mean(), "{:.1f}")
    num("GreedyRegret", base["greedy"]["final"].mean(), "{:.1f}")
    num("TsRegretFat", fat["thompson"]["final"].mean(), "{:.1f}")
    num("AlwaysRegretFat", fat["always_ask"]["final"].mean(), "{:.1f}")
    num("RegretBoundT", regret_bound(MAIN, T), "{:.0f}")
    num("AdaptiveT", T, "{:,}")
    ts = base["thompson"]["mean"]
    num("TsRegretHalfRatio", ts[T - 1] / ts[T // 2 - 1], "{:.2f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    t = np.arange(1, T + 1)
    for ax, res, title in ((axs[0], base, "(a) no fatigue"), (axs[1], fat, r"(b) fatigue $\beta$=0.5, $\gamma$=0.8, $\eta$=0.2")):
        for j, name in enumerate(NAMES):
            if name not in res:
                continue
            m, se = res[name]["mean"], res[name]["se"]
            ax.plot(t, m, color=C[j], ls=LS[j % len(LS)], lw=1.3, label=NAMES[name])
            ax.fill_between(t, m - 1.96 * se, m + 1.96 * se, color=C[j], alpha=.15, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("Round $t$")
        ax.set_title(title)
    axs[0].set_ylabel("Cumulative regret vs oracle")
    axs[0].legend(frameon=False, fontsize=6.3, loc="upper left")
    save(fig, "fig_adaptive_regret")
