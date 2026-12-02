"""Vector re-plots of reported IntentLens predictive results and the pipeline diagram."""
import numpy as np
from matplotlib.patches import FancyBboxPatch

from common import C, MARK, plt, save

# Table 3 (pooled out-of-fold macro-F1, mean +- SD over seeds 2026-2028), reported values.
TABLE3 = {
    "Behaviour": {"Majority": (.056, .005), "Logistic regression": (.156, .009), "Gradient boosting": (.189, .008),
                  "GRU": (.108, .017), "Temporal Transformer": (.112, .011)},
    "Intent": {"Majority": (.170, .008), "Logistic regression": (.249, .019), "Gradient boosting": (.272, .019),
               "GRU": (.237, .020), "Temporal Transformer": (.238, .023)},
    "Help": {"Majority": (.394, .000), "Logistic regression": (.563, .011), "Gradient boosting": (.523, .007),
             "GRU": (.490, .014), "Temporal Transformer": (.465, .024)},
}
CHANCE = {"Behaviour": 1 / 9, "Intent": 1 / 4, "Help": 1 / 2}
TABLE4 = [("Behaviour", "Thumbnail", .189), ("Behaviour", "SigLIP", .233), ("Intent", "Thumbnail", .272),
          ("Intent", "SigLIP", .275), ("Help", "Thumbnail", .563), ("Help", "SigLIP", .561)]


def macro_f1():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    models = list(TABLE3["Help"])
    for ax, task in zip(axs, TABLE3):
        m = np.array([TABLE3[task][k][0] for k in models])
        s = np.array([TABLE3[task][k][1] for k in models])
        ax.errorbar(m, range(len(models)), xerr=s, fmt="o", color=C[0], ms=4, capsize=2, lw=1)
        ax.axvline(CHANCE[task], color=C[5], ls="--", lw=1)
        ax.set_title(task)
        lo, hi = min(m.min(), CHANCE[task]), max(m.max(), CHANCE[task])
        ax.set_xlim(lo - 0.04, hi + 0.04)
    fig.supxlabel("Macro-F1 (mean \u00b1 SD over seeds 2026\u20132028)", fontsize=8.5, y=-0.04)
    axs[0].set_yticks(range(len(models)))
    axs[0].set_yticklabels(models)
    axs[0].invert_yaxis()
    save(fig, "fig_macro_f1")


def feature_sets():
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    tasks = ["Behaviour", "Intent", "Help"]
    x = np.arange(3)
    for j, feat in enumerate(("Thumbnail", "SigLIP")):
        v = [next(r[2] for r in TABLE4 if r[0] == t and r[1] == feat) for t in tasks]
        ax.bar(x + (j - 0.5) * 0.36, v, 0.34, color=C[j], hatch=["", "//"][j], edgecolor="white", label=feat)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.36, vi + 0.01, f"{vi:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel("Best macro-F1")
    ax.set_ylim(0, 0.68)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, "fig_feature_sets")


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [(0.05, "GUI frames", "8 frames in order;\nno audio/transcript", "#DCEAF7"),
             (2.05, "Representation", "thumbnail stats\nor frozen SigLIP", "#E2F0D9"),
             (4.05, "Help predictor", "recording-grouped\n5-fold CV, 3 seeds", "#FFF2CC"),
             (6.05, "Calibration", "held-out selection;\nboundary-local audit", "#FBE5D6"),
             (8.05, "Decision layer", "silent | ask | act;\nfatigue, budget, TS", "#E4DFEC")]
    for x, title, body, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.95), 1.8, 1.35, boxstyle="round,pad=0.03", fc=col, ec="#444", lw=.8))
        ax.text(x + 0.9, 2.95, title, ha="center", va="center", fontsize=7.2, weight="bold")
        ax.text(x + 0.9, 2.4, body, ha="center", va="center", fontsize=6.0, linespacing=1.3)
    for x in (1.85, 3.85, 5.85, 7.85):
        ax.annotate("", (x + 0.2, 2.62), (x, 2.62), arrowprops=dict(arrowstyle="->", lw=.9))
    new = ["Thm 1 regions (foundation)", "value-of-information identity", "boundary-local bound",
           "fatigue and budget policies", "Thompson sampling", "recording/participant CRC, LTT"]
    ax.add_patch(FancyBboxPatch((0.05, 0.12), 9.8, 1.35, boxstyle="round,pad=0.03", fc="white", ec=C[5], lw=.9, ls="--"))
    ax.text(0.2, 1.22, "Contributions of this paper (decision layer and audit)", fontsize=7.2, color=C[5], weight="bold")
    for i, s in enumerate(new):
        ax.text(0.25 + (i % 3) * 3.25, 0.82 - (i // 3) * 0.42, "\u2022 " + s, fontsize=6.6)
    save(fig, "fig_architecture")


def run():
    macro_f1()
    feature_sets()
    architecture()
