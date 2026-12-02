"""Phase-1 real-data audit from saved out-of-fold (OOF) help probabilities.

NOT RUN for the manuscript: the IntentLens OOF probabilities were not saved (see TODO.md).
Input CSV schema (one row per example x model x seed):
    example_id, recording_id, application, y, model, seed, prob_raw[, prob_val_temperature][, member_k ...]
Usage:
    python oof_audit.py path/to/oof.csv --out ../results/oof_audit
Produces: paired recording-bootstrap tests vs always-ask (Holm-adjusted), recalibration baselines
(Platt, isotonic, histogram, temperature; ensembles/MC dropout if probability columns are supplied),
debiased/binned ECE, Brier, log-loss, realised cost, decision curves, the (rho, c_Q) map, the
empirical cost-AUROC frontier, and the number of recordings containing help rows.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import MAIN, PI  # noqa: F401  (sets sys.path for askwhen)
from askwhen import Costs, bayes_risk, realised_cost
from askwhen.audit import (auroc, cross_fitted, decision_curve, holm, noinfo_costs, paired_bootstrap,
                           sensitivity_map)
from askwhen.calibration import (RECALIBRATORS, brier, ece_binned, ece_debiased, log_loss)


def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = {}
    for m, rr in by.items():
        ids = sorted({r["example_id"] for r in rr})
        idx = {e: i for i, e in enumerate(ids)}
        cols = [c for c in rr[0] if c.startswith("prob_") or c.startswith("member_")]
        acc = {c: np.zeros(len(ids)) for c in cols}
        cnt = np.zeros(len(ids))
        y, rec = np.zeros(len(ids), int), np.empty(len(ids), object)
        for r in rr:
            i = idx[r["example_id"]]
            for c in cols:
                if r.get(c, "") != "":
                    acc[c][i] += float(r[c])
            cnt[i] += 1
            y[i], rec[i] = int(r["y"]), r["recording_id"]
        out[m] = {"y": y, "rec": rec, **{c: v / np.maximum(cnt, 1) for c, v in acc.items()}}
    return out


def write_fixture(path, seed=0):
    """Synthetic OOF file with the expected schema (for testing the pipeline only)."""
    from scipy.special import expit
    rng = np.random.default_rng(seed)
    rows = []
    for m in ("logreg", "gbm"):
        for s in (2026, 2027, 2028):
            for i in range(441):
                y = int(rng.random() < 0.65)
                p = float(expit(0.6 + 0.8 * (y - 0.65) + rng.normal(0, 1)))
                rows.append(dict(example_id=i, recording_id=f"r{i % 60}", application="A", y=y, model=m, seed=s,
                                 prob_raw=p, prob_val_temperature=p))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "oof_audit"))
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--selftest", action="store_true", help="write a synthetic fixture to CSV first")
    a = ap.parse_args()
    if a.selftest:
        write_fixture(a.csv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load(a.csv)
    res = {"help_recordings": {}, "models": {}}
    tests = []
    for m, d in data.items():
        y, rec = d["y"], d["rec"]
        res["help_recordings"][m] = int(len(np.unique(rec)))
        variants = {"raw": d["prob_raw"]}
        if "prob_val_temperature" in d:
            variants["temperature (validation, as in IntentLens)"] = d["prob_val_temperature"]
        for name, cls in RECALIBRATORS.items():
            if name != "raw":
                variants[f"{name} (recording cross-fitted)"] = cross_fitted(cls, d["prob_raw"], y, rec, rng=2026)
        members = [k for k in d if k.startswith("member_")]
        if members:
            variants["deep ensemble"] = np.mean([d[k] for k in members], 0)
        mm = {}
        for vname, q in variants.items():
            mc = realised_cost(q, y, MAIN)
            pb = paired_bootstrap(mc - noinfo_costs(y, PI, MAIN), rec, a.boot, 2026)
            mm[vname] = {"ece10": ece_binned(q, y, 10), "ece15": ece_binned(q, y, 15),
                         "ece_debiased": ece_debiased(q, y), "brier": brier(q, y), "logloss": log_loss(q, y),
                         "auroc": auroc(q, y), "cost": float(mc.mean()), "vs_always_ask": pb,
                         "calibrated_cost_frontier": float(bayes_risk(cross_fitted(RECALIBRATORS["isotonic"], q, y, rec, rng=1), MAIN).mean())}
            tests.append((m, vname, pb["p"]))
        dc = decision_curve(variants["raw"], y, np.linspace(0.05, 0.95, 19))
        sm = sensitivity_map(variants["raw"], y, PI, MAIN.c_fp, MAIN.c_fn, np.linspace(0.1, 1, 10),
                             np.linspace(0.05, 0.6, 12), rec, 2000, 2026)
        res["models"][m] = {"variants": mm, "decision_curve": {k: v.tolist() for k, v in dc.items()},
                            "sensitivity": {k: v.tolist() for k, v in sm.items()}}
    adj = holm([t[2] for t in tests])
    res["holm"] = [{"model": t[0], "variant": t[1], "p": t[2], "p_holm": float(h)} for t, h in zip(tests, adj)]
    (out / "oof_audit.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["holm"], indent=1))


if __name__ == "__main__":
    main()
