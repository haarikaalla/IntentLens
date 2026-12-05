"""Reproducible GUIDE cohort summary and optional paired decision audit.

Input predictions CSV: row_id,recording_id,label,probability,split. Rows must be
held-out predictions, with one row per observation and no repeated row IDs.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path


def summary(cohort):
    tasks = cohort["accepted_tasks"]
    help_counts = {k: sum(s["help"][k] for s in cohort["splits"].values()) for k in ("0", "1")}
    assert sum(tasks.values()) == cohort["accepted_rows"]
    assert sum(help_counts.values()) == tasks["help"]
    source_rates = {}
    for source, counts in cohort["source_types"].items():
        total = counts["accepted"] + counts["excluded"]
        source_rates[source] = {**counts, "candidate": total,
                                "eligibility_rate": counts["accepted"] / total}
    label_rates = {}
    for label, counts in cohort["class_eligibility"]["help"].items():
        total = counts["accepted"] + counts["excluded"]
        label_rates[label] = {**counts, "candidate": total,
                              "eligibility_rate": counts["accepted"] / total}
    application_rates = {}
    for app, counts in cohort["applications"].items():
        total = counts["accepted"] + counts["excluded"]
        application_rates[app] = {"accepted": counts["accepted"],
                                  "excluded": counts["excluded"], "candidate": total,
                                  "eligibility_rate": counts["accepted"] / total}
    assert sum(v["candidate"] for v in source_rates.values()) == cohort["candidate_rows"]
    assert sum(v["accepted"] for v in label_rates.values()) == tasks["help"]
    assert sum(v["candidate"] for v in application_rates.values()) == cohort["candidate_rows"]
    return {
        "evidence": "measured cohort validation; no model predictions",
        "candidate_rows": cohort["candidate_rows"],
        "eligible_rows": cohort["accepted_rows"],
        "eligibility_rate": cohort["accepted_rows"] / cohort["candidate_rows"],
        "eligible_recordings": cohort["accepted_recordings"],
        "eligible_tasks": tasks,
        "help_label_counts": help_counts,
        "help_prevalence": help_counts["1"] / tasks["help"],
        "source_eligibility": source_rates,
        "help_label_eligibility": label_rates,
        "application_eligibility": application_rates,
        "support_gate_failures": cohort["support_gate_failures"],
        "support_gates_passed": cohort.get("support_gates_passed", False),
    }


def risks(p, c_fp, c_fn, c_q, rho):
    silent, act = c_fn * p, c_fp * (1 - p)
    ask = c_q + (1 - rho) * min(silent, act)
    return {"silent": silent, "ask": ask, "act": act}


def choice(p, costs):
    r = risks(p, **costs)
    return min(("silent", "ask", "act"), key=lambda a: r[a])


def realised_cost(action, label, costs, p):
    binary = costs["c_fn"] * label if action == "silent" else costs["c_fp"] * (1-label)
    if action == "ask":
        # Conditional expectation under an assumed response probability, not
        # an observed user outcome. An answer perfectly reveals the label.
        fallback = "silent" if costs["c_fn"]*p <= costs["c_fp"]*(1-p) else "act"
        fallback_cost = (costs["c_fn"]*label if fallback == "silent"
                         else costs["c_fp"]*(1-label))
        return costs["c_q"] + (1-costs["rho"]) * fallback_cost
    return binary


def load_predictions(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    required = {"row_id", "recording_id", "label", "probability", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV needs columns: {sorted(required)}")
    seen = set()
    for row in rows:
        if row["row_id"] in seen or not row["row_id"] or not row["recording_id"]:
            raise ValueError("row IDs must be unique and recording IDs nonempty")
        seen.add(row["row_id"])
        if row["label"] not in ("0", "1") or row["split"] != "test":
            raise ValueError("only binary held-out test rows are accepted")
        row["label"] = int(row["label"])
        row["probability"] = float(row["probability"])
        if not math.isfinite(row["probability"]) or not 0 <= row["probability"] <= 1:
            raise ValueError("probabilities must be finite and within [0,1]")
    return rows


def audit(rows, costs, baseline_prevalence, draws=2000, seed=2026):
    prevalence = sum(r["label"] for r in rows) / len(rows)
    constant = choice(baseline_prevalence, costs)
    grouped = {}
    for row in rows:
        base = realised_cost(constant, row["label"], costs, baseline_prevalence)
        model = realised_cost(choice(row["probability"], costs), row["label"], costs, row["probability"])
        grouped.setdefault(row["recording_id"], []).append((base, model))
    ids = sorted(grouped)
    def means(selected):
        pairs = [p for rid in selected for p in grouped[rid]]
        b = sum(p[0] for p in pairs) / len(pairs)
        m = sum(p[1] for p in pairs) / len(pairs)
        return b, m, b-m
    base, model, gain = means(ids)
    rng = random.Random(seed)
    boot = sorted(means([rng.choice(ids) for _ in ids])[2] for _ in range(draws))
    return {"evidence": "held-out predictions with assumed decision costs; no user-benefit claim",
            "rows": len(rows), "recordings": len(ids), "prevalence": prevalence,
            "baseline_prevalence_from_training": baseline_prevalence,
            "constant_action": constant, "constant_cost": base, "model_cost": model,
            "paired_gain": gain,
            "recording_bootstrap_95pct": [boot[int(.025*draws)], boot[int(.975*draws)-1]],
            "cost_assumptions": costs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", default="results/cohort60_validation/cohort_summary.json")
    ap.add_argument("--predictions", help="genuine held-out per-row predictions CSV")
    ap.add_argument("--baseline-prevalence", type=float,
                    help="help prevalence from training data; required with predictions")
    ap.add_argument("--output", default="results/guide_decision_audit.json")
    ap.add_argument("--c-fp", type=float, default=2)
    ap.add_argument("--c-fn", type=float, default=1)
    ap.add_argument("--c-q", type=float, default=.25)
    ap.add_argument("--rho", type=float, default=.8)
    args = ap.parse_args()
    costs = {"c_fp": args.c_fp, "c_fn": args.c_fn, "c_q": args.c_q, "rho": args.rho}
    if any(costs[k] < 0 for k in ("c_fp", "c_fn", "c_q")) or not 0 <= costs["rho"] <= 1:
        ap.error("costs must be nonnegative and rho in [0,1]")
    result = {"cohort": summary(json.loads(Path(args.cohort).read_text()))}
    p = result["cohort"]["help_prevalence"]
    no_info = risks(p, **costs)
    result["assumption_scenario"] = {
        "evidence": "descriptive in-sample label prevalence plus assumed costs/response; not user outcome",
        "cost_assumptions": costs, "no_information_action": choice(p, costs),
        "no_information_expected_cost": min(no_info.values())}
    if args.predictions:
        if args.baseline_prevalence is None or not 0 <= args.baseline_prevalence <= 1:
            ap.error("--baseline-prevalence from training is required in [0,1]")
        result["decision_audit"] = audit(load_predictions(args.predictions), costs,
                                         args.baseline_prevalence)
    else:
        result["decision_audit"] = {"status": "not run: held-out per-row predictions unavailable"}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
