"""Analyse a completed randomized HCI pilot/study at participant level.

CSV columns: participant_id, trial_id, condition, assigned_probability,
task_progress, unwanted_interruption. Conditions: silent, fixed, budgeted.
Scores task_progress and unwanted_interruption must be in [0,1].
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

CONDITIONS = ("silent", "fixed", "budgeted")


def analyse(rows, draws=2000, seed=2026):
    seen = set()
    by_person = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pid, tid, condition = r["participant_id"], r["trial_id"], r["condition"]
        if not pid or not tid or (pid, tid) in seen or condition not in CONDITIONS:
            raise ValueError("invalid participant, trial or condition")
        seen.add((pid, tid))
        probability = float(r["assigned_probability"])
        progress = float(r["task_progress"])
        unwanted = float(r["unwanted_interruption"])
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (probability, progress, unwanted)) or probability == 0:
            raise ValueError("probability, progress and interruption must be finite within [0,1]")
        by_person[pid][condition].append((progress, unwanted))
    if not by_person:
        raise ValueError("no trials")
    def participant_mean(pid, condition, metric):
        vals = by_person[pid][condition]
        return sum(v[metric] for v in vals) / len(vals)
    out = {"evidence": "observed randomized trial outcomes; descriptive paired analysis",
           "participants": len(by_person), "trials": len(rows), "comparisons": {}}
    rng = random.Random(seed)
    for comparator in ("silent", "fixed"):
        eligible = sorted(p for p in by_person if by_person[p]["budgeted"] and by_person[p][comparator])
        if not eligible:
            out["comparisons"][f"budgeted_vs_{comparator}"] = {"status": "no paired participants"}
            continue
        differences = {
            metric: [participant_mean(p, "budgeted", index)-participant_mean(p, comparator, index)
                     for p in eligible]
            for metric, index in (("task_progress", 0), ("unwanted_interruption", 1))}
        metrics = {}
        for name, values in differences.items():
            estimates = sorted(sum(rng.choice(values) for _ in values)/len(values)
                               for _ in range(draws))
            metrics[name] = {"mean_difference": sum(values)/len(values),
                             "participant_bootstrap_95pct": [estimates[int(.025*draws)], estimates[int(.975*draws)-1]]}
        out["comparisons"][f"budgeted_vs_{comparator}"] = {
            "paired_participants": len(eligible), "metrics": metrics}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.trials, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"participant_id", "trial_id", "condition", "assigned_probability",
                    "task_progress", "unwanted_interruption"}
        if not required.issubset(reader.fieldnames or []):
            ap.error(f"CSV needs columns: {sorted(required)}")
        result = analyse(list(reader))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
