"""Decision Card: a one-page reporting checklist for proactive assistants."""
from __future__ import annotations

from .regions import _as_costs, no_information, regions

FIELDS = [
    ("Intended deployment", "Applications, user population, task phase, interaction channel"),
    ("Action set", "e.g. silent / ask / act; what 'act' does; how users dismiss"),
    ("Costs", "c_FP, c_FN, c_Q with units and how they were elicited"),
    ("Response probability rho", "Point value or interval; source (measured / assumed)"),
    ("Fatigue model", "beta, gamma (decay), eta; ask-rate budget kappa if any"),
    ("Base rate per application", "pi per application and in aggregate; estimation sample"),
    ("Best constant action", "Action and expected cost J(pi) at the stated costs"),
    ("Theorem-1 regions", "t, ask interval [l, u] and whether it exists"),
    ("Model cost vs J(pi)", "Mean difference, recording-level paired CI, adjusted p"),
    ("Calibration", "Raw and recalibrated: debiased ECE, binned ECE, Brier, log-loss"),
    ("Cost after calibration", "Decision cost for each calibration map chosen on held-out data"),
    ("Boundary-local bound", "Estimated excess-cost bound near the decision boundaries"),
    ("Risk control", "Target false-intervention / missed-help rates, unit (recording/participant), "
                     "expected (CRC) or high-probability (LTT) guarantee"),
    ("Exchangeability unit", "What is assumed exchangeable and what is not known (e.g. participant IDs)"),
    ("Evidence of user benefit", "None / offline only / user study (design, N, outcomes)"),
]


def decision_card(costs=None, pi=None, values: dict | None = None) -> str:
    """Render a Markdown Decision Card; computed rows are filled when costs and pi are given."""
    values = dict(values or {})
    if costs is not None:
        c = _as_costs(costs)
        r = regions(c)
        values.setdefault("Costs", f"c_FP={c.c_fp:g}, c_FN={c.c_fn:g}, c_Q={c.c_q:g}")
        values.setdefault("Response probability rho", f"{c.rho:g} (state source)")
        iv = f"[{r.lower:.3f}, {r.upper:.3f}]" if r.ask_exists else "none"
        values.setdefault("Theorem-1 regions", f"t={r.t:.3f}; ask interval {iv}")
        if pi is not None:
            a, j = no_information(pi, c)
            values.setdefault("Best constant action", f"always {a}; J(pi)={j:.3f} at pi={pi:.3f}")
    lines = ["# Decision Card", "", "| Item | Value |", "|---|---|"]
    for k, hint in FIELDS:
        lines.append(f"| {k} | {values.get(k, '_' + hint + '_')} |")
    return "\n".join(lines) + "\n"
