# askwhen

Decision tools for proactive assistants that choose between **staying silent**, **asking a clarification question**, and **acting**. It accompanies the manuscript *"Ask, Act or Stay Silent: Decision Geometry, Fatigue-Aware and User-Adaptive Clarification, and a No-Information Audit of Proactive GUI Assistance"*.

Dependencies: `numpy`, `scipy`. Python ≥ 3.10. MIT licence.

```bash
pip install -e .[test]
pytest -q
```

## Modules

| Module | What it provides | Paper result |
|---|---|---|
| `askwhen.regions` | `Costs`, closed-form ask/act/silent regions, the no-information (best constant) action, plug-in and realised costs, label-shift boundaries, minimax-regret action, kink representation and the value-of-information decomposition | Thm 1, Cor 3, Prop 4 (VOI), Props on robust ρ and label shift |
| `askwhen.bounds` | Excess decision cost, global ECE bound, boundary-local bound (exact and worst-case slope gap), crossing-ECE bound | Thm 2, Thm 5 |
| `askwhen.calibration` | Binned and debiased ECE, Brier, log-loss; Platt, temperature (optionally regularised), isotonic (PAV), histogram binning; cross-validated map selection | Sec. 6 |
| `askwhen.conformal` | Group means, recording/participant-level conformal risk control, Learn-then-Test with Hoeffding–Bentkus p-values, joint false-intervention / missed-help certification | Sec. 5 |
| `askwhen.fatigue` | Fatigue state, discounted DP, effective question cost, ask-rate budget (Lagrangian + two-policy mixture, LP check), periodic schedules and the always-ask condition | Thms 6–7, Prop 8 |
| `askwhen.adaptive` | Oracle, always-ask, plug-in, minimax, greedy, UCB and Thompson-sampling policies with partial feedback | Thm 9, Lemma 10 |
| `askwhen.audit` | AUROC, paired recording-level bootstrap, Holm correction, decision curves, (ρ, c_Q) sensitivity map, cross-fitted recalibration | Phase-1 audit |
| `askwhen.card` | Markdown Decision Card | Appendix |

## Example

```python
from askwhen import Costs, regions, no_information, voi_decomposition, decision_card
c = Costs(c_fp=2, c_fn=1, c_q=0.25, rho=0.8)
regions(c)                    # t=0.667, ask interval (0.3125, 0.84375)
no_information(287/441, c)    # ('ask', 0.380...)
print(decision_card(c, 287/441))
```

## Scope and limitations

The functions implement the stated mathematical model. They do not estimate costs, the response probability ρ or fatigue parameters; these must be elicited or measured (see the study protocol in the paper appendix). No claim of user benefit follows from using this package.

## Citation

See `CITATION.cff`. A Zenodo DOI will be minted from a tagged GitHub release (`.zenodo.json`).
