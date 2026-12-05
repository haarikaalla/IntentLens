# From the Springer draft to an empirical HCI paper

## Evidence inventory, 5 December 2026

The draft *Ask, Act or Stay Silent* develops action regions, value-of-information,
attention budgets, response adaptation and risk control. Its numerical policy results
are simulations under assumed costs, response rates and fatigue. Its real-data section
reanalyses reported aggregate results on 441 GUIDE help rows from 95 recordings.
The draft says per-example out-of-fold predictions were not retained, the paired test
is pending and its `askwhen` package is not yet public. The public IntentLens main
branch separately verifies 181 eligible help rows in a 60-recording candidate cohort;
its prespecified support gates fail. The two cohorts must not be merged or compared
as if they were the same evaluation.

## Current reproducible result

`python analysis/guide_decision_audit.py` regenerates the measured cohort counts,
eligibility rate, help prevalence, source/application/label attrition and support status
from the checked-in summary. In this targeted candidate cohort, full-recording rows
were 682/682 eligible (100%), while clip rows were 171/1,268 eligible (13.5%).
Help labels were similarly retained: 68/169 no-help rows (40.2%) and 113/286
help-needed rows (39.5%). This is a useful warning about source-dependent selection,
even though the binary help-label proportions are similar. It is not a release-wide
media failure rate and does not show that one source *caused* the difference; source,
recording choice and application are confounded.
Its JSON output explicitly marks the model decision audit as unrun. These are data
feasibility results, not assistant effectiveness results.

For a real predictive audit, provide **held-out, per-row** probabilities with columns
`row_id,recording_id,label,probability,split`, where `split` is `test`, plus a prevalence
estimated only from the training partition. Then run:

```sh
python analysis/guide_decision_audit.py \
  --predictions path/to/genuine_test_predictions.csv \
  --baseline-prevalence TRAIN_HELP_PREVALENCE \
  --output results/guide_decision_audit.json
```

The script reports expected cost under declared *assumed* response and error costs,
the training-selected constant action, paired gain, and a recording-level bootstrap
interval. A nonresponse follows the action selected from the prediction. It does not
estimate actual intervention benefit. Keep prediction provenance, model version,
split manifest, calibration procedure and data licence with any reported result.
Do not use this audit to bypass the current support gate.

## Empirical contribution to test

**Question:** Does a limited, context-sensitive clarification policy improve task
progress without increasing unwanted interruption or reducing perceived agency,
relative to a fixed assistance rule?

Start with one or two applications and repeatable novice tasks. Pilot the interface
and task scoring before fixing a confirmatory sample size. Randomise eligible
intervention opportunities within participant; counterbalance task order, log action
assignment probabilities, and record ignored or dismissed questions. Compare silence,
a fixed/help-need policy, and a budgeted clarification policy. Any direct-help arm
needs distinct content and a clear outcome comparison.

Prespecify one primary task outcome (for example blinded task-progress scoring at a
fixed time), with interruption count, response latency, recovery time, perceived
control, workload and unwanted-help ratings as secondary outcomes. Analyse by
intention to treat with participant-clustered uncertainty. Report adverse and null
effects, carryover, task differences and policy sensitivity to elicited costs. Obtain
the appropriate institutional ethics determination before recruiting.

`analysis/hci_study_analysis.py` provides a working, participant-paired descriptive
analysis for completed randomized trials. It accepts a CSV with
`participant_id,trial_id,condition,assigned_probability,task_progress,unwanted_interruption`
and reports budgeted-versus-silent and budgeted-versus-fixed differences with
participant bootstrap intervals. No human trial file is included or simulated as a
study result. Assignment probabilities are retained for a later preregistered causal
analysis; this initial script does not estimate heterogeneous causal effects or adjust
for unequal opportunity assignment. The pilot should establish the scoring scale,
measurement reliability and final analysis plan before a confirmatory run.

## Manuscript changes after evidence exists

1. Keep theory and simulated examples labelled as conditional mechanisms.
2. Replace the current abstract's leading empirical claim only after the 441-row
   paired audit is reproducible or explicitly state it remains aggregate-only.
3. Put the measured user outcome and its uncertainty at the centre of the HCI claim.
4. Distinguish GUIDE help-need labels from causal benefit of an intervention.
5. Release the study protocol, analysis code, de-identified event schema and a
   data dictionary; retain recordings under consent and access rules.
