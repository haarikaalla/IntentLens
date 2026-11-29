# ACM journal submission readiness

**Target fit:** ACM Transactions on Interactive Intelligent Systems (TiiS) is the primary target because the work jointly studies intelligent decision making and interaction design. ACM Transactions on Computer-Human Interaction (TOCHI) is a possible stretch target only after a rigorous human study establishes a substantial HCI contribution. Journal submissions are normally rolling; confirm the current journal site immediately before submission.

## Current decision

**Not ready for submission as an effectiveness paper.** The repository contains a verified data-feasibility study and tested research software, but no GUIDE-trained benchmark result and no randomized intervention outcome. Submitting the present manuscript as if it demonstrated better assistance would be misleading.

## Required evidence gates

| Gate | Evidence required | Current state | Submission consequence |
|---|---|---|---|
| G1: dataset support | Frozen cohort with prespecified class/group support | Failed on the validated 60-recording cohort | Expand cohort or narrow claims before training |
| G2: offline prediction | Locked test predictions for all declared baselines | Not executed | No prediction-superiority claim |
| G3: calibration | Separate calibration partition and locked reliability results | Not executed | No calibrated-policy improvement claim |
| G4: policy evaluation | Prespecified cost grid and saved per-example actions | Implemented, not executed on GUIDE | Only mathematical/software claims allowed |
| G5: causal HCI evidence | Ethics-cleared randomized intervention study | Not started | No claim about productivity, agency or user benefit |
| G6: reproducibility | Versioned data/model/config/prediction hashes | Implemented for audit; pending model runs | Complete before submission |
| G7: authorship/policy | Author contributions, ORCIDs, AI-use disclosure, conflicts | Pending author action | Required before submission |

## Proposed journal contribution

The paper should not claim that temporal intent prediction, calibration or cost thresholds are individually novel. Its central claim should be tested as follows:

> A help-need classifier is not an intervention policy. An agency-aware policy should estimate the incremental benefit of each assistance action relative to silence and intervene only when that benefit exceeds interruption, agency and uncertainty costs.

The full paper combines:

1. a reproducible GUIDE media/annotation feasibility audit;
2. a visual temporal model for constructing decision context;
3. calibrated offline prediction baselines;
4. a randomized micro-intervention study that identifies action-specific outcomes;
5. a causal policy with an explicit user-attention budget; and
6. participant-level analysis of benefit, burden and heterogeneity.

## Submission package checklist

- [ ] Obtain supervisor and institutional ethics determination **before** recruiting participants.
- [ ] Preregister confirmatory hypotheses, exclusions, primary outcome and analysis.
- [ ] Freeze an adequately supported cohort and participant-/recording-safe splits.
- [ ] Execute baselines and save predictions, metrics, configurations and logs.
- [ ] Run pilot study; use its variance for a formal power analysis.
- [ ] Run confirmatory randomized study with recorded assignment propensities.
- [ ] Report null and adverse effects, not only favourable cost settings.
- [ ] Perform participant-level or cluster-aware uncertainty analysis.
- [ ] Complete accessibility descriptions for every figure.
- [ ] Add author names, affiliations, contributions, ORCIDs and acknowledgements.
- [ ] Add ACM-required disclosure of generative-AI assistance where applicable.
- [ ] Verify current TiiS/TOCHI scope, template, fees and policy on submission day.
- [ ] Submit to only one venue at a time.

The repository includes `acm_manuscript.tex` in ACM review mode. It is a submission shell, not a finished article: author metadata, a verified BibTeX database, executed results, ethics information and venue-specific declarations remain required.

## Claims allowed today

The current work may claim that 1,068 approved media assets and 1,950 proposed annotation rows were validated under a declared temporal rule; that 853 rows remained eligible; that the proposed cohort failed its support gates; and that the software tests pass. It may not claim improved prediction, calibrated decision quality, user satisfaction, preserved agency or causal benefit.

