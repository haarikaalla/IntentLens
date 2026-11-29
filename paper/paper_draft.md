# IntentLens-Causal: Agency-Aware Intervention-Value Learning for GUI Assistance

**Working manuscript / feasibility and software report. Not peer reviewed. Model-performance and intervention-effectiveness claims are not established.**

## 1. Abstract

AI assistants increasingly observe users' work and can offer help without an explicit request, but predicting that a user needs help is not equivalent to knowing that an intervention will benefit them. IntentLens-Causal studies assistance as an agency-constrained causal decision problem. Its observation layer represents chronological GUI activity; its understanding layer predicts behaviour, candidate-conditioned intent and annotated help need; and its decision layer estimates the incremental value of remaining silent, offering a hint, asking a clarification question or offering direct help. We contribute a reproducible feasibility audit of GUIDE, a pre-specified predictive evaluation framework, and a randomized micro-intervention protocol for identifying action-specific user outcomes. In an authorised 60-recording candidate cohort, we validated 1,068 media assets and 1,950 task rows under fixed temporal rules; 853 rows were eligible, but several pre-specified class-support gates failed. Consequently, no predictive or causal effectiveness result is claimed. This registered-report-style manuscript separates completed evidence from the experiments required to establish whether intervention-value learning improves the trade-off between task progress, interruption and user agency.

## 2. Introduction

An assistant must balance useful help against unwanted interruption. Repeated actions, pauses and changes of direction can indicate learning, exploration or difficulty. HCI therefore requires attention to agency and context, rather than treating every hesitation as an error. More fundamentally, a label that someone appears to need help does not reveal the outcome that would occur if the system interrupted them. Assistance is an intervention: it can accelerate progress, disrupt thought, reduce exploration, create dependence or be ignored.

We ask: **Can a temporally aware assistant estimate which intervention, if any, will improve a user's outcome while respecting an explicit attention and agency budget?** The paper separates five levels of evidence. Only the first—data feasibility—is currently complete.

![Evidence ladder from data feasibility to deployment validity](figures/evidence_ladder.svg)

## 3. Background and related work

Mixed-initiative interaction is established: Horvitz [1] discusses combining automated services and direct manipulation. GUIDE [2] supplies the behaviour, intent and help benchmark used here; those tasks and temporal GUI understanding are not our invention. ViT [3] is an established pretrained visual representation. Temperature scaling [4] and MC dropout [5] supply established calibration and uncertainty techniques. SelectiveNet [6] studies selective prediction and risk–coverage trade-offs; rejection does not automatically model the consequences of asking a person a question. Chen et al. [7] experimentally studied proactive programming assistance, demonstrating that proactive interface design and timing already have direct HCI precedent. Recent work on proactive agents [8] likewise frames waiting, asking and assisting as sequential decisions with burden and counterfactual value. Interruption budgets distinguish the frequency of questions from their user-attention cost [9]. These overlaps rule out a novelty claim based only on adding a temporal encoder, confidence calibration or a third action.

## 4. Research gap and proposed contribution

Prior work primarily leaves a gap between **predicting apparent need** and **estimating intervention benefit**. The proposed contribution is not a new probability threshold. It is a unified HCI evaluation in which action-specific outcomes are identified through randomized micro-interventions and optimized subject to an explicit attention/agency constraint.

The prospective contributions are:

1. a conceptual distinction between help need and causal assistance benefit;
2. a temporal visual context model evaluated without narration or audio leakage;
3. a randomized dataset of silence, hint, clarification and direct-help outcomes;
4. a constrained policy evaluated by task progress, interruption and agency—not classification accuracy alone; and
5. an evidence ladder that prevents offline prediction from being reported as user benefit.

The current verified contribution remains a reproducible feasibility audit and tested software implementation. Contributions 2–4 require the gated experiments in Sections 9–12.

## 5. Research questions and hypotheses

H1: temporal order improves prediction beyond single frames and order-free pooling. H2: held-out temperature scaling improves help NLL/Brier score. H3: help need is an imperfect proxy for action-specific intervention benefit. H4: a causal benefit policy improves preregistered task-progress–agency utility over a help-need threshold policy. H5: an explicit participant-specific interruption budget reduces perceived disruption without eliminating task benefit. None is supported or rejected by the current audit.

## 6. Dataset and preprocessing

GUIDE’s acquired annotation inventory contains 1,800 behaviour, 1,289 intent and 976 help-content/need rows. Missing media IDs, a quarantined alias and duplicate binary-help intervals leave 4,022 manifest-matched potential rows. Matching a URL is not proof of visible, decodable content. The approved reduced cohort targets all ten applications, both source types and both help labels, with proposed recording allocation 20/10/10/20 for training/validation/calibration/test.

No transcripts or audio enter visual experiments. Intent candidate text is used only to define that task’s choices; it cannot enter the help head. Eligible sequences require eight distinct decoded timestamps within the annotation and endpoint gaps at most 0.5 seconds. RGB frames are cached with aspect-preserving letterboxing. Pretrained-encoder normalisation is deferred until feature extraction. Missing labels are not fabricated.

## 7. Architecture

![IntentLens-Causal system architecture](figures/system_architecture.svg)

The implemented feature model supports a last-frame baseline, mean pooling and a chronological Transformer. Separate heads predict nine behaviour states and binary help need. Intent uses a visual-query/candidate-embedding scorer, not a classifier of universal A–D meanings. Loss terms include only valid labels. Frozen image/text encoders are loaded through standard pretrained APIs; pretrained extraction has not been run for this unsupported cohort.

The causal layer is deliberately separate. For user `u`, visual history `x` and action `a`, it estimates the effect relative to silence, `tau_a(x,u)`. It cannot be trained from GUIDE help labels because GUIDE does not observe alternative intervention outcomes. The dashed feedback path in Figure 2 therefore represents a proposed randomized study, not completed software evidence.

## 8. Mathematical selective-assistance formulation

For calibrated help probability p, define R_help=c_FP(1-p) and R_silent=c_FN p. The lowest-risk action is equivalent to a probability threshold c_FP/(c_FP+c_FN), with silence taking priority on ties. The analytically matched threshold must agree exactly; it cannot be presented as a weaker unrelated baseline.

For scenario analysis only, let c_Q be question cost and rho the probability of a response that perfectly reveals binary help need. With nonresponse preserving the initial decision, R_clarify=c_Q+(1-rho)min(R_help,R_silent). Choose the lowest expected cost across the three actions. These assumptions are optimistic and unobserved in GUIDE. Predictive uncertainty is not inserted as an arbitrary extra loss. An LLM cannot determine the intervention.

For the proposed causal study, let Y(a) be the potential task–agency outcome under action a. The conditional effect is tau_a(x,u)=E[Y(a)-Y(silent)|x,u]. The policy maximizes estimated effect minus interruption, agency and risk costs, subject to an expected intervention-budget constraint. Randomized propensities, overlap diagnostics and doubly robust estimation are required; otherwise the action effects are not identified.

## 9. Experimental methodology

The proposed protocol separates training, model-selection validation, scalar-temperature calibration and final test data. All tasks share recording groups. Compare identical eligible examples and frozen encoders; fix seeds, masks and preprocessing. Three seeds, a small prespecified hyperparameter grid and paired recording-level bootstrap intervals are proposed. The participant mapping is unavailable, so neither split independence nor bootstrap intervals establish participant-level generalisation.

Prediction metrics include macro-F1, balanced accuracy, per-class reports, help AUROC/average precision, and candidate-selection accuracy. Calibration uses NLL, Brier score and reliability diagrams with bin counts. Policy evaluation reports unnecessary-help and missed-help rates, question rates, scenario cost and a clearly defined predictive risk–coverage/AURC calculation. Record latency, memory and parameter count only when measured in a real run.

## 10. Baselines and ablations

Implemented components include majority and XGBoost visual-feature baselines for behaviour/help; screenshot, mean-pooling and Transformer models; single-task filtering and masked multi-task losses; scalar temperature scaling; MC dropout; probability aggregation for independently trained ensemble members; and cost policies. The intent candidate scorer avoids an invalid global four-class target. Planned ablations isolate temporal order, multi-task learning and calibration. OCR and real clarification-response modelling remain deferred. A helper for aggregating ensemble probabilities is not an executed deep-ensemble experiment.

## 11. Results actually measured

### 11.1 Evidence-status matrix

| Claim family | Required evidence | Status | Permitted conclusion |
|---|---|---|---|
| Data feasibility | Asset/interval validation | **Measured** | Eligible counts and exclusions may be reported |
| Temporal prediction | Locked matched test predictions | **NOT RUN** | No accuracy or F1 improvement claim |
| Calibration | Held-out calibration outputs | **NOT RUN** | No ECE/NLL/Brier improvement claim |
| Selective policy | Saved predictions over fixed costs | **NOT RUN on GUIDE** | Formula and software correctness only |
| Intervention benefit | Randomized human outcomes | **NOT RUN** | No productivity, agency or satisfaction claim |

| Quantity | Observed |
|---|---:|
| Approved media assets validated | 1,068 |
| Assets with eligible video streams | 1,052 |
| Proposed annotation rows checked | 1,950 |
| Temporally eligible task rows | 853 |
| Eligible behaviour / intent / help rows | 424 / 248 / 181 |
| Eligible unique intervals | 811 |
| Recordings retaining eligible rows | 59 |
| Endpoint-coverage exclusions | 1,065 |
| No-video / insufficient-frame row exclusions | 16 / 16 |

Within this targeted cohort, full-recording sources yielded 682 eligible rows and no interval exclusions; clip-based sources yielded 171 eligible and 1,097 excluded rows. This comparison is descriptive and confounded by recording selection and source availability. It is not a release-wide defect estimate or proof that all full recordings are valid.

The proposed help partitions retain 18/21 negative/positive rows in training, 15/29 in validation, 16/34 in calibration and 19/29 in test. They fail the agreed support floors. Consequently there are no GUIDE-trained model results, calibration improvements, policy improvements, p-values or experimental superiority claims.

### 11.2 Publication result tables to be populated by executed scripts

| Model | Temporal input | Behaviour macro-F1 | Intent accuracy | Help AUPRC | Status |
|---|---|---:|---:|---:|---|
| Majority | No | — | — | — | NOT RUN |
| XGBoost frozen features | No | — | — | — | NOT RUN |
| Last-frame frozen encoder | No | — | — | — | NOT RUN |
| Mean temporal pooling | Yes, unordered | — | — | — | NOT RUN |
| Temporal Transformer | Yes, ordered | — | — | — | NOT RUN |
| Multi-task temporal model | Yes, ordered | — | — | — | NOT RUN |

| Policy | False intervention rate | Missed-help rate | Expected cost | Task–agency utility | Evidence |
|---|---:|---:|---:|---:|---|
| Always silent | — | — | — | N/A | NOT RUN |
| Always help | — | — | — | N/A | NOT RUN |
| Help-need threshold | — | — | — | — | NOT RUN |
| Calibrated expected-cost rule | — | — | — | — | NOT RUN |
| Causal agency-constrained policy | N/A | N/A | N/A | — | HUMAN STUDY REQUIRED |

## 12. Ablation study

Benchmark ablations were not executed because support requirements failed. Software tests verify candidate-permutation behaviour, masking of missing labels, pooling invariance, order sensitivity, calibration properties and decision-rule equivalence. Synthetic test fixtures are not benchmark examples or evidence for the hypotheses.

## 13. Error analysis

This stage analyses media eligibility errors, not model mistakes. Empty video edit lists account for delayed presentation in the examined pilot files. In a controlled example, ignoring an edit list changed timing but produced the same 40 decoded frames with the same ordered pixel hash. No early pixels were recovered. A keyframe-related export problem is plausible, but the absence of same-recording originals prevents causal attribution to capture versus packaging. No timestamp correction was applied.

## 14. Limitations

The cohort is annotation-aware and cost-aware rather than population-random. Excluding delayed or stationary sequences may disproportionately remove preparation, thought or exploration. The participant mapping is missing. Semantic intent is candidate-conditioned, and those texts may contain benchmark shortcuts. Offline annotated intervals are not an always-on intervention setting. The clarification outcome model is hypothetical. Randomized micro-interventions may still exhibit carry-over, demand effects and limited ecological validity. A composite task–agency outcome encodes normative weights that require transparent sensitivity analysis. A complete study requires an approved cohort amendment and an ethics-cleared human protocol.

## 15. Ethical considerations

Respect the publishers’ access and attribution conditions. Recordings, screenshots, raw annotations, credentials and learned checkpoints are not included in the GitHub publication. No participant identity is inferred from filenames. Human benefit requires a properly designed user study; offline predictions alone cannot establish agency, productivity or satisfaction gains. Suppress unsupported claims when evidence is insufficient.

## 16. Conclusion

The audit exposed a material gap between accessible media and temporally usable labels. More importantly, the reframed research distinguishes predicting help need from estimating whether help causes benefit. The resulting programme combines temporal GUI understanding, calibrated prediction and randomized intervention evidence while treating user attention and agency as constrained resources. The effectiveness claim remains open: the validated cohort does not satisfy its predictive protocol, and causal HCI evidence has not yet been collected.

## 17. References

1. Eric Horvitz. *Principles of Mixed-Initiative User Interfaces*. CHI, 1999. [Publisher-author page](https://www.microsoft.com/en-us/research/publication/principles-mixed-initiative-user-interfaces/).
2. Saelyne Yang, Jaesang Yu, Yi-Hao Peng, Kevin Qinghong Lin, Jae Won Cho, Yale Song, Juho Kim. *GUIDE: A Benchmark for Understanding and Assisting Users in Open-Ended GUI Tasks*. CVPR, 2026. [Paper](https://arxiv.org/abs/2603.25864).
3. Alexey Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR, 2021. [Paper](https://arxiv.org/abs/2010.11929).
4. Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML, PMLR 70:1321–1330, 2017. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html).
5. Yarin Gal, Zoubin Ghahramani. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*. ICML, PMLR 48:1050–1059, 2016. [Proceedings](https://proceedings.mlr.press/v48/gal16.html).
6. Yonatan Geifman, Ran El-Yaniv. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option*. ICML, PMLR 97:2151–2159, 2019. [Proceedings](https://proceedings.mlr.press/v97/geifman19a.html).
7. Valerie Chen, Alan Zhu, Sebastian Zhao, Hussein Mozannar, David Sontag, Ameet Talwalkar. *Need Help? Designing Proactive AI Assistants for Programming*. CHI, 2025. [DOI](https://doi.org/10.1145/3706598.3714002).
8. Yan Tang, Tingyu Cao, Yuanbo Tang, Huaze Tang, Keer Hu. *Proactive Service Agents: A Unified Decision Framework, Methods, and Evaluation*. arXiv:2609.03727, 2026. [Paper](https://arxiv.org/abs/2609.03727).
9. Xuanming Zhang et al. *Ask Less, Ask Better: Allocating User Attention in Proactive LLM Agents with Interruption Budgets*. arXiv:2610.24411, 2026. [Paper](https://arxiv.org/abs/2610.24411).
10. Shachi Deshpande, Volodymyr Kuleshov. *Calibrated and Conformal Propensity Scores for Causal Effect Estimation*. UAI, PMLR 244:1083–1111, 2024. [Proceedings](https://proceedings.mlr.press/v244/deshpande24a.html).
