# IntentLens: Calibrated Selective Assistance for User-Aware Intelligent Interfaces

**Working manuscript / feasibility and software report. Not peer reviewed. Model-performance and intervention-effectiveness claims are not established.**

## 1. Abstract

IntentLens investigates whether calibrated visual predictions and explicit interruption costs can improve selective assistance in GUI workflows. We implement a reproducible data pipeline and a research toolkit for frozen visual representations, temporal modelling, task-specific prediction, calibration and decision-cost evaluation. An authorised, annotation-aware cohort comprised 1,950 task rows associated with 1,068 media assets. After validating every asset and interval under fixed temporal rules, 853 rows remained eligible. Several prespecified class-support requirements failed, so the planned model experiments were not executed. This report presents the measured feasibility findings, tested software and proposed evaluation, without claiming predictive or HCI improvements.

## 2. Introduction

An assistant must balance useful help against unwanted interruption. Repeated actions, pauses and changes of direction can indicate learning, exploration or difficulty. HCI therefore requires attention to agency and context, rather than treating every hesitation as an error. Our question concerns the trade-off between unnecessary assistance and missed help under uncertainty.

## 3. Background and related work

Mixed-initiative interaction is established: Horvitz [1] discusses combining automated services and direct manipulation. GUIDE [2] supplies the behaviour, intent and help benchmark used here; those tasks and temporal GUI understanding are not our invention. ViT [3] is an established pretrained visual representation. Temperature scaling [4] and MC dropout [5] supply established calibration and uncertainty techniques. SelectiveNet [6] studies selective prediction and risk–coverage trade-offs; rejection does not automatically model the consequences of asking a person a question.

## 4. Research gap and proposed contribution

The intended contribution is an empirical comparison of temporal and calibrated predictions under explicit interruption costs on a carefully audited GUI cohort. We do not claim first-of-kind proactive assistance, novel intent classification or a new decision-theoretic threshold. The current verified contribution is a reproducible feasibility audit and tested software implementation. The main effectiveness claim remains untested.

## 5. Research questions and hypotheses

H1: temporal order improves prediction beyond single frames and order-free pooling. H2: held-out temperature scaling improves help NLL/Brier score. H3: calibrated predictions improve expected costs across prespecified interruption-cost scenarios. H4: multi-task learning improves help prediction over matched single-task learning. None is supported or rejected by the current audit, which does not test model performance.

## 6. Dataset and preprocessing

GUIDE’s acquired annotation inventory contains 1,800 behaviour, 1,289 intent and 976 help-content/need rows. Missing media IDs, a quarantined alias and duplicate binary-help intervals leave 4,022 manifest-matched potential rows. Matching a URL is not proof of visible, decodable content. The approved reduced cohort targets all ten applications, both source types and both help labels, with proposed recording allocation 20/10/10/20 for training/validation/calibration/test.

No transcripts or audio enter visual experiments. Intent candidate text is used only to define that task’s choices; it cannot enter the help head. Eligible sequences require eight distinct decoded timestamps within the annotation and endpoint gaps at most 0.5 seconds. RGB frames are cached with aspect-preserving letterboxing. Pretrained-encoder normalisation is deferred until feature extraction. Missing labels are not fabricated.

## 7. Architecture

The implemented feature model supports a last-frame baseline, mean pooling and a chronological Transformer. Separate heads predict nine behaviour states and binary help need. Intent uses a visual-query/candidate-embedding scorer, not a classifier of universal A–D meanings. Loss terms include only valid labels. Frozen image/text encoders are loaded through standard pretrained APIs; pretrained extraction has not been run for this unsupported cohort. See `docs/architecture.md` for the diagram and explicit execution boundary.

## 8. Mathematical selective-assistance formulation

For calibrated help probability p, define R_help=c_FP(1-p) and R_silent=c_FN p. The lowest-risk action is equivalent to a probability threshold c_FP/(c_FP+c_FN), with silence taking priority on ties. The analytically matched threshold must agree exactly; it cannot be presented as a weaker unrelated baseline.

For scenario analysis only, let c_Q be question cost and rho the probability of a response that perfectly reveals binary help need. With nonresponse preserving the initial decision, R_clarify=c_Q+(1-rho)min(R_help,R_silent). Choose the lowest expected cost across the three actions. These assumptions are optimistic and unobserved in GUIDE. Predictive uncertainty is not inserted as an arbitrary extra loss. An LLM cannot determine the intervention.

## 9. Experimental methodology

The proposed protocol separates training, model-selection validation, scalar-temperature calibration and final test data. All tasks share recording groups. Compare identical eligible examples and frozen encoders; fix seeds, masks and preprocessing. Three seeds, a small prespecified hyperparameter grid and paired recording-level bootstrap intervals are proposed. The participant mapping is unavailable, so neither split independence nor bootstrap intervals establish participant-level generalisation.

Prediction metrics include macro-F1, balanced accuracy, per-class reports, help AUROC/average precision, and candidate-selection accuracy. Calibration uses NLL, Brier score and reliability diagrams with bin counts. Policy evaluation reports unnecessary-help and missed-help rates, question rates, scenario cost and a clearly defined predictive risk–coverage/AURC calculation. Record latency, memory and parameter count only when measured in a real run.

## 10. Baselines and ablations

Implemented components include majority and XGBoost visual-feature baselines for behaviour/help; screenshot, mean-pooling and Transformer models; single-task filtering and masked multi-task losses; scalar temperature scaling; MC dropout; probability aggregation for independently trained ensemble members; and cost policies. The intent candidate scorer avoids an invalid global four-class target. Planned ablations isolate temporal order, multi-task learning and calibration. OCR and real clarification-response modelling remain deferred. A helper for aggregating ensemble probabilities is not an executed deep-ensemble experiment.

## 11. Results actually measured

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

## 12. Ablation study

Benchmark ablations were not executed because support requirements failed. Software tests verify candidate-permutation behaviour, masking of missing labels, pooling invariance, order sensitivity, calibration properties and decision-rule equivalence. Synthetic test fixtures are not benchmark examples or evidence for the hypotheses.

## 13. Error analysis

This stage analyses media eligibility errors, not model mistakes. Empty video edit lists account for delayed presentation in the examined pilot files. In a controlled example, ignoring an edit list changed timing but produced the same 40 decoded frames with the same ordered pixel hash. No early pixels were recovered. A keyframe-related export problem is plausible, but the absence of same-recording originals prevents causal attribution to capture versus packaging. No timestamp correction was applied.

## 14. Limitations

The cohort is annotation-aware and cost-aware rather than population-random. Excluding delayed or stationary sequences may disproportionately remove preparation, thought or exploration. The participant mapping is missing. Semantic intent is candidate-conditioned, and those texts may contain benchmark shortcuts. Offline annotated intervals are not an always-on intervention setting. The clarification outcome model is hypothetical. A complete training/evaluation study requires an approved cohort amendment or explicitly narrower protocol.

## 15. Ethical considerations

Respect the publishers’ access and attribution conditions. Recordings, screenshots, raw annotations, credentials and learned checkpoints are not included in the GitHub publication. No participant identity is inferred from filenames. Human benefit requires a properly designed user study; offline predictions alone cannot establish agency, productivity or satisfaction gains. Suppress unsupported claims when evidence is insufficient.

## 16. Conclusion

The audit exposed a material gap between accessible media and temporally usable labels. The resulting toolkit makes data eligibility, calibration assumptions and decision costs explicit. The planned scientific effectiveness claim remains open because the validated cohort does not satisfy its prespecified protocol.

## 17. References

1. Eric Horvitz. *Principles of Mixed-Initiative User Interfaces*. CHI, 1999. [Publisher-author page](https://www.microsoft.com/en-us/research/publication/principles-mixed-initiative-user-interfaces/).
2. Saelyne Yang, Jaesang Yu, Yi-Hao Peng, Kevin Qinghong Lin, Jae Won Cho, Yale Song, Juho Kim. *GUIDE: A Benchmark for Understanding and Assisting Users in Open-Ended GUI Tasks*. CVPR, 2026. [Paper](https://arxiv.org/abs/2603.25864).
3. Alexey Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR, 2021. [Paper](https://arxiv.org/abs/2010.11929).
4. Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML, PMLR 70:1321–1330, 2017. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html).
5. Yarin Gal, Zoubin Ghahramani. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*. ICML, PMLR 48:1050–1059, 2016. [Proceedings](https://proceedings.mlr.press/v48/gal16.html).
6. Yonatan Geifman, Ran El-Yaniv. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option*. ICML, PMLR 97:2151–2159, 2019. [Proceedings](https://proceedings.mlr.press/v97/geifman19a.html).
