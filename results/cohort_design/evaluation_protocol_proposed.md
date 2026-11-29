# Proposed evaluation protocol — approval required

This document is a proposal, not a report of trained models or a final split. No training or expanded downloads have been authorised. The original eight-distinct-frame and 0.5-second endpoint rules remain unchanged.

## Scope and hypotheses stated in advance

The initial study is an exploratory, offline evaluation on eligible annotated GUIDE intervals. It cannot establish continuous real-time interruption quality, productivity or satisfaction. The model can observe frames up to an interval's endpoint, not future frames. Endpoint-based annotation availability is itself an offline sampling assumption.

H1: chronological temporal modelling improves behaviour macro-F1 and help discrimination over a screenshot and order-free pooling using identical eligible examples and the same frozen encoder. Compare the last eligible frame, mean pooling and a small temporal Transformer. A shuffled-order control helps separate temporal order from simply seeing more images. Intent is candidate scoring: A–D are positions of sample-specific options, not four stable intent classes.

H2: temperature scaling fitted only on the calibration partition reduces help NLL/Brier score versus the same checkpoint before calibration. ECE is secondary and sample-sensitive. Report adverse results and uncertainty; an improvement is not assumed.

H3: calibrated predictions reduce offline decision cost across a prespecified range of interruption costs versus uncalibrated predictions and simple baselines. With a fixed binary loss matrix, the Bayes action is exactly a probability threshold. A matched analytical-threshold baseline must therefore produce identical decisions; this equivalence is a correctness check, not a claimed novel improvement.

H4: multi-task learning helps the primary help task relative to identical single-task features and capacity controls. Use masks for valid task labels and no transfer of labels across neighbouring or overlapping intervals. Stop this comparison if eligible task support is inadequate.

Clarification is a scenario analysis, not a causal claim: GUIDE does not observe the response to our proposed question or the resulting user benefit. No hypothesis of improved user experience is testable without new intervention data.

## Cohort and split use

Use the proposed recording assignments only after review and media validation. The same recording remains in one partition across every task and overlapping interval. Review support after exclusions; do not redistribute examples across splits to improve model performance. Document any revised cohort as a new version before training, requiring approval. Reserve assignments and acquisition priority must be fixed before inspecting model outcomes.

Training: learn model parameters and majority frequencies. Validation: early stopping, limited architecture choices, threshold choices, and cost-scenario selection fixed before test access. Calibration: fit one positive scalar temperature per eligible head after checkpoint selection; no architecture selection or threshold tuning. Test: one final locked comparison, with all planned models evaluated on identical eligible rows per task.

Proposed recording allocation for the 60-recording balanced candidate: 20 training, 10 validation, 10 calibration, 20 test. Every application has 2/1/1/2 recordings. All four partitions include full-video and clip-based sources overall; Canva has no released full-video source. These are known-application, new-recording comparisons. They are not unseen-participant or unseen-application evaluations.

Support floors in `support_gates.json` are pragmatic exploratory gates, not statistical power guarantees. Apply them again after every media and interval check. Require every behaviour class, both help labels, and valid intent candidate sets. Small calibration/test samples make per-application and per-class conclusions particularly uncertain. If a gate fails, return for cohort expansion or narrower claims; do not loosen temporal eligibility silently.

## Input fairness and leakage controls

Primary inputs: visual frames only. Candidate texts are necessary only for intent candidate scoring. No audio, narration, transcript, help-content options, filenames, recording IDs, application identifiers or annotation-derived behaviour/intent labels enter the help predictor. Ground-truth application is for audit and stratification, not a feature. OCR is a separately declared visual-derived ablation, deferred until an extraction method is fixed. Text-only candidate and shuffled-option checks detect answer-position and wording shortcuts for intent.

Use a shared frozen pretrained visual encoder and processor for visual model comparisons. Fit classical model preprocessing on training data only. Fit any label weighting on training labels only. Identical temporal eligibility prevents a temporal model from being evaluated on an easier subset than the screenshot baseline. Multiple task rows that share a physical interval are not independent evidence; report unique intervals and recordings alongside row counts.

## Initial execution budget after separate approval

Start with majority baselines and an engineered/frozen-visual-feature classical model, then last-frame and pooled frozen features. Only proceed to the temporal Transformer if support survives. Use three fixed training seeds (2026, 2027, 2028); keep the approved data split fixed. Limit early model selection to a small declared grid (at most three configurations per architecture). Do not train a large image encoder from scratch. Decide the precise pretrained checkpoint, feature dimension, sequence length and dependency versions before feature extraction; record its licence and revision.

Temperature scaling is the initial uncertainty method. MC dropout is the next ablation if training/dropout semantics are valid; deep ensembles are optional and require a separate compute estimate. No ensemble performance is promised. Fitting frozen-feature models on CPU is an available fallback, but actual latency and training memory must be measured rather than predicted as results.

## Decision rule and clarification assumptions

Let p be calibrated P(help needed | visual context). For false-intervention cost c_FP and missed-help cost c_FN, use L(help)=c_FP(1-p), L(silent)=c_FN p. Select the smaller loss; the equivalent help threshold is c_FP/(c_FP+c_FN). Ties use STAY_SILENT, fixed before evaluation. Compare always-help, always-silent, p>=0.5, a validation-selected threshold, and the matched analytical threshold.

For exploratory clarification scenarios, assume a question costs c_Q and, with probability rho, returns perfect information about binary help need. With no response, retain the original decision. Then L(clarify)=c_Q+(1-rho) min[L(help),L(silent)]. Select the minimum of all three expected costs. This is a transparent optimistic value-of-information model, not an observed user-response process. Imperfect responses and state-dependent question costs require additional sensitivity analyses or new data. The LLM may phrase an explanation but cannot select the action.

Prespecify c_FN=1 and c_FP in {0.25, 0.5, 1, 2, 4}; c_Q in {0.05, 0.1, 0.25, 0.5}; rho in {0, 0.5, 1}. Report the full grid, including regimes where clarification is never optimal. rho=0 must never improve over the binary rule when c_Q>0. Costs are dimensionless scenario assumptions, not empirically measured interruption burden. Predictive entropy can define an uncertainty-threshold baseline, but it is not an arbitrary additive cost term.

## Metrics, uncertainty and reporting

Behaviour: balanced accuracy, macro-F1, per-class precision/recall and confusion matrix. Intent: candidate-selection accuracy, option-position diagnostics, and per-application results; do not describe position-wise macro-F1 as semantic intent classification quality. Help: precision, recall, F1, AUROC and average precision (label the PR summary explicitly).

Calibration: binary Brier score, NLL, reliability diagram and ECE with five fixed equal-width bins; show bin counts. Report both uncalibrated and calibrated outputs from the same checkpoint. For multiclass heads specify the Brier convention separately. No calibration result is valid with an empty partition or only one observed help label.

Policy: false intervention rate = unnecessary OFFER_HELP / all negative help cases; missed-help rate = STAY_SILENT / all positive help cases. Report clarification rate on positives and negatives separately: clarification must not be counted as successful assistance. For scenario costs, evaluate the declared loss/response assumptions explicitly. Report coverage of non-clarification actions and their conditional error with its denominator. Also report a conventional predictive risk–coverage curve: sort binary predictions by decreasing max(p,1-p), measure error of p>=0.5 on each retained prefix, and use the mean prefix risk as the stated discrete AURC convention. Fix deterministic sample-ID tie breaking. Keep this predictive rejection curve distinct from causal clarification benefit.

Use paired recording-level bootstrap intervals (2,000 resamples, fixed seed) for model differences on the same test recordings, alongside seed variability. Flag resamples with missing classes and report undefined metrics rather than silently replacing values; descriptive class intervals may be more honest. With only 20 test recordings, intervals may be unstable. Even 50 independent negatives yield a worst-case binomial standard-error-based 95% margin around 14 percentage points; within-recording and unknown within-participant correlations can increase uncertainty further. This is not powered to establish small effects or application-level superiority.

Measure inference latency with warm-up and a declared batch/device setting, model parameters and CPU/GPU peak memory. Save per-row probabilities, labels, sample and recording IDs, split/version hashes, model/configuration versions, seeds and calibration parameters. Labels and IDs in prediction files are evaluation provenance, not input features. Every metric and plot must regenerate from these saved outputs.

## Missing participant mapping and limits

GUIDE reports recruitment of 54 users, but the acquired files do not map recordings to participants. The same person could appear in multiple partitions, leaving style, device and task-familiarity leakage. Recording separation reduces repeated-frame leakage but cannot remove that risk. Recording bootstrap intervals likewise cannot account for unknown participant clustering. Do not infer participant identities from dates or filename suffixes. Request an author-supplied map only through a separately authorised contact action; if acquired, rebuild participant-grouped splits before claims of user generalisation.

Annotation-aware and cost-aware selection changes the application, behaviour, help-prevalence and source distributions. Calibration and policy costs apply to the selected benchmark distribution; they do not establish real-world help prevalence. Media exclusions can remove thoughtful still-screen activity or specific applications. Report exclusion rates within the audited cohort by task, class, application and source, without estimating release-wide failure rates from the original pilot.

## Review boundary

Approve a validation cohort and budget first. After acquisition and unchanged-rule validation, inspect actual eligible class/group support and freeze the experimental cohort in a second review. Training requires that second approval. Full-release validation is not a substitute for missing participant mapping or intervention outcomes.
