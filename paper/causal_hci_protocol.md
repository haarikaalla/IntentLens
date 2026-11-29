# IntentLens-Causal: preregistration-ready HCI protocol

**Status:** proposed protocol; it is not ethics approval or a completed experiment.

## Research question

When a user is working in a complex GUI, does selecting assistance by estimated incremental intervention benefit produce a better task-progress–agency trade-off than selecting assistance from predicted help need alone?

## Conceptual distinction

Let `N` denote an annotated belief that the user needs help. Let `Y(a)` denote the outcome that would occur after action `a`. A model of `P(N=1|x)` is predictive. The decision-relevant quantity is the conditional effect

\[
\tau_a(x,u)=E[Y(a)-Y(\text{silent})\mid X=x,U=u].
\]

Need and benefit may disagree: a visibly struggling user may prefer exploration, while a user not signalling difficulty may benefit from a low-cost hint. Only one potential outcome is observed per intervention opportunity, so causal identification requires randomized or otherwise defensible assignment.

## Actions

- `STAY_SILENT`: no visible intervention during the decision window.
- `OFFER_HINT`: a short, non-executing directional hint.
- `ASK_CLARIFICATION`: one question selected from a prespecified taxonomy.
- `OFFER_DIRECT_HELP`: explicit steps, still requiring user confirmation before execution.

The initial confirmatory study should use these four actions without autonomous clicks or keystrokes. This isolates assistance timing and content from action-execution risk.

## Primary hypotheses

- **H1 (need–benefit gap):** predicted help need is an imperfect proxy for observed incremental intervention benefit.
- **H2 (policy value):** the causal benefit policy improves the prespecified composite utility over a help-need threshold policy.
- **H3 (agency constraint):** enforcing a participant-specific interruption budget reduces perceived interruption without eliminating task benefit.
- **H4 (heterogeneity):** intervention effects differ by prior expertise and stated assistance preference.

H1–H4 must be registered before confirmatory data collection. Directional claims are rejected if confidence intervals include effects incompatible with the registered minimum effect of interest.

## Study design

Use a randomized micro-intervention design within participants, blocked by task and application. At each eligible decision opportunity, assign an action using logged probabilities bounded away from zero. Impose a washout/minimum-spacing rule to limit carry-over and intervention fatigue. Randomization must occur only after eligibility is determined from pre-intervention information.

Run a pilot to estimate variance, opportunity frequency, carry-over and ceiling effects. Determine the confirmatory participant count with simulation-based power analysis at the participant cluster level; do not justify sample size using annotation-row counts.

## Outcomes

### Primary outcome

A preregistered utility combining normalized task progress and interruption burden. Fix weights before the confirmatory study and provide every uncombined component alongside the composite.

### Secondary outcomes

- time to the next verified task milestone;
- recovery from an error/stall within a fixed horizon;
- task accuracy and completion;
- intervention acceptance, dismissal and nonresponse;
- perceived interruption and timing appropriateness;
- short-form workload;
- perceived agency/control;
- trust and willingness to use the assistant again.

Do not interpret clicks on an intervention as proof of usefulness. Self-report and behavioural outcomes answer different questions.

## Analysis

Estimate intention-to-treat effects first. Use mixed-effects or cluster-robust models with participant as the primary cluster and task/application effects declared in advance. Estimate heterogeneous treatment effects only after the average-effect analysis and control the number of subgroup tests.

For policy learning, record action propensities and use cross-fitting. Compare direct outcome regression, inverse-propensity weighting and a doubly robust estimator. Evaluate candidate policies offline only where overlap is adequate. Report effective sample size and weight diagnostics; clip weights only under a preregistered sensitivity analysis.

The policy is

\[
\pi(x,u)=\arg\max_a \{\hat\tau_a(x,u)-\lambda_I C_I(a)-\lambda_A C_A(a,u)-\lambda_R C_R(a,x)\},
\]

subject to an interruption budget `E[1(a != silent)] <= B`. Cost coefficients and budget values require sensitivity analyses; one favourable setting is insufficient evidence.

## Safety and ethics

Obtain the ethics determination required by the researchers' institution before recruitment. Use consent, withdrawal and data-deletion procedures; avoid collecting unrelated screen content; provide a task-only account/environment; redact identifiers; and store video separately from derived features. Participants must be able to pause assistance immediately. Do not infer sensitive attributes or secretly personalize assistance.

## Stopping and exclusion rules

Declare technical-failure, consent-withdrawal and unusable-recording rules before analysis. Never exclude a trial because the assigned intervention performed poorly. Record protocol deviations and analyse the intent-to-treat population even when an intervention is ignored.

