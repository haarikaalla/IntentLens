# IntentLens model card

## Status

No GUIDE-trained IntentLens model is released in version 0.2.0. The validated
cohort failed the prespecified class and recording-support requirements. This
card documents the implemented architecture and the boundary of the evidence.

## Intended use

Research on visual GUI behaviour, candidate-conditioned intent, probability
calibration, and offline selective-assistance cost scenarios. The software is
not a production assistant and must not make consequential decisions about
people.

## Architecture

A frozen pretrained image encoder supplies chronological frame features. A
last-frame baseline, order-free mean pooling, or a small temporal Transformer
produces a sequence representation. Separate heads predict behaviour and binary
help need. Intent scores four sample-specific candidate text embeddings. Missing
labels are masked. Calibration uses a separate partition; the final action is
chosen by explicit expected costs rather than an LLM.

## Training and evaluation

No benchmark training run is claimed. Synthetic fixtures test checkpointing,
candidate permutation, task masking, temporal controls, temperature fitting,
dropout variation, metric generation, and cost-rule equivalence. These fixtures
are not research samples.

## Data and limits

The approved audit checked 1,950 GUIDE annotation rows and retained 853 under
fixed temporal eligibility. Participant mapping is unavailable. Clip exclusions
are substantial and may change the represented behaviours. Offline labels do
not observe the effect or burden of an intervention. Do not claim participant
generalisation, user benefit, productivity improvement, or calibrated policy
performance from this release.

## Release criteria for a future checkpoint

A future checkpoint requires an approved cohort satisfying the published
support gates after media validation; recorded model/data revisions; disjoint
training, validation, calibration, and test partitions; saved per-example test
predictions; and complete accuracy, calibration, policy, efficiency, ablation,
and error-analysis reports.
