# Architecture and execution status

![IntentLens-Causal architecture](../paper/figures/system_architecture.svg)

The publication architecture separates **observation**, **understanding**, **decision**, and **causal outcome learning**. This matters because a classifier that detects apparent help need cannot establish whether an intervention improves the user's outcome. The dashed feedback path requires randomized intervention data and has not been executed.

```mermaid
flowchart LR
  A[Authorised GUIDE annotations and media] --> B[Hashes, decoding, timestamp coverage]
  B --> C[Eligible frames and recording groups]
  C --> G{Support gates}
  G -->|Current cohort fails| R[Audit report and cohort amendment]
  G -.->|Future approved cohort passes| V[Frozen ViT features]
  V --> L[Last frame / mean pooling / temporal Transformer]
  L --> H[Behaviour and help heads]
  L --> I[Intent candidate scorer]
  T[Frozen candidate text embeddings] --> I
  H --> U[Separate calibration partition]
  U --> P[Expected-cost policy]
  P --> O[Help / clarify / silent]
  O --> E[Template explanation]
```

Solid paths from media to the audit report have run on GUIDE. The model, calibration and policy modules are implemented and tested on explicitly synthetic software fixtures. No learned GUIDE predictions, performance improvements or user benefits are claimed. The demo is an inspection/cost explorer until a validated model exists.

Candidate text enters only intent scoring. Behaviour/help heads receive visual features only. An explanation cannot change the selected action. Missing labels are masked, not copied across temporal neighbours. The raw recording ID is provenance and grouping metadata, never a model feature.
