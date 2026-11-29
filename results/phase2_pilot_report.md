# IntentLens Phase 2 pilot findings

Completed 15 November 2026. Scope: the smaller verified pilot explicitly approved by the user. **No training has run. This is not full-release validation and does not estimate the overall media failure rate.**

## Selection fixed before checking outcomes

Per application: duration-sorted halves; seeded random order; select two clips from each half preferring distinct recording IDs across all four clips; fill remaining slots from the same seeded order if fewer recordings are available. No outcome, byte-size, or previous failure-based filtering. Full recordings are outside the sampling frame.

The release provides clips from 68 recordings and full videos from 50 others. This pilot samples the clip-only stratum; it does not represent full recordings, all participants, or the natural frequency of user behaviour. Equal application allocation improves domain coverage but is not proportional to corpus size. Selection prefers recording diversity and is not an independent simple random sample. Longer and shorter mean within-application duration halves, not universal thresholds. Do not use these data to estimate a population defect rate.

Selected 40 clips from 38 recordings in all ten applications, totalling 341.39 MB. No unsuccessful clip is replaced. All exact URLs, hashes, durations, stream findings and annotation-match counts are in `pilot_file_audit.csv`; the frozen selection and duration strata are in `pilot_selection.json`.

| Application | Clips | Recordings | Video decode passed | Duration range (s) | Accepted task rows |
|---|---:|---:|---:|---:|---:|
| Canva | 4 | 4 | 4 | 8.40–26.55 | 3 |
| CapCut | 4 | 4 | 4 | 12.85–28.57 | 2 |
| Excel | 4 | 4 | 4 | 6.43–28.11 | 0 |
| Figma | 4 | 4 | 4 | 3.57–29.60 | 2 |
| GIMP | 4 | 4 | 4 | 10.49–29.99 | 2 |
| Google_Sheets | 4 | 4 | 4 | 5.00–29.14 | 2 |
| Google_Slides | 4 | 4 | 4 | 13.50–29.04 | 0 |
| Photoshop | 4 | 4 | 4 | 14.91–27.02 | 2 |
| PowerPoint | 4 | 3 | 4 | 8.50–29.46 | 1 |
| Premiere_Pro | 4 | 3 | 4 | 15.80–28.00 | 0 |

## Validation and eligibility

40 of the 40 selected files have a fully decoded video stream with usable timestamps. The number is a pilot observation only. Files were downloaded from released manifest URLs, compared with the prior audited byte count, hashed, and decoded to the end of their video stream on CPU. Audio was not decoded. Original presentation timestamps were retained; the first video frame was not shifted to zero.

Annotation matching and eligibility produced 14 task rows across 12 clips and 12 recordings. Rows from different tasks can share a clip, so task rows are not independent videos. Frame caching produced 103 distinct PNG files; each accepted row references eight timestamps.

An accepted temporal example must have a containing media entry, a valid decoded video stream, eight distinct selected timestamps inside its annotation, and first/last observed frame gaps no greater than 0.5 seconds. The 0.5-second tolerance was fixed before pilot outcomes; it is an engineering eligibility assumption, not a validated HCI threshold. Internal timestamp gaps are reported separately in the file audit. Strict frame-count/coverage rules can disproportionately exclude stationary interfaces or low-frame-rate recordings, so future model comparisons must share the same eligible cases and report exclusions.

## Annotation exclusions and corrections

- `outside_pilot`: 3977 annotation rows.
- `missing_recording_media`: 28 annotation rows.
- `no_eligible_visual_sequence`: 31 annotation rows.
- `unverified_recording_alias`: 13 annotation rows.
- `duplicate_binary_help_interval`: 2 annotation rows.

These exclusion counts partition the complete annotation inventory processed by the loader; `outside_pilot` means untested, not defective. They must not be divided by the pilot size to estimate failure. `no_eligible_visual_sequence` applies only to selected matching media; its detailed reasons appear in `exclusions.jsonl`.

The 13 suspected trailing-underscore aliases remain quarantined because filename plausibility does not prove recording identity. Raw annotations are unchanged. Two repeated binary-help intervals are collapsed after confirming equal binary labels; the source records have different help-content options and are retained in raw data. Every collapsed row is recorded in `corrections.jsonl`. No missing annotation is fabricated.

## Candidate partitions and leakage checks

Recording assignments are deterministic: seed 2026, application-stratified largest-remainder allocation toward 60% training, 15% validation, 10% calibration, 15% test. The assignment is made from all listed recording identifiers before media exclusions and without model results. Every task uses the same assignment. This creates reproducible candidate partitions; the small pilot does not establish adequate benchmark class support, calibration sample size, or participant independence. A verified participant map is still unavailable.

| Task | Train | Validation | Calibration | Test |
|---|---:|---:|---:|---:|
| behaviour | 5 | 1 | 0 | 1 |
| intent | 4 | 0 | 0 | 1 |
| help | 1 | 1 | 0 | 0 |

Per-class counts and recording counts are in `data/splits/pilot/summary.json`. Do not train or compare a final model on these pilot partitions. The test partition must be frozen only after selecting the final eligible cohort and reviewing support; do not choose splits based on model performance.

Independent output verification: 12/12 checks passed. Checks cover unique IDs, accepted/excluded separation, one split per recording, eight distinct timestamps, annotation boundaries, duplicate binary-help removal, absence of transcript/audio inputs, and cache validity. Nine software tests passed, including actual extraction from an explicitly synthetic test video. Test fixtures are not research samples.

## What was implemented

- `media.py`: downloads, hashes, full-stream decoding and original timestamps.
- `data.py`: annotation validation, encoded labels, task-specific rows, explicit exclusions and candidate grouped splits.
- `preprocessing.py`: shared chronological extraction and RGB image caching.
- `configs/data.json`: fixed sampling, eligibility and splitting assumptions.
- `scripts/`: selection, validation, preparation, extraction and independent verification.
- `tests/`: group isolation, timestamp boundaries, duplicate-time rejection and extraction checks.

Cached images are RGB uint8 at 384×384 with aspect ratio preserved. Model-specific normalisation belongs to the selected pretrained encoder and has not yet been applied. OCR and encoder feature extraction are deferred; no fabricated interaction logs are introduced. Candidate text is present only in intent rows; binary-help inputs cannot read candidate options. A training loader must later apply task masks rather than treating missing labels as negatives.

## Recommendation before training

**Validate every media asset and annotated interval that will actually enter the chosen training, validation, calibration, or test cohort. Downloading and validating all 22 GB is not necessary before a deliberately limited pilot-model experiment on a separately documented, fully verified cohort. It is necessary to validate the full intended cohort before claiming full-release results.**

This 40-clip sample is primarily an engineering pilot. Expand to a prespecified cohort with sufficient independent recordings and class support before calibration or cost-sensitive model comparisons. The earlier shortest-clip diagnostics already demonstrated audio-only and single-frame files; the present sample cannot cancel that evidence or certify unchecked media. If resources are limited, choose a reproducible reduced cohort and explicitly bound every claim to it. Do not infer the rest of the release is clean.

Full videos need their own window-extraction checks because this pilot only uses released clips. Validate applicable source intervals and sampleable timestamps, keep exclusions stable across methods, and check participant leakage if a mapping becomes available.

## Reproduction and interpretation

Run the commands in `README.md` from the workspace root. The selection file is fixed, downloaded clips are cached outside the repository, and reruns reuse completed assets after local hash verification. The initial full download was interrupted and is excluded from this pilot. Full-release software is provided but has not been executed to completion. No accuracy, calibration, latency, or assistance-policy result is claimed.

HCI lesson: a recording may show a static screen while someone thinks or explores. Excluding such cases changes the user behaviours our system learns from. ML lesson: correlated clips and multiple task labels are not independent examples. Research lesson: a successful pipeline pilot establishes operational feasibility, not the research hypothesis.

Interview question: Why is this not a failure-rate estimate? Answer: equal application allocation, duration stratification, recording-diversity constraints and exclusion of full recordings give a targeted engineering sample, not a population-representative sample. Follow-up: what sampling design would support a weighted prevalence estimate?

Interview question: Must all 22 GB be validated first? Answer: every example used in a claimed experiment must be validated, but a clearly scoped reduced experiment can use a fully verified subset. Follow-up: how do exclusions change the population to which results generalise?

Next review: approve the expanded verified cohort and final evaluation protocol before any training.

## Observed limits that block model evaluation

The 14 accepted task rows comprise seven behaviour, five intent and two help rows, across 12 clips and 12 recordings. Only seven applications retain eligible examples: Excel, Google Slides and Premiere Pro have none under the fixed rule. All calibration partitions are empty, and both help labels are positive; help AUROC, meaningful calibration and policy comparisons cannot be evaluated on this pilot.

All 31 selected-media annotation exclusions are incomplete interval coverage. For example, one 8.4-second Canva clip has its first decoded video timestamp at 7.146 seconds. Shifting that timestamp to zero would disguise missing early visual coverage. Whether these gaps arise from source capture or clip packaging has not been established. Investigate against publisher documentation and source recordings where available before changing the rule.

The frozen selection and preparation outputs were rerun locally and reproduced byte for byte; see reproducibility_checks.json. Phase 2 is complete only for the approved engineering pilot. A training-ready cohort remains future work.
