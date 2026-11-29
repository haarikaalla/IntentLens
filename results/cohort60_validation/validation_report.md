# IntentLens — approved 60-recording validation results

**Acquisition and data validation only. No model training has run; final experimental cohort approval remains pending.** The original proposal and pilot are retained unchanged.

## Actual completed work

Processed all 1,068 approved media assets. Media reasons: {'ok': 1052, 'no_video_stream': 16}. All assets have completed receipts; an audio-only file can complete validation but is not eligible visual input. Reused 9 completed local assets, including two additional files that had finished downloading during the interrupted earlier transfer. No full-release or unapproved reserve acquisition was performed.

Successful newly transferred payload: 3.207 GB. Recorded active acquisition/validation time across the initial and resumed runs was at least 27.2 minutes; time while the task was interrupted is excluded. Twelve bounded network workers used 8 MiB ranges; four separate CPU workers decoded video. This measured time includes download/decode overlap, not frame caching. Partial-file receipts permit reuse after interruptions; failed attempts, if any, can add network bytes beyond successful payload totals.

Every one of the 1,950 proposed annotation rows was checked against its approved media asset. 853 rows passed the unchanged eight-distinct-frame and 0.5-second endpoint rules; 1,097 failed. Accepted rows cover 59 recordings, 167 media assets and 811 unique recording/time intervals. Task totals: {'behaviour': 424, 'intent': 248, 'help': 181}.

Extracted 6,412 distinct RGB 384×384 frames, shared across overlapping rows, in 20.5 minutes with four workers. Each accepted row references eight actual timestamps. All 13 independent output checks passed: True. Every cached PNG was opened and checked for dimensions and RGB mode.

## Exclusions and source differences

| Reason | Proposed annotation rows excluded |
|---|---:|
| incomplete_interval_coverage | 1065 |
| no_video_stream | 16 |
| insufficient_frames | 16 |

| Source | Accepted task rows | Excluded task rows |
|---|---:|---:|
| full | 682 | 0 |
| clip | 171 | 1097 |

These findings describe the approved targeted cohort only, not the release-wide media failure rate. Row counts are not counts of independent people or videos. Pre-existing raw annotation exclusions and the proposal’s 27 known visual failures are retained in the proposal manifests, outside the 1,950-row candidate denominator. No timing repair, repeated synthetic frame, audio input or label substitution was used.

| Application | Accepted rows | Excluded rows | Eligible task counts | Help-label counts (0=no help) |
|---|---:|---:|---|---|
| Canva | 27 | 137 | {'behaviour': 18, 'intent': 4, 'help': 5} | {'1': 3, '0': 2} |
| CapCut | 51 | 150 | {'behaviour': 28, 'intent': 17, 'help': 6} | {'1': 2, '0': 4} |
| Excel | 52 | 136 | {'behaviour': 29, 'intent': 9, 'help': 14} | {'1': 9, '0': 5} |
| Figma | 98 | 94 | {'behaviour': 50, 'intent': 33, 'help': 15} | {'1': 6, '0': 9} |
| GIMP | 93 | 149 | {'behaviour': 43, 'intent': 18, 'help': 32} | {'0': 4, '1': 28} |
| Google_Sheets | 83 | 60 | {'behaviour': 45, 'intent': 21, 'help': 17} | {'0': 10, '1': 7} |
| Google_Slides | 63 | 151 | {'behaviour': 35, 'intent': 16, 'help': 12} | {'1': 9, '0': 3} |
| Photoshop | 67 | 166 | {'behaviour': 38, 'intent': 18, 'help': 11} | {'0': 4, '1': 7} |
| PowerPoint | 177 | 31 | {'behaviour': 79, 'intent': 61, 'help': 37} | {'1': 22, '0': 15} |
| Premiere_Pro | 142 | 23 | {'behaviour': 59, 'intent': 51, 'help': 32} | {'1': 20, '0': 12} |

## Actual support in the unchanged proposed partitions

| Split | Assigned recordings | Behaviour | Intent | No help | Help | No-help/help recordings |
|---|---:|---:|---:|---:|---:|---:|
| train | 20 | 112 | 63 | 18 | 21 | 8/11 |
| validation | 10 | 100 | 56 | 15 | 29 | 5/6 |
| calibration | 10 | 92 | 59 | 16 | 34 | 6/6 |
| test | 20 | 120 | 70 | 19 | 29 | 8/8 |

Assigned recordings include those with no eligible rows. Per-class row and recording support is in `cohort_summary.json`. The global candidate recording assignment is unchanged across all tasks; no row was moved to improve these counts.

**Prespecified support gates passed: False.**

| Split | Required support | Observed | Minimum |
|---|---|---:|---:|
| train | Task Understanding and Preparation | 13 | 30 |
| train | Ideation and Planning | 17 | 30 |
| train | Exploration and Decision-Making | 12 | 30 |
| train | Performing Actions | 12 | 30 |
| train | Frustration | 11 | 30 |
| train | Debugging | 14 | 30 |
| train | Seeking External Help | 17 | 30 |
| train | Waiting and Monitoring | 5 | 30 |
| train | Assessment | 11 | 30 |
| train | intent | 63 | 80 |
| train | help_0 | 18 | 60 |
| train | help_1 | 21 | 60 |
| train | help_groups_0 | 8 | 10 |
| validation | help_0 | 15 | 20 |
| calibration | Seeking External Help | 3 | 8 |
| calibration | help_0 | 16 | 30 |
| test | Task Understanding and Preparation | 10 | 15 |
| test | Ideation and Planning | 13 | 15 |
| test | Exploration and Decision-Making | 14 | 15 |
| test | Frustration | 14 | 15 |
| test | Debugging | 13 | 15 |
| test | Waiting and Monitoring | 13 | 15 |
| test | Assessment | 11 | 15 |
| test | intent | 70 | 80 |
| test | help_0 | 19 | 50 |
| test | help_1 | 29 | 50 |
| test | help_groups_0 | 8 | 10 |
| test | help_groups_1 | 8 | 10 |

**The requested download/validation milestone is complete, but this cohort is not ready for the planned training/evaluation protocol.** Do not train the proposed full experiment, weaken eligibility or silently replace recordings. The smallest annotation-supported candidate did not retain adequate support after media checks.

Recommended next action: use the now-measured per-recording/per-class support to prepare a narrowly targeted amendment that fills the failed gates, prioritising available full-recording sources where appropriate. Return the exact extra assets, cost and proposed assignments for review before acquisition or split changes. A full 22 GB download is not automatically necessary. If the source gaps cannot be resolved economically, narrow the research scope and claims with explicit approval.

## File-handling safeguards and limits

Downloads used only exact URLs from the frozen approved manifest on the publisher’s HTTPS host. Unexpected redirects, byte lengths/ranges and content types were rejected; files required an MP4 signature. SHA-256 hashes and complete video decoding are recorded. The decoder was limited to local-file access with external references disabled. No downloaded program was installed or executed.

No antivirus scanner is installed in this environment. These provenance, integrity and format checks are useful safeguards, but they are not malware certification and cannot guarantee a file is virus-free. Audio tracks were not decoded or used as model input.

## Research interpretation

Media eligibility is part of the scientific population definition: missing early visuals may remove task preparation or thoughtful exploration. Report the class/application/source exclusion tables in any eventual paper. Do not extrapolate observed subset yield, infer unverified participant identities, or interpret offline cost scenarios as user satisfaction or productivity improvements.

The clip timing diagnosis remains unchanged: empty edits encode a delay; ignoring them did not recover pixels. Definitive capture-versus-export attribution requires matching original recordings or publisher evidence.

## Reproduction

Run from the workspace root after access and acquisition approval:

```sh
work/audit-venv/bin/python outputs/intentlens/scripts/acquire_cohort.py
work/audit-venv/bin/python outputs/intentlens/scripts/prepare_cohort.py
work/audit-venv/bin/python outputs/intentlens/scripts/extract_cohort_frames.py
work/audit-venv/bin/python outputs/intentlens/scripts/verify_outputs.py --splits outputs/intentlens/data/splits/cohort60_validated --frames work/phase2/cohort60_frames --output outputs/intentlens/results/cohort60_validation/integrity_checks.json
work/audit-venv/bin/python outputs/intentlens/scripts/report_cohort_validation.py
work/audit-venv/bin/python -m unittest discover -s outputs/intentlens/tests -v
```

Media and frame caches stay outside the source repository. Acquisition configuration, progress/log, per-asset receipts and SHA-256 values are in this results directory; per-row eligibility and proposed group assignments are in `data/splits/cohort60_validated`. No accuracy, calibration or model superiority result is reported.
