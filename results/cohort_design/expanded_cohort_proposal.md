# IntentLens expanded cohort proposal

Prepared 16 November 2026. **Proposed only: no expanded download, final split approval or model training.** The approved 40-clip pilot and its results remain unchanged.

## Recommendation and approval scope

Use the **60-recording balanced candidate as a conditional validation cohort**, with six recordings per application and a proposed 20/10/10/20 train/validation/calibration/test allocation. It targets 1,950 task rows (1,854 unique recording/time intervals), 1,068 media assets and 3.41 GB total media. 7 selected assets are already cached; additional transfer is 3.34 GB across 1,061 files.

**This is the smallest of the five searched designs that meets the proposed annotation-support gates. It is not a proven globally minimal design, a powered confirmatory study, or a verified training cohort.** Counts below include unverified media. The known timing problem could leave it below the gates after decoding. Do not extrapolate the original pilot yield to predict this loss.

Approve acquisition/validation first; review actual eligible support and freeze the experiment in a second gate before training. If validation fails, revisit the cohort rather than relaxing eligibility or claiming completion. The larger alternatives are budget comparisons, not automatically authorised fallbacks.

## Complete annotation inventory

| Stage/task | Behaviour | Intent candidate selection | Binary help | Total |
|---|---:|---:|---:|---:|
| Raw annotations | 1,800 | 1,289 | 976 | 4,065 |
| Matched after identifier exclusions and help deduplication | 1,789 | 1,262 | 971 | 4,022 |

There are 118 manifest recording IDs: 50 full-video recordings and 68 clip-only recordings. All three tasks and local eligibility statuses are inventoried in `recording_availability.csv` (matched counts) and `recording_inventory.csv` (planning counts after known failures); zero counts identify unavailable task/class support at recording level. Rows with a containing manifest entry are potential examples, not evidence that frames exist. The complete inventory has 3,826 unique recording/time intervals; overlapping task rows are not independent samples.

Keep raw files unchanged: 28 rows refer to a missing recording, 13 intent rows have an unverified identifier alias, and two repeated binary-help intervals are collapsed. These exclusions are versioned separately. Under the proposed asset mapping, 27 further rows have locally verified insufficient endpoint coverage and are removed from candidate counts. The inventory retains them with reasons.

The full nine-class behaviour distribution after identifier exclusions and the help type counts are:

| Behaviour | Matched rows |
|---|---:|
| Task Understanding and Preparation | 198 |
| Ideation and Planning | 199 |
| Exploration and Decision-Making | 198 |
| Performing Actions | 199 |
| Frustration | 200 |
| Debugging | 198 |
| Seeking External Help | 200 |
| Waiting and Monitoring | 199 |
| Assessment | 198 |

Help types: {'2_implicit': 459, '3_no_help': 333, '1_explicit': 179}. Intent has sample-specific candidate texts, not four global intent classes.

## Selection method and bias

Each candidate selects whole recordings and retains all structurally valid, potentially eligible annotated intervals from those recordings. It does not cherry-pick individual easy frames or equalise help labels by duplication. Use nine behaviour counts, intent counts, both help-label counts and independent recording support as constraints. Include all ten applications in every partition, both source types overall and in each partition, and both source types per application where available. Canva has no full recordings in the released manifests.

For a row with multiple containing clips, propose the widest containing clip (deterministic asset-ID tie-break), to use available context; full media is preferred when listed. This is a proposed source-selection rule, not a change to the eight-frame/0.5-second eligibility rule. Each proposed row identifies its exact asset. Four rows that failed the pilot mapping now point to another, unverified containing clip; they are not claimed recovered. The 27 known failures apply to the new mapping, while the original pilot still has 31 failures.

The deterministic heuristic uses seed 2026 plus candidate size, 16,000 within-application recording swaps per candidate, fixed application/split quotas, normalised support deficits as its primary objective, and total bytes as a secondary cost objective. It uses no model performance. Cost-aware selection can favour compressed or shorter recordings and may correlate with media quality; this bias must be reported. This is an exploratory benchmark subset, not a probability sample of users or natural workflow time.

| Candidate | Recordings | Task rows before remaining media checks | Unique intervals | Assets | Media GB | Annotation gates |
|---|---:|---:|---:|---:|---:|---|
| 60 | 60 | 1947 | 1850 | 1065 | 3.41 | [['test', 'help_0', 30, 50]] |
| 60_balanced | 60 | 1950 | 1854 | 1068 | 3.41 | Pass provisionally |
| 70 | 70 | 2304 | 2194 | 1194 | 4.47 | Pass provisionally |
| 80 | 80 | 2633 | 2499 | 1340 | 5.67 | Pass provisionally |
| 100 | 100 | 3401 | 3232 | 1574 | 9.95 | Pass provisionally |
| Full release | 118 | 4,022 potential | 3,826 | 2,264 | 22.45 | Requires a new split/support check |

The original 60-recording allocation (30/10/10/10) leaves only 30 negative-help test rows against the proposed minimum 50. The alternative 60_balanced allocation (20/10/10/20) meets the annotation gates by reserving more recordings for testing, at the cost of less training data. Its training and calibration negative-help counts sit exactly at their gates; it has little attrition margin. The 70- and 80-recording designs offer additional training support, but no guarantee that media checks will pass. The failed original allocation illustrates why split design must be evaluated alongside cohort size. Full-release validation covers surplus/unmatched clips as well; an annotation-covering subset of the release can avoid unnecessary assets, but is not equivalent to full-release validation.

## Proposed 60-recording cohort by application

| Application | Full / clip recordings | Behaviour | Intent | No help | Help |
|---|---:|---:|---:|---:|---:|
| Canva | 0 / 6 | 82 | 52 | 16 | 14 |
| CapCut | 1 / 5 | 102 | 59 | 18 | 22 |
| Excel | 1 / 5 | 88 | 52 | 17 | 31 |
| Figma | 3 / 3 | 84 | 71 | 17 | 20 |
| GIMP | 1 / 5 | 110 | 63 | 18 | 51 |
| Google_Sheets | 3 / 3 | 77 | 30 | 17 | 19 |
| Google_Slides | 1 / 5 | 85 | 71 | 17 | 41 |
| Photoshop | 1 / 5 | 106 | 73 | 16 | 38 |
| PowerPoint | 5 / 1 | 89 | 75 | 18 | 26 |
| Premiere_Pro | 4 / 1 | 69 | 57 | 15 | 24 |

## Proposed splits and class distributions

| Split | Recordings | Behaviour | Intent | No help | Help | No-help / help recordings |
|---|---:|---:|---:|---:|---:|---:|
| train | 20 | 302 | 192 | 60 | 89 | 20 / 19 |
| validation | 10 | 154 | 113 | 28 | 53 | 10 / 9 |
| calibration | 10 | 151 | 105 | 30 | 54 | 10 / 10 |
| test | 20 | 285 | 193 | 51 | 90 | 19 / 17 |

| Behaviour class | Train | Validation | Calibration | Test |
|---|---:|---:|---:|---:|
| Task Understanding and Preparation | 35 | 18 | 16 | 32 |
| Ideation and Planning | 32 | 17 | 18 | 29 |
| Exploration and Decision-Making | 30 | 16 | 18 | 34 |
| Performing Actions | 33 | 20 | 17 | 32 |
| Frustration | 35 | 18 | 18 | 32 |
| Debugging | 32 | 15 | 16 | 32 |
| Seeking External Help | 38 | 16 | 10 | 31 |
| Waiting and Monitoring | 33 | 17 | 23 | 30 |
| Assessment | 34 | 17 | 15 | 33 |

Intent answer-position counts and help subtypes are saved in `cohort_comparison.json`; position counts are shortcut diagnostics, not intent semantics. All ten applications have 2/1/1/2 recording assignments. Within-application performance on only two test recordings is descriptive.

Support gates: behaviour rows per class at least 30/8/8/15; intent rows at least 80/40/40/80; each help label at least 60/20/30/50; each help label spread across at least 10/5/5/10 recordings. These are pragmatic exploratory floors, not a statistical power calculation. Reapply them to media-eligible rows. Calibration counts are particularly fragile; small effects cannot be established reliably. See the protocol for bootstrap and metric definitions.

## Timestamp investigation: evidence and unresolved cause

Read-only parsing found leading empty video edits in all 40 pilot MP4 files. Thirty have first video-frame times later than 0.5 seconds. In one affected example, the container has an empty edit of 7,146 movie units at timescale 1,000; the first video packet is a keyframe at 7.146029 s. Its audio track begins at zero (metadata only; no audio content was decoded). The public report omits the recording identifier and source interval.

Controlled diagnosis of that file decoded the same 40 frames with identical ordered RGB hashes under default and ignore-edit-list settings. Ignoring the edit list merely moved them from 7.146–8.479 s to 0.067–1.400 s; it did not recover missing earlier screen frames. This proves the delay is represented in MP4 packaging. It does not establish why the earlier frames are absent from the release, or that their timing may be rewritten.

The pattern is consistent with a keyframe-related clipping/export problem, but source-capture failure cannot be excluded. Clip-only recordings and released full recordings are disjoint, so there is no same-recording original in the manifest to settle causality. The four cached full recordings start at zero and re-decode successfully, but are different recordings and are not causal controls. Definitive attribution requires the original source for an affected clip or the publisher’s extraction code/confirmation. Do not invent a repair, use audio, or shift timestamps.

Technical sources: [Apple edit-list definition](https://developer.apple.com/documentation/quicktime-file-format/edit_list_atom/edit_list_table.md); [FFmpeg edit-list handling](https://ffmpeg.org/ffmpeg-all.html#mov_002fmp4_002f3gp) and [FFmpeg seeking](https://ffmpeg.org/ffmpeg-all.html#Main-options). GUIDE scope: [official project](https://guide-bench.github.io/) and [paper](https://arxiv.org/abs/2603.25864).

## Local validation completed; expanded validation pending

Verified hashes for 44 local assets: the 40 pilot clips plus four full recordings already present from the interrupted transfer. All four full recordings were re-decoded and their timestamp sequences exactly matched prior receipts. Across the proposed full-inventory asset mapping, 120 rows are locally eligible, 27 ineligible and 3,875 unverified. These observations cover 16 recordings and are not a new representative sample. In the selected 60-recording balanced candidate the statuses are {'unverified': 1913, 'eligible': 37}. No expanded media were downloaded.

After approval, validate every selected asset by byte count, SHA-256, stream presence, complete decode, original presentation timestamps and monotonicity. Validate every selected interval by containment, eight distinct frames, endpoint coverage and extraction. Save pass/fail reasons per row, per class, application and source; cache shared frames once. No unchecked row enters training, validation, calibration or test.

Start with approved full-recording assets and then clips in deterministic order, so source feasibility is visible early. Keep assignments unchanged. If support gates fail, stop for a versioned amendment; do not silently replace failed records based on labels or scores. A fixed reserve list can be approved separately. None is automatically downloaded in this proposal.

## Resources: estimates, not benchmark results

| Candidate | New files | Additional GB | Transfer at 0.5 MB/s | Transfer range 0.2–1 MB/s | New working-space allowance |
|---|---:|---:|---:|---:|---:|
| 60 | 1058 | 3.33 | 1.9 h | 0.9–4.6 h | 13 GB |
| 60_balanced | 1061 | 3.34 | 1.9 h | 0.9–4.6 h | 13 GB |
| 70 | 1186 | 4.40 | 2.4 h | 1.2–6.1 h | 16 GB |
| 80 | 1330 | 5.44 | 3.0 h | 1.5–7.6 h | 19 GB |
| 100 | 1562 | 9.58 | 5.3 h | 2.7–13.3 h | 28 GB |
| Full release | 2220 | 21.77 | 12.1 h | 6.0–30.2 h | about 45 GB |

For the full release, the same annotation-horizon and local-decoder assumptions give 54–157 minutes of decode-only work, plus frame extraction/checks. Neither this nor the reduced-cohort range bounds unknown full-video tails or slow codecs.

The previous pilot achieved approximately 0.54 MB/s end to end, including decode and overhead. It is not a guaranteed network speed. New request overhead, retries and server throttling can lengthen these estimates. Partial failed downloads are not counted as reusable completed files.

Four local full-video benchmarks decoded at 25.2–43.1 times real time (757–1293 frames/s), on CPU with one decoder thread. The 60-recording balanced candidate has 6.2 h of nominal clips and at least 9.6 h of full-video annotation horizons. Assuming full duration is one to two times its last annotation endpoint gives roughly 22–60 minutes of decode-only work at those observed rates. This is a workload scenario, not an upper bound: full-video tails, resolution and codecs vary. Allow a separate 1–3 hours for frame conversion, caching and checks as a planning allowance; measure it after approval.

Unshared uint8 RGB cache upper bound for the candidate is 6.90 GB; PNG sharing/compression can reduce it. A hypothetical eight-frame 768-dimensional float32 feature cache would be 47.9 MB, excluding model weights. No encoder or model run is included in the acquisition estimate. Current free disk was 844.0 GB when checked. Existing cached/partial files are preserved.

## Participant mapping and scientific limits

The paper reports 54 participants, but no acquired file maps recordings to people. One person may occur in multiple proposed splits. Recording grouping prevents exact recording overlap; it cannot guarantee independent users or remove person/device/task-familiarity leakage. Confidence intervals clustered by recording cannot correct unknown person-level clustering. Describe results as held-out-recording generalisation on known applications. Do not infer identities from filenames. If an authoritative map becomes available, reconsider participant-grouped splits before training.

Neither the 60-recording subset nor full-release validation supplies responses to clarification questions. Three-action expected-cost results require explicit response/cost assumptions and cannot prove improved user experience. The mathematically equivalent fixed-cost threshold baseline is mandatory; cost-sensitive thresholding itself is established, not novel.

## Evidence, reproduction and learning

The data pipeline is operational; the expanded design is still conditional on media support. All twelve software tests passed. Independent design checks are saved in `design_integrity_checks.json`. Exact candidate assets, row assignments, exclusions, local statuses, class counts and resource formulas are saved next to this report.

From the workspace root:

```sh
work/audit-venv/bin/python outputs/intentlens/scripts/inspect_timing.py
work/audit-venv/bin/python outputs/intentlens/scripts/audit_local_cohort.py
work/audit-venv/bin/python outputs/intentlens/scripts/design_cohort.py
work/audit-venv/bin/python outputs/intentlens/scripts/report_cohort_design.py
work/audit-venv/bin/python outputs/intentlens/scripts/verify_cohort_design.py
work/audit-venv/bin/python -m unittest discover -s outputs/intentlens/tests -v
```

These commands use local files only. `audit_local_cohort.py` re-decodes the four cached full videos, so timing measurements vary. The timing inspection command also reproduces `editlist_control.json`. No model predictions or metrics exist yet.

In simple terms: the labels identify useful moments, but only video checks establish whether those moments are visible. HCI asks whether we preserve the distinction between someone thinking independently and someone needing help. Keeping difficult or still-screen exclusions visible matters as much as getting clean training data.

Interview question: Why not call the 60-recording proposal training-ready? Answer: class counts describe annotations; actual visual coverage remains unknown for most rows. Follow-up: how could media filtering change help prevalence and calibration?

Interview question: Why not fix the delayed timestamps? Answer: the control recovered no missing pixels; shifting times would attach later visuals to earlier labels. Follow-up: which same-source evidence would justify a corrected export?

Interview question: Why four partitions? Answer: model fitting, model selection, probability calibration and final evaluation serve different purposes; reusing examples can bias results. Follow-up: why can an empty or single-class calibration set invalidate the study?

Review request: approve the proposed 60-recording validation scope and stated resource budget, or choose another scope. This approval would permit acquisition/validation only; actual eligibility and final experimental splits return for review before training.
