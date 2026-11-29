# IntentLens research decision log

14 November 2026 — Phase 1; decisions proposed for supervisor review.

| ID | Decision | Reason and alternative | Status |
|---|---|---|---|
| D01 | Stop before model implementation | All five essential GUIDE files require authenticated access; documentation cannot establish usable counts | Active blocker |
| D02 | Model intent by candidate scoring | A–D changes meaning per sample; alternative semantic taxonomy needs new annotations | Proposed |
| D03 | Make help decision evaluation central | Intent and proactive assistance have substantial prior art | Proposed |
| D04 | Treat clarification utility as a sensitivity assumption | No verified response/outcome data; alternative is a separately approved human study | Proposed |
| D05 | Keep a two-action cost analysis | Fewer counterfactual assumptions; reveals equivalence to cost-dependent thresholds | Proposed |
| D06 | Freeze visual encoder; compare pooling and order | Limits overfitting and separates extra frames from temporal reasoning | Proposed |
| D07 | Isolate calibration data | Prevent calibration and model-selection leakage into final evaluation | Proposed |
| D08 | Group all tasks by recording or verified participant | Prevent adjacent/overlapping clips crossing partitions; filenames alone do not prove identity | Proposed |
| D09 | No transcript/audio inputs or label-conditioned help inputs | Privileged information could inflate apparent visual understanding | Fixed research constraint |
| D10 | No publication-level novelty or user-benefit claim yet | Literature overlaps; neither offline labels nor simulated costs prove satisfaction | Fixed reporting constraint |
| D11 | Use three-action costs without arbitrary entropy penalties initially | Linear expected loss depends on predictive mean; robust uncertainty treatment is a separate ablation | Proposed |
| D12 | Await user review before Phase 2 | User explicitly requested milestone review | Pending |

## Interview preparation for this milestone

**Why can the same repeated action mean different things?** Repeated undo may reflect useful exploration or difficulty. HCI requires interpreting the user's goals and preserving their control. Follow-up: which visual observations could distinguish the cases, and which information is fundamentally unavailable?

**What is new here?** The proposed contribution is an empirical, reproducible study of calibrated temporal assistance decisions on GUIDE under explicit cost assumptions. Intent prediction, temperature scaling, abstention, and mixed-initiative assistance are established. Follow-up: which ablation would show that temporal order adds value?

**Why not classify intent into A–D?** Those letters identify positions in different candidate sets. A valid model must score the candidate meanings against the observed history. Follow-up: how would you detect answer-position or text-only shortcuts?

**Why does calibration matter?** If a system says 80% help-needed on many comparable cases, roughly 80% should be positive. Good ranking alone does not guarantee probabilities suitable for cost decisions. Follow-up: can temperature scaling improve accuracy? It normally leaves the argmax unchanged while adjusting probability sharpness.

**Is uncertainty an extra term in expected cost?** Not automatically. With a fixed loss matrix, expected loss uses posterior predictive probabilities. An interval-robust rule changes the objective and needs a separate justification. Follow-up: distinguish predictive ambiguity from model disagreement.

**Does asking always reduce uncertainty?** No. Users may ignore, misunderstand, or dislike a question. A useful clarification model needs response probabilities, cost, and downstream outcomes. Follow-up: what data would support causal evaluation?

**Why not split random clips?** Adjacent clips share interfaces, tasks, users, and often frames. Their leakage makes a model appear to generalise. Follow-up: why can recording-disjoint evaluation still fail to establish participant independence?

**Can offline cost reduction prove better HCI?** No. It supports a claim under an assumed loss table. Real user benefit requires intervention outcomes and an appropriately designed user study. Follow-up: propose a study measuring unwanted interruption, task progress, and agency.

**What should you understand before moving on?** Distinguish documented from verified data; candidate selection from semantic classification; need from benefit; calibration from accuracy; abstention from clarification; and segment evaluation from a continuously operating assistant.

## 15 November 2026 audit update

D01 access blocker is resolved: the user explicitly approved access and five files are acquired. JSON hashes match upstream; CSV hashes match after restoring original newline encoding.

D13: Treat manifest matches as provisional until decode/time validation. All 2,264 URLs respond, but two of ten diagnostic clips contain audio only and another has one video frame. No whole-dataset failure rate inferred.

D14: Preserve raw help-content records but deduplicate two repeated intervals for the binary-help task after review.

D15: Quarantine 13 intent rows with a proposed trailing-underscore alias pending verification; do not silently rewrite recording identity.

D16: Stop at the Phase 1 review boundary before producing final splits or model code, because media eligibility is not yet established for the full corpus.


## Phase 2 scope approved by the user

D17: The user approved a smaller verified pilot across all ten applications, with shorter and longer clips, and explicitly prohibited training. This supersedes the Phase 1 pause (D16). The full download was interrupted; its files are excluded from pilot findings.

D18: Freeze 40 clips before decoding: two from each within-application duration half, preferring distinct recordings, seed 2026. This targeted engineering sample does not estimate the release-wide media failure rate. Full-video recordings are outside its sampling frame.

D19: Preserve original presentation timestamps; require eight distinct frames within each annotated interval and endpoint gaps at most 0.5 seconds. This engineering rule may exclude still-screen behaviour; retain every exclusion and review sensitivity before model experiments.

D20: Make application-stratified, recording-grouped candidate partitions before media eligibility filtering. Reserve a separate calibration partition. Participant independence is unverified, and the pilot is too small to establish final benchmark adequacy.

D21: Cache aspect-preserving RGB images. Defer encoder-specific normalisation, OCR and learned features until an encoder and experimental protocol are selected. Do not manufacture interaction context.

D22: Before training, validate every asset and annotation interval used in the intended cohort. A reduced cohort does not require downloading all 22 GB, but all claims must be limited to that cohort. Await milestone review before training.

D23 (executed): All 40 selected clips decoded, but only 14 task rows across 12 clips passed the prespecified coverage rule. Thirty-one selected-media task rows failed endpoint coverage. Both accepted help labels are positive and all calibration partitions empty. Do not train: investigate early timestamp gaps, then prespecify and validate an expanded cohort. Nine unit tests, 12 independent output checks, and byte-identical repeated preparation passed. See intentlens/results/phase2_pilot_report.md.


## 16 November 2026 — expanded cohort design, awaiting approval

D24: Reuse all verified Phase 2 work. User authorised annotation analysis and local diagnostics, but requires review before expanded downloads, final cohort/split selection or training. No expanded acquisition or model run was performed.

D25: Inventory all 4,065 annotations; retain 4,022 manifest-matched rows after the existing missing-ID, alias and help-duplicate exclusions. Propose widest containing-clip matching without changing raw data or temporal eligibility. This source rule is part of the proposal for review. Four prior pilot failures select different unverified assets; they are not labelled repaired.

D26: All 40 pilot clips have leading video empty edits. A controlled example yields the same 40 RGB frames with and without edit-list handling, at different times. The delay is encoded in the container; the original capture-versus-export cause is unresolved without same-source originals or publisher code. Keep default timestamps and existing eligibility rules.

D27: Verify 44 locally cached media files by hash and re-decode four existing full recordings. Under the proposed mapping, 120 rows are eligible, 27 ineligible and 3,875 unverified. No extrapolation of these observations to the release.

D28: Prespecify exploratory class/group support floors, then search annotation-aware 60/70/80/100-recording alternatives. The original 60-recording allocation (30/10/10/10) fails negative-help test support. A 60-recording alternative (20/10/10/20) passes annotation gates, yielding 1,950 potential rows and 3.41 GB total media. Recommend it only as the smallest searched conditional validation budget; 37 selected rows are verified, and attrition may force an approved expansion. No claim of global minimality, power or training readiness.

D29: Request separate approvals for acquisition/validation and then final eligible cohort/training. Recordings cannot establish participant-disjoint generalisation without a participant map. Clarification remains an assumption-driven cost scenario; binary Bayes policy equals its matched threshold baseline.


D30: The user approved the proposed 60-recording expansion and requested safe, faster downloads. Acquire only the frozen 60_balanced media list, reuse completed local files, and use bounded HTTPS range downloads from the published host with local-only MP4 decoding. No antivirus scanner is installed; do not claim virus-free certification. This approval covers acquisition and unchanged-rule validation, not final cohort freeze or training.

## 29 November 2026 — journal-level reframing

D31: Reframe the prospective contribution from help-need classification to **causal intervention benefit under agency constraints**. GUIDE supports perception and offline prediction but does not observe counterfactual outcomes of silence, hints, clarification or direct help.

D32: Treat TiiS as the primary ACM journal fit and TOCHI as a stretch target after a substantial human-subject contribution. Venue ranking is year- and database-dependent; do not promise Q1 acceptance or select a venue only by quartile.

D33: Do not submit the current feasibility manuscript as an effectiveness paper. The validated cohort fails support gates, no GUIDE model comparison has run, and no human intervention outcome exists.

D34: Require ethics review/determination, preregistration, a pilot-informed participant-level power analysis, randomized action propensities and cluster-aware inference before causal HCI claims.

D35: Use publication figures and result-table shells to specify required evidence, but visibly label unexecuted cells as `NOT RUN`; never convert expected outcomes or synthetic tests into benchmark results.
