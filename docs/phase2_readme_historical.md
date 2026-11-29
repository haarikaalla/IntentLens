# IntentLens

Research question: can calibrated predictions from GUI screen sequences help an assistant decide when to offer help, clarify, or remain silent while accounting for unwanted interruption?

**Current milestone: Phase 2 pilot data pipeline. No model has been trained.** This repository implements media validation, annotation matching, recording-grouped candidate partitions, and frame caching. It does not yet contain the proposed temporal model, calibration experiments, or demo. Read `results/phase2_pilot_report.md` for executed pilot findings and limitations.

Measured pilot: 40 clips from 38 recordings across ten applications decoded successfully. The fixed coverage rule retained 14 task rows across 12 clips: seven behaviour, five intent and two help rows, with 103 cached RGB frames. Nine software tests and 12 integrity checks passed. Both help rows are positive and all calibration partitions are empty, so this is not a training-ready cohort. These findings must not be extrapolated to the full dataset.

## Expanded cohort proposal (16 November 2026)

The next review package is [expanded_cohort_proposal.md](results/cohort_design/expanded_cohort_proposal.md), with an [evaluation protocol](results/cohort_design/evaluation_protocol_proposed.md). It proposes 60 recordings in a 20/10/10/20 split, 1,950 potential task rows and about 3.34 GB of additional acquisition. Only 37 of these proposed rows are locally verified. The larger comparisons, exact manifests, local availability by recording and resource calculations are saved alongside the report. All choices remain proposals pending review and media validation; no model has been trained.

Read-only timing diagnosis found empty video edits in the pilot clips. Ignoring one edit list changed timestamps but recovered no pixels, so the pipeline timing rule is unchanged. Four already-cached full recordings were re-decoded; no expanded media were downloaded. Reproduction commands are in the proposal. The original Phase 2 pilot results remain a separate historical result.

## What each component does

- `src/intentlens/media.py` downloads listed media with bounded retries, checks byte counts, records hashes, and fully decodes the video stream. It saves original presentation timestamps. It never decodes audio.
- `src/intentlens/data.py` loads the three annotation tasks, checks labels/intervals, records ambiguous IDs and repeated help intervals, checks media containment and frame coverage, and assigns entire recordings to partitions.
- `src/intentlens/preprocessing.py` extracts validated timestamps in one chronological pass per asset, caches shared frames once, and preserves image aspect ratio with letterboxing.
- `scripts/select_pilot.py` fixes an application/duration-stratified pilot before outcomes. `results/pilot_selection.json` records exact files and selection rules.
- `scripts/validate_media.py`, `prepare_data.py`, and `extract_frames.py` expose the stages as commands.
- `scripts/verify_outputs.py` independently checks group separation, annotation boundaries, unique samples, and cached images.
- `configs/data.json` fixes the seed, eight-frame requirement, 0.5-second endpoint tolerance, split proportions, and pilot scope.
- `tests/` tests grouping, timestamp handling, and extraction using explicitly synthetic software-test fixtures, never benchmark training examples.

## Reproduce in this workspace

Run from the project workspace containing `work/guide` and `outputs/intentlens`. The raw data were acquired with the user's authorised GUIDE access and are not bundled into this source repository.

```sh
python3 -m venv work/audit-venv
work/audit-venv/bin/python -m pip install -r outputs/intentlens/requirements.txt
work/audit-venv/bin/python outputs/intentlens/scripts/select_pilot.py --data work/guide --evidence outputs/guide_audit_verified.json --output outputs/intentlens/results/pilot_selection.json
work/audit-venv/bin/python outputs/intentlens/scripts/validate_media.py --evidence outputs/intentlens/results/pilot_selection.json --cache work/phase2/pilot_media --output outputs/intentlens/results/pilot_media_validation.json --workers 6
work/audit-venv/bin/python outputs/intentlens/scripts/prepare_data.py --data work/guide --cache work/phase2/pilot_media --validation outputs/intentlens/results/pilot_media_validation.json --config outputs/intentlens/configs/data.json --output outputs/intentlens/data/splits/pilot
work/audit-venv/bin/python outputs/intentlens/scripts/extract_frames.py --samples outputs/intentlens/data/splits/pilot/samples.jsonl --media-cache work/phase2/pilot_media --frame-cache work/phase2/pilot_frames > outputs/intentlens/results/frame_extraction_summary.json
work/audit-venv/bin/python outputs/intentlens/scripts/verify_outputs.py --splits outputs/intentlens/data/splits/pilot --frames work/phase2/pilot_frames --output outputs/intentlens/results/pilot_integrity_checks.json
work/audit-venv/bin/python -m unittest discover -s outputs/intentlens/tests -v
work/audit-venv/bin/python outputs/intentlens/scripts/report_pilot.py
```

The pilot is 40 clips, about 341 MB. The original full-release download was interrupted; its partial files and completed receipts in `work/phase2/media` are not mixed into the pilot. The original ten shortest-clip diagnostics are also separate.

For a fresh checkout elsewhere, supply your authorised raw-data folder and the audited media evidence path through the same arguments. Relative workspace paths are examples, not hard-coded credentials. Public acquisition instructions are at https://huggingface.co/datasets/kixlab/GuideBench . Record the dataset revision and hashes for comparisons.

## Research safeguards

Splits are recording-disjoint and shared across tasks. They are not claimed participant-disjoint because no participant mapping is verified. Split assignment uses application and a fixed seed, not model outcomes. The small pilot partitions are pipeline checks, not a reliable benchmark for model selection or calibration.

The primary eligible subset requires eight distinct video timestamps inside an annotation with endpoint gaps at most 0.5 seconds. It may exclude valid low-frame-rate/still-screen cases. Record this selection bias and use the same eligible cases for single-frame and temporal comparisons. Run sensitivity checks before choosing a final protocol; do not choose a rule based on favourable model outcomes.

Images are cached as RGB uint8, 384 by 384, without cropping. Model-specific pixel normalisation is intentionally deferred until choosing the frozen encoder in Phase 4. No encoder features are claimed extracted. OCR, interaction logs, and model labels inferred from audio are not generated. Only released annotations supply labels.

GUIDE intent is candidate ranking, not four stable semantic classes. Intent options appear only in intent rows; help input construction must not use them. Annotation labels and recording IDs are supervision/provenance, never visual model features. Any eventual multi-task batching must use valid task masks.

## Sources and attribution

GUIDE: Saelyne Yang, Jaesang Yu, Yi-Hao Peng, Kevin Qinghong Lin, Jae Won Cho, Yale Song, Juho Kim. *GUIDE: A Benchmark for Understanding and Assisting Users in Open-Ended GUI Tasks*. CVPR 2026. https://arxiv.org/abs/2603.25864 . Dataset revision: `783caa868dc3a929ef99702731a1e0b27add48f1`.

The code is MIT licensed. GUIDE retains its own CC BY 4.0 license and access/privacy requirements. No raw videos, transcripts, credentials, or pretrained checkpoints should be committed. Project-wide scientific novelty and user benefit have not been established.
