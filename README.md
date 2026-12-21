# IntentLens

## GUIDE policy robustness

The [retrospective robustness analysis](docs/guide_policy_robustness.md) evaluates
how weighting and application holdout affect estimated decision cost. It provides
an annotation-only reproduction path, a training-selected constant comparator,
and aggregate results. This is separate from the visual cohort validation and
uses no live intervention outcomes.

## Springer draft evidence bridge

The [GUIDE decision audit](analysis/guide_decision_audit.py) and
[Colab notebook](analysis/IntentLens_GUIDE_audit_Colab.ipynb) reproduce the
checked-in 60-recording cohort findings and provide a paired policy analysis for
genuine held-out per-row predictions. The current
[notebook plots](analysis/IntentLens_GUIDE_audit_Colab.ipynb) show measured cohort
eligibility, source and label attrition, plus an explicitly assumption-based decision sensitivity
curve. The optional model comparison plot appears only after genuine held-out
predictions are supplied. The current
[audit result](results/guide_decision_audit.json) reports 853/1,950 eligible rows,
181 help rows (68 no-help, 113 help), and failed support gates. Its cost calculation
is explicitly an assumption-based scenario; no new trained-model or human outcome
is claimed. The attached Springer draft's separate 441-help-row reported evaluation
cannot be regenerated from this repository because its per-example predictions are
not present. See the [study and manuscript bridge](docs/springer_study_bridge.md)
for the proposed empirical HCI direction and evidence requirements. A
[participant-level study analysis script](analysis/hci_study_analysis.py) is ready for
genuine randomized trial data; no participant outcomes are included.

**Agency-aware intervention-value learning for user-aware intelligent interfaces.**

IntentLens investigates when a GUI assistant should offer help, ask a question or stay silent. It combines a reproducible GUIDE data audit with research software for temporal prediction, calibration and explicit decision costs.

> **Current status: verified data audit and tested software; the planned model study is blocked by insufficient class support.** No GUIDE-trained model, accuracy improvement, user-benefit claim or completed research publication is presented. Synthetic software tests are not benchmark experiments.

## Measured findings

| Approved cohort result | Count |
|---|---:|
| Media assets validated | 1,068 |
| Media with usable video streams | 1,052 |
| Annotation rows checked | 1,950 |
| Eligible task rows | 853 |
| Behaviour / intent / help rows | 424 / 248 / 181 |
| Unique eligible recording/time intervals | 811 |
| Recordings retaining eligible rows | 59 |

The proposed help train/validation/calibration/test partitions retain 18/21, 15/29, 16/34 and 19/29 negative/positive examples. They fail the prespecified support gates. No samples were moved, invented, repeated or relabelled to make an experiment appear feasible. These findings describe this targeted cohort, not the release-wide failure rate.

![Actual cohort eligibility](results/plots/cohort_eligibility.png)

See the [validation report](results/cohort60_validation/validation_report.md), [machine-readable summary](results/cohort60_validation/cohort_summary.json), [working manuscript](paper/paper_draft.md), [architecture](docs/architecture.md) and [interview guide](docs/interview_preparation.md).

The journal-level research direction distinguishes predicting apparent help need from estimating whether an intervention actually benefits a user. See the [ACM submission readiness assessment](paper/acm_submission_readiness.md) and [causal HCI protocol](paper/causal_hci_protocol.md). These are proposed research materials, not evidence that a human study has run.

## Implemented, tested and remaining

| Component | Status |
|---|---|
| Annotation audit, acquisition, full video decoding, original timestamps, recording grouping, RGB extraction | Executed on approved GUIDE data |
| Exact cohort manifest restoration from authorised source files | Executed; hashes match |
| Last-frame, pooling and temporal Transformer; behaviour/help heads; intent candidate scoring | Software-tested on synthetic fixtures |
| Masked multi-task losses, checkpoint save/load, early stopping, separate calibration and saved test predictions | Software integration-tested on synthetic fixtures |
| Majority/XGBoost, scalar temperature scaling, MC dropout, expected-cost policy | Implemented; core properties/software fixtures tested |
| Deep-ensemble probability aggregation | Implemented helper; no trained ensemble experiment |
| Streamlit eligible-frame inspector and hypothetical cost explorer | App-tested; no trained predictions fabricated |
| Frozen pretrained feature extraction | Implemented adapter; pretrained weights not downloaded/executed for this unsupported cohort |
| MLflow tracking | Optional integration implemented; no benchmark tracking run claimed |
| Docker | Demo Dockerfile supplied; local Docker daemon unavailable, so no build claim |
| Model benchmark, ablations, user study, validated deployed assistant | Not completed; cohort/protocol amendment needed |

## Quick start: software tests and prototype

Use Python 3.11. The data-only requirements also work in the recorded audit environment; research dependencies are pinned separately. The macOS ARM lock file records the tested environment, not a universal cross-platform lock.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-research.txt
pip install --no-deps -e .
python -m unittest discover -s tests -v
streamlit run app/demo.py
```

The demo does not manufacture model predictions. Without a trained model, its help-probability slider is explicitly hypothetical. An optional local eligible-frame manifest displays the cached screenshots. No dataset or credentials are bundled.

Linux users can install CPU-only PyTorch first to avoid unnecessary GPU dependencies:

```sh
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-research.txt
```

For the demo container, once Docker is running:

```sh
docker build -t intentlens .
docker run --rm -p 8501:8501 intentlens
```

## Reproduce the audited data pipeline

The acquisition/audit scripts preserve the original workspace layout. Clone this repository as `outputs/intentlens` inside a workspace and execute data commands from that workspace root:

```text
workspace/
  outputs/intentlens/     # this repository
  work/guide/            # five authorised GUIDE source files
  work/phase2/           # local media/frame caches, never committed
```

Obtain the five annotation/manifest files through authorised access to [GUIDE on Hugging Face](https://huggingface.co/datasets/kixlab/GuideBench), revision `783caa868dc3a929ef99702731a1e0b27add48f1`: `1_taxonomy_annotations.json`, `2_intent_annotations.json`, `3_help_annotations.json`, `video_urls.csv`, `segment_urls.csv`. Keep them unchanged. The restoration script accepts original CRLF or LF CSV encoding and verifies content hashes. The public cohort plan contains pseudonymous recording hashes, source-row identifiers and asset hashes/sizes—not raw annotations, candidate texts or media URLs.

```sh
python outputs/intentlens/scripts/restore_cohort_plan.py --data work/guide --output outputs/intentlens/results/cohort_design
python outputs/intentlens/scripts/acquire_cohort.py
python outputs/intentlens/scripts/prepare_cohort.py
python outputs/intentlens/scripts/extract_cohort_frames.py
python outputs/intentlens/scripts/verify_outputs.py --splits outputs/intentlens/data/splits/cohort60_validated --frames work/phase2/cohort60_frames --output outputs/intentlens/results/cohort60_validation/integrity_checks.json
python outputs/intentlens/scripts/report_cohort_validation.py
python outputs/intentlens/scripts/plot_audit.py
```

Acquisition is explicitly scoped to 1,068 media assets, about 3.41 GB total before local reuse. It uses bounded HTTPS requests to the publisher’s host, exact range/size checks, MP4 signatures, hashes and local-only decoding. These checks do not certify files as malware-free. Interrupted work reuses completed media. Preserve run logs when resuming; active processing time and successful payload bytes are not the same as elapsed time across an interruption or all retried network bytes.

For a fresh inventory audit, `scripts/audit_guide.py --data work/guide --output outputs/guide_audit_verified.json --check-media` inspects the annotations and published media metadata. Cohort-design scripts document the historical proposal process; reproducing that exact process also needs the recorded pilot/local-availability evidence. The public restoration plan reproduces the approved acquisition manifests directly without recreating the availability history.

## Model experiments: gated, not executed on GUIDE

The command below intentionally fails for the current cohort before loading features or downloading model weights:

```sh
python -m intentlens.experiment \
  --summary outputs/intentlens/results/cohort60_validation/cohort_summary.json \
  --features work/features.npz \
  --config outputs/intentlens/configs/training.json \
  --output work/runs/transformer
```

Expected result: `TRAINING BLOCKED: verified cohort fails prespecified support gates`. A new reviewed protocol/cohort is required; do not flip a JSON flag to bypass the evidence. The available experiment configurations are marked unexecuted in `experiments/registry.json`.

After a supported cohort is approved, `scripts/cache_features.py` builds frozen image/candidate-text features; `intentlens.experiment` trains/checkpoints the feature model, selects on validation, calibrates separately, and saves per-row test probabilities and metrics. `scripts/run_baselines.py` handles majority/XGBoost behaviour and help baselines. `scripts/evaluate_policy.py` evaluates genuine saved help predictions across the declared cost grid. These commands are executable research interfaces, not evidence that those experiments have run.

## Research safeguards and interpretation

- Eight distinct decoded frames must fall inside each annotation, with endpoint gaps at most 0.5 s. Repeated copies of one frame are not temporal evidence. The rule may bias against still-screen behaviour.
- Recordings stay together across tasks and splits. Participant mapping is unavailable, so no participant-disjoint generalisation is claimed.
- No audio or think-aloud transcripts enter visual models. Candidate text enters only intent scoring; ground-truth context and IDs are not help features.
- Intent means scoring sample-specific choices. A–D are not stable semantic classes.
- A fixed binary cost policy is mathematically equivalent to a probability threshold. Clarification costs assume response outcomes not observed in GUIDE.
- Offline scenario cost cannot establish user satisfaction, productivity or improved agency.

## Code guide

`media.py`, `data.py`, `preprocessing.py`: raw evidence to checked sequences. `features.py`: frozen pretrained adapters/cache. `modeling.py`: visual sequence models and masked heads. `uncertainty.py`: temperature, dropout and ensemble aggregation. `decision.py`: explicit action costs. `metrics.py`: calibration, classification, risk–coverage and recording bootstrap. `experiment.py`: gated training/evaluation/checkpoints and optional MLflow. `baselines.py`: training-only classical baselines. `scripts/`: reproducible command-line stages. `tests/`: software fixtures only. `app/demo.py`: inspection and cost explanation.

## Sources and licence

GUIDE: Yang et al., *A Benchmark for Understanding and Assisting Users in Open-Ended GUI Tasks*, CVPR 2026. [Project](https://guide-bench.github.io/) · [Paper](https://arxiv.org/abs/2603.25864). Full verified references are in the manuscript. Code is MIT licensed; GUIDE retains its own licence and access conditions. This repository does not redistribute recordings, screenshots, raw annotations, credentials or model checkpoints.
