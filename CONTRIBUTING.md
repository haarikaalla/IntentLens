# Contributing

Keep scientific claims traceable to executed scripts and saved predictions.
Never commit restricted recordings, screenshots, raw annotations, candidate
texts, credentials, private URLs, participant information, or unredistributable
checkpoints.

Before submitting changes:

```sh
python -m unittest discover -s tests -v
python -m compileall -q src scripts app tests
```

Experiments must state a hypothesis before execution, preserve recording groups,
use the approved eligible cohort consistently across comparisons, and save
configuration, predictions, metrics, logs, and environment details. Label
synthetic software fixtures clearly and never report them as research samples.
