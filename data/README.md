# GUIDE data handling

Obtain access through the official dataset: https://huggingface.co/datasets/kixlab/GuideBench . Dataset license: CC BY 4.0 as stated by its publishers. Attribute the original GUIDE authors and respect the access conditions and privacy review. This project does not redistribute recordings or transcripts.

Raw annotations and media stay outside the source repository. No audio or think-aloud transcription is used as model input. URLs and recording identifiers must never be passed as predictor features.

There is no verified participant mapping. Partitions are recording-disjoint, not claimed participant-disjoint. The same recording assignment applies to every task, including overlapping intervals. Candidate intent text is only for the candidate-scoring task; do not route annotation options or ground-truth intent into the visual help head.

Known ambiguous recording aliases are excluded. Binary-help intervals repeated with the same binary label count once; original help-content variants remain in raw annotations. Every change or exclusion is written to a manifest.
