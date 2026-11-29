# Explaining IntentLens accurately

**What is HCI here?** HCI studies how people use systems. Here, a pause or repeated action may reflect thoughtful exploration rather than failure. Offering help has an attention cost, so preserving user control matters. Follow-up: what would a user study measure? Unwanted interruptions, task progress, perceived control and satisfaction, with consent and an appropriate study design.

**What did you actually build and measure?** An audited GUIDE data pipeline, recording-grouped cohort proposals, media validation, frame extraction, and tested research software for temporal prediction, calibration and decision costs. Of 1,950 proposed task rows, 853 met unchanged temporal eligibility. No GUIDE model accuracy or assistance improvement is established. Follow-up: why are 853 rows not 853 independent users? They can share recordings, intervals and unidentified participants.

**What does GUIDE contribute?** Genuine GUI recordings and behaviour/intent/help annotations. Intent choices are sample-specific meanings, not four universal classes. Follow-up: how do you predict intent? Score a visual history against frozen embeddings of each candidate; candidate permutations should permute scores without changing help predictions.

**Why temporal modelling?** A sequence may distinguish exploration from being stuck, but seeing extra images can help even without order. Compare last frame, mean pooling, Transformer and shuffled order with the same encoder and examples. Follow-up: is temporal understanding novel? No; the intended contribution is a controlled study of calibrated assistance decisions.

**What is calibration?** Across comparable predictions of 80% help need, roughly 80% should be positive. Temperature scaling adjusts sharpness on separate data and leaves the argmax unchanged. Follow-up: why not use the validation set? It already selects models; a separate calibration set limits reuse bias.

**Why uncertainty?** It describes unreliable predictions. MC dropout produces varied outputs, but variation alone is not calibrated probability or proven epistemic uncertainty. Follow-up: how do you test usefulness? Compare NLL/Brier score and downstream cost on an untouched test set.

**What is the policy?** Help costs c_FP(1-p), silence costs c_FN p. Select minimum expected cost. This equals the threshold c_FP/(c_FP+c_FN). Follow-up: why is that not itself novel? It is standard decision theory, and the equivalent threshold is a mandatory baseline.

**What does clarification assume?** Our scenario assumes a question costs c_Q and returns perfect information with probability rho. Its cost is c_Q+(1-rho) times the best initial binary cost. GUIDE does not observe those responses. Follow-up: what would validate it? Real response accuracy, nonresponse, interruption burden and downstream outcome data.

**Why does the system stay silent?** When predicted help need is low or unnecessary interruption is costly, silence has lower expected loss. Follow-up: can high uncertainty alone justify asking? No; the value and cost of the response matter.

**Why did you stop model experiments?** The fixed protocol’s support floors failed after media validation. Training anyway would silently change the research protocol. Follow-up: what valid alternative exists? Propose a new fully checked cohort or explicitly narrow the claims and protocol for review.

**What caused timestamp failures?** Empty edits in MP4 containers delay the video stream. A controlled file yielded identical pixels under alternate edit handling; no missing content was recovered. Original capture versus export causality remains unresolved. Follow-up: why not shift timestamps? That would pair later images with earlier labels without evidence.

**Why are recording splits insufficient for user generalisation?** The participant mapping is unavailable; the same person can appear across recordings. Follow-up: can dates identify people? No, and we do not infer identities from filenames.

**What would you put on your resume?** “Built IntentLens, a reproducible GUI-assistance research toolkit; validated 1,068 media assets, audited temporal coverage for 1,950 annotation rows, and identified 853 eligible examples with recording-grouped evaluation safeguards.” Do not add accuracy, cost improvements, publication claims or a completed user study.
