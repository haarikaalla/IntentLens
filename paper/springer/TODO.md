# Author checklist before submission

The manuscript no longer contains placeholder markers. The items below were filled with standard
statements and must be confirmed by the author before submission.

## Author information (filled; please verify)
- [ ] E-mail: haarika.alla@siemens.com (taken from git config; use a personal address if this work is unrelated to your employer)
- [ ] Affiliation: "Independent researcher" (from the earlier draft)
- [ ] Funding: "No funding was received for conducting this study."
- [ ] Competing interests: "The author has no relevant financial or non-financial interests to disclose." (check employer policy)
- [ ] Zenodo: tag a GitHub release of `software/askwhen` and add the DOI to Code availability

## Data-dependent items (need GUIDE access + regenerated out-of-fold probabilities)
The GUIDE data are gated on Hugging Face (`kixlab/GuideBench`, HTTP 401 without a token), and the
IntentLens v2 training code / out-of-fold (OOF) probabilities are not in this repository.
- [ ] Number of recordings that contain >= 1 eligible help row (Sec. 8, Table C2 "Recordings with eligible help rows"). Simulations bracket it at 45 and 95.
- [ ] Regenerate OOF help probabilities (same folds, seeds 2026-2028) for all help models, incl. 5-member deep ensemble and MC dropout; save as CSV with the schema in `analysis/oof_audit.py`.
- [ ] Run `python analysis/oof_audit.py <oof.csv>`: paired recording bootstrap vs always-ask + Holm, recalibration baselines (Platt, isotonic, histogram, temperature, ensemble, MC dropout), debiased/binned ECE, Brier, log-loss, realised cost, decision curves, (rho, c_Q) map, empirical cost–AUROC frontier.
- [ ] Recompute Table 2 (reanalysis) from saved probabilities; state whether the reported costs used raw or temperature-scaled probabilities (currently unknown) and report both.
- [ ] Confirm how the earlier run chose the ask fallback (by q or by label); the new code uses q.
- [ ] Per-application base rates for the Decision Card.
- [ ] Regenerate Figs C5–C7 (reliability, temporal ablation, application-held-out) as vector PDFs.

## References to verify
- [ ] `angelopoulos2021ltt` cited as arXiv:2110.01052; check whether a journal version (reportedly Annals of Applied Statistics) should be cited instead.
- [ ] `yang2026guide` (GUIDE, CVPR 2026, arXiv:2603.25864): confirm final proceedings pages.
- [ ] `alla2026intentlens`: cited as the GitHub repository (software v0.2.0). If the IntentLens v2 report is posted (arXiv/OSF), cite that instead.
- [ ] `chen2025needhelp` DOI 10.1145/3706598.3714002: confirm.
- All other entries are standard, well-known publications; spot-check page numbers before submission.

## User study (Appendix D) — not run
- [ ] Name of ethics review board; approval number
- [ ] Participant compensation amount
- [ ] Power simulation for the fatigue slope (eta) before pre-registration
- [ ] Author approval to run

## Open theory items (stated as numerical observations, not theorems)
- [ ] Monotone shrinkage of the fatigue-optimal ask interval in f
- [ ] Sufficiency of the always-ask condition (Prop. 8)
- [ ] Frequentist regret of Thompson sampling in this partial-feedback setting
