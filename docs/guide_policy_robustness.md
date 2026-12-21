# GUIDE decision audit: weighting and application holdout

This analysis complements the manuscript *Decision-Theoretic Auditing of Proactive GUI Assistance: Quantifying the Value of Nonresponse Fallbacks*. It uses 974 labeled help opportunities from 118 recordings and ten applications in the existing GUIDE benchmark. It reports scenario costs under fixed costs and assumed resolving response. The repository's separate visual feasibility cohort remains support-gated.

## Results

| Analysis | Weights | Constant cost | Policy cost | Saving | Fallback contribution |
| --- | --- | ---: | ---: | ---: | ---: |
| Saved CatBoost | Observations equal | 0.38101 | 0.35780 | 0.02320 | 0.01971 |
| Saved CatBoost | Recordings equal | 0.36319 | 0.35659 | 0.00660 | 0.00076 |
| Held-out application, time + prior count | Observations equal | 0.38943 | 0.34215 | 0.04728 | 0.03799 |
| Held-out application, time + prior count | Recordings equal | 0.37942 | 0.34466 | 0.03476 | 0.03123 |
| Held-out application, time only | Observations equal | 0.38943 | 0.36869 | 0.02074 | 0.01951 |
| Held-out application, time only | Recordings equal | 0.37942 | 0.37567 | 0.00375 | 0.00179 |

For the saved CatBoost predictions the 95% paired recording-bootstrap interval for the equal-recording total saving is [−0.00765, 0.02022]. The interval for the fallback component is [−0.01260, 0.01329]. The original estimate that 85% of the gain comes from the fallback therefore depends on observation weighting.

For each application holdout, a fixed logistic regression trained on the other nine applications predicts a help probability. Application identity is excluded, and the constant comparator is chosen from training prevalence. The time-and-count model reduces observation-weighted cost by 12.14%, with 80.35% of the gain attributed to fallback choice. The direction is favorable in nine of ten applications. A clock-only model is weaker, especially under equal recording weights. The count feature assumes access to previously annotated decision opportunities. An online policy would need a separate mechanism for finding those opportunities.

These are retrospective comparisons within a previously studied benchmark. They do not support prospective deployment or user-effect claims. The model and comparator differ between the CatBoost and refit blocks, so their savings should not be compared as an architecture ranking. The regression fits across folds share data. Reported bootstrap intervals condition on the saved CatBoost predictions.

## Reproduce

Install NumPy, pandas and scikit-learn. Use `annotations/3_help_annotations.json` from the [pinned GUIDE revision](https://huggingface.co/datasets/kixlab/GuideBench/tree/783caa868dc3a929ef99702731a1e0b27add48f1). The annotation file used here has SHA-256 `a1a80cb82e0746a53920c3e4d3335ad83ba5dcad709a72f281c400cd9a6b33a3`.

```sh
python analysis/guide_policy_robustness.py /path/to/3_help_annotations.json /tmp/intentlens_holdout
```

This runs both leave-one-application-out variants. To reproduce the saved CatBoost weighting comparison as well, pass the original `DiscoverAI_ALL_IN_ONE_MASTER (1).zip` in place of the JSON. That archive contains the fitted predictions and is not included in the repository. The public annotation-only run reproduced all held-out application aggregates from the master ZIP.

The [analysis specification](guide_policy_robustness_protocol.md) and [aggregate tables](../results/guide_policy_robustness/) accompany the manuscript. The highest-value next check is to apply a frozen policy and comparator to a genuinely independent cohort using a decision-opportunity definition that can operate without benchmark annotations.
