# Response to the internal review

| # | Action |
|---|---|
| 1 | Corrected in the paper and protocol. Motivation numbers and Fig. 1 recomputed on the 72 products outside the test set: seen 62.6 / 65.9 %, blind 40.2 / 56.0 % (shared / per-product threshold); the conclusion is unchanged |
| 2 | The change and the unfavourable result (-2.9 points [-3.9, 2.3]) are in the paper |
| 3 | Replaced by a Student-t prediction limit. It is competitive from n = 5, and better on the four other sets; the paper says so |
| 4, 5 | New table with the parts of the rule. The paper credits offset subtraction and replay, not shrinkage or blind scores |
| 6 | Row renamed "SSN head, WideResNet-50"; all differences from the published model listed |
| 7 | Stated in the method section |
| 8 | Experiment FINAL-BC (folds of specimens instead of products): ranking is the same (SR@5 47.5 against 47.1), but its out-of-fold threshold gives 39.3 % FPR against 1.4 %. The paper now says that blindness serves the threshold only |
| 9 | AnomalyCLIP retrained on the same 16,000 images as our models: AUROC 71.8 against 82.7, SR@5 19.9 against 45.3 (SSN head) and 45.9 (U-SSN). AdaptCLIP and ResAD remain undone |
| 10 | The method was frozen, so the rule is kept; stated as a limitation |
