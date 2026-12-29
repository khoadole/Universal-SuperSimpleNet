# Internal review of the draft (2026-12-29)

An independent, read-only review that recomputed the numbers from the score files. Score 2.5/5, weak reject.
Main reason: the draft did not show that blind heads beat cheap alternatives. Responses: `REVIEW_RESPONSE.md`.

| # | Major point |
|---|---|
| 1 | "No locked product was scored before the freeze" was false: the 48 test products are among the 120 development training products, and Fig. 1 used them |
| 2 | The comparator of C2 was changed before scoring and the draft did not say so; the original one goes against the method |
| 3 | The target-only baseline (mean + 1.645 SD) was too weak |
| 4 | Shrinkage had no ablation; its effect is small |
| 5 | The few-image rule works as well with 20 held-out products |
| 6 | The WideResNet-50 row is not the published SuperSimpleNet |
| 7 | With target images, "one threshold" is one per product in raw scores and needs the product identity |
| 8 | No control that separates blindness from ensembling |
| 9 | No competitor retrained on the same 92 products (AdaptCLIP, AdaCLIP, ResAD) |
| 10 | The threshold is set on single heads but used on their mean |

Checked and clean: tables match the saved results; Eqs. 1-2, folds, losses and averaging match the code; no test product
in training, thresholds or calibration of the final models.
