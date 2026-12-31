# Research status (2026-12-30)

Read this first. Protocol: `EXPERIMENT_PROTOCOL_V2.md`. Decisions: `EXPERIMENT_DECISIONS.md`. Runs:
`EXPERIMENT_LEDGER.csv`. GPU: `gpu_ledger.csv`, 67.6 h of the 72 h cap; no further runs planned. Paper: `../paper/unified/` (one manuscript, merged on 2026-12-31 from two drafts; read its `MERGE_NOTES.md`).
Claims and evidence: `PAPER_CLAIMS.md`. Known weak points: `INTERNAL_REVIEW.md`.

**Paper.** "UniSSN: One Model, One Threshold for Unseen Industrial Products". Primary contribution: the model UniSSN (called U-SSN in
older documents). Methodological contribution: product-blind calibration. Supporting evidence: when and why it transfers.

**Contributions of the paper.** (1) SuperSimpleNet rebuilt on frozen DINOv3 and trained on many products (the
project author's own work); (2) evidence that a shared threshold that works on seen products fails on unseen
ones, mostly through one offset per product; (3) product-blind heads; (4) source-only calibration for zero or few
normal images of a new product.

**Main results, 48 locked products, ViT-B, three seeds.**

| | AUROC | SR@5 |
|---|---|---|
| SuperSimpleNet, WideResNet-50 (post hoc) | 78.6 | 30.2 |
| UniSSN-B (same head on DINOv3 ViT-B) | 85.0 | 44.0 |
| + product-blind calibration | 85.2 | 47.1 |
| AnomalyVFM (released weights) | 80.6 | 36.5 |

C1 +3.1 points SR@5 [0.9, 7.5]; C2 39.8 points [30.4, 49.4], and 35.5 [26.3, 45.5] with new images of seen
products. Source-only threshold at a 5 % target: 1.4 % FPR, 34.8 % recall; with five normal images 4.0 % and 56.2 %.

**Added after an internal review (post hoc, planned before their results).** With the same heads but folds of
specimens instead of products, ranking is the same and the source threshold gives 39.3 % FPR instead of 1.4 %. With the
same 16,000 training images, SR@5 is 45.3 for UniSSN-B, 45.9 with product-blind calibration, and 19.9 for AnomalyCLIP.

**Factors (from existing scores).** 15 to 120 products at 16,000 images halve the spread of normal scores (14.8 to 7.1);
7 times more images raise AUROC by 2.3 but double the spread (6.1 to 12.3) and leave SR@5 unchanged.

**What does not hold.** AnomalyVFM has the higher AUROC on Real-IAD, VisA, BTAD and MVTec AD. The blind heads do not
improve ranking over an ordinary ensemble. 20 held-out products calibrate about as well as blind scores. The zero-shot threshold is too strict.

**Next, needs the owner.** See `CHECKLISTS.md`.
