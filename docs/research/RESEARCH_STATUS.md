# Research status (2026-12-29)

Read this first. Protocol: `EXPERIMENT_PROTOCOL_V2.md`. Decisions: `EXPERIMENT_DECISIONS.md`. Runs:
`EXPERIMENT_LEDGER.csv`. GPU: `gpu_ledger.csv`, 49.6 h of the 72 h cap. Paper: `../paper/icip2027/`.
Claims and evidence: `PAPER_CLAIMS.md`. Known weak points: `INTERNAL_REVIEW.md`.

**Question.** One supervised model and one threshold for products never seen in training.

**Contributions of the paper.** (1) SuperSimpleNet rebuilt on frozen DINOv3 and trained on many products (the
project author's own work); (2) evidence that a shared threshold that works on seen products fails on unseen
ones, mostly through one offset per product; (3) product-blind heads; (4) source-only calibration for zero or few
normal images of a new product.

**Main results, 48 locked products, ViT-B, three seeds.**

| | AUROC | SR@5 |
|---|---|---|
| SuperSimpleNet, WideResNet-50 (post hoc) | 78.6 | 30.2 |
| same head on DINOv3 ViT-B | 85.0 | 44.0 |
| U-SSN-B | 85.2 | 47.1 |
| AnomalyVFM (released weights) | 80.6 | 36.5 |

C1 +3.1 points SR@5 [0.9, 7.5]; C2 39.8 points [30.4, 49.4], and 35.5 [26.3, 45.5] with new images of seen
products. Source-only threshold at a 5 % target: 1.4 % FPR, 34.8 % recall; with five normal images 4.0 % and 56.2 %.

**What does not hold.** AnomalyVFM has the higher AUROC on Real-IAD, VisA, BTAD and MVTec AD. The blind heads do not
improve ranking reliably over one head with the same losses. The zero-shot threshold is too strict.

**Next, needs the owner.** See `CHECKLISTS.md`.
