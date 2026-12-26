# Research status

Read this first when resuming. Protocol: `EXPERIMENT_PROTOCOL_V2.md`. Decisions: `EXPERIMENT_DECISIONS.md`.
GPU ledger: `gpu_ledger.csv` (hard cap 72 h). Literature: `LITERATURE_REVIEW.md`.

**Goal.** ICIP 2027 paper (deadline 31 March 2027, 5 pages + 1 of references, double-anonymous):
one supervised model and one threshold for products never seen in training. No public release,
push or submission without the owner's approval; commits carry no assistant attribution.

**Setup.** Environment `.venv` (local). Runs, scores and packed images are outside the repository;
paths come from `scripts/env.local.sh` (not tracked). `ussn/` holds the experiment code.

## Verified so far

* A shared threshold costs about half the recall on 40 unseen products (E7 148k: 0.28 vs 0.55).
* 78-93 % of that gap is one offset per product (oracle analysis, D2).
* AnomalyVFM reproduced on 9,980 development images: macro AUROC 0.792 vs 0.793 published
  (39 categories, per-category correlation 0.98). It has the same problem: SR@5 0.274 vs 0.508
  with per-category thresholds.

## Running / next

1. EXP-C seed 0: head inputs without the product-level feature offset.
2. EXP-B seeds 1-2: readout x loss ablation and category folds; then `analysis/stage2.py`.
3. Decide the method; three replicates; full-scale training on the 92 final source categories.
