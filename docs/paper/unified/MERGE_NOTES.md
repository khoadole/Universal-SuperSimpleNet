# One paper from two drafts

This directory is the only manuscript to edit from now on. Backups, unchanged:

| Draft | Files | Git tag |
|---|---|---|
| Gad, WACV template | `docs/paper/main.tex`, `sec/`, `main.bib`, `figures/fig1_pipeline.*` | `draft-gad-wacv` |
| ICIP draft on thresholds | `docs/paper/icip2027/` | `draft-icip-v1` |

Target: ICIP 2027 (deadline 31 March 2027, 5 pages + 1 of references). Both WACV 2027 rounds closed in 2026.

## Direction (set by the authors, 2026-12-31)

Model-centric: **UniSSN: One Model, One Threshold for Unseen Industrial Products**.

1. Primary contribution: UniSSN, the base model.
2. Methodological contribution: product-blind calibration, an extension that leaves the architecture unchanged.
3. Supporting evidence: Gad's motivation and questions. Q1, when does many-product supervision beat zero-shot detectors; Q2,
   what drives the transfer; Q3, which source threshold holds.

## What comes from where

| Part | Source |
|---|---|
| Factory-archive motivation, Q1 and Q2 | Gad |
| Known against new imaging set-up; supervision stated per method; table of roles | Gad |
| Related work by data access (products seen in training / unseen products) | Gad, shortened |
| Feature path, RMS scaling, shared adaptor, stop-gradient, max-pooled masks, loss equations, contrast readout | Gad, checked against the code |
| Factor table (backbone, products, images, readout x losses, grid) | design by Gad; filled from existing runs (`analysis/factors.py`) |
| Defect-size analysis, limitations | design by Gad; numbers computed from existing scores |
| Fig. 1a, base model | after Gad's pipeline figure |
| Threshold analysis, product-blind heads, few-image rule, controls, matched AnomalyCLIP, statistics | ICIP draft |

## Terms

* **UniSSN** (Universal SuperSimpleNet): the base model, one SuperSimpleNet head on frozen DINOv3, trained on many products with
  SuperSimpleNet's loss. UniSSN-S and UniSSN-B are the ViT sizes. Both drafts called it U-SSN; the code package stays `ussn`.
* **Product-blind calibration**: calibration losses + K = 4 product-blind heads + the threshold rule for zero or few normal images.
* Table rows: "+ calibration losses" is one head with the losses only; "+ product-blind heads" is the full calibration.
* In `results/final/`, `abs-*` is UniSSN, `cal-*` adds the losses, `ussn-*` is UniSSN with product-blind calibration.

What the paper does not claim: a new architecture (all parts are known), first use of DINOv3 or of cross-fitting, better ranking through
the calibration, a guarantee on false alarms, or an advantage on new imaging set-ups. With target images, the shared threshold applies to
corrected scores and the product must be known.

## Where the drafts disagreed

| Point | Decision | Reason |
|---|---|---|
| Contrast readout and flatness loss in the final method | ablation only | contrast costs 1.1 points of AUROC and adds no recall to the losses; flatness adds nothing (D9, D13) |
| Under 2 M trained parameters | true for one ViT-S head; four heads have 7.7 M (S) or 8.9 M (B) | parameter count |
| RMS scaling as a source of gain | described, no effect claimed | an earlier test found it within noise on ViT-S |
| "Pre-registered, leakage-free" | "two registered tests"; exposure of the 48 products in development is stated | they were in the development training set |
| 56.7 GFLOPs | left out | does not agree with our own count (37 GMACs); latency is reported instead |

## In Gad's draft, but no run exists

Cut, not reported as results. Those marked * would strengthen the paper most.

* Training on Variety + Real-IAD (M-VR) as main model *; training only on MVTec AD as matched anchor
* AdaptCLIP *, WinCLIP, AnomalyVFM with DINOv3; latency of the competitors
* MPDD, MVTec LOCO, MVTec AD 2
* Five replicates (we have three); a 90/10 source validation split; near-duplicate check by hash
* Image counts at a fixed number of updates (ours also differ in updates)
* Conformal maximum and K up to 60

GPU: 67.6 of 72 h used. Nothing was run for this merge.
