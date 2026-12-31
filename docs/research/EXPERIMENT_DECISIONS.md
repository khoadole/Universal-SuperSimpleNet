# Decisions and pre-registered hypotheses

Newest last. Each entry is written before the results it talks about, unless marked "after".

**D1 (2026-12-26) One backbone pass, many heads.** The backbone is frozen, so heads can share
every batch. `ussn.train` trains 13 heads in the time the pilots needed for one (21 min for
4,000 steps), and comparisons inside a run are paired. Training otherwise follows the pilots:
same images, augmentation, losses, learning rates, 4 epochs, x0.16 in the last one.

**D2 (after) The gap is mostly one offset per category.** On the pilot scores, subtracting each
category's mean normal logit (oracle) closes 78-93 % of the distance between SR@5 and the
per-category threshold; adding a scale correction closes 95-100 % (`analysis/decompose.py`).
So a method has to remove or predict a product-level offset; reshaping tails is secondary.

**D3 EXP-B hypotheses.** (a) The contrast readout, not the losses, gives CAL2 its SR@5 gain.
(b) A 32x32 head grid matches the 64x64 grid (the x2 upsampling adds no information on ViT
tokens); if so, later experiments use 32x32. (c) A head scores the normals of a category it
never saw higher and less consistently than a head of equal quality that saw it. If (c) fails,
out-of-fold evidence has no advantage and the cross-fitting idea is dropped.

**D4 EXP-C hypotheses (screening, seed 0).** Removing the image-level mean of the frozen features
(`center`), or replacing features by their residual to similar patches of the same image
(`selfref`), removes part of the offset. Discard a variant whose SR@5 is not at least 0.02
above `raw`; keep at most two for three replicates.

**D5 Novelty constraints (literature review, 2026-12-26).** Score shift between products and
fixed source thresholds on unseen targets are already published (CMRC 2612.16016, CRESS
2610.00236); out-of-group stacking and thresholds are known outside inspection. The paper must
not claim those as firsts.

**D6 (after EXP-B/C seed 0, 45k development images).** (c) of D3 holds clearly: on source products the
fold heads reach SR@5 0.52 (per-product threshold 0.59) when they have seen the product and 0.30
(0.49) when they have not; worst product FPR 0.29 vs 0.97. Seen-product validation hides the
problem; blind heads reproduce what happens on the 40 development products.
*Rejected at screening:* `center`, `inorm`, `selfref`, `mixstyle` (no SR@5 gain >= 0.02 over `raw`;
two identically configured baselines differ by 0.038 in one seed, so single-seed SR@5 is noisy).
`raw+selfref` gains about 0.01-0.015 AUROC and is kept as an option. *Rejected:* linear or small
MLP readouts and tail losses on map statistics, whether fitted on blind or seen evidence, and
CADA-style offset regressors from the frozen image descriptor (cross-validated R2 about 0 with
120 products): product offsets agree between our heads (r = 0.89) and with AnomalyVFM (r = 0.73),
which shares neither data nor backbone with them, so most of the offset looks intrinsic to the
product rather than an accident of one head.

**D7 Method direction (before EXP-D).** Category cross-fitting is used for calibration, not for a
second-stage scorer: (1) K blind heads trained in the same pass on the shared frozen backbone;
(2) the shared threshold is the (1 - alpha) quantile of blind scores of the source products;
(3) with K normal images of a new product, its offset is estimated by empirical Bayes, with the
between-product variance taken from blind scores. First check (one seed, 5 % target): threshold
from seen products gives 25 % realised FPR, from blind heads 7.8 %; one normal image cuts the worst
product's FPR from 0.94 to 0.48. To be tested on three seeds and against the baselines below.
Baselines: held-out images of seen products (CMRC protocol), 20 held-out products, single split
instead of rotation, target-only thresholds from K images, AnomalyVFM with the same source rule.

**D8 EXP-D (screening, seed 0).** Can the detector itself be made more comparable across products?
Candidates: domain randomisation, ViT-B, +8k images of 15 Real-IAD products. Keep one if SR@5 averaged
over the full-data and fold-ensemble variants rises by >= 0.03 over the base run.

**D9 (after EXP-B, three replicates).** SR@5 relative to `B0_abs` (0.286), 40 products:
contrast + losses (CAL2) +0.037 [+0.009, +0.056], AUROC -0.013; contrast only +0.019 [-0.001, +0.043],
AUROC -0.011; **absolute readout + losses +0.040 [+0.010, +0.064], AUROC -0.003 [-0.009, +0.003]**,
all replicates positive; hybrid +0.002. So D3(a) was wrong: the losses give the gain and the contrast
readout costs ranking. `B3_abs_cal` passes the adoption rule and replaces CAL2 as recipe and as the
strongest baseline. D3(b): the 32x32 grid changes SR@5 by +0.000 and AUROC by -0.004 at a quarter of
the head cost. But it loses localisation (pixel AP 0.479 -> 0.449, AUPRO 0.793 -> 0.777), so by rule 5 it is
not adopted for the final model; it is used for score experiments only. A cheap fix is tested in
EXP-E: predict 2x2 sub-cells per token (`shuffle`) instead of interpolating the features. The losses
do not change localisation (pixel AP 0.479-0.480 for every 64x64 variant). EXP-D was edited to use the absolute readout before it started.

**D10 (after EXP-D seed 0, before EXP-F).** Mean change over five head types: domain randomisation SR@5
+0.024, AUROC +0.001; +8k images of 15 Real-IAD products SR@5 +0.014, AUROC +0.009 (also 50 % more
images and steps). Neither reaches the 0.03 bar in one seed. `cal_strong` (x4 weights) loses AUROC: rejected.
Because single-seed noise is about 0.02, the two cheapest candidates (domain randomisation, `raw+selfref`
input) get a 2x2 test with three replicates (EXP-F). Rule: adopt a factor if its main effect on SR@5 of the
blind ensemble and the single head, averaged, is >= 0.02 with a bootstrap interval above 0 and AUROC does
not fall by more than 0.005. Real-IAD sources are kept for the cross-set-up question only.

**D11 Few-image rule.** Shrinking the variance as well as the offset improves the rule for n >= 5 on EXP-B
(n = 5: recall 0.431 at 4.6 % FPR against 0.410 at 4.4 %; worst product 0.15 against 0.21). Adopted.

**D12 (after EXP-D ViT-B, seed 0).** A frozen DINOv3 ViT-B raises SR@5 by 0.051 and AUROC by 0.020 on average
over five head types, more than any head-side change. The number of trained parameters hardly changes.
The final study therefore reports two sizes, U-SSN-S and U-SSN-B, with the same heads and recipe. This
also bounds the head-side story: better frozen features make unseen products more comparable.

**D13 (after EXP-E, three replicates, 2x2x2 over the calibration terms).** SR@5 gain over the plain objective:
balance + variance +0.032 [+0.013, +0.045] at AUROC -0.001; all three terms +0.032 [+0.017, +0.046] at
AUROC -0.000. Variance alone gives +0.019 and costs 0.011 AUROC; balance alone +0.009; the map-flatness term adds
nothing (balance + flatness +0.004). The final recipe is absolute readout + class-balanced score loss +
batch variance of normal scores. The sub-cell head recovers a third of the localisation lost by the
32x32 grid (pixel AP 0.449 -> 0.461, 64x64: 0.479), not enough; the final models use the 64x64 grid.

**D14 (after EXP-F, three replicates, 2x2).** Main effects on SR@5: domain randomisation +0.013
[-0.002, +0.030]; `raw+selfref` +0.004 [-0.022, +0.016]. Both miss the 0.02 bar: rejected, although
randomisation is positive in most cells. The recipe stays the simplest one.

**D15 Method frozen** (`configs/ussn/final.yaml`, tag `protocol-v2-frozen-method`): SuperSimpleNet head, absolute
readout, 64x64 grid, class-balanced score loss, normal-score variance penalty (weight 1), K = 4
product-blind heads averaged in logits, thresholds and offset/scale adaptation from blind source scores
(`ussn/calibrate.py`). Two backbones, DINOv3 ViT-S and ViT-B. Baseline on the same batches: one
SuperSimpleNet head with the original objective (`abs`).

**D16 (2026-12-29, after the final scores) Contribution framing.** Moving SuperSimpleNet from WideResNet-50 to
frozen DINOv3 with multi-product training is the project author's own work and is presented as the first
contribution. Rows "SSN head, DINOv3" are therefore ablations of U-SSN, never "the original SuperSimpleNet"; the
starting point is the WideResNet-50 row. DINO features are common in anomaly detection (Dinomaly, AD-DINOv3,
AnomalyVFM), so the paper claims the adaptation and its matched measurement, not a first use of DINOv3.
The registered test C1 keeps its registered comparator (same DINOv3 features).

**D17 (2026-12-31) Name and framing.** The authors chose a model-centric paper: UniSSN (base model, one head) as the primary
contribution, product-blind calibration as the methodological one, and the transfer study as supporting evidence. Older documents say
U-SSN. No result, limitation or negative finding was removed.
