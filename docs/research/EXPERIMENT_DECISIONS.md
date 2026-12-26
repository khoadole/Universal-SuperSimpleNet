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
