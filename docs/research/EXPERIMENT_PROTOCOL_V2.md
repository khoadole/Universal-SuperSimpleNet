# Evaluation protocol V2 (shared-threshold setting)

Written 2026-12-26, before any V2 score file existed. It governs all experiments from EXP-B
on and supersedes the metric, gate and roadmap sections of the 2026-11-13 documents. The
category roles of the 2026-11-13 review are kept. Changes after this date are listed at the end.

## Setting

One checkpoint, one threshold, no target reference image, no target fine-tuning and no
product identity at inference. Main scope: products not seen in training, imaged on a set-up
that is represented in training (Real-IAD Variety). Other set-ups are secondary.

## Category roles

| Role | Development | Final |
|---|---|---|
| Training (source) | 120 Variety categories (`split_120_20_20.json`, train) | 92 (`final_v2.json`, source) |
| Held-out calibration | 20 of the 40 development categories, normals only | 20 (`calibration`, the old TEST-20) |
| Evaluation | 40 development categories (old val-20 + TEST-20), official test list | 48 (`T_var`), official test list |
| Other set-up (secondary) | Real-IAD `R_dev` | Real-IAD `R_test`; MVTec AD as a disclosed development benchmark; VisA if obtained |

Exposure to be stated in the paper: the 40 development categories were scored many times;
T_var was never scored but its images were training data in earlier exploratory models; R_test
categories were held out once in early runs of another model. Final models never train on
T_var, calibration or R_test images. Images of one category never cross roles, so views of
one specimen cannot either. Unmasked anomalous images are excluded from training.

T_var and R_test are scored once, after the tag `protocol-v2-frozen-method`.

## Metrics (`ussn/metrics.py`, unit-tested)

Categories have equal weight. A sample is anomalous if score > threshold. Quantiles take the
smallest observed value whose weighted normal mass reaches 1 - alpha (no interpolation; ties
stay together, so FPR never exceeds alpha on the calibration data). Scores are never
normalised with evaluation-category statistics.

* **SR@a (primary, method selection).** Macro recall when the single threshold gives macro
  FPR = a on the evaluated categories. Every method is compared at the same realised false
  alarm rate, so a method cannot win by raising more alarms. This is a ranking-type quantity
  over all products, not a deployable operating point. Reported at a = 1, 5, 10 %; 5 % is primary.
* **Deployable operating point.** A threshold frozen on categories that are not evaluated;
  realised macro FPR and recall are always reported together, with median, P90 and worst
  category FPR and the share of categories above 10 % FPR.
  Threshold sources: (i) held-out categories' normals; (ii) source categories scored by heads
  that never trained on them (out-of-fold). In development, (i) uses the two fixed directions
  val-20 -> TEST-20 and back, plus 200 seeded 20/20 splits as a sensitivity analysis; repeated
  splits are not independent samples.
* **References, never mixed with the above.** Few-shot: per-category threshold from 20 normal
  images of the target. Oracle: per-category threshold from its test normals.
* Macro image AUROC, category-balanced pooled AUROC, image AP, pixel AUROC, pixel AP, AUPRO
  (FPR <= 0.3), parameters, latency, memory.

## Statistics

Replicates are training seeds 0-2 with their own 16k-image lists. Heads of one run share every
batch, so within-run comparisons are paired. Uncertainty: category bootstrap (2,000 draws),
threshold re-estimated in every draw, metric averaged over replicates; the seed spread is
reported separately. The number of tried variants is kept in EXPERIMENT_LEDGER.csv.

## Adoption rule for a method (fixed before results)

Against the strongest controlled baseline trained on the same batches:
1. SR@5 improves by >= 0.03, with the 95 % bootstrap interval above 0;
2. same sign in all three replicates;
3. macro AUROC loss <= 0.005, or the change is reported as a trade-off, not an improvement;
4. SR@1 and SR@10 do not get worse; P90 category FPR at SR@5 does not grow by more than 0.02;
5. pixel AP loss <= 0.01.

Screening with one seed may only discard candidates.

## Confirmatory tests on T_var (Holm over two)

* C1: SR@5 of the selected method minus the matched baseline > 0.
* C2: |realised macro FPR - 5 %| is smaller with the proposed threshold source than with the
  20 held-out calibration categories.

No guarantee on the false alarm rate of a new product is claimed: categories are not an i.i.d.
sample, and a certificate would need at least 59 of them at 5 % (arXiv 2610.00236).

## Changes

2026-12-26, before any T_var, R_test, VisA or BTAD score of the final models exists; motivated by development
results D6-D15 only:

* Primary model: U-SSN with ViT-B features; the ViT-S version is reported next to it.
* C1 is tested on it: SR@5 of the K = 4 blind-head ensemble minus the single head with the original
  objective, trained on the same batches, on the 48 T_var products; two-sided category bootstrap.
* C2 now compares with the threshold that current practice would use, normals of products the head was
  trained on, instead of the 20 held-out products: |realised macro FPR - 5 %| with the blind threshold is
  smaller than with the seen-product threshold. In development the 20-product threshold was nearly as
  accurate on average as the blind one but twice as variable; it is reported as a third row.
* Secondary, descriptive: n-image adaptation (n = 1, 2, 5, 10, 20) with shots from the official training
  normals, the same calibration applied to AnomalyVFM and AnomalyCLIP, and all of this on R_test, VisA, BTAD
  and MVTec AD.
* All methods are scored on the full official test lists of T_var; on R_test 200 normal and 200 anomalous
  images per category (seeded).

## Post-hoc (2026-12-29, after the final scores were seen; tag `final-scores-v1`)

Nothing below changes the method, the registered tests or their results. All of it is labelled post hoc
in the paper.

* **Flaw found in C2.** The seen-product threshold was computed on images the heads were trained on, so
  its error mixes product familiarity with image memorisation. On development data (16k-image runs) the
  realised FPR is 22-24 % with trained images and 18-19 % with unseen specimens of the same products, so
  memorisation is a small part there. FINAL-BH repeats the ViT-B study without 20 % of the normal
  specimens (all five views together) and sets every threshold on those specimens.
* **Original backbone.** The baseline of C1 is SuperSimpleNet's head and losses on the *same DINOv3
  features*. FINAL-W adds a row with its own WideResNet-50 features under the same training.
* **Threshold bias.** t0 comes from single heads while the mean of K heads is deployed. On T_var one
  head gives 2.2-2.8 % and the mean 1.0-1.6 % (ViT-B): averaging explains part of the undershoot. The
  frozen rule is kept and this is reported as a limitation.
* **AnomalyCLIP on MVTec AD** uses other weights than on the other sets; its thresholds there were wrongly
  taken from source scores of the first weights. They are recomputed with matching weights.
* **Control for blindness (FINAL-BC, planned 2026-12-29 after an internal review, before its results).** Same K = 4
  heads, losses, seeds and images per head as U-SSN-B, but each head skips a random quarter of the *specimens* of
  every product, as in ordinary cross-validation. Out-of-fold scores then come from new specimens of known products.
  It separates two effects: (a) ensembling, by SR@5 and AUROC on T_var against FINAL-B; (b) blindness to the
  product, by the realised FPR of the out-of-fold threshold. If (a) is close to zero, the paper says that blind heads
  do not improve ranking beyond an ensemble. The result is reported either way.
* **Correction: exposure of T_var.** The 48 T_var products belong to the 120 training products of the development
  split. The development models were trained on them and their source-side scores (seen and blind) were looked at
  in the motivation analysis (D6). They were never evaluation products for a decision, and the final models were
  neither trained nor calibrated on them. The paper states this, and the motivation numbers and figure are
  recomputed on the 72 development products outside T_var.
* **Competitor with matched training data (planned 2026-12-29, before its results).** AnomalyCLIP and our models are
  trained on the same 16,000 images of the 92 source products (`manifests.matched_subset`: 173-174 images per product,
  whole specimens, all defects with masks) and scored on T_var. AnomalyCLIP uses its official model, losses,
  optimiser, batch size, 518-pixel inputs and 15 epochs; ours the frozen recipe (4 epochs). Three seeds each, last
  checkpoint, no selection on any score. Report: AUROC, SR@5, per-product recall and pixel AP, U-SSN-B against
  AnomalyCLIP with product bootstrap, and the realised FPR of the thresholds from the 20 calibration products and, if
  the GPU budget allows, from the source products. The result is reported whichever method is better.
  *Change (2026-12-30, before any AnomalyCLIP checkpoint of this study was scored).* Reading the stored features from
  the network disk takes about 1.2 s per batch, so 15 epochs do not fit the GPU budget; a first run was stopped after
  1.8 epochs. AnomalyCLIP is trained for 5 epochs, 10,000 updates, against 4,054 in the official schedule (15 epochs on the
  2,162 test images of VisA). The three seeds differ in their initial prompts and share the batches. T_var is scored
  on up to 150 normal and 150 defective images per product, evenly spaced; our models are compared on the same images.
