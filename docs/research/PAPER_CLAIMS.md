# Claims of the paper and their evidence

Names: U-SSN is the single head on DINOv3 (`abs-*`); `ussn-*` in the files is U-SSN with calibration losses and product-blind
heads. Files are in `results/final/`; `\N{file.key}` in the LaTeX source points to the same key.

| Claim | Evidence | Status |
|---|---|---|
| DINOv3 features raise SR@5 of the same head on unseen products | `posthoc: abs-B_vs_W` +13.8 [4.3, 21.4]; `dev`: 23.6 -> 33.9 | supported; T_var row is post hoc |
| Losses and blind heads together beat U-SSN-B (C1) | `tvar: tests.C1` +3.1 [0.9, 7.5], 3/3 seeds | registered, passed |
| With the same training images our detector beats AnomalyCLIP on unseen products of this set-up | `posthoc: match-abs_vs_clip` SR@5 +25.4 [19.7, 31.6], AUROC +10.9 [8.6, 13.3] | supported; one competitor, post hoc, planned before its results |
| More source products make scores comparable | `factors_products: n120_vs_n15.sd_normal` -7.6 points [-9.1, -6.0]; SR@5 +2.9 [-1.0, 9.0] | spread supported (earlier pipeline); recall not claimed |
| More images improve ranking, not shared-threshold recall | `factors_paired: images_113k_vs_16k` AUROC +2.3 [1.1, 3.5], SR@5 -1.3 [-7.1, 3.9] | supported, post hoc; updates differ too |
| U-SSN-B ranks above AnomalyVFM on the known set-up, below on new ones | `factors_paired`: +4.4 on 37 of 48 products; -6.2 Real-IAD, -7.3 VisA | supported; training data differ |
| Threshold failure grows with how closely the model fits its products | `posthoc: match-ussn.seen` 15.4 %, `match-clip.seen` 5.8 %, `tvar: ussn-B.seen` 48.4 % | observation, not a test |
| Holding out products, not images, makes the source threshold carry over | `posthoc: control-B, control_gap`: 39.3 against 1.4 % FPR at a 5 % target, 30.7 points [22.2, 40.0], same heads, losses and cost | supported; post hoc, planned before its result |
| Blind heads improve ranking | `tvar: tests.SR_vs_cal` +1.1 [-0.4, 3.3]; `posthoc: ussn-B_vs_control` SR@5 -0.4 [-1.5, 1.3], AUROC +0.4 [0.1, 0.7] | **not** claimed; an ensemble does the same |
| Seen-product thresholds fail on new products (C2) | `tvar: tests.C2`; `posthoc: ussn-BH-held` (images not trained on) | registered, passed; flaw found and checked |
| Blind threshold stays under its target on average | `tvar: ussn-B.blind.fpr` 1.4; four other sets at n = 5 all below 5 | supported; too strict, no guarantee |
| 20 held-out products are closer to 5 % on average | `tvar: ussn-B.cal.fpr` 5.7 against 1.4 | reported against us |
| One normal image raises recall | `tvar: ussn-B.n0/n1` 34.8 -> 47.8 at 2.9 % FPR | supported |
| Shrinkage or blind scores are needed for the few-image rule | `tvar: ussn-B.noshrink*, cal*, target5` | **not** claimed; alternatives are as good |
| The source rule helps on other set-ups | `visa rtest btad mvtec: n5` against `target5` | **not** claimed; target images alone find more |
| The rule transfers to a released detector | `tvar: vfm.n0/n5` worst product 74 -> 17 | supported |
| AnomalyVFM ranks better on other set-ups | `rtest visa btad mvtec: *.auroc` | reported against us |
| Offsets are partly a property of the product | r about 0.8 (40 products), 0.5 (120 products) with AnomalyVFM | supported, "partly" only |

**Never claim:** first use of DINOv3 or of cross-fitting, first report of threshold failure, a guarantee on false
alarms, state of the art outside Real-IAD Variety, or a matched win over AnomalyVFM (it was not trained on Variety).

**Numbers typed by hand in the text:** 37 of 48 products (`factors_paired`), 113,000 images and 80 % defects (source list), 93.2 % on MVTec AD (`earlier_mvtec_transfer.txt`), 90.4 % (`mvtec: ussn-S.auroc`), head and total parameters (`cost.json`), t0 = 0.92 (`tools/qualitative.py`), the
failure paragraph (`per_product.csv`), r of about 0.8 and 0.5 (`dev: motivation.r_dev, r_source`), tau of about 0.1 and 0.4
(ProductPrior on seen and blind scores of FINAL-B), 59 categories (CRESS), and dataset counts (`splits/final_v2.json`).
