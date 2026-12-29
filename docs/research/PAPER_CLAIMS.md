# Claims of the paper and their evidence

Files are in `results/final/`; `\N{file.key}` in the LaTeX source points to the same key.

| Claim | Evidence | Status |
|---|---|---|
| DINOv3 features raise SR@5 of the same head on unseen products | `posthoc: abs-B_vs_W` +13.8 [4.3, 21.4]; `dev`: 23.6 -> 33.9 | supported; T_var row is post hoc |
| U-SSN-B beats the same head with the original loss (C1) | `tvar: tests.C1` +3.1 [0.9, 7.5], 3/3 seeds | registered, passed |
| Gain of blind heads over one calibrated head | `tvar: tests.SR_vs_cal` +1.1 [-0.4, 3.3] | **not** claimed as a gain |
| Seen-product thresholds fail on new products (C2) | `tvar: tests.C2`; `posthoc: ussn-BH-held` (images not trained on) | registered, passed; flaw found and checked |
| Blind threshold stays under its target on average | `tvar: ussn-B.blind.fpr` 1.4; four other sets at n = 5 all below 5 | supported; too strict, no guarantee |
| 20 held-out products are closer to 5 % on average | `tvar: ussn-B.cal.fpr` 5.7 against 1.4 | reported against us |
| One normal image raises recall | `tvar: ussn-B.n0/n1` 34.8 -> 47.9 at 3.0 % FPR | supported |
| The rule transfers to a released detector | `tvar: vfm.n0/n5` worst product 74 -> 17 | supported |
| AnomalyVFM ranks better on other set-ups | `rtest visa btad mvtec: *.auroc` | reported against us |
| Offsets are partly a property of the product | r about 0.8 (40 products), 0.5 (120 products) with AnomalyVFM | supported, "partly" only |

**Never claim:** first use of DINOv3 or of cross-fitting, first report of threshold failure, a guarantee on false
alarms, state of the art outside Real-IAD Variety, or a matched win over AnomalyVFM (it was not trained on Variety).
