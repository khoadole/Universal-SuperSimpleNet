# Final Protocol Review and Correction — SuperSimpleNet + DINOv3

**Date:** 2026-11-13 · **Reviews:** `SSN_DINOv3_EXPERIMENT_PROTOCOL_2026-11-13.md` (same folder) · **Repo:** the original research repository, read-only. Nothing was modified, trained, downloaded or evaluated.

**This document supersedes** these parts of the protocol document: Section A (decision memo, gates G1–G4), Sections 3.1–3.4 (split and test tiers), 4.2 (fairness verdicts), all of Section 5 (experiment matrix, tiers, GPU ledger), the fixed thresholds and Holm rule of Section 6, Section 8, and deliverables B–F. Still valid there: Sections 1–2 (audit validation, direction table), 3.5–3.6 (leakage checks, reproducibility), 4.1 and 4.3 (baseline availability and controls), and the replicate/bootstrap procedure of Section 6.

**Labels.** [V] verified in this session against a file, log or primary source. [H] hypothesis. [R] recommendation. "As reported" = a number published by another group, not re-run here.

---

## 1. Critical flaws in the existing experimental plan

| # | Flaw | Evidence | Correction |
|---|---|---|---|
| 1 | **The hypothesis was broader than the development evidence allows.** It claimed transfer to "products from other datasets and imaging set-ups". Existing logs already contradict that. | Real-IAD-trained model on unseen Variety products: 0.665 image AUROC (`audit/crossdomain_variety_val20.log`, E7 block) against 0.789 as reported by AnomalyVFM-RADIO on the same 20 categories. MVTec AD 2 public 0.615 (`logs/ad2_acceptance_seed7.log:47`). MVTec AD ≈ 0.91 against 0.964 / 0.935 as reported for AnomalyVFM / AdaptCLIP | Restrict the claim to **unseen products on a known imaging set-up**, and state the cross-set-up drop as a predicted limitation (Section 2) |
| 2 | **G1 treated a win over a training-free baseline as hypothesis evidence.** A supervised model beating an unsupervised one proves little. | Protocol Section A | Demote to a sanity floor. Evidence is asymmetric: losing to a less-supervised method is decisive, winning is only necessary |
| 3 | **E1b could not attribute anything.** MVTec-source vs full-source changes category count, image count, imaging domain and defect diversity at once. | Protocol Section 5, E1b | Replace by a source ladder inside one dataset family that moves one factor at a time (Section 3.2). Keep the MVTec-source run only as the data-access anchor for the CLIP baselines |
| 4 | **Step-matching by `epochs` silently changes the learning rate.** Milestones are `int(0.8·epochs)`, `int(0.9·epochs)`; a 1-epoch run trains entirely at 0.16× LR, a 2-epoch run spends half its steps there. | `model/supersimplenet.py:239-243`; schedule computed on CPU: epochs 1 → [3.2e-5]; 2 → [2e-4, 3.2e-5]; 4 → [2e-4 ×3, 3.2e-5]; 8 → [2e-4 ×6, 8e-5, 3.2e-5] [V] | Every comparison keeps `epochs: 4` and equalises steps by manifest length (repeat or subsample the list). `epochs` may differ between arms only when `gamma: 1.0` makes the learning rate constant, as in the pilot |
| 5 | **The Small tier was not comparable to Full.** 22 % of the data at 4 epochs is 22 % of the optimisation steps. | Protocol Section 5 | Ablation arms are only compared with arms of identical step count and schedule. Conclusions carry to Full only for the arms re-run at Full |
| 6 | **T-var was described too favourably.** Its 24 categories were never evaluation targets, but they were training data throughout recipe development, share the rig with the sources, and 14 of 24 have sibling categories in the source set. | Split rule in the protocol; all prior configs use `split_160_all.json` | Label it "first-time evaluation targets, previously used as training data". It tests the known-set-up claim; it is not pristine |
| 7 | **MVTec AD 2 private sets were called untouched.** The images are unseen, but the same eight products' public split was evaluated and used in gate design. | `audit/X3_gate_findings_20260901.md:20,27` | "Unseen images of previously exposed products". Not part of any hypothesis test |
| 8 | **No independent labelled target exists on disk.** VisA is a broken link; MPDD and BTAD are absent. The plan's external tier depended on unapproved downloads without saying what happens otherwise. | `ls -la datasets/` | Section 4.4 states exactly what is required and what can be claimed without it |
| 9 | **Fixed thresholds (0.02, 0.03, 3 pp) were arbitrary**, and Holm correction was applied across four gates of which one (efficiency) is not a statistical test. | Protocol Sections A and 6 | Thresholds derived from pilot replicate variability plus a stated practical floor (Section 5) |
| 10 | **Efficiency was listed as a contribution.** Comparing ViT-S at 512 px with ViT-L at 518–768 px is a design difference, not a finding; an accuracy-matched comparison does not exist. | — | Report cost as a property in the main table. No gate, no claim of contribution |
| 11 | **The contrast readout was kept as a contribution on weak evidence.** On the only clean split it does not raise image AUROC (0.8357 vs 0.8434), and its motivation (a global threshold) matters only if no per-product calibration is done. | `logs/final_TEST_cal2.log:34`, `logs/variety_e7_TEST.log:34`; the two configs differ also in augmentation (config diff [V]) | Conditional secondary result with its own falsification test; dropped if the pilot shows nothing |
| 12 | **The selection score mixed V-cat with MVTec AD.** It keeps steering the recipe toward MVTec-like transfer, which the corrected claim no longer targets. | Protocol 3.3 | Selection uses known-set-up validation only (V-cat and R-dev). MVTec, LOCO and AD2 public are monitored, not optimised |
| 13 | **Real-IAD had no reserved final-test categories**, so any pilot scoring a Variety model on Real-IAD would have consumed the planned rig test. | Protocol 3.4 (T-riad = all 30) | Split Real-IAD into R-dev (15) and R-test (15) now (Section 4.1) |
| 14 | **The primary test was under-powered and its statistic unspecified.** On the 19 category pairs already available, the mean difference is +0.039 with SD 0.109: the bootstrap interval is −0.011 to +0.085 (includes 0), a Wilcoxon signed-rank test gives p ≈ 0.08, a sign test p ≈ 0.02. With 39 test categories a true +0.03 effect would be detected only about half the time | Computed from `logs/variety_e7_TEST.log:10-36` and AnomalyVFM's per-category CSV [V] | Double T-var to 48 categories, fix the statistic in advance, and add a non-inferiority reading for the inconclusive case (Sections 4.1, 5.2) |
| 15 | **Pooled-category AUROC was undefined** with respect to category size and prevalence. | Protocol E3×E4 | Define it on a fixed, category-balanced sample: the same number of normal and anomalous images per category |

**Checked and found sound:** calibration normals. In both datasets no normal-specimen id is shared between the official train and test splits (Real-IAD: 0 of 7,293 train-normal specimens; Variety: 0 of 3,991) [V]. The id collisions noted earlier are between class folders, not between train and test normals. Grouping the source split by (category, specimen id) remains the safe rule.

---

## 2. Corrected research hypothesis

**The decisive like-for-like check (development evidence, single run).** The existing clean checkpoint `variety_e7_val` (trained on 120 Variety categories, never on the old TEST-20) was compared per category with AnomalyVFM's released per-category results on the same categories [V: `logs/variety_e7_TEST.log:10-36`; AnomalyVFM `results/radio|dinov3/industrial/real_iad_variety/result.csv`, read from the raw files].

| Unseen Variety categories (known set-up) | Ours, ViT-S, supervised on 120 products | AnomalyVFM-RADIO (ViT-L, synthetic-only) | AnomalyVFM-DINOv3 (ViT-L) |
|---|---|---|---|
| Old TEST-20, 19 categories present in both | **0.837** | 0.797 | 0.784 |
| Categories won / lost by ours | — | 15 / 4 | — |
| Paired difference, 19 categories | — | mean +0.039, 95 % bootstrap interval −0.011 to +0.085 | — |
| Old val-20, 20 categories | **0.812** (`logs/p1_e7_variety.log:169`) | 0.789 | 0.757 |

| Unseen Variety categories (unknown set-up for our model) | Ours, trained on Real-IAD only | AnomalyVFM-RADIO |
|---|---|---|
| Old val-20 | **0.665** | 0.789 |

Caveats: our numbers pool official train and test images and cap val-20 at 600 images per category; theirs use the official test list; resolutions differ; ours is one run. The group means for AnomalyVFM are arithmetic on the per-category rows. This is enough to choose a direction, not enough to claim a result.

**Reading.** On a known imaging set-up the point estimate favours in-domain supervision by 2–4 points with a backbone about 15 times smaller, but the difference is **not statistically established**: category-to-category variation is large (one category, `access_card`, is 0.26 lower) and the interval includes zero. What the data do support is that the small supervised model is not clearly worse there. On an unknown set-up it loses by about 12 points. The direction of the comparison changes with the imaging set-up, so that is what the paper has to be about.

**Corrected hypotheses.**

> **H1 (primary).** For products never seen in training but imaged on a set-up represented in the training data, a < 2 M-parameter discriminative head on a frozen DINOv3 ViT-S, trained with pixel supervision on many products of that set-up, ranks anomalies better than zero-shot foundation-model detectors.
>
> **H2 (mechanism).** At a fixed number of training images and optimisation steps, performance on unseen products of a known set-up increases with the number of source product categories.
>
> **H3 (stated limitation, predicted in advance).** For products imaged on a set-up absent from training, the same model does not beat zero-shot detectors; adding a second set-up to the sources does not close the gap on a third.
>
> **H4 (secondary, conditional).** A within-image contrast readout with calibration losses reduces the variation of normal-image scores across unseen products without lowering per-product ranking performance.

| | H1 | H2 | H3 | H4 |
|---|---|---|---|---|
| New? | The measurement is new at this scale; the idea that in-domain supervision helps is not | A controlled category-count curve for a supervised discriminative detector was not found in the literature | Reporting it honestly is unusual; the phenomenon (domain shift) is well known | Simple; closest work is CADA and HierCore on reconstruction/memory models |
| Established already | Auxiliary real masks help zero-shot AD (AnomalyCLIP family) | Real-IAD Variety shows unsupervised multi-class methods *degrade* with category count — a different setting | AdaCLIP and AA-CLIP note target/auxiliary mismatch | Per-class score distributions differ (CADA) |
| Current evidence | Table above: favourable point estimate, inconclusive interval (single run, development) | Against: the 25-product model beat all 190-category models on MVTec. For: none controlled | 0.665, AD2 0.615, LOCO ≈ 0.5–0.6 | Mixed; no AUROC gain on the clean split |
| Falsified by | Zero-shot baseline ≥ ours on unseen known-set-up products | Flat or negative slope from 15 to 146 categories | Our cross-set-up result ≥ zero-shot (a welcome falsification) | No reduction in normal-score spread, or a ranking loss |
| Minimum validation | Our replicates vs AnomalyVFM run by us on the same test images | 3-point ladder × 3 replicates | Variety-only model on reserved Real-IAD categories | Abs vs contrast arms × 3 replicates |
| Enough for a paper alone? | With H2 and H3: yes, at ICIP level | Supporting | Supporting, and it strengthens credibility | No |

**Do the three original contributions cohere?** No. "Many-product generalisation", "contrast readout" and "efficiency" are three separate stories. The coherent paper is one question — *when does supervised many-product training beat zero-shot anomaly detection for new products?* — answered by H1 (it does on a known set-up), H2 (why: product diversity), H3 (where it stops). The readout is one row of an ablation table if H4 holds. Efficiency is two columns of the main table.

---

## 3. Fair baseline comparison matrix

### 3.1 Baselines

Classes: **1** directly comparable · **2** different training-data access · **3** different supervision · **4** reference-based · **5** context only.

| Baseline | Supervision | Source data (images) | Real anomaly masks | Target images needed | Weights released | Official code | Class | Fair use |
|---|---|---|---|---|---|---|---|---|
| **Ours, full source** | Pixel masks | Source-Variety (92) + R-dev (≈ 170 k after the 90 % specimen split) | Yes | None for ranking | — | — | — | Proposed method |
| **Ours, source ladder arms** (Section 3.2) | Pixel masks | Controlled subsets | Yes | None | — | — | **1** | The only fully controlled comparisons |
| **Original SSN recipe on our source** (WRN50, original readout, Perlin) | Pixel masks | Same as ours | Yes | None | Retrain; official weights are per-category and unusable here | Yes (MIT), no cross-dataset script | **1** | Shows what backbone and head changes add |
| **Our head on DINOv2 ViT-S/14** | Pixel masks | Same | Yes | None | Retrain | — | **1** | Backbone control |
| **Ours, MVTec-source** | Pixel masks | MVTec AD test: 1,725 images (467 normal + 1,258 anomalous, counted on disk [V]) | Yes | None | Retrain (minutes) | — | **1** vs AnomalyCLIP/AdaptCLIP | Same data access as the CLIP family; isolates the model |
| **AnomalyCLIP** | Pixel masks | MVTec AD test (1,725) for non-MVTec targets | Yes | None | Yes, in repo | Yes, MIT | **2** vs ours-full; **1** vs ours-MVTec-source | Main external reference with a clean interface |
| **AdaptCLIP-Zero** | Pixel masks | MVTec AD test (1,725) | Yes | None | Yes, Hugging Face | Yes, GPL-2.0 | **2** / **1** as above | Second CLIP reference |
| **AdaCLIP** | Pixel masks | MVTec AD test + one medical polyp set (which one is inconsistent in its README) | Yes | Class name | Yes, Google Drive | Yes, MIT | **2**, plus a text-input qualification | Optional |
| **AA-CLIP** | Pixel masks | VisA or MVTec test (≈ 2.2 k / 1.7 k) | Yes | Class name | **No** (requests unanswered) | Yes, Apache-2.0 | **5** unless retrained | Cite only |
| **AnomalyVFM** (RADIO / DINOv2 / DINOv3, ViT-L) | Synthetic masks | ≈ 10 k generated images, no real industrial data | **No** | None | Yes (HF / Drive); released settings differ from the paper per its README | Yes; no code licence file | **3** (less supervision than ours) | The baseline H1 must beat. A loss to it falsifies H1 |
| **WinCLIP** (anomalib) | None | None | No | Class name | n/a | No official code found; anomalib implementation installed | **3** | Sanity floor only |
| **ResAD / ResAD++** | Pixel masks | Auxiliary benchmark incl. anomalies (per its paper; image count not verified) | Yes | 2–8 normal references | **No** (author declined) | Yes, MIT (ResAD++ version) | **4**; needs retraining | Optional; compare only with our K-normal results at equal K |
| **AdaptCLIP few-shot** | Pixel masks | MVTec AD test | Yes | 1–4 normal references | Yes | Yes | **4** | Reference-based row if one is wanted |
| **UniAD, Dinomaly, CRAS** | Normal images of the target categories | Target training set | No | Full target normal set | Yes | Yes | **5** | Not compared; different setting |

**Rules that follow.**

- At full source **no external model is directly comparable.** Say so in the table caption. The directly comparable evidence is internal (ladder, backbone, head) plus the MVTec-source row against the CLIP family.
- Against AnomalyVFM the comparison is "real in-domain supervision vs synthetic supervision". Winning supports H1; it does not show our architecture is better.
- On MVTec AD (development only) use VisA-trained baseline weights; on everything else use MVTec-trained weights. Never score a baseline on its own training source.
- Whether any external model fits a 16 GB GPU is unconfirmed; each must first reproduce one published number.

### 3.2 Controlled comparisons (all internal, identical recipe, `epochs: 4`, equal manifest length within a comparison)

| Factor isolated | Arms | Held fixed |
|---|---|---|
| **Number of source categories** | 15, 45, 92 Variety categories (nested random subsets, a different subset per replicate) | Unique images (≈ 16 k, set by the 15-category arm), steps, rig, backbone, head |
| **Number of training images** | 16 k vs 64 k vs all, at 92 categories | Categories, rig; steps equalised by list repetition for the pair 16 k vs 64 k, and reported separately for "all" |
| **Imaging set-up diversity** | Variety-only vs Variety + R-dev, at equal categories and images | Category count, images, steps |
| **Backbone** | WRN50, DINOv2 ViT-S/14, DINOv3 ViT-S/16 with our head | Feature grid 32×32, adaptor width 384, readout, losses, data, steps |
| **Detection head / readout** | Original SSN readout and losses vs ours, on DINOv3 | Backbone, data, steps, augmentation |
| **Data access vs model** | Ours-MVTec-source vs AnomalyCLIP and AdaptCLIP-Zero | Source data; training length of ours chosen on V-cat from a fixed grid |

---

## 4. Final dataset and evaluation protocol

### 4.1 Category roles

| Set | Categories | Role | Exposure history (stated in the paper) |
|---|---|---|---|
| **Source-Variety** | 92: the 116 listed in protocol Section 3.1 minus the 24 moved to T-var below | Training | — |
| **R-dev** | 15 Real-IAD: audiojack, button_battery, eraser, fire_hood, pcb, phone_battery, porcelain_doll, rolled_strip_base, tape, terminalblock, toy, usb, vcpill, wooden_beads, woodstick | Training for the two-set-up model; **cross-set-up validation** for Variety-only models | Includes the 5 products held out in early experiments |
| **V-cat** | 20 Variety (old TEST-20) | Known-set-up validation | Evaluated four times as a test set |
| **T-var** | **48** Variety: the 24 listed in protocol Section 3.1 plus the next 24 of the same seeded shuffle — VR_joystick, battery_socket_connector, brooch_clasp_accessory, button_battery_holder, ceramic_wave_filter, charging_port, chip_inductor, circuit_breaker, effect_transistor, flow_control_valve, insect_metal_parts, lego_reel, mobile_charging_connector, model_steering_module, motor_bracket, pulse_transformer, red_terminal, retaining_ring, round_twist_switch, side_press_switch, side_release_buckle, silicon_cell_sensor, smd_receiver_module, wireless_receiver_module | Final test, known set-up. Enlarged because category variance, not replicate variance, limits the power of H1 | Never an evaluation target; was training data in all earlier runs |
| **R-test** | 15 Real-IAD: bottle_cap, end_cap, mint, mounts, plastic_nut, plastic_plug, regulator, sim_card_set, switch, toothbrush, toy_brick, transistor1, u_block, usb_adaptor, zipper | Final test: known set-up for the two-set-up model, unknown set-up for the Variety-only model | Each of these was held out once in the early leave-5-out runs of an older ConvNeXt-T model (`logs/l5o_e13.log:10,52,94,137`; `logs/chain.log:68,144`), and all were training data in every 190-category run. Not pristine; no recipe decision was taken per category |
| **MVTec AD, MVTec LOCO, AD2 public** | 15 / 5 / 8 | **Development benchmarks** (monitoring and failure analysis) | Used repeatedly for selection |
| **VisA, MPDD, BTAD** | 12 / 6 / 3 | Independent final test, unknown set-up | Never used. **Not on disk** |
| **AD2 private** | 8 | Optional supplementary | Unseen images of exposed products; server returns AU-PRO and F1 only |

R-dev / R-test rule: the 5 old holdouts go to R-dev; the other 25 are sorted, shuffled with `random.Random(20261113)`, first 15 → R-test. R-test images are the `test` entries of `datasets/realiad/realiad_jsons` (all five views), capped by a fixed list of 600 per category. AnomalyVFM's published Real-IAD numbers use the single-view json set, so they cannot be reused for R-test; the model has to be run.

### 4.2 Training, validation, selection

| Item | Rule |
|---|---|
| Models | **M-VR** (main): Source-Variety + R-dev. **M-V** (set-up ablation): Source-Variety only |
| Image pool | Official train and test entries of the source categories, pooled; split 90/10 by (category, specimen id) into S-train / S-val; the unmasked anomalous images (3,235 across Variety [V]) removed. Stated in the paper as a departure from the source benchmarks' unsupervised protocol |
| Schedule | `epochs: 4`, current optimiser. Last checkpoint; no per-run selection |
| Recipe decisions | Mean image AUROC over V-cat (known set-up) for M-VR; V-cat and R-dev for M-V. Decision rule of Section 5.1 |
| Development monitoring | MVTec AD, LOCO, AD2 public are scored and shown in a "development benchmarks" table. They do not enter the selection score |
| Freeze | Recipe, split files, metric script and hypotheses are tagged in version control before any final-test image is scored |

### 4.3 Final evaluation

| Hypothesis | Model | Test data | Compared with |
|---|---|---|---|
| H1 | M-VR, 5 replicates | T-var + R-test official test split (63 unseen categories; Real-IAD test capped at a fixed list of 600 images per category for all methods) | AnomalyVFM-RADIO and AnomalyCLIP, run by us on the same images |
| H2 | Ladder arms, 3 replicates | T-var | Each other |
| H3 | M-V, 3 replicates | R-test; and VisA / MPDD / BTAD if obtained (both models) | Same baselines |
| H4 | Readout arms, 3 replicates | T-var + R-test | Each other |

Calibration: thresholds only from S-val normals (global) or from K ∈ {5, 10, 20, 30, 60} official train-normal images of the target category, 20 random draws. The conformal bound 1/(K+1) limits what can be claimed at small K. Rank metrics are labelled zero-reference; thresholded metrics K-normal-shot.

### 4.4 What can and cannot be reported from existing results

| Existing result | Status |
|---|---|
| Original SSN per-category MVTec reproduction (0.9754) | Reportable as a reproduction of a standard protocol |
| Variety 120 → val-20 / TEST-20 (0.80–0.84) | Reportable as development evidence only. TEST-20 was evaluated four times |
| Real-IAD-25 → 5 held-out products; leave-5-out folds | Development evidence |
| All MVTec AD, LOCO, AD2 public zero-reference numbers | Development evidence, labelled as used for model selection. Never in a final-test table |
| x60–x70 numbers taken at an MVTec-peak epoch | Not reportable |
| "Val" numbers of every 190-category run | Not reportable: they are training-set performance |
| Operating-point tables (recall at FPR) | Not reportable as is: MVTec, first-30 calibration images, two variance estimators |
| The x12 "noise sweep" | Reportable only as three replicates of one configuration |

**Independence statement.** With what is on disk, the strongest available final evidence is T-var and R-test (63 categories): clean as evaluation targets, not pristine as data. A fully independent benchmark requires (a) your approval to download VisA (≈ 1.9 GB), MPDD and BTAD (≈ 1.2 GB) to the NAS, and optionally (b) an account on the MVTec AD 2 evaluation server. Without (a), H1 and H2 can still be tested; H3 rests on R-test alone and the paper must say that no third-party dataset was evaluated.

Duplicate check before the freeze: perceptual-hash comparison between the source manifests and every target, in addition to the exact-hash check already specified. Real-IAD and Variety come from the same group and no category name is shared [V], but shared physical parts cannot be excluded from names alone.

---

## 5. Revised decision criteria

### 5.1 Development-stage decisions (pilot and recipe choices; development and validation data only)

Let SD_rep be the replicate standard deviation of the macro image AUROC measured in the pilot at the relevant scale.

- **Minimum detectable effect.** With 3 replicates per arm, a two-sided 5 % test at 80 % power detects about 3 × SD_rep. Differences below that are recorded as "not resolved at n = 3", never as "no effect" and never as an improvement.
- **Adoption rule for any recipe change:** all three paired replicate differences have the same sign, **and** the mean difference ≥ 3 × SD_rep, **and** it removes at least 10 % of the ranking error (1 − AUROC). The last term is the practical floor: at AUROC 0.84 it equals 0.016.
- If SD_rep itself exceeds one third of the effect being sought, add replicates before deciding anything.

### 5.2 Final-test hypothesis evaluation (pre-registered; outcomes decide which sentences are written, never the method)

Statistic, fixed now: per-category difference of replicate means in image AUROC. **Primary test:** two-sided Wilcoxon signed-rank over categories (robust to single-category outliers). **Effect size:** mean difference with a hierarchical bootstrap 95 % interval over replicates and categories. AUPRO and pixel AP are reported alongside.

Power, from the observed SD of category differences (0.11): with 63 test categories the standard error of the mean difference is about 0.014, so a true +0.04 is detected with roughly 80 % probability and a true +0.03 with roughly 55–60 %. An inconclusive outcome is therefore plausible and has its own pre-written reading (H1b).

| Gate | Replaces | Supported if | Falsified if | Consequence of falsification |
|---|---|---|---|---|
| **S0** sanity floor | old G1 | Ours ≥ WinCLIP on T-var + R-test | Otherwise | Stop: something is broken. Passing S0 is not evidence for any hypothesis |
| **H1** superiority | old G1/G2 | M-VR vs AnomalyVFM-RADIO on T-var + R-test: Wilcoxon p < 0.05 with a positive mean difference; same sign against AnomalyCLIP | Mean difference negative with the interval excluding 0 | The primary claim is dropped. The paper becomes a controlled negative study, workshop level |
| **H1b** non-inferiority (read only if H1 is inconclusive) | new | Lower bound of the 95 % interval above −0.02 | Lower bound below −0.02 | Supported wording: "matches a ViT-L zero-shot detector on unseen products of a known set-up with a ViT-S backbone and < 2 M trained parameters". The −0.02 margin is a judgement (about one eighth of the remaining ranking error at AUROC 0.84) and is fixed here, before any final-test scoring |
| **H2** | old G2 | 92-category arm − 15-category arm > 0 with the interval excluding 0 and ≥ 10 % error reduction; 45-category arm in between | Flat or negative | "Many-product" leaves the title; H1 can still stand as "in-domain supervised vs zero-shot" |
| **H3** | new | Reported whatever the sign. Prediction written before testing: M-V on R-test and both models on VisA/MPDD/BTAD do not exceed AnomalyVFM | Ours exceeds zero-shot across set-ups | The limitation becomes a stronger positive claim; requires the independent datasets to be believed |
| **H4** | old G3 | Category-balanced pooled AUROC and across-category SD of normal scores both improve (interval excludes 0), per-category AUROC not lower by more than 3 × SD_rep | No improvement, or a ranking loss | Readout reported as a neutral design choice |
| Efficiency | old G4 | — | — | Not a gate. Parameters, FLOPs, latency and memory are reported for every row |

Multiplicity: H1 and H2 are the two confirmatory tests (Holm over two). H1b, H3 and H4 are secondary and labelled so.

Fallback if AnomalyVFM cannot be run on the 16 GB GPU: its published per-category results on the official Variety test list can stand in for T-var (stated as "as reported"); R-test would then have only the CLIP baseline.

---

## 6. Minimum pilot

All pilot work uses existing code and configuration keys, development and validation data only, and never scores a T-var or R-test category. Every new config needs a unique `setup_name` (a reused name overwrites checkpoints). Pilot training uses the existing 120/20/20 split file, so both old val-20 and old TEST-20 (40 categories) are available as unseen known-set-up validation. The 120 training categories include the future T-var categories; training on them in the pilot is harmless, scoring them is forbidden.

**Base config for P-1 and P-2:** `configs/variety_e7_cal2_val.yaml` (ViT-S [6,10] at 512, contrast readout, the three calibration losses, augmentation on, `noise: false` so no Perlin, `gamma: 0.4`, `epochs: 4`, `seed: 42`). Keys changed in every pilot run: `setup_name` (unique), `seed` (0, 1, 2), `gamma: 1.0`, `epochs`, `mask_downsample: any`, and for the ladder `train_categories` (explicit list). P-2's original-readout arm additionally sets `score_mode: abs`, `img_balance: false`, `norm_var_w: 0`, `map_flat_w: 0`. Perlin stays off in the pilot; whether to stack it is a recipe question for after the go decision.

| Experiment | Hypothesis probed | Data | Runs | GPU cost (est.) | Success criterion | Failure interpretation |
|---|---|---|---|---|---|---|
| **P-0 Re-score existing clean checkpoints** (no training): `variety_e7_val`, `variety_e7_cal2_val`, `variety_e7_cal2_seed7`, `ssn_e7_vits_l610` | H1, H3 (descriptive); H4 (first look) | Old val-20 + TEST-20 (official test entries only), R-dev, MVTec AD; compared per category with AnomalyVFM's published CSV | 0 training, 4 checkpoints scored | ≈ 1.5 h | A futility check, not a proof (39 categories cannot establish +0.03). **Continue** if, on the official test list, the mean difference ours − AnomalyVFM-RADIO is positive and the lower interval bound is above −0.02. | **Stop** before any training if the mean difference is negative or the lower bound falls below −0.02: the supervised model is then not even on par on its home set-up |
| **P-1 Category ladder** | H2; replicate variance | Train: nested random subsets of the 120 training categories, {15, 60, 120}; `gamma: 1.0` with epochs {8, 2, 1} so all arms take the same number of steps at a constant learning rate. Evaluate: old val-20 + TEST-20, R-dev, MVTec AD | 3 arms × 3 replicates | ≈ 8 h (≈ 0.9 h each) | Section 5.1 adoption rule for 120 vs 15 on the 40 unseen Variety categories, with 60 in between | Flat: product diversity is not the driver; H2 is removed and the paper narrows to H1 + H3. Caveat built in: unique images vary with category count in this config-only version; the controlled version is in the full plan |
| **P-2 Readout** | H4 | Train on the 120 categories, same schedule as the 120-category arm of P-1: original readout and losses vs contrast readout and calibration losses, augmentation on in both | 3 new runs (the contrast arm is shared with P-1) | ≈ 2.7 h | Lower across-category SD of normal scores and higher category-balanced pooled AUROC, both by the Section 5.1 rule | No effect: drop H4; keep whichever readout is simpler |
| **P-3 Variance summary** | Are effects above noise? | Outputs of P-1 and P-2 | 0 | 0 | SD_rep ≤ one third of the P-1 effect | If noise dominates: 5 replicates everywhere, or stop |

**Pilot total: ≈ 12 GPU-hours.** P-0 comes first and can end the project for an hour and a half of compute. P-1 note: a single run at 1 epoch already reached 0.806 on val-20 against 0.812 at 4 epochs (`logs/p1_e7_variety.log:160,169`), so the short schedule is informative.

P-0 needs one small evaluation option (score official-test entries only); everything else is configuration.

---

## 7. Prioritized implementation roadmap (nothing is implemented; each step waits for your instruction)

| ID | Task | Files / modules | Change | Depends on | Output | GPU-h | Acceptance | Needed for paper? |
|---|---|---|---|---|---|---|---|---|
| **P0-1** | Version control, run registry | repo root; `train.py` (`main_realiad_residual`, save path at `:1381-1387`) | `git init`; write `run.json`; abort if the output directory exists | Your permission | Tagged baseline | 0 | Re-launching an existing `setup_name` fails loudly | Yes |
| **P0-2** | Official-test-only scoring and per-image dumps | `tools/eval_fewshot.py` (`score_group`, split at `:261`); `audit/scripts/eval_crossdataset.py` | Option to score only json `test` entries; always write per-image S, C, label, category; add image AP and category-balanced pooled AUROC | P0-1 | One metric script | 0 | Reproduces `variety_e7_val` TEST-20 mean 0.8434 on the pooled list and X12b MVTec 0.9086 | Yes |
| **P0-3** | Freeze protocol | new protocol file in repo | Sections 2, 4, 5 of this review; split lists | P0-1 | Protocol tag | 0 | Tag precedes every later run | Yes |
| **P1-1** | Pilot P-0 | configs only | — | P0-2 | Transfer matrix; per-category comparison with AnomalyVFM CSV | 1.5 | Section 6 | Yes |
| **P1-2** | Pilot P-1, P-2 | new yaml files (`train_categories`, `gamma`, `epochs`, `score_mode`, loss weights; unique `setup_name`) | Config only | P1-1 passed | 12 checkpoints, replicate SD | 10.7 | Section 6 | Yes |
| **P1-3** | Go / no-go review | — | Written decision against Section 5.1 | P1-2 | Decision record | 0 | Signed off by you | Yes |
| **P2-1** | Split-v2 manifests and leakage checks | new manifest script; small manifest dataset class beside `datamodules/realiad_multi.py` | Specimen-grouped S-train/S-val, V-cat, T-var, R-dev, R-test; drop unmasked anomalies; repeat/subsample lists to equal length; exact and perceptual hash checks | P1-3 go | Committed manifests | 0 | All checks of protocol Section 3.5 pass | Yes |
| **P2-2** | Main models | configs | M-VR × 5, M-V × 3 | P2-1 | 8 checkpoints | ≈ 32 | Runs registered; development table produced | Yes |
| **P2-3** | Source ladder (categories; images) | manifests + configs | 3 + 2 arms × 3 replicates at ≈ 16–64 k images | P2-1 | 15 checkpoints | ≈ 10 | Equal steps within each comparison | Categories: yes. Images: optional |
| **P2-4** | Readout / head arms at full recipe | configs | Original readout+losses vs ours on DINOv3, × 3 | P2-1 | 3 extra checkpoints | ≈ 8 | — | Yes if H4 survived the pilot |
| **P2-5** | External baselines | thin wrappers writing the shared per-image format | AnomalyVFM, AnomalyCLIP, WinCLIP; reproduce one published number each first | Approval to download backbone weights | Baseline score files | ≈ 8 | Published number reproduced within 1 point | Yes (at least AnomalyVFM and one CLIP method) |
| **P2-6** | Final-test scoring, calibration curve, statistics, cost table | `audit/scripts/ksweep_fpr0.py` (random K draws, one estimator); bootstrap script; timing script | — | P2-2…5 and the protocol tag | Tables with intervals; H1–H4 verdicts | ≈ 4 | Each number traceable to `run.json` | Yes |
| **P2-7** | Independent datasets | — | Download VisA, MPDD, BTAD to the NAS; loaders smoke-tested | Your approval | H3 on third-party data | ≈ 2 | Checksums recorded | Strongly recommended |
| **P3-1** | Backbone ablation (WRN50, DINOv2) | configs; smoke test of the DINOv2 timm path | — | P2-1 | 6 checkpoints | ≈ 12 | — | Optional for ICIP; needed for a longer paper |
| **P3-2** | MVTec-source anchor vs CLIP family | manifest + config | — | P2-5, P2-7 | Data-access-matched row | ≈ 2 | — | Optional |
| **P3-3** | Mixed supervision, LoRA, ViT-B, Setting-A pilot | new code | — | — | — | open | — | No |

---

## 8. Estimated GPU budget

| Block | GPU-h (estimates from logged run times) |
|---|---|
| Pilot (P-0, P-1, P-2) | ≈ 12 |
| Minimum paper after a go decision: main models 32, category ladder 6, readout 8, baselines 8, scoring and statistics 4 | ≈ 58 |
| **Minimum total** | **≈ 70** |
| Recommended additions: image ladder 4, independent datasets 2, backbone ablation 12, MVTec-source anchor 2 | ≈ 20 |
| Full plan | ≈ 90 |

On a shared 16 GB card at roughly 12 usable hours a day: about one day for the pilot, five more for the minimum paper.

---

## 9. Publication feasibility

| Aspect | Assessment |
|---|---|
| Is there a paper? | Possibly a solid ICIP paper, of the "controlled empirical study with a clear finding" kind — not a new-method paper |
| What carries it | The sign flip: in-domain supervised training wins on a known imaging set-up and loses on an unknown one, with the category-count mechanism and a clean protocol |
| Probability-weighted view | H1 has a favourable but statistically inconclusive point estimate (+2 to +4 points, interval including zero); the realistic outcomes are superiority or non-inferiority at a much smaller backbone. H2 is untested and there is one observation against it. H3 is likely to hold. If H1 holds and H2 fails, the paper is weaker but still coherent |
| Main reviewer objections that remain | Different supervision from every external baseline; no pristine benchmark unless the downloads are approved; modest novelty |
| ICIP 2027 | Feasible. Deadline 31 March 2027 per the official call (dates beyond the deadline were read through a summarising fetch; open the page once) |
| BMVC / CVPR | Would need the independent datasets, the backbone ablation, and something that addresses H3 rather than only reporting it |

---

## 10. Top 5 next actions

1. Decide three things: may the repo be put under version control and modified; may VisA, MPDD, BTAD and baseline backbone weights be downloaded to the NAS; do you accept the narrowed claim (known imaging set-up) as the paper's subject.
2. Authorise P0-1 to P0-3 (no GPU): version control, the official-test scoring option, the protocol tag.
3. Run pilot P-0 (≈ 1.5 GPU-h, no training). It can stop the project cheaply.
4. If P-0 passes, run P-1 and P-2 (≈ 11 GPU-h) and review the result against Section 5.1.
5. Only after a written go decision: build the split-v2 manifests and start the main replicates.

---

## Explicit answers

**A. What research contribution should we pursue?**
One question: when does supervised many-product training beat zero-shot anomaly detection on new products? The claim to test is that a small head on a frozen self-supervised ViT, trained with masks on many products of an imaging set-up, outperforms zero-shot foundation detectors on unseen products of that set-up (H1), that product diversity is the reason (H2), and that the advantage disappears on an unseen set-up (H3, stated as a limitation). The contrast readout is an ablation row; efficiency is a reported property.

**B. What experiments should we run first?**
P-0, then P-1 and P-2: re-score the existing clean checkpoints against AnomalyVFM's published per-category numbers on matched images, then a 15/60/120-category ladder and an abs-vs-contrast pair, each with three replicates. About 12 GPU-hours, development data only.

**C. What should we NOT spend time on?**
Unified multi-class (Setting A) and comparisons with UniAD, Dinomaly or CRAS; chasing MVTec AD numbers; further recipe tuning (losses, margins, layer choices) whose effects sit inside replicate noise; LoRA, larger backbones, mixed supervision; retraining AA-CLIP or ResAD; an efficiency "contribution"; anything that varies `epochs` between arms without `gamma: 1.0`.

**D. What exact conditions justify proceeding to full training?**
All of: (1) in P-0, on official-test images of the unseen Variety categories, the mean difference ours minus AnomalyVFM-RADIO is positive and the lower bound of its 95 % interval is above −0.02; (2) in P-1, the 120-category arm beats the 15-category arm in all three replicate pairs by at least 3 × the replicate SD and at least 10 % of the ranking error — or you explicitly accept a paper without the many-product claim; (3) replicate SD is at most one third of that effect; (4) version control, the protocol tag and unique run names are in place. H4 is not a condition.

**E. What is the minimum scientifically credible submission scope for ICIP 2027?**
Five replicates of the main model and three of the Variety-only model on the frozen split; H1 against AnomalyVFM and one CLIP method, run by us on the same test images of T-var and R-test (63 categories); the three-point category ladder (15 / 45 / 92) with replicates; the set-up ablation on R-test; a development-benchmarks table that openly marks MVTec, LOCO and AD2 public as used for selection; mean ± SD and bootstrap intervals throughout; a cost column; and a limitations paragraph. VisA, MPDD and BTAD should be added if the downloads are approved; without them the paper must state that no third-party dataset was evaluated.
