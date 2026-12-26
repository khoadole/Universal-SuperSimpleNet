# SuperSimpleNet + DINOv3 — Repository Audit and Publication Roadmap

**Date:** 2026-11-13 · **Audited repo:** the original research repository (read-only; nothing was created, modified or run there) · **Reference for diffs:** clean upstream clone `SuperSimpleNet` @ `98ab4d5`.

**Evidence tags used throughout**

- **[V]** Verified in source code, config, raw log or result CSV (path:line given; paths are relative to the audited repo unless prefixed). Code findings were read directly. Result numbers were extracted from logs/CSVs by a delegated read-only pass; the ones carrying the most serious claims (x12 replicas, per-epoch MVTec evaluation, candidate selection, training-set size, lost weights, split overlap) were then re-read line by line. Other log line numbers are as extracted and were not individually re-opened.
- **[I]** Reasonable inference from verified facts.
- **[M]** Missing — looked for, not found.
- **[R]** Recommendation.
- **[W]** From the web (official page or paper fetched this session); **[W-s]** = search snippet only, re-check before citing.
- **[D]** Appears only in the project's own prose docs or earlier notes, not re-traced to a raw artifact.

---

## Verdict

**What has been implemented?**
One SuperSimpleNet-style discriminative head (1.93 M trainable parameters) on a frozen DINOv3 ViT-S/16, trained **once, fully supervised, on pooled real defects with pixel masks** from 190 product categories (Real-IAD Variety 160 + Real-IAD 30, 348,480 images), then applied **without reference images to products it never saw** (MVTec AD: 0.87–0.92 image AUROC depending on recipe and seed), with a per-product calibration tool that sets the threshold from 20–60 good images.

**What is genuinely new?**
Not the backbone swap. The parts with no direct counterpart found in the literature are: (1) the *setting* — a supervised, many-product discriminative model evaluated on unseen products at Real-IAD scale; (2) the within-image **contrast readout** for the image score plus the three score-calibration losses; (3) a large body of negative/diagnostic results (data-scale vs rig diversity, mask-downsampling erasure, seed noise, operating-point analysis).

**What is missing?**
Everything that the title "Unified Multi-Category Industrial Anomaly Detection" promises in the literature's sense. There is **no experiment in the repository in which one model is trained normal-only on all categories of MVTec/VisA/Real-IAD and tested on those same categories** (the UniAD/Dinomaly protocol). There is no VisA, MPDD or standard-protocol Real-IAD result, no clean seen-category evaluation, no external baseline run, and no untouched test set among the benchmarks already used (MVTec was used for epoch and recipe selection).

**What should you do next?**
Decide the paper's setting before running anything: either (a) rename the claim to what the evidence supports — *supervised universal / class-generalizable defect detection* — and add clean cross-dataset tests, or (b) keep "unified multi-class" and run that protocol from scratch. A two-week pilot (Section 14, P0-3) tells you whether (b) is viable. Do not write the paper around MVTec numbers that were used for model selection.

---

## 1. Executive Summary

| Question | Answer |
|---|---|
| Is the claim "unified multi-category" supported? | **Structurally yes, experimentally no.** One checkpoint, shared parameters, no category input [V]. But the training regime is supervised with real masks, and the only trustworthy evaluations are on *unseen* categories (setting C), not on jointly trained categories (setting B). |
| Is it a plain backbone replacement? | No. Backbone replacement **plus** head/readout changes **plus** a different training regime and data pipeline (Section 4). |
| Best verified number | X12b: MVTec-15 zero-reference I-AUROC 0.9086 / P-AUROC 0.9110 / AUPRO 0.8896 / pixel-AP 0.5048 (`logs/x12_noise_sweep.log:81,91`). Same-config replicas span 0.9013–0.9157, so ±0.01–0.03 is noise. |
| Comparable published numbers | Zero-shot CLIP adapters trained on VisA: 89–92 MVTec I-AUROC; AnomalyVFM (CVPR 2026): 94.9 [W]. Multi-class unified (different, easier setting): Dinomaly 99.6 [W]. |
| Largest risks | (1) Setting/title mismatch. (2) MVTec, LOCO and Variety TEST-20 are all "burned". (3) Seed noise ≈ effect size of most ablations. (4) SimpleNet-family models are documented to collapse under multi-class training (53.7 I-AUROC at 160 classes) [W]. |
| Publishable today? | No. It is a well-instrumented engineering study with one defensible idea and no clean benchmark. |
| Realistic target | ICIP 2027 (deadline 31 Mar 2027 per SPS listing, provisional) is feasible **only** for the evidence-backed framing; see Sections 13–14. |

---

## 2. Repository Architecture

**State of the repo [V]:** not a git repository (no history; `git status` fails there). It is a copy of upstream SuperSimpleNet `98ab4d5` ported from anomalib 0.7 to anomalib 2.5.1 / torch 2.7.1 / timm 1.0.28 (project notes, `.venv` dist-info). 80 result directories, 226 log files, 74 `run_*.sh` launchers, 76 yaml configs (counted with `ls | wc -l`). The only test is `audit/scripts/test_score_parity.py`. No CI, no unit-test suite [M].

**Two code paths coexist in `train.py` (1,526 lines; upstream 760):**

| Path | Entry | What it does |
|---|---|---|
| Upstream per-category | `main_mvtec` (`train.py:470`), `train()` (`:45`) | Loops over categories and builds a new model per category; normal-only + Perlin feature noise. Unchanged in logic. |
| New pooled multi-product | `main_realiad_residual` (`:1217`), `train_residual()` (`:1028`) | One model over all training products, real masks. **Every DINOv3 result of interest comes from here.** The name "residual" is historical; `use_residual: false` in all shipped configs. |

**Data flow of the shipped recipe (X12b) [V]**

1. `RealIADMultiDataset` (`datamodules/realiad_multi.py`) reads each product's official json and **pools `train` + `test` entries** (`:77`), labels by `anomaly_class`, sets aside the first 8 normal images per product as an unused "reference pool" (`:117-120`).
2. Variety-160 and Real-IAD-30 are concatenated (`train.py:1301-1325`); a globally shuffled loader interleaves products in each batch of 16 (`:1339-1346`).
3. Transform: resize to 512², flips / rot90 / mild brightness-contrast, ImageNet normalisation (`train.py:1259-1271`, `datamodules/base/datamodule.py:74-79`).
4. Frozen backbone → 768×64×64 feature map → 1×1 adaptor to 384 → (training only) batch duplicated, Perlin regions relabelled as anomalous with Gaussian noise σ = 0.015 → segmentation head + classification head.
5. Loss: SSN focal + truncated-L1 on the map, focal on the image score, plus three additions (Section 4).
6. 4 epochs, AdamW, per-epoch checkpoints holding heads only (`model/supersimplenet.py:247-259`).

**Inference [V]:** `tools/predict.py` → `tools/score_common.py::deployed_readout`. The deployed decision statistic is **C = S × (top-1 % − median) of the sigmoid map with a 5 % border crop** (`tools/score_common.py:16-35`), thresholded per product from a calibration JSON produced by `tools/calibrate.py` (mean + kσ, floored at the conformal max; `tools/predict.py:63-85`).

**Inherited / modified / new**

| Status | Components |
|---|---|
| Inherited unchanged | `common/loss.py`, `common/perlin_noise.py`, `eval.py` (0 changed lines each); `AnomalyGenerator`, `AnomalyMapGenerator`, segmentation-head and decoder topology; per-category `train()`/`test()` logic. |
| Modified | `model/feature_extractor.py` (69 → 242 lines: timm backbones, RMS normalisations, optional aux backbone); `model/supersimplenet.py` (443 → 727: bottleneck adaptor, `score_mode`, GN/attention options, `cls_hidden`, `conf_head`, `hyper_proj`, self-similarity, reference bank); `datamodules/base/*` (anomalib-2 port, double-/255 fix, multi-mask merge, `>127` binarisation at `dataset.py:265`); `train.py`. |
| New | `datamodules/realiad_multi.py`, `realiad.py`, `mvtec_loco.py`, `mvtec_ad2.py`, `geo_synth.py`; `model/reference_bank.py`; `tools/` (calibrate, predict, score_common, eval_fewshot, RMS measurement); `audit/scripts/` (cross-dataset eval, operating-point, localisation-by-size, gate tests); all configs and launchers. |


---

## 3. Current Implementation Status

| Capability | Status | Evidence |
|---|---|---|
| Original SSN, per-category, MVTec | Reproduced: 0.9754 I-AUROC vs 0.984 in the paper; screw 0.791 is the outlier | `results/superSimpleNet/mvtec/1/avg.csv:2`, `last.csv:2` |
| DINOv3 backbones via timm | Working (ViT-S/16, ConvNeXt-T/B) | `model/feature_extractor.py:86-98` |
| Pooled multi-product supervised training | Working, 190 categories | `logs/full350k.log:179-184` |
| Zero-reference cross-dataset eval | Working for MVTec, LOCO, AD2; VisA code path exists but **no VisA data or result** (`datasets/visa` is a broken symlink) | `audit/scripts/eval_crossdataset.py:90,116` |
| Per-product calibration + gate | Working; validated only on MVTec/AD2 | `tools/calibrate.py` |
| Multi-class normal-only training (UniAD protocol) | **Not implemented as an experiment.** `configs/mvtec_dinov3.yaml` was never run and would be per-category anyway | no results dir [M] |
| Mixed/weak supervision in the pooled path | **Not implemented**: `train_residual` ignores `is_segmented`; an anomalous image without a mask has all pixels trained as "good" | `train.py:1074-1110` vs the upstream handling at `train.py:97-136` |
| Fine-tuning the backbone | Not implemented | `feature_extractor.py:151-153` |
| Baselines (UniAD, Dinomaly, DINOv2-SSN, zero-shot CLIP methods) | None run [M] | — |

---

## 4. DINOv3 Integration Analysis

**Answers to the eleven questions**

| # | Question | Finding |
|---|---|---|
| 1 | Variant | DINOv3 **ViT-S/16** (384-d, 12 blocks, 6 heads, 4 register tokens, RoPE). ConvNeXt-T and ConvNeXt-B DINOv3 were explored and dropped. [V] `configs/x12b_noise1.20.yaml` (`backbone: timm:vit_small_patch16_dinov3.lvd1689m`); timm `eva.py:2779-2802` |
| 2 | Checkpoint | timm pretrained tag `lvd1689m` (LVD-1689M distilled), loaded with `pretrained=True`. [V] `feature_extractor.py:93-98` |
| 3 | Frozen? | **Frozen.** Forward runs in `eval()` under `no_grad` (`feature_extractor.py:151-153`); not in the optimizer (`supersimplenet.py:215-238`); excluded from saved weights (`:247-259`). No fine-tuning or LoRA run exists. [V] |
| 4 | Layers | `out_indices = (6, 10)`: outputs of the 7th and 11th transformer blocks (0-based). Alternatives tested: [8,11], [4,8], [9,11]. [V] config; [I] for 0-based indexing (timm convention) |
| 5 | Extraction | timm `features_only=True` → `FeatureGetterNet` → `forward_intermediates` with `norm=False`, `output_fmt='NCHW'`, `prune=True`. So features are **raw block outputs without the final LayerNorm**, and blocks after index 10 are removed (hence 19.81 M frozen parameters rather than ~21.6 M). [V] timm `_features.py:447-480`; `audit/measurements.md:63` |
| 6 | Multi-layer combination | Yes: each layer is bilinearly resized, then **channel-concatenated** (384 + 384 = 768). No learned fusion. [V] `feature_extractor.py:163-197` |
| 7 | Dimensions | 768 × 64 × 64 after fusion → adaptor → 384 × 64 × 64 → seg head 384→1024→1; decoder conv5×5 385→128; score FC 130→1. [V] `supersimplenet.py:65,353-406`; `audit/measurements.md:63` |
| 8 | Projection | A single 1×1 conv 768→384 (rank-reducing, no non-linearity). Upstream uses a square C→C map. [V] `supersimplenet.py:284-297` |
| 9 | Spatial handling | 512² input → 32×32 tokens → **upsampled ×2 to 64×64** (`fusion_upsample` defaults to true) → 3×3 average pool, stride 1 → whole-map RMS normalisation × 5.4554. Output map is bilinearly upsampled to 512² and Gaussian-blurred (σ = 4). The code's own comment notes that for a ViT the ×2 upsample "adds zero information while making the head 4x more expensive" (`feature_extractor.py:158-162`); the head is 16.1 of 56.7 GFLOPs (`audit/measurements.md:82-89`). [V] |
| 10 | Positional embeddings / special tokens | RoPE with `dynamic_img_size=True`, so 512² needs no positional-embedding interpolation [V, timm]. CLS and the 4 register tokens are dropped by timm's NCHW intermediate output [I — consistent with the measured 32×32 grid, not line-traced]. The CLS token is unused; Dinomaly2 subtracts it ("context-aware recentering") [W], which is an untested idea here. |
| 11 | Hand-off downstream | The fused map replaces the WRN feature map one-for-one. `adapt_cls_feat: true`, so both heads read the adapted features (the ICPR variant of SSN, not the journal variant). [V] `supersimplenet.py:160-166`, config |

**Component comparison**

| Component | Original SuperSimpleNet | Current implementation (X12b) | Change |
|---|---|---|---|
| Backbone | WideResNet50-2, ImageNet, frozen | DINOv3 ViT-S/16, LVD-1689M, frozen | Replaced |
| Feature extraction | `layer2` + `layer3` (true pyramid, 32² and 16² at 256²) | Blocks 6 and 10 (same 32² grid at 512²), no final norm | Replaced |
| Feature dimensions | 1536 ch, 64×64 | 768 ch, 64×64 → adaptor to 384 | Reduced; bottleneck added |
| Feature aggregation | Upsample to 2× finest, concat, 3×3 avg-pool | Same, plus per-image whole-map RMS normalisation × 5.4554 | Normalisation added |
| Anomaly generation | Perlin-masked Gaussian feature noise, σ = 0.015, on normal images only | Same generator, **stacked on real masks** (`bad: true`, `overlap: true`). σ = 0.015 is the WRN-scale default; backbone features here have RMS ≈ 5.45, and the noise is added after the adaptor, whose output scale was not measured [M]. That the noise is negligible is therefore an inference [I], supported empirically: a bottle sweep on DINOv3 features gives AUPRO 0.152 at σ = 0.015 vs 0.898 at 0.204, and the one run with σ = 1.2 (x14) behaves differently. Perlin regions then act mainly as **label noise** | Same code, different function |
| Discriminator | Seg head (1×1 → BN → LeakyReLU → 1×1); cls head conv5×5 + avg/max pools → Linear(258) | Same seg head and decoder conv; **score FC reads within-image differences only**: `dec_max − dec_avg` (128), `top1% − median`, `max − median` → Linear(130) | Readout redesigned (`supersimplenet.py:383-406,459-475`) |
| Loss functions | Focal + truncated L1 (map), focal (score) | Same, plus class-balanced image focal, variance penalty on normal scores within a batch, variance penalty on the map of good images (`train.py:1145-1181`). Note: these are implemented inline in `train.py`; `common/loss.py` is unchanged. | Three terms added |
| Training strategy | One model per category, normal-only (or per-category supervised), 300 epochs at 256², batch 32 | **One model for 190 categories, real defects + pixel masks**, 4 epochs at 512², batch 16 (32 after duplication), flips/rot90, mask max-pool downsampling | Regime changed |
| Inference | Map + score, per-category evaluation | Same forward; deployed statistic C = S × (top1% − median); **per-product threshold from good images**; gate that may refuse a product | Calibration layer added |

**Classification [I]:** at the architecture level this is a *backbone replacement with moderate architectural modifications* (bottleneck adaptor, RMS normalisation, contrast readout). At the level of problem setting and training regime it is a *substantially different framework* from what SuperSimpleNet was published as: SSN is a per-category model, and this is a supervised cross-product model. A reviewer will judge novelty on the second level.

**Integration concerns worth an ablation [R]**

- Features without the final LayerNorm, concatenated without per-layer normalisation. The repo's own measurement found block 11 carrying 98.8 % of the energy for [8,11] (`feature_extractor.py:57-59`); the energy balance for [6,10] is not reported [M].
- **Learning-rate schedule differs between runs and is undocumented.** The current code uses `int()` milestones (`supersimplenet.py:239-243`); with 4 epochs both are 3, so the LR is multiplied by γ² = 0.16 for the final epoch [I, from the code]. An earlier version used float milestones (3.2, 3.6), which never match, so runs made before that fix trained at a constant LR (`audit/measurements.md:106-125`). The X1/X12b config header refers to keeping "scheduler [3,3] gamma^2", so the shipped family has the drop and the early E-series runs do not. When the change was made cannot be dated without version control [M].
- The ×2 upsample before the head costs ~4× head compute for no added information on a ViT grid.

---

## 5. Unified Multi-Category Verification

**The ten questions**

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | One model trained on multiple categories? | Yes | `train.py:1365` (single model), `:1275-1325` (pooled dataset) |
| 2 | Trained jointly? | Yes, products interleaved within each batch (`sampler: mixed`) | `train.py:1332-1346` |
| 3 | Parameters shared? | Fully | no per-category module anywhere in `model/` |
| 4 | Category-specific heads / embeddings / branches? | None | `supersimplenet.py` |
| 5 | Category labels needed in training? | No. `batch["group"]` is read only for the progress bar and for the unused residual mode | `train.py:1060-1069,1189` |
| 6 | Category needed at inference? | **Not by the network; yes by the decision rule.** The threshold comes from a per-product calibration file | `tools/predict.py:43-85` |
| 7 | Category-specific thresholds? | **Yes.** mean + kσ of C over 20–60 good images of that product, floored at max(C) | `tools/calibrate.py:178-297` |
| 8 | Separate normalisation statistics? | Not per category. RMS normalisation is per image with one global constant. The evaluation scripts min-max per category, which is monotone and affects no ranking metric | `feature_extractor.py:204-206`; `eval_crossdataset.py:80` |
| 9 | Same checkpoint for all trained categories? | Yes | — |
| 10 | Adding categories requires architecture change? | No — only retraining (or nothing, if used zero-reference) | — |

**Supervision regime [V]:** fully supervised. Training consumes real anomalous images with pixel masks, real normal images, and Perlin pseudo-labels on top. Image labels come from the dataset's `anomaly_class`. It is not normal-only, and it is not mixed supervision in the SSN sense, because the pooled trainer has no handling for unmasked anomalous images (Section 3).

**How unified training actually works [V]:** every Real-IAD-family image of the 190 training products (official train *and* test splits) is pooled; the model sees ~60 % anomalous images with masks; nothing tells it which product an image shows; three loss terms explicitly push the normal-score level to be the same across products.

**A / B / C**

| Setting | Supported by code? | Supported by evidence? |
|---|---|---|
| **A.** One model per category | Yes (upstream path) | Yes — WRN50 MVTec 0.9754; that is a reproduction, not a contribution |
| **B.** One shared model, jointly trained, tested on the *same* categories | Yes, structurally | **No clean evidence.** The "val" numbers of all 348k-image runs are computed on categories that are in the training set (`split_160_all.json` has val∩train = 20, and its own `_note` says not to report them), and since training pools train+test json, those images were themselves trained on. The only clean in-family numbers are for *held-out products* (setting C). Also, B here is supervised, whereas "multi-class unified AD" in the literature is normal-only. |
| **C.** One model generalising to unseen categories | Yes | **Yes, this is what the repo measures:** Variety 120→TEST-20 I-AUROC 0.836–0.843; MVTec zero-reference 0.87–0.92; LOCO ≈ 0.50–0.61; AD2 0.615 (Section 7). C still needs good images of the new product to set a threshold. |

**Conclusion [I]:** the accurate description of the work is *"a supervised, class-generalizable (universal) defect detector trained on many products"*. Calling it "unified multi-category anomaly detection" invites comparison with UniAD/Dinomaly under a protocol the project has never run, and reviewers who know that literature will read it as a mislabelled setting.

---

## 6. Dataset and Experiment Status

| Dataset | Categories | Train split used here | Test split used here | Resolution | Currently used? |
|---|---:|---|---|---|---|
| MVTec AD | 15 | Per-category normal train (WRN baseline only) | Official test; for DINOv3 models used as **zero-reference transfer** target | 256² (WRN), 512² input / 256² metric (DINOv3) | Yes — and used for model selection |
| VisA | 12 | — | — | — | **No.** `datasets/visa` is a broken symlink on this server; no results |
| MPDD | 6 | — | — | — | **No**, absent |
| Real-IAD | 30 | Official train **+ test** pooled, minus 8 reference normals per product (150,810 images) | Held-out *products* in early runs (5 of 30, or 5-fold) | 1024 source → 512² | Yes, non-standard protocol |
| Real-IAD Variety | 160 | Same pooling; 120/20/20 product split, or all 160 | val-20 / TEST-20 products (clean only under the 120/20/20 split) | pre-processed 512² | Yes, non-standard protocol |
| MVTec LOCO | 5 | Per-category (WRN) | Official test; zero-reference for DINOv3 | 256² / 512² | Yes |
| MVTec AD 2 | 8 | — | `test_public`, zero-reference, looked at once | 512² | Yes (one evaluation) |

**Problems found**

| Issue | Severity | Evidence |
|---|---|---|
| **Test-set selection on MVTec.** x61–x70 were evaluated on MVTec test after every epoch and candidates were taken at the MVTec peak; all x-runs were gated on MVTec thresholds | High | `run_x61_watch.sh:23-25` (appends the MVTec MEAN row to `metrics.csv` after each epoch); `run_eval_x6x_candidates.sh:30-34` names x70 ep1 / x69 ep1 / x68 ep2 / x66 ep3; `results/x70_nomargin/.../metrics.csv` shows ep1 = 0.9296 is the MVTec maximum. Re-read directly. |
| **Contaminated validation.** In `split_160_all.json`, val and test are subsets of train, and the images themselves are training images. Used for early stopping (x60) and for epoch choice (x71–x77) | High | split file `_note`; `realiad_multi.py:77`; `run_x60_early_stop.sh:11-12` |
| **Variety TEST-20 used four times**, though marked run-once | Medium | `logs/variety_TEST.log`, `p1_e7_test_box.log:2`, `final_TEST_cal2.log:34` |
| **Benchmark protocol mismatch.** Pooling official train+test changes prevalence and makes every Real-IAD-family number incomparable with published tables | High for any comparison | `realiad_multi.py:77` |
| Unmasked anomalous images are trained with an all-zero mask (label 1, every pixel "good") | Medium | `realiad_multi.py:171-173`, `train.py:1074-1110`. Count 3,235 images [D] |
| Mask downsampling by bilinear + 0.5 erased thin defects in all runs before X1; fixed with max-pool (`mask_downsample: any`) | Fixed; older runs not comparable on localisation | `train.py:1013-1025` |
| Config names that misstate their contents: `x12a/b/c_noise0.72/1.20/1.67` all trained with σ = 0.015; `x70_nomargin` has margin 5.0 | Medium (reporting risk) | `logs/x12_noise_sweep.log:3,50,98` |
| Non-determinism at a fixed seed: three identical-config runs give 0.9013 / 0.9086 / 0.9157 | High for ablations | same log, `:33,81,128` |
| Pixel metrics computed at 256² with nearest-neighbour masks | Medium for comparisons | `eval_crossdataset.py:67-70` |
| Every image is resized to a square 512² regardless of aspect ratio (`A.Resize`), so non-square sources such as MVTec AD 2 (e.g. 1024×2232) are distorted, and 1024² Real-IAD images lose thin defects. Effect on AD2 / small-defect results not measured [M] | Medium | `datamodules/base/datamodule.py:74` |
| val-20 scored on ≤ 600 images per product, TEST-20 on all | Low | `audit/measurements.md:151-152` |
| Lost weights: X77 seed-7 overwritten; x60/x61 have no final weights; WRN MVTec baseline kept no checkpoints | Medium (reproducibility) | `results/x77_hyper/.../README_WEIGHTS_LOST.txt` |
| Image/mask pairing, mask binarisation (`>127`), nearest-neighbour mask resize, double-normalisation fix | No defect found in the code read | `datamodules/base/dataset.py:244-265,360-363` |


---

## 7. Existing Results

All numbers below were extracted from raw logs or CSVs. Metric order: image AUROC / pixel AUROC / AUPRO / pixel AP. "0-ref" = the model never saw the dataset and uses no reference images for ranking metrics.

**7.1 The only standard-protocol result**

| Experiment | Dataset | Categories | Backbone | Image AUROC | Pixel AUROC | AUPRO | Status |
|---|---|---:|---|---:|---:|---:|---|
| Original SSN, one model per category | MVTec AD | 15 | WRN50 @256 | 0.9754 | 0.9749 | 0.9110 | Complete; no weights kept (`results/superSimpleNet/mvtec/1/avg.csv:2`) |
| same | MVTec LOCO | 5 | WRN50 @256 | 0.8186 | 0.7757 | 0.6885 | Complete |
| same | MVTec AD 2 | 2 of 8 | WRN50 @256 | 0.5930 | 0.6379 | 0.2982 | Partial |
| SSN + DINOv3 ConvNeXt-B, noise sweep | MVTec **bottle only** | 1 | ConvNeXt-B | 0.895–0.998 | 0.560–0.974 | 0.152–0.898 | Single category; shows σ must be rescaled per backbone |

**7.2 Cross-product / cross-dataset results (supervised pooled training)**

| Experiment | Train data | Eval | Backbone | Image AUROC | Pixel AUROC | AUPRO | Status | Source |
|---|---|---|---|---:|---:|---:|---|---|
| `ssn_wrn50_noref_realiad` | Real-IAD 25 products | MVTec 0-ref | WRN50 @256 | 0.7333 | 0.8531 | 0.7414 | Complete | `audit/mvtec_transfer_arch_compare.log:80` |
| `ssn_e7_vits_l610` (E7) | Real-IAD 25 products (63,719 img) | MVTec 0-ref | ViT-S [6,10] @512 | **0.9321** | 0.8905 | 0.8763 | Complete | `audit/mvtec_transfer_arch_compare.log:64` |
| same | same | 5 held-out Real-IAD products | same | 0.8619 | 0.9645 | 0.9401 | Complete | `logs/e7_e8.log:76` |
| `variety_e7_val` | Variety 120 | Variety TEST-20 (clean) | ViT-S | 0.8434 | 0.8830 | 0.7900 | Complete | `logs/variety_e7_TEST.log:34` |
| `variety_e7_cal2_val` | Variety 120 | Variety TEST-20 (clean) | ViT-S + contrast + 3 losses | 0.8357 | 0.8784 | 0.7847 | Complete | `logs/final_TEST_cal2.log:34` |
| same | same | MVTec 0-ref | same | 0.8622 (seed 7: 0.8810) | 0.8825 | 0.8138 | Complete | `logs/cal2.log:54`; `logs/seed7.log:31` |
| `full350k_cal2` | 190 categories, 348,480 img | MVTec 0-ref | same | 0.9025 | 0.8941 | 0.8834 | Complete | `logs/full350k.log:217` |
| `x11_original_baseline` | same data | MVTec 0-ref | WRN50 @256, abs score, Perlin | 0.7935 | 0.8463 | 0.7228 | Complete; **confounded** (backbone, resolution, adaptor, readout all differ) | `logs/x11_original.log:48` |
| `x1_maskfix_cal2_seed7` (X9) | same | MVTec 0-ref | ViT-S | 0.9083 | 0.8930 | 0.8811 | Complete | `logs/x9_seed7.log:48` |
| same | same | MVTec AD 2 (8), 0-ref | same | 0.6148 | 0.7977 | 0.4654 | Complete, single look | `logs/ad2_acceptance_seed7.log:47` |
| **`x12b_noise1.20`** (shipped) | same | MVTec 0-ref | ViT-S | **0.9086** | **0.9110** | **0.8896** | Complete; pixel AP 0.5048; min category 0.6628 | `logs/x12_noise_sweep.log:81` (re-read) |
| `x12a` / `x12c` (identical config) | same | MVTec 0-ref | ViT-S | 0.9013 / 0.9157 | 0.9071 / 0.9057 | 0.8873 / 0.8866 | Replicas of x12b | `logs/x12_noise_sweep.log:33,128` (re-read) |
| `x13_final` (no RMS norm) | same | MVTec 0-ref | ViT-S | 0.8904 | 0.9115 | 0.8894 | Within noise of x12b | `logs/x13_final.log:34` |
| `x15_no_extra_losses` | same | MVTec 0-ref | ViT-S | 0.8967 | 0.9068 | 0.8892 | Min category 0.6354 | `logs/x15_eval.log:2` |
| `x14_realnoise1.20` (σ really 1.2) | same | MVTec 0-ref | ViT-S | 0.9097 | 0.8869 | 0.8542 | Complete | `logs/x14_realnoise.log:34` |
| `x74` / `x75` (abs score, margin 2) | same | MVTec 0-ref | ViT-S | 0.8771 / 0.8692 | 0.9018 / 0.8956 | 0.8802 / 0.8813 | Complete | `logs/x74_mvtec_battery.log:3`; `logs/x75_mvtec_battery.log:3` |
| `x77_hyper` / `x77_s42` | same | MVTec 0-ref | ViT-S | 0.9091 / 0.8801 | 0.9016 / 0.8974 | 0.8768 / 0.8777 | Seed-7 weights lost | `logs/eval_x77_ep4_mvtec.log:74`; `logs/eval_x77_s42_ep4_mvtec.log:74` |
| 348k family | same | MVTec LOCO 0-ref | ViT-S | 0.57–0.61 | — | — | Logical anomalies ≈ chance (0.515) | `logs/full350k.log:226`; `logs/x1_maskfix.log:57` |

The complete per-run tables, with a source for every row, are in **Appendix A**.

**7.3 Operating point (C score, threshold from 30 MVTec train-good images per product)**

| Model | Recall @ FPR at mean+3σ | at mean+5σ | Source |
|---|---|---|---|
| x11 (WRN "original") | 0.354 @ 0.026 | 0.267 @ 0.004 | `audit/fp_operating_point_C_x11.log:191-192` |
| X9 | 0.595 @ 0.011 | 0.465 @ 0.004 | `…_x9.log:192-193` |
| x12b | 0.640 @ 0.019 | 0.498 @ 0.013 | `…_x12b_noise1.20.log:192-193` |
| x77_s42 | 0.640 @ 0.006 | 0.491 @ 0.000 | `…_x77_s42_ep4.log:191-192` |

These use the target product's own good images, so they are **few-normal-shot calibrated**, not zero-shot.

**7.4 Efficiency**

| Quantity | Value | Evidence |
|---|---|---|
| Parameters, ViT-S [6,10] | 19.81 M frozen + 1.93 M trainable | `audit/measurements.md:56-69` [V] |
| Parameters, original WRN50 SSN | 24.86 M + 8.86 M | same |
| FLOPs @512 | 56.7 G total (backbone 40.7, head 16.1) | `audit/measurements.md:82-89` |
| GPU latency, one warm image | 14.7 ms (E7) | `logs/box_all.log` |
| End-to-end calibrate | 26–34 ms / image | `logs/final_confirm.log:17` |
| "10.7 ms, 93 FPS, batch 10, fp16" | **doc-only**, no raw log | `audit/FINAL-VERIFICATION.md:76` [D] |
| Training time, 348k × 4 epochs | ≈ 6.7–8 h on one 16 GB GPU | log timestamps |
| GPU memory | not measured [M] | — |

**7.5 Missing metrics [M]:** image-level AP and F1-max (standard in multi-class tables), pixel F1-max, any VisA/MPDD/BTAD number, standard-protocol Real-IAD, variance over ≥ 3 seeds for the headline model, memory, a logged latency benchmark, results at native metric resolution.

**7.6 Comparability and reproducibility [I]**

- Runs inside the 348k family share data, backbone and evaluation script, so they are mutually comparable — but differences below ≈ 0.02 I-AUROC are not resolved (identical configs differ by 0.014; seed pairs by 0.006–0.029).
- The "more data" story is not monotone: the 25-product Real-IAD model scores 0.932 on MVTec, higher than any 190-category model.
- Nothing is comparable with published tables yet: different training protocol, pooled test images, 256² metric resolution.
- Reproducibility is weak: no version control, non-deterministic augmentation, checkpoint directories keyed by a hand-edited `setup_name`, lost weights for one headline run.

---

## 8. Related Work Comparison

Numbers are as reported in the cited papers, fetched this session; re-check against the PDFs before they enter a paper table. I-AUROC / P-AUROC / AUPRO in %, multi-class setting unless stated.

| Method | Venue | Setting | Core idea | MVTec | VisA | Real-IAD | Difference from this project |
|---|---|---|---|---|---|---|---|
| **SuperSimpleNet** (Rolih, Fučka, Skočaj) | ICPR 2024; J. Intell. Manuf. 37(8), 2025 [W] | **Per-category.** "Unified" = across supervision regimes (unsupervised / weak / mixed / full) | WRN50 + feature-noise + seg and cls heads | 98.4 / — / 91.1 (per-category) | 93.4 / — / 87.4 | — | The base model. Its authors never report a one-model-for-all-categories result. Stated limitation: noise magnitude must be re-tuned per backbone |
| SuperSimpleNet, third-party multi-class reproduction with 10 anomalies/category (INP-Former++ Tab. VII, arXiv 2506.03660) [W] | — | Multi-class, semi-supervised | — | 94.0 / 97.6 / 93.1 | 82.6 / 97.3 / 87.4 | 71.9 / 94.9 / 81.6 | The closest published evidence of SSN degrading under multi-class training |
| **UniAD** (You et al.) | NeurIPS 2022 [W] | Multi-class, normal-only (defined the setting) | Transformer reconstruction; layer-wise query, neighbour-masked attention, feature jitter against the "identical shortcut" | 96.5 / 96.8 / — | 88.8 / — / — | 83.0 / — / — | Different paradigm and supervision |
| **Dinomaly** (Guo et al.) | CVPR 2025 [W] | Multi-class, normal-only | DINOv2-R ViT-B encoder, noisy bottleneck, linear-attention decoder, loose reconstruction | 99.6 / 98.4 / 94.8 | 98.7 / 98.7 / 94.5 | 89.3 / 98.8 / 93.9 | The bar for any "unified multi-class" claim. 148 M params, 58 img/s on a 3090 |
| Dinomaly2 | arXiv 2510.17611 [W] | Multi-class + others | Adds context-aware recentering; includes DINOv3 rows on MVTec (ViT-S 99.50, ViT-B 99.82, ViT-L 99.85) | 99.9 / 98.6 / 95.1 | 99.3 / 99.2 / 95.4 | 92.1 / 99.2 / 96.2 | **DINOv3 for multi-class AD has already been reported**, on MVTec |
| **LGC-AD / CCL** — "Salvaging the Overlooked: Leveraging Class-Aware Contrastive Learning for Multi-Class AD" (Fan et al.) | ICCV 2025, pp. 21419–21428 [W] | Multi-class, normal-only, uses class labels (or k-means pseudo-labels) | Local + global contrastive losses plugged into reconstruction models | 99.3 / 98.2 / 93.6 | 95.9 / 98.5 / 92.6 | 87.6 / 98.5 / 91.4 | Studies inter-class interference; reports only marginal gains on synthesis-based models and unsatisfactory unseen-data generalisation |
| **UniLEAD** (Lin, Lai) | ICCV 2025 Workshops [W]; workshop name unconfirmed | Multi-class, normal-only | UniAD-style decoder with mixture-of-adapters; 1.42 M params, 1.93 G FLOPs | 97.8 / 97.1 / — | 92.3 / 98.7 / — | — | The efficiency-oriented competitor; frozen EfficientNet-B4 |
| **COPE** (Ding, Sun, Guo) | Expert Systems with Applications 334, 134784 [W, Crossref]; content from a snippet only | Multi-class | Class-orthogonal prototype regulariser, dropped at inference | not extracted | not extracted | — | Full text not accessible; do not characterise it beyond the abstract |
| **CRAS** (Chen et al.) | arXiv 2505.17551; venue unconfirmed [W] | Multi-class, normal-only, **discriminative** | SimpleNet framework + class centres + distance-guided feature noise; WRN50; 77 FPS | 98.3 / 98.0 / — | 93.5 / 97.7 / — | — | **Direct prior art for "efficient discriminative unified AD".** No AUPRO, no Real-IAD, no comparison with Dinomaly |
| SimpleNet under multi-class | via MambaAD / ADer / Real-IAD Variety [W] | Multi-class | — | 95.3 (drops to 79.2 at 300 epochs in ADer) | 87.2 | 57.2; Variety: 75.4 (30 cls) → **53.7 (160 cls)** | Documents collapse of the SimpleNet family as class count grows |
| GeneralAD (Sträter et al.) | ECCV 2024 [W] | Per-category | DINOv2 + feature noise + attention discriminator | 99.2 | 95.9 | — | Closest "feature-noise discriminator on DINOv2" |
| ResAD (Yao et al.) | NeurIPS 2024 [W] | Class-generalizable: train on known classes with anomalies, test on new classes with 2–4 normal references | Residual features + normalizing flow | 90.5 / 95.7 (trained on VisA, 4-shot) | 87.7 | — | Same goal as this project's setting C, but uses reference images |
| AnomalyCLIP / AdaCLIP / AA-CLIP | ICLR 2024 / ECCV 2024 / CVPR 2025 [W] | Zero-shot: trained with real masks on one dataset, tested on another | CLIP ViT-L with learned prompts/adapters | 91.5 / 91.1 / 81.4 · 89.2 / 88.7 · 90.5 / 91.9 (trained on VisA) | 82.1 · 85.8 · 84.6 (trained on MVTec) | Variety-160: 69–73 | **The honest baseline family for this project's actual setting** |
| AnomalyVFM (Fučka, Zavrtanik, Skočaj) | CVPR 2026 [W] | Zero-shot, trained on 10k synthetic images | LoRA-style adapters on DINOv2 / DINOv3 / RADIO | 94.9 / 92.7 (RADIO) | 93.6 / 96.2 | — | Same group as SSN; current zero-shot bar; includes DINOv3 |
| ADPretrain (Yao et al.) | NeurIPS 2025 [W] | Representation pre-training on Real-IAD with masks | Residual-feature contrastive pre-training | plugs into PatchCore/UniAD | — | — | Also uses Real-IAD masks for transfer |
| CADA; HierCore | arXiv 2404.00724; Neurocomputing 2026 [W] | Threshold / score alignment across classes | Class-agnostic score alignment; global-vs-class threshold study (MambaAD image F1 96.2 → 88.4 with one threshold) | — | — | — | Prior art for threshold generalisation, on reconstruction/memory models only |
| Real-IAD Variety (Zhu et al.) | Pattern Recognition 178, 2026 [W] | Dataset, 160 categories | Scaling study 30→160 classes | — | — | Dinomaly 91.4 → 85.4 | The project trains on this dataset's *test images*, so it cannot use its benchmark as-is |

**Not found [M]:** any paper combining SimpleNet or SuperSimpleNet with DINOv2/DINOv3; any normal-only multi-class result for SuperSimpleNet; peer-reviewed DINOv3 multi-class results beyond MVTec; a supervised many-product discriminative model evaluated on unseen products at Real-IAD scale. "Not found" means not found with the queries used, not proof of absence.

---

## 9. Research Gap Analysis

| Direction | Already studied? | What remains open | Evidence in this repo | Extra experiments needed | Can it be a real contribution? |
|---|---|---|---|---|---|
| **A. Efficient discriminative unified AD** | Yes — CRAS (discriminative, unified, 77 FPS); UniLEAD and MoEAD on the efficiency side | No discriminative method shown at 30–160 classes or against Dinomaly; no foundation-model backbone | **None** (no multi-class normal-only run) | The full multi-class protocol on MVTec/VisA/Real-IAD plus CRAS, UniAD, Dinomaly | Possible but crowded; needs ≥ 97–98 MVTec to be taken seriously, with a clear speed/parameter advantage |
| **B. Category interference in discriminative AD** | Collapse is documented (ADer, Real-IAD Variety, CRAS motivation); remedies exist mainly for reconstruction models | A mechanistic account of *why* feature-noise discriminators fail when classes are mixed, and whether a frozen foundation backbone or a contrast readout removes it | Indirect and supervised only: product-ID linear probe = 1.0 [D]; normal-score spread across products 0.55 → 0.17 with the calibration losses [D] | Class-count scaling curves (1 / 5 / 15 / 30 / 60 / 160) for WRN-SSN vs DINOv3-SSN, with score-distribution diagnostics | **Yes — the best scientific angle if the title is kept.** A clean scaling study is publishable even with moderate absolute numbers |
| **C. DINOv3 representations for unified industrial AD** | Partly — Dinomaly2 (MVTec), AnomalyVFM and AD-DINOv3 (zero-shot) | DINOv3 vs DINOv2 vs WRN under a discriminative head; layer choice; beyond MVTec | Yes, in the transfer setting: WRN 0.733 → ViT-S 0.932 on the same Real-IAD-25 data; layer sweeps | A backbone-only controlled comparison (same resolution, adaptor, readout); DINOv2 control | Supporting contribution only. "We used DINOv3" will not carry a paper |
| **D. Synthetic anomalies across heterogeneous categories** | Partly — CRAS, GLASS, AnomalyVFM | One noise scale across categories and backbones; label-only pseudo-anomalies | Yes, and unusual: σ must be scaled ~48× for ViT features; Perlin with invisible noise still improves cross-domain localisation (AP 0.44 → 0.50, replicated ×3); real σ = 1.2 helps in-domain and hurts unseen | A proper σ sweep with replicas; Perlin-off control at equal batch size | A good ablation section; too narrow alone |
| **E. Threshold generalisation across categories** | Partly — CADA, HierCore (reconstruction / memory models, small class counts) | Discriminative heads; unseen products; thresholds set from validation rather than test | **Strongest existing evidence in the repo:** contrast readout, variance loss, S-vs-C analysis, calibration size bounds, recall@FPR tables | Global-threshold vs per-category F1 on VisA/MPDD/Real-IAD; comparison with CADA-style alignment | **Yes.** It is where the project has real, differentiated content |
| **F. Mixed-supervision unified AD** | Partly — SSN (per-category); INP-Former++ Tab. VII (multi-class, 10 anomalies/category) | Weak/mixed labels in the multi-class setting; label-fraction curves; supervised unified → unseen transfer | Partial: fully supervised only; the pooled trainer mishandles unmasked images | Implement `is_segmented` in the pooled path; label-fraction sweep (0 / 1 / 10 / 100 % masks) | **Yes, and the most natural fit**: it extends SSN's own "all supervision regimes" claim to many categories |

---

## 10. Recommended Research Direction

**Recommendation [R]: reframe around F + E, with C as the evaluation frame.**

> *One discriminative model for many products: supervised/mixed-supervision training across 190 categories, a product-invariant score readout, and evaluation on both seen and unseen products.*

Why this and not "unified multi-class with DINOv3":

1. **It matches the evidence.** The models, data pipeline and operating-point analysis already exist. The missing pieces are clean evaluations, not a new method.
2. **It occupies a gap the search did not find filled:** supervised many-product discriminative training with unseen-product transfer at Real-IAD scale.
3. **It has natural, runnable baselines:** AnomalyCLIP / AdaCLIP / AA-CLIP / AnomalyVFM (same information at test time), ResAD (uses references), and SSN itself in the INP-Former++ multi-class reproduction.
4. **The honest headline is competitive but not dominant:** ≈ 0.91 MVTec I-AUROC with a 22 M-parameter frozen ViT-S and ~15 ms latency, against ≈ 0.89–0.92 for CLIP ViT-L adapters and 0.949 for AnomalyVFM. The pitch is efficiency and calibrated operating points, not state of the art. Claiming SOTA is not supportable.

**If you want to keep the "unified multi-class" title**, the paper must instead be built on direction B (scaling/interference study of discriminative heads with foundation backbones) and all of its experiments are still to be run. P0-3 in Section 14 is a cheap go/no-go for that route. Prior expectation, given SimpleNet's 53.7 at 160 classes and SSN's 71.9 on Real-IAD in a third-party multi-class run: the unmodified recipe will likely trail Dinomaly by a wide margin, so the contribution would have to be the analysis and the fix, not the number.

**Either way, change the working title.** Candidates: "Train Once, Inspect Many: A Supervised Universal Defect Detector on Frozen DINOv3" (route F+E), or "Do Discriminative Anomaly Detectors Survive Multi-Class Training? A Scaling Study with Foundation Features" (route B).

---

## 11. Baseline and Ablation Plan

**Controlled conditions for every row:** same image resolution and metric resolution across methods; ≥ 3 seeds for our models (5 for the headline); report mean ± std; epoch fixed in advance or chosen on a validation split disjoint by product *and* image; test sets evaluated once; image AUROC/AP/F1-max, pixel AUROC/AP/F1-max, AUPRO at the benchmark's native protocol.

**Baselines**

| Baseline | Role | Cost |
|---|---|---|
| Original SSN, WRN50, per-category (have MVTec; add VisA) | Upper reference for setting A | Low |
| SSN-WRN50, multi-class normal-only | The interference baseline | Low on MVTec/VisA |
| SSN + DINOv2 ViT-S/14 (reg) | Separates "foundation features" from "DINOv3 specifically" | Low |
| SSN + DINOv3 ViT-S/16 (ours) and ViT-B/16 | Main model; capacity check | Low–medium |
| UniAD, Dinomaly (official code; DINOv2-B, plus Dinomaly-S for size parity) | Multi-class bar | Medium; Real-IAD run is the expensive one |
| CRAS (if code is released) | Direct discriminative competitor | Medium |
| AnomalyCLIP, AdaCLIP, AA-CLIP, AnomalyVFM (released weights) | Bar for the unseen-product setting | Low (inference only) |
| ResAD (4-shot) | Reference-based alternative for unseen products | Low–medium |

**Experimental matrix**

| # | Research question | Hypothesis | Variables | Metrics | Scientific insight |
|---|---|---|---|---|---|
| 1 | Does joint training hurt a discriminative head? | The gap single → multi-class is large for WRN-SSN and smaller with frozen DINOv3 features | Training: per-category vs joint; backbone WRN / DINOv2 / DINOv3; datasets MVTec, VisA | Full metric set; per-category deltas | Quantifies interference for this model family |
| 2 | How does performance scale with the number of categories? | Degradation is monotone for the abs readout and flatter for the contrast readout | # categories 1 / 5 / 15 / 30 / 60 / 100 / 160 (Variety, official splits) | I-AUROC, AUPRO, normal-score spread across categories | The scaling curve that the literature lacks for discriminative methods |
| 3 | Is the gain from DINOv3 or from resolution / adaptor / readout? | Most of the 0.79 → 0.91 gap is backbone, but not all | One factor at a time from x11 to x12b, at matched resolution | Transfer I-AUROC, AUPRO | Replaces the confounded x11 comparison |
| 4 | Frozen vs adapted backbone | LoRA on the last blocks helps seen categories and hurts unseen ones | Frozen / LoRA r = 8 / last-2-blocks unfrozen | Seen vs unseen metrics | Whether freezing is a choice or a necessity |
| 5 | Which layers? | Mid layers transfer better; late layers encode product identity | [4,8], [6,10], [8,11], [9,11], single layers; per-layer normalisation on/off | Transfer metrics; product-ID probe accuracy | Links layer choice to an interference measure |
| 6 | Feature aggregation | The ×2 upsample is wasted compute on a ViT; per-layer RMS matters | `fusion_upsample` on/off; layer-norm; final-norm on/off; CLS recentering | Metrics + FLOPs + latency | Efficiency gains at no accuracy cost |
| 7 | What do pseudo-anomalies do on top of real masks? | Perlin acts as a label regulariser; real feature noise trades unseen for seen performance | Perlin off / label-only / σ ∈ {0.3, 1.2, 3}; equal effective batch | Seen vs unseen pixel AP, AUPRO | Mechanism of synthetic anomalies in supervised training |
| 8 | How much supervision is needed? | A small fraction of masks recovers most of the gain | Mask fraction 0 / 1 / 10 / 100 %; image-label-only regime | Seen and unseen metrics | Label-efficiency curve for the unified model |
| 9 | Shared vs category-specific thresholds | The contrast readout and variance loss shrink the gap between a global and per-category threshold | Readout abs / contrast; losses on/off; threshold from validation: global vs per-category vs N-good-image calibration | F1 and recall@FPR at fixed thresholds; normal-score spread | Core evidence for direction E |
| 10 | Data scale vs rig diversity | Unseen-product performance depends on imaging-rig diversity more than category count | 25 / 120 / 160 / 190 categories; 1 vs 2 rigs at matched image count | Transfer metrics | Explains the non-monotone 0.932 → 0.86 → 0.91 pattern |
| 11 | Efficiency | Our model is ≥ 3× faster than Dinomaly-B at a stated accuracy cost | Method; batch 1 and batch 16; fp32 / fp16; one named GPU | Latency, FPS, peak memory, params, FLOPs | A defensible efficiency claim with a logged benchmark |

For route F+E, experiments 3, 7, 8, 9, 10, 11 plus the zero-shot baselines form the paper. For route B, experiments 1, 2, 5, 9, 11 plus the multi-class baselines do.

---

## 12. Publication Readiness Assessment

| Dimension | Assessment |
|---|---|
| Problem significance | High. One model across many products is what factories ask for, and operating-point behaviour is under-studied. |
| Novelty | Low to moderate. Backbone swap is incremental; DINOv3 for AD already appears in Dinomaly2 and AnomalyVFM. The contrast readout and calibration losses are simple but apparently new for this family. |
| Methodological contribution | Moderate at best, and the main lever is not yet isolated: removing the three losses costs 0.012 I-AUROC, which is inside noise; the abs-vs-contrast comparison is spread over runs with other differences. |
| Experimental rigor | Weak for a paper, despite a lot of careful internal work: single seeds for most claims, test-set selection, contaminated validation, mislabelled configs. The project's own audits already state most of this. |
| Benchmark coverage | Weak. One overused benchmark (MVTec) plus LOCO and one look at AD2. No VisA, MPDD, BTAD, or standard Real-IAD. |
| Baseline comparison | Absent. No external method was run. |
| Ablation studies | Many runs, few valid ablations. Effects mostly ≤ 0.02 against a 0.014 same-config spread. |
| Reproducibility | Weak. No git history, non-deterministic training, checkpoint overwrites, two diverging codebases. |
| Practical significance | High — the strongest dimension: 22 M parameters, ~15 ms, a calibration procedure with honest bounds, and documented failure modes (logical anomalies, unseen rigs). |
| Publication readiness | Not ready. Roughly 3–4 months of focused, mostly evaluative work from a credible ICIP-level submission. |

**Direct answers**

1. **Publishable now?** No.
2. **Just an engineering adaptation?** At present, yes: a careful adaptation with good diagnostics. The step from that to research is a clean protocol and one isolated claim.
3. **What reviewers would criticise:** the setting is mislabelled; no comparison with Dinomaly/UniAD/CRAS or with zero-shot methods; training on benchmark test images; model selection on the test set; single-seed deltas; supervised training presented next to unsupervised baselines; MVTec-only evidence; novelty limited to a backbone swap.
4. **Strongest possible contribution:** a supervised many-product discriminative detector with a product-invariant readout that transfers to unseen products at a fraction of the cost of CLIP-based zero-shot methods, backed by a threshold-generalisation analysis.
5. **Weakest part:** experimental validity — there is no untouched test set behind any headline number.
6. **Minimum additional work:** Section 14, P0 and P1.
7. **For a stronger venue:** the class-count scaling study with a mechanism and a fix that holds at 160 classes; mixed-supervision curves; fair comparisons on Real-IAD and Variety under official splits; multi-seed everything; a backbone-adaptation study.

---

## 13. Conference Strategy

Deadlines were checked on 2026-11-13. CVF sub-sites were returning errors that day, so CVPR/ICCV/WACV details are from search snippets of the official pages and must be re-checked.

| Venue | Dates / place | Paper deadline | Format | Fit and bar | Risk |
|---|---|---|---|---|---|
| **IEEE ICIP 2027** | Singapore, 29 Nov – 3 Dec 2027, inside the IEEE SP Summit [W] | **31 Mar 2027** on the IEEE SPS listing; the conference site itself shows no dates yet → provisional [W] | ICIP 2026 was 5 pages + 1 for references [W]; 2027 not announced | Good fit for an efficient, applied detector with a clean evaluation. A solid incremental contribution is acceptable. | Short format cannot hold both the setting argument and the ablations; date may move |
| IEEE ICME 2027 | Xiamen, 13–17 Jul 2027 [W] | **30 Dec 2026** (regular); workshop papers 9 Apr 2027 [W] | 6 pages in 2026 [W-s] | Topic fits | Main deadline is too soon for clean experiments; the workshop track is a fallback |
| BMVC 2027 | Not announced [W] | Not announced. BMVC 2026: abstract 22 May, paper 29 May 2026 [W] | 2026: 14 pages single-column excluding references, double-blind, rebuttal [W] | Good fit for the scaling/interference study. Acceptance 28 % in 2026 (406 / 1448) [W] | Needs external baselines and multi-seed rigor |
| ICCV 2027 main | Hong Kong, 2–8 Oct 2027 [W] | Not announced. ICCV 2025: 7 Mar 2025 [W-s] | 8 pages | Requires a real method contribution and state-of-the-art-level comparisons | Not realistic from the current state by ~March 2027 |
| ICCV 2027 workshops | Not announced | Not announced. 2025 workshop paper deadlines fell in late June–July (ADFM 30 Jun, VISION 3 Jul) [W] | 8 pages | Very good topical fit (anomaly detection with foundation models; industrial inspection) | Workshops are re-proposed each cycle; VISION moved to CVPR in 2026 |
| CVPR 2028 | Not announced; location seen only on an aggregator | Not announced. CVPR 2027: 16 Nov 2026 [W-s] | 8 pages | Needs the stronger-venue programme of Section 12.7 | High bar; a year away |
| CVPR 2027 workshops (VAND, VISION) | CVPR 2027: Seattle, June 2027 [W] | Not announced. VAND 4.0 @ CVPR 2026: 2 Mar 2026; VISION'26: 15 Mar 2026 [W] | 8 pages | Excellent topical fit; similar timing to ICIP | Existence of the 2027 editions not confirmed |
| Others verified | INDIN 2027 (Lisbon): 12 Jan 2027; CASE 2027: 1 Mar 2027; ICPR 2027 (virtual, Oct 2027): deadline not retrieved [W] | | | Industrial audiences; lower CV visibility | — |

**Recommendation [R]**

- **Primary: ICIP 2027** (≈ 31 Mar 2027), route F+E, with a CVPR 2027 workshop (VAND / VISION) as a near-simultaneous alternative if announced — do not dual-submit the same paper.
- **Backup: BMVC 2027** (expect late May 2027) with the longer format and the added scaling study; ICCV 2027 workshops (expect June–July) after that.
- **Ambitious: CVPR 2028** (expect November 2027) only if the scaling study yields a mechanism and a fix that holds at 160 classes. ICCV 2027 main is not a realistic target.

---

## 14. Prioritized Research Roadmap

Compute assumption: one shared RTX 5060 Ti 16 GB (verified on this server; project notes says 5070 Ti and is stale). A 348k-image run takes ≈ 7–8 h; an MVTec-scale multi-class run should take well under an hour.

| Priority | Task | Why it matters | Expected outcome | Dependencies | Effort |
|---|---|---|---|---|---|
| **P0-1** | Decide the setting and the title (Section 16, Q1) | Every later experiment depends on it | One-paragraph problem statement with the evaluation protocol | — | 1 day |
| **P0-2** | Freeze the code: put the repo under git, pick one codebase, fix `setup_name` overwrites, log the resolved config and git hash in every run, make config names match contents | No result is defensible without provenance | Tagged baseline commit; reproducible X12b | Permission to modify the repo | 3–4 days |
| **P0-3** | Go/no-go pilot for the multi-class route: joint normal-only training on MVTec-15 with WRN-SSN and DINOv3-SSN (σ rescaled), 3 seeds, official protocol | Tells whether "unified multi-class" is viable at all | A 2×2 table (per-category vs joint × WRN vs DINOv3) | P0-2 | 1 week |
| **P0-4** | Build clean splits: (a) Real-IAD / Variety with official train/test kept apart, or a documented image-level split for supervised training; (b) product-disjoint validation for epoch choice; (c) a frozen test list (VisA, MPDD, BTAD, AD2, Variety official test) evaluated once | Removes test-set selection and contamination | Split files + a written evaluation protocol | Datasets downloaded (VisA and MPDD are not on disk) | 1 week |
| **P0-5** | Re-measure noise: 5 seeds of the final recipe; report std; drop every claim below 2 σ | Seed noise equals most claimed effects | Error bars for all headline numbers | P0-2, P0-4 | ~40 GPU-h |
| **P0-6** | Handle unmasked anomalous images in the pooled trainer (`is_segmented`) | Currently teaches defect pixels as normal; prerequisite for any mixed-supervision claim | Correct loss masking; parity test | P0-2 | 2 days |
| **P1-1** | Clean headline evaluation of the final model on VisA, MPDD, BTAD, AD2 and MVTec (disclosed as a development set), full metric set, native protocol | The paper's main table | Table 1 | P0-4, P0-5 | 1 week |
| **P1-2** | Run zero-shot baselines with released weights on the same images (AnomalyCLIP, AdaCLIP, AA-CLIP, AnomalyVFM); ResAD 4-shot as a reference-based row | Reviewers will ask for exactly this comparison | Baseline rows + latency / parameter columns | P0-4 | 1–2 weeks |
| **P1-3** | Controlled ablation ladder from original SSN to the final model (matrix #3), 3 seeds each | Isolates what the backbone, the readout and the losses each contribute | Table 2 | P0-5 | ~120 GPU-h |
| **P1-4** | Threshold-generalisation study (matrix #9) | The differentiating analysis | Figure + table for direction E | P1-1 | 1 week |
| **P1-5** | Logged efficiency benchmark (matrix #11) | Backs the efficiency claim, which is currently doc-only | Table 3 | — | 2 days |
| **P1-6** | Seen-category evaluation under a clean image-level split | Supplies the missing setting-B evidence | One table row per dataset | P0-4 | ~20 GPU-h |
| **P2-1** | Class-count scaling curves (matrix #2) with WRN vs DINOv3 and abs vs contrast | Turns the paper into a study of interference | Scaling figure | P0-4 | ~150 GPU-h |
| **P2-2** | Label-fraction / mixed-supervision curves (matrix #8) | Extends SSN's regime claim to many categories | Curve + table | P0-6 | ~100 GPU-h |
| **P2-3** | Multi-class normal-only comparison with UniAD, Dinomaly, CRAS on MVTec, VisA, Real-IAD | Needed for any "unified multi-class" claim | Table in the UniAD protocol | P0-3 positive | 3–4 weeks |
| **P2-4** | DINOv2 vs DINOv3, ViT-S vs ViT-B, layer and aggregation ablations (matrix #5, #6) | Supports the foundation-model angle | Ablation tables | P1-3 | ~100 GPU-h |
| **P3-1** | LoRA / partial unfreezing (matrix #4) | Interesting; risky with two imaging rigs | Seen-vs-unseen trade-off | P1-3 | 1–2 weeks |
| **P3-2** | CLS recentering, prototype tokens, confidence-weighted loss done properly | Possible accuracy gains | Optional rows | — | open |
| **P3-3** | Logical anomalies (LOCO ≈ 0.5–0.6) and unseen-rig robustness (AD2 0.615) | Honest limitation section; future work | Failure analysis | P1-1 | open |

**Timeline to ICIP 2027 (assuming the 31 Mar 2027 date holds)**

| Milestone | Window | Exit criterion |
|---|---|---|
| Repository validation | 16 Nov – 30 Nov 2026 | P0-2, P0-6 done; X12b reproduced within noise from a tagged commit |
| Research-gap confirmation | 23 Nov – 11 Dec 2026 | P0-1 decided; P0-3 pilot table; setting and title frozen |
| Clean protocol | 30 Nov – 18 Dec 2026 | P0-4 splits and frozen test list; VisA / MPDD on disk |
| Baseline reproduction | 14 Dec 2026 – 15 Jan 2027 | P1-2 baseline rows; original SSN on VisA |
| Method consolidation | 4 Jan – 22 Jan 2027 | Final recipe fixed using validation only; P0-5 error bars |
| Experiments | 18 Jan – 19 Feb 2027 | P1-1, P1-4, P1-5, P1-6 complete |
| Ablation studies | 1 Feb – 5 Mar 2027 | P1-3 complete; P2-1 if compute allows |
| Paper writing | 15 Feb – 15 Mar 2027 | Full draft with all tables |
| Internal review | 15 Mar – 24 Mar 2027 | Hostile read-through; every number traced to a log |
| Submission | by 31 Mar 2027 | Submitted; code and split files packaged |

If the pilot (P0-3) is positive and you choose the multi-class route, P2-1 and P2-3 become P1 and the realistic target moves to BMVC 2027.

---

## 15. Risks and Missing Information

**Risks**

| Risk | Likelihood | Consequence | Mitigation |
|---|---|---|---|
| Reviewers reject the setting as mislabelled | High if the title is kept | Desk-level dismissal by multi-class AD reviewers | Rename the setting; compare against the right family |
| Clean test sets give lower numbers than MVTec | Medium–high (MVTec was selected on) | Weaker headline | Report honestly; lean on efficiency and operating-point analysis |
| Multi-class normal-only pilot collapses | Medium–high (SimpleNet 53.7 at 160 classes; SSN 71.9 on Real-IAD multi-class) | Route B needs a method fix, not just a study | Decide by 11 Dec; fall back to route F+E |
| Effects vanish under 5 seeds | Medium | Fewer claimable ablations | Pre-register thresholds; claim only > 2 σ |
| Training on Real-IAD / Variety *test* images is seen as leakage | High if not handled | Credibility | Clean splits (P0-4); state the protocol explicitly |
| Concurrent work (AnomalyVFM, Dinomaly2, CRAS, DINOv3 zero-shot papers) | High | Narrower novelty | Position on efficiency + calibration, not on DINOv3 |
| ICIP date or format changes | Medium | Schedule | Track the conference site; keep a workshop alternative |
| Single shared 16 GB GPU | Medium | Seed and baseline budget | Prioritise P0-5 and P1-3; Dinomaly on Real-IAD may need borrowed compute |

**Missing information**

- No git history; the order and rationale of changes are known only from prose notes.
- VisA is a broken symlink (the copy it points to, under a SubspaceAD project, is not reachable from this server); MPDD is absent; no standard-protocol Real-IAD result.
- GPU memory figures, a logged FPS benchmark, per-epoch training cost.
- The count of unmasked anomalous training images (3,235 appears only in notes).
- Whether dataset licences (Real-IAD, Real-IAD Variety) permit the supervised use of test images in a publication.
- COPE full text; UniLEAD's workshop name; final venues of CRAS, Dinomaly2, INP-Former++.
- ICIP 2027 page limit and review policy; BMVC 2027, ICCV 2027 and CVPR 2028 deadlines.

---

## 16. Questions That Require Your Confirmation

1. **Setting.** Is the paper about (a) one supervised model for many products including unseen ones — what the repo does — or (b) normal-only multi-class AD in the UniAD/Dinomaly sense — what the title says? This is the decision everything else waits on.
2. **Supervision.** Are you willing to present the method as supervised (real defect masks)? If not, all main experiments must be redone normal-only.
3. **Earlier decision on references.** Project notes record a decision to stay strictly no-reference. Does that hold for the paper, given that the deployed threshold already uses 20–60 good images per product?
4. **Codebase.** May the research repository be put under git and the issues in P0-2 / P0-6 fixed? (Nothing was changed in this audit.)
5. **Compute.** Is only the shared 16 GB GPU available until March? Roughly 300–500 GPU-hours are needed for P0–P1.
6. **Data.** Where is the VisA copy that `datasets/visa` used to point to, and can VisA, MPDD and BTAD be placed on the server?
7. **Authorship and constraints.** Are there co-authors, or constraints on publishing the calibration tooling?
8. **Target.** Is a 5–6 page ICIP paper acceptable, or do you want the longer BMVC-style study even if it means a later deadline?
9. **MVTec.** Do you accept reporting MVTec as a development set, with the selection history disclosed, and basing claims on other benchmarks?

---

## TOP 5 highest-impact actions

1. **Fix the claim before the experiments.** Choose the setting (Q1). On current evidence the defensible paper is "supervised universal defect detection with a product-invariant readout", not "unified multi-class AD".
2. **Run the two-week multi-class pilot on MVTec-15** (per-category vs joint × WRN vs DINOv3, 3 seeds). It is cheap and decides whether the original title can survive.
3. **Create an untouched evaluation suite and use it once:** VisA, MPDD, BTAD, AD2 and official-split Real-IAD/Variety, with product- and image-disjoint validation for every selection step.
4. **Put the code under version control and re-establish the headline with 5 seeds.** Until then, treat any difference below ≈ 0.02 image AUROC as noise.
5. **Run the right baselines on the same images:** AnomalyCLIP / AdaCLIP / AA-CLIP / AnomalyVFM for unseen products (plus Dinomaly / UniAD / CRAS if the multi-class route is chosen), with a logged latency and parameter comparison — that table is where the project's real advantage will show.

---

## Appendix A — Complete experiment tables with sources

Metric order: image AUROC / pixel AUROC / AUPRO / pixel AP. Paths are relative to the audited repo. `fpC_X` = `audit/fp_operating_point_C_X.log`. Numbers were extracted from raw logs and CSVs by a read-only pass; rows marked † were re-read directly. "seen-val" = the 20 "val" categories of `split_160_all.json`, which are in the training set — these are training-data numbers and must not be reported.

### A.1 Original SSN, per-category (config `configs/mvtec.yaml`: WRN50 layer2+3, 256², seed 42, 300 epochs)

| Setup | Train / eval | I / P / AUPRO / AP | Status | Source |
|---|---|---|---|---|
| `superSimpleNet` | MVTec-15, one model per category | 0.9754 / 0.9749 / 0.9110 / 0.4961 | Complete; no weights kept | `results/superSimpleNet/mvtec/1/avg.csv:2` |
| same | MVTec LOCO-5 | 0.8186 / 0.7757 / 0.6885 / 0.3164 | Complete | `results/superSimpleNet/mvtec_loco/1/avg.csv:2` |
| same | MVTec AD 2, can + fabric only | 0.5930 / 0.6379 / 0.2982 / 0.0160 | Partial | `results/superSimpleNet/mvtec_ad2/1/avg.csv:2` |
| `superSimpleNet_buggy_run_2026-08-11` | MVTec-15 | 0.7630 / 0.6794 / 0.4121 / 0.0000 | Invalid (pre-fix) | its `mvtec/1/avg.csv:2` |
| `ssn_dinov3_ns0.015` / `0.204` / `0.408` / `0.816` | MVTec bottle only, ConvNeXt-B DINOv3 @256 | 0.8952 / 0.5603 / 0.1519 / 0.0613 · 0.9984 / 0.9733 / 0.8979 / 0.6036 · 0.9976 / 0.9738 / 0.8982 / 0.5984 · 0.9373 / 0.9721 / 0.8912 / 0.5877 | Single category | `results/ssn_dinov3_ns*/mvtec/1/last.csv:2` |
| `superSimpleNet_dinov3` (`configs/mvtec_dinov3.yaml`) | MVTec-15 per category | — | Never run | no results dir |

WRN50 per-category image AUROC (`results/superSimpleNet/mvtec/1/last.csv:2-16`): screw 0.7914, pill 0.9793, capsule 0.9880, carpet 0.9767, grid 0.9992, tile 0.9874, wood 0.9895, zipper 0.9950, cable 0.9835, toothbrush 0.9472, transistor 0.9996, metal_nut 0.9946, bottle 1.0000, hazelnut 0.9989, leather 1.0000.

### A.2 Real-IAD-30 development runs (train 25 products, 63,719 images, real masks, seed 42, 4 epochs; eval on 5 held-out products with `tools/eval_fewshot.py`, and MVTec zero-reference)

| Setup | Backbone, layers, res | Held-out-5 I / P / AUPRO / AP | MVTec 0-ref I / P / AUPRO / AP | Source |
|---|---|---|---|---|
| `ssn_dinov3_noref_realiad` (B0) | ConvNeXt-B [1,2] 256 | 0.8050 / 0.9301 / 0.8770 / 0.2623 | — | `logs/eval_dinov3_noref.log:18` |
| `ssn_dinov3_noref_mixed` (B1) | same | 0.8183 / 0.9499 / 0.9203 / 0.2925 | — | `logs/eval_dinov3_noref_mixed.log:19` |
| `…_mixed_rms` (B2) | same | 0.8320 / 0.9347 / 0.9154 / 0.2865 | — | `logs/eval_dinov3_noref_mixed_rms.log:18` |
| `…_clsadapt` (B3) | same | 0.8308 / 0.9360 / 0.9171 / 0.2929 | — | `logs/eval_b3_clsadapt.log:19` |
| `…_b4_bottleneck384` (B4) | same, adaptor 384 | 0.8292 / 0.9351 / 0.9095 / 0.2847 | 0.8811 / 0.8933 / 0.8486 / 0.3655 | `logs/eval_b4_bottleneck384.log:19`; `audit/mvtec_transfer_arch_compare.log:76` |
| `ssn_e1_vits512` (E1) | ViT-S [8,11] 512 | 0.8783 / 0.9507 / 0.9330 / 0.3519 | 0.9333 / 0.8969 / 0.8773 / 0.4198 | `logs/eval_e1_vits512.log:18`; `…arch_compare.log:68` |
| `ssn_e2_convnext512` (E2) | ConvNeXt-B [2,3] 512 | 0.8972 / 0.9637 / 0.9489 / 0.3592 | 0.8851 / 0.9035 / 0.8708 / 0.4061 | `logs/e2_full.log:77`; `…arch_compare.log:45` |
| `ssn_e6_vits_layernorm` (E6) | ViT-S [8,11] 512, per-layer norm | 0.8696 / 0.9665 / 0.9417 / 0.3048 | 0.9081 / 0.8964 / 0.8737 / 0.3956 | `logs/e6_only.log:43`; `…arch_compare.log:72` |
| `ssn_e7_vits_l610` (E7) | ViT-S [6,10] 512 | 0.8619 / 0.9645 / 0.9401 / 0.4029 | 0.9321 / 0.8905 / 0.8763 / 0.4266 | `logs/e7_e8.log:76`; `…arch_compare.log:64` |
| `ssn_e8_vits_perlin` (E8) | ViT-S [8,11] 512, Perlin σ 2.75 | 0.8213 / 0.9293 / 0.7075 / 0.2398 | — | `logs/e7_e8.log:149` |
| `realiad_e9_v2tiny_s1_256` | ConvNeXtV2-T [1] 256 | 0.7660 / 0.9310 / 0.8973 / 0.2693 | — | `logs/e9_e10.log:41` |
| `realiad_e10_dinov3tiny_s1_256` | ConvNeXt-T [1] 256 | 0.8034 / 0.9232 / 0.8828 / 0.2749 | — | `logs/e9_e10.log:111` |
| `realiad_e11_tiny_ep12` | same, 12 epochs | 0.7772 / 0.9265 / 0.8849 / 0.2579 | — | `logs/e11_13.log:161` |
| `realiad_e12_tiny_ad192` | same, adaptor 192 | 0.7907 / 0.9227 / 0.8840 / 0.2726 | — | `logs/e11_13.log:43` |
| `realiad_e13_tiny_l12_ln` (E13) | ConvNeXt-T [1,2] 256 | 0.8241 / 0.9702 / 0.9098 / 0.3379 | 0.7875 / 0.8818 / 0.8301 / 0.3296 | `logs/e11_13.log:97`; `…arch_compare.log:18` |
| `realiad_e14_tiny_gn_attn` | same + GN / attention head | 0.8194 / 0.9587 / 0.9074 / 0.3349 | — | `logs/chain.log:45`. Reported as an invalid ablation: the attention parameters are not returned by `Discriminator.get_params()` (`supersimplenet.py:419-424`), so they were never optimised |
| `ssn_wrn50_noref_realiad` | WRN50 256 | 0.7740 / 0.9336 / 0.8486 / 0.2376 | 0.7333 / 0.8531 / 0.7414 / 0.2976 | `logs/eval_wrn50_noref.log:18`; `…arch_compare.log:80` |
| `ssn_dinov3_residual_realiad` (uses K reference images) | ConvNeXt-B [1,2] 256 | K=8: 0.8651 / 0.9615 / 0.8677 / 0.2762; I at K=1/2/4: 0.7725 / 0.8366 / 0.8446 | — | `logs/eval_dinov3_residual.log:19`; `logs/eval_dinov3_residual_k1_k2_k4.log:17,28,39` |
| `ssn_residual_realiad` (WRN50, residual) | WRN50 256 | K=8: 0.8378 / 0.9269 / 0.9018 / 0.3216 | — | `logs/eval_residual_realiad_k4_k8.log:26` |
| Training-free NN floor | WRN50 256 | K=8: 0.7997 / 0.9678 / 0.8210 / 0.2763 | — | `logs/eval_floor_realiad_k4_k8.log:25` |
| `l5o_e13_fold1..5` | ConvNeXt-T [1,2] 256 | I per fold: 0.8062 / 0.7363 / 0.6785 / 0.7122 / 0.7359 | — | `logs/l5o_e13.log:40,82,125,167`; `logs/chain.log:175` |
| `e2_fold2` | ConvNeXt-B [2,3] 512 | 0.8055 / 0.9441 / 0.8926 / 0.1876 | — | `logs/e2_fold2.log:30` |

Cross-domain Real-IAD → Variety val-20: E13 I 0.6238, E7 I 0.6648 (`audit/crossdomain_variety_val20.log:3,6`). Configs never run: `realiad_e3_convnext512_grid128`, `realiad_e5_convnext_layernorm`, `realiad_e7_vits_layers610`, `variety_e7_ss_val`, `x16_ep16` (killed in epoch 1).

### A.3 Real-IAD Variety 120 / 20 / 20 (clean product split; 148,235 training images; ViT-S [6,10] @512 unless noted; epoch 4)

| Setup | Variant | val-20 | TEST-20 | MVTec 0-ref | Source |
|---|---|---|---|---|---|
| `variety_e13_val` | ConvNeXt-T [1,2] 256 | 0.7514 / 0.9234 / 0.7395 / 0.4059 | 0.8053 / 0.8830 / 0.7475 / 0.4031 | 0.7698 / 0.8801 / 0.7837 / 0.2864 | `logs/variety_val4.log:12`; `logs/variety_TEST.log:34`; `audit/mvtec_transfer_variety_e13.log:59` |
| `variety_e7_val` | baseline | 0.8120 / 0.9203 / 0.7784 / 0.4730 | 0.8434 / 0.8830 / 0.7900 / 0.4749 | 0.8571 / 0.8706 / 0.7856 / 0.3525 | `logs/p1_e7_variety.log:160-169,192`; `logs/variety_e7_TEST.log:34` |
| `variety_e7_256_val` | 256² | 0.7724 / 0.9183 / 0.7288 / 0.3835 | — | 0.8216 / 0.8788 / 0.7735 / 0.3229 | `logs/vits256.log:164,187` |
| `variety_e7_384_val` | 384² | 0.7930 / 0.9184 / 0.7518 / 0.4157 | — | 0.8503 / 0.8781 / 0.7949 / 0.3325 | `logs/audit_res_sweep.log:169,187` |
| `variety_e7_geo_val` | + geometric synthetic defects | 0.8113 / 0.9272 / 0.7691 / 0.4497 | — | 0.8591 / 0.8693 / 0.7627 / 0.3128 | `logs/p3_e7_geo.log:36,39,53` |
| `variety_e7_cal_val` | contrast score + balance + variance loss | 0.7983 / 0.9229 / 0.7746 / 0.4723 | — | 0.8532 / 0.8797 / 0.8165 / 0.3780 | `logs/cal.log:35,53` |
| `variety_e7_cal2_val` | + flat-map loss + augmentation | 0.7978 / 0.9177 / 0.7697 / 0.4795 | 0.8357 / 0.8784 / 0.7847 / 0.4817 | 0.8622 / 0.8825 / 0.8138 / 0.3766 | `logs/cal2.log:36,54`; `logs/final_TEST_cal2.log:34` |
| `variety_e7_cal2_seed7` | same, seed 7 | — | — | 0.8810 / 0.8918 / 0.8172 / 0.3923 | `logs/seed7.log:31` |
| `variety_e7_dual_val` | dual backbone | 0.8076 / 0.9181 / 0.7730 / 0.4687 | — | 0.8573 / 0.8472 / 0.7434 / 0.2796 | `logs/dual.log:35,53` |
| `variety_e7_hyb_val` | hybrid score | 0.8055 / 0.9197 / 0.7778 / 0.4759 | — | 0.8561 / 0.8713 / 0.7879 / 0.3531 | `logs/ss.log:34,52` |

Note that on the clean TEST-20 split the calibrated recipe (0.8357) is not better than the plain baseline (0.8434) on image AUROC; its claimed benefit is on thresholded operating points.

### A.4 190-category runs (348,480 images†, ViT-S [6,10] @512, 4 epochs, epoch 4)

| Setup | Change, seed | MVTec 0-ref I / P / AUPRO / AP (min category I) | LOCO I | C-score recall @ FPR, 3σ / 5σ | Source |
|---|---|---|---|---|---|
| `variety160_cal2` | Variety-160 only (197,670 img), s42 | 0.8780 / 0.8937 / 0.8426 / 0.3990 (0.5827) | 0.5846 | — | `logs/v160.log:216-220` |
| `v160_riad30_cal2` | + Real-IAD-30 capped (256,499 img), s42 | 0.9075 / 0.8914 / 0.8848 / 0.4826 (0.6032) | 0.5693 | — | `logs/v160_riad30.log:218,227` |
| `full350k_cal2` | all normals, s42 | 0.9025 / 0.8941 / 0.8834 / 0.4608 (0.7362) | 0.5780 | 0.578 @ 0.024 / 0.463 @ 0.004 | `logs/full350k.log:179-184†,217,226`; `fpC_full350k:192-193` |
| `x1_maskfix_cal2` | mask max-pool, s42 | 0.8995 / 0.8980 / 0.8890 / 0.4501 (0.7182) | 0.6004 | 0.581 @ 0.030 / 0.464 @ 0.006 | `logs/x1_maskfix.log:48,57`; `fpC_x1:191-192` |
| `x1_maskfix_cal2_seed7` (X9) | same, s7 | 0.9083 / 0.8930 / 0.8811 / 0.4435 (0.6622) | 0.5923 | 0.595 @ 0.011 / 0.465 @ 0.004 | `logs/x9_seed7.log:48,57`; `fpC_x9:192-193` |
| `x10_norms_off` | no RMS norm, s7 | 0.9070 / 0.8907 / 0.8789 / 0.4376 (0.6944) | 0.6142 | 0.556 @ 0.024 / 0.441 @ 0.004 | `logs/x10_norms_off.log:48,57`; `fpC_x10:192-193` |
| `x11_original_baseline` | WRN50 @256, abs score, Perlin, s7 | 0.7935 / 0.8463 / 0.7228 / 0.2721 (0.4404) | 0.5029 | 0.354 @ 0.026 / 0.267 @ 0.004 | `logs/x11_original.log:48,57`; `fpC_x11:191-192` |
| `x12a_noise0.72` | X9 + Perlin, actual σ 0.015†, s7 | 0.9013 / 0.9071 / 0.8873 / 0.5044† (0.6916) | — | 0.631 @ 0.019 / 0.485 @ 0.013 | `logs/x12_noise_sweep.log:3,33`; `fpC_x12a_noise0.72:192-193` |
| `x12b_noise1.20` | identical config, s7 | 0.9086 / 0.9110 / 0.8896 / 0.5048† (0.6628) | — | 0.640 @ 0.019 / 0.498 @ 0.013 | `logs/x12_noise_sweep.log:50,81`; `fpC_x12b_noise1.20:192-193` |
| `x12c_noise1.67` | identical config, s7 | 0.9157 / 0.9057 / 0.8866 / 0.4922† (0.6992) | — | 0.626 @ 0.019 / 0.483 @ 0.013 | `logs/x12_noise_sweep.log:98,128`; `fpC_x12c:192-193` |
| `x13_final` | x12 without RMS norm, s7 | 0.8904 / 0.9115 / 0.8894 / 0.4897 (0.6691) | — | 0.616 @ 0.019 / 0.469 @ 0.011 | `logs/x13_final.log:34,44`; `fpC_x13:191-192` |
| `x14_realnoise1.20` | σ really 1.2, s7 | 0.9097 / 0.8869 / 0.8542 / 0.4610 (0.6735) | — | 0.638 @ 0.013 / 0.506 @ 0.002 | `logs/x14_realnoise.log:3,34,44`; `fpC_x14:192-193` |
| `x15_no_extra_losses` | x12 without the 3 added losses, s7 | 0.8967 / 0.9068 / 0.8892 / 0.4871 (0.6354) | — | 0.630 @ 0.021 / 0.448 @ 0.011 | `logs/x15_eval.log:2,25`; `fpC_x15:191-192` |

MVTec AD 2, 8 categories, X9 zero-reference: 0.6148 / 0.7977 / 0.4654 / 0.0870 (`logs/ad2_acceptance_seed7.log:47`).

### A.5 x60–x70 (same data, seed 7; MVTec test evaluated after every epoch† — `run_x61_watch.sh:23-25`)

| Setup | Config facts | Epochs | MVTec I range (best epoch) | Candidate reported | Source |
|---|---|---|---|---|---|
| `x60_noise0.025` | [6,10], σ 0.025, 60 planned | 53 | none; seen-val only | — | stopped; `val.csv:2-54` |
| `x61_layers48` | [4,8], from scratch | 7 | 0.8567–0.8767 (ep2) | — | killed; `metrics.csv:1-7` |
| `x62_l48_warmstart` | [4,8], init x60 ep28 | 24 | 0.8830–0.9057 (ep2) | — | `metrics.csv:2-25` |
| `x63_l911_warmstart` | [9,11], init x60 ep28 | 25 | 0.8862–0.9048 (ep17) | ep23 0.9028 | `metrics.csv:2-26` |
| `x64_cls_hidden` (+`_p2`) | hidden layer in score head, only that head trained | 6 + 18 | 0.8999–0.9074; 0.8916–0.9098 | — | `metrics.csv` |
| `x65a_novar` / `x65b_nobal` / `x65c_noflat` | leave-one-loss-out on x64 | 2 each | 0.9043, 0.9014 / 0.9028, 0.9027 / 0.8963, 0.9012 | — | `audit/x65_evals/*.log`. `x65c` also lacks `cls_hidden` and the freeze, so it is not single-variable; all deltas are below the 0.014 replica spread |
| `x66_normvar_only` | [6,10], from scratch | 4 | 0.8939–0.9043 (ep1) | ep3: 0.8939 / 0.8856 / 0.8825 / 0.5107 | `logs/eval_cand_x66_ep3_mvtec.log:74` |
| `x67_abs_hidden` | abs score, frozen except score head | 24 | 0.8931–0.9039 | — | `metrics.csv:2-25` |
| `x68_noise0.3` | σ 0.3 | 4 | 0.9033–0.9117 (ep2) | ep2: 0.9117 / 0.8973 / 0.8832 / 0.5030 | `logs/eval_cand_x68_ep2_mvtec.log:75` |
| `x69_abs_fromscratch` | abs score, hidden layer, no added losses | 12 | 0.8480–0.9199 (ep1) | ep1: 0.9199 / 0.8995 / 0.8810 / 0.5003 | `logs/eval_cand_x69_ep1_mvtec.log:74` |
| `x70_nomargin` | x69 + `seg_margin: 5.0` | 4 | 0.8970–0.9296 (ep1)† | ep1: 0.9296 / 0.8869 / 0.8653 / 0.5023; ep4: 0.9044 / 0.8985 / 0.8712 / 0.5057 | `results/x70_nomargin/checkpoints/realiad_residual/1/metrics.csv` |

### A.6 x71–x77 (abs score + hidden layer; MVTec run once at epoch 4; epoch chosen on the contaminated seen-val)

| Setup | Change, seed | MVTec 0-ref I / P / AUPRO / AP (min I) | C 3σ / 5σ | Status / source |
|---|---|---|---|---|
| `x71_margin5_seed42` | x70 recipe, s42 | 0.8819 / 0.8902 / 0.8736 / 0.5089 (0.3654) | 0.548 @ 0.002 / 0.386 @ 0.000 | `logs/x71_mvtec_battery.log:2-3`; `fpC_x71_ep4:191-192` |
| `x72_margin5_imgbal` | + balanced image loss, s7 | 0.9009 / 0.8907 / 0.8636 / 0.4902 (0.6975) | 0.598 @ 0.006 / 0.424 @ 0.000 | `logs/x72_mvtec_battery.log:22-23` |
| `x73_margin5_imgbal_s42` | s42 | 0.8951 / 0.8893 / 0.8711 / 0.4981 (0.6219) | 0.599 @ 0.006 / 0.437 @ 0.000 | `logs/x73_mvtec_battery.log:3-4` |
| `x74_margin2_imgbal` | margin 2, s7 | 0.8771 / 0.9018 / 0.8802 / 0.4943 (0.7092) | 0.638 @ 0.017 / 0.486 @ 0.002 | `logs/x74_mvtec_battery.log:3-4` |
| `x75_margin2_imgbal_s42` | s42 | 0.8692 / 0.8956 / 0.8813 / 0.4992 (0.6746) | 0.635 @ 0.013 / 0.494 @ 0.002 | `logs/x75_mvtec_battery.log:3-4` |
| `x76_conf` | x74 + confidence channel, s7 | 0.8844 / 0.9058 / 0.8858 / 0.5095 (0.6867) | 0.660 @ 0.017 / 0.530 @ 0.009 | `logs/eval_x76_ep4_mvtec.log:74,76` |
| `x77_hyper` | x74 + hypersphere loss, s7 | 0.9091 / 0.9016 / 0.8768 / 0.4939 (0.6702) | 0.652 @ 0.015 / 0.493 @ 0.000 | **weights lost**† (`results/x77_hyper/.../README_WEIGHTS_LOST.txt`); `logs/eval_x77_ep4_mvtec.log:74,76` |
| `x77_s42` | s42 | 0.8801 / 0.8974 / 0.8777 / 0.4929 (0.6800) | 0.640 @ 0.006 / 0.491 @ 0.000 | `logs/eval_x77_s42_ep4_mvtec.log:74,76` |

### A.7 Seed and replica spread (MVTec mean image AUROC, epoch 4)

| Pair | Values | Absolute difference |
|---|---|---|
| `variety_e7_cal2_val` s42 vs s7 | 0.8622 vs 0.8810 | 0.019 |
| x1 s42 vs X9 s7 | 0.8995 vs 0.9083 | 0.009 |
| x12a / b / c (same config, same seed) | 0.9013 / 0.9086 / 0.9157 | range 0.014 |
| x70 s7 vs x71 s42 | 0.9044 vs 0.8819 (min category 0.701 vs 0.365) | 0.023 |
| x72 s7 vs x73 s42 | 0.9009 vs 0.8951 | 0.006 |
| x74 s7 vs x75 s42 | 0.8771 vs 0.8692 | 0.008 |
| x77 s7 vs s42 | 0.9091 vs 0.8801 | 0.029 |

### A.8 Discrepancies between prose documents and raw artifacts

1. The "X12 noise sweep" is three runs of one configuration; the yaml files have no `noise_std` key and the logs print 0.015†.
2. `x13_final` seen-val was scored with a config whose `feature_norm` differs from the one it trained with (`run_x13_final.sh:13,15`); its MVTec number used its own config.
3. "X13 without RMS is worse by 0.018" (`research/08:64`) is a single-run difference inside seed noise.
4. The headline 0.932 MVTec figure in `audit/README.md:13-14` belongs to the 25-product Real-IAD model, not to the 348k family.
5. Config header says 350,000 images; the log says 348,480†.
6. Several numbers in `research/08` exist only there (X12b per-category values, most "@FPR 0" k-sweep values, score-spread values). They are recomputable from `audit/out/mvtec_scores_C_*.csv`.
7. `x69_abs_p2.yaml` reuses the `setup_name` of `x69_abs_fromscratch`; the final `weights.pt` there is the continuation's.
8. Latency "10.7 ms / 93 FPS" names an RTX 5060 Ti in `audit/FINAL-VERIFICATION.md:76,118`; project notes names a 5070 Ti; the server reports a 5060 Ti.
