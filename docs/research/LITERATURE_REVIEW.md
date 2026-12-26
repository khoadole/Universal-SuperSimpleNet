# Literature review: one threshold for unseen products, category cross-fitting

Date: 2026-12-26. Web sources only. Bibliography: `references_candidates.bib` (50 entries; bib keys are in brackets below).
"OOF" = out-of-fold: a score given to a category by a head that never trained on that category.

## 1. Verdict on novelty

**Partly novel. The application looks open; neither half of the mechanism is new.**

- In the searches listed in section 6, I found no paper that trains K supervised anomaly heads, each blind to a fold of
  *product categories*, and uses the pooled OOF scores to fit an image-score calibrator and to choose one shared threshold.
  That is "not found", not "does not exist".
- **The problem is already published.** CMRC (Dec 2026) states that source-chosen thresholds fail on unseen targets even when
  AUROC is high, and it reports the loss for six methods. We cannot present this as our discovery.
- **Leaving groups out to set a threshold or fit a second stage is already published**, in intrusion detection, continual
  learning, multi-study statistics and wearable sensing. A reviewer can fairly call the method "grouped cross-validated calibration".
- What remains for us: a clean transfer of the idea to supervised, reference-free industrial inspection, plus evidence that
  OOF categories set the threshold better than (i) held-out images of seen categories and (ii) one held-out category split.
  If that gain is small, there is no method paper left, only a benchmark or analysis paper.

### The five closest works

| # | Work | What it already does | What it does not do |
|---|---|---|---|
| 1 | **CMRC** [fang2027cmrc], Neurocomputing, [2612.16016](https://arxiv.org/abs/2612.16016) | Same problem, same deployment rule. Picks the F1-best threshold on source data and applies it unchanged to unseen datasets ("Untuned-F1"). Also tests a 95% source-specificity threshold. No target references. | Its source validation split is **stratified by category**, so the threshold comes from images of *seen* categories. Fixes drift by changing the representation (CLIP), not by OOF evidence. This is our clearest opening. |
| 2 | **CRESS**, "How Many Categories Are Enough?" [thai2026cress], [2610.00236](https://arxiv.org/abs/2610.00236) | Industrial AD. Splits source *categories* into reference / proposal / certification sets to choose a threshold for a new category. Shows the category, not the image, is the statistical unit. | Needs k normal target images. Unsupervised PCA scorer, no trained head, one split rather than rotation, no calibrator. Its category-level certificate returned a zero threshold in all 960 configurations. |
| 3 | **Leave-one-class-out thresholds**: Ejilemele & Mendez-Mendez [ejilemele2023threshold], [2309.02551](https://arxiv.org/abs/2309.02551); SiamXBERT [ali2026siamxbert], [2602.12183](https://arxiv.org/abs/2602.12183) | The threshold half of our idea. Each known class in turn plays "unknown", is scored by models that did not see it, and the per-class best thresholds are averaged. | Novelty or attack detection, not product inspection. They average thresholds instead of pooling OOF scores, and fit no calibrator. |
| 4 | **Cross-study stacking**: Ren et al. [ren2025multistudycv], [2007.12807](https://arxiv.org/abs/2007.12807), extending Patil & Parmigiani [patil2018multistudy] | The calibrator half, in general form. Treats each study as a fold and fits second-stage weights on out-of-study predictions, aimed at *unseen studies*. Includes theory. | Learns ensemble weights for regression. No anomaly scores and no threshold. |
| 5 | **Person-fold cross-fitting**: Jarboui [jarboui2026person], [2612.08719](https://arxiv.org/abs/2612.08719) | Closest full pipeline: five folds of *persons*, OOF scores, one threshold from the pooled OOF scores, one final model refitted on everyone, then frozen use on an external dataset. | Heart-rate intervals. States that its coverage is only empirical, because the refit breaks the guarantee. That caveat applies to us too. |

Very near misses, which should also be cited:
- **Nikolaidis et al.** [nikolaidis2026bav], [2605.13730](https://arxiv.org/abs/2605.13730): Platt scaling on OOF scores, then an F1-best threshold on
  the calibrated OOF scores. Exactly our steps (a) and (b), but folds are patients from one population (N = 90), not unseen domains.
- **Gong et al., ICCV 2021** [gong2021calibdg], [2104.00742](https://arxiv.org/abs/2104.00742): calibrates on several domains the classifier did not train on, then
  tests on another unseen domain. This is our step (a) with a single split.
- **Chao et al., ECCV 2016** [chao2016gzsl], [1605.04253](https://arxiv.org/abs/1605.04253): five class-disjoint folds with "pseudo-unseen classes", used to tune
  generalized zero-shot classifiers whose seen/unseen scores are offset.
- **Unify95**, Oracle patent [US12493830B2](https://patents.google.com/patent/US12493830B2/en): averages per-dataset thresholds into one "universal anomaly
  threshold" for new unlabeled datasets. Tabular data; no leave-one-dataset-out step found (section 6).

## 2. Novelty matrix

"Blind" = the scorer never trained on the group that supplies the calibration or threshold evidence.

| Work | Domain | Target normals needed | Evidence blind to group | Rotates over folds | Fits score calibrator on it | Sets threshold on it | One fixed threshold tested on unseen groups |
|---|---|---|---|---|---|---|---|
| **Our idea** | Industrial images | No | Yes | Yes | Yes | Yes | Yes |
| CMRC | Industrial + medical images | No | **No** (seen categories) | No | No | Source validation | **Yes** (per target dataset) |
| CRESS | Industrial images | **Yes** (k-shot) | Yes | No, one split per target | No (rank map) | Yes | Yes |
| Ejilemele & Mendez-Mendez | Small image sets | No | Yes | Yes | No | Yes (averaged) | Yes (new classes) |
| SiamXBERT | Network traffic | No | Yes | Yes | No | Yes (averaged) | Yes (new attacks) |
| Ren et al. | Tabular | No | Yes | Yes | Ensemble weights | No | No |
| Jarboui | Wearables | No | Yes | Yes | Error scale | Yes (pooled) | Yes (external data) |
| Nikolaidis et al. | Echo video | No | By patient only | Yes | **Yes** (Platt) | **Yes** | No unseen domain |
| Gong et al. | Natural images | No | Yes | No | Yes (temperature) | No | No |
| CADA | Industrial images | Trains on their normals | No | No | Yes (regressor) | No (AUROC/AP) | No, categories seen |
| HierCore | Industrial images | Trains on their normals | No | No | Cluster thresholds | Oracle, on test | No, categories seen |
| Roy et al. | Network, health | No | Episodic | Episodic | Head + temperature | Pooled validation | Yes (new anomaly classes) |
| DACO / DCASE Task 2 | Machine sound | **Yes** | Leave-one-out clips | Clips, not machines | Yes (quantile) | No | One threshold across two domains within a machine |

## 3. Notes per paper

Unless stated, "F1-max" means the threshold is chosen on test labels, so it is an oracle and not a deployable result.

### 3.1 Backbone and detectors in our family

**SimpleNet** [liu2023simplenet] — Liu, Zhou, Xu, Wang. CVPR 2023. https://arxiv.org/abs/2303.15140
- *SimpleNet: A Simple Network for Image Anomaly Detection and Localization*. Zhikang Liu, Yiming Zhou, Yuansheng Xu, Zilei Wang.
- Supervision: normal images plus synthetic feature noise. Test categories are seen. No separate reference set at test time.
- Threshold: AUROC only. The qualitative masks use an F1-based threshold **per sub-class**. No shared threshold, no calibration.
- Limits for us: one-class setting; no cross-category test.

**SuperSimpleNet** [rolih2024supersimplenet] — Rolih, Fučka, Skočaj. ICPR 2024. https://arxiv.org/abs/2408.03143
- *SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection*. Blaž Rolih, Matic Fučka, Danijel Skočaj.
- Supervision: unsupervised, or supervised with real masks. Categories are seen. No references.
- Threshold: AUROC, AP and AUPRO; no deployed threshold and no calibration.
- Limits for us: supervised tests are on KSDD2 and SensumSODF, not on transfer to new products. It is our direct ancestor.

**SuperSimpleNet, journal version** [rolih2025nolabel] — "No Label Left Behind". J. Intelligent Manufacturing, 2025 online. https://arxiv.org/abs/2508.19060
- *No label left behind: a unified surface defect detection model for all supervision regimes*. Blaž Rolih, Matic Fučka, Danijel Skočaj.
- Adds weak and mixed supervision and a better classification head. Categories are seen.
- Metrics: AUROC and AUPRO on SensumSODF; detection and localization AP on KSDD2. No calibration.
- "Threshold" appears only for building synthetic (Perlin) masks. No decision threshold and no cross-category shared-threshold test.

**DINOv3** [simeoni2025dinov3] — Siméoni et al. arXiv 2025. https://arxiv.org/abs/2508.10104
- *DINOv3*. Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, and 23 more (full list in the .bib).
- Self-supervised backbone, no labels. It has no inspection experiment, so the threshold and reference fields do not apply.
- A text search for "anomal", "defect" and "industrial" returned nothing.
- Use it only as the source of features, not as evidence about inspection.

### 3.2 Multi-class models (categories seen in training)

**UniAD** [you2022uniad] — You et al. NeurIPS 2022. https://arxiv.org/abs/2206.03687
- *A Unified Model for Multi-Class Anomaly Detection*. Zhiyuan You, Lei Cui, Yujun Shen, Kai Yang, Xin Lu, Yu Zheng, Xinyi Le.
- Normal images only. One model for all categories, but results are reported per category with AUROC.
- Needs normal images of every category it will test, but no separate reference set.
- No shared threshold and no calibration. Limits: "unified" means one *model*, not one *threshold*. CADA makes this criticism explicitly.

**Dinomaly** [guo2025dinomaly] — Guo et al. CVPR 2025. https://arxiv.org/abs/2405.14325
- *Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection*. Jia Guo, Shuai Lu, Weihang Zhang, Fang Chen, Huiqi Li, Hongen Liao.
- Normal images only; seen categories; no separate reference set.
- Metrics include F1-max on test labels. No calibration and no shared fixed threshold.
- Limits for us: ADNet reports the largest transfer loss for it among five methods (section 3.5).

**CADA** [guo2024cada] — Guo, Han, Lu, Zhang, Li. arXiv only, 2024. https://arxiv.org/abs/2404.00724
- *Absolute-Unified Multi-Class Anomaly Detection via Class-Agnostic Distribution Alignment*. Jia Guo, Haonan Han, Shuai Lu, Weihang Zhang, Huiqi Li.
- Names our symptom: "different objects have mismatched anomaly score distributions". Defines "absolute-unified" testing, with all classes pooled.
- Mechanism: a small regressor predicts each image's normal-score mean and maximum, then rescales the anomaly map. No class labels or references at test.
- Result: pooled image AUROC for RevDist on MVTec AD rises from 85.0 to 98.0.
- Limits for us: categories are seen, and it reports AUROC/AP, never a fixed threshold. **A CADA-style normalizer is a required baseline.**

**HierCore** [heo2026hiercore] — Heo, Kang. Neurocomputing 2026. https://arxiv.org/abs/2508.02477
- *Multi-class image anomaly detection for practical applications: Requirements and robust solutions*. Jaehyuk Heo, Pilsung Kang.
- Separates class-specific from single-threshold evaluation, and measures the drop. On BTAD, UniAD falls from 93.1 to 81.0 F1.
- The single threshold is the F1 optimum **on the test data**, so it is an oracle.
- Mechanism: semantic clusters of normal images with a memory bank and threshold per cluster. Limits: categories are seen; needs their normal images.

### 3.3 Zero-shot and few-shot detectors (categories unseen)

**WinCLIP** [jeong2023winclip] — Jeong et al. CVPR 2023. https://arxiv.org/abs/2303.14814
- *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. Jongheon Jeong, Yang Zou, Taewan Kim, Dongqing Zhang, Avinash Ravichandran, Onkar Dabeer.
- No training on defects. The zero-shot mode needs no references; the few-shot mode uses a few normal images of the target. Test categories are unseen.
- Threshold: F1-max on test labels. No calibration and no shared fixed threshold.
- Limits for us: depends on text prompts and does not use real defect masks.

**AnomalyCLIP** [zhou2024anomalyclip] — Zhou, Pang, Tian, He, Chen. ICLR 2024. https://arxiv.org/abs/2310.18961
- *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*. Qihang Zhou, Guansong Pang, Yu Tian, Shibo He, Jiming Chen.
- Trained on an auxiliary dataset with masks, tested on other datasets, no references.
- The released test code computes AUROC/AP per class and averages them. No fixed threshold.

**AdaCLIP** [cao2024adaclip] — Cao et al. ECCV 2024. https://arxiv.org/abs/2407.15795
- *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection*. Yunkang Cao, Jiangning Zhang, Luca Frittoli, Yuqi Cheng, Weiming Shen, Giacomo Boracchi.
- Same setting; requires that auxiliary data contain no test category.
- Reports F1-max. The released code computes it **per class** and averages, which hides cross-category shift completely.

**AdaptCLIP** [gao2026adaptclip] — Gao et al. AAAI 2026. https://arxiv.org/abs/2505.09926
- *AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection*. Bin-Bin Gao, Yue Zhou, Jiangtao Yan, Yuezhi Cai, Weixi Zhang, Meng Wang, Jun Liu, Yong Liu, Lei Wang, Chengjie Wang.
- Trains on the MVTec AD *test* set (VisA when testing MVTec AD). Zero-shot or few-shot. The released code evaluates object by object.
- CMRC measured its shared-threshold loss: mean image F1 falls from 90.5 to 66.8, the worst of the six methods.

**AD-DINOv3** [yuan2026addinov3] — Yuan, Ye, Chen, Gao. ICASSP 2026. https://arxiv.org/abs/2509.14084
- *AD-DINOv3: Enhancing DINOv3 for Zero-Shot Anomaly Detection with Anomaly-Aware Calibration*. Jingyi Yuan, Jianxiong Ye, Wenkang Chen, Chenqiang Gao.
- DINOv3 with adapters plus CLIP text; auxiliary training; unseen categories; no references. The main comparison is pixel-level AUROC and F1.
- Its "Anomaly-Aware Calibration" steers the CLS token's attention. **It is not score calibration**; say so to avoid confusion.

**AnomalyVFM** [fucka2026anomalyvfm] — Fučka, Zavrtanik, Skočaj. CVPR 2026. https://arxiv.org/abs/2601.20524
- *AnomalyVFM - Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors*. Matic Fučka, Vitjan Zavrtanik, Danijel Skočaj.
- Adapts vision-only backbones (RADIO by default) on 10,000 **synthetic** images. Unseen categories, no references. 94.1 mean image AUROC over 9 datasets.
- AUROC and F1-max; no fixed threshold, no score calibration.
- Limits for us: it uses no real masks, so comparing with it means comparing supervision as well. Strongest ranking baseline here.

**ResAD** [yao2024resad] — Yao et al. NeurIPS 2024. https://arxiv.org/abs/2410.20047
- *ResAD: A Simple Framework for Class Generalizable Anomaly Detection*. Xincheng Yao, Zixin Chen, Chao Gao, Guangtao Zhai, Chongyang Zhang.
- Subtracts the nearest normal reference feature, so new classes look alike. Unseen classes, but **needs a few normal references**.
- Its motivation is ours (normal features vary by class), solved with target data we do not allow. No threshold study found.

**CMRC** [fang2027cmrc] — Fang et al. https://arxiv.org/abs/2612.16016
- *CMRC: Consistent multi-level representation calibration for cross-domain zero-shot anomaly detection*. Hangxu Fang, Gui Wang, Jinjian Wu, Liyan An, Wanglong Lu, Hanli Zhao.
- Auxiliary training on VisA or MVTec AD with labels; 80/20 split stratified by category and label; unseen datasets; no references.
- Image level, means over 9 targets: CMRC 85.7 with the source threshold against 94.2 oracle; VisualAD 81.0 against 93.2.
- Says "calibration" means score stabilization, not probability. Limits: does not say how much a category-blind validation split would help.

### 3.4 Threshold papers

**CRESS** [thai2026cress] — Thai, Anh. arXiv only, 2026. https://arxiv.org/abs/2610.00236
- *How Many Categories Are Enough? Distribution-Free Certification Limits for Few-Shot Anomaly Thresholds*. Gia Huy Thai, Nguyen Thai Anh.
- Frozen DINOv2 with PCA residuals; k normal target images; MVTec AD, VisA and MPDD.
- Key numbers: with zero observed loss, a distribution-free 95% bound needs at least **14, 29 and 59** independent categories for false-alarm
  rates of 0.20, 0.10 and 0.05. These are necessary, not sufficient. Its own Hoeffding rule needs at least 60, 240 and 958.
- Its simple baseline of pooling all source normals (MVTec AD to VisA, nominal 0.10) gave a false-alarm rate of 0.048 and power of 0.282.
- Limits for us: OOF categories share training data across heads, so they are not independent draws and its bound does not carry over directly.

**Anchored threshold recalibration (CTA)** [choi2026cta] — Choi. arXiv only, 2026. https://arxiv.org/abs/2612.09701
- *Adapt to the Light, Not to the Defects: Anchored Threshold Recalibration for Visual Anomaly Detection*. Jungwon Choi.
- Moves the threshold online using the low tail of the unlabeled score stream. Handles lighting change on a *known* product.
- Starts from a quantile of that product's normal images. Limits: needs a target stream; does not cover the first image of a new product.

**Data-usage protocols review** [zhang2026protocols] — Zhang et al. arXiv only, 2026. https://arxiv.org/abs/2612.03819
- *Data-Usage Protocols in Industrial Anomaly Detection: A Critical Review of Comparison Boundaries and Deployment Requirements*. Jinshan Zhang, Weiyou Zhang, Foo Wah Low, Hou Kit Mun, Panlong Tan, Yan Chai Hum.
- Calls test-label F1-max an oracle diagnostic. Lists "source-calibrated global" thresholds among the policies future benchmarks should compare,
  and asks for the loss when one threshold moves from development categories to a new product.
- **Best citation for motivation**: it names our experiment as open. It proposes no method.

**Other industrial threshold papers, all using target normal images**
- **Deng** ([2608.15090](https://arxiv.org/abs/2608.15090), arXiv 2026): distribution-free tolerance limit fitted on *target-domain* normal scores. No transfer between categories.
- **SuperADD** ([2605.14808](https://arxiv.org/abs/2605.14808), VAND 4.0 challenge at CVPR 2026): "class-agnostic" means shared hyperparameters. The threshold still comes from each object's training normals.
- **Lee** ([2611.21995](https://arxiv.org/abs/2611.21995), arXiv 2026): shows a zero-shot model's default threshold failing, then repairs it with thirty normal images.
- **IDA 2026 challenge entry** ([2610.19540](https://arxiv.org/abs/2610.19540), ICME 2026): grid-searches detector thresholds on a local validation split for unseen production scenes. No group-blind folds.

### 3.5 Datasets

**Real-IAD** [wang2024realiad] — Wang et al. CVPR 2024. https://arxiv.org/abs/2403.12580
- *Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection*. Chengjie Wang, Wenbing Zhu, Bin-Bin Gao, Zhenye Gan, Jiangning Zhang, Zhihao Gu, Shuguang Qian, Mingang Chen, Lizhuang Ma.
- 30 categories, five camera angles, about 150,000 images. Main protocols are unsupervised, with categories seen in training.
- Image-, sample- and pixel-level ranking metrics. No shared-threshold protocol and no calibration found.
- Limits for us: 30 categories give small folds, and no protocol tests transfer to unseen categories with one threshold.

**Real-IAD Variety** [zhu2026realiadvariety] — Zhu et al. Pattern Recognition 2026. https://arxiv.org/abs/2511.00540
- *Real-IAD Variety: Pushing Industrial Anomaly Detection Dataset to a Modern Era*. Wenbing Zhu, Chengjie Wang, Bin-Bin Gao, and 12 more (full list in the .bib).
- 160 categories, 198,950 images. Multi-class methods degrade as categories grow; zero-/few-shot methods stay stable. Reports F1-max.
- Enough categories to make K-fold over categories meaningful. No fixed-threshold protocol found.

**ADNet** [ling2027adnet] — Ling et al. Pattern Recognition 2027. https://arxiv.org/abs/2511.20169
- *ADNet: A multi-domain benchmark for anomaly detection across 380 real-world categories*. Hai Ling, Jia Guo, Zhulin Tao, Donglin Di, Hongyan Xu, Xiu Su, Yang Song, Lei Fan.
- 380 categories from 49 sources. Models trained on Industry only and tested on other domains lose 14.1 to 34.1 AUROC points on average.
- AUROC-based; no shared threshold. A possible external test, but the sources are heterogeneous.

**MVTec AD 2** [hecklerkram2026mvtecad2] — Heckler-Kram et al. IJCV 2026. https://arxiv.org/abs/2503.21622
- *The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection*. Lars Heckler-Kram, Jan-Hendrik Neudeck, Ulla Scheler, Rebecca König, Carsten Steger.
- Reports F1 at a **fixed** threshold: mean plus three standard deviations of pixel scores on defect-free validation images.
- Shows ranking and thresholded F1 can disagree. Limits: the rule needs normal images of the target object, so it is not reference-free.

### 3.6 General machine learning

- **Stacked generalization** [wolpert1992stacked], Neural Networks 1992. https://doi.org/10.1016/S0893-6080(05)80023-1 — the origin of fitting a second stage on held-out
  predictions. Step (a) is stacking with grouped folds and one base learner. (Metadata checked; full text not opened.)
- **Double/debiased ML** [chernozhukov2018dml], Econometrics Journal 2018. https://arxiv.org/abs/1608.00060 — defines "cross-fitting": swap sample halves or folds so a nuisance model
  never predicts its own training data. Its goal is unbiased estimation of a parameter, so borrow the word, not the theory.
- **Cross-conformal** [vovk2015crossconformal], AMAI 2015. https://arxiv.org/abs/1208.0806 — pools conformal scores over folds. Validity is studied empirically.
- **Jackknife+ / CV+** [barber2021jackknifeplus], Annals of Statistics 2021. https://arxiv.org/abs/1905.02928 — the assumption-free guarantee is 1 − 2α, not 1 − α, and prediction uses the *fold models*.
  Refitting one final head, as we would, falls outside it.
- **Two-layer hierarchical conformal** [dunn2023hierarchical], JASA 2023. https://arxiv.org/abs/1809.07441 — prediction for a new subject, treating the group as the unit. The right template for "new product".
- **Hierarchical conformal (HCP)** [lee2026hierarchical], ACM J. Data Science 2026. https://arxiv.org/abs/2306.06342 — same setting with a tight guarantee; an appendix extends jackknife+ to groups.
  This is the theory to cite for a group-blind threshold.
- **Cross-conformal anomaly detectors** [hennhofer2024crossconformal], ICKG 2024. https://arxiv.org/abs/2402.16388 — leave-one-out, bootstrap and cross-conformal anomaly p-values. Folds are over samples, not groups.
- **MLDG** [li2018mldg], AAAI 2018. https://arxiv.org/abs/1710.03463 — splits source domains into virtual train and test sets inside each step. Same simulation idea, applied to the *training loss*. No calibration or threshold.
- **Episodic training** [li2019episodic], ICCV 2019. https://arxiv.org/abs/1902.00113 — pairs each module with partners tuned for another domain. No calibration or threshold.
- **Group DRO** [sagawa2020groupdro], ICLR 2020. https://arxiv.org/abs/1911.08731 — minimizes the worst group's loss; needs strong regularization. Reviewers will ask for it with category as group.
- **V-REx** [krueger2021vrex], ICML 2021. https://arxiv.org/abs/2003.00688 — penalizes the variance of risk across domains. The cheapest training-time rival to our post-hoc method.

### 3.7 Found by searching

- **SiamXBERT** [ali2026siamxbert], arXiv 2026. https://arxiv.org/abs/2602.12183 — one model per known attack. Withholds model *i*, scores class *i* and benign traffic with the rest,
  takes the F1-best threshold, then averages over classes.
- **Ejilemele & Mendez-Mendez** [ejilemele2023threshold], CoLLAs 2023 workshop track. https://arxiv.org/abs/2309.02551 — *retrains* without each class, finds the best threshold for it, averages.
- **Leave-out classifier ensembles** [vyas2018leaveout], ECCV 2018, https://arxiv.org/abs/1809.03576, and **kFolden** [li2021kfolden], EMNLP 2021, https://arxiv.org/abs/2108.12731 — K models, each blind to some classes,
  used to improve the OOD *score*. kFolden tunes its threshold on a development set.
- **Roy et al.** [roy2026metaad], arXiv 2026. https://arxiv.org/abs/2601.19833 — bi-level meta-learning; the outer loop tunes the decision head and temperature; one pooled F1-best threshold is
  tested on unseen anomaly classes. This is the "episodic calibration in anomaly detection" hit. Tabular network and health data; what is unseen is the *anomaly type*.
- **DACO** [mkrtchian2026daco], arXiv 2026. https://arxiv.org/abs/2607.04526, with **DCASE 2025 Task 2** [nishida2025dcase], https://arxiv.org/abs/2506.10097 — machine sound already *requires* one threshold across two domains and has a
  score-normalization literature. DACO calibrates with each machine's own normal clips.
- **Multi-domain temperature scaling** [yu2022mdts], NeurIPS 2022, https://arxiv.org/abs/2206.02757, and **Wald et al.** [wald2021calibration], NeurIPS 2021, https://arxiv.org/abs/2102.10395 — calibrate on every source domain at once and link this to
  generalization. In the parts I read, the evidence is validation data from the source domains, not blind folds.
- **AnoCalib** ([2612.23687](https://arxiv.org/abs/2612.23687), Pattern Recognition 2027): the title sounds close, but it calibrates *features*, training an adapter at test time on unlabeled images of the target
  category. No source-chosen threshold. Read by section and keyword.
- **MADOD** ([2411.02444](https://arxiv.org/abs/2411.02444), IEEE Big Data 2024): meta-learning with some known classes acting as pseudo-OOD, for unseen domains. Acts on training; I read the abstract and searched the text for thresholds.
- **MIRTO** ([2610.02136](https://arxiv.org/abs/2610.02136)) and a **smart-meter study** ([2612.02260](https://arxiv.org/abs/2612.02260)): brain MRI and energy data. Both separate ranking quality from threshold transfer, using
  validation thresholds. They support our framing, not our method. Read by keyword only.
- **UniVAD** ([2612.18327](https://arxiv.org/abs/2612.18327)), **UniVAD v2** ([2606.29714](https://arxiv.org/abs/2606.29714)) and **Kumagai & Iwata** (AISTATS 2023, https://proceedings.mlr.press/v206/kumagai23a.html): episodic or
  meta-learned detectors for unseen tasks. They adapt with target prompts, supports or unlabeled target data. Abstracts and selected passages only.
- **VisualAD** [hou2026visualad], CVPR 2026. https://arxiv.org/abs/2603.07952 — vision-only zero-shot detector. I used only the numbers CMRC reports for it.

## 4. Safe and unsafe claims

**Safe, if our own experiments support them**
- "Zero-shot detectors are usually reported with per-category or oracle thresholds; shared fixed thresholds are rarely tested." Cite the protocols review, CMRC and CADA.
- "Prior source-only thresholds in industrial AD come from held-out *images* of seen categories (CMRC) or from a single category split with target normals (CRESS)."
- "To our knowledge, we are the first to use category-blind out-of-fold scores to fit an image-score calibrator and a shared threshold for reference-free, supervised inspection
  of unseen products." Keep every qualifier; each one excludes a real paper.
- "Category cross-fitting adapts stacking and grouped cross-validation to industrial inspection." Saying this first is stronger than a reviewer saying it.
- "Empirical false-alarm rate and recall across N unseen categories", with intervals computed over **categories**.

**Unsafe**
- "First to identify score shift between categories" — CADA, HierCore and CMRC precede us.
- "First to evaluate one fixed threshold on unseen categories" — CMRC and CRESS do.
- "First to use held-out categories to set a threshold" — CRESS does, in the same field.
- "A new cross-fitting / calibration principle" — see works 3 to 5 in section 1.
- "Guaranteed" or "certified" false-alarm rate, or "conformal coverage" — folds share training data, the head is refitted, and one benchmark's categories are not random draws.
- "Zero-shot" with no qualifier — the head trains on real masks. State the source supervision and whether source and target share the imaging setup.
- "Cross-fitting improves detection" — a monotone calibrator cannot change ranking. Claim better *decisions*, unless the readout uses several features and AUROC rises too.
- "Outperforms zero-shot methods" on AUROC alone, when they train on other data (AnomalyVFM uses only synthetic images).

**Technical risks a reviewer will find**
1. Pooled OOF scores mix two shifts: between categories, and between the K separately trained heads. Report head-to-head score offsets on common images.
2. The threshold is learned from fold heads but used with a head trained on all categories. Measure that mismatch, or deploy the fold ensemble.
3. A category fold must hold out near-duplicate products too, or "unseen" is false.

## 5. Baselines a reviewer will demand

**Threshold and calibration (same head, same scores)**
1. F1-best threshold on held-out *images* of seen categories, plus the 95%-specificity version (CMRC protocol). **The most important comparison.**
2. One held-out category split, with the same number of training images. This isolates the value of rotating folds.
3. K-fold OOF scores: pooled threshold against averaged per-fold thresholds (the rule in works 3).
4. OOF threshold only, against OOF calibrator plus threshold. This separates steps (b) and (a).
5. A pooled source-normal quantile (the CRESS "direct pooled" baseline).
6. A CADA-style regressor that predicts the normal-score level from the image, with no references.
7. Temperature or Platt scaling on seen-category validation data; multi-domain temperature scaling.

**Training-time rivals**
8. Plain pooled training, Group DRO, V-REx and one episodic method (MLDG), with category as the domain.

**External detectors**
9. AnomalyVFM, AdaptCLIP, AnomalyCLIP or AdaCLIP, and AD-DINOv3, **all under the same fixed-threshold rule**. Add CMRC if code or scores are available.

**Reference bounds, labeled as such**
10. Upper bounds: per-category oracle threshold, pooled oracle threshold, and a threshold from a few target normals.

**Reporting**
- Recall at a fixed false-alarm budget; the *achieved* false-alarm rate; worst-decile category; the gap to oracle; pooled and per-category AUROC.
- Bootstrap over categories, several seeds and several fold assignments. A second dataset with a different imaging setup.

## 6. What I could not verify

**Search limits**
- Tools: a web search engine and the arXiv API (title and abstract phrases). Google Scholar was not used. A Semantic Scholar cited-by lookup worked for CADA (5 papers, none similar by title) and CMRC (none),
  but was rate-limited for CRESS and HierCore. **Check those two by hand.** A paper using other wording could still be missed.
- Queries combined anomaly detection / industrial / zero-shot with: out-of-fold, cross-fitting, leave-one-category-out, leave-one-product-out, leave-one-object-out, episodic, meta-learning,
  pseudo-unseen, unified / single / global / universal threshold, threshold transfer, score shift, conformal, cross-category, unseen products. Also stacking with domain generalization, leave-one-domain-out
  with calibration, multi-study stacking, leave-one-class-out thresholds, and grouped cross-validation with calibration.
- On arXiv abstracts, "anomaly detection" with "out-of-fold" or "leave-one-category-out" returned **zero** hits. With "cross-fitting" it returned two: BRACE ([2611.37669](https://arxiv.org/abs/2611.37669), tabular
  and graph data) and FATES ([2612.18093](https://arxiv.org/abs/2612.18093), time series). I checked their cross-fitting passages; neither holds out categories.

**Depth of reading**
- Long papers were read by section and by keyword, not cover to cover. "No threshold study found" means none appeared in the metric, protocol and threshold passages.
- I did not read supplements, including the AnomalyVFM one. Per-class F1 averaging was checked in released code for AdaCLIP, but not for WinCLIP, AnomalyVFM or AD-DINOv3.
- CMRC does not say, in the parts I read, whether its F1 pools a dataset's categories or averages them.
- Wolpert 1992 and Patil & Parmigiani 2018: publisher metadata only.

**Not opened or only partly read; left out of the .bib**
- **ResAD++** ([2509.23741](https://arxiv.org/abs/2509.23741), IJCV 2026): abstract only. Like ResAD, it subtracts normal reference features.
- **Unify95** patent: read through automated page summaries, not in full. They report no held-out-dataset evaluation, and that a dependent claim covers versions without cross-validation.
- **OpenGCN**, threshold calibration for open-world recognition ([2305.12039](https://arxiv.org/abs/2305.12039)): abstract only. Relevant because its test classes are disjoint from training, but it uses the unlabeled test set.

**Bibliography**
- CVF and ScienceDirect refused automated access, so CVPR, ICCV and Elsevier venues rest on publisher DOI records plus the arXiv record.
- Year conflicts (online against print, ICPR/ECCV 2024 against Springer 2025, 2027 issues already online) are noted above each entry.
