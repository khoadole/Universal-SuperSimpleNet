# SuperSimpleNet + DINOv3 — Experimental Protocol and Publication Plan

**Date:** 2026-11-13 · **Builds on:** `SSN_DINOv3_RESEARCH_AUDIT_2026-11-13.md` (same folder) · **Repo analysed (read-only):** the original research repository — nothing there was modified, trained or evaluated for this document.

**Status labels.** *Current* = exists in the repo today. *Proposed* = designed here, not run. No number in this document is a new experimental result; all cited numbers are from existing logs. GPU-hour figures are estimates scaled from logged run times (348,480 images × 4 epochs ≈ 6.7–8 h on the shared 16 GB RTX 5060 Ti).

**Terminology.** "Setting B" = class-generalizable detection (train on source products, test on unseen products). "Setting A" = unified multi-class (same categories in train and test, normal-only). This plan is for Setting B. Setting A appears only as an optional extension.

---

# A. Research Decision Memo

**Most defensible direction.** Class-generalizable anomaly detection with a supervised, lightweight discriminative head: train once on many source products with pixel masks, rank anomalies on unseen products with no reference image, and set the decision threshold from a handful of normal images.

**Strongest available evidence (current, development-grade).**

- On a clean product split (Variety 120 → TEST-20, same rig), image AUROC is 0.836–0.843 (`logs/variety_e7_TEST.log:34`, `logs/final_TEST_cal2.log:34`).
- Zero-reference transfer to MVTec AD is 0.90–0.92 image AUROC across three identical-config runs (`logs/x12_noise_sweep.log:33,81,128`). MVTec was used for selection, so this is development evidence only.
- The same data with the original WRN50 recipe gives 0.794 (`logs/x11_original.log:48`), but that comparison changes four things at once.
- The model has 1.93 M trainable and 19.81 M frozen parameters (`audit/measurements.md:63`).

**Largest scientific risk.** There is currently **no untouched labelled target on disk**, and no existing checkpoint has held-out categories within the Real-IAD family (all were trained on all 190). The headline experiment therefore requires both new downloads and a retrain. The second risk is effect size: identical-config runs differ by 0.014 image AUROC, which is as large as most of the readout and loss effects logged so far. The third is the competition: AnomalyVFM's released result files report zero-shot image AUROC of about 92.9 on VisA, 85.7 on MPDD, 88.4 on Real-IAD and 80.2 on Real-IAD Variety without any real defect data (as reported by its authors, not re-run here). Our development evidence on comparable targets is not clearly above that, so the paper cannot rest on accuracy alone.

**Research hypothesis.**

> **H1.** A discriminative head with < 2 M trainable parameters on a frozen DINOv3 ViT-S/16, trained with pixel supervision on ~146 source product categories, ranks anomalies on unseen product categories — including products from other datasets and imaging set-ups — better than a training-free foundation-model baseline and better than the same model trained on a single small source benchmark.

**Recommended contribution (one primary, two supporting).**

1. *Primary (Direction A):* a leakage-controlled study of supervised many-product training for unseen-product anomaly detection, with a simple model that serves as the reference point.
2. *Supporting (Direction B):* a product-invariant image-score readout (within-image contrast) with calibration losses, evaluated by cross-product score consistency and few-normal-shot threshold calibration.
3. *Supporting (Direction C):* an accuracy–efficiency comparison against directly comparable zero-shot methods on one GPU.

**Go / no-go conditions (evaluated on the frozen final test, once).**

| Condition | Go | No-go consequence |
|---|---|---|
| G1. Macro image AUROC over VisA + MPDD + BTAD (21 categories) of the full-source model vs the training-free baseline | Higher, 95 % CI of the paired difference excludes 0 | H1 is falsified in its cross-dataset form; narrow the claim to same-rig unseen products (T-var) or stop |
| G2. Full-source model vs the same model trained on the MVTec test set only (matched-source row) | Higher by ≥ 0.02 with CI excluding 0 | Many-product training is not the cause of transfer; the paper becomes a negative/diagnostic study |
| G3. Contrast readout + losses vs original readout, pooled-category image AUROC | Gain ≥ 0.03 with CI excluding 0 | Drop contribution 2 to one ablation row |
| G4. Efficiency | No directly comparable baseline is both more accurate and faster at batch 1 | Drop contribution 3; report numbers without a claim |

"External" in G1 and G2 means VisA, MPDD and BTAD, the only untouched targets that return image AUROC; MVTec AD 2 private sets are reported separately with the server's metrics. **If the downloads are refused, G1 and G2 can only be evaluated on T-var**, the claim shrinks to unseen products on a known imaging set-up, and the cross-dataset question stays open.

The paper is worth writing if G1 and G2 hold. It remains reportable, as a careful negative result at workshop level, if G1 holds and G2 fails.

---

# 1. Validation of the Existing Audit (Phase 1)

Each row was re-checked for this document against the code or artifact cited.

| Audit finding | Verified? | Evidence | Impact on paper |
|---|---|---|---|
| Supervision is full: real anomalies with pixel masks, plus normals, plus Perlin pseudo-labels | Yes | `train.py:1074-1110` (mask-supervised loss); `configs/x12b_noise1.20.yaml` (`noise: true`, `perlin: true`, `bad: true`, `overlap: true`) | Must be stated in the title/abstract; baselines must have comparable label access |
| Training pools the official train **and** test splits of the source datasets | Yes | `datamodules/realiad_multi.py:77` | A protocol choice to document. Not target leakage, but no source-dataset benchmark number can be quoted |
| All shipped models were trained on all 190 categories; their "val" categories are inside train | Yes | `datasets/realiad_variety/split_160_all.json` (`_note`, val∩train = 20, test∩train = 20 — recomputed) | No existing checkpoint can give a held-out-category number inside the Real-IAD family |
| A clean 120/20/20 product split exists but its TEST-20 was evaluated four times | Yes | `split_120_20_20.json` (seed 2026); logs listed in the audit | TEST-20 can serve as validation, not as final test |
| MVTec AD test was used for epoch and recipe selection | Yes | `run_x61_watch.sh:23-25`; `run_eval_x6x_candidates.sh:30-34`; `results/x70_nomargin/.../metrics.csv` | MVTec AD is a development target from now on |
| MVTec AD 2 was "looked at once" | **Partly incorrect — stricter than stated.** The public test split also informed the product-gate design | `audit/X3_gate_findings_20260901.md:20,27`; `logs/ad2_acceptance_seed7.log` | AD2 `test_public` is a development target. Only AD2 `test_private` / `test_private_mixed` (on disk, unlabelled) are untouched |
| VisA is a broken symlink; MPDD and BTAD are absent | Yes, and extended: a search of the NAS dataset folders found no other copy | `ls -la datasets/` (link target does not exist); the shared dataset storage holds only Real-IAD Variety among AD sets | External final test requires downloads you must approve |
| 3,235 anomalous training images have no mask and are trained as all-normal pixels | Yes — count now verified | Recount over the 160 Variety jsons gives exactly 3,235 unmasked anomalous entries; Real-IAD has none. `realiad_multi.py:171-173`; `train.py:1074-1110` | Remove them from training (simplest) or mask them out of the pixel loss |
| DINOv3 ViT-S/16 frozen, blocks 6 and 10, no final norm, concatenated to 768 ch, upsampled to 64×64 | Yes | `model/feature_extractor.py:93-98,151-153,163-206`; timm 1.0.28 `_features.py:447-480` | Backbone ablation must control resolution, grid and adaptor width |
| Contrast readout: score FC sees only within-image differences | Yes | `model/supersimplenet.py:459-475` | Core of supporting contribution 2 |
| Three added losses (balanced image focal, normal-score variance, normal-map variance) | Yes | `train.py:1145-1181` | Their individual effects are currently inside noise (x15 vs x12b: −0.012) |
| Deployed statistic is C = S × (top-1 % − median) with a per-product threshold from good images | Yes | `tools/score_common.py:16-35`; `tools/predict.py:63-85` | Thresholded results are few-normal-shot, never zero-shot |
| Operating-point tables use 30 calibration images per product | Yes, with a detail the audit did not state: they are the **first 30** train-good images, not a random draw, and one script uses the sample standard deviation while the other uses the population one | `audit/scripts/fp_operating_point_C.py:68,106`; `audit/scripts/ksweep_fpr0.py:26` | Calibration must be redone with repeated random draws and one estimator |
| Identical-config replicas differ by 0.014 | Yes | `logs/x12_noise_sweep.log:3,50,98` (same σ) and `:33,81,128` | "Seed" does not make a run reproducible; treat runs as replicates |

**New facts established for the protocol.**

- Each physical specimen is photographed from 5 views (`audiojack`: 247 train specimens × 5 views), so an image-level split inside a category would leak views of the same object; splits must be by specimen.
- Specimen identifiers are **not** unique per class folder. Over all jsons, the same `S####` id appears under more than one class folder in 4,336 of 15,181 cases for Real-IAD and 7,999 of 8,000 for Variety, and in both official train and test for 2,076 and 3,991 ids. Whether these are the same physical object (e.g. defect-free views of a defective part filed under `OK`) or independent numbering could not be decided from the file lists. The split therefore groups by **(category, S-id) across all class folders**, which is safe under either reading.
- Consequence for T-var and V-cat: calibration normals come from the official train split and scoring uses the official test split, as the dataset intends, but the id collision between those two splits should be checked against the dataset's read-me before the freeze.
- Composition (recounted from the jsons): Real-IAD-30 = 36,465 train-normal + 63,256 test-normal + 51,329 test-anomalous (34 % anomalous). Variety-160 = 19,955 train-normal + 19,950 test-normal + 159,045 test-anomalous (80 % anomalous; about 125 + 125 normal and 1,000 anomalous images per category).
- MVTec AD 2 on disk has `train`, `validation`, `test_public`, `test_private`, `test_private_mixed` for all 8 categories (private sets: 142–321 unlabelled images each).

---

# 2. Research Claim (Phase 2)

| Direction | Relevance | Existing evidence | Novelty risk | Closest prior work | Missing experiments | Effort | Possible methodological contribution | Feasibility |
|---|---|---|---|---|---|---|---|---|
| **A. Class-generalizable AD** | High: matches deployment (new product, no retraining) | Development-grade only (Section A) | Medium. Zero-shot AD with auxiliary real masks is established (CLIP family); doing it with a small discriminative head at 100+ source categories was not found in the literature search | AnomalyCLIP, AdaCLIP, AA-CLIP, AnomalyVFM; ResAD (with references) | Clean targets; matched-source comparison; external baselines | Medium: one retrain family + downloads + baseline inference | Low on architecture, moderate on protocol and evidence | **Good — primary** |
| **B. Product-invariant scoring** | High for practice; under-studied | Mixed: readout changed score spread in logs, but AUROC effects are within noise; clean TEST-20 shows no AUROC gain (0.8357 vs 0.8434) | Medium. CADA and HierCore study thresholds across classes for reconstruction/memory models | CADA; HierCore; conformal thresholding practice | Factorial readout × losses with replicates; pooled-category metrics; calibration curves | Low: mostly re-scoring existing-style checkpoints | Moderate: a simple readout with a measurable invariance property | **Supporting, with a kill criterion (G3)** |
| **C. Efficient foundation-model AD** | Medium | Parameter and FLOP counts verified; latency partly doc-only | High if framed as "DINOv3": Dinomaly2 and AnomalyVFM already use it | AnomalyVFM; UniLEAD (efficiency, Setting A) | Same-GPU latency/memory for all compared methods; backbone-controlled ablation | Low | None beyond measurement | **Supporting** |
| **D. Unified multi-class (Setting A)** | High in the literature | None in the repo | High: Dinomaly ≈ 99.6 on MVTec; CRAS is a direct discriminative competitor; SimpleNet family degrades with class count | UniAD, Dinomaly, CRAS | Everything | High | Unknown | **Not in this paper; optional pilot (P3)** |

**Selected:** A as the primary direction; B and C as supporting contributions. D is excluded from the paper.

**What would falsify the hypothesis.**

1. *Supervised transfer adds nothing:* the full-source model does not beat a training-free baseline on untouched external targets (G1).
2. *Scale is not the cause:* the model trained on ~1.7 k MVTec test images transfers as well as the model trained on ~266 k source images (G2). The existing logs make this a live possibility: a 25-product model reached 0.932 on MVTec, above every 190-category model.
3. *Generalisation is rig-bound:* performance on unseen categories of the training rig (T-var) is high while external targets sit at the matched-source level. The claim must then be restricted to "unseen products under a known imaging set-up".
4. *The readout does nothing measurable:* G3 fails.

---

# 3. Leakage-Free Data Protocol (Phase 3)

## 3.0 Availability

| Dataset | On disk? | Prior use | Role in this protocol |
|---|---|---|---|
| Real-IAD (30) | Yes, `datasets/realiad` | Training; early held-out-product selection | Source training; target only in the rig ablation |
| Real-IAD Variety (160) | Yes, `datasets/realiad_variety` | Training; val-20 / TEST-20 used for selection | Source training, held-out-category validation, in-family final test |
| MVTec AD (15) | Yes | Repeated model/epoch selection | **Development target** |
| MVTec LOCO (5) | Yes | Recipe decisions | **Development target** (failure analysis of logical anomalies) |
| MVTec AD 2 (8) | Yes | `test_public` evaluated and used in gate design | `test_public`: development. `test_private*`: **final test** (labels held by the benchmark server) |
| VisA (12) | **Unavailable** (dangling symlink) | None | Final test, after download |
| MPDD (6) | **Unavailable** | None | Final test, after download |
| BTAD (3) | **Unavailable** | None | Final test, after download |

Local disk is 93 % full (30 GB free); downloads should go to the NAS.

## 3.1 Category assignment (proposed split v2)

Generated by a seeded rule:

- **T-var (final test, 24 categories):** the first 24 of the old train-120 after `sorted()` then `random.Random(20261113).shuffle`. These were never used as held-out targets. They were, however, in the training set of every earlier model, so the *recipe* was developed with them in training; state this in the paper.
- **V-cat (held-out-category validation, 20):** the old TEST-20. Already spent as a test set, so it is reused for validation.
- **Source-Variety (116):** the remaining 96 of the old train-120 plus the old val-20.
- **Source-Real-IAD (30):** all 30 categories.

**T-var (24):** aircraft_model_head, ball_pin, boost_converter_module, circular_aviation_connector, connector, humidity_sensor, jam_jar_model, joystick_switch, limit_switch, motor_gear_reducer, motor_plug, mouse_socket, nylon_ball_head, pencil_sharpener, power_bank_module, rheostat, rotary_position_sensor, small_leaf, solderless_adapter, spring_antenna, tension_snap_release_clip, thumbtack, tubular_key_switch, volume_potentiometer.
Images: 6,000 normal (3,000 in the official test split) and 23,850 anomalous.

**V-cat (20):** 2pin_block_plug, access_card, bend_connector, bread_model, crimp_st_cable_mount_box, duckbill_circuit_breaker, flower_velvet_fabric, fork_crimp_terminal, gear_motor, hairdryer_switch, hall_effect_sensor, lego_technical_gear, lighting_connector, miniature_lifting_motor, miniature_motor, multi_function_switch, pinboard_connector, single_switch, square_terminal, vehicle_harness_conductor.
Images: 4,980 normal and 19,890 anomalous.

**Source-Variety (116):** 3_adapter, 3pin_aviation_connector, 4_wire_stepping_motor, DVD_switch, D_sub_connector, LED_indicator, PLCC_socket, VR_joystick, accurate_detection_switch, angled_toggle_switch, audio_jack_socket, bag_buckle, balun_transformer, battery, battery_holder_connector, battery_socket_connector, blade_switch, blue_light_switch, bluetooth_module, brooch_clasp_accessory, button_battery_holder, button_motor, button_switch, car_door_lock_switch, ceramic_fuse, ceramic_wave_filter, charging_port, chip_inductor, circuit_breaker, common_mode_choke, common_mode_filter, connector_housing_female, console_switch, dc_jack, dc_power_connector, detection_switch, earphone_audio_unit, effect_transistor, electronic_watch_movement, ethernet_connector, ferrite_bead, ffc_connector_plug, flow_control_valve, flower_copper_shape, fuse_cover, fuse_holder, gear, green_ring_filter, headphone_jack_female, headphone_jack_socket, hex_plug, ingot_buckle, insect_metal_parts, inverter_connector, kfc_push_key_switch, knob_cap, laser_diode, lattice_block_plug, lego_pin_connector_plate, lego_propeller, lego_reel, lego_turbine, lilypad_led, lithium_battery_plug, littel_fuse, little_cow_model, lock, long_zipper, meteor_hammer_arrowhead, miniature_laser_module, miniature_stepper_motor, mobile_charging_connector, model_steering_module, monitor_socket, motor_bracket, optical_fiber_outlet, pitch_connector, pneumatic_elbow, pot_core, potentiometer, power_inductor, power_jack, power_strip_socket, pulse_transformer, purple_clay_pot, push_button_switch, push_in_terminal, recorder_switch, rectangular_connector_accessories, red_terminal, retaining_ring, round_twist_switch, self_lock_switch, shelf_support_module, side_press_switch, side_release_buckle, silicon_cell_sensor, sim_card_reader, single_pole_potentiometer, slide_switch, slipper_model, smd_receiver_module, spherical_airstone, steering_T_head, steering_wheel, suction_cup, telephone_spring_switch, thyristor, toy_tire, traceless_hair_clip, travel_switch, travel_switch_green, vacuum_switch, vertical_adjustable_resistor, vibration_motor, wireless_receiver_module.
Images: 28,925 normal and 115,305 anomalous.

**Source-Real-IAD (30):** audiojack, bottle_cap, button_battery, end_cap, eraser, fire_hood, mint, mounts, pcb, phone_battery, plastic_nut, plastic_plug, porcelain_doll, regulator, rolled_strip_base, sim_card_set, switch, tape, terminalblock, toothbrush, toy, toy_brick, transistor1, u_block, usb, usb_adaptor, vcpill, wooden_beads, woodstick, zipper.
Images: 99,721 normal and 51,329 anomalous.

**Category-name overlap policy.** "Unseen category" is defined by dataset category identity, but some names recur across datasets. Report every target macro-average twice: all categories, and excluding the overlap set below.

| Target | Categories whose name matches a source category |
|---|---|
| MVTec AD (development) | toothbrush, zipper, transistor, pill, bottle |
| VisA | pcb1, pcb2, pcb3, pcb4 |
| MPDD | connector |
| T-var | Variety is built from product families, so T-var categories often have siblings in the source set. A last-token name rule was tested and rejected (it flags 17 of 24, through generic tokens such as `model`, `head`, `module`). Use this explicit list instead, fixed now and open to your correction before the freeze. **Family present in source (14):** circular_aviation_connector, connector, joystick_switch, limit_switch, tubular_key_switch, rheostat, volume_potentiometer, motor_plug, mouse_socket, boost_converter_module, power_bank_module, humidity_sensor, rotary_position_sensor, solderless_adapter. **No obvious family in source (10):** aircraft_model_head, ball_pin, jam_jar_model, motor_gear_reducer, nylon_ball_head, pencil_sharpener, small_leaf, spring_antenna, tension_snap_release_clip, thumbtack. Report T-var for both subsets. T-var as a whole measures "unseen product type on a known rig", not "unseen product family". |

## 3.2 Training

| Item | Rule |
|---|---|
| Source categories | 116 Variety + 30 Real-IAD = 146 |
| Image pool | Official train **and** test entries of the source categories. This departs from the source benchmarks' unsupervised protocol and is stated as such; no Real-IAD or Variety benchmark number is quoted for source categories |
| Specimen split | Within each source category, split specimen ids 90 % / 10 % with `random.Random(20261113)`, grouping by (category, `S####`) across all class folders. 90 % → **S-train**, 10 % → **S-val**. Every image carrying a given id in a category goes to the same side |
| Size (estimate) | Pool ≈ 295,280 images (128,646 normal, 166,634 anomalous, 56 % anomalous). S-train ≈ 266 k, S-val ≈ 29 k |
| Masks | Pixel masks for all anomalous images. The unmasked anomalous Variety images (3,235 across all 160 categories) are **excluded** from S-train |
| Preprocessing | Resize to 512×512 (aspect ratio not preserved; identical for every run of our model), ImageNet normalisation; flips, rot90, mild brightness/contrast (current: `train.py:1259-1271`) |
| Sampling | Global shuffle over the pooled list, batch 16 (current `sampler: mixed`). No per-category balancing in the main recipe; class imbalance handled by the balanced image loss |
| Schedule | 4 epochs, current optimiser and learning rates. The effective LR schedule (×0.16 in the last epoch, from `supersimplenet.py:239-243`) is kept and documented |
| Never in training | Any image of T-var or V-cat categories; any image from MVTec AD, LOCO, AD2, VisA, MPDD, BTAD. Single exemption: the matched-source model of E1b trains on the MVTec AD test split (a development target, never a final target) |

## 3.3 Validation and checkpoint selection

Three validation sets with different jobs:

| Set | Content | Used for | Not used for |
|---|---|---|---|
| **S-val** | Held-out specimens of the 146 source categories | Detecting over-fitting; the source-normal score distribution that defines the *global* threshold | Any claim about unseen products |
| **V-cat** | 20 unseen Variety categories, official test split for scoring, official train-normal split for calibration | Hyper-parameter and recipe choices (same-rig unseen products) | Final reporting as a test result |
| **D-ext** | MVTec AD test, MVTec LOCO test, AD2 `test_public` | Recipe choices that concern cross-rig transfer; failure analysis | Final reporting as a test result. Shown in the paper in a separate, labelled "development targets" table |

**Selection rule (frozen).**

1. **No per-run epoch selection.** Every run trains for the fixed schedule and the last checkpoint is used. The logs show same-rig validation rising monotonically while cross-dataset scores peak at different epochs, so any per-run selection signal would be either uninformative or contaminated.
2. **Recipe-level decisions** (any hyper-parameter, loss weight, layer choice) use one number: the mean of image AUROC on V-cat and on MVTec AD, averaged over replicates. A change is adopted only if it passes the decision rule of Section 6.
3. The recipe is **frozen and tagged in version control before the first final-test evaluation.** The starting point is the current X12b recipe; if nothing passes rule 2, X12b's recipe is the final method.

## 3.4 Final test

| Tier | Data | What it measures | Calibration normals allowed |
|---|---|---|---|
| **T-ext** | VisA (12), MPDD (6), BTAD (3): official test splits. MVTec AD 2 (8): `test_private` and `test_private_mixed` via the official evaluation server | Unseen products, unseen imaging set-up, unseen dataset. VisA, MPDD and BTAD give the full metric set; the AD2 server returns only AU-PRO at FPR 0.05 and pixel/image F1, so AD2 is reported in its own table and is not part of any macro average or gate | Official train-normal images of the same target category |
| **T-var** | 24 held-out Variety categories, official test split (≈ 125 normal + 1,000 anomalous each) | Unseen products, known imaging set-up | Official train-normal split of the same category (≈ 125 images from ≈ 25 specimens) |
| **T-riad** (rig ablation only) | Real-IAD-30 official test split, scored by a model trained on Variety only | Unseen products and unseen rig within the same dataset family | Official train-normal split |

**Rules.**

1. Final-test data are scored **once per frozen checkpoint**, by one script, after the recipe tag exists. The evaluation log records the tag, config hash and time.
2. No decision of any kind is taken from final-test labels: no epoch, seed, hyper-parameter, threshold, k-value or baseline setting.
3. Thresholds come only from (a) S-val normals (global threshold) or (b) K train-normal images of the target category. Test-normal images and all anomalous target images are never used for calibration.
4. Anything changed after the first final-test evaluation is reported as post-hoc and kept out of the main table.
5. For AD2 private sets, respect the server's submission limits; submit the frozen method's replicates and each baseline once.
6. Rank metrics that need no threshold (AUROC, AP, AUPRO) are labelled **zero-reference**. Everything thresholded with target normals is labelled **K-normal-shot**. The two are never mixed in one column.

## 3.5 Leakage checks (automated, run before every training and evaluation job)

1. Category sets of S-train/S-val, V-cat and T-var are pairwise disjoint (assert on the split file).
2. No specimen identifier `(category, S-id)` appears in both S-train and S-val.
3. No image path is shared between any two manifests; MD5 of file contents shows no duplicates between S-train and V-cat/T-var.
4. The training manifest contains no path under `mvtec_loco`, `mvtec_ad_2`, `visa`, `mpdd`, `btad`, and none under `mvtec` unless the run is flagged as the E1b matched-source model.
5. The evaluation script refuses a T-tier dataset unless the checkpoint's config hash is in the frozen-recipe registry, and appends every T-tier evaluation to an append-only log.
6. The calibration sampler draws only from files in the target's train-normal list and asserts an empty intersection with the scored test list.
7. Unmasked anomalous images: assert zero in S-train.

## 3.6 Reproducibility requirements

- Repository under version control; every run stores commit hash, resolved config, replicate index, `pip freeze`, GPU model and driver, and wall-clock time in `results/<run>/run.json`.
- A run aborts if its output directory exists (prevents the overwrite that lost the X77 weights).
- Manifests (CSV: image path, mask path, label, category, specimen) are generated once, committed, and are the only data interface for training and evaluation.
- Per-image scores and per-category metrics are saved as CSV for every evaluation.
- Config file names are generated from their contents, not typed by hand.

---

# 4. Baselines (Phase 4)

Availability below was checked on 2026-11-13 against the official repositories. Paper numbers were read through a summariser from arXiv HTML and must be re-checked against the PDFs before use. **No GPU-memory requirement is stated by any of these projects; whether each fits a 16 GB card is unconfirmed** and is the first thing to smoke-test. Downloading backbone weights (CLIP ViT-L/14@336, RADIO ≈ 1.4 GB) needs your approval.

## 4.1 Baseline table

| Baseline | Research setting | Supervision of the released / required model | Needs from the target product | Training required by us? | Comparison purpose | Group |
|---|---|---|---|---|---|---|
| **Ours, full source** (DINOv3 ViT-S + SSN head) | B, zero-reference ranking | Real masks, 146 source products | Nothing for ranking; K normals for a threshold | Yes (E1) | Proposed method | — |
| **Ours, MVTec-source** (E1b) | B | Real masks, MVTec AD test split (1,725 images) | Nothing | Yes, minutes | Same data access as the CLIP baselines; isolates the effect of the source data | Directly comparable |
| **Original SuperSimpleNet recipe on our source data** (WRN50, original readout, Perlin) | B | Same as ours | Nothing | Yes (one arm of E2 / E3×E4) | Shows what the modifications add. The official repo has no cross-dataset script; its released weights are per-category and not usable here | Directly comparable (internal) |
| **SSN head + DINOv2 ViT-S/14** | B | Same as ours | Nothing | Yes (E2) | Backbone control | Directly comparable (internal) |
| **AnomalyCLIP** (ICLR 2024) — code and weights in repo, MIT | B, zero-shot | Real masks from the MVTec AD test split (weights in `checkpoints/9_12_4_multiscale_visa/`, despite the folder name) | Nothing (object-agnostic prompts) | No | Main external baseline with the cleanest inference interface | Directly comparable, with a source-data qualification |
| **AdaptCLIP-Zero** (AAAI 2026) — code GPL-2.0, weights on Hugging Face | B, zero-shot | Real masks from the MVTec AD test split | Nothing | No | Recent CLIP baseline; also has a few-normal-shot mode | Directly comparable, with a source-data qualification |
| **AdaCLIP** (ECCV 2024) — code MIT, weights on Google Drive | B, zero-shot | Real masks from MVTec AD test + one medical set (which one is inconsistent in the README) | **Class name** (text prompt) | No | Secondary CLIP baseline | Comparable with two qualifications: class-name input, extra medical training data |
| **AnomalyVFM** (CVPR 2026) — code released (no code licence file), weights on Hugging Face / Drive for RADIO, DINOv2, DINOv3 | B, zero-shot | **Synthetic only** (≈ 10 k generated images); no real industrial data | Nothing | No | Strongest published zero-shot method; includes a DINOv3 ViT-L variant. Released weights differ from the paper's settings per its README | Different supervision (less than ours) — compare, and state it |
| **WinCLIP** — no official code found; implementation in anomalib (present in the installed 2.5.1) | B, training-free | None | Class name (falls back to "object") | No | Training-free reference for gate G1 | Different supervision (none) |
| **AA-CLIP** (CVPR 2025) — code Apache-2.0, **no weights released**, requests unanswered | B, zero-shot | Real masks from an auxiliary test split | Class name | **Yes**, and 16 GB fit is unknown | Optional; otherwise cite paper numbers only | Context unless retrained |
| **ResAD / ResAD++** — code MIT (the repo is the ResAD++ version), **author declined to release weights** | B with references | Real anomalies and masks from an auxiliary set | **2–8 normal reference images** | **Yes** (WRN50 at 224², small) | Reference-based alternative; compare only against our K-normal-shot results at the same K | Reference-based |
| **AdaptCLIP few-shot** | B with references | As AdaptCLIP | 1 / 2 / 4 normal images | No | Second reference-based row | Reference-based |
| UniAD, Dinomaly, CRAS (code and weights released for all three) | **A**, multi-class normal-only | Normal images of the *target* categories | The target's full normal training set | — | **Not compared.** Cite as a different setting; run only in the optional Setting-A pilot (P3-3) | Context only |

## 4.2 Which comparisons are fair

| Comparison | Verdict | Qualification to print with the table |
|---|---|---|
| Ours (MVTec-source) vs AnomalyCLIP / AdaptCLIP-Zero | Fair: same source data, same label type, nothing from the target | Different backbone size and input resolution (ViT-S at 512 vs ViT-L at 518) — which is the efficiency point |
| Ours (full source) vs AnomalyCLIP / AdaptCLIP-Zero / AdaCLIP | Fair on test-time inputs; **unequal on source data** (≈ 266 k vs ≈ 1.7 k images) | State the source data per row. The matched-source row is what makes the table defensible |
| Ours vs AnomalyVFM | Fair on test-time inputs; AnomalyVFM uses no real defects, ours uses many | Report as "real-supervised vs synthetic-supervised"; do not claim superiority from more labels |
| Ours vs WinCLIP | Qualified: WinCLIP is training-free and uses a class name | Used only as the lower reference for G1 |
| Ours (K-normal threshold) vs ResAD / AdaptCLIP few-shot | Fair only at the same K and with the same normal images | Our normals set a threshold; theirs condition the model. Compare thresholded metrics, not AUROC alone |
| Ours vs UniAD / Dinomaly / CRAS | **Not fair in either direction** | They see the target's normal training set; we see none of the target but use anomaly labels elsewhere |

## 4.3 Controls

- **Test images:** identical lists for every method (official test splits; T-var manifests).
- **Source data:** released baseline weights were trained on MVTec AD test. MVTec is a development target here and never a final target, so those weights are valid for VisA, MPDD, BTAD, AD2 and T-var. Weights trained on VisA must not be used for VisA.
- **Target exposure of baselines:** AnomalyVFM's own result files include Real-IAD and Real-IAD Variety as zero-shot targets, so it has not trained on T-var or T-riad. Verify the same for each CLIP checkpoint (trained on MVTec only, or MVTec + a medical set).
- **Resolution:** each method runs at its published input size (ours 512; CLIP family 518; AnomalyVFM 672–768). All maps are resized to 256×256 for metrics by our script. Report input size per row.
- **Metrics:** recomputed by our script from each method's raw scores and maps; published numbers are shown only in a separate "as reported" column. AdaCLIP and AA-CLIP papers report no AP or AUPRO, so those can only come from our re-evaluation.
- **Reproduction check:** before a baseline enters the table it must reproduce one published number within 1 point on a dataset we hold (e.g. AnomalyCLIP on VisA: 82.1 image AUROC as reported).
- **Calibration:** for thresholded metrics every method gets the same K train-normal images and the same threshold rule applied to its own image score.
- **MVTec AD 2 private sets:** the server returns AU-PRO at FPR 0.05 and pixel/image F1, not image AUROC; a submission quota exists whose value is only visible after login. Budget submissions for the final method and at most two baselines.
- **Hardware and precision:** one GPU for all timing; fp32 and fp16 reported separately; batch 1 and batch 16.
- **Licences:** AdaptCLIP is GPL-2.0 and AnomalyVFM has no code licence file; using them for evaluation is unaffected, but do not vendor their code into the release. MPDD, KSDD2, MVTec AD 2, Real-IAD and Variety are CC BY-NC-SA (research use). Whether Variety's terms permit training on its test-split anomalies could not be confirmed from the licence text — the dataset's gated read-me should be checked.

**Already installed.** The repo's environment (anomalib 2.5.1) ships model folders for `winclip`, `anomalyvfm`, `dinomaly`, `inp_former`, `general_ad` and `glass` (directory listing of `.venv/.../anomalib/models/image/`). That may shorten the WinCLIP and AnomalyVFM wrappers; whether the anomalib AnomalyVFM matches the official release and can load its weights was not tested.

**Minimum baseline set for the paper:** WinCLIP (anomalib), AnomalyCLIP, AnomalyVFM, plus our own MVTec-source row and the original-SSN-recipe row. AdaptCLIP-Zero and AdaCLIP if time allows. ResAD and AA-CLIP only if retraining fits the GPU; otherwise cite them with their settings stated.

---

# 5. Experimental Matrix (Phase 5)

**Two scale tiers** keep the plan inside the available GPU time.

| Tier | Training set | Est. time per run | Used for |
|---|---|---|---|
| **Full** | S-train, ≈ 266 k images, 4 epochs | ≈ 6 h | Headline model and its replicates; confirmation of the main ablation |
| **Small** | Fixed subset of S-train: 22 % of the specimen ids of every source category (≈ 58 k images), so the category, class and rig proportions equal those of Full; 4 epochs | ≈ 1.3 h | All ablations |

A tier-agreement check is part of E1: the final recipe is also trained at Small scale, and ablation conclusions are only carried over if the Small and Full models rank the same on the validation score.

**Common metrics.** Image AUROC, image AP, pixel AUROC, pixel AP, AUPRO (FPR ≤ 0.3), per category and macro-averaged, plus image and pixel F1-max as context only (they use test labels to pick the threshold). All methods' maps are resized bilinearly to 256×256 and masks by nearest neighbour, in one shared metric script.

| ID | Research question | Hypothesis | Independent variable | Controlled | Data | Extra metrics | Runs | Est. GPU-h | Interpretation | Go / no-go |
|---|---|---|---|---|---|---|---|---|---|---|
| **E1** Clean transfer | How well does the frozen recipe detect anomalies on untouched unseen products? | External macro image AUROC exceeds the training-free baseline | — | Recipe, schedule, evaluation script | Train: S-train (Full). Test: T-ext, T-var; development table: D-ext | — | 5 Full + 3 Small | 34 | Establishes the reference numbers for the paper | G1 |
| **E1b** Matched source | Does many-product training cause the transfer? | Full-source > MVTec-source on untouched targets | Source data: S-train vs the MVTec AD test split (1,725 images with masks) | Model, recipe, resolution. Training length of the MVTec-source model is chosen from the fixed grid {500, 2,000, 8,000} optimisation steps by image AUROC on V-cat, so the small-source arm is not handicapped by an arbitrary schedule | Test: VisA, MPDD, BTAD, T-var. VisA is **not** used as a source: it is a final target | — | 3 grid runs + 3 replicates at the chosen length | < 2 | Also gives the row with the same data access as the released CLIP baselines | G2 |
| **E2** Backbone | How much of the transfer comes from the backbone? | DINOv3 ≥ DINOv2 > WRN50 at equal head | Backbone: WRN50 (layer2+3), DINOv2 ViT-S/14 with registers, DINOv3 ViT-S/16 | Same 32×32 token/feature grid (512 px for patch 16, 448 px for patch 14, WRN layer3 at 512 px), same adaptor width 384, same contrast readout and losses, same data and steps | Train: Small. Evaluate: V-cat, D-ext; final recipe only on T | Product-identity linear-probe accuracy on adapted features | 3 × 3 Small (+ 1 Full each for the two non-default backbones, optional) | 14 (+ 12) | Separates backbone from resolution, adaptor and readout, which the existing x11 comparison confounds | Report; no gate. If DINOv2 ≈ DINOv3 within noise, say "self-supervised ViT features", not "DINOv3" |
| **E3 × E4** Readout and losses (one factorial) | Do the contrast readout and the calibration losses improve unseen-product detection and score consistency? | Contrast + losses improves pooled-category AUROC and recall at a global threshold without lowering per-category AUROC | Readout {original SSN (`abs`), contrast} × losses {original only, + all three} | Backbone, data, steps | Train: Small. Evaluate: V-cat, D-ext | **Pooled-category image AUROC** (all categories scored together with no per-category normalisation); standard deviation across categories of the mean normal score; recall at the S-val global threshold | 4 cells × 3 Small; then the two extreme cells × 3 Full (one is E1) | 16 + 18 | The 2×2 isolates readout from losses; training-free readouts (map max, map top-1 % − median, C) are computed from the same checkpoints at no cost | G3 |
| **E4b** Loss leave-one-out | Which of the three losses matters? | At least one loss has an effect above noise | Remove one loss at a time from the full objective | As above | Train: Small. Evaluate: V-cat, D-ext | As E3 | 3 × 3 Small | 12 | Only run if the 2×2 shows a loss effect; otherwise report the losses as a block | — |
| **E5** Calibration | How many normal images make a usable threshold on a new product? | Recall at fixed FPR saturates by K ≈ 20–30; the contrast readout narrows the gap between global and per-product thresholds | Threshold rule {global from S-val, per-product mean + kσ, per-product maximum (conformal)} × K ∈ {5, 10, 20, 30, 60} | Checkpoints from E1; 20 random draws of K train-normal images per category | T-ext, T-var (final); V-cat, D-ext (development) | Recall at measured FPR ≤ 1 % and ≤ 5 %; realised FPR on test normals; F1 at the threshold; threshold coefficient of variation across draws | No training | ≈ 2 | The conformal rule only guarantees FPR ≤ 1/(K+1): 16.7 % at K = 5, 3.2 % at K = 30, 1.6 % at K = 60. No low-FPR claim is made below the K that supports it. Specimen-correlated views reduce the effective K on Real-IAD-family data | Report |
| **E6** Training-data scaling | Does transfer depend on category count, image count, rig diversity or anomaly supervision? | No direction is assumed: the logs show a 25-product model beating 190-category models on MVTec | (a) categories {10, 30, 60, 146} at a fixed budget of ≈ 16 k images, half from each rig (7+3, 24+6, 48+12, 116+30 Variety+Real-IAD categories) — the budget is set by the 10-category arm, which uses all available Variety images; (b) rigs {Variety only, Real-IAD only, 15+15} at 30 categories and the same 16 k budget; (c) anomalous images {100 %, 10 %, 1 %} at Small scale | Recipe, steps | Train: Small subsets. Evaluate: V-cat, D-ext; (b) also T-riad for the Variety-only model at Full scale | — | (a) 4 × 3 and (b) 3 × 3 at ≈ 0.4 h each; (c) 3 × 3 Small; Variety-only Full × 3 (≈ 130 k images, ≈ 3 h each) | 21 + 9 | Tells which resource a practitioner should collect | Report; (b) backs falsifier 3 |
| **E7** Efficiency | What is the accuracy–cost position? | No directly comparable baseline is both more accurate and faster | Method | One GPU, same precision per comparison (fp32 and fp16 reported separately), batch 1 and batch 16, 200 warm-up + 1,000 timed iterations, each method at its own published input resolution | Synthetic input + one real target set | Total and trainable parameters, FLOPs, batch-1 latency (median, p95), batch-16 throughput, peak GPU memory (`torch.cuda.max_memory_allocated`), training time | No training | ≈ 1 | Raw JSON saved per method | G4 |
| **E8** Failure analysis | Where does the model fail systematically? | Failures concentrate in logical anomalies, very small defects, and saturated-score products | Post-hoc grouping of saved per-image scores | Frozen checkpoints | LOCO structural vs logical; defects binned by area (< 0.5 %, 0.5–2 %, > 2 %); texture vs object categories; AD2 lighting-shift subsets; per-category normal-score distributions | Miss rate per bin; false-positive examples; score histograms | No training | ≈ 1 | A limitations section with numbers; no method change allowed after it on final-test data | — |

**GPU-hour ledger (estimates).**

| Block | GPU-h |
|---|---|
| Minimum paper: E1 (34) + E1b (2) + E3×E4 factorial (34) + E5, E7, E8 (4) + baseline inference (≈ 12) | **≈ 86** |
| Recommended additions: E2 (14) + E6 (30) | ≈ 44 |
| Optional: E2 Full confirmations (12) + E4b (12) | ≈ 24 |
| Total | ≈ 154 |

At roughly 12 usable GPU-hours per day on a shared card, the minimum paper needs about 8 days of compute and the full plan about 14.

---

# 6. Statistical Reliability (Phase 6)

1. **Replicates, not seeds.** Three identical-config runs already differ by 0.014 image AUROC, so a seed does not pin a result. Use a fixed replicate list (seeds 0–4), 5 replicates for the final method at Full scale and 3 for every ablation arm.
2. **Reporting.** Mean ± standard deviation over replicates for every macro metric; per-category means in the supplement; raw per-category, per-replicate CSVs archived.
3. **No best-seed reporting.** Headline numbers are replicate means. Qualitative figures use the replicate with the median validation score.
4. **Paired comparison.** For two arms, compute the per-category difference of replicate means, then a hierarchical bootstrap (resample replicates within each arm and categories, 10,000 draws) for a 95 % confidence interval of the macro difference.
5. **Smallest effect of interest, fixed in advance:** 0.02 image AUROC, 0.02 AUPRO, 0.03 pooled-category AUROC, 3 percentage points of recall at fixed FPR.
6. **Decision rule.** An improvement is claimed only if the confidence interval excludes zero **and** the mean difference reaches the smallest effect of interest. If the interval excludes zero but the effect is smaller, report it as "detectable but small". Otherwise write "no difference detected at n replicates".
7. **Multiplicity.** The pre-registered primary comparisons are G1–G4 only; apply a Holm correction across those four. Everything else is labelled exploratory.
8. **Provenance.** Each number in the paper maps to a `run.json` (commit, config hash, replicate, library versions, GPU) and a per-image score file.

---

# 7. Contribution Validation (Phase 7)

| Question | Contribution 1: many-product supervised training for unseen-product detection | Contribution 2: product-invariant contrast readout and calibration losses | Contribution 3: efficiency |
|---|---|---|---|
| What exactly is new? | A leakage-controlled measurement of how a small discriminative head trained on ~146 products transfers to unseen products, with category, rig and data-scale factors separated | An image-score readout that only sees within-image differences, trained with two variance penalties, evaluated on cross-product score consistency | Nothing methodological; a same-hardware measurement |
| Closest existing work | AnomalyCLIP / AdaCLIP / AA-CLIP (auxiliary real masks, CLIP); AnomalyVFM (synthetic data, foundation models); ResAD (needs references) | CADA (class-agnostic score alignment); HierCore (global vs class thresholds) | AnomalyVFM, UniLEAD |
| Methodological or empirical? | Empirical | Methodological, modest | Empirical |
| Demonstrating experiment | E1 | E3×E4 factorial, E5 | E7 |
| Isolating ablation | E1b (source data), E6 (scale and rig), E2 (backbone) | The 2×2 cells; training-free readouts on the same checkpoints | — |
| Alternative explanation | The backbone does all the work; or target categories resemble source ones (addressed by the name-overlap and sibling subsets) | Gains come from the extra regularisation or batch duplication, not the readout; or only AUROC-neutral rescaling that per-product calibration would give anyway | Different input resolutions and precisions |
| What would invalidate it? | G1 or G2 fails | G3 fails; or per-product calibration with K = 10 removes any difference between readouts | A comparable baseline is both faster and more accurate |
| Still interesting without SOTA? | Yes, if G2 holds: it shows what supervised product diversity buys at a small fraction of the cost. If G2 fails it is a useful negative result but workshop-level | Only if the invariance metric improves clearly | Only as support |

**Claims the evidence could support (wording to use if the gates pass).**

- "A < 2 M-parameter head on a frozen self-supervised ViT, trained once on 146 products, detects anomalies on unseen products without reference images."
- "Supervised many-product training improves unseen-product detection over single-benchmark training by X ± Y."
- "A within-image contrast readout reduces cross-product variation of normal scores by X and improves pooled-category AUROC by Y."

**Claims not to make.** First unified method; first DINOv3 anomaly detector (Dinomaly2 and AnomalyVFM precede it); state of the art; generalisation to all products (logical anomalies and unseen rigs already fail in the logs: LOCO ≈ 0.5–0.6, AD2 public 0.615); "zero-shot" for any thresholded result.

---

# 8. Implementation Plan (Phase 8) — nothing implemented yet

| Priority | Task | Code changes | Dependencies | Compute | Expected output |
|---|---|---|---|---|---|
| **P0-1** | Version control and run registry | `git init`; write `run.json` per run; abort if the output directory exists | Your permission to modify the repo | 0 | Tagged baseline commit |
| **P0-2** | Split v2 manifests | One script that emits S-train, S-val, V-cat, T-var manifests from the jsons with specimen grouping and drops unmasked anomalies; a ~30-line manifest dataset class used by the existing trainer in place of the json pooling | P0-1 | 0 | Committed CSV manifests + leakage-check script (Section 3.5) |
| **P0-3** | Obtain external targets | None (download VisA, MPDD, BTAD to the NAS; register for the AD2 server) | Your approval; disk on NAS | 0 | Datasets with checksums; datamodule smoke tests |
| **P0-4** | One evaluation script | Extend `audit/scripts/eval_crossdataset.py`: manifest/target loaders for VisA, MPDD, BTAD, Variety categories; add image AP, F1-max, pooled-category AUROC; always dump per-image S, C and map statistics; AD2-private export in the server's format | P0-2, P0-3 | 0 | Verified against existing MVTec numbers of X12b |
| **P0-5** | One calibration script | Extend `audit/scripts/ksweep_fpr0.py`: random K draws from train-normal lists, one variance estimator, global threshold from S-val | P0-4 | 0 | Recall/FPR tables with draw-to-draw spread |
| **P0-6** | Freeze the protocol | A short protocol file in the repo containing Sections 3 and 6 and the gate definitions | P0-1 | 0 | Protocol tag; any later change is visible in history |
| **P1-1** | Headline model | Config for split v2 (no model change) | P0-2 | 30 | 5 Full replicates |
| **P1-2** | Matched-source runs | Config and manifest for the MVTec AD test split as source | P0-3 | < 2 | E1b |
| **P1-3** | Readout × loss factorial | Configs only (`score_mode`, loss weights already exist) | P0-2 | 34 | E3×E4 |
| **P1-4** | External baselines | Thin wrappers that run each official model and write the shared per-image score format | P0-3, P0-4, baseline availability (Section 4) | ≈ 12 | Baseline rows scored by our metric script |
| **P1-5** | Efficiency benchmark | One timing script that saves raw JSON | P1-4 | 1 | E7 |
| **P1-6** | Calibration and failure analysis | None beyond P0-5 | P1-1 | 3 | E5, E8 |
| **P1-7** | Statistics | Bootstrap script over the saved CSVs | P1-1, P1-3 | 0 | Tables with CIs and gate verdicts |
| **P2-1** | Backbone ablation | Configs; a smoke test that the DINOv2 timm model works through the existing `timm:` path (unverified); WRN at 512 px with `fusion_upsample: false` | P0-2 | 14–26 | E2 |
| **P2-2** | Data scaling and rig ablation | Subset manifests | P0-2 | 30 | E6 |
| **P2-3** | Retrain one CLIP-family baseline on our source data | Data-format adapter | Baseline training code (Section 4); may exceed 16 GB | Unknown | A source-matched baseline row |
| **P3-1** | Mixed supervision | Honour `is_segmented` in the pooled trainer; label-fraction manifests | P0-2 | ≈ 20 | Label-efficiency curve |
| **P3-2** | LoRA / partial unfreezing; ViT-B | New code | — | High | Optional rows |
| **P3-3** | Setting A pilot (normal-only, MVTec-15 joint) | Use the upstream trainer with a pooled datamodule | — | ≈ 6 | Go/no-go for a separate paper |

No architecture change and no refactor is required for P0–P1: every model variant needed is already selectable by configuration.

---

# D. Publication Roadmap (Phase 9)

**ICIP 2027 as posted on 2026-11-13.** The official call-for-papers page now lists: paper deadline **31 March 2027** (regular and special-session papers; also the 9-page OJ-SP track), reviews to authors 25 June, rebuttal 7 July, notification 6 August, final paper 11 August 2027; up to 5 pages of technical content plus an optional sixth page for references; double-anonymous review with rebuttal; conference 29 Nov – 3 Dec 2027 in Singapore. The 31 March date is also on the IEEE SPS listing, which was read directly. The other dates and the page limit were read through a summarising fetch because the site blocked a direct request, so open https://2027.ieeeicip.org/call-for-papers/ once yourself before relying on them.

| Role | Venue | Deadline status | Evidence needed |
|---|---|---|---|
| **Primary** | IEEE ICIP 2027 | 31 Mar 2027 (see above) | The minimum scope below: clean transfer results with replicates, matched-source row, two or three external baselines, readout/loss factorial, calibration curve, efficiency table. Five pages forces one main table, one ablation table, one figure |
| **Backup** | BMVC 2027, or a CVPR/ICCV 2027 anomaly-detection workshop | Not announced. BMVC 2026 was 29 May 2026. No CVPR 2027 workshop list or VAND/VISION 2027 page exists yet | The same plus E2 (backbone), E6 (data scaling and rig ablation) and E8 (failure analysis); the longer format can hold them |
| **Ambitious** | CVPR 2028 | Not announced | A methodological step beyond the current recipe (e.g. a readout or training scheme that closes the unseen-rig gap), a source-matched retrained baseline, and gates G1–G3 passed with margin |


**Milestones (dates assume the ICIP 2027 date above; shift together if it moves).**

| # | Milestone | Window | Exit criterion |
|---|---|---|---|
| 1 | Protocol freeze | 16–27 Nov 2026 | P0-1, P0-6 tagged; this document's open questions answered |
| 2 | Dataset validation | 23 Nov – 11 Dec 2026 | P0-2, P0-3 done; leakage checks pass; manifests committed |
| 3 | Evaluation tooling | 30 Nov – 18 Dec 2026 | P0-4, P0-5 reproduce X12b's logged MVTec numbers |
| 4 | Baseline reproduction | 7 Dec 2026 – 15 Jan 2027 | Each baseline reproduces a published number on one dataset within 1 point before it is used |
| 5 | Main experiments | 14 Dec 2026 – 22 Jan 2027 | E1, E1b complete; recipe frozen and tagged **before** T-tier scoring |
| 6 | Ablations | 11 Jan – 12 Feb 2027 | E3×E4; E2 and E6 if compute allows |
| 7 | Efficiency | 8–12 Feb 2027 | E7 raw outputs saved |
| 8 | Statistical analysis and gates | 8–19 Feb 2027 | G1–G4 verdicts written down; scope decision |
| 9 | Paper drafting | 15 Feb – 12 Mar 2027 | Full draft |
| 10 | Internal review | 12–24 Mar 2027 | Every number traced to `run.json`; hostile read-through |
| 11 | Submission | by the deadline | Paper, split files and evaluation script packaged |

**Minimum publishable scope.** E1 + E1b + the readout/loss factorial + E5 + E7 + two or three directly comparable baselines, on T-ext (at least VisA and MPDD) and T-var, with replicate statistics. E2, E6 and E8 strengthen the paper but can move to a longer version.

---

# B. Experimental Protocol (summary card)

| Item | Rule |
|---|---|
| Source training data | S-train: 90 % of specimens of 116 Variety + 30 Real-IAD categories, official train+test pooled, unmasked anomalies removed (≈ 266 k images) |
| Validation | S-val (source specimens): over-fitting and global threshold. V-cat (20 unseen Variety categories) and D-ext (MVTec AD, LOCO, AD2 public): recipe decisions only |
| Checkpoint | Fixed schedule, last epoch; no per-run selection |
| Final test | T-ext: VisA, MPDD, BTAD (after download; full metrics, used in the gates) and AD2 private (server metrics only, separate table). T-var: 24 unseen Variety categories. Scored once after the recipe tag |
| Calibration | Global threshold from S-val normals; or K ∈ {5, 10, 20, 30, 60} train-normal images of the target, 20 random draws; never test images, never anomalous target images |
| Baseline comparison | Same test images and one metric script; zero-reference rank metrics compared with zero-shot methods; thresholded metrics compared only under the same K; data-access differences stated per row |
| Metrics | Image AUROC, image AP, pixel AUROC, pixel AP, AUPRO; pooled-category AUROC; recall at measured FPR; F1-max as context |
| Statistics | 5 replicates (final), 3 (ablations); mean ± SD; hierarchical bootstrap CI; smallest effects fixed in advance; Holm over G1–G4 |

---

# C. Prioritized Experiment Backlog

| ID | Priority | Depends on | Datasets | Reusable code | Missing | Est. GPU-h | If it succeeds | If it fails |
|---|---|---|---|---|---|---|---|---|
| P0-1…6 | P0 | Permission; downloads | All | Existing trainer and scripts | Manifests, leakage checks, evaluation and calibration extensions, run registry | 0 | Experiments can start | Nothing downstream is trustworthy |
| E1 | P1 | P0 | S-train; T-ext; T-var; D-ext | `train.py` pooled path; `eval_crossdataset.py` | Split-v2 config | 34 | Reference numbers; G1 testable | Claim narrowed to T-var or stopped |
| E1b | P1 | P0-3 | MVTec AD test as source; VisA/MPDD/BTAD/T-var as targets | Same | One manifest | < 2 | Scale effect shown (G2) | Paper becomes a negative result on data scale |
| E3×E4 | P1 | P0-2 | S-train Small/Full; V-cat; D-ext | `score_mode` and loss switches exist | Pooled-category metric | 34 | Contribution 2 stands (G3) | Contribution 2 reduced to one ablation row |
| Baselines | P1 | P0-3, P0-4 | T-ext, T-var | Official repos (Section 4) | Output wrappers | ≈ 12 | Comparison table | Rows marked "not reproducible" with the reason |
| E5 | P1 | E1 | T-ext, T-var | `ksweep_fpr0.py`, `score_common.py` | Random draws | 2 | Calibration curve | Report that thresholds are unstable at small K |
| E7 | P1 | Baselines | — | `audit/scripts/flops.py`, `params.py` | Timing script | 1 | Efficiency table (G4) | Numbers reported without a claim |
| E8 | P1/P2 | E1 | LOCO, AD2, per-size bins | `audit/scripts/loc_by_size.py` | Grouping script | 1 | Limitations section | — |
| E2 | P2 | P0-2 | S-train Small | `timm:` backbone path | DINOv2 smoke test | 14–26 | Backbone contribution quantified | Wording changes to "self-supervised ViT" |
| E6 | P2 | P0-2 | S-train subsets; T-riad | Same | Subset manifests | 30 | Guidance on what data to collect | Still reportable (no direction assumed) |
| E4b | P2 | E3×E4 positive | S-train Small | Same | — | 12 | Per-loss attribution | Losses reported as a block |

---

# E. Critical Reviewer Assessment

| # | Likely reason for rejection | Evidence that answers it | Smallest experiment |
|---|---|---|---|
| 1 | "Limited novelty: a known detector with a newer backbone." | Show the contribution is the training regime and the readout, not the backbone | E1b (matched source) and the 2×2 readout/loss factorial |
| 2 | "Unfair comparison: 266 k labelled source images against baselines trained on ~1.7 k." | A row with identical data access | E1b: our model trained on the MVTec test set, tested on VisA — minutes of compute |
| 3 | "Benchmarks were used for model selection." | A written protocol, untouched targets, a recipe tag preceding test evaluation | E1 on VisA + MPDD + T-var with MVTec shown only as a development target |
| 4 | "Improvements are within noise." | Replicates, confidence intervals, effects fixed in advance | 5 Full replicates of the final model and 3 per ablation arm |
| 5 | "The method is not zero-shot; it needs normal images of the target." | Separate zero-reference rank metrics from K-normal-shot thresholded metrics; show the K curve | E5 |
| (6) | "Target categories resemble source ones." | Results with and without name-overlapping and sibling categories | Free: a second macro-average from the E1 CSVs |

---

# F. Top 5 Immediate Actions (strict order)

1. **Answer the three blocking questions:** may the repo be put under version control and modified; may VisA, MPDD and BTAD be downloaded to the NAS; is the single shared 16 GB GPU the only compute until the deadline.
2. **Freeze the protocol** (split v2, selection rule, gates, smallest effects) as a tagged file before any new run.
3. **Build the manifests and leakage checks**, and verify the evaluation script by reproducing X12b's logged MVTec numbers.
4. **Run the two cheapest decisive experiments first:** E1b (matched source, < 2 GPU-h) and one Small-tier replicate of the headline recipe on split v2, scored on V-cat and the development targets only.
5. **Verify each external baseline on one published number** before investing in the full comparison; then launch the 5 Full replicates of E1.
