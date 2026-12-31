# UniSSN: One Model, One Threshold for Unseen Industrial Products

**UniSSN** (Universal SuperSimpleNet) is one light anomaly detector for industrial products it has never seen. The head of
SuperSimpleNet runs on frozen DINOv3 features and is trained once, with defect masks of many products.

**Product-blind calibration** is an extension that gives this model one threshold: K heads share the backbone, each ignores one fold
of the products, and their scores on the ignored products set the threshold. A few normal images of a new product adjust it.

Built on [SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) (MIT, see `LICENSE`). Research code, unpublished.

## Results

48 Real-IAD Variety products locked until the method was frozen, three seeds, in percent. SR@5 is the recall at the one
threshold that gives 5 % false positives over all products.

| | AUROC | SR@5 | Pixel AP |
|---|---|---|---|
| AnomalyCLIP, released weights | 69.1 | 15.5 | 36.8 |
| AnomalyVFM, released weights | 80.6 | 36.5 | 43.7 |
| SuperSimpleNet, WideResNet-50, same training | 78.6 | 30.2 | 36.0 |
| **UniSSN-B**: the same head on DINOv3 ViT-B | **85.0** | **44.0** | **50.5** |
| UniSSN-B + product-blind calibration | 85.2 | 47.1 | 52.7 |

With the same 16,000 training images for all: AnomalyCLIP (retrained) SR@5 19.9, UniSSN-B 45.3, with product-blind calibration 45.9.
With the same heads but cross-validation over images instead of products, the source threshold gives 39.3 % false positives
instead of 1.4 %; ranking is the same, so product-blind heads serve the threshold, not the ranking.

At a 5 % target the source-only threshold gives 1.4 % false positives and 34.8 % recall, and 4.0 % and 56.2 % with five
normal images. Limits: the released detectors were not trained on Variety, and on other imaging set-ups (Real-IAD,
VisA, BTAD, MVTec AD) AnomalyVFM has the higher AUROC. See `docs/research/RESEARCH_STATUS.md`.

## Reproduce

```bash
pip install -r requirements-ussn.txt          # Python 3.12; data layout: docs/research/REPRODUCIBILITY.md
scripts/final.sh train B 0                    # also seeds 1 and 2, and size S
scripts/final.sh score B
scripts/external.sh anomalyvfm                # and anomalyclip; needs their official repositories
for x in H C M W; do scripts/posthoc.sh $x; done
python analysis/make_paper_assets.py compute  # scores -> results/final/*.json
python analysis/make_paper_assets.py render   # json -> LaTeX tables and numbers (works without data)
docs/paper/build.sh
pytest tests
```

| Path | Content |
|---|---|
| `ussn/` | Data, backbones and heads, joint trainer, scorer, metrics, calibration |
| `analysis/`, `tools/` | Tables, figures, failure analysis; external detectors, benchmark |
| `configs/ussn/`, `splits/final_v2.json` | Recipe and product roles |
| `results/final/` | All final numbers |
| `docs/research/` | Status, protocol, decisions, claims, failures, GPU ledger |
| `docs/paper/unified/` | The manuscript; `MERGE_NOTES.md` says how it was merged from the two earlier drafts (`docs/paper/`, `docs/paper/icip2027/`) |

# Earlier pilots

The rest of this page describes the first pilots (`train.py`), kept for the record.

## Layout

| Path | Content |
|---|---|
| `model/feature_extractor.py` | Frozen DINOv3 features (blocks 6 and 10), fusion, RMS normalisation |
| `model/supersimplenet.py` | Adaptor, segmentation and score heads, `abs` / `contrast` readout, Perlin feature-noise generator |
| `common/loss.py` | Focal loss. The truncated-L1 term and the three calibration losses are in `train_residual()` |
| `train.py` | Entry point. The pooled multi-product loop is `train_residual()` / `main_realiad_residual()`; "residual" is a historical name, no residual features are used |
| `datamodules/realiad_multi.py` | Real-IAD / Real-IAD Variety pooled across products |
| `tools/eval_fewshot.py` | Per-product evaluation and metrics (`--official-test`, `--dump-csv`) |
| `tools/make_p1_subsets.py` | Fixed-budget training lists for pilot P-1 |
| `audit/scripts/` | Cross-dataset evaluation, operating points, pilot analysis |
| `configs/` | The configurations behind the reported pilots |
| `splits/` | Product splits (120/20/20 is the clean one; in `split_160_all.json` val and test are inside train) |
| `results/paper_pilot/` | `summary.csv`, `per_category.csv`, per-image scores (`scores_*.csv.gz`), P-1 training lists |
| `logs/` | Training and evaluation logs of the pilots (progress bars thinned) |
| `docs/research/` | Audit, protocol, protocol review (the governing protocol) and pilot results |
| `docs/paper/` | LaTeX source |

The documents in `docs/research/` cite files and line numbers of the original research
repository. Files that were not needed here (old configs, logs, notes) are not included.

## Pilot results

Image AUROC on 40 Real-IAD Variety products not used for training, official test lists.
"vs AnomalyVFM" is the mean per-category difference to the RADIO numbers its authors
publish (39 shared categories, different input resolution), with a 95 % bootstrap interval.

| Run | Training data | Image AUROC | vs AnomalyVFM |
|---|---|---|---|
| P-0 `variety_e7` (1 run) | 120 products, about 148k images | 0.828 | +0.031 [+0.004, +0.057] |
| P-0 `riad25_e7` (1 run) | Real-IAD, 25 products, different imaging set-up | 0.671 | -0.126 [-0.162, -0.091] |
| P-1, 15 products (3 runs) | 16k images | 0.785 ± 0.006 | -0.013 [-0.036, +0.011] |
| P-1, 60 products (3 runs) | 16k images | 0.784 ± 0.007 | -0.013 [-0.038, +0.012] |
| P-1, 120 products (3 runs) | 16k images | 0.794 ± 0.005 | -0.003 [-0.027, +0.021] |
| P-2, 120 products + contrast readout + 3 losses (3 runs) | 16k images | 0.780 ± 0.002 | -0.017 [-0.044, +0.008] |

P-0 and P-1 also differ in augmentation and mask downsampling, so the effect of the number
of images is not isolated yet. Details: `docs/research/P0_RESULTS_2026-12-08.md` and
`docs/research/P1_P2_RESULTS_2026-12-26.md`.

## Usage

```bash
pip install -r requirements.txt

# data: Real-IAD and Real-IAD Variety (gated on Hugging Face, CC BY-NC-SA 4.0), not included
REALIAD_VARIETY_RAW=/path/to/Real-IAD_Variety python datamodules/setup/prepare_variety.py

# train one P-1 arm
tar -xzf results/paper_pilot/p1/subsets.tar.gz -C results/paper_pilot/p1
python train.py realiad_residual --config configs/variety_e7_val.yaml \
    --set setup_name=my_run --set seed=0 --set augment=true --set mask_downsample=any \
    --set train_subset_file=results/paper_pilot/p1/subsets/rep0_n120.txt

# all P-1 / P-2 runs, then the analysis (the analysis alone runs from the committed scores)
./run_paper_p1.sh
python audit/scripts/paper_p1_analyze.py
```

The analysis scripts need AnomalyVFM's published per-category results, which are not
redistributed here:

```bash
mkdir -p results/paper_pilot/p0/external
curl -L -o results/paper_pilot/p0/external/anomalyvfm_radio_real_iad_variety.csv \
  https://raw.githubusercontent.com/MaticFuc/AnomalyVFM/main/results/radio/industrial/real_iad_variety/result.csv
python audit/scripts/paper_p0_compare.py --ours results/paper_pilot/p0/scores_variety_e7.csv.gz \
  --ref results/paper_pilot/p0/external/anomalyvfm_radio_real_iad_variety.csv
```
