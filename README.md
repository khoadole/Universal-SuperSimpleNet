# Universal-SuperSimpleNet

Research code for a study of supervised, many-product anomaly detection: one small
discriminative head on a frozen DINOv3 ViT-S/16, trained once on many industrial products
with pixel masks and tested on products it never saw, without reference images.

Built on [SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) (MIT, see `LICENSE`).
Work in progress: everything below is development evidence, not a final benchmark.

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
