# Reproducing the study

**Environment.** Python 3.12, `torch==2.7.1+cu128`, `torchvision==0.22.1+cu128`, `timm==1.0.28`,
`albumentations==2.0.8`, OpenCV, NumPy, SciPy, pandas, scikit-learn, matplotlib (`requirements-ussn.txt`).
One 16 GB GPU. The pilots (P-0 to P-2) used `train.py` and `requirements.txt` instead.

**Data.** Real-IAD Variety and Real-IAD (Hugging Face, gated, CC BY-NC-SA 4.0), VisA (CC BY 4.0), BTAD,
MVTec AD. Expected layout under `datasets/`: `realiad_variety/{realiad_variety_512,realiad_variety_jsons}`
(from `datamodules/setup/prepare_variety.py`), `realiad/{realiad_1024,realiad_jsons}`, `mvtec/`,
`external/{VisA,BTAD}`. For speed, pack images into one blob and name it in `USSN_PACKS`:

    python -m ussn.pack --source variety --out datasets/pack/variety

**Settings.** `scripts/env.sh` is sourced by every script; put machine paths in `scripts/env.local.sh`
(ignored by git): `USSN_RUNS` (checkpoints and score files), `USSN_PACKS`.

**Runs.** `scripts/exp_*.sh` train and score; each run writes `meta.json` with arguments, commit,
category folds, GPU and timing, and refuses to overwrite. `docs/research/gpu_ledger.csv` logs GPU time.
Runs are paired but not bit-reproducible (two identical configurations of one seed differed by 0.004 AUROC
and up to 0.04 SR@5), which is why every comparison uses three replicates.

**Tests.** `pytest tests` checks AUROC, AP and AUPRO against reference implementations, the threshold
rules on simulated products, and the disjointness of all image lists. Final-test lists cannot be
loaded before the tag `protocol-v2-frozen-method` exists.

**Tables and figures.** `analysis/make_paper_assets.py` rebuilds every number of the paper from score files.
