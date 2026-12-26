"""Đo RMS trung bình của feature map trên các sản phẩm TRAIN, dùng làm
`feature_norm_scale` cho `feature_norm: rms`.

BẮT BUỘC chạy lại mỗi khi đổi backbone hoặc image_size: thang feature khác nhau
tới hàng chục lần (ConvNeXt-B@256 ≈ 5.2 · ViT-S@512 ≈ 20.2). Để sai thì KHÔNG
crash, loss vẫn giảm đẹp, kết quả ra rác — cùng loại bẫy với noise_std (doc 05).

    python tools/measure_feature_rms.py --config CFG [--write] [--n-img 16]

--write ghi thẳng giá trị đo được vào khoá feature_norm_scale của config.
"""
import argparse, re, sys
from pathlib import Path

import numpy as np
import torch
from anomalib.data.utils import Split
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anomalib.data.datasets.image.realiad import CATEGORIES  # noqa: E402
from datamodules.mvtec import MVTec  # noqa: E402
from datamodules.realiad_multi import HOLDOUT, RealIADMultiDataset  # noqa: E402
from model.feature_extractor import FeatureExtractor  # noqa: E402
from train import build_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--n-img", type=int, default=16)
ap.add_argument("--write", action="store_true")
a = ap.parse_args()

c = build_config("realiad_residual", config_path=a.config, verbose=False)
# Hai che do:
#   feature_norm=rms : do rms cua feature map SAU cat (khong norm) -> ghi feature_norm_scale
#   layer_norm=rms   : moi tang duoc dua ve rms 1 roi nhan layer_norm_scale, nen hang so
#                      can la rms cua TANG DAU (truoc cat) de giu dung thang E13 (0.19)
#                      -> do voi layer_norm tat, chi lay stage dau -> ghi layer_norm_scale
mode = "layer" if c.get("layer_norm", "none") == "rms" else "feature"
layers_for_measure = c["layers"][:1] if mode == "layer" else c["layers"]
fe = FeatureExtractor(c["backbone"], layers_for_measure, c["patch_size"], c["image_size"]).cuda().eval()
print(f"[mode] {mode}  -> do tren layers {layers_for_measure}, ghi vao {'layer_norm_scale' if mode=='layer' else 'feature_norm_scale'}")
print(f"[shape] {c['backbone']} {c['layers']} @{c['image_size'][0]} -> {fe.feature_dim}")
fe._logged_stats = True

tsrc = MVTec(root=Path(c["datasets_folder"]) / "mvtec", category="bottle",
             image_size=c["image_size"])
if c.get("split_file"):
    import json as _json
    train_cats = c.get("train_categories") or _json.load(open(c["split_file"]))["train"]
else:
    holdout = c.get("holdout_categories") or HOLDOUT
    train_cats = c.get("train_categories") or [x for x in CATEGORIES if x not in holdout]
root = Path(c["datasets_folder"]) / c.get("realiad_root", "realiad")
rng = np.random.default_rng(0)
per = {}
for cat in train_cats:
    ds = RealIADMultiDataset(
        root=root, categories=[cat],
        resolution=c.get("realiad_resolution") or "realiad_1024",
        json_dir=c.get("realiad_json_dir") or "realiad_jsons",
        transform=tsrc.transform_train, split=Split.TRAIN,
        n_reference=c.get("n_references") or 8,
        max_normal_per_category=c.get("max_normal_per_category"),
        per_view=c.get("per_view", False), seed=c["seed"])
    pick = rng.choice(len(ds), size=min(a.n_img, len(ds)), replace=False).tolist()
    vals = []
    with torch.no_grad():
        for b in DataLoader(Subset(ds, pick), batch_size=8, num_workers=6):
            f = fe(b["image"].cuda())
            vals += f.pow(2).mean((1, 2, 3)).sqrt().cpu().tolist()
    per[cat] = float(np.mean(vals))
    print(f"  {cat:<20} rms {per[cat]:.3f}", flush=True)

v = np.array(list(per.values()))
scale = float(v.mean())
print(f"\nfeature_norm_scale = {scale:.4f}")
print(f"  dải {v.min():.2f} .. {v.max():.2f}  (max/min {v.max()/v.min():.2f}x)  std {v.std():.3f}")

if a.write:
    p = Path(a.config); s = p.read_text()
    key = "layer_norm_scale" if mode == "layer" else "feature_norm_scale"
    if re.search(rf"^{key}:.*$", s, re.M):
        s = re.sub(rf"^{key}:.*$", f"{key}: {scale:.4f}", s, flags=re.M)
    else:
        s += f"\n{key}: {scale:.4f}\n"
    p.write_text(s)
    print(f"[write] đã ghi vào {p}")
