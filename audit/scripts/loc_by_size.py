"""Khoanh vùng ĐÚNG CHỖ hay không, tách theo KÍCH THƯỚC lỗi.

    python audit/scripts/loc_by_size.py --checkpoint CKPT --config CFG \
        [--split val|test] [--max-per-cat 60]

VÌ SAO CẦN THƯỚC NÀY: AP-loc và AUPRO gộp mọi lỗi lại một số. Nhưng đo trên 30 ảnh lỗi
của sản phẩm chưa thấy (E7 Variety ep4) thì chất lượng khoanh vùng phụ thuộc gần như
hoàn toàn vào DIỆN TÍCH lỗi, không phải loại lỗi:

    < 0.5% diện tích   đỉnh map nằm trong vùng lỗi 22%   top-1% precision 0.07
    0.5 - 2%                                      33%                     0.38
    > 2%                                          58%                     0.62

Lý do vật lý: ViT patch-16 @512 cho lưới token 32x32, nên một vết xước chiếm 0.17%
diện tích chỉ nằm trên ~1.7 ô. Thông tin không mất trong head — nó chưa bao giờ vào head.

Ba con số in ra, đều là thứ khách hàng nhìn thấy:
    dinh_trung   : đỉnh của map có nằm trong vùng lỗi thật không (chỉ đúng chỗ chưa)
    cham         : vùng top-1% có chạm vùng lỗi không (khoanh có dính lỗi chưa)
    prec         : bao nhiêu phần của vùng top-1% thực sự là lỗi
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from anomalib.data.utils import Split  # noqa: E402
from datamodules.mvtec import MVTec  # noqa: E402
from datamodules.realiad_multi import RealIADMultiDataset  # noqa: E402
from model.supersimplenet import SuperSimpleNet  # noqa: E402
from train import build_config  # noqa: E402

BINS = ((0.0, 0.005, "< 0.5%"), (0.005, 0.02, "0.5 - 2%"), (0.02, 1.01, "> 2%"))


@torch.no_grad()
def _infer(model, x, tile: int):
    """Suy luan thuong (tile=1) hoac theo o chong nhau (tile>=2), tra map da sigmoid."""
    if tile <= 1:
        return torch.sigmoid(model(x)[0])
    b, _, H, W = x.shape
    # o chong nhau 50%: voi tile=2 -> 3 vi tri moi truc, buoc = kich thuoc o / 2
    ts = H // tile
    step = ts // 2 if tile > 1 else ts
    ys = list(range(0, H - ts + 1, step)) or [0]
    xs = list(range(0, W - ts + 1, step)) or [0]
    acc = torch.zeros(b, 1, H, W, device=x.device)
    cnt = torch.zeros(1, 1, H, W, device=x.device)
    for y0 in ys:
        for x0 in xs:
            crop = x[:, :, y0:y0 + ts, x0:x0 + ts]
            # dua o ve dung do phan giai model duoc train -> moi token nhin it px goc hon
            up = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False)
            m = torch.sigmoid(model(up)[0])
            m = F.interpolate(m, size=(ts, ts), mode="bilinear", align_corners=False)
            acc[:, :, y0:y0 + ts, x0:x0 + ts] += m
            cnt[:, :, y0:y0 + ts, x0:x0 + ts] += 1
    return acc / cnt.clamp(min=1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--max-per-cat", type=int, default=60, help="ảnh LỖI mỗi category")
    ap.add_argument("--res", type=int, default=256, help="độ phân giải khi chấm")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1,
                    help="chia anh thanh TILExTILE o CHONG NHAU, moi o dua vao model o "
                         "dung do phan giai cua config (512), roi ghep map lai. Kiem tra "
                         "gia thuyet 'nut that la stride cua dac trung': tile=2 cho moi "
                         "token nhin 8px goc thay vi 16px. Anh dau vao MOI LAN van la 512.")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = build_config("realiad_residual", config_path=a.config,
                       overrides=a.overrides, verbose=False)
    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg)
    model.load_model(a.checkpoint)
    model.to(device).eval()
    model.feature_extractor._logged_stats = True

    split = json.load(open(cfg["split_file"]))
    cats = split[a.split]
    tf = MVTec(root=Path(cfg["datasets_folder"]) / "mvtec", category="bottle",
               image_size=cfg["image_size"]).transform_eval

    per_bin = defaultdict(lambda: {"n": 0, "peak": 0, "touch": 0, "prec": []})
    per_cat = {}
    for c in cats:
        ds = RealIADMultiDataset(
            root=Path(cfg["datasets_folder"]) / cfg.get("realiad_root", "realiad"),
            categories=[c], transform=tf, split=Split.TEST,
            resolution=cfg.get("realiad_resolution") or "realiad_1024",
            json_dir=cfg.get("realiad_json_dir") or "realiad_jsons",
            n_reference=8, max_normal_per_category=cfg.get("max_normal_per_category"),
            seed=cfg["seed"],
        )
        idx = [i for i in range(len(ds))
               if ds.samples.iloc[i].label_index == 1 and ds.samples.iloc[i].mask_path]
        rng = np.random.default_rng(cfg["seed"])
        if len(idx) > a.max_per_cat:
            idx = list(rng.choice(idx, a.max_per_cat, replace=False))
        sub = torch.utils.data.Subset(ds, idx)
        cstat = {"n": 0, "peak": 0, "touch": 0}
        for b in DataLoader(sub, batch_size=a.batch_size, num_workers=6):
            amap = _infer(model, b["image"].to(device), a.tile)
            amap = F.interpolate(amap, size=(a.res, a.res), mode="bilinear",
                                 align_corners=False)[:, 0].cpu().numpy()
            gt = F.interpolate(b["mask"].unsqueeze(1).float(), size=(a.res, a.res),
                               mode="nearest")[:, 0].numpy() > 0.5
            for m, g in zip(amap, gt):
                if g.sum() == 0 or g.all():
                    continue
                frac = float(g.mean())
                py, px = np.unravel_index(m.argmax(), m.shape)
                top = m >= np.percentile(m, 99)
                hit = float((top & g).sum()) / max(int(top.sum()), 1)
                for lo, hi, name in BINS:
                    if lo <= frac < hi:
                        d = per_bin[name]
                        d["n"] += 1
                        d["peak"] += bool(g[py, px])
                        d["touch"] += hit > 0
                        d["prec"].append(hit)
                        break
                cstat["n"] += 1
                cstat["peak"] += bool(g[py, px])
                cstat["touch"] += hit > 0
        if cstat["n"]:
            per_cat[c] = cstat
            print(f"  {c:<28} n={cstat['n']:4d}  dinh_trung {cstat['peak']/cstat['n']:.0%}"
                  f"  cham {cstat['touch']/cstat['n']:.0%}", flush=True)

    print(f"\n  {'kich thuoc loi':<14}{'n':>6}{'dinh_trung':>12}{'cham':>8}{'prec':>8}")
    tot = {"n": 0, "peak": 0, "touch": 0, "prec": []}
    for _, _, name in BINS:
        d = per_bin.get(name)
        if not d or not d["n"]:
            continue
        print(f"  {name:<14}{d['n']:>6}{d['peak']/d['n']:>11.0%}{d['touch']/d['n']:>8.0%}"
              f"{np.mean(d['prec']):>8.3f}")
        for k in ("n", "peak", "touch"):
            tot[k] += d[k]
        tot["prec"] += d["prec"]
    if tot["n"]:
        print(f"  {'TAT CA':<14}{tot['n']:>6}{tot['peak']/tot['n']:>11.0%}"
              f"{tot['touch']/tot['n']:>8.0%}{np.mean(tot['prec']):>8.3f}")


if __name__ == "__main__":
    main()
