"""Điểm vận hành MVTec trên ĐÚNG con số triển khai C = S×(top1%−median).

Sửa lỗi audit P0 2026-09-01: fp_operating_point.py cũ chấm bằng S (điểm head thô),
còn calibrate.py/predict.py giao cho khách ngưỡng trên C. Script này:
  1. một lần forward → cả S lẫn C (qua tools/score_common, đã parity-test);
  2. bảng ngưỡng per-product mean+3σ/5σ cho CẢ S và C (đối chiếu bảng cũ);
  3. ngưỡng ORDER-STATISTIC (conformal k=1): thr = max(30 ảnh calib)
     → đảm bảo phân phối-tự-do FPR biên ≤ 1/(n+1) = 3.2% @ n=30;
  4. ngưỡng chung (q0.99/q0.999/max pooled) trên C;
  5. dump C,S,label từng ảnh ra audit/out/mvtec_scores_C.csv cho bước validate gate.

Protocol GIỮ NGUYÊN bản cũ để so được: calib = 30 ảnh đầu split train (normal),
test = split test chính thức. Fp32, batch 16.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from model.supersimplenet import SuperSimpleNet          # noqa: E402
from tools.score_common import deployed_readout          # noqa: E402
from train import build_config                           # noqa: E402
from datamodules.mvtec import MVTec                      # noqa: E402


@torch.no_grad()
def score_ds(model, ds, device, bs, margin):
    out = {"C": [], "S": [], "label": []}
    for b in DataLoader(ds, batch_size=bs, num_workers=6, shuffle=False):
        r = deployed_readout(model, b["image"].to(device), margin)
        out["C"].append(r["C"].cpu())
        out["S"].append(r["S"].cpu())
        out["label"].append(b["label"])
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-calib", type=int, default=30)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--out-csv", default="audit/out/mvtec_scores_C.csv")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = build_config("realiad_residual", config_path=a.config, verbose=False)
    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg)
    model.load_model(a.checkpoint)
    model.to(device).eval()
    model.feature_extractor._logged_stats = True

    from anomalib.data.datasets.image.mvtecad import CATEGORIES
    root = Path(cfg["datasets_folder"]) / "mvtec"
    calib, test = {}, {}
    rows = []
    for c in CATEGORIES:
        dm = MVTec(root=root, category=c, image_size=cfg["image_size"],
                   eval_batch_size=a.batch_size, num_workers=6)
        dm.setup()
        tr = score_ds(model, dm.train_data, device, a.batch_size, a.margin)
        te = score_ds(model, dm.test_data, device, a.batch_size, a.margin)
        calib[c] = {k: tr[k][: a.n_calib] for k in ("C", "S")}
        test[c] = te
        for i in range(len(te["C"])):
            rows.append((c, "test", int(te["label"][i]),
                         float(te["C"][i]), float(te["S"][i])))
        for i in range(len(tr["C"])):
            rows.append((c, "train", 0, float(tr["C"][i]), float(tr["S"][i])))
        print(f"  {c:<14} calib C mu={calib[c]['C'].mean():.4f} sd={calib[c]['C'].std():.4f}"
              f" | test C norm={te['C'][te['label'] == 0].mean():.4f}"
              f" anom={te['C'][te['label'] == 1].mean():.4f}", flush=True)

    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "split", "label", "C", "S"])
        w.writerows(rows)
    print(f"\n[dump] {len(rows)} dong -> {a.out_csv}")

    def report(title, key, thr_of):
        print(f"\n{title}")
        print(f"  {'category':<14}{'thr':>9}{'FPR':>8}{'recall':>8}{'FP':>6}{'#norm':>7}{'miss':>6}{'#anom':>7}")
        FP = N = MISS = A = 0
        for c in CATEGORIES:
            s, l = test[c][key], test[c]["label"]
            t = thr_of(c)
            n, an = s[l == 0], s[l == 1]
            fp, miss = int((n > t).sum()), int((an <= t).sum())
            FP += fp; N += len(n); MISS += miss; A += len(an)
            print(f"  {c:<14}{t:>9.4f}{fp / max(len(n), 1):>8.3f}{1 - miss / max(len(an), 1):>8.3f}"
                  f"{fp:>6}{len(n):>7}{miss:>6}{len(an):>7}")
        print(f"  {'TOTAL':<14}{'':>9}{FP / N:>8.3f}{1 - MISS / A:>8.3f}{FP:>6}{N:>7}{MISS:>6}{A:>7}")
        return FP / N, 1 - MISS / A

    summary = []
    for key in ("S", "C"):
        for k in (3, 5):
            fpr, rec = report(
                f"[{key}] PER-PRODUCT mean + {k}sigma ({a.n_calib} anh tot/san pham)",
                key, lambda c, k=k, key=key: (calib[c][key].mean() + k * calib[c][key].std()).item())
            summary.append((key, f"mean+{k}s", fpr, rec))
        fpr, rec = report(
            f"[{key}] PER-PRODUCT ORDER-STATISTIC thr = max({a.n_calib} anh tot)"
            f"  [dam bao FPR bien <= 1/{a.n_calib + 1} = {1 / (a.n_calib + 1):.3f}]",
            key, lambda c, key=key: calib[c][key].max().item())
        summary.append((key, "max(n) conformal", fpr, rec))

    pooled = torch.cat([calib[c]["C"] for c in CATEGORIES])
    for q in (0.99, 0.999):
        t = torch.quantile(pooled, q).item()
        fpr, rec = report(f"[C] GLOBAL q{q} pooled = {t:.4f} (khong hieu chuan san pham dich)",
                          "C", lambda c, t=t: t)
        summary.append(("C", f"global q{q}", fpr, rec))

    print("\n===== TONG KET (TOTAL FPR / recall) =====")
    for key, name, fpr, rec in summary:
        print(f"  {key:<2} {name:<18} FPR {fpr:.3f}   recall {rec:.3f}")


if __name__ == "__main__":
    main()
