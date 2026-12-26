"""Zero-reference cross-DATASET transfer test.

Takes a checkpoint trained on Real-IAD (Variety-120 or Real-IAD-25) and evaluates it,
completely unchanged and with NO reference images, on a different dataset's standard
test split (MVTec AD / MVTec LOCO / MVTec AD 2 public).

This is the only measurement in the project that is directly comparable to published
zero-shot anomaly-detection numbers, because it uses the field's canonical benchmark,
its canonical test split, and its canonical prevalence.

    python audit/scripts/eval_crossdataset.py \
        --checkpoint results/variety_e13_val/checkpoints/realiad_residual/1/epoch4/weights.pt \
        --config configs/variety_e13_test.yaml --dataset mvtec
"""
import argparse, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from anomalib.data.utils import Split
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from anomalib.metrics.aupro import _AUPRO as TensorAUPRO          # noqa: E402
from anomalib.metrics.f1_score import _F1Max as TensorF1Max       # noqa: E402
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision  # noqa: E402

from datamodules.mvtec import MVTec                                # noqa: E402
from model.supersimplenet import SuperSimpleNet                    # noqa: E402
from train import build_config                                     # noqa: E402

COLS = ["I-AUROC", "P-AUROC", "AUPRO", "AP-loc", "F1-loc", "norm_mu", "anom_mu", "gap"]


def metrics(amap, mask, score, label):
    mask = mask.long()
    out = {
        "I-AUROC": BinaryAUROC()(score, label).item(),
        "P-AUROC": BinaryAUROC()(amap, mask).item(),
        "AP-loc": BinaryAveragePrecision()(amap, mask).item(),
        "F1-loc": TensorF1Max()(amap, mask).item(),
        "AUPRO": TensorAUPRO()(amap, mask.float()).item(),
        "prevalence": mask.float().mean().item(),
    }
    # saturation diagnostic: where do the two score populations sit, and how far apart?
    n = score[label == 0]; a = score[label == 1]
    out["norm_mu"] = n.mean().item() if len(n) else float("nan")
    out["anom_mu"] = a.mean().item() if len(a) else float("nan")
    out["gap"] = out["anom_mu"] - out["norm_mu"]
    return out


@torch.no_grad()
def run_category(model, ds, device, bs, metric_res):
    loader = DataLoader(ds, batch_size=bs, num_workers=6, shuffle=False)
    maps, masks, scores, labels, paths = [], [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        feats = model.feature_extractor(images)
        adapted = model.feature_adaptor(feats)
        cls_feats = adapted if model.adapt_cls_feat else feats
        amap, score = model.discriminator(seg_features=adapted, cls_features=cls_feats)
        amap = torch.sigmoid(model.anomaly_map_generator(amap))
        score = torch.sigmoid(score)
        mask_b = batch["mask"]
        if metric_res and amap.shape[-1] != metric_res:
            amap = F.interpolate(amap, size=(metric_res, metric_res), mode="bilinear")
            mask_b = F.interpolate(mask_b.unsqueeze(1).float(), size=(metric_res, metric_res),
                                   mode="nearest").squeeze(1)
        maps.append(amap.squeeze(1).cpu())
        masks.append((mask_b > 0.5).to(torch.uint8))
        scores.append(score.cpu())
        labels.append(batch["label"])
        paths.extend(batch["image_path"])
    amap = torch.cat(maps); score = torch.cat(scores)
    # min-max within the category, exactly as train.py:test() and eval_fewshot do.
    # Monotone -> does not affect AUROC/AP/F1max; kept only for protocol identity.
    score_raw = score.clone()
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-12)
    # NOTE: image score is left RAW. min-max is monotone so AUROC is unchanged, but the
    # saturation diagnostic (where the normal population sits) needs the raw sigmoid.
    return amap, torch.cat(masks), score_raw, torch.cat(labels).long(), paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default="mvtec", choices=["mvtec", "mvtec_loco", "mvtec_ad2", "visa"])
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--metric-res", type=int, default=256)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--by-subfolder", action="store_true",
                    help="also break anomalous images down by their defect sub-folder "
                         "(MVTec LOCO: structural_anomalies vs logical_anomalies)")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = build_config("realiad_residual", config_path=a.config, overrides=a.overrides, verbose=False)
    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg)
    model.load_model(a.checkpoint)
    model.to(device).eval()

    if a.dataset == "mvtec":
        from anomalib.data.datasets.image.mvtecad import CATEGORIES
        root = Path(cfg["datasets_folder"]) / "mvtec"
        make = lambda c: MVTec(root=root, category=c, image_size=cfg["image_size"],
                               eval_batch_size=a.batch_size, num_workers=6)
    elif a.dataset == "mvtec_loco":
        from datamodules.mvtec_loco import CATEGORIES, MVTecLOCO
        root = Path(cfg["datasets_folder"]) / "mvtec_loco"
        make = lambda c: MVTecLOCO(root=root, category=c, image_size=cfg["image_size"],
                                   eval_batch_size=a.batch_size, num_workers=6)
    elif a.dataset == "visa":
        from datamodules.visa import CATEGORIES, VisA
        root = Path(cfg["datasets_folder"]) / "visa"
        make = lambda c: VisA(root=root, category=c, image_size=cfg["image_size"],
                              eval_batch_size=a.batch_size, num_workers=6)
    else:
        from datamodules.mvtec_ad2 import CATEGORIES, MVTecAD2
        root = Path(cfg["datasets_folder"]) / "mvtec_ad_2"
        make = lambda c: MVTecAD2(root=root, category=c, image_size=cfg["image_size"],
                                  eval_batch_size=a.batch_size, num_workers=6, test_type="public")

    cats = a.categories or list(CATEGORIES)
    print(f"\nZERO-REFERENCE CROSS-DATASET TRANSFER")
    print(f"  checkpoint : {a.checkpoint}")
    print(f"  backbone   : {cfg['backbone']} {cfg['layers']} @{cfg['image_size']}  grid {model.fh}x{model.fw}")
    print(f"  target     : {a.dataset}  ({len(cats)} categories), standard test split, metric-res {a.metric_res}")
    print(f"  references : 0    fine-tuning: none    calibration on target: none\n")
    print(f"  {'category':<22}" + "".join(f"{c:>12}" for c in COLS) + f"{'n':>7}")

    rows = {}
    import collections
    sub_acc = collections.defaultdict(list)
    t0 = time.time()
    for c in cats:
        dm = make(c)
        dm.setup()
        amap, mask, score, label, paths = run_category(model, dm.test_data, device, a.batch_size, a.metric_res)
        r = metrics(amap, mask, score, label); r["n"] = len(label)
        rows[c] = r
        if a.by_subfolder:
            import collections
            kinds = [Path(p).parent.name for p in paths]
            normal = (label == 0)
            for kind in sorted({k for k, l in zip(kinds, label.tolist()) if l == 1}):
                keep = normal | torch.tensor([k == kind for k in kinds])
                sub = metrics(amap[keep], mask[keep], score[keep], label[keep])
                sub["n"] = int(keep.sum())
                sub_acc[kind].append(sub)
        print(f"  {c:<22}" + "".join(f"{r[k]:>12.4f}" for k in COLS) + f"{r['n']:>7}", flush=True)

    mean = {k: sum(r[k] for r in rows.values()) / len(rows) for k in COLS}
    print(f"  {'MEAN':<22}" + "".join(f"{mean[k]:>12.4f}" for k in COLS))
    if a.by_subfolder and sub_acc:
        print(f"\n  by defect sub-folder (mean over categories that contain it)")
        print(f"  {'sub-folder':<22}" + "".join(f"{c:>12}" for c in COLS) + f"{'n':>7}")
        for k, lst in sorted(sub_acc.items()):
            m = {c: sum(x[c] for x in lst) / len(lst) for c in COLS}
            print(f"  {k:<22}" + "".join(f"{m[c]:>12.4f}" for c in COLS)
                  + f"{sum(x['n'] for x in lst):>7}")
    vals = sorted(r["I-AUROC"] for r in rows.values())
    import statistics as st
    print(f"\n  n={len(vals)}  mean {mean['I-AUROC']:.4f}  SE {st.stdev(vals)/len(vals)**0.5:.4f}"
          f"  min {vals[0]:.4f}  P10 {vals[max(0,int(0.1*(len(vals)-1)))]:.4f}"
          f"  #<0.65 {sum(v<0.65 for v in vals)}/{len(vals)}   [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
