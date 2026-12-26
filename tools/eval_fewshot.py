"""
Evaluate a reference-relative model on products it never saw during training.

Enrolment mimics deployment: K normal images of the new product build the
ReferenceBank, then the whole test set of that product is scored. The reference
pool is held out by RealIADMultiDataset, so enrolment images are never scored.

    python tools/eval_fewshot.py \
        --checkpoint results/ssn_residual_realiad/checkpoints/realiad_residual/1/weights.pt \
        --config configs/realiad_residual.yaml --k 1 2 4 8

--per-view is the protocol that matches a real installation. Real-IAD photographs
every object from 5 fixed angles (C1..C5); pooling them into one bank asks the model
to match across viewpoints, which no fixed-camera customer ever does. With the flag,
each (product, view) is its own product with its own bank.

--by-defect adds a per-defect-class breakdown. Real-IAD codes are pinyin initials:
HS scratch, ZW contamination, QS missing, AK pit, CH abrasion, BX deformation,
PS breakage, YW foreign object.

Passing --no-train-head skips the checkpoint and scores the raw nearest-neighbour
distance instead. That is the no-learning floor the trained head has to beat.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from anomalib.data.utils import Split
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anomalib.metrics.aupro import _AUPRO as TensorAUPRO  # noqa: E402
from anomalib.metrics.f1_score import _F1Max as TensorF1Max  # noqa: E402
from torchmetrics.classification import (  # noqa: E402
    BinaryAUROC,
    BinaryAveragePrecision,
)

from datamodules.mvtec import MVTec  # noqa: E402
from datamodules.realiad_multi import HOLDOUT, RealIADMultiDataset  # noqa: E402
from model.supersimplenet import SuperSimpleNet  # noqa: E402
from train import build_config  # noqa: E402

COLS = ["I-AUROC", "I-AP", "P-AUROC", "AUPRO", "AP-loc", "F1-loc", "AP-loc/prev"]


@torch.no_grad()
def score_group(model, dataset, group, device, batch_size, use_head, max_images=None,
                metric_res=None, workers=4):
    """Score every test image of one group. Returns maps, masks, scores, labels."""
    indices = dataset.index_by_group[group]
    if max_images and len(indices) > max_images:
        # even stride keeps the OK/NG and defect-class mix of the full set
        step = len(indices) / max_images
        indices = [indices[int(i * step)] for i in range(max_images)]
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices), batch_size=batch_size, num_workers=workers
    )

    if model.use_residual or not use_head:
        ref_features = model.feature_extractor(
            dataset.reference_batch(group).to(device)
        )
        model.reference_bank.build(ref_features)

    maps, masks, scores, labels = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        if model.feature_adaptor.projection.weight.dtype == torch.float16:
            images = images.half()
        features = model.feature_extractor(images)
        if use_head:
            # a model trained with use_residual=false sees the absolute feature
            feats = model.reference_bank(features) if model.use_residual else features
            adapted = model.feature_adaptor(feats)
            # self_sim: 2 kenh "patch nay co ban sao trong chinh anh do khong". Phai
            # lam o day nua chu khong chi trong SuperSimpleNet.forward(), vi ham nay
            # goi THANG discriminator de bo qua blur/upsample -- neu quen, cac muc tron
            # khac nhau se cho ra so Y HET nhau (da dinh mot lan).
            uniq = model.self_sim(feats) if model.self_sim is not None else None
            if uniq is not None and model.config.get("self_sim", False):
                adapted = torch.cat((adapted, uniq), dim=1)
            # honour adapt_cls_feat: with it on, BOTH heads read the adapted
            # representation. Hardcoding cls_features=feats here would silently feed
            # an adapt_cls_feat=true checkpoint the tensor it was never trained on --
            # a train/eval mismatch that raises no error because both are (B,768,H,W).
            cls_feats = adapted if model.adapt_cls_feat else feats
            amap, score = model.discriminator(seg_features=adapted, cls_features=cls_feats)
            if getattr(model, "self_sim_fuse", 0.0) > 0 and uniq is not None:
                w = model.self_sim_fuse
                mixed = ((1 - w) * torch.sigmoid(amap)
                         + w * uniq[:, :1].clamp(0, 1)).clamp(1e-6, 1 - 1e-6)
                amap = torch.log(mixed / (1 - mixed))
            amap = torch.sigmoid(model.anomaly_map_generator(amap))
            score = torch.sigmoid(score)
        else:
            # training-free floor: nearest-neighbour cosine distance
            amap = model.reference_bank.distance(features)
            amap = F.interpolate(amap, size=batch["mask"].shape[-2:], mode="bilinear")
            score = amap.flatten(1).max(1).values
        mask_b = batch["mask"]
        if metric_res is not None and amap.shape[-1] != metric_res:
            # Pixel metrics are accumulated for the WHOLE product before torchmetrics
            # can score them, so RAM scales with input_res^2 x n_images: at 512 that
            # is ~15 GB of tensors per product plus the sort inside AUROC, which OOMs
            # a 31 GB box. Downsampling here caps it and, because the anomaly map is
            # only ever a bilinear upsample of a fixed feature grid, costs nothing as
            # long as metric_res >= 2 x grid. It also makes pixel metrics comparable
            # ACROSS input resolutions, which they otherwise are not.
            # amap is already (B, 1, H, W) here; mask_b is (B, H, W)
            amap = F.interpolate(
                amap, size=(metric_res, metric_res), mode="bilinear"
            )
            mask_b = F.interpolate(
                mask_b.unsqueeze(1).float(), size=(metric_res, metric_res), mode="nearest"
            ).squeeze(1)
        maps.append(amap.squeeze(1).cpu() if amap.dim() == 4 else amap.cpu())
        # uint8 instead of the int64 that .long() would give: 8x less RAM while the
        # masks sit in the accumulator; metrics() casts back per call.
        masks.append((mask_b > 0.5).to(torch.uint8))
        scores.append(score.cpu())
        labels.append(batch["label"])

    amap = torch.cat(maps)
    score = torch.cat(scores)
    score_raw = score.clone()
    # min-max over the group, matching train.py:test(). Done once here, before any
    # per-defect slicing, so every slice shares the deployment-time normalisation.
    score = (score - score.min()) / (score.max() - score.min() + 1e-12)
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-12)
    return amap, torch.cat(masks), score, torch.cat(labels).long(), indices, score_raw


def metrics(amap, mask, score, label) -> dict:
    mask = mask.long()
    out = {
        "I-AUROC": BinaryAUROC()(score, label).item(),
        "I-AP": BinaryAveragePrecision()(score, label).item(),
        "P-AUROC": BinaryAUROC()(amap, mask).item(),
        "AP-loc": BinaryAveragePrecision()(amap, mask).item(),
        "F1-loc": TensorF1Max()(amap, mask).item(),
        "AUPRO": TensorAUPRO()(amap, mask.float()).item(),
        "prevalence": mask.float().mean().item(),
    }
    out["AP-loc/prev"] = out["AP-loc"] / max(out["prevalence"], 1e-12)
    return out


def print_table(title, rows) -> None:
    print(title)
    print(f"  {'group':<20}" + "".join(f"{c:>13}" for c in COLS) + f"{'n':>8}")
    for name, row in rows.items():
        print(
            f"  {name:<20}"
            + "".join(f"{row[c]:>13.4f}" for c in COLS)
            + f"{row.get('n', 0):>8d}"
        )
    if len(rows) > 1:
        mean = {c: sum(r[c] for r in rows.values()) / len(rows) for c in COLS}
        print(f"  {'MEAN':<20}" + "".join(f"{mean[c]:>13.4f}" for c in COLS))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/realiad_residual.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-train-head", action="store_true")
    parser.add_argument(
        "--per-view",
        action="store_true",
        help="one bank per (product, camera view) -- the fixed-camera protocol",
    )
    parser.add_argument(
        "--by-defect",
        action="store_true",
        help="also break every group down by Real-IAD defect class",
    )
    parser.add_argument("--fp16", action="store_true",
                        help="run the frozen backbone + head in half precision (deployment setting)")
    parser.add_argument(
        "--metric-res",
        type=int,
        default=None,
        help="resize maps/masks to this square size before computing PIXEL metrics; "
             "caps RAM at high input resolution and makes pixel metrics comparable "
             "across resolutions (use >= 2x the feature grid)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="evenly subsample this many test images per group (sweeps)",
    )
    parser.add_argument(
        "--official-test",
        action="store_true",
        help="score only the official json `test` entries (benchmark protocol); "
             "default pools train+test as in training",
    )
    parser.add_argument("--workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--dump-csv", default=None,
                        help="write per-image raw score, label, category, path to this CSV")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key, same syntax as train.py",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = build_config(
        "realiad_residual",
        config_path=args.config,
        overrides=args.overrides,
        verbose=False,
    )
    if config.get("split_file") and not (args.categories or config.get("holdout_categories")):
        import json as _json
        categories = _json.load(open(config["split_file"]))[config.get("split_holdout", "val")]
    else:
        categories = args.categories or config.get("holdout_categories") or HOLDOUT

    model = SuperSimpleNet(image_size=config["image_size"], config=config)
    use_head = not args.no_train_head
    if not use_head and not model.use_residual:
        raise SystemExit(
            "--no-train-head scores nearest-neighbour distance to the reference "
            "bank, which use_residual=false does not build. Use a residual config."
        )
    if use_head:
        if not args.checkpoint:
            raise SystemExit("--checkpoint required unless --no-train-head is passed")
        model.load_model(args.checkpoint)
    model.to(device).eval()
    if args.fp16:
        model.half()
    model.feature_extractor._logged_stats = True

    transform_source = MVTec(
        root=Path(config["datasets_folder"]) / "mvtec",
        category="bottle",
        image_size=config["image_size"],
    )

    if not use_head:
        mode = "nearest-neighbour only (floor)"
    elif model.use_residual:
        mode = "trained residual head"
    else:
        mode = "trained head, NO reference (absolute features)"
    protocol = "per (product, view)" if args.per_view else "per product, views pooled"
    print(f"\n{mode}  |  {config['backbone']} {config['layers']}  |  {config['image_size']}")
    print(f"protocol: {protocol}  |  grid {model.fh}x{model.fw}\n")

    for k in args.k:
        dataset = RealIADMultiDataset(
            root=Path(config["datasets_folder"]) / config.get("realiad_root", "realiad"),
            categories=categories,
            transform=transform_source.transform_eval,
            split=Split.TEST,
            resolution=config.get("realiad_resolution") or "realiad_1024",
            json_dir=config.get("realiad_json_dir") or "realiad_jsons",
            n_reference=k,
            defect_classes=config.get("defect_classes"),
            per_view=args.per_view,
            seed=config["seed"],
            json_splits=("test",) if args.official_test else ("train", "test"),
        )

        dump = []
        rows, defect_acc = {}, defaultdict(list)
        for group in dataset.groups:
            amap, mask, score, label, indices, score_raw = score_group(
                model, dataset, group, device, args.batch_size, use_head,
                args.max_images, args.metric_res, args.workers
            )
            rows[group] = metrics(amap, mask, score, label)
            rows[group]["n"] = len(label)
            if args.dump_csv:
                sub = dataset.samples.loc[indices]
                for s_, l_, (_, r_) in zip(score_raw.tolist(), label.tolist(), sub.iterrows()):
                    dump.append((group, r_.anomaly_class, int(l_), float(s_), r_.image_path))

            if args.by_defect:
                classes = dataset.samples.loc[indices, "anomaly_class"].to_numpy()
                normal = torch.tensor(label == 0)
                for defect in sorted(set(classes[label.numpy() == 1])):
                    keep = normal | torch.tensor(classes == defect)
                    sub = metrics(amap[keep], mask[keep], score[keep], label[keep])
                    sub["n"] = int(keep.sum())
                    defect_acc[defect].append(sub)

        print_table(f"K = {k}", rows)
        if args.dump_csv:
            import csv
            out = Path(args.dump_csv.replace(".csv", f"_k{k}.csv") if len(args.k) > 1 else args.dump_csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["category", "anomaly_class", "label", "score", "image_path"])
                w.writerows(dump)
            print(f"[dump] {len(dump)} rows -> {out}")

        if args.by_defect:
            merged = {
                d: {
                    **{c: sum(r[c] for r in lst) / len(lst) for c in COLS},
                    "n": sum(r["n"] for r in lst),
                }
                for d, lst in sorted(defect_acc.items())
            }
            print_table(f"K = {k}  -- by defect class (mean over groups)", merged)


if __name__ == "__main__":
    main()
