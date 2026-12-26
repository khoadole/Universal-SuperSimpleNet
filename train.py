import os
import sys

from datamodules.base import Supervision

LOG_WANDB = False

import copy
import json
from pathlib import Path

import yaml

if LOG_WANDB:
    import wandb

from tqdm import tqdm
import numpy as np

import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

from lightning.pytorch import LightningDataModule, seed_everything

from anomalib.metrics.aupro import _AUPRO as TensorAUPRO
from anomalib.metrics.f1_score import _F1Max as TensorF1Max
from torchmetrics import Metric
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision

from anomalib.data.utils import Split

from datamodules.mvtec import MVTec

from model.supersimplenet import SuperSimpleNet

from common.visualizer import Visualizer
from common.results_writer import ResultsWriter
from common.loss import focal_loss


def train(
    model: SuperSimpleNet,
    epochs: int,
    datamodule: LightningDataModule,
    device: str,
    image_metrics: dict[str, Metric],
    pixel_metrics: dict[str, Metric],
    th: float = 0.5,
    clip_grad: bool = True,
    eval_step_size: int = 4,
    # same calibration knobs as train_residual(); all off by default so the MVTec
    # unsupervised path is byte-identical to upstream unless a config asks for them
    norm_var_w: float = 0.0,
    img_balance: bool = False,
    map_flat_w: float = 0.0,
):
    model.to(device)
    optimizer, scheduler = model.get_optimizers()

    model.train()
    train_loader = datamodule.train_dataloader()
    # intermediate eval only runs every eval_step_size epochs; stays None if the
    # run is shorter than that (e.g. smoke tests). The final eval in
    # train_and_eval() is what produces the reported metrics either way.
    results = None
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        with tqdm(
            total=len(train_loader),
            desc=str(epoch) + "/" + str(epochs),
            miniters=int(1),
            unit="batch",
        ) as prog_bar:
            for i, batch in enumerate(train_loader):
                optimizer.zero_grad()

                image_batch = batch["image"].to(device)

                # best downsampling proposed by DestSeg
                mask = batch["mask"].type(torch.float32).to(device)
                mask = F.interpolate(
                    mask.unsqueeze(1),
                    size=(model.fh, model.fw),
                    mode="bilinear",
                    align_corners=True,
                )
                mask = torch.where(
                    mask < 0.5, torch.zeros_like(mask), torch.ones_like(mask)
                )

                label = batch["label"].to(device).type(torch.float32)
                is_segmented = batch["is_segmented"].to(device).type(torch.float32)

                anomaly_map, score, mask, label = model.forward(
                    image_batch, mask, label
                )

                seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)

                # use this shape to apply weights from distance transform if enabled
                seg_l1 = torch.zeros_like(anomaly_map)

                # adjusted truncated l1: mask + flipped sign (ano->pos, good->neg)
                normal_scores = anomaly_map[mask == 0]
                seg_l1[mask == 0] = torch.clip(normal_scores + th, min=0)

                anomalous_scores = anomaly_map[mask > 0]
                seg_l1[mask > 0] = torch.clip(-anomalous_scores + th, min=0)

                if "loss_mask" in batch:
                    loss_mask = batch["loss_mask"].type(torch.float32).to(device)

                    # resize loss_mask to fit the loss
                    loss_mask = F.interpolate(
                        loss_mask.unsqueeze(1),
                        size=seg_focal.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    )

                    # due to feat. duplication stack mask and multiply to get weighted loss
                    loss_mask = torch.cat((loss_mask, loss_mask))
                    seg_focal *= loss_mask
                    seg_l1 *= loss_mask

                # due to feat. duplication
                is_segmented = torch.cat((is_segmented, is_segmented)).type(torch.bool)

                bad_loss = seg_l1[is_segmented][mask[is_segmented] > 0]
                good_loss = seg_l1[is_segmented][mask[is_segmented] == 0]
                focal_val = seg_focal[is_segmented]

                if len(good_loss):
                    good_loss = good_loss.mean()
                else:
                    good_loss = 0
                if len(bad_loss):
                    bad_loss = bad_loss.mean()
                else:
                    bad_loss = 0
                if len(focal_val):
                    focal_val = focal_val.mean()
                else:
                    focal_val = 0

                # seg loss is combination of trunc l1 and focal (separately avg each l1 part due to unbalanced pixels)
                seg_loss = good_loss + bad_loss + focal_val

                # --- image-level loss -------------------------------------------------
                # img_balance: Variety is 80% anomalous with no class weighting, which
                # pushes the whole score distribution up and saturates the sigmoid on
                # object-like products (cable 0.86, screw 0.73 mean score on GOOD parts).
                # Weight each class to 1/n so normals are not drowned out.
                score_sig = torch.sigmoid(score)
                if img_balance:
                    fl = focal_loss(score_sig, label, reduction=None).reshape(-1)
                    lab = label.reshape(-1)
                    n_pos, n_neg = (lab > 0.5).sum(), (lab <= 0.5).sum()
                    w = torch.where(
                        lab > 0.5,
                        1.0 / n_pos.clamp(min=1),
                        1.0 / n_neg.clamp(min=1),
                    )
                    img_loss = (fl * w).sum() / 2
                else:
                    img_loss = focal_loss(score_sig, label)
                loss = seg_loss + img_loss

                # norm_var_w: the measured failure mode is that the NORMAL-class score
                # sits at a different level for every product (spread 0.83 across MVTec),
                # which is what makes one fixed threshold unusable. The mixed sampler puts
                # ~12 distinct products in every batch of 16, so the variance of the
                # normal-class scores inside a batch IS an estimate of the cross-product
                # spread. Penalising it directly optimises the quantity that is broken.
                if norm_var_w > 0:
                    normal_s = score_sig[label <= 0.5]
                    if normal_s.numel() >= 2:
                        loss = loss + norm_var_w * normal_s.var()

                # map_flat_w: yeu cau trien khai la "anh BINH THUONG vao thi khong duoc
                # to gi ca". Loss goc chi ep TUNG pixel xuong duoi nguong, khong ep map
                # PHANG -- nen tren san pham la, map van sang o moi canh/chi tiet hinh hoc
                # (do duoc: 8/30 anh top-1% nam hoan toan ngoai vung loi). Phat phuong sai
                # cua map tren anh khong loi ep do TUONG PHAN trong anh ve 0, dung thu ma
                # readout `top1% - median` do va dung thu khach hang nhin thay.
                if map_flat_w > 0:
                    good_img = (label <= 0.5)
                    if good_img.any():
                        gm = torch.sigmoid(anomaly_map[good_img])
                        loss = loss + map_flat_w * gm.reshape(gm.shape[0], -1).var(dim=1).mean()

                loss.backward()

                if clip_grad:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                else:
                    norm = None

                optimizer.step()

                total_loss += loss.detach().cpu().item()

                output = {
                    "batch_loss": np.round(loss.data.cpu().detach().numpy(), 5),
                    "avg_loss": np.round(total_loss / (i + 1), 5),
                    "norm": norm,
                }

                prog_bar.set_postfix(**output)
                prog_bar.update(1)

            if (epoch + 1) % eval_step_size == 0:
                results = test(
                    model=model,
                    datamodule=datamodule,
                    device=device,
                    image_metrics=image_metrics,
                    pixel_metrics=pixel_metrics,
                    normalize=True,
                )
                if LOG_WANDB:
                    wandb.log({**results, **output})
            else:
                if LOG_WANDB:
                    wandb.log(output)
        scheduler.step()

    return results


@torch.no_grad()
def test(
    model: SuperSimpleNet,
    datamodule: LightningDataModule,
    device: str,
    image_metrics: dict[str, Metric],
    pixel_metrics: dict[str, Metric],
    normalize: bool = True,
    image_save_path: Path = None,
    score_save_path: Path = None,
):
    model.to(device)
    model.eval()

    # for anomaly map max as image score
    seg_image_metrics = {}

    for m_name, metric in image_metrics.items():
        metric.cpu()
        metric.reset()

        seg_image_metrics[f"seg-{m_name}"] = copy.deepcopy(metric)

    for metric in pixel_metrics.values():
        metric.cpu()
        metric.reset()

    test_loader = datamodule.test_dataloader()
    results = {
        "anomaly_map": [],
        "gt_mask": [],
        "score": [],
        "seg_score": [],
        "label": [],
        "image_path": [],
        "mask_path": [],
    }
    for batch in tqdm(test_loader, position=0, leave=True):
        image_batch = batch["image"].to(device)
        anomaly_map, anomaly_score = model.forward(image_batch)

        anomaly_map = anomaly_map.detach().cpu()
        anomaly_score = anomaly_score.detach().cpu()

        results["anomaly_map"].append(torch.sigmoid(anomaly_map).detach().cpu())
        results["gt_mask"].append(batch["mask"].detach().cpu())

        results["score"].append(torch.sigmoid(anomaly_score))
        results["seg_score"].append(
            anomaly_map.reshape(anomaly_map.shape[0], -1).max(dim=1).values
        )
        results["label"].append(batch["label"].detach().cpu())

        results["image_path"].extend(batch["image_path"])
        results["mask_path"].extend(batch["mask_path"])

    results["anomaly_map"] = torch.cat(results["anomaly_map"])
    results["score"] = torch.cat(results["score"])
    results["seg_score"] = torch.cat(results["seg_score"])
    results["gt_mask"] = torch.cat(results["gt_mask"])
    results["label"] = torch.cat(results["label"])

    # normalize
    if normalize:
        results["anomaly_map"] = (
            results["anomaly_map"] - results["anomaly_map"].flatten().min()
        ) / (
            results["anomaly_map"].flatten().max()
            - results["anomaly_map"].flatten().min()
        )
        results["score"] = (results["score"] - results["score"].min()) / (
            results["score"].max() - results["score"].min()
        )
        results["seg_score"] = (results["seg_score"] - results["seg_score"].min()) / (
            results["seg_score"].max() - results["seg_score"].min()
        )

    results_dict = {}
    for name, metric in image_metrics.items():
        metric.update(results["score"], results["label"])
        results_dict[name] = metric.to(device).compute().item()
        metric.to("cpu")

    for name, metric in seg_image_metrics.items():
        metric.update(results["seg_score"], results["label"])
        results_dict[name] = metric.to(device).compute().item()
        metric.to("cpu")

    for name, metric in pixel_metrics.items():
        try:
            # avoid nan in early stages
            am = results["anomaly_map"]
            am[am != am] = 0
            results["anomaly_map"] = am

            # torchmetrics Binary* metrics require identical shapes -> (B,H,W) for both
            am_flat = results["anomaly_map"].reshape(results["gt_mask"].shape)
            gt = results["gt_mask"]
            if isinstance(
                metric, (BinaryAveragePrecision, BinaryAUROC, TensorF1Max)
            ):
                gt = gt.type(torch.long)
            else:
                gt = gt.type(torch.float32)
            metric.update(am_flat, gt)
            results_dict[name] = metric.to(device).compute().item()
        except RuntimeError as e:
            # AUPRO in some cases with early predictions crashes cuda, so just skip it in that case
            print(f"[WARN] metric {name} failed, writing 0: {e}")
            results_dict[name] = 0
        metric.to("cpu")

    # AP is only interpretable against the positive-pixel rate: MVTec AD sits near
    # 0.02 while MVTec AD 2 "can" is ~0.00007, so a raw AP is not comparable across
    # datasets. Report prevalence and the lift over the random-guess baseline.
    prevalence = results["gt_mask"].float().mean().item()
    results_dict["prevalence"] = prevalence
    if prevalence > 0 and "AP-loc" in results_dict:
        results_dict["AP-loc/prevalence"] = results_dict["AP-loc"] / prevalence

    for name, value in results_dict.items():
        print(f"{name}: {value} ", end="")
    print()

    if image_save_path:
        print("Visualizing")
        visualizer = Visualizer(image_save_path)
        visualizer.visualize(results)

    score_dict = {}
    if score_save_path:
        # save both segscore and score to json
        for img_path, score, seg_score, label in zip(
            results["image_path"],
            results["score"],
            results["seg_score"],
            results["label"],
        ):
            img_path = Path(img_path)

            anomaly_type = img_path.parent.name
            if anomaly_type not in score_dict:
                score_dict[anomaly_type] = {"good": {}, "bad": {}}

            # since some datasets (sensum) can have same names in bad and good
            if label == 1:
                kind = "bad"
            else:
                kind = "good"

            score_dict[anomaly_type][kind][img_path.stem] = {
                "score": score.item(),
                "seg_score": seg_score.item(),
            }

        score_save_path.mkdir(exist_ok=True, parents=True)
        with open(score_save_path / "scores.json", "w") as f:
            json.dump(score_dict, f)

    return results_dict


def train_and_eval(model, datamodule, config, device):
    if LOG_WANDB:
        os.environ["WANDB__SERVICE_WAIT"] = "300"
        wandb.init(project=config["wandb_project"], config=config, name=config["name"])

    image_metrics = {
        "I-AUROC": BinaryAUROC(),
        "AP-det": BinaryAveragePrecision(),
        "F1-det": TensorF1Max(),
    }
    pixel_metrics = {
        "P-AUROC": BinaryAUROC(),
        # anomalib 2.5's public AUPRO/F1Max consume Batch objects. This project
        # evaluates accumulated prediction/target tensors directly, so use
        # the tensor-level metrics that back the public wrappers.
        "AUPRO": TensorAUPRO(),
        "AP-loc": BinaryAveragePrecision(),
        # AUROC saturates on sparse defects: no published method exceeds ~62%
        # pixel F1-max on MVTec AD while reporting 95-98% pixel AUROC. F1-max is
        # the metric that exposes localisation quality, so report it alongside.
        "F1-loc": TensorF1Max(),
    }

    train(
        model=model,
        epochs=config["epochs"],
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        clip_grad=config["clip_grad"],
        eval_step_size=config["eval_step_size"],
    )
    if LOG_WANDB:
        wandb.finish()

    try:
        model.save_model(
            Path(config["results_save_path"])
            / config["setup_name"]
            / "checkpoints"
            / config["dataset"]
            / config["category"]
            / str(config["ratio"]),
        )
    except Exception as e:
        print("Error saving checkpoint" + str(e))

    results = test(
        model=model,
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        normalize=True,
        image_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "visual"
        / config["dataset"]
        / config["category"]
        / str(config["ratio"]),
        score_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "scores"
        / config["dataset"]
        / config["category"]
        / str(config["ratio"]),
    )

    return results


def main_mvtec(device, config):
    config = copy.deepcopy(config)
    config["dataset"] = "mvtec"
    config["ratio"] = 1

    categories = [
        "screw",
        "pill",
        "capsule",
        "carpet",
        "grid",
        "tile",
        "wood",
        "zipper",
        "cable",
        "toothbrush",
        "transistor",
        "metal_nut",
        "bottle",
        "hazelnut",
        "leather",
    ]
    if config.get("categories"):
        categories = [c for c in categories if c in config["categories"]]

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
        ]
    )

    for category in categories:
        print(f"Training on {category}")

        config["category"] = category
        config["name"] = f"{category}_{config['setup_name']}"

        # deterministic
        seed_everything(config["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        model = SuperSimpleNet(image_size=config["image_size"], config=config)

        datamodule = MVTec(
            root=Path(config["datasets_folder"]) / "mvtec",
            category=category,
            image_size=config["image_size"],
            train_batch_size=config["batch"],
            eval_batch_size=config["batch"],
            num_workers=config["num_workers"],
            seed=config["seed"],
        )
        datamodule.setup()

        results = train_and_eval(
            model=model, datamodule=datamodule, config=config, device=device
        )

        results_writer.add_result(
            category=category,
            last=results,
        )
        results_writer.save(
            Path(config["results_save_path"])
            / config["setup_name"]
            / config["dataset"]
            / str(config["ratio"])
        )


def _run_unsup_categories(device, config, dataset_name, categories, make_datamodule):
    """
    Generic unsupervised loop (same as main_mvtec) shared by the newer datasets.

    Args:
        dataset_name: name used for results / checkpoint sub-folders
        categories: full ordered category list of the dataset
        make_datamodule: callable(category, config) -> SSNDataModule
    """
    config = copy.deepcopy(config)
    config["dataset"] = dataset_name
    config["ratio"] = 1

    if config.get("categories"):
        unknown = set(config["categories"]) - set(categories)
        if unknown:
            raise SystemExit(
                f"Unknown {dataset_name} categories: {sorted(unknown)}. "
                f"Available: {list(categories)}"
            )
        categories = [c for c in categories if c in config["categories"]]

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
        ]
    )

    for category in categories:
        print(f"Training on {category}")

        config["category"] = category
        config["name"] = f"{category}_{config['setup_name']}"

        # deterministic
        seed_everything(config["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        model = SuperSimpleNet(image_size=config["image_size"], config=config)

        datamodule = make_datamodule(category, config)
        datamodule.setup()

        results = train_and_eval(
            model=model, datamodule=datamodule, config=config, device=device
        )

        results_writer.add_result(
            category=category,
            last=results,
        )
        results_writer.save(
            Path(config["results_save_path"])
            / config["setup_name"]
            / config["dataset"]
            / str(config["ratio"])
        )


def main_mvtec_loco(device, config):
    from datamodules.mvtec_loco import CATEGORIES, MVTecLOCO

    def make_dm(category, cfg):
        return MVTecLOCO(
            root=Path(cfg["datasets_folder"]) / "mvtec_loco",
            category=category,
            image_size=cfg["image_size"],
            train_batch_size=cfg["batch"],
            eval_batch_size=cfg["batch"],
            num_workers=cfg["num_workers"],
            seed=cfg["seed"],
        )

    _run_unsup_categories(device, config, "mvtec_loco", list(CATEGORIES), make_dm)


def main_mvtec_ad2(device, config):
    from datamodules.mvtec_ad2 import CATEGORIES, MVTecAD2

    def make_dm(category, cfg):
        return MVTecAD2(
            root=Path(cfg["datasets_folder"]) / "mvtec_ad_2",
            category=category,
            image_size=cfg["image_size"],
            train_batch_size=cfg["batch"],
            eval_batch_size=cfg["batch"],
            num_workers=cfg["num_workers"],
            seed=cfg["seed"],
            test_type=cfg.get("mvtec_ad2_test_type", "public"),
        )

    _run_unsup_categories(device, config, "mvtec_ad2", list(CATEGORIES), make_dm)


def main_realiad(device, config):
    from datamodules.realiad import CATEGORIES, RealIAD

    def make_dm(category, cfg):
        return RealIAD(
            root=Path(cfg["datasets_folder"]) / "realiad",
            category=category,
            image_size=cfg["image_size"],
            train_batch_size=cfg["batch"],
            eval_batch_size=cfg["batch"],
            num_workers=cfg["num_workers"],
            seed=cfg["seed"],
            resolution=cfg.get("realiad_resolution", "realiad_1024"),
            json_dir=cfg.get("realiad_json_dir", "realiad_jsons"),
        )

    _run_unsup_categories(device, config, "realiad", list(CATEGORIES), make_dm)


def main_visa(device, config):
    from datamodules.visa import Visa

    config = copy.deepcopy(config)
    config["dataset"] = "visa"
    config["ratio"] = 1

    categories = [
        "candle",
        "capsules",
        "cashew",
        "chewinggum",
        "fryum",
        "macaroni1",
        "macaroni2",
        "pcb1",
        "pcb2",
        "pcb3",
        "pcb4",
        "pipe_fryum",
    ]

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
        ]
    )

    for category in categories:
        print(f"Training on {category}")

        config["category"] = category
        config["name"] = f"{category}_{config['setup_name']}"

        seed_everything(config["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        model = SuperSimpleNet(image_size=config["image_size"], config=config)

        datamodule = Visa(
            root=Path(config["datasets_folder"]) / "visa",
            category=category,
            image_size=config["image_size"],
            train_batch_size=config["batch"],
            eval_batch_size=config["batch"],
            num_workers=config["num_workers"],
            seed=config["seed"],
        )
        datamodule.setup()

        results = train_and_eval(
            model=model, datamodule=datamodule, config=config, device=device
        )

        results_writer.add_result(
            category=category,
            last=results,
        )
        results_writer.save(
            Path(config["results_save_path"])
            / config["setup_name"]
            / config["dataset"]
            / str(config["ratio"])
        )


def main_ksdd2(device, config, supervision):
    from datamodules import ksdd2
    from datamodules.ksdd2 import KSDD2, NumSegmented

    config = copy.deepcopy(config)
    config["dataset"] = "ksdd2"
    config["category"] = "ksdd2"
    config["name"] = f"ksdd2_{config['setup_name']}"

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
            "ratio",
        ]
    )

    seed_everything(config["seed"], workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = SuperSimpleNet(image_size=ksdd2.get_default_resolution(), config=config)

    datamodule = KSDD2(
        root=Path(config["datasets_folder"]) / "KolektorSDD2",
        supervision=supervision,
        image_size=ksdd2.get_default_resolution(),
        train_batch_size=config["batch"],
        eval_batch_size=config["batch"],
        num_workers=config["num_workers"],
        num_segmented=NumSegmented(config["ratio"]),
        seed=config["seed"],
        flips=config["flips"],
        dt=config["dt"],
        dilate=config["dilate"],
    )
    datamodule.setup()

    results = train_and_eval(
        model=model, datamodule=datamodule, config=config, device=device
    )

    results["ratio"] = config["ratio"]
    results_writer.add_result(
        category="ksdd2",
        last=results,
    )
    results_writer.save(
        Path(config["results_save_path"])
        / config["setup_name"]
        / config["dataset"]
        / str(config["ratio"])
    )


def main_sensum(device, config, supervision):
    from datamodules import sensum
    from datamodules.sensum import Sensum

    config = copy.deepcopy(config)
    config["dataset"] = "sensum"

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
            "fold",
            "ratio",
        ]
    )

    for category in [sensum.Category.Capsule, sensum.Category.Softgel]:
        print(f"Training on {category.value}")

        seed_everything(config["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        for fold_num in range(3):
            config["category"] = f"{category.value}_{fold_num}"
            config["name"] = f"{category.value}_{config['setup_name']}_{fold_num}"
            config["fold"] = fold_num

            model = SuperSimpleNet(
                image_size=sensum.get_default_resolution(category), config=config
            )

            datamodule = Sensum(
                root=Path(config["datasets_folder"]) / "SensumSODF",
                supervision=supervision,
                fold=sensum.FixedFoldNumber(fold_num),
                category=category,
                image_size=sensum.get_default_resolution(category),
                train_batch_size=config["batch"],
                eval_batch_size=config["batch"],
                num_workers=config["num_workers"],
                ratio_segmented=sensum.RatioSegmented(config["ratio"]),
                seed=config["seed"],
                flips=config["flips"],
                dt=config["dt"],
                dilate=config["dilate"],
            )
            datamodule.setup()

            results = train_and_eval(
                model=model, datamodule=datamodule, config=config, device=device
            )

            # also log fold as a separate column
            results["fold"] = fold_num
            results["ratio"] = config["ratio"]
            results_writer.add_result(
                category=f"{category.value}",
                last=results,
            )
            results_writer.save(
                Path(config["results_save_path"])
                / config["setup_name"]
                / config["dataset"]
                / str(config["ratio"])
            )


# --- configuration loading -------------------------------------------------
# Defaults live here; `configs/*.yaml` overrides them, and `--set key=value`
# overrides the file. Keys not mentioned keep their default, so a config file
# only needs to list what it changes.

# YAML has no Path/tuple, so these keys are converted back after loading.
_PATH_KEYS = ("datasets_folder", "results_save_path")
_TUPLE_KEYS = ("image_size",)

# per-dataset defaults, applied before the config file
_DATASET_DEFAULTS = {
    "visa": {"perlin_thr": 0.6},
    "mvtec": {"perlin_thr": 0.2},
    # newer datasets: same unsupervised recipe as MVTec AD (README recommends the
    # MVTec parameters for custom unsupervised datasets)
    "mvtec_loco": {"perlin_thr": 0.2},
    # only the public test split has labels/masks
    "mvtec_ad2": {"perlin_thr": 0.2, "mvtec_ad2_test_type": "public"},
    # Real-IAD test sets are huge (~3-4k images / category); the intermediate
    # evaluation every 4 epochs is only for logging, so run it less often.
    # The final evaluation after training is always performed regardless.
    "realiad": {
        "perlin_thr": 0.2,
        "realiad_resolution": "realiad_1024",
        "realiad_json_dir": "realiad_jsons",  # full (clean-train) split
        "eval_step_size": 50,
    },
}


def _coerce_config(config: dict) -> dict:
    for key in _PATH_KEYS:
        if config.get(key) is not None:
            config[key] = Path(config[key])
    for key in _TUPLE_KEYS:
        if config.get(key) is not None:
            config[key] = tuple(config[key])
    return config


def load_config_file(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Config file not found: {path}")
    with path.open() as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"Config file {path} must contain a YAML mapping.")
    return loaded


def apply_overrides(config: dict, overrides) -> dict:
    """Apply `--set key=value`; the value is parsed as YAML so types survive."""
    for item in overrides or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, _, raw = item.partition("=")
        config[key.strip()] = yaml.safe_load(raw)
    return config


def build_config(
    data_name, categories=None, config_path=None, overrides=None, verbose=True
):
    """Resolve the training config without running anything.

    Kept separate from run_unsup() so notebooks/tools can obtain exactly the same
    config the trainer would use.
    """
    config = {
        "wandb_project": "ssn",
        "datasets_folder": Path("./datasets"),
        "num_workers": 8,
        "setup_name": "superSimpleNet",
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": True,  # makes no difference, just faster if false to avoid computation
        "adapt_cls_feat": False,  # (JIMS extension) cls features are not adapted
        "noise_std": 0.015,
        # "perlin_thr": x,
        "image_size": (256, 256),
        "seed": 42,
        "batch": 32,
        "epochs": 300,
        "flips": False,  # makes no difference, just faster if false to avoid computation
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": True,
        "clip_grad": False,
        "eval_step_size": 4,
        "results_save_path": Path("./results"),
        "categories": categories,
    }
    # precedence: defaults -> per-dataset defaults -> config file -> --set
    config.update(_DATASET_DEFAULTS.get(data_name, {}))
    if config_path is not None:
        config.update(load_config_file(config_path))
    config = _coerce_config(apply_overrides(config, overrides))
    # categories given on the command line always win over the config file
    if categories:
        config["categories"] = categories

    if verbose:
        print(f"[config] dataset={data_name}  setup_name={config['setup_name']}")
        print(
            f"[config] backbone={config['backbone']}  layers={config['layers']}  "
            f"noise_std={config['noise_std']}"
        )
        print(
            f"[config] image_size={config['image_size']}  batch={config['batch']}  "
            f"epochs={config['epochs']}  seed={config['seed']}"
        )
        print(f"[config] categories={config['categories'] or 'all'}")

    return config


def run_unsup(data_name, categories=None, config_path=None, overrides=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = build_config(data_name, categories, config_path, overrides)

    dispatch = {
        "visa": main_visa,
        "mvtec": main_mvtec,
        "mvtec_loco": main_mvtec_loco,
        "mvtec_ad2": main_mvtec_ad2,
        "realiad": main_realiad,
        "realiad_residual": main_realiad_residual,
    }
    if data_name in dispatch:
        dispatch[data_name](device=device, config=config)


def downsample_gt_mask(mask, fh, fw, mode="bilinear"):
    """GT mask 512² -> luoi head (fh,fw). Chi dung cho NHAN train, khong dung cho eval.

    "bilinear": hanh vi goc (DestSeg-style): bilinear + nguong 0.5. Audit 2026-08-31
    (P1-1, xac nhan boi ca 2 audit doc lap): loi manh <~4px cho gia tri o <0.5 ->
    mask BIEN MAT trong khi label van =1 -> seg loss ep pixel loi that ve "good".
    "any": adaptive max-pool — o duong neu co BAT KY pixel GT duong nao (X1).
    """
    m = mask.unsqueeze(1)
    if mode == "any":
        return (F.adaptive_max_pool2d(m, (fh, fw)) > 0.5).float()
    m = F.interpolate(m, size=(fh, fw), mode="bilinear", align_corners=True)
    return torch.where(m < 0.5, torch.zeros_like(m), torch.ones_like(m))


def train_residual(model, epochs, loader, dataset, device, clip_grad=False, th=0.5, ckpt_dir=None,
                   norm_var_w=0.0, img_balance=False, map_flat_w=0.0, mask_downsample="bilinear",
                   clip_max_norm=1.0, epoch_offset=0, hyper_w=0.0):
    """
    Reference-relative training over several products at once.

    Differs from train() in three ways:
      * with use_residual, every batch carries reference features of its product
        (ProductBatchSampler guarantees one product per batch, so the bank is built
        once per product). With use_residual=false forward() ignores ref_features,
        so the extraction is skipped entirely -- under a mixed-product sampler the
        group changes every batch and this would otherwise extract K extra images
        per step for a tensor that is then discarded.
      * masks are real Real-IAD annotations, not Perlin noise, so the batch is not
        duplicated and AnomalyGenerator stays off
      * one model is fitted over all training products instead of one per product
    """
    model.to(device)
    optimizer, scheduler = model.get_optimizers()

    for epoch in range(epochs):
        if hasattr(dataset, "_geo_epoch"):
            dataset._geo_epoch = epoch   # P3: different synthetic draws each epoch
        model.train()
        model.feature_extractor.eval()  # frozen backbone stays in eval mode
        total_loss, current_category, ref_features = 0.0, None, None
        conf_stats = [0.0, 0, 0.0, 0]  # sum(c)|n on good px, sum(c)|n on defect px
        # [hyper]: per-batch-median sums + engagement counts (good n>r' / bad n<r')
        hyp_stats = [0.0, 0.0, 0, 0.0, 0, 0.0, 0]  # med_g_sum, med_b_sum, n_batches_b, cnt_g_out, n_g, cnt_b_in, n_b

        with tqdm(total=len(loader), desc=f"{epoch}/{epochs}", unit="batch") as prog_bar:
            for i, batch in enumerate(loader):
                group = batch["group"][0]
                if model.use_residual:
                    # frozen backbone -> reference features are constant; recompute
                    # only when the sampler moves on to the next group
                    if group != current_category:
                        current_category = group
                        with torch.no_grad():
                            ref_features = model.feature_extractor(
                                dataset.reference_batch(group).to(device)
                            )

                optimizer.zero_grad()
                images = batch["image"].to(device)

                mask = batch["mask"].type(torch.float32).to(device)
                mask = downsample_gt_mask(mask, model.fh, model.fw, mask_downsample)
                label = batch["label"].to(device).type(torch.float32)

                anomaly_map, score, mask, label = model.forward(
                    images, mask, label, ref_features=ref_features
                )

                # same objective as train(): focal + truncated L1, good/bad averaged
                # separately because the pixel classes are heavily unbalanced
                seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)
                seg_l1 = torch.zeros_like(anomaly_map)
                seg_l1[mask == 0] = torch.clip(anomaly_map[mask == 0] + th, min=0)
                seg_l1[mask > 0] = torch.clip(-anomaly_map[mask > 0] + th, min=0)

                # X76 conf_head: C = sigmoid(-z) multiplies the WHOLE per-pixel seg loss
                # (focal + L1, per AnomalyVFM); reg 0.1*softplus(z) = -0.1*log(C).
                # Margin th stays as configured -- conf is a separate mechanism
                # (down-weights hard pixels) and is NOT a margin substitute.
                conf_z = getattr(model.discriminator, "last_conf", None)
                if conf_z is not None:
                    conf_c = torch.sigmoid(-conf_z)
                    seg_focal = seg_focal * conf_c
                    seg_l1 = seg_l1 * conf_c
                    with torch.no_grad():
                        conf_stats[0] += conf_c[mask == 0].sum().item()
                        conf_stats[1] += (mask == 0).sum().item()
                        conf_stats[2] += conf_c[mask > 0].sum().item()
                        conf_stats[3] += (mask > 0).sum().item()

                good = seg_l1[mask == 0]
                bad = seg_l1[mask > 0]
                seg_loss = (
                    (good.mean() if len(good) else 0)
                    + (bad.mean() if len(bad) else 0)
                    + seg_focal.mean()
                )
                if conf_z is not None:
                    seg_loss = seg_loss + 0.1 * F.softplus(conf_z).mean()

                # X77 hyper_w: ADPretrain norm-hypersphere term on projector(seg feats).
                # normal px: softplus(n-r)*e^(n-r) pulls pseudo-Huber norm <= r=0.4;
                # defect px: softplus(r'-n)*e^(r'-n) (0 if n>r') pushes >= r'=1.15.
                # exp clamped at 10 purely as overflow guard (outside operating range).
                if hyper_w > 0:
                    z = model.hyper_proj(model.last_seg_feats) * model.hyper_scale
                    hn = torch.sqrt((z ** 2).sum(dim=1, keepdim=True) + 1) - 1
                    r, rp = 0.4, 1.15
                    good_n, bad_n = hn[mask == 0], hn[mask > 0]
                    dg = good_n - r
                    l_hyp = (F.softplus(dg) * torch.exp(dg.clamp(max=10))).mean()
                    if bad_n.numel():
                        db = rp - bad_n
                        l_bad = torch.where(
                            bad_n <= rp,
                            F.softplus(db) * torch.exp(db.clamp(max=10)),
                            torch.zeros_like(db),
                        )
                        l_hyp = l_hyp + l_bad.mean()
                    seg_loss = seg_loss + hyper_w * l_hyp
                    with torch.no_grad():
                        hyp_stats[0] += good_n.median().item(); hyp_stats[4] += 1
                        hyp_stats[3] += (good_n > rp).float().mean().item()
                        if bad_n.numel():
                            hyp_stats[1] += bad_n.median().item(); hyp_stats[2] += 1
                            hyp_stats[5] += (bad_n < rp).float().mean().item(); hyp_stats[6] += 1
                # --- image-level loss -------------------------------------------------
                # img_balance: Variety is 80% anomalous with no class weighting, which
                # pushes the whole score distribution up and saturates the sigmoid on
                # object-like products (cable 0.86, screw 0.73 mean score on GOOD parts).
                # Weight each class to 1/n so normals are not drowned out.
                score_sig = torch.sigmoid(score)
                if img_balance:
                    fl = focal_loss(score_sig, label, reduction=None).reshape(-1)
                    lab = label.reshape(-1)
                    n_pos, n_neg = (lab > 0.5).sum(), (lab <= 0.5).sum()
                    w = torch.where(
                        lab > 0.5,
                        1.0 / n_pos.clamp(min=1),
                        1.0 / n_neg.clamp(min=1),
                    )
                    img_loss = (fl * w).sum() / 2
                else:
                    img_loss = focal_loss(score_sig, label)
                loss = seg_loss + img_loss

                # norm_var_w: the measured failure mode is that the NORMAL-class score
                # sits at a different level for every product (spread 0.83 across MVTec),
                # which is what makes one fixed threshold unusable. The mixed sampler puts
                # ~12 distinct products in every batch of 16, so the variance of the
                # normal-class scores inside a batch IS an estimate of the cross-product
                # spread. Penalising it directly optimises the quantity that is broken.
                if norm_var_w > 0:
                    normal_s = score_sig[label <= 0.5]
                    if normal_s.numel() >= 2:
                        loss = loss + norm_var_w * normal_s.var()

                # map_flat_w: yeu cau trien khai la "anh BINH THUONG vao thi khong duoc
                # to gi ca". Loss goc chi ep TUNG pixel xuong duoi nguong, khong ep map
                # PHANG -- nen tren san pham la, map van sang o moi canh/chi tiet hinh hoc
                # (do duoc: 8/30 anh top-1% nam hoan toan ngoai vung loi). Phat phuong sai
                # cua map tren anh khong loi ep do TUONG PHAN trong anh ve 0, dung thu ma
                # readout `top1% - median` do va dung thu khach hang nhin thay.
                if map_flat_w > 0:
                    good_img = (label <= 0.5)
                    if good_img.any():
                        gm = torch.sigmoid(anomaly_map[good_img])
                        loss = loss + map_flat_w * gm.reshape(gm.shape[0], -1).var(dim=1).mean()

                loss.backward()
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
                optimizer.step()

                total_loss += loss.detach().cpu().item()
                prog_bar.set_postfix(avg_loss=round(total_loss / (i + 1), 5), product=group)
                prog_bar.update(1)
        if hyp_stats[4]:
            # engagement diagnostic (pre-registered): n gap good-vs-bad must open by
            # epoch 2, else the loss is not acting (degenerate regime, see X76)
            print(f"[hyper] epoch {epoch}: n_good_med {hyp_stats[0] / hyp_stats[4]:.3f} "
                  f"n_bad_med {hyp_stats[1] / max(hyp_stats[2], 1):.3f} "
                  f"frac_good>r' {hyp_stats[3] / hyp_stats[4]:.3f} "
                  f"frac_bad<r' {hyp_stats[5] / max(hyp_stats[6], 1):.3f}", flush=True)
        if conf_stats[1]:
            # c_good/c_bad ~ curriculum diagnostic: starts low (~0.05 at init), must
            # climb as pixels get easy; flat-low = conf still throttling the seg head
            print(f"[conf] epoch {epoch}: c_good {conf_stats[0] / conf_stats[1]:.3f} "
                  f"c_bad {conf_stats[2] / max(conf_stats[3], 1):.3f}", flush=True)
        scheduler.step()
        # Per-epoch checkpoints so the best epoch can be picked on a validation
        # split instead of hard-coding the epoch count (Variety has 3x the samples
        # of Real-IAD 30 and the tiny head overfits early, see E11).
        if ckpt_dir is not None:
            # epoch_offset: continuation runs keep GLOBAL numbering in the same dir
            # (init_checkpoint = epoch{offset} of the same setup)
            n = epoch + 1 + epoch_offset
            model.save_model(Path(ckpt_dir) / f"epoch{n}")
            print(f"[residual] epoch {n} -> {Path(ckpt_dir) / f'epoch{n}' / 'weights.pt'}")

    return model


def main_realiad_residual(device, config):
    """One reference-relative model over many Real-IAD products."""
    from anomalib.data.datasets.image.realiad import CATEGORIES
    from torch.utils.data import DataLoader

    from datamodules.mvtec import MVTec
    from datamodules.realiad_multi import (
        HOLDOUT,
        ProductBatchSampler,
        RealIADMultiDataset,
    )

    seed_everything(config["seed"], workers=True)

    # `key: null` in YAML makes .get(key, default) return None, not the default
    # Real-IAD Variety: categories come from a fixed split file (120/20/20) so the
    # test split is never touched during development. `split_file` + `split_holdout`
    # ("val" | "test") select the fold; falling back to the Real-IAD 30 list otherwise.
    split_file = config.get("split_file")
    if split_file:
        import json as _json
        split = _json.load(open(split_file))
        holdout = config.get("holdout_categories") or split[config.get("split_holdout", "val")]
        train_categories = config.get("train_categories") or split["train"]
    else:
        holdout = config.get("holdout_categories") or HOLDOUT
        train_categories = config.get("train_categories") or [
            c for c in CATEGORIES if c not in holdout
        ]

    # the transforms live on SSNDataModule; borrow them rather than rebuilding
    transform_source = MVTec(
        root=Path(config["datasets_folder"]) / "mvtec",
        category="bottle",
        image_size=config["image_size"],
    )

    # augment: SSN trains with Resize+Normalize only. The measured failure mode is that
    # the head keys on product identity/pose (product-ID probe stayed at 1.0000 in every
    # ablation), and flips/rot90 are the cheapest direct attack on that -- they change the
    # pose while leaving "is this patch damaged" untouched. Albumentations applies them to
    # the mask as well, so the supervision stays aligned.
    if config.get("augment", False):
        import albumentations as A
        base = list(transform_source.transform_train.transforms)
        aug = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
               A.RandomRotate90(p=0.75)]
        if config.get("augment_color", True):
            aug.append(A.RandomBrightnessContrast(brightness_limit=0.12,
                                                  contrast_limit=0.12, p=0.3))
        # geometry/colour BEFORE Normalize+ToTensor (which must stay last)
        n_last = 2 if len(base) >= 2 else 1
        train_tf = A.Compose(base[:-n_last] + aug + base[-n_last:],
                             additional_targets={"loss_mask": "mask"})
        print(f"[augment] {[type(t).__name__ for t in aug]}", flush=True)
    else:
        train_tf = transform_source.transform_train

    # train_subset_file: fixed image list ("category/relative_image_path" per line),
    # e.g. the fixed-budget P-1 arms from tools/make_p1_subsets.py. Categories are
    # taken from the list itself.
    keep = None
    if config.get("train_subset_file"):
        keep = set(Path(config["train_subset_file"]).read_text().split())
        train_categories = sorted({k.split("/", 1)[0] for k in keep})
        print(f"[subset] {config['train_subset_file']}: {len(keep):,} images, "
              f"{len(train_categories)} categories", flush=True)

    dataset = RealIADMultiDataset(
        root=Path(config["datasets_folder"]) / config.get("realiad_root", "realiad"),
        categories=train_categories,
        transform=train_tf,
        split=Split.TRAIN,
        resolution=config.get("realiad_resolution") or "realiad_1024",
        json_dir=config.get("realiad_json_dir") or "realiad_jsons",
        n_reference=config.get("n_references") or 8,
        defect_classes=config.get("defect_classes"),
        max_normal_per_category=config.get("max_normal_per_category"),
        per_view=config.get("per_view", False),
        seed=config["seed"],
        geo_synth_p=config.get("geo_synth_p", 0.0),
        keep=keep,
    )
    if keep is not None and len(dataset) != len(keep):
        raise SystemExit(f"[subset] {len(keep) - len(dataset)} listed images not found")
    if config.get("geo_synth_p", 0.0) > 0:
        print(f"[geo_synth] P3: normal -> geometric synthetic anomaly with p={config['geo_synth_p']}", flush=True)

    # extra_sources: gop them nguon du lieu KHAC (khac rig, khac do phan giai, khac json).
    #
    # Vi sao can: do duoc rang them SKU tu CUNG mot bo chup lam GIAM kha nang khai quat
    # sang mien khac -- di tu 25 len 120 san pham cung rig, MVTec tut 0.932 -> 0.857.
    # Cai model thieu khong phai so ma hang ma la da dang MAY CHUP / anh sang / khoang
    # cach / cam bien. Real-IAD 30 la mot rig khac han Variety, nen gop no vao la phep
    # thu truc tiep cho gia thuyet do.
    #
    # Moi phan tu: {root, resolution, json_dir, categories(null=tat ca tu json_dir)}
    extras = config.get("extra_sources") or []
    if extras:
        from torch.utils.data import ConcatDataset
        parts = [dataset]
        for i, src in enumerate(extras):
            root = Path(config["datasets_folder"]) / src["root"]
            cats = src.get("categories")
            if not cats:
                jd = root / src["json_dir"]
                cats = sorted(p.stem for p in jd.glob("*.json"))
            d = RealIADMultiDataset(
                root=root, categories=cats, transform=train_tf, split=Split.TRAIN,
                resolution=src["resolution"], json_dir=src["json_dir"],
                n_reference=config.get("n_references") or 8,
                defect_classes=config.get("defect_classes"),
                max_normal_per_category=src.get("max_normal_per_category",
                                               config.get("max_normal_per_category")),
                per_view=config.get("per_view", False), seed=config["seed"],
                geo_synth_p=config.get("geo_synth_p", 0.0),
            )
            print(f"[extra_sources] #{i+1} {src['root']}/{src['resolution']}: "
                  f"{len(cats)} category, {len(d):,} mau", flush=True)
            parts.append(d)
        dataset = ConcatDataset(parts)
        print(f"[extra_sources] tong cong {len(dataset):,} mau tu {len(parts)} nguon", flush=True)
    # sampler: "product" (default, B0) keeps one product per batch, which the
    # ReferenceBank requires. "mixed" (B1) is a plain global shuffle over the pooled
    # index: same samples, same per-product counts, same normal/anomaly ratio, same
    # defect-class frequency -- only the ORDER changes, so products are interleaved
    # inside every batch instead of running for hundreds of consecutive batches.
    sampler_mode = config.get("sampler", "product")
    if sampler_mode == "mixed":
        if config.get("use_residual", False):
            raise SystemExit(
                "sampler=mixed is incompatible with use_residual=true: the "
                "ReferenceBank is per-product and a mixed batch would need one "
                "bank per sample."
            )
        loader = DataLoader(
            dataset,
            batch_size=config["batch"],
            shuffle=True,
            drop_last=False,
            num_workers=config["num_workers"],
            pin_memory=True,
        )
    elif sampler_mode == "product":
        loader = DataLoader(
            dataset,
            batch_sampler=ProductBatchSampler(
                dataset.index_by_category, config["batch"], seed=config["seed"]
            ),
            num_workers=config["num_workers"],
            pin_memory=True,
        )
    else:
        raise SystemExit(f"Unknown sampler {sampler_mode!r}; use product|mixed")

    print(f"[residual] sampler: {sampler_mode}")
    print(f"[residual] train products : {len(train_categories)}")
    print(f"[residual] holdout products: {holdout}")
    print(f"[residual] samples: {len(dataset):,}  batches/epoch: {len(loader):,}")
    print(f"[residual] references/product: {config.get('n_references') or 8}")

    model = SuperSimpleNet(image_size=config["image_size"], config=config)
    # warm-start heads/adaptor from a previous run (backbone is frozen and not in
    # checkpoints; load_model already uses strict=False)
    if config.get("init_checkpoint"):
        model.load_model(config["init_checkpoint"])
    # X64: freeze everything except the classification-score FC stack
    if config.get("freeze_all_but_cls"):
        for p in model.parameters():
            p.requires_grad_(False)
        trainable = list(model.discriminator.fc_score.parameters())
        if model.discriminator.inter_cls is not None:
            trainable += list(model.discriminator.inter_cls.parameters())
        for p in trainable:
            p.requires_grad_(True)
        n = sum(p.numel() for p in trainable)
        print(f"[freeze] all frozen except fc_score+inter_cls ({n} params)")
    save_path = (
        Path(config["results_save_path"])
        / config["setup_name"]
        / "checkpoints"
        / "realiad_residual"
        / "1"
    )
    # A reused setup_name silently overwrote the X77 seed-7 weights (2026-10-12).
    # Refuse to train into a non-empty checkpoint dir unless this is a declared
    # continuation (epoch_offset > 0) or overwrite is explicitly allowed.
    if (
        save_path.exists()
        and any(save_path.iterdir())
        and not config.get("epoch_offset")
        and not config.get("allow_overwrite")
    ):
        raise SystemExit(
            f"{save_path} already holds checkpoints. Use a new setup_name, or pass "
            "--set allow_overwrite=true if overwriting is intended."
        )
    train_residual(
        model=model,
        epochs=config["epochs"],
        loader=loader,
        dataset=dataset,
        device=device,
        clip_grad=config["clip_grad"],
        clip_max_norm=config.get("clip_max_norm", 1.0),
        epoch_offset=config.get("epoch_offset", 0),
        # X70: truncated-L1 margin. 0.5 = original (background sigmoid(-0.5)=0.373);
        # large values approximate "no margin" (push clean pixels towards 0).
        th=config.get("seg_margin", 0.5),
        ckpt_dir=save_path if config.get("save_every_epoch") else None,
        norm_var_w=config.get("norm_var_w", 0.0),
        img_balance=config.get("img_balance", False),
        map_flat_w=config.get("map_flat_w", 0.0),
        mask_downsample=config.get("mask_downsample", "bilinear"),
        hyper_w=config.get("hyper_w", 0.0),
    )

    model.save_model(save_path)
    print(f"[residual] saved -> {save_path / 'weights.pt'}")
    print("[residual] evaluate with: .venv/bin/python tools/eval_fewshot.py --help")
    return model


def run_sup(data_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {
        "wandb_project": "ssn",
        "datasets_folder": Path("./datasets"),
        "num_workers": 1,
        "setup_name": "superSimpleNet",
        "dt": (3, 2),   # distance transform
        "dilate": 7,    # dilate mask
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": False,
        "adapt_cls_feat": False,  # (JIMS extension) cls features are not adapted
        "noise_std": 0.015,
        "perlin_thr": 0.6,
        "seed": 456654,
        "batch": 32,
        "epochs": 300,
        "flips": True,
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": False,
        "clip_grad": True,
        "eval_step_size": 4,
        "results_save_path": Path("./results"),
    }
    if data_name == "sensum":
        from datamodules.sensum import RatioSegmented

        config["ratio"] = RatioSegmented.M100.value

        if float(config["ratio"]) == 0:
            config["perlin_thr"] = 0.2
        main_sensum(
            device=device, config=config, supervision=Supervision.MIXED_SUPERVISION
        )
    if data_name == "ksdd2":
        from datamodules.ksdd2 import NumSegmented

        config["ratio"] = NumSegmented.N246.value

        if float(config["ratio"]) == 0:
            config["perlin_thr"] = 0.2
        main_ksdd2(
            device=device, config=config, supervision=Supervision.MIXED_SUPERVISION
        )


def main():
    datasets = [
        "mvtec", "mvtec_loco", "mvtec_ad2", "realiad", "realiad_residual",
        "visa", "ksdd2", "sensum",
    ]
    usage = (
        f"Usage: python train.py {{{'|'.join(datasets)}}} [category ...] "
        f"[--config configs/FILE.yaml] [--set key=value ...]"
    )

    config_path = None
    overrides = []
    positional = []

    argv = sys.argv[1:]
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("--config", "-c", "--set", "-s"):
            if index + 1 >= len(argv):
                raise SystemExit(f"{arg} expects a value.\n{usage}")
            if arg in ("--config", "-c"):
                config_path = argv[index + 1]
            else:
                overrides.append(argv[index + 1])
            index += 2
            continue
        if arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]
        elif arg.startswith("--set="):
            overrides.append(arg.split("=", 1)[1])
        elif arg.startswith("-"):
            raise SystemExit(f"Unknown option {arg!r}.\n{usage}")
        else:
            positional.append(arg)
        index += 1

    if not positional:
        raise SystemExit(usage)

    data_name = positional[0].lower()
    if data_name not in datasets:
        raise SystemExit(
            f"Unknown dataset {data_name!r}. Choose one of: {', '.join(datasets)}."
        )
    categories = positional[1:] or None

    run_unsup(
        data_name,
        categories=categories,
        config_path=config_path,
        overrides=overrides,
    )
    run_sup(data_name)


if __name__ == "__main__":
    main()
