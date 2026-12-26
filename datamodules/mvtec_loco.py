"""
MVTec LOCO AD datamodule (unsupervised setting).

Directory layout (as downloaded by anomalib / prepare_mvtec_loco.py):
    mvtec_loco/<category>/
        train/good/*.png
        validation/good/*.png            (unused)
        test/{good,logical_anomalies,structural_anomalies}/*.png
        ground_truth/{logical_anomalies,structural_anomalies}/<img_id>/000.png, 001.png, ...

Every anomalous test image can have several ground-truth mask files (one per defect
region). All of them are packed into ``mask_path`` as a ';'-separated string and merged
(logical OR) at load time by ``SSNDataset.read_mask``.

The dataframe is built here instead of using ``anomalib.data.datasets.image.mvtec_loco.make_dataset``
because that helper fails with pandas>=2.2 (list assignment into a ``str`` column).
"""

from pathlib import Path

import albumentations as A
import pandas as pd
from anomalib.data.utils import Split
from pandas import DataFrame

from datamodules.base import Supervision
from datamodules.base.datamodule import InputNormalizationMethod, SSNDataModule
from datamodules.base.dataset import SSNDataset

CATEGORIES = (
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
)

IMG_EXTENSIONS = (".png", ".PNG")


def make_mvtec_loco_dataset(root_category: Path, split: Split) -> DataFrame:
    """
    Build a samples dataframe with columns:
        image_path, mask_path (';'-joined string, '' for normal), label, label_index, split
    """
    root_category = Path(root_category)
    split_dir = "train" if split == Split.TRAIN else "test"
    split_root = root_category / split_dir
    if not split_root.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_root}")

    records = []
    for label_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
        label = label_dir.name
        is_normal = label == "good"
        for img in sorted(p for p in label_dir.iterdir() if p.suffix in IMG_EXTENSIONS):
            if is_normal:
                mask_path = ""
            else:
                gt_dir = root_category / "ground_truth" / label / img.stem
                masks = sorted(
                    str(p) for p in gt_dir.iterdir() if p.suffix in IMG_EXTENSIONS
                ) if gt_dir.is_dir() else []
                if not masks:
                    raise FileNotFoundError(f"No ground truth masks found in {gt_dir}")
                mask_path = SSNDataset.MASK_PATH_SEP.join(masks)
            records.append(
                {
                    "image_path": str(img),
                    "mask_path": mask_path,
                    "label": label,
                    "label_index": 0 if is_normal else 1,
                    "split": split_dir,
                }
            )

    samples = pd.DataFrame.from_records(
        records, columns=["image_path", "mask_path", "label", "label_index", "split"]
    )
    samples["label_index"] = samples["label_index"].astype(int)
    return samples


class MVTecLOCODataset(SSNDataset):
    def __init__(
        self,
        root: Path,
        category: str,
        transform: A.Compose,
        split: Split,
        normal_flips: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__(
            transform=transform,
            root=root,
            split=split,
            flips=False,
            normal_flips=normal_flips,
            supervision=Supervision.UNSUPERVISED,
            debug=debug,
        )
        self.root_category = Path(root) / Path(category)

    def make_dataset(self) -> tuple[DataFrame, DataFrame]:
        samples = make_mvtec_loco_dataset(self.root_category, self.split)
        # unsupervised: everything goes through the first (normal) dataframe, same as MVTec
        return samples, pd.DataFrame(columns=samples.columns)


class MVTecLOCO(SSNDataModule):
    """
    Datamodule for MVTec LOCO AD (unsupervised). Same interface as ``MVTec``.
    """

    def __init__(
        self,
        root: Path | str,
        category: str,
        image_size: tuple[int, int] | None = (256, 256),
        normalization: str
        | InputNormalizationMethod = InputNormalizationMethod.IMAGENET,
        train_batch_size: int = 8,
        eval_batch_size: int = 8,
        num_workers: int = 0,
        seed: int | None = None,
        normal_flips: bool = False,
        debug: bool = False,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(
                f"Unknown MVTec LOCO category {category!r}. "
                f"Available categories: {', '.join(CATEGORIES)}"
            )

        print(f"Resolution set to: {image_size}")

        super().__init__(
            root=root,
            supervision=Supervision.UNSUPERVISED,
            image_size=image_size,
            normalization=normalization,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            seed=seed,
            flips=False,
        )

        self.train_data = MVTecLOCODataset(
            category=category,
            transform=self.transform_train,
            split=Split.TRAIN,
            root=root,
            debug=debug,
            normal_flips=normal_flips,
        )
        self.test_data = MVTecLOCODataset(
            category=category,
            transform=self.transform_eval,
            split=Split.TEST,
            root=root,
            debug=debug,
        )
