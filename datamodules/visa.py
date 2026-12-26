from pathlib import Path

import albumentations as A
import pandas as pd
from anomalib.data.utils import Split
from pandas import DataFrame

from datamodules.base import Supervision
from datamodules.base.datamodule import InputNormalizationMethod, SSNDataModule
from datamodules.base.dataset import SSNDataset

CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]


class VisADataset(SSNDataset):
    """VisA (VisA_20220922 layout) via the official split_csv/1cls.csv."""

    def __init__(
        self,
        root: Path,
        category: str,
        transform: A.Compose,
        split: Split,
        debug: bool = False,
    ) -> None:
        super().__init__(
            transform=transform,
            root=root,
            split=split,
            flips=False,
            normal_flips=False,
            supervision=Supervision.UNSUPERVISED,
            debug=debug,
        )
        self.category = category

    def make_dataset(self) -> tuple[DataFrame, DataFrame]:
        # the official csv has Windows line endings -> strip every string cell
        csv = pd.read_csv(Path(self.root) / "split_csv" / "1cls.csv")
        csv = csv.apply(lambda col: col.str.strip() if col.dtype == object else col)
        csv = csv[(csv["object"] == self.category)
                  & (csv["split"] == self.split.value)]
        samples = pd.DataFrame({
            "image_path": [str(Path(self.root) / p) for p in csv["image"]],
            "mask_path": [
                str(Path(self.root) / m) if isinstance(m, str) and m else ""
                for m in csv["mask"]
            ],
            "label_index": (csv["label"] == "anomaly").astype(int).to_numpy(),
        })
        return samples, pd.DataFrame(columns=samples.columns)

    @classmethod
    def read_mask(cls, mask_path, image_hw):
        # VisA masks store foreground as 1 (not 255) -> binarize > 0
        import cv2
        import numpy as np

        mp = cls.mask_path_to_str(mask_path)
        mask_image = cv2.imread(mp, flags=cv2.IMREAD_GRAYSCALE)
        if mask_image is None:
            raise FileNotFoundError(f"Could not read anomaly mask: {mp}")
        if mask_image.shape != tuple(image_hw):
            mask_image = cv2.resize(
                mask_image, (image_hw[1], image_hw[0]), interpolation=cv2.INTER_NEAREST
            )
        return (mask_image > 0).astype(np.float32)


class VisA(SSNDataModule):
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
        debug: bool = False,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(
                f"Unknown VisA category {category!r}. "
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

        self.train_data = VisADataset(
            root=Path(root), category=category,
            transform=self.transform_train, split=Split.TRAIN, debug=debug,
        )
        self.test_data = VisADataset(
            root=Path(root), category=category,
            transform=self.transform_eval, split=Split.TEST, debug=debug,
        )
