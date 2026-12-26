"""
Real-IAD datamodule (unsupervised setting).

Directory layout (as downloaded by prepare_realiad.py):
    realiad/
        realiad_1024/<category>/{OK,NG}/...           images (+ .png masks next to NG images)
        realiad_jsons/<category>.json                 official full split (train = OK only)
        realiad_jsons_fuiad_0.0|0.1|0.2|0.4/...       noisy-train ("FUIAD") splits
        realiad_jsons_sv/...                          single-view splits

Uses ``anomalib.data.datasets.image.realiad.make_realiad_dataset`` with the chosen json.
"""

import json
from pathlib import Path

import albumentations as A
import pandas as pd
from anomalib.data.datasets.image.realiad import CATEGORIES, make_realiad_dataset
from anomalib.data.utils import Split
from pandas import DataFrame

from datamodules.base import Supervision
from datamodules.base.datamodule import InputNormalizationMethod, SSNDataModule
from datamodules.base.dataset import SSNDataset


class RealIADDataset(SSNDataset):
    def __init__(
        self,
        root: Path,
        category: str,
        transform: A.Compose,
        split: Split,
        resolution: str = "realiad_1024",
        json_dir: str = "realiad_jsons",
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
        self.root_category = Path(root) / resolution / category
        self.json_path = Path(root) / json_dir / f"{category}.json"

    def make_dataset(self) -> tuple[DataFrame, DataFrame]:
        if not self.json_path.is_file():
            raise FileNotFoundError(f"Missing Real-IAD split json: {self.json_path}")
        with open(self.json_path) as f:
            metadata = json.load(f)
        samples = make_realiad_dataset(
            self.root_category, self.split, metadata=metadata
        ).copy()
        samples["mask_path"] = samples["mask_path"].apply(
            SSNDataset.mask_path_to_str
        )
        samples["label_index"] = samples["label_index"].astype(int)
        return samples, pd.DataFrame(columns=samples.columns)


class RealIAD(SSNDataModule):
    """
    Datamodule for Real-IAD (unsupervised). Same interface as ``MVTec``.

    Args:
        resolution: sub-folder with the images (realiad_1024 / realiad_512 / realiad_256 / realiad_raw)
        json_dir: sub-folder with the split jsons (realiad_jsons, realiad_jsons_fuiad_0.1, realiad_jsons_sv, ...)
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
        resolution: str = "realiad_1024",
        json_dir: str = "realiad_jsons",
        debug: bool = False,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(
                f"Unknown Real-IAD category {category!r}. "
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

        common = dict(
            category=category, root=root, resolution=resolution, json_dir=json_dir, debug=debug
        )
        self.train_data = RealIADDataset(
            transform=self.transform_train,
            split=Split.TRAIN,
            normal_flips=normal_flips,
            **common,
        )
        self.test_data = RealIADDataset(
            transform=self.transform_eval,
            split=Split.TEST,
            **common,
        )
