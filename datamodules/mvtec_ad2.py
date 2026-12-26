"""
MVTec AD 2 datamodule (unsupervised setting).

Directory layout (as downloaded by anomalib / prepare_mvtec_ad2.py):
    mvtec_ad_2/<category>/
        train/good/*.png
        validation/good/*.png                       (unused for training)
        test_public/{good,bad}/*.png + test_public/ground_truth/bad/*_mask.png
        test_private/*.png, test_private_mixed/*.png (no labels -> cannot be scored locally)

Only ``test_public`` has labels + masks, so it is used as the test split for metrics.
Uses ``anomalib.data.datasets.image.mvtecad2.make_mvtec2_dataset``.
"""

from pathlib import Path

import albumentations as A
import pandas as pd
from anomalib.data.datasets.image.mvtecad2 import (
    CATEGORIES,
    TestType,
    make_mvtec2_dataset,
)
from anomalib.data.utils import Split
from pandas import DataFrame

from datamodules.base import Supervision
from datamodules.base.datamodule import InputNormalizationMethod, SSNDataModule
from datamodules.base.dataset import SSNDataset


class MVTecAD2Dataset(SSNDataset):
    def __init__(
        self,
        root: Path,
        category: str,
        transform: A.Compose,
        split: Split,
        test_type: TestType = TestType.PUBLIC,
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
        self.test_type = test_type

    def make_dataset(self) -> tuple[DataFrame, DataFrame]:
        samples = make_mvtec2_dataset(
            self.root_category, self.split, test_type=self.test_type
        )
        # normalise mask_path: NaN/None -> '' ; label_index -> int
        samples = samples.copy()
        samples["mask_path"] = samples["mask_path"].apply(
            SSNDataset.mask_path_to_str
        )
        samples["label_index"] = samples["label_index"].astype(int)
        if (samples["label_index"] < 0).any():
            raise ValueError(
                "MVTec AD 2 private test splits have no labels and cannot be evaluated "
                "locally; use test_type=TestType.PUBLIC."
            )
        return samples, pd.DataFrame(columns=samples.columns)


class MVTecAD2(SSNDataModule):
    """
    Datamodule for MVTec AD 2 (unsupervised). Same interface as ``MVTec``.

    Args:
        test_type: which test split to evaluate on; only PUBLIC has ground truth.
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
        test_type: TestType | str = TestType.PUBLIC,
        debug: bool = False,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(
                f"Unknown MVTec AD 2 category {category!r}. "
                f"Available categories: {', '.join(CATEGORIES)}"
            )
        test_type = TestType(test_type)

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

        self.train_data = MVTecAD2Dataset(
            category=category,
            transform=self.transform_train,
            split=Split.TRAIN,
            root=root,
            debug=debug,
            normal_flips=normal_flips,
        )
        self.test_data = MVTecAD2Dataset(
            category=category,
            transform=self.transform_eval,
            split=Split.TEST,
            test_type=test_type,
            root=root,
            debug=debug,
        )
