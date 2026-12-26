"""
Real-IAD pooled across products, split BY PRODUCT, for reference-relative training.

Why a separate datamodule instead of reusing datamodules/realiad.py:

1. Split by product, not by image. Randomly splitting images puts every product on
   both sides, so the model can memorise "a scratch on toy_brick's wood looks like
   this" and the score says nothing about unseen products. Holdout products are
   withheld entirely.
2. Train on REAL defects. Real-IAD ships 51,329 annotated NG images; the official
   json keeps them all in the test split because the benchmark is unsupervised.
   Reference-relative training wants those masks, so the split is rebuilt here.
3. Reserve a reference pool. Each product keeps n_reference normal images aside,
   never used as samples, to build the ReferenceBank at enrolment time.

Defect-type codes in the json `anomaly_class` field (pinyin initials, verified for
HS by inspection): HS scratch, ZW contamination, QS missing, AK pit, CH abrasion,
BX deformation, PS breakage, YW foreign object.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anomalib.data.utils import Split, read_image
from torch.utils.data import Dataset, Sampler

from datamodules.base.dataset import SSNDataset
from datamodules.geo_synth import apply_geo_synth

# 23 of the 30 products have HS (scratch) defects; the 5 holdout products are picked
# to span materials: wood, electronics, adhesive film, ceramic, metal foil.
HOLDOUT = ["woodstick", "pcb", "tape", "porcelain_doll", "phone_battery"]


class RealIADMultiDataset(Dataset):
    """Pooled Real-IAD samples with a per-product reference pool."""

    def __init__(
        self,
        root: Path | str,
        categories: list[str],
        transform,
        split: Split,
        resolution: str = "realiad_1024",
        json_dir: str = "realiad_jsons",
        n_reference: int = 8,
        defect_classes: list[str] | None = None,
        max_normal_per_category: int | None = None,
        per_view: bool = False,
        seed: int = 42,
        geo_synth_p: float = 0.0,
        json_splits: tuple[str, ...] = ("train", "test"),
        keep: set[str] | None = None,
    ) -> None:
        # keep: optional set of "category/relative_image_path" entries. When given,
        # only those images are used and no reference pool is held out (no-reference
        # models never read it; holding it out would shrink fixed-size subsets).
        # json_splits: which official json splits to read. Training pools both;
        # ("test",) scores only the benchmark's official test list.
        # P3: probability that a NORMAL sample is turned into a geometric synthetic anomaly
        self.geo_synth_p = geo_synth_p
        self._geo_seed = seed
        self._geo_epoch = 0
        self.root = Path(root)
        self.transform = transform
        self.split = split
        self.n_reference = n_reference
        self.resolution = resolution
        self.per_view = per_view

        frames, self.references = [], {}
        for category in categories:
            json_path = self.root / json_dir / f"{category}.json"
            if not json_path.is_file():
                raise FileNotFoundError(f"Missing Real-IAD split json: {json_path}")
            with open(json_path) as handle:
                metadata = json.load(handle)

            base = self.root / resolution / category
            rows = []
            for entry in [e for sp in json_splits for e in metadata.get(sp, [])]:
                anomaly_class = entry.get("anomaly_class")
                # Real-IAD 30 json carries meta.normal_class; Real-IAD Variety json has
                # no meta block at all and uses "OK" for normal images.
                normal_class = metadata.get("meta", {}).get("normal_class", "OK")
                is_normal = anomaly_class == normal_class
                if not is_normal and defect_classes and anomaly_class not in defect_classes:
                    continue
                rows.append(
                    {
                        "image_path": str(base / entry["image_path"]),
                        "mask_path": SSNDataset.mask_path_to_str(
                            str(base / entry["mask_path"]) if entry.get("mask_path") else None
                        ),
                        "label_index": 0 if is_normal else 1,
                        "anomaly_class": anomaly_class,
                        "category": category,
                        "key": f"{category}/{entry['image_path']}",
                    }
                )
            frame = pd.DataFrame(rows)

            # Real-IAD photographs every object from 5 fixed angles (C1..C5). A
            # reference taken from another angle makes the residual encode viewpoint
            # rather than defect, so with per_view the bank is keyed by (product,
            # view) -- which is also what a customer's fixed camera looks like.
            frame["view"] = frame.image_path.str.extract(r"_(C\d)_", expand=False)
            frame["view"] = frame["view"].fillna("C0")
            frame["group"] = (
                frame.category + "/" + frame["view"] if per_view else frame.category
            )

            if keep is not None:
                frame = frame[frame.key.isin(keep)]
                frames.append(frame)
                continue

            # hold the reference pool out of the samples so enrolment images are
            # never scored against themselves
            ref_idx = []
            for group, sub in frame.groupby("group", sort=False):
                normals = sub[sub.label_index == 0]
                if len(normals) < n_reference:
                    raise ValueError(
                        f"{group}: only {len(normals)} normals, need {n_reference}"
                    )
                picked = list(normals.index[:n_reference])
                self.references[group] = frame.loc[picked, "image_path"].tolist()
                ref_idx.extend(picked)
            frame = frame.drop(index=ref_idx)

            # Real-IAD ships ~2.7k normals per product against ~1.7k defects; keeping
            # every normal makes an epoch 3x longer for little signal, so cap them.
            if max_normal_per_category is not None:
                normals = frame[frame.label_index == 0]
                if len(normals) > max_normal_per_category:
                    keep = normals.sample(
                        max_normal_per_category, random_state=seed
                    ).index
                    frame = frame.drop(index=normals.index.difference(keep))

            frames.append(frame)

        self.samples = pd.concat(frames, ignore_index=True)
        self.categories = list(categories)
        # A "group" is the unit that owns one ReferenceBank: the product, or the
        # (product, view) pair under per_view. ProductBatchSampler batches by group
        # so a batch never mixes banks.
        self.groups = list(dict.fromkeys(self.samples.group.tolist()))
        self.index_by_group = {
            g: self.samples.index[self.samples.group == g].tolist()
            for g in self.groups
        }
        # kept for callers written before per_view existed
        self.index_by_category = self.index_by_group

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read(path: str) -> np.ndarray:
        # anomalib>=2 read_image returns float [0,1]; A.Normalize expects 0-255
        image = read_image(path)
        if image.dtype != np.uint8:
            image = (image * 255).round().astype(np.uint8)
        return image

    def reference_batch(self, group: str) -> torch.Tensor:
        """(K, 3, H, W) transformed reference images for one group."""
        images = []
        for path in self.references[group]:
            image = self._read(path)
            images.append(self.transform(image=image, mask=np.zeros(image.shape[:2], np.float32))["image"])
        return torch.stack(images)

    def __getitem__(self, index: int) -> dict:
        row = self.samples.iloc[index]
        image = self._read(row.image_path)

        label = int(row.label_index)
        is_segmented = bool(row.mask_path) or label == 0
        if label == 0 or not row.mask_path:
            mask = np.zeros(image.shape[:2], dtype=np.float32)
        else:
            mask = SSNDataset.read_mask(row.mask_path, image.shape[:2])

        if label == 0 and self.geo_synth_p > 0:
            rng = np.random.default_rng((self._geo_seed * 1_000_003 + self._geo_epoch * 7_919 + index) & 0xFFFFFFFF)
            if rng.random() < self.geo_synth_p:
                r = apply_geo_synth(image, rng)
                if r is not None:
                    image, mask, _ = r
                    label, is_segmented = 1, True

        out = self.transform(image=image, mask=mask)
        return {
            "image": out["image"],
            "mask": out["mask"],
            "label": label,
            # plain python bool: numpy.bool_ breaks default_collate
            "is_segmented": is_segmented,
            "image_path": row.image_path,
            "mask_path": row.mask_path,
            "category": row.category,
            # the ReferenceBank key; equals category unless per_view is on
            "group": row.group,
        }


class ProductBatchSampler(Sampler):
    """
    Batches drawn from a single product.

    The ReferenceBank is per-product, so mixing products inside a batch would force
    rebuilding it per sample. One product per batch means one bank per batch.
    """

    def __init__(
        self,
        index_by_category: dict,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
        contiguous_products: bool = True,
    ):
        self.index_by_category = index_by_category
        self.batch_size = batch_size
        self.shuffle = shuffle
        # Reference features are constant (frozen backbone), so keeping all batches
        # of one product together lets the trainer extract them once per product per
        # epoch instead of once per batch. Product order is still shuffled.
        self.contiguous_products = contiguous_products
        self.generator = np.random.default_rng(seed)

    def __iter__(self):
        per_product = []
        for indices in self.index_by_category.values():
            indices = list(indices)
            if self.shuffle:
                self.generator.shuffle(indices)
            per_product.append(
                [
                    indices[i : i + self.batch_size]
                    for i in range(0, len(indices), self.batch_size)
                ]
            )
        if self.shuffle:
            self.generator.shuffle(per_product)

        batches = [b for product in per_product for b in product]
        if self.shuffle and not self.contiguous_products:
            self.generator.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return sum(
            (len(v) + self.batch_size - 1) // self.batch_size
            for v in self.index_by_category.values()
        )
