"""Image manifests and the dataset used by the joint trainer and the scorer.

A manifest is a list of dicts: category, anomaly_class, label, image, mask, sid
(specimen id, unique within a category) and split (official json split).
"""
import json
import os
import re
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

cv2.setNumThreads(0)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

SOURCES = {
    "variety": ("realiad_variety/realiad_variety_512", "realiad_variety/realiad_variety_jsons"),
    "realiad": ("realiad/realiad_1024", "realiad/realiad_jsons"),
}


def load_category(root, source, category, splits=("train", "test")):
    images, jsons = SOURCES[source]
    meta = json.loads((Path(root) / jsons / f"{category}.json").read_text())
    normal = meta.get("meta", {}).get("normal_class", "OK")
    out = []
    for split in splits:
        for e in meta.get(split, []):
            base = Path(root) / images / category
            out.append({
                "category": category,
                "anomaly_class": e["anomaly_class"],
                "label": int(e["anomaly_class"] != normal),
                "image": str(base / e["image_path"]),
                "mask": str(base / e["mask_path"]) if e.get("mask_path") else "",
                "sid": re.search(r"/(S\d+)/", "/" + e["image_path"]).group(1),
                "split": split,
                "key": f"{category}/{e['image_path']}",
            })
    return out


def transforms(train, size=512):
    aug = []
    if train:  # same augmentation as the P-1 / P-2 pilots
        aug = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.75),
               A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.3)]
    return A.Compose([A.Resize(size, size), *aug, A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


class Pack:
    """Read-only view of blobs written by ussn.pack; falls back to plain files."""

    def __init__(self, stems, data_root):
        self.root, self.index, self.fd = str(Path(data_root)) + "/", {}, {}
        for n, stem in enumerate(stems):
            self.fd[n] = os.open(f"{stem}.bin", os.O_RDONLY)
            for k, (o, ln) in json.loads(Path(f"{stem}.json").read_text()).items():
                self.index.setdefault(k, (n, o, ln))

    def read(self, path):
        hit = self.index.get(path[len(self.root):]) if path.startswith(self.root) else None
        if hit is None:
            return np.fromfile(path, np.uint8)
        n, o, ln = hit
        return np.frombuffer(os.pread(self.fd[n], ln, o), np.uint8)


def open_pack(data_root="datasets"):
    """Packs named in $USSN_PACKS (colon separated stems, first match wins)."""
    return Pack([s for s in os.environ.get("USSN_PACKS", "").split(":") if s], data_root)


class ManifestDataset(Dataset):
    def __init__(self, items, train, size=512, extra_aug=None, data_root="datasets"):
        self.items, self.tf = items, transforms(train, size)
        self.extra_aug = extra_aug
        self.pack = open_pack(data_root)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.imdecode(self.pack.read(it["image"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(it["image"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.float32)
        if it["label"] and it["mask"]:
            m = cv2.imdecode(self.pack.read(it["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(it["mask"])
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (m > 127).astype(np.float32)
        if self.extra_aug is not None:
            img = self.extra_aug(img)
        out = self.tf(image=img, mask=mask)
        return out["image"], out["mask"], it["label"], i


def seeded_loader(ds, batch, shuffle, seed, workers=12, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
        generator=g, drop_last=drop_last, persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None)
