"""Score one manifest with any number of trained heads in a single backbone pass.

    python -m ussn.score --manifest dev40 --out <file.npz> --ckpt run1 run2 [--pixel B0_abs ...]

Saves raw image logits, order statistics of every head's anomaly map (logits) and the mean
frozen feature of the image. Pixel metrics are accumulated per category with 4096-bin
histograms over the logit axis at 256x256, following the map post-processing of SSN.
"""
import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import GaussianBlur

from ussn import manifests
from ussn.data import ManifestDataset
from ussn.gpu import log_gpu
from ussn.heads import Backbone, load_heads

RUNS = Path(os.environ.get("USSN_RUNS", "runs"))
STATS = ["max", "top4", "top16", "top64", "q90", "median", "mean", "std"]
BINS, LIM, RES, FPR_LIMIT = 4096, 12.0, 256, 0.3


class ScoreDataset(ManifestDataset):
    """Adds the 256x256 connected-component map that AUPRO needs."""

    def __getitem__(self, i):
        x, m, y, idx = super().__getitem__(i)
        small = cv2.resize(m.numpy().astype(np.uint8), (RES, RES), interpolation=cv2.INTER_NEAREST)
        _, lab = cv2.connectedComponents(small, connectivity=8)
        return x, torch.from_numpy(lab.astype(np.int32)), y, idx


def map_stats(m):
    """Order statistics of a (B, 1, g, g) logit map; top-k counts refer to a 32x32 grid."""
    f = m.flatten(1).float()
    r = max(1, f.shape[1] // 1024)
    v = f.sort(1, descending=True).values
    return torch.stack([v[:, 0], v[:, :4 * r].mean(1), v[:, :16 * r].mean(1), v[:, :64 * r].mean(1),
                        v[:, int(0.1 * f.shape[1])], v[:, f.shape[1] // 2], f.mean(1), f.std(1)], 1)


class PixelAcc:
    """Per-category pixel AUROC, AP and AUPRO@0.3 from histograms."""

    def __init__(self, n_cat, device):
        self.neg = torch.zeros(n_cat, BINS, dtype=torch.float64, device=device)
        self.pos = torch.zeros_like(self.neg)
        self.pro = torch.zeros_like(self.neg)   # sum over regions of area-normalised histograms
        self.n_reg = torch.zeros(n_cat, dtype=torch.float64, device=device)
        self.blur = GaussianBlur(2 * math.ceil(12) + 1, sigma=4)

    def add(self, amap, lab, cat):
        up = self.blur(F.interpolate(amap.float(), size=(512, 512), mode="bilinear"))
        self.accumulate(F.interpolate(torch.sigmoid(up), size=(RES, RES), mode="bilinear"), lab, cat)

    def accumulate(self, prob, lab, cat):
        """prob: (B, 1, RES, RES) anomaly probabilities; lab: component ids, 0 = normal."""
        z = torch.logit(prob.clamp(1e-7, 1 - 1e-7)).clamp(-LIM, LIM)
        q = ((z + LIM) / (2 * LIM) * (BINS - 1)).round().long().flatten(1)
        lab, n = lab.flatten(1).long(), self.neg.numel()
        c = torch.as_tensor(cat, device=q.device)[:, None]
        q = q + c * BINS
        fg = lab > 0
        self.neg += torch.bincount(q[~fg], minlength=n).view_as(self.neg)
        if fg.any():
            self.pos += torch.bincount(q[fg], minlength=n).view_as(self.pos)
            m = int(lab.max()) + 1                       # region id unique within the batch
            rid = lab + torch.arange(len(lab), device=q.device)[:, None] * m
            area = torch.bincount(rid[fg], minlength=len(lab) * m).double()
            self.pro += torch.bincount(q[fg], weights=1 / area[rid[fg]], minlength=n).view_as(self.pro)
            self.n_reg.index_add_(0, c[:, 0], (area.view(len(lab), m) > 0).sum(1).double())

    def result(self):
        out = []
        for n, p, r, k in zip(*(t.cpu().numpy() for t in (self.neg, self.pos, self.pro, self.n_reg))):
            if p.sum() == 0:
                out.append((np.nan,) * 3)
                continue
            fp, tp, pr = (np.cumsum(v[::-1]) for v in (n, p, r))
            fpr, tpr, pro = (np.r_[0, v] for v in (fp / fp[-1], tp / tp[-1], pr / k))
            auroc = np.trapezoid(tpr, fpr)
            prec = tp / np.maximum(tp + fp, 1)
            ap = np.sum(np.diff(tpr) * prec)
            end = np.interp(FPR_LIMIT, fpr, pro)
            s = fpr < FPR_LIMIT
            out.append((auroc, ap, np.trapezoid(np.r_[pro[s], end], np.r_[fpr[s], FPR_LIMIT]) / FPR_LIMIT))
        return np.array(out)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="run ids under $USSN_RUNS")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--pixel", nargs="*", default=[])
    ap.add_argument("--pixel-mean", nargs="*", default=[], help="head prefixes; pixel metrics of the mean map of <prefix>0..K-1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)

    items = manifests.get(a.manifest, a.data)
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][:a.limit]
    cats = sorted({i["category"] for i in items})
    cid = {c: n for n, c in enumerate(cats)}
    t0 = time.time()
    kinds = {json.loads((RUNS / r / "meta.json").read_text())["args"].get("backbone", "dinov3_s") for r in a.ckpt}
    assert len(kinds) == 1, f"one backbone per scoring pass, got {kinds}"
    bb = Backbone(kinds.pop()).cuda()
    heads, names = [], []
    for run in a.ckpt:
        hs, _ = load_heads(RUNS / run / "heads.pt", bb.dim, names=a.names)
        heads += hs
        names += [f"{run}/{h.spec.name}" for h in hs]
    grids = sorted({h.spec.grid for h in heads})
    n = len(items)
    logit = np.zeros((n, len(heads)), np.float32)
    stats = np.zeros((n, len(heads), len(STATS)), np.float32)
    feat = np.zeros((n, bb.dim), np.float16)
    acc = {j: PixelAcc(len(cats), "cuda") for j, h in enumerate(heads) if h.spec.name in a.pixel}
    groups = {f"{run}/{p}*": [j for j, nm in enumerate(names) if re.fullmatch(re.escape(f"{run}/{p}") + r"\d+", nm)]
              for run in a.ckpt for p in a.pixel_mean}
    groups = {k: (v, PixelAcc(len(cats), "cuda")) for k, v in groups.items() if v}
    in_group = {j for v, _ in groups.values() for j in v}
    dl = torch.utils.data.DataLoader(ScoreDataset(items, train=False), a.batch, num_workers=a.workers,
                                     pin_memory=True, prefetch_factor=4)
    try:
        for b, (x, lab, y, idx) in enumerate(dl):
            x, lab, idx = x.cuda(non_blocking=True), lab.cuda(non_blocking=True), idx.numpy()
            f = bb(x, grids)
            feat[idx] = f[grids[0]].mean((2, 3)).half().cpu().numpy()
            cat = [cid[items[i]["category"]] for i in idx]
            cache = {g: {} for g in grids}
            maps = {}
            for j, h in enumerate(heads):
                with torch.autocast("cuda", dtype=torch.float16):
                    m, s = h(f[h.spec.grid], cache[h.spec.grid])
                logit[idx, j] = s.float().cpu().numpy()
                stats[idx, j] = map_stats(m).cpu().numpy()
                if j in acc:
                    acc[j].add(m, lab, cat)
                if j in in_group:
                    maps[j] = m.float()
            for js, ac in groups.values():
                ac.add(torch.stack([maps[j] for j in js]).mean(0), lab, cat)
            if b % 200 == 0:
                print(f"{b}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        pixel = {names[j]: v.result().tolist() for j, v in acc.items()}
        pixel.update({k: v.result().tolist() for k, (_, v) in groups.items()})
        np.savez(out, logit=logit, stats=stats, feat=feat, names=np.array(names), stat_names=np.array(STATS),
                 key=np.array([i["key"] for i in items]), category=np.array([i["category"] for i in items]),
                 label=np.array([i["label"] for i in items], np.int8), sid=np.array([i["sid"] for i in items]),
                 anomaly_class=np.array([i["anomaly_class"] for i in items]),
                 split=np.array([i["split"] for i in items]), pixel_categories=np.array(cats),
                 pixel=json.dumps(pixel))
        print("saved", out, n, "images", len(heads), "heads", round(time.time() - t0), "s")
    finally:
        log_gpu(f"score:{out.stem}", "eval", time.time() - t0)


if __name__ == "__main__":
    main()
