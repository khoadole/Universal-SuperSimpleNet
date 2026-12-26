"""Score a manifest with the released AnomalyVFM (RADIO) model at its native 768 px input.

Images are read from the original full-resolution files, not from our 512 px copies.
Output has the same layout as ussn.score, so both can be compared with the same code.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn import manifests                       # noqa: E402
from ussn.gpu import log_gpu                     # noqa: E402
from ussn.score import RES, PixelAcc, map_stats, STATS  # noqa: E402


class RawDataset(torch.utils.data.Dataset):
    def __init__(self, items, raw_root, tf):
        self.items, self.root, self.tf = items, Path(raw_root), tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        path = it["image"] if ":" in it["category"] else self.root / it["key"]
        x = self.tf(Image.open(path).convert("RGB"))
        lab = np.zeros((RES, RES), np.int32)
        if it["mask"]:
            m = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE)
            m = cv2.resize((m > (0 if ":" in it["category"] else 127)).astype(np.uint8), (RES, RES), interpolation=cv2.INTER_NEAREST)
            _, lab = cv2.connectedComponents(m, connectivity=8)
        return x, torch.from_numpy(lab.astype(np.int32)), i


class Acc(PixelAcc):
    """AnomalyVFM post-processing: sigmoid map, 5x5 mean filter, bilinear resize."""

    def add(self, amap, lab, cat):
        p = F.avg_pool2d(torch.sigmoid(amap.float()), 5, 1, 2)
        self.accumulate(F.interpolate(p, size=(RES, RES), mode="bilinear"), lab, cat)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--raw", required=True, help="folder with the original <category>/<image> files")
    ap.add_argument("--repo", required=True, help="clone of github.com/MaticFuc/AnomalyVFM")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-category", type=int, default=0, help="even subsample per category and label")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), out
    items = manifests.get(a.manifest, a.data)
    if a.per_category:
        keep = []
        for c in sorted({i["category"] for i in items}):
            for y in (0, 1):
                g = [i for i in items if i["category"] == c and i["label"] == y]
                st = max(1.0, len(g) / a.per_category)
                keep += [g[int(k * st)] for k in range(min(len(g), a.per_category))]
        items = keep
    cats = sorted({i["category"] for i in items})
    cid = {c: n for n, c in enumerate(cats)}
    sys.path.insert(0, a.repo)
    from hf_model import AnomalyVFM
    t0 = time.time()
    net = AnomalyVFM.from_pretrained("MaticFuc/anomalyvfm_radio").cuda().eval()
    dl = torch.utils.data.DataLoader(RawDataset(items, a.raw, net.model.get_img_transform()), a.batch,
                                     num_workers=a.workers, pin_memory=True)
    n = len(items)
    logit, stats, acc = np.zeros((n, 1), np.float32), np.zeros((n, 1, len(STATS)), np.float32), Acc(len(cats), "cuda")
    try:
        for b, (x, lab, idx) in enumerate(dl):
            x, lab = x.cuda(non_blocking=True), lab.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                summ, f = net.model(x)
                m, _ = net.decoder(f.permute(0, 2, 1).reshape(len(x), -1, net.feat_size, net.feat_size))
            s = net.predictor.float()(summ.float()).reshape(-1)   # logits in full precision
            idx = idx.numpy()
            logit[idx, 0], stats[idx, 0] = s.cpu().numpy(), map_stats(m).cpu().numpy()
            acc.add(m, lab, [cid[items[i]["category"]] for i in idx])
            if b % 100 == 0:
                print(f"{b}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        name = "AnomalyVFM/radio"
        np.savez(out, logit=logit, stats=stats, feat=np.zeros((n, 1), np.float16), names=np.array([name]),
                 stat_names=np.array(STATS), key=np.array([i["key"] for i in items]),
                 category=np.array([i["category"] for i in items]), label=np.array([i["label"] for i in items], np.int8),
                 sid=np.array([i["sid"] for i in items]), anomaly_class=np.array([i["anomaly_class"] for i in items]),
                 split=np.array([i["split"] for i in items]), pixel_categories=np.array(cats),
                 pixel=json.dumps({name: acc.result().tolist()}))
        print("saved", n, round(time.time() - t0), "s")
    finally:
        log_gpu(f"AnomalyVFM:{out.stem}", "eval", time.time() - t0)


if __name__ == "__main__":
    main()
