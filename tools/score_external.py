"""Score a manifest with a released zero-shot detector at its own input size.

    --model anomalyvfm   AnomalyVFM, RADIO backbone, 768 px (github.com/MaticFuc/AnomalyVFM)
    --model anomalyclip  AnomalyCLIP, ViT-L/14@336, 518 px (github.com/zqhang/AnomalyCLIP);
                         weights trained on MVTec AD, or on VisA when MVTec AD is the target

Images are read from the original full-resolution files, not from our 512 px copies.
Output has the same layout as ussn.score, so all methods are compared with the same code.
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
        raw = self.root / it["key"]              # Variety only; other sets are used as distributed
        path = raw if ":" not in it["category"] and raw.exists() else it["image"]
        x = self.tf(Image.open(path).convert("RGB"))
        lab = np.zeros((RES, RES), np.int32)
        if it["mask"]:
            m = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE)
            m = cv2.resize((m > (0 if ":" in it["category"] else 127)).astype(np.uint8), (RES, RES), interpolation=cv2.INTER_NEAREST)
            _, lab = cv2.connectedComponents(m, connectivity=8)
        return x, torch.from_numpy(lab.astype(np.int32)), i


class VFMAcc(PixelAcc):
    """AnomalyVFM post-processing: sigmoid map, 5x5 mean filter, bilinear resize."""

    def add(self, amap, lab, cat):
        p = F.avg_pool2d(torch.sigmoid(amap.float()), 5, 1, 2)
        self.accumulate(F.interpolate(p, size=(RES, RES), mode="bilinear"), lab, cat)


class CLIPAcc(PixelAcc):
    """AnomalyCLIP post-processing: probability map at 518 px, Gaussian filter (sigma 4)."""

    def add(self, prob, lab, cat):
        self.accumulate(F.interpolate(self.blur(prob.float()), size=(RES, RES), mode="bilinear"), lab, cat)


class AnomalyVFMModel:
    acc = VFMAcc

    def __init__(self, repo, manifest, weights=()):
        assert not weights
        sys.path.insert(0, repo)
        from hf_model import AnomalyVFM
        self.net = AnomalyVFM.from_pretrained("MaticFuc/anomalyvfm_radio").cuda().eval()
        self.net.predictor.float()
        self.tf, self.names = self.net.model.get_img_transform(), ["AnomalyVFM/radio"]

    def __call__(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            summ, f = self.net.model(x)
            m, _ = self.net.decoder(f.permute(0, 2, 1).reshape(len(x), -1, self.net.feat_size, self.net.feat_size))
        return [(self.net.predictor(summ.float()).reshape(-1), m, m)]     # logits in full precision


def load_anomalyclip(repo):
    """(library, CLIP on the GPU, function that makes a new prompt learner) from the official code."""
    import types
    import packaging.version
    import pkg_resources
    pkg_resources.packaging = types.SimpleNamespace(version=packaging.version)
    sys.modules.setdefault("thop", types.SimpleNamespace(profile=None))   # imported, never used
    sys.path.insert(0, repo)
    import AnomalyCLIP_lib
    from AnomalyCLIP_lib import model_load
    from prompt_ensemble import AnomalyCLIP_PromptLearner
    par = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9, "learnabel_text_embedding_length": 4}
    cache, orig = str(Path(repo) / "clip_cache"), model_load._download
    model_load._download = lambda url, cache_dir=None: orig(url, cache)
    net, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device="cuda", design_details=par)
    net.eval()

    def learner(state=None):
        out = AnomalyCLIP_PromptLearner(net.to("cpu"), par)
        if state is not None:
            out.load_state_dict(state)
        net.cuda()
        return out.cuda()
    return AnomalyCLIP_lib, net, learner


def text_features(net, learner):
    t = net.encode_text_learn(*learner(cls_id=None)).float()
    t = torch.stack(torch.chunk(t, 2, 0), 1)
    return t / t.norm(dim=-1, keepdim=True)


class AnomalyCLIPModel:
    acc = CLIPAcc

    def __init__(self, repo, manifest, weights=()):
        import types
        self.size = 518
        self.lib, self.net, learner = load_anomalyclip(repo)
        from utils import get_transform
        ck = "9_12_4_multiscale" if manifest.startswith("mvtec") else "9_12_4_multiscale_visa"
        weights = weights or [f"{repo}/checkpoints/{ck}/epoch_15.pth"]
        L = [learner(torch.load(w, map_location="cpu")["prompt_learner"]) for w in weights]
        self.net.visual.DAPM_replace(DPAM_layer=20)
        self.text = [text_features(self.net, x) for x in L]
        self.tf = get_transform(types.SimpleNamespace(image_size=self.size))[0]
        self.names = [f"AnomalyCLIP/{Path(w).parent.name}" for w in weights]

    def __call__(self, x):
        g, patches = self.net.encode_image(x, [24], DPAM_layer=20)
        g = g / g.norm(dim=-1, keepdim=True)
        p = patches[0] / patches[0].norm(dim=-1, keepdim=True)
        out = []
        for text in self.text:
            sim = (g.float() @ text[0].T) / 0.07
            s, _ = self.lib.compute_similarity(p, text[0])
            m = self.lib.get_similarity_map(s[:, 1:], self.size)
            m = ((m[..., 1] + 1 - m[..., 0]) / 2)[:, None]
            out.append((sim[:, 1] - sim[:, 0], torch.logit(m.float().clamp(1e-6, 1 - 1e-6)), m))
        return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--raw", required=True, help="folder with the original <category>/<image> files")
    ap.add_argument("--repo", required=True, help="clone of the method's official repository")
    ap.add_argument("--model", choices=["anomalyvfm", "anomalyclip"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="", help="use the weights meant for this dataset (source scores for MVTec thresholds)")
    ap.add_argument("--weights", nargs="*", default=[], help="own AnomalyCLIP prompt learners, scored in one pass")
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
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][:a.limit]
    t0 = time.time()
    net = {"anomalyvfm": AnomalyVFMModel, "anomalyclip": AnomalyCLIPModel}[a.model](a.repo, a.target or a.manifest, a.weights)
    dl = torch.utils.data.DataLoader(RawDataset(items, a.raw, net.tf), a.batch, num_workers=a.workers, pin_memory=True)
    n = len(items)
    k = len(net.names)
    logit, stats, acc = np.zeros((n, k), np.float32), np.zeros((n, k, len(STATS)), np.float32), [net.acc(len(cats), "cuda") for _ in range(k)]
    try:
        for b, (x, lab, idx) in enumerate(dl):
            x, lab = x.cuda(non_blocking=True), lab.cuda()
            idx = idx.numpy()
            for j, (s, m, pix) in enumerate(net(x)):
                logit[idx, j], stats[idx, j] = s.cpu().numpy(), map_stats(m).cpu().numpy()
                acc[j].add(pix, lab, [cid[items[i]["category"]] for i in idx])
            if b % 100 == 0:
                print(f"{b}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        np.savez(out, logit=logit, stats=stats, feat=np.zeros((n, 1), np.float16), names=np.array(net.names),
                 stat_names=np.array(STATS), key=np.array([i["key"] for i in items]),
                 category=np.array([i["category"] for i in items]), label=np.array([i["label"] for i in items], np.int8),
                 sid=np.array([i["sid"] for i in items]), anomaly_class=np.array([i["anomaly_class"] for i in items]),
                 split=np.array([i["split"] for i in items]), pixel_categories=np.array(cats),
                 pixel=json.dumps({x: y.result().tolist() for x, y in zip(net.names, acc)}))
        print("saved", n, round(time.time() - t0), "s")
    finally:
        log_gpu(f"{a.model}:{out.stem}", "eval", time.time() - t0)


if __name__ == "__main__":
    main()
