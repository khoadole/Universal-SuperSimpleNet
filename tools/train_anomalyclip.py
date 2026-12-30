"""Train AnomalyCLIP's prompts on the source products, as a competitor with the same training images.

Model, losses, optimiser, batch size and image size are those of the official train.py. CLIP's image encoder is
frozen and the official recipe has no augmentation, so its output is computed once and stored.

    python tools/train_anomalyclip.py --repo <clone> --raw <Variety images> --cache <dir> --list <keys.txt> --seeds 0 1 2
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from score_external import load_anomalyclip, text_features   # noqa: E402
from ussn.gpu import log_gpu                                   # noqa: E402
from ussn.train import subset_items                            # noqa: E402

RUNS, SIZE, TOKENS, DIM = Path(os.environ.get("USSN_RUNS", "runs")), 518, 37 * 37 + 1, 768


class Images(torch.utils.data.Dataset):
    def __init__(self, items, raw, tf, tf_mask):
        self.items, self.raw, self.tf, self.tf_mask = items, Path(raw), tf, tf_mask

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        m = np.zeros((SIZE, SIZE), bool)
        if it["label"]:
            m = np.array(Image.open(it["mask"]).convert("L")) > 127
            m = self.tf_mask(Image.fromarray(m.astype(np.uint8) * 255))[0].numpy() > 0.5
        return self.tf(Image.open(self.raw / it["key"]).convert("RGB")), np.packbits(m), i


class Cached:
    """All patch features in memory as int8, half in RAM and half on the GPU. Only their direction is used, so every
    token has its own scale; the cosine to the float16 original is above 0.999."""

    def __init__(self, cache, label, chunk=100):
        n, self.path = len(label), cache / "patch.f16"
        self.g, self.m, self.y = torch.from_numpy(np.load(cache / "global.npy")), np.load(cache / "mask.npy"), torch.from_numpy(label)
        self.cut = n // 2
        self.ram = torch.empty((self.cut, TOKENS, DIM), dtype=torch.int8)
        for a in range(0, self.cut, chunk):
            b = min(a + chunk, self.cut)
            self.ram[a:b] = self.read(a, b)

    def to_gpu(self, chunk=100):
        n = len(self.y)
        self.gpu = torch.empty((n - self.cut, TOKENS, DIM), dtype=torch.int8, device="cuda")
        for a in range(self.cut, n, chunk):
            b = min(a + chunk, n)
            self.gpu[a - self.cut:b - self.cut] = self.read(a, b).cuda()

    def read(self, a, b):
        x = torch.from_numpy(np.fromfile(self.path, np.float16, (b - a) * TOKENS * DIM, offset=2 * TOKENS * DIM * a)).float()
        x = x.view(b - a, TOKENS, DIM)
        return (x / x.abs().amax(-1, keepdim=True) * 127).round().to(torch.int8)

    def batch(self, idx):
        r = idx < self.cut
        p = torch.empty((len(idx), TOKENS, DIM), device="cuda")
        p[r.cuda()] = self.ram[idx[r]].cuda().float()
        p[~r.cuda()] = self.gpu[(idx[~r] - self.cut).cuda()].float()
        m = np.unpackbits(self.m[idx.numpy()], axis=1, count=SIZE * SIZE).reshape(-1, SIZE, SIZE)
        return self.g[idx].cuda().float(), p, torch.from_numpy(m).cuda().float(), self.y[idx].cuda().long()


@torch.no_grad()
def encode(net, items, raw, tf, tf_mask, cache):
    cache.mkdir(parents=True, exist_ok=True)
    n = len(items)
    g, m = np.zeros((n, DIM), np.float16), np.zeros((n, (SIZE * SIZE + 7) // 8), np.uint8)
    p = np.memmap(cache / "patch.f16", np.float16, "w+", shape=(n, TOKENS, DIM))
    t = time.time()
    dl = torch.utils.data.DataLoader(Images(items, raw, tf, tf_mask), 16, num_workers=16)
    for b, (x, mask, i) in enumerate(dl):
        a, q = net.encode_image(x.cuda(), [24], DPAM_layer=20)
        i = i.numpy()
        g[i], p[i], m[i] = a.half().cpu().numpy(), q[0].half().cpu().numpy(), mask.numpy()
        if b % 50 == 0:
            print(f"encode {b}/{len(dl)} {time.time() - t:.0f}s", flush=True)
    p.flush()
    np.save(cache / "mask.npy", m)
    np.save(cache / "global.npy", g)          # written last: marks a complete cache


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "raw", "cache", "list"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=2.0, help="training of all seeds together")
    ap.add_argument("--prefix", default="CLIPT")
    a = ap.parse_args()
    items, cache = subset_items("datasets", a.list), Path(a.cache)
    label = np.array([i["label"] for i in items])
    data = Cached(cache, label) if (cache / "global.npy").exists() else None       # slow disk: before the GPU is used
    t0 = time.time()
    lib, net, new_learner = load_anomalyclip(a.repo)
    from loss import BinaryDiceLoss, FocalLoss
    from utils import get_transform
    try:
        learners = {}
        for s in a.seeds:                     # created before DAPM_replace, as in the official code
            torch.manual_seed(s)
            learners[s] = new_learner()
        net.visual.DAPM_replace(DPAM_layer=20)
        if not (cache / "global.npy").exists():
            encode(net, items, a.raw, *get_transform(types.SimpleNamespace(image_size=SIZE)), cache)
        data = data or Cached(cache, label)
        net.visual.transformer = None          # the image encoder is no longer needed
        torch.cuda.empty_cache()
        data.to_gpu()
    finally:
        log_gpu(f"{a.prefix}-encode", "train", time.time() - t0)
    focal, dice = FocalLoss(), BinaryDiceLoss()
    outs = {s: RUNS / f"{a.prefix}-s{s}" for s in learners}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=False)
    log, t0 = open(outs[a.seeds[0]] / "train.log", "a", buffering=1), time.time()
    opts = {s: torch.optim.Adam(list(x.parameters()), lr=1e-3, betas=(0.5, 0.999)) for s, x in learners.items()}
    # the seeds differ in their initial prompts and see the same batches
    gen, spe = torch.Generator().manual_seed(a.seeds[0]), -(-len(items) // 8)
    step, tot = 0, np.zeros((len(learners), 2))
    try:
        for e in range(a.epochs):
            for idx in torch.randperm(len(items), generator=gen).split(8):
                g, p, gt, y = data.batch(idx)
                g, p = g / g.norm(dim=-1, keepdim=True), p / p.norm(dim=-1, keepdim=True)
                for k, (s, learner) in enumerate(learners.items()):
                    t = text_features(net, learner.train())[0]
                    li = F.cross_entropy(g @ t.T / 0.07, y)
                    m = lib.get_similarity_map(lib.compute_similarity(p, t)[0][:, 1:], SIZE).permute(0, 3, 1, 2)
                    lm = 4 * (focal(m, gt) + dice(m[:, 1], gt) + dice(m[:, 0], 1 - gt))
                    opts[s].zero_grad()
                    (li + lm).backward()
                    opts[s].step()
                    tot[k] += float(li), float(lm)
                step += 1
                if step % 100 == 0 or step == a.max_steps:
                    print(f"step {step}/{a.epochs * spe} {time.time() - t0:.0f}s image, map loss per seed {(tot / 100).round(4).tolist()}", file=log)
                    tot[:] = 0
                if a.max_steps and step >= a.max_steps:
                    return
                if time.time() - t0 > 3600 * a.max_hours:
                    raise SystemExit("max-hours reached")
            for s, learner in learners.items():
                torch.save({"prompt_learner": learner.state_dict(), "epoch": e + 1, "args": vars(a)}, outs[s] / f"epoch_{e + 1}.pth")
        print("done", round(time.time() - t0), "s", file=log)
    finally:
        log_gpu(f"{a.prefix}-s{'+'.join(map(str, a.seeds))}", "train", time.time() - t0)


if __name__ == "__main__":
    main()
