"""Train many heads at once on one frozen backbone.

    python -m ussn.train --run <id> --subset <list.txt> --heads <heads.yaml> --seed 0

Runs are written to $USSN_RUNS/<id>/ (heads.pt, meta.json, train.log). An existing run
directory is never overwritten.
"""
import argparse
import json
import os
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ussn.data import ManifestDataset, load_category, seeded_loader
from ussn.gpu import log_gpu
from ussn.heads import Backbone, Head, HeadSpec, head_loss, save_heads
from ussn.manifests import held_out_normals

RUNS = Path(os.environ.get("USSN_RUNS", "runs"))


def category_folds(categories, k, seed):
    """Category -> fold id; balanced random partition of the source categories."""
    order = np.random.default_rng(10_000 + seed).permutation(sorted(categories))
    return {str(c): i % k for i, c in enumerate(order)}


def specimen_fold(key, k, seed):
    """Fold of one physical specimen (all its views together), regardless of its product."""
    return zlib.crc32(f"{seed}|{key.rsplit('/', 1)[0]}".encode()) % k


def full_items(root, cats, source="variety"):
    """All usable images of the given categories (both official splits, defects with masks)."""
    return [it for c in cats for it in load_category(root, source, c) if not it["label"] or it["mask"]]


def subset_items(root, path):
    keep = set(Path(path).read_text().split())
    cats = sorted({k.split("/", 1)[0] for k in keep})
    items = [it for c in cats for it in load_category(root, "variety", c) if it["key"] in keep]
    assert len(items) == len(keep), (len(items), len(keep))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--subset", default="", help="image list; or use --split")
    ap.add_argument("--split", default="", help="<split.json>:<role>, trains on all its images")
    ap.add_argument("--hold-out", action="store_true", help="leave out manifests.held_out_normals (20 %% of normal specimens)")
    ap.add_argument("--extra-realiad", default="", help="<split.json>:<role> of Real-IAD categories to add")
    ap.add_argument("--extra-n", type=int, default=0, help="images drawn from the extra set (0 = all)")
    ap.add_argument("--backbone", default="dinov3_s")
    ap.add_argument("--policy", default="base")
    ap.add_argument("--heads", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold-by", choices=["product", "specimen"], default="product", help="specimen: control with ordinary cross-validation folds")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (benchmarks)")
    ap.add_argument("--max-hours", type=float, default=6.0)
    a = ap.parse_args()

    out = RUNS / a.run
    out.mkdir(parents=True, exist_ok=False)
    specs = [HeadSpec(**s) for s in yaml.safe_load(Path(a.heads).read_text())]
    if a.only:
        specs = [s for s in specs if s.name in a.only]
    if a.subset:
        items = subset_items(a.data, a.subset)
    else:
        f, role = a.split.split(":")
        items = full_items(a.data, json.loads(Path(f).read_text())[role])
    if a.hold_out:
        held = {it["key"] for it in held_out_normals(items)}
        items = [it for it in items if it["key"] not in held]
    if a.extra_realiad:
        f, role = a.extra_realiad.split(":")
        more = full_items(a.data, json.loads(Path(f).read_text())[role], "realiad")
        if a.extra_n:
            more = [more[i] for i in np.random.default_rng(a.seed).permutation(len(more))[:a.extra_n]]
        items += more
    cats = sorted({it["category"] for it in items})
    fold_of = category_folds(cats, a.folds, a.seed)
    item_fold = torch.tensor([fold_of[it["category"]] if a.fold_by == "product" else specimen_fold(it["key"], a.folds, a.seed)
                              for it in items])
    assert not any(it["label"] and not it["mask"] for it in items), "unmasked anomaly in manifest"
    meta = {"args": vars(a), "folds": fold_of, "n_images": len(items), "n_categories": len(cats),
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "dirty": bool(subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log = open(out / "train.log", "a", buffering=1)

    t_gpu = time.time()
    torch.backends.cudnn.benchmark = True
    bb = Backbone(a.backbone).cuda()
    grids = sorted({s.grid for s in specs})
    heads, opts = [], []
    for s in specs:
        # same init for heads that share architecture, so variants differ by objective only
        torch.manual_seed(a.seed)
        h = Head(s, bb.dim).cuda().train()
        heads.append(h)
        opts.append(torch.optim.AdamW(h.param_groups(), fused=True))
    n_par = {h.spec.name: sum(p.numel() for p in h.parameters()) for h in heads}
    print("params", n_par, file=log)

    loader = seeded_loader(ManifestDataset(items, train=True, policy=a.policy), a.batch, True, a.seed, a.workers)
    total, step, t0 = a.epochs * len(loader), 0, time.time()
    run = {h.spec.name: 0.0 for h in heads}
    try:
        for epoch in range(a.epochs):
            # schedule of the pilots: constant LR, x0.16 in the last quarter
            for opt in opts:
                for g in opt.param_groups:
                    g.setdefault("base", g["lr"])
                    g["lr"] = g["base"] * (0.16 if epoch >= int(a.epochs * 0.8) else 1.0)
            for x, m, y, idx in loader:
                x = x.cuda(non_blocking=True)
                m = m.cuda(non_blocking=True).float().unsqueeze(1)
                y = y.cuda(non_blocking=True).float()
                fold = item_fold[idx].cuda()
                feats = bb(x, grids)
                masks = {g: (F.adaptive_max_pool2d(m, (g, g)) > 0.5).float() for g in {h.spec.map_grid for h in heads}}
                full = {g: {} for g in grids}      # derived inputs shared by full-data heads
                for h, opt in zip(heads, opts):
                    s = h.spec
                    sel = slice(None) if s.fold < 0 else fold != s.fold
                    yy = y[sel]
                    if yy.numel() < 2:
                        continue
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        amap, score = h(feats[s.grid][sel], full[s.grid] if s.fold < 0 else None)
                    loss = head_loss(amap, score, masks[s.map_grid][sel], yy, s)
                    loss.backward()
                    opt.step()
                    run[s.name] += loss.detach()
                step += 1
                if step % 200 == 0:
                    el = time.time() - t0
                    print(f"step {step}/{total} {el:.0f}s eta {el / step * (total - step) / 60:.1f}min "
                          + " ".join(f"{k}={float(v) / 200:.4f}" for k, v in run.items()), file=log)
                    run = {k: 0.0 for k in run}
                    if (time.time() - t_gpu) / 3600 > a.max_hours:
                        raise SystemExit("max-hours reached")
                if a.max_steps and step >= a.max_steps:
                    break
            if a.max_steps and step >= a.max_steps:
                break
        torch.cuda.synchronize()
        meta.update(steps=step, params=n_par, train_seconds=round(time.time() - t0, 1),
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        save_heads(heads, out / "heads.pt", meta)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print("done", meta["train_seconds"], "s, peak", meta["peak_mem_gb"], "GB", file=log)
    finally:
        log_gpu(a.run, "train", time.time() - t_gpu)


if __name__ == "__main__":
    main()
