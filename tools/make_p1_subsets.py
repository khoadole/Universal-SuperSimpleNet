"""Image lists for pilot P-1 (category ladder at a fixed image budget).

Protocol: docs/research/SSN_DINOv3_PROTOCOL_REVIEW_2026-11-13.md, sections 3.2 and 6, with the
fixed-budget design: every arm sees the same number of training images, so the arms
differ in the number of source categories only.

For replicate r, the 120 training categories of split_120_20_20.json are shuffled with
seed r; the n-category arm takes the first n (arms are nested). Inside a category,
specimens (category, S-id, grouped across class folders) are shuffled once with a seed
that depends on the category only, and whole specimens are taken until the
per-category quota budget // n is reached, so draws are nested too. Anomalous images
without a mask are excluded.

    python tools/make_p1_subsets.py --out results/paper_pilot/p1/subsets

Writes rep{r}_n{n}.txt (one "category/relative_image_path" per line) and union.txt.
"""
import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ARMS = (15, 60, 120)


def specimens(json_path):
    """{S-id: [(rel_image, rel_mask_or_None), ...]} over train+test, unmasked NG dropped."""
    meta = json.load(open(json_path))
    normal = meta.get("meta", {}).get("normal_class", "OK")
    out = defaultdict(list)
    for split in ("train", "test"):
        for e in meta.get(split, []):
            is_normal = e["anomaly_class"] == normal
            if not is_normal and not e.get("mask_path"):
                continue
            sid = re.search(r"/(S\d+)/", "/" + e["image_path"]).group(1)
            out[sid].append((e["image_path"], e.get("mask_path")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/realiad_variety")
    ap.add_argument("--split", default="splits/split_120_20_20.json")
    ap.add_argument("--budget", type=int, default=16000)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cats = sorted(json.load(open(a.split))["train"])
    assert len(cats) == 120, len(cats)

    ordered, masks = {}, {}  # fixed specimen order; image -> mask per category
    for c in cats:
        sp = specimens(Path(a.root) / "realiad_variety_jsons" / f"{c}.json")
        ids = sorted(sp)
        seed = int(hashlib.md5(c.encode()).hexdigest()[:8], 16)
        random.Random(seed).shuffle(ids)
        ordered[c] = [(sid, img, msk) for sid in ids for img, msk in sp[sid]]
        masks[c] = {img: msk for _, img, msk in ordered[c]}

    union, summary = {}, []
    for r in range(a.replicates):
        perm = cats[:]
        random.Random(r).shuffle(perm)
        for n in ARMS:
            quota = a.budget // n
            lines = []
            for c in perm[:n]:
                taken, last_sid = 0, None
                for sid, img, msk in ordered[c]:
                    if taken >= quota and sid != last_sid:
                        break  # stop only at a specimen boundary
                    lines.append(f"{c}/{img}")
                    taken, last_sid = taken + 1, sid
            # whole specimens overshoot the quota by up to 4 views per category;
            # drop a seeded random excess so every arm has exactly `budget` images
            # (equal optimisation steps). Only training composition is affected.
            assert len(lines) >= a.budget, (r, n, len(lines))
            lines = sorted(random.Random(1000 + 10 * r + n).sample(lines, a.budget))
            (out / f"rep{r}_n{n}.txt").write_text("\n".join(lines) + "\n")
            for ln in lines:
                c, img = ln.split("/", 1)
                union[ln] = masks[c].get(img) and f"{c}/{masks[c][img]}"
            summary.append((r, n, len(lines)))
    files = sorted(union) + sorted(m for m in union.values() if m)
    (out / "union.txt").write_text("\n".join(files) + "\n")
    for r, n, k in summary:
        print(f"rep{r} n={n:<3} images={k}")
    print(f"union: {len(union)} images, {len(files) - len(union)} masks")


if __name__ == "__main__":
    main()
