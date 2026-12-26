"""Pack many small image files into one blob, so training reads one file by offset.

Per-file opens over network storage limit loading to ~60 images/s; reads at an offset of a
single open file do not. Files are stored byte for byte unless --long-side is given.

    python -m ussn.pack --source variety --out datasets_pack/variety
"""
import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from ussn.data import SOURCES, load_category


def read(path, is_mask, long_side):
    raw = Path(path).read_bytes()
    if not long_side:
        return raw
    import numpy as np
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE if is_mask else cv2.IMREAD_COLOR)
    s = long_side / max(img.shape[:2])
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    img = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA)
    if is_mask:
        img = ((img > 127) * 255).astype("uint8")
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9 if is_mask else 1])[1].tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--source", choices=list(SOURCES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", default="", help="pack only the images listed in this file")
    ap.add_argument("--roles", default="", help="<split.json>:<role>, pack only these categories")
    a = ap.parse_args()
    cats = sorted(p.stem for p in (Path(a.data) / SOURCES[a.source][1]).glob("*.json"))
    if a.roles:
        f, role = a.roles.split(":")
        cats = json.loads(Path(f).read_text())[role]
    keep = set(Path(a.subset).read_text().split()) if a.subset else None
    jobs = []
    for c in cats:
        for it in load_category(a.data, a.source, c):
            if keep is not None and it["key"] not in keep:
                continue
            jobs.append((it["image"], False))
            if it["mask"]:
                jobs.append((it["mask"], True))
    if a.limit:
        jobs = jobs[:a.limit]
    root = str(Path(a.data)) + "/"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    index, pos, t0 = {}, 0, time.time()
    with open(f"{out}.bin", "xb", buffering=1 << 24) as fh, ThreadPoolExecutor(a.threads) as ex:
        pending, it = deque(), iter(jobs)
        done = 0
        while True:
            while len(pending) < a.threads * 8:
                j = next(it, None)
                if j is None:
                    break
                pending.append((j[0], ex.submit(read, j[0], j[1], a.long_side)))
            if not pending:
                break
            path, fut = pending.popleft()
            b = fut.result()
            fh.write(b)
            index[path[len(root):]] = (pos, len(b))
            pos += len(b)
            done += 1
            if done % 10000 == 0:
                r = done / (time.time() - t0)
                print(f"{done}/{len(jobs)} {pos / 1e9:.1f} GB {r:.0f} files/s eta {(len(jobs) - done) / r / 60:.0f} min", flush=True)
    Path(f"{out}.json").write_text(json.dumps(index))
    print("done", len(index), "files", round(pos / 1e9, 2), "GB", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
