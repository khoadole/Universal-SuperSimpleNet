"""Real-IAD Variety: NAS raw (983–1397px PNG, 270 GB) -> SSD @512, layout giong Real-IAD 30.

Vi sao khong train truc tiep tu NAS: CIFS qua LAN cho ~49 file/s (8 luong), E13 can
~136 img/s -> GPU cho dia 65% thoi gian. Resize mot lan ve 512 (canh dai) thi 270 GB
-> ~25 GB, decode PNG 512 nhe hon 1400 ~7x, va E13 @256 chi can downsample them luc load.

Layout dau ra (giu nguyen duong dan tuong doi trong json de RealIADMultiDataset dung lai):
    <out>/realiad_variety_512/<category>/OK/S0001/xxx.png
    <out>/realiad_variety_512/<category>/NG/<Defect>/S0001/xxx.png + xxx_mask.png
    <out>/realiad_variety_jsons/<category>.json        (copy nguyen)

Mask resize bang NEAREST de giu 0/255. Anh resize bang INTER_AREA (downsample).
Chay lai an toan: bo qua file da co dung kich thuoc. Ghi log tien do moi 2000 file.

    python datamodules/setup/prepare_variety.py --workers 8
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

SRC = Path(os.environ.get("REALIAD_VARIETY_RAW", "datasets/Real-IAD_Variety"))
SRC_IMG = SRC / "realiadvariety_raw"
SRC_JSON = SRC / "realiadvariety_jsons" / "Real-IAD_Variety_jsons"
DST = Path("datasets/realiad_variety")
DST_IMG = DST / "realiad_variety_512"
DST_JSON = DST / "realiad_variety_jsons"


def _resize_long(img, long_side):
    h, w = img.shape[:2]
    if max(h, w) == long_side:
        return img
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _one(job):
    src, dst, is_mask, long_side = job
    if dst.exists():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        return f"FAIL read {src}"
    if is_mask:
        h, w = img.shape[:2]
        s = long_side / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_NEAREST)
        # giu nhi phan 0/255
        img = ((img > 127) * 255).astype("uint8")
    else:
        img = _resize_long(img, long_side)
    # PNG level 1: nhanh, dung luong chap nhan duoc; mask level 9 vi nen rat tot
    ok = cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 9 if is_mask else 1])
    return "ok" if ok else f"FAIL write {dst}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--categories", nargs="*", default=None, help="subset (mac dinh: tat ca)")
    a = ap.parse_args()

    DST_JSON.mkdir(parents=True, exist_ok=True)
    cats = a.categories or sorted(p.stem for p in SRC_JSON.glob("*.json"))
    jobs = []
    for c in cats:
        jp = SRC_JSON / f"{c}.json"
        meta = json.load(open(jp))
        (DST_JSON / f"{c}.json").write_text(json.dumps(meta))
        for split in ("train", "test"):
            for e in meta.get(split, []):
                jobs.append((SRC_IMG / c / e["image_path"], DST_IMG / c / e["image_path"], False, a.long_side))
                if e.get("mask_path"):
                    jobs.append((SRC_IMG / c / e["mask_path"], DST_IMG / c / e["mask_path"], True, a.long_side))
    print(f"[prepare] {len(cats)} category, {len(jobs):,} file (anh + mask) -> {DST_IMG}", flush=True)

    t0 = time.time()
    done = skip = fail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r == "ok":
                done += 1
            elif r == "skip":
                skip += 1
            else:
                fail += 1
                print(f"[prepare] {r}", flush=True)
            if i % 2000 == 0 or i == len(jobs):
                dt = time.time() - t0
                rate = i / dt
                eta = (len(jobs) - i) / rate / 60 if rate else 0
                print(f"[prepare] {i:>7,}/{len(jobs):,}  ok {done:,} skip {skip:,} fail {fail}  "
                      f"{rate:5.1f} file/s  ETA {eta:5.1f} min", flush=True)
    print(f"[prepare] XONG  {time.time()-t0:.0f}s  ok {done:,} skip {skip:,} fail {fail}", flush=True)
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
