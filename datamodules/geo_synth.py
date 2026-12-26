"""P3 — synthetic GEOMETRIC anomalies on NORMAL images (audit 2026-08-28 §13 P3).

Why: the measured failure class is geometric/structural (LOCO logical 0.49, Variety
MissingPart 0.30, Warpage 0.70) while real Real-IAD masks over-represent surface defects.
Three ops, applied to a normal image in __getitem__ (NOT batch duplication, no Perlin):

  erase   "missing part": a region inside the object is replaced by the colour of its
          surrounding ring (+ small noise, feathered edge)   -> MissingPart / logical
  paste   "displaced part": a patch is cut and pasted at another location inside the
          object (source stays)                              -> wrong arrangement
  warp    "local deformation": elastic/affine warp of a region -> Warpage/Deformation

Mask = affected region (1 = anomalous). Object region is estimated from the image
itself (pixels that differ from the border background colour) so the op lands on the
product, not on the background. Deterministic per (seed, index) so epochs differ but
runs are reproducible.
"""
import cv2
import numpy as np

OPS = ("erase", "paste", "warp")


def _object_mask(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    b = max(4, h // 32)
    ring = np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3),
                           img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(-1)
    m = (diff > 40).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    if m.sum() < 0.05 * h * w:          # texture-like image: whole frame is "object"
        m[:] = 1
    return m


def _rand_region(rng, obj: np.ndarray, frac_lo=0.02, frac_hi=0.10):
    """Random rotated ellipse/rect fully inside the object. Returns uint8 mask or None."""
    h, w = obj.shape
    ys, xs = np.nonzero(obj)
    if len(ys) == 0:
        return None
    for _ in range(10):
        i = rng.integers(len(ys)); cy, cx = ys[i], xs[i]
        area = rng.uniform(frac_lo, frac_hi) * obj.sum()
        ar = rng.uniform(0.4, 2.5)
        a = int(np.sqrt(area * ar) / 2); b = int(np.sqrt(area / ar) / 2)
        a, b = max(a, 6), max(b, 6)
        m = np.zeros((h, w), np.uint8)
        if rng.random() < 0.5:
            cv2.ellipse(m, (int(cx), int(cy)), (a, b), float(rng.uniform(0, 180)), 0, 360, 1, -1)
        else:
            box = cv2.boxPoints(((float(cx), float(cy)), (2 * a, 2 * b), float(rng.uniform(0, 180))))
            cv2.fillPoly(m, [box.astype(np.int32)], 1)
        m &= obj
        if m.sum() > 0.6 * np.pi * a * b:
            return m
    return None


def _feather(m: np.ndarray, k: int = 9) -> np.ndarray:
    return cv2.GaussianBlur(m.astype(np.float32), (k, k), 0)


def op_erase(rng, img, obj):
    m = _rand_region(rng, obj, 0.02, 0.10)
    if m is None:
        return None
    ring = cv2.dilate(m, np.ones((25, 25), np.uint8)) - m
    ring &= obj
    src = img[ring.astype(bool)] if ring.sum() > 50 else img[obj.astype(bool)]
    ring_col = np.median(src, axis=0)
    h, w = obj.shape; b = max(4, h // 32)
    bg_col = np.median(np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3)]), axis=0)
    u = rng.random()
    if u < 0.4:       fill = bg_col                       # hole: background shows through
    elif u < 0.7:     fill = ring_col * rng.uniform(0.35, 0.7)   # recess / shadow of a missing piece
    else:             fill = ring_col                      # flush removal (subtle)
    noise = rng.normal(0, 4, img.shape).astype(np.float32)
    filled = np.clip(fill[None, None, :] + noise, 0, 255)
    # optional inpaint-like smoothing for more natural "nothing here"
    if rng.random() < 0.5:
        filled = cv2.GaussianBlur(filled, (0, 0), 3)
    a = _feather(m)[..., None]
    out = (img.astype(np.float32) * (1 - a) + filled * a).astype(np.uint8)
    return out, m


def op_paste(rng, img, obj):
    m = _rand_region(rng, obj, 0.01, 0.06)
    if m is None:
        return None
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = img[y0:y1, x0:x1].copy(); pm = m[y0:y1, x0:x1].copy()
    ph, pw = patch.shape[:2]
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4)); patch = np.rot90(patch, k); pm = np.rot90(pm, k); ph, pw = patch.shape[:2]
    h, w = obj.shape
    oys, oxs = np.nonzero(obj)
    for _ in range(10):
        i = rng.integers(len(oys)); ty, tx = oys[i] - ph // 2, oxs[i] - pw // 2
        if ty < 0 or tx < 0 or ty + ph > h or tx + pw > w:
            continue
        if abs(ty - y0) < ph and abs(tx - x0) < pw:     # too close to source
            continue
        out = img.copy(); dst = np.zeros((h, w), np.uint8)
        dst[ty:ty + ph, tx:tx + pw] = pm
        a = _feather(dst)[..., None]
        canvas = out.astype(np.float32); canvas[ty:ty + ph, tx:tx + pw] = np.where(pm[..., None] > 0, patch, canvas[ty:ty + ph, tx:tx + pw])
        out = (out.astype(np.float32) * (1 - a) + canvas * a).astype(np.uint8)
        return out, dst
    return None


def op_warp(rng, img, obj):
    m = _rand_region(rng, obj, 0.03, 0.12)
    if m is None:
        return None
    h, w = obj.shape
    ys, xs = np.nonzero(m); cy, cx = ys.mean(), xs.mean()
    sig = max(8.0, np.sqrt(m.sum()) / 2)
    amp = rng.uniform(0.15, 0.4) * sig
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2))
    ang = rng.uniform(0, 2 * np.pi)
    mode = rng.random()
    if mode < 0.5:       # bulge / dent (radial)
        s = rng.choice([-1, 1]) * amp
        dx = s * g * (xx - cx) / sig; dy = s * g * (yy - cy) / sig
    else:                # shear / bend (directional)
        dx = amp * g * np.cos(ang); dy = amp * g * np.sin(ang)
    out = cv2.remap(img, (xx - dx).astype(np.float32), (yy - dy).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    disp = np.sqrt(dx ** 2 + dy ** 2)
    mm = ((disp > 1.5) & (obj > 0)).astype(np.uint8)
    if mm.sum() < 50:
        return None
    return out, mm


def apply_geo_synth(img: np.ndarray, rng: np.random.Generator, ops=OPS):
    """img uint8 HxWx3 (normal). Returns (img, mask float32 0/1, op_name) or None."""
    obj = _object_mask(img)
    order = list(ops); rng.shuffle(order)
    for op in order:
        r = {"erase": op_erase, "paste": op_paste, "warp": op_warp}[op](rng, img, obj)
        if r is not None:
            out, m = r
            return out, m.astype(np.float32), op
    return None
