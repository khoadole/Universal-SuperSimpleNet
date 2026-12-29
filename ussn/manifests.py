"""Named image lists. Final-test lists refuse to load unless the protocol is unlocked."""
import json
import random
import subprocess
from pathlib import Path

from ussn.data import load_category

SPLITS = Path("splits")
FREEZE_TAG = "protocol-v2-frozen-method"


def _rng(*key):
    return random.Random("|".join(map(str, key)))


def split120():
    return json.loads((SPLITS / "split_120_20_20.json").read_text())


def final_roles():
    return json.loads((SPLITS / "final_v2.json").read_text())


def source_mix(root, cats, n_anom=100, seed=2027):
    """All normal images (both official splits) and up to n_anom masked defects per category."""
    out = []
    for c in cats:
        items = load_category(root, "variety", c)
        out += [i for i in items if not i["label"]]
        bad = [i for i in items if i["label"] and i["mask"]]
        out += _rng(seed, c).sample(bad, min(n_anom, len(bad)))
    return out


def held_out_normals(items, frac=0.2, seed=2027):
    """Normal images of a fixed fraction of the specimens of every category (all views together)."""
    by = {}
    for i in items:
        if not i["label"]:
            by.setdefault(i["category"], {}).setdefault(i["sid"], []).append(i)
    return [i for c, sp in sorted(by.items()) for sid in sorted(_rng(seed, c, "held").sample(sorted(sp), round(frac * len(sp))))
            for i in sp[sid]]


def matched_subset(items, n=16000, seed=2027):
    """n images spread evenly over the categories, whole specimens in random order; normal and defective alike."""
    by = {}
    for i in items:
        by.setdefault(i["category"], {}).setdefault(i["sid"], []).append(i)
    out = []
    for j, (c, sp) in enumerate(sorted(by.items())):
        quota = n // len(by) + (j < n % len(by))
        out += [i for sid in _rng(seed, c, "matched").sample(sorted(sp), len(sp)) for i in sp[sid]][:quota]
    return out


def _unlocked(name):
    """T_var, R_test, VisA and BTAD are scored after the method is frozen (protocol V2)."""
    tag = subprocess.run(["git", "tag", "-l", FREEZE_TAG], capture_output=True, text=True).stdout.strip()
    if not tag:
        raise SystemExit(f"{name} is a final-test list; tag {FREEZE_TAG} does not exist yet")


def _final(name, root):
    roles = final_roles()
    if name == "src92":            # calibration scores of the final source products
        return source_mix(root, roles["source"])
    if name == "src92_held":       # normals of source specimens that FINAL-BH runs leave out
        return held_out_normals(source_mix(root, roles["source"]))
    if name == "src92_normal60":
        return [i for c in roles["source"] for i in _rng(2027, c, 0).sample(
            [i for i in load_category(root, "variety", c) if not i["label"]], 60)]
    if name == "cal20":            # normals of the 20 held-out calibration products
        return [i for c in roles["calibration"] for i in load_category(root, "variety", c) if not i["label"]]
    if name == "cal20_normal60":
        return [i for c in roles["calibration"] for i in _rng(2027, c, 0).sample(
            [i for i in load_category(root, "variety", c) if not i["label"]], 60)]
    if name == "tvar":
        _unlocked(name)
        return [i for c in roles["T_var"] for i in load_category(root, "variety", c, ("test",))]
    if name == "tvar_shots":
        _unlocked(name)
        return [i for c in roles["T_var"] for i in load_category(root, "variety", c, ("train",))]
    if name in ("rtest", "rtest_shots"):
        _unlocked(name)
        return _realiad(root, roles["R_test"], name.endswith("shots"))
    return None


def _realiad(root, cats, shots):
    if shots:                      # official train normals
        return [i for c in cats for i in _rng(2027, c, "shots").sample(load_category(root, "realiad", c, ("train",)), 100)]
    out = []
    for c in cats:                 # 200 normal and 200 anomalous images of the official test list
        items = load_category(root, "realiad", c, ("test",))
        for y in (0, 1):
            g = [i for i in items if i["label"] == y]
            out += _rng(2027, c, y).sample(g, min(200, len(g)))
    return out


def get(name, root="datasets"):
    fin = _final(name, root)
    if fin is not None:
        return fin
    s = split120()
    if name == "dev40":        # official test list of the 40 development categories
        return [i for c in s["val"] + s["test"] for i in load_category(root, "variety", c, ("test",))]
    if name == "dev40_train_normal":  # official train normals: few-shot calibration reference only
        return [i for c in s["val"] + s["test"] for i in load_category(root, "variety", c, ("train",))]
    if name == "src120":
        return source_mix(root, s["train"])
    if name == "src120_normal60":  # threshold calibration of slow external models
        return [i for c in s["train"] for i in _rng(2027, c, 0).sample(
            [i for i in load_category(root, "variety", c) if not i["label"]], 60)]
    if name in ("rdev", "rdev_shots"):   # other imaging set-up, development categories
        return _realiad(root, final_roles()["R_dev"], name.endswith("shots"))
    if name.split("_")[0] in EXTERNAL:   # e.g. visa_test, visa_train (normals for K-shot)
        src, part = name.split("_")
        if src != "mvtec":
            _unlocked(name)
        items = [i for i in EXTERNAL[src](root) if i["split"] == part]
        if part == "train":              # 100 images per category are plenty for K <= 20
            by = {}
            for i in items:
                by.setdefault(i["category"], []).append(i)
            items = [j for c, g in sorted(by.items()) for j in _rng(2027, c).sample(g, min(100, len(g)))]
        return items
    raise KeyError(name)


# --- other imaging set-ups: MVTec AD, VisA, BTAD -------------------------------------------
def _item(source, cat, kind, label, image, mask, split):
    return {"category": f"{source}:{cat}", "anomaly_class": kind, "label": label, "image": str(image),
            "mask": str(mask) if mask else "", "sid": Path(image).stem, "split": split,
            "key": f"{source}:{cat}/{split}/{kind}/{Path(image).name}"}


def mvtec(root):
    out = []
    for cat in sorted(p for p in (Path(root) / "mvtec").iterdir() if p.is_dir()):
        out += [_item("mvtec", cat.name, "good", 0, i, None, "train") for i in sorted((cat / "train/good").glob("*.png"))]
        for kind in sorted((cat / "test").iterdir()):
            for i in sorted(kind.glob("*.png")):
                bad = kind.name != "good"
                m = cat / "ground_truth" / kind.name / f"{i.stem}_mask.png" if bad else None
                out.append(_item("mvtec", cat.name, kind.name, int(bad), i, m, "test"))
    return out


def visa(root):
    import csv
    base, out = Path(root) / "external/VisA", []
    for r in csv.DictReader(open(base / "split_csv/1cls.csv")):
        bad = r["label"] != "normal"
        out.append(_item("visa", r["object"], r["label"], int(bad), base / r["image"],
                         base / r["mask"] if bad else None, r["split"]))
    return out


def btad(root):
    base, out = next((Path(root) / "external/BTAD").glob("BTech*")), []
    for cat in ("01", "02", "03"):
        out += [_item("btad", cat, "ok", 0, i, None, "train") for i in sorted((base / cat / "train/ok").iterdir())]
        for kind in ("ok", "ko"):
            for i in sorted((base / cat / "test" / kind).iterdir()):
                m = next((base / cat / "ground_truth/ko").glob(f"{i.stem}.*")) if kind == "ko" else None
                out.append(_item("btad", cat, kind, int(kind == "ko"), i, m, "test"))
    return out


EXTERNAL = {"mvtec": mvtec, "visa": visa, "btad": btad}


if __name__ == "__main__":      # python -m ussn.manifests <out.txt>: image list of the matched-data comparison
    import sys
    from ussn.train import full_items
    keys = sorted(i["key"] for i in matched_subset(full_items("datasets", final_roles()["source"])))
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text("\n".join(keys) + "\n")
