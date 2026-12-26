"""Named image lists. Final-test lists refuse to load unless the protocol is unlocked."""
import json
import random
from pathlib import Path

from ussn.data import load_category

SPLITS = Path("splits")


def _rng(*key):
    return random.Random("|".join(map(str, key)))


def split120():
    return json.loads((SPLITS / "split_120_20_20.json").read_text())


def source_mix(root, cats, n_anom=250, seed=2027):
    """All normal images (both official splits) and up to n_anom masked defects per category."""
    out = []
    for c in cats:
        items = load_category(root, "variety", c)
        out += [i for i in items if not i["label"]]
        bad = [i for i in items if i["label"] and i["mask"]]
        out += _rng(seed, c).sample(bad, min(n_anom, len(bad)))
    return out


def get(name, root="datasets"):
    s = split120()
    if name == "dev40":        # official test list of the 40 development categories
        return [i for c in s["val"] + s["test"] for i in load_category(root, "variety", c, ("test",))]
    if name == "dev40_train_normal":  # official train normals: few-shot calibration reference only
        return [i for c in s["val"] + s["test"] for i in load_category(root, "variety", c, ("train",))]
    if name == "src120":
        return source_mix(root, s["train"])
    if name == "src120_small":  # for slow external models: 60 normals and 60 defects per category
        out = []
        for c in s["train"]:
            items = load_category(root, "variety", c)
            for y in (0, 1):
                g = [i for i in items if i["label"] == y and (not y or i["mask"])]
                out += _rng(2027, c, y).sample(g, 60)
        return out
    if name == "rdev":           # other imaging set-up, development categories, official test list
        cats = json.loads((SPLITS / "final_v2.json").read_text())["R_dev"]
        out = []
        for c in cats:
            items = load_category(root, "realiad", c, ("test",))
            for y in (0, 1):
                g = [i for i in items if i["label"] == y]
                out += _rng(2027, c, y).sample(g, min(200, len(g)))
        return out
    raise KeyError(name)
