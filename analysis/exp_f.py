"""EXP-F: main effects of domain randomisation and of the raw+selfref input (three replicates)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn import metrics as M  # noqa: E402
from ussn.scores import SR, Scores, compare, macro_auroc, table  # noqa: E402

s = Scores(Path(os.environ["USSN_RUNS"]) / "scores/EXP-F_dev40.npz")
R = {}
for p in ("base", "random"):
    for h, lab in (("abs", "raw abs"), ("cal", "raw cal"), ("rs_abs", "rs abs"), ("rs_cal", "rs cal"),
                   ("C", "raw blind"), ("R", "rs blind")):
        hs = [h] if len(h) > 1 else [f"{h}{i}" for i in range(4)]
        R[f"{p} {lab}"] = [s.data(s.logit[:, [s.head(f"EXP-F-{p}-s{r}", n) for n in hs]].mean(1)) for r in range(3)]
print(table(R)[0])
rnd = lambda x: x.replace("base", "random")  # noqa: E731
sel = lambda x: x.replace("raw", "rs")       # noqa: E731
for name, f, cells in (("randomisation", rnd, ["base raw cal", "base raw blind", "base rs cal", "base rs blind"]),
                       ("raw+selfref", sel, ["base raw cal", "base raw blind", "random raw cal", "random raw blind"])):
    a = sum((R[f(c)] for c in cells), [])
    b = sum((R[c] for c in cells), [])
    print(compare(a, b, f"main effect: {name}"))
px = json.loads(str(np.load(Path(os.environ["USSN_RUNS"]) / "scores/EXP-F_dev40.npz")["pixel"]))
for p in ("base", "random"):
    for h in ("cal", "rs_cal", "C*", "R*"):
        print(p, h, "pixel AUROC/AP/AUPRO", np.mean([np.nanmean(np.array(px[f"EXP-F-{p}-s{r}/{h}"]), 0) for r in range(3)], 0).round(4))
