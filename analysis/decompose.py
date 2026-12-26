"""How much of the shared-threshold gap is a per-category offset, a scale, or tail shape?

Oracle corrections use test normals, so this is diagnosis, not a method.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn import metrics as M  # noqa: E402


def corrections(d):
    allm = np.mean([v[0].mean() for v in d.values()])
    alls = np.mean([v[0].std() for v in d.values()])
    off = {c: tuple(x - v[0].mean() + allm for x in v) for c, v in d.items()}
    full = {c: tuple((x - v[0].mean()) / v[0].std() * alls + allm for x in v) for c, v in d.items()}
    return {"raw": d, "offset removed": off, "offset+scale removed": full}


def report(d, name):
    base, top = M.matched_recall(d, .05), M.per_category_recall(d, .05)
    r = {k: M.matched_recall(v, .05) for k, v in corrections(d).items()}
    print(f"{name:18s} raw {r['raw']:.3f}  -offset {r['offset removed']:.3f}  -offset-scale "
          f"{r['offset+scale removed']:.3f}  per-category {top:.3f}  | share of gap closed by offset "
          f"{(r['offset removed'] - base) / (top - base):.0%}, +scale {(r['offset+scale removed'] - base) / (top - base):.0%}")


if __name__ == "__main__":
    P = Path("results/paper_pilot")
    runs = {"E7 148k": "p0/scores_variety_e7", "CAL2 148k s42": "p0/scores_variety_cal2_s42", "CAL2 148k s7": "p0/scores_variety_cal2_s7",
            **{f"abs 16k r{r}": f"p1/scores_p1_r{r}_n120" for r in range(3)}, **{f"cal2 16k r{r}": f"p1/scores_p2_r{r}_cal2" for r in range(3)}}
    for n, f in runs.items():
        df = pd.read_csv(P / f"{f}.csv.gz")
        p = df.score.clip(1e-4, 1 - 1e-4)
        d = M.by_category(df.category, df.label, np.log(p / (1 - p)))
        report(d, n)
