"""Per-product view of the final model on T_var: where the source threshold and the ranking fail.

    python analysis/failures.py          # writes results/final/per_product.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from study import external, few_shot, ours, zero_shot   # noqa: E402
from ussn import metrics as M                             # noqa: E402
from ussn.scores import macro_auroc                       # noqa: E402

B = ours("FINAL-B", [f"FINAL-B-s{s}" for s in range(3)], "tvar", "U", shots="tvar_shots")
V = external("VFM", "tvar")
cats = sorted(B[0].data)
au = lambda reps: np.mean([[macro_auroc({c: r.data[c]}) for c in cats] for r in reps], 0)   # noqa: E731
mean = lambda fs: np.mean(fs, 0)                                                              # noqa: E731
f0, r0 = (mean([zero_shot(r, "blind")[i] for r in B]) for i in (0, 1))
few = [few_shot(r, 5, draws=20) for r in B]
f5, r5 = (mean([x[i].mean(0) for x in few]) for i in (0, 1))
off = mean([[r.data[c][0].mean() for c in cats] for r in B])
rows = sorted(zip(cats, au(B), au(V), off, f0, r0, f5, r5), key=lambda x: x[1])
Path("results/final").mkdir(parents=True, exist_ok=True)
with open("results/final/per_product.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("product auroc auroc_anomalyvfm mean_normal_score fpr_n0 recall_n0 fpr_n5 recall_n5".split())
    w.writerows([r[0], *(f"{x:.4f}" for x in r[1:])] for r in rows)
A = np.array([r[1:] for r in rows])
print("better than AnomalyVFM on", int((A[:, 0] > A[:, 1]).sum()), "of", len(cats))
print("corr(offset, FPR n0) %.2f  corr(offset, recall n0) %.2f  corr(AUROC ours, VFM) %.2f" % tuple(
    np.corrcoef(A[:, i], A[:, j])[0, 1] for i, j in ((2, 3), (2, 4), (0, 1))))
print("products with recall < 10 %% at n=0: %d, at n=5: %d" % ((A[:, 4] < .1).sum(), (A[:, 6] < .1).sum()))
