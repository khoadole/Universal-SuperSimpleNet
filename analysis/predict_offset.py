"""Can the product-level offset of an unseen product be predicted from its appearance?

Each source category gives one training point: its mean normal logit from the head that never
saw it. Predictors use only frozen image descriptors. Cross-validated over category folds."""
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from stage2 import Bank  # noqa: E402
from ussn import metrics as M  # noqa: E402
from ussn.scores import SR, Scores  # noqa: E402

RUNS = Path(os.environ["USSN_RUNS"])
tag, run = sys.argv[1:3]
src, dev = Scores(RUNS / f"scores/{tag}_src120.npz"), Scores(RUNS / f"scores/{tag}_dev40.npz")
b = Bank(src, dev, run)


def cat_mean(x, sc, mask):
    return np.stack([x[(sc.category == c) & mask].mean(0) for c in sc.cats])


off = cat_mean(b.oof[:, :1], src, src.label == 0)[:, 0]
F = cat_mean(src.feat, src, src.label == 0)
evid = cat_mean(b.oof[:, 1:], src, src.label == 0)
fold = np.array([b.fold[src.category == c][0] for c in src.cats])
print("OOF offset over 120 categories: mean %.2f sd %.2f min %.2f max %.2f" % (off.mean(), off.std(), off.min(), off.max()))
Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
sim = Fn @ Fn.T
sim[fold[:, None] == fold[None]] = -1           # similarity to categories the head did see
near = np.sort(sim, 1)[:, ::-1]
from scipy.stats import spearmanr
for k in (1, 5, 20):
    print(f"spearman(offset, similarity to {k} nearest seen categories) = {spearmanr(off, near[:, :k].mean(1)).statistic:+.2f}")
models = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))),
          "pca20+ridge": lambda: make_pipeline(StandardScaler(), PCA(20), RidgeCV(np.logspace(-1, 4, 11))),
          "svr": lambda: make_pipeline(StandardScaler(), SVR(C=1.0))}
devoff = cat_mean(dev.logit[:, b.dev_heads].mean(1, keepdims=True), dev, dev.label == 0)[:, 0]
Fd = cat_mean(dev.feat, dev, dev.label == 0)
base = dev.logit[:, b.dev_heads].mean(1)
print("dev SR@05 raw", round(M.matched_recall(dev.data(base), .05), 4))
for n, mk in models.items():
    p = np.zeros(120)
    for f in range(4):
        p[fold == f] = mk().fit(F[fold != f], off[fold != f]).predict(F[fold == f])
    m = mk().fit(F, off)
    img = m.predict(dev.feat)
    print(f"{n:12s} R2 source CV {1 - ((off - p) ** 2).mean() / off.var():+.2f}  R2 dev {1 - ((devoff - m.predict(Fd)) ** 2).mean() / devoff.var():+.2f}"
          f"  dev SR@05 after subtracting the per-image prediction {M.matched_recall(dev.data(base - img), .05):.4f}")
