"""Zero- and few-normal-image thresholds on development products (source-only calibration)."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from stage2 import Bank                                   # noqa: E402
from ussn import metrics as M                             # noqa: E402
from ussn.calibrate import OffsetPrior, replay_threshold  # noqa: E402
from ussn.scores import Scores                            # noqa: E402

RUNS = Path(os.environ["USSN_RUNS"])


def normals(sc, score):
    return {c: v[0] for c, v in sc.data(score).items()}


def evaluate(data, prior, t, k, draws=50, seed=1):
    """Mean macro FPR / recall; the K shots are removed from the evaluated normals."""
    rng = np.random.default_rng(seed)
    F, R = [], []
    for _ in range(draws if k else 1):
        f, r = [], []
        for n, a in data.values():
            p = rng.permutation(n)
            b = prior.offset(p[:k])
            f.append((p[k:] - b > t).mean()), r.append((a - b > t).mean())
        F.append(f), R.append(r)
    F, R = np.mean(F, 0), np.mean(R, 0)
    return F.mean(), R.mean(), np.quantile(F, .9), F.max()


def naive(data, k, draws=50, seed=1):
    rng = np.random.default_rng(seed)
    f, r = [], []
    for _ in range(draws):
        for n, a in data.values():
            p = rng.permutation(n)
            t = p[:k].mean() + 1.645 * p[:k].std(ddof=1)
            f.append((p[k:] > t).mean()), r.append((a > t).mean())
    return np.mean(f), np.mean(r)


if __name__ == "__main__":
    tag, run = sys.argv[1:3]
    alpha = 0.05
    src, dev = Scores(RUNS / f"scores/{tag}_src120.npz"), Scores(RUNS / f"scores/{tag}_dev40.npz")
    b = Bank(src, dev, run)
    data = dev.data(np.mean([dev.logit[:, h] for h in b.dev_heads], 0))
    for name, ev in (("blind (out-of-fold)", b.oof), ("seen", b.seen)):
        ns = normals(src, ev[:, 0])
        prior = OffsetPrior.fit(ns)
        print(f"{name}: tau {prior.tau2 ** .5:.3f} sigma {prior.sigma2 ** .5:.3f}")
        for k in (0, 1, 2, 5, 10, 20):
            t = replay_threshold(ns, prior, k, alpha)
            f, r, p90, w = evaluate(data, prior, t, k)
            print(f"   K={k:2d} macro FPR {f:.3f} recall {r:.3f}  P90 cat FPR {p90:.3f} worst {w:.3f}")
    for k in (5, 10, 20):
        print("mean+1.645sd from K target normals only: K=%d FPR %.3f recall %.3f" % (k, *naive(data, k)))
    print("per-category oracle recall", round(M.per_category_recall(data, alpha), 3), "matched shared", round(M.matched_recall(data, alpha), 3))
