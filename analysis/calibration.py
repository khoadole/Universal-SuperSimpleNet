"""Threshold sources compared on the same evaluation products (development protocol).

    python analysis/calibration.py <src.npz> <dev.npz> <run ids ...> --blind C --full cal
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from ussn import metrics as M                                    # noqa: E402
from ussn.calibrate import ProductPrior, replay_threshold        # noqa: E402
from ussn.scores import Scores                                   # noqa: E402

RUNS = Path(os.environ.get("USSN_RUNS", "runs"))


class Replicate:
    """Scores of one training run: K blind heads, deployed as the mean of their logits."""

    def __init__(self, src, ev, run, prefix, k=4):
        folds = json.loads((RUNS / run / "meta.json").read_text())["folds"]
        self.fold = np.array([folds[c] for c in src.category])
        h = [src.head(run, f"{prefix}{i}") for i in range(k)]
        L = src.logit[:, h]
        n = np.arange(len(L))
        ok = src.label == 0
        grp = {c: np.where(ok & (src.category == c))[0] for c in src.cats}
        blind = L[n, self.fold]
        seen = L[n, (self.fold + 1) % k]
        self.blind = {c: blind[g] for c, g in grp.items()}
        self.seen = {c: seen[g] for c, g in grp.items()}
        self.src_blind, self.src_seen = blind, seen
        self.dev_heads = [ev.head(run, f"{prefix}{i}") for i in range(k)]
        self.deploy = ev.logit[:, self.dev_heads].mean(1)
        self.data = ev.data(self.deploy)


def pooled_threshold(normals, alpha):
    return M.weighted_quantile(np.concatenate(list(normals.values())),
                               np.concatenate([np.full(len(v), 1 / len(v)) for v in normals.values()]), 1 - alpha)


def threshold_sources(reps, alpha, splits=200, n_cal=20, seed=0):
    """{source: (mean macro FPR, SD over splits, mean |FPR - alpha|, recall)} on held-out halves."""
    rng = np.random.default_rng(seed)
    cats = sorted(reps[0].data)
    out = {k: [] for k in ("seen products", "20 held-out products", "one fold of blind products", "blind, all folds")}
    for _ in range(splits):
        p = rng.permutation(cats)
        cal, ev = p[:n_cal], p[n_cal:]
        for r in reps:
            one = {c: v for c, v in r.blind.items() if r.fold[np.where(r_cat[r] == c)[0][0]] == 0}
            thr = {"seen products": pooled_threshold(r.seen, alpha),
                   "20 held-out products": pooled_threshold({c: r.data[c][0] for c in cal}, alpha),
                   "one fold of blind products": pooled_threshold(one, alpha),
                   "blind, all folds": pooled_threshold(r.blind, alpha)}
            for k, t in thr.items():
                f, rc = M.rates(r.data, t, ev)
                out[k].append((f.mean(), rc.mean(), f.max(), (f > .1).mean()))
    return {k: np.array(v) for k, v in out.items()}


def kshot(rep, prior_from, k, alpha, shots, draws=50, seed=1, **kw):
    """Deploy with k normal images per product drawn from `shots`. kw: scale, shrink."""
    ns = getattr(rep, prior_from)
    prior = ProductPrior.fit(ns)
    t = replay_threshold(ns, prior, k, alpha, **kw)
    rng = np.random.default_rng(seed)
    F, R = [], []
    for _ in range(draws if k else 1):
        f, r = [], []
        for c, (nor, ano) in rep.data.items():
            x = rng.choice(shots[c], k, replace=False) if k else []
            f.append((prior.correct(nor, x, **kw) > t).mean())
            r.append((prior.correct(ano, x, **kw) > t).mean())
        F.append(f), R.append(r)
    return np.array(F), np.array(R)


def target_only(rep, k, shots, draws=50, seed=1, z=1.645):
    rng = np.random.default_rng(seed)
    F, R = [], []
    for _ in range(draws):
        t = {}
        for c in rep.data:
            s = rng.choice(shots[c], k, replace=False)
            t[c] = s.mean() + z * s.std(ddof=1)
        F.append([(v[0] > t[c]).mean() for c, v in rep.data.items()])
        R.append([(v[1] > t[c]).mean() for c, v in rep.data.items()])
    return np.array(F), np.array(R)


r_cat = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dev")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--blind", default="F")
    ap.add_argument("--shots", default="", help="score file of official train normals")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    src, dev = Scores(a.src), Scores(a.dev)
    reps = [Replicate(src, dev, r, a.blind) for r in a.runs]
    for r in reps:
        r_cat[r] = src.category
    print(f"{'threshold from':30s} realised FPR (sd)   |FPR-a|   recall   worst product   products >10% FPR")
    for k, v in threshold_sources(reps, a.alpha).items():
        print(f"{k:30s} {v[:, 0].mean():.3f} ({v[:, 0].std():.3f})      {np.abs(v[:, 0] - a.alpha).mean():.3f}     "
              f"{v[:, 1].mean():.3f}    {v[:, 2].mean():.3f}         {v[:, 3].mean():.3f}")
    sh = Scores(a.shots) if a.shots else None
    for name in ("blind", "seen"):
        pr = [ProductPrior.fit(getattr(r, name)) for r in reps]
        print(f"prior from {name}: tau {np.mean([p.tau2 ** .5 for p in pr]):.3f} sigma {np.mean([p.sigma2 ** .5 for p in pr]):.3f}")
        for k in (0, 1, 2, 5, 10, 20):
            fr = []
            for r in reps:
                shots = ({c: sh.logit[(sh.category == c)][:, [sh.names.index(dev.names[h]) for h in r.dev_heads]].mean(1)
                          for c in r.data} if sh else {c: v[0] for c, v in r.data.items()})
                F, R = kshot(r, name, k, a.alpha, shots)
                fr.append((F.mean(), R.mean(), np.quantile(F.mean(0), .9), F.mean(0).max(), (F > .1).mean()))
            m = np.mean(fr, 0)
            print(f"   K={k:2d}  FPR {m[0]:.3f}  recall {m[1]:.3f}  P90 {m[2]:.3f}  worst {m[3]:.3f}  >10%: {m[4]:.3f}")
    for k in (5, 10, 20):
        fr = []
        for r in reps:
            shots = {c: v[0] for c, v in r.data.items()} if not sh else {
                c: sh.logit[(sh.category == c)][:, [sh.names.index(dev.names[h]) for h in r.dev_heads]].mean(1) for c in r.data}
            F, R = target_only(r, k, shots)
            fr.append((F.mean(), R.mean(), F.mean(0).max()))
        print(f"target images only, K={k}: FPR {np.mean(fr, 0)[0]:.3f} recall {np.mean(fr, 0)[1]:.3f} worst {np.mean(fr, 0)[2]:.3f}")
    ref = [(M.matched_recall(r.data, a.alpha), M.per_category_recall(r.data, a.alpha)) for r in reps]
    print("SR@a %.3f  per-product oracle %.3f" % tuple(np.mean(ref, 0)))


if __name__ == "__main__":
    main()
