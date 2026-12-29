"""Common view of all detectors for the final tables.

A `Detector` holds, per training replicate, normal scores of the source products (blind and/or
seen), normal scores of the held-out calibration products, scores of the evaluated products and
normal images usable as shots. `operating_point` freezes a threshold on one of the first two and
applies it to the third.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn import metrics as M                                   # noqa: E402
from ussn.calibrate import ProductPrior, replay_threshold       # noqa: E402
from ussn.scores import Scores                                  # noqa: E402
from ussn.train import specimen_fold                             # noqa: E402

RUNS = Path(os.environ.get("USSN_RUNS", "runs"))
_cache = {}


def scores(name):
    if name not in _cache:
        _cache[name] = Scores(RUNS / f"scores/{name}.npz")
    return _cache[name]


def exists(name):
    return (RUNS / f"scores/{name}.npz").exists()


@dataclass
class Rep:
    data: dict                      # evaluated products: {product: (normal, anomalous)}
    blind: dict = None              # source normals from heads that never saw the product
    seen: dict = None               # source normals from heads that saw it
    cal: dict = None                # normals of held-out calibration products
    shots: dict = None              # official training normals of the evaluated products
    pixel: tuple = None             # mean (pixel AUROC, pixel AP, AUPRO)


@dataclass
class Detector:
    name: str
    reps: list = field(default_factory=list)


def _norm(sc, s):
    return {c: v[0] for c, v in sc.data(s).items()}


def _pix(sc, key):
    return tuple(np.nanmean(np.array(sc.pixel[key]), 0)) if key in sc.pixel else None


def ours(prefix, runs, ev, heads, src="src92", cal="cal20", shots=None, k=4):
    """heads: name of a single head, or a prefix 'U' for the mean of K blind heads."""
    E, S = scores(f"{prefix}_{ev}"), scores(f"{prefix}_{src}")
    C = scores(f"{prefix}_{cal}") if cal and exists(f"{prefix}_{cal}") else None
    T = scores(f"{prefix}_{shots}") if shots and exists(f"{prefix}_{shots}") else None
    out = []
    for r in runs:
        names = [f"{heads}{i}" for i in range(k)] if f"{r}/{heads}0" in E.names else [heads]
        f = lambda sc: sc.logit[:, [sc.head(r, n) for n in names]].mean(1)   # noqa: E731
        rep = Rep(E.data(f(E)), cal=_norm(C, f(C)) if C else None, shots=_norm(T, f(T)) if T else None,
                  pixel=_pix(E, f"{r}/{heads}*") or _pix(E, f"{r}/{heads}"))
        if len(names) > 1:
            meta = json.loads((RUNS / r / "meta.json").read_text())
            if meta["args"].get("fold_by") == "specimen":     # control: ordinary cross-validation folds
                fo = np.array([specimen_fold(x, k, meta["args"]["seed"]) for x in S.key])
            else:
                fo = np.array([meta["folds"][c] for c in S.category])
            L = S.logit[:, [S.head(r, n) for n in names]]
            i = np.arange(len(L))
            rep.blind, rep.seen = _norm(S, L[i, fo]), _norm(S, L[i, (fo + 1) % k])
        else:
            rep.seen = _norm(S, f(S))
        out.append(rep)
    return out


def external(prefix, ev, src="src92_normal60", cal="cal20_normal60", shots=None):
    """Released detectors never saw any of these products, so their source scores are blind."""
    own = "CLIPM" if prefix == "CLIP" and ev.startswith("mvtec") else prefix   # AnomalyCLIP has separate weights for MVTec AD
    E, S = scores(f"{prefix}_{ev}"), scores(f"{own}_{src}")
    C = scores(f"{own}_{cal}") if exists(f"{own}_{cal}") else None
    T = scores(f"{prefix}_{shots}") if shots and exists(f"{prefix}_{shots}") else None
    return [Rep(E.data(0), blind=_norm(S, 0), cal=_norm(C, 0) if C else None, shots=_norm(T, 0) if T else None,
                pixel=_pix(E, E.names[0]))]


def pooled_threshold(normals, alpha):
    return M.weighted_quantile(np.concatenate(list(normals.values())),
                               np.concatenate([np.full(len(v), 1 / len(v)) for v in normals.values()]), 1 - alpha)


def zero_shot(rep, source, alpha=0.05):
    """Per-product (FPR, recall) at the shared threshold from `source` in {blind, seen, cal}."""
    return M.rates(rep.data, pooled_threshold(getattr(rep, source), alpha))


def few_shot(rep, n, source="blind", alpha=0.05, draws=200, seed=1, **kw):
    """Per-draw, per-product FPR and recall after adapting to n normal images."""
    ns = getattr(rep, source)
    prior = ProductPrior.fit(ns)
    t = replay_threshold(ns, prior, n, alpha, **kw)
    rng = np.random.default_rng(seed)
    F, R = [], []
    for _ in range(draws):
        f, r = [], []
        for c, (nor, ano) in rep.data.items():
            x = rng.choice(rep.shots[c], n, replace=False)
            f.append((prior.correct(nor, x, **kw) > t).mean())
            r.append((prior.correct(ano, x, **kw) > t).mean())
        F.append(f), R.append(r)
    return np.array(F), np.array(R)


def target_only(rep, n, alpha=0.05, draws=200, seed=1):
    """Per-product Student-t prediction limit from n normal target images, no source information."""
    from scipy.stats import t as student
    rng, z = np.random.default_rng(seed), student.ppf(1 - alpha, n - 1) * np.sqrt(1 + 1 / n)
    F, R = [], []
    for _ in range(draws):
        t = {}
        for c in rep.data:
            x = rng.choice(rep.shots[c], n, replace=False)
            t[c] = x.mean() + z * x.std(ddof=1)
        F.append([(v[0] > t[c]).mean() for c, v in rep.data.items()])
        R.append([(v[1] > t[c]).mean() for c, v in rep.data.items()])
    return np.array(F), np.array(R)


def stats(f, r):
    """f, r: (draws, products) or (products,) arrays of per-product rates."""
    f, r = np.atleast_2d(f), np.atleast_2d(r)
    return {"fpr": f.mean(), "recall": r.mean(), "worst": f.mean(0).max(), "p90": np.quantile(f.mean(0), .9),
            "over10": (f > 0.10).mean()}


def mean_stats(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {
        k + "_sd": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in rows[0]}
