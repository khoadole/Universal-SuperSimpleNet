"""Image-level metrics for one threshold shared by many product categories.

Input is always {category: (normal_scores, anomalous_scores)}, higher = more anomalous.
Categories have equal weight everywhere. Decision rule: anomalous iff score > threshold.
"""
import numpy as np
from scipy.stats import rankdata


def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    n, m = len(pos), len(neg)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * m)


def by_category(category, label, score):
    category, label, score = map(np.asarray, (category, label, score))
    return {c: (score[(category == c) & (label == 0)], score[(category == c) & (label == 1)])
            for c in np.unique(category)}


def weighted_quantile(values, weights, q):
    """Smallest value v with weighted P(X <= v) >= q (no interpolation, ties kept together)."""
    o = np.argsort(values, kind="stable")
    v, cw = np.asarray(values, float)[o], np.cumsum(np.asarray(weights, float)[o])
    i = np.searchsorted(cw / cw[-1], q - 1e-12, side="left")
    return v[min(i, len(v) - 1)]


def shared_threshold(data, fpr, cats=None):
    """Threshold whose category-averaged FPR on `cats` is at most `fpr`."""
    cats = list(data) if cats is None else cats
    v = np.concatenate([data[c][0] for c in cats])
    w = np.concatenate([np.full(len(data[c][0]), 1.0 / len(data[c][0])) for c in cats])
    return weighted_quantile(v, w, 1 - fpr)


def rates(data, thr, cats=None):
    """Per-category (FPR, recall) arrays at a threshold."""
    cats = list(data) if cats is None else cats
    return (np.array([(data[c][0] > thr).mean() for c in cats]),
            np.array([(data[c][1] > thr).mean() for c in cats]))


def matched_recall(data, fpr, cats=None):
    """SR@fpr: macro recall when the single threshold is set so that the macro FPR on the
    evaluated categories themselves is `fpr`. Not deployable; compares score consistency
    of methods at equal realised FPR."""
    return rates(data, shared_threshold(data, fpr, cats), cats)[1].mean()


def per_category_recall(data, fpr, cats=None):
    """Recall when every category gets its own test-normal threshold (oracle)."""
    cats = list(data) if cats is None else cats
    return np.mean([(data[c][1] > weighted_quantile(data[c][0], np.ones(len(data[c][0])), 1 - fpr)).mean()
                    for c in cats])


def pooled_auroc(data, cats=None, n=250):
    """AUROC over all categories with equal category and class weight (quantile resampling)."""
    cats = list(data) if cats is None else cats
    g = (np.arange(n) + 0.5) / n
    return auroc(np.concatenate([np.quantile(data[c][1], g) for c in cats]),
                 np.concatenate([np.quantile(data[c][0], g) for c in cats]))


def summary(data, fprs=(0.01, 0.05, 0.10), cats=None):
    cats = list(data) if cats is None else cats
    out = {"macro_auroc": np.mean([auroc(data[c][1], data[c][0]) for c in cats]),
           "pooled_auroc": pooled_auroc(data, cats)}
    for f in fprs:
        k = f"{round(f * 100):02d}"
        thr = shared_threshold(data, f, cats)
        fp, _ = rates(data, thr, cats)
        out[f"SR@{k}"] = matched_recall(data, f, cats)
        out[f"oracle_cat_R@{k}"] = per_category_recall(data, f, cats)
        if f == 0.05:
            out["worst_cat_fpr"], out["p90_cat_fpr"] = fp.max(), np.quantile(fp, 0.9)
            out["frac_cat_fpr>10"] = (fp > 0.10).mean()
    return {k: float(v) for k, v in out.items()}


def deploy(data, thr, cats=None):
    """Operating point of an already frozen threshold."""
    f, r = rates(data, thr, cats)
    return {"fpr": float(f.mean()), "recall": float(r.mean()), "median_cat_fpr": float(np.median(f)),
            "p90_cat_fpr": float(np.quantile(f, 0.9)), "worst_cat_fpr": float(f.max()),
            "frac_cat_fpr>10": float((f > 0.10).mean())}


def bootstrap_diff(a, b, stat, n=2000, seed=0):
    """Paired category bootstrap of stat(a) - stat(b); a, b are lists of runs (replicates).

    Categories are resampled jointly for all runs and `stat` is recomputed from scratch on
    each draw, so a re-estimated threshold is part of the uncertainty."""
    cats = sorted(a[0])
    rng = np.random.default_rng(seed)

    def value(runs, sel):
        return np.mean([stat({i: r[c] for i, c in enumerate(sel)}) for r in runs])

    point = value(a, cats) - value(b, cats)
    d = []
    for _ in range(n):
        sel = rng.choice(cats, len(cats))
        d.append(value(a, sel) - value(b, sel))
    return float(point), *map(float, np.percentile(d, [2.5, 97.5]))
