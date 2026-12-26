"""Load score files written by ussn.score and compare heads."""
import json

import numpy as np

from ussn import metrics as M


class Scores:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.names = [str(n) for n in z["names"]]
        self.stat_names = [str(n) for n in z["stat_names"]]
        self.logit, self.stats, self.feat = z["logit"], z["stats"], z["feat"].astype(np.float32)
        self.key, self.category, self.label = z["key"], z["category"], z["label"].astype(int)
        self.sid, self.anomaly_class, self.split = z["sid"], z["anomaly_class"], z["split"]
        self.pixel_categories = [str(c) for c in z["pixel_categories"]]
        self.pixel = json.loads(str(z["pixel"]))
        self.cats = np.unique(self.category)
        self._groups = {c: np.where(self.category == c)[0] for c in self.cats}

    def head(self, run, name):
        return self.names.index(f"{run}/{name}")

    def stat(self, j, name):
        return self.stats[:, j, self.stat_names.index(name)]

    def data(self, score):
        """{category: (normal, anomalous)} for a per-image score vector or a head index."""
        s = self.logit[:, score] if np.isscalar(score) else np.asarray(score)
        return {str(c): (s[g[self.label[g] == 0]], s[g[self.label[g] == 1]]) for c, g in self._groups.items()}


def SR(fpr=0.05):
    return lambda d: M.matched_recall(d, fpr)


def macro_auroc(d):
    return np.mean([M.auroc(v[1], v[0]) for v in d.values()])


def table(rows, keys=("macro_auroc", "pooled_auroc", "SR@01", "SR@05", "SR@10", "oracle_cat_R@05",
                      "p90_cat_fpr", "worst_cat_fpr")):
    """rows: {name: [data per replicate]} -> text table of replicate means and SDs of SR@05."""
    out = [f"{'':22s}" + "".join(f"{k:>14s}" for k in keys) + f"{'sd(SR@05)':>11s}"]
    res = {}
    for n, reps in rows.items():
        s = [M.summary(d) for d in reps]
        res[n] = {k: float(np.mean([x[k] for x in s])) for k in s[0]}
        sd = np.std([x["SR@05"] for x in s], ddof=1) if len(s) > 1 else 0
        out.append(f"{n:22s}" + "".join(f"{res[n][k]:14.4f}" for k in keys) + f"{sd:11.4f}")
    return "\n".join(out), res


def compare(a, b, label=""):
    """Paired comparison a - b (lists of replicate dicts) on the protocol metrics."""
    line = [f"{label:34s}"]
    per = [SR()(x) - SR()(y) for x, y in zip(a, b)]
    for nm, st in (("SR@05", SR()), ("SR@01", SR(.01)), ("SR@10", SR(.10)), ("AUROC", macro_auroc)):
        p, lo, hi = M.bootstrap_diff(a, b, st, n=400)
        line.append(f"{nm} {p:+.4f} [{lo:+.4f},{hi:+.4f}]")
    return "  ".join(line) + "  reps " + " ".join(f"{x:+.3f}" for x in per)
