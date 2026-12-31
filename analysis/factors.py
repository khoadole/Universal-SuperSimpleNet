"""Factor analysis for the paper, from saved scores (no GPU): readout x losses, head grid, number of source
products, number of images, paired tests against AnomalyVFM, and recall by defect size.

    python analysis/factors.py          # writes results/final/factors.json
"""
import csv
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from make_paper_assets import SEEDS, ranking      # noqa: E402
from study import Rep, external, ours, scores      # noqa: E402
from ussn import manifests, metrics as M           # noqa: E402
from ussn.data import open_pack                    # noqa: E402
from ussn.scores import SR, macro_auroc            # noqa: E402


def row(datas, pixel=None):
    """Ranking metrics plus the spread of the mean normal score over products (in probabilities)."""
    r = ranking([Rep(d, pixel=p) for d, p in zip(datas, pixel or [None] * len(datas))])
    sig = lambda x: 1 / (1 + np.exp(-x))   # noqa: E731
    r["pooled"] = float(np.mean([M.pooled_auroc(d) for d in datas]))
    r["sd_normal"] = float(np.mean([np.std([sig(v[0]).mean() for v in d.values()], ddof=1) for d in datas]))
    return r


def readout():
    E, out = scores("EXP-B_dev40"), {}
    runs = sorted({n.split("/")[0] for n in E.names})
    data = {}
    for k, h in (("abs", "B0_abs"), ("abs_cal", "B3_abs_cal"), ("con", "B2_con"), ("con_cal", "B1_con_cal"),
                 ("abs32", "B0g_abs"), ("abs_cal32", "B3g_abs_cal")):
        data[k] = [E.data(E.head(r, h)) for r in runs]
        px = [tuple(np.nanmean(np.array(E.pixel[f"{r}/{h}"]), 0)) if f"{r}/{h}" in E.pixel else None for r in runs]
        out[k] = row(data[k], px if px[0] is not None else None)
    for k in ("abs_cal", "con", "con_cal"):
        out[f"{k}_vs_abs"] = {"sr": M.bootstrap_diff(data[k], data["abs"], SR(), n=1000),
                              "auroc": M.bootstrap_diff(data[k], data["abs"], macro_auroc, n=1000)}
    return out


def backbone():
    """The same single head on four frozen backbones, and the spread of its normal scores."""
    out = {}
    for b in ("wrn50", "dinov2_s", "dinov3_s", "dinov3_b"):
        reps = ours(f"EXP-G-{b}", [f"EXP-G-{b}-s{s}" for s in SEEDS], "dev40", "abs", src="src120", cal=None)
        out[b] = row([r.data for r in reps], [r.pixel for r in reps])
    return out


def images():
    """T_var: 16,000 against all 113,000 source images (four epochs each, so the updates differ too)."""
    out = {}
    for n, p in (("k16", "MATCH-B"), ("k113", "FINAL-B")):
        reps = ours(p, [f"{p}-s{s}" for s in SEEDS], "tvar", "abs")
        out[n] = row([r.data for r in reps], [r.pixel for r in reps])
    return out


def spread(d):
    return float(np.std([(1 / (1 + np.exp(-v[0]))).mean() for v in d.values()], ddof=1))


def products():
    """Pilot P-1: 16,000 images from 15, 60 or 120 products; three replicates."""
    data = {}
    for n in (15, 60, 120):
        data[n] = []
        for r in SEEDS:
            d = {}
            with gzip.open(f"results/paper_pilot/p1/scores_p1_r{r}_n{n}.csv.gz", "rt") as f:
                for x in csv.DictReader(f):
                    s = min(max(float(x[SCORE]), 1e-7), 1 - 1e-7)
                    d.setdefault(x["category"], ([], []))[int(x["label"])].append(np.log(s / (1 - s)))
            data[n].append({c: tuple(map(np.array, v)) for c, v in d.items()})
    out = {f"n{n}": row(d) for n, d in data.items()}
    out["n120_vs_n15"] = {"sd_normal": M.bootstrap_diff(data[120], data[15], spread, n=1000),
                          "sr": M.bootstrap_diff(data[120], data[15], SR(), n=1000),
                          "auroc": M.bootstrap_diff(data[120], data[15], macro_auroc, n=1000)}
    return out


SCORE = "score"


def paired():
    out = {}
    auc = lambda reps, c: np.mean([macro_auroc({c: r.data[c]}) for r in reps])   # noqa: E731
    for ev in ("tvar", "rtest", "visa_test", "btad_test", "mvtec_test"):
        v = external("VFM", ev)
        for n, h in (("ssn-B", "abs"), ("ussn-B", "U")):
            u = ours("FINAL-B", [f"FINAL-B-s{s}" for s in SEEDS], ev, h)
            cats = sorted(u[0].data)
            d = np.array([auc(u, c) - auc(v, c) for c in cats])
            out[f"{ev.split('_')[0]}-{n}"] = {"diff": M.bootstrap_diff([r.data for r in u], [r.data for r in v] * 3, macro_auroc, n=1000),
                                "wins": int((d > 0).sum()), "products": len(d), "p": float(wilcoxon(d).pvalue)}
    for ev in ("rtest", "visa"):
        out[f"{ev}-vfm-gain"] = -out[f"{ev}-ssn-B"]["diff"][0]
    full, small = ([r.data for r in ours(p, [f"{p}-s{s}" for s in SEEDS], "tvar", "abs")] for p in ("FINAL-B", "MATCH-B"))
    out["images_113k_vs_16k"] = {"sr": M.bootstrap_diff(full, small, SR(), n=1000), "auroc": M.bootstrap_diff(full, small, macro_auroc, n=1000)}
    return out


def defect_size(bins=(0, .002, .005, .02, 1.01)):
    """Image recall by defect area at each detector's shared 5 % threshold (macro over products)."""
    items = {i["key"]: i for i in manifests.get("tvar") if i["label"]}
    pack = open_pack("datasets")

    def area(k):
        i = items[k]
        if not i["mask"]:
            return k, np.nan
        m = cv2.imdecode(pack.read(i["mask"]), cv2.IMREAD_GRAYSCALE)
        return k, float((m > 127).mean())
    with ThreadPoolExecutor(24) as ex:
        A = dict(ex.map(area, items))
    out = {"n_masked": sum(np.isfinite(list(A.values())))}
    E, V = scores("FINAL-B_tvar"), scores("VFM_tvar")
    for name, S, cols in (("ussn-B", E, [[E.head(f"FINAL-B-s{s}", f"U{i}") for i in range(4)] for s in SEEDS]), ("vfm", V, [[0]])):
        a = np.array([A.get(k, np.nan) for k in S.key])
        for lo, hi, b in zip(bins, bins[1:], ("xs", "s", "m", "l")):
            res = []
            for c in cols:
                s = S.logit[:, c].mean(1)
                t = M.shared_threshold(S.data(s), .05)
                sel = (S.label == 1) & (a >= lo) & (a < hi)
                per = [(s[sel & (S.category == p)] > t).mean() for p in S.cats if (sel & (S.category == p)).sum() >= 10]
                res.append(np.mean(per))
            out[f"{name}_{b}"], out[f"n_{b}"] = float(np.mean(res)), int(((a >= lo) & (a < hi)).sum())
            out[f"products_{b}"] = len(per)
    return out


if __name__ == "__main__":
    parts = {"readout": readout, "backbone": backbone, "images": images, "products": products, "paired": paired, "size": defect_size}
    for k in sys.argv[1:] or parts:
        p = Path("results/final") / f"factors_{k}.json"
        p.write_text(json.dumps(parts[k](), indent=1, default=float))
        print("done", k, flush=True)
