"""Paper figures from saved scores (vector PDF, 86 mm columns).

    python analysis/figures.py motivation <src.npz> <ev.npz> <vfm.npz> <run> <prefix> <out.pdf>
    python analysis/figures.py shots results/final/tvar.json <out.pdf>
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from calibration import Replicate, pooled_threshold  # noqa: E402
from ussn.scores import Scores  # noqa: E402

BLUE, ORANGE, GREY, GREEN = "#0072B2", "#D55E00", "#7F7F7F", "#009E73"   # Okabe-Ito
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "mathtext.fontset": "stix"})


def bands(ax, normals, colour, thr, title):
    v = sorted(normals.values(), key=np.median)
    x = np.arange(len(v))
    q = np.array([np.quantile(s, [.05, .5, .95]) for s in v])
    ax.fill_between(x, q[:, 0], q[:, 2], color=colour, alpha=0.3, lw=0, label="5-95 %")
    ax.plot(x, q[:, 1], color=colour, lw=1, label="median")
    ax.axhline(thr, color="k", lw=0.7, ls="--")
    ax.set_title(title, fontsize=7, pad=2)
    ax.set_xlabel("source products, sorted")
    ax.set_xticks([])


def motivation(src, ev, vfm, run, prefix, out):
    s, d, v = Scores(src), Scores(ev), Scores(vfm)
    r = Replicate(s, d, run, prefix)
    skip = json.loads(Path("splits/final_v2.json").read_text())["T_var"]     # keep the final test products out
    r.seen, r.blind = ({c: v for c, v in x.items() if c not in skip} for x in (r.seen, r.blind))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.65), gridspec_kw={"width_ratios": [1, 1, 0.95], "wspace": 0.42})
    ts = pooled_threshold(r.seen, 0.05)
    tb = pooled_threshold(r.blind, 0.05)
    bands(ax[0], r.seen, GREY, ts, "(a) head has seen the product")
    bands(ax[1], r.blind, BLUE, tb, "(b) head is blind to the product")
    lo = min(np.quantile(x, .05) for x in [*r.seen.values(), *r.blind.values()])
    hi = max(np.quantile(x, .95) for x in [*r.seen.values(), *r.blind.values()])
    for a in ax[:2]:
        a.set_ylim(lo - .05, hi + .05)
    ax[0].set_ylabel("score of normal images")
    ax[0].text(2, ts + .03, "5 % threshold", fontsize=6)
    ax[1].text(2, tb + .03, "5 % threshold", fontsize=6)
    a = np.array([r.deploy[(d.category == c) & (d.label == 0)].mean() for c in v.cats])
    b = np.array([v.logit[(v.category == c) & (v.label == 0), 0].mean() for c in v.cats])
    ax[2].scatter(a, b, s=7, color=ORANGE, lw=0)
    ax[2].set_xlabel("mean normal score, ours")
    ax[2].set_ylabel("AnomalyVFM", labelpad=1)
    ax[2].set_title(f"(c) unseen products, r = {np.corrcoef(a, b)[0, 1]:.2f}", fontsize=7, pad=2)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
    print("seen threshold", ts, "blind threshold", tb, "r", np.corrcoef(a, b)[0, 1])


def shots(path, out):
    """Realised FPR, worst product and recall against the number n of normal target images."""
    r = json.loads(Path(path).read_text())
    ns = [0, 1, 2, 5, 10, 20]
    fig, ax = plt.subplots(1, 2, figsize=(3.39, 1.45), gridspec_kw={"wspace": 0.42})
    for n, c, l in (("ussn-B", BLUE, "UniSSN-B"), ("vfm", ORANGE, "AnomalyVFM")):
        for a, k in zip(ax, ("worst", "recall")):
            a.plot(range(6), [100 * r[n][f"n{i}"][k] for i in ns], color=c, lw=1, marker="o", ms=2.5, label=l)
            a.plot([3, 4, 5], [100 * r[n][f"target{i}"][k] for i in ns[3:]], color=c, lw=0.8, ls=":", marker="x", ms=3)
    for a, t in zip(ax, ("FPR of the worst product (%)", "macro recall (%)")):
        a.set_xticks(range(6), ns)
        a.set_xlabel("normal target images $n$")
        a.set_title(t, fontsize=7, pad=3)
        a.set_ylim(0)
    ax[0].legend(frameon=False, fontsize=6, handlelength=1.5)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
