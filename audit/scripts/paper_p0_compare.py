"""Paper pilot P-0: per-category comparison of our checkpoints with AnomalyVFM.

Protocol: docs/research/SSN_DINOv3_PROTOCOL_REVIEW_2026-11-13.md, sections 5 and 6.
Inputs are the per-image score dumps of tools/eval_fewshot.py --official-test
--dump-csv and AnomalyVFM's published per-category result.csv.

    python audit/scripts/paper_p0_compare.py \
        --ours results/paper_pilot/p0/scores_variety_e7.csv \
        --ref results/paper_pilot/p0/external/anomalyvfm_radio_real_iad_variety.csv

Prints a per-category table, then for the categories present in both:
mean difference, category bootstrap 95 % interval, Wilcoxon signed-rank,
sign test, and the P-0 continue/stop verdict (mean > 0 and lower bound > -0.02).
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon

MARGIN = -0.02  # non-inferiority margin fixed in the protocol, section 5.2


def auroc(score, label):
    """Mann-Whitney AUROC with ties counted as 0.5."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    n_pos, n_neg = label.sum(), (1 - label).sum()
    ranks = rankdata(score)
    return (ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--split", default="splits/split_120_20_20.json")
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args()

    ours = pd.read_csv(a.ours)
    per_cat = ours.groupby("category").apply(
        lambda g: pd.Series({"ours": auroc(g.score, g.label), "n": len(g)}), include_groups=False
    )
    ref = pd.read_csv(a.ref).set_index("Category")["AUROC-IMG"].rename("ref")
    split = json.load(open(a.split))
    group = {c: "val20" for c in split["val"]} | {c: "test20" for c in split["test"]}

    t = per_cat.join(ref, how="left")
    t["diff"] = t.ours - t.ref
    t["set"] = [group.get(c, "?") for c in t.index]
    t = t.sort_values(["set", "diff"])
    print(t.round(4).to_string())
    missing = t[t.ref.isna()].index.tolist()
    if missing:
        print(f"\nnot in reference file (excluded from paired stats): {missing}")

    for name, sub in [("all", t), ("val20", t[t.set == "val20"]), ("test20", t[t.set == "test20"])]:
        d = sub["diff"].dropna().to_numpy()
        if len(d) < 3:
            continue
        rng = np.random.default_rng(0)
        boot = rng.choice(d, (a.boot, len(d))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        w = wilcoxon(d)
        s = binomtest(int((d > 0).sum()), len(d))
        print(
            f"\n[{name}] n={len(d)}  ours {sub.ours.mean():.4f}  ref {sub.ref.mean():.4f}  "
            f"mean diff {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  SD {d.std(ddof=1):.4f}\n"
            f"        wins {int((d > 0).sum())}/{len(d)}  Wilcoxon p={w.pvalue:.4f}  sign p={s.pvalue:.4f}"
        )
        if name == "all":
            go = d.mean() > 0 and lo > MARGIN
            print(f"        P-0 verdict: {'CONTINUE' if go else 'STOP'} "
                  f"(needs mean > 0 and CI lower bound > {MARGIN})")


if __name__ == "__main__":
    main()
