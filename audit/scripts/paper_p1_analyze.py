"""Paper pilots P-1 (category ladder) and P-2 (readout): analysis.

Protocol: docs/research/SSN_DINOv3_PROTOCOL_REVIEW_2026-11-13.md, sections 5.1 and 6.
Inputs: per-image dumps results/paper_pilot/p1/scores_<run>.csv written by
run_paper_p1.sh (official test list, 40 Variety categories never trained).

Reports, for every arm, the macro image AUROC per replicate and its SD; the paired
comparisons 120 vs 15, 60 vs 15, 120 vs 60 (P-1) and cal2 vs n120 (P-2) per replicate;
the per-category Wilcoxon / bootstrap on replicate means; the section 5.1 adoption rule;
and, for P-2, cross-category spread of the normal-image score and a category-balanced
pooled AUROC (the readout-invariance metrics of H4). Also each arm vs AnomalyVFM.

    python audit/scripts/paper_p1_analyze.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

ARMS = ["n15", "n60", "n120", "cal2"]


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, int)
    n_pos, n_neg = label.sum(), (1 - label).sum()
    r = rankdata(score)
    return (r[label == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def run_name(arm, r):
    return f"p2_r{r}_cal2" if arm == "cal2" else f"p1_r{r}_{arm}"


def read_scores(folder, run):
    """Fresh dumps are .csv; the committed copies are gzipped."""
    path = Path(folder) / f"scores_{run}.csv"
    return pd.read_csv(path if path.exists() else f"{path}.gz")


def balanced_pooled_auroc(df, n_per_class, seed):
    """Pool all categories after drawing the same number of normal and anomalous
    images from each, so no category dominates by size or prevalence."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby("category"):
        for lab in (0, 1):
            s = g[g.label == lab]
            parts.append(s.iloc[rng.choice(len(s), min(n_per_class, len(s)), replace=False)])
    p = pd.concat(parts)
    return auroc(p.score, p.label)


def boot_ci(d, n=20000, seed=0):
    b = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/paper_pilot/p1")
    ap.add_argument("--ref", default="results/paper_pilot/p0/external/anomalyvfm_radio_real_iad_variety.csv")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    per_cat, extra = {}, {}
    for arm in ARMS:
        for r in range(a.reps):
            df = read_scores(a.dir, run_name(arm, r))
            per_cat[(arm, r)] = df.groupby("category").apply(
                lambda g: auroc(g.score, g.label), include_groups=False)
            normal_mean = df[df.label == 0].groupby("category").score.mean()
            extra[(arm, r)] = {
                "normal_score_sd_across_cat": normal_mean.std(ddof=1),
                "balanced_pooled_auroc": np.mean(
                    [balanced_pooled_auroc(df, 100, s) for s in range(5)]),
            }
    cats = per_cat[("n15", 0)].index

    print("== Macro image AUROC over 40 unseen Variety categories (official test list)")
    macro = {k: v.mean() for k, v in per_cat.items()}
    for arm in ARMS:
        vals = [macro[(arm, r)] for r in range(a.reps)]
        print(f"  {arm:<5} " + "  ".join(f"r{r} {v:.4f}" for r, v in enumerate(vals))
              + f"   mean {np.mean(vals):.4f}  SD {np.std(vals, ddof=1):.4f}")
    sd_rep = np.mean([np.std([macro[(arm, r)] for r in range(a.reps)], ddof=1) for arm in ARMS])
    print(f"  pooled replicate SD (mean over arms): {sd_rep:.4f}  -> 3 x SD_rep = {3 * sd_rep:.4f}")

    def compare(hi, lo, label):
        diffs = [macro[(hi, r)] - macro[(lo, r)] for r in range(a.reps)]
        mean_hi = pd.concat([per_cat[(hi, r)].rename(r) for r in range(a.reps)], axis=1).mean(1)
        mean_lo = pd.concat([per_cat[(lo, r)].rename(r) for r in range(a.reps)], axis=1).mean(1)
        d = (mean_hi - mean_lo).to_numpy()
        lo_ci, hi_ci = boot_ci(d)
        err_red = np.mean(diffs) / (1 - np.mean([macro[(lo, r)] for r in range(a.reps)]))
        same_sign = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
        adopt = same_sign and np.mean(diffs) >= 3 * sd_rep and err_red >= 0.10
        print(f"\n== {label}: {hi} vs {lo}")
        print("  per-replicate macro diff: " + "  ".join(f"{x:+.4f}" for x in diffs)
              + f"   mean {np.mean(diffs):+.4f}")
        print(f"  per-category diff of replicate means: mean {d.mean():+.4f}  "
              f"95% CI [{lo_ci:+.4f}, {hi_ci:+.4f}]  wins {(d > 0).sum()}/{len(d)}  "
              f"Wilcoxon p={wilcoxon(d).pvalue:.4f}")
        print(f"  ranking-error reduction {err_red:+.1%}  |  adoption rule (sec 5.1): "
              f"{'PASS' if adopt else 'FAIL'}  (same sign {same_sign}, "
              f"mean >= 3xSD {np.mean(diffs) >= 3 * sd_rep}, >=10% error {err_red >= 0.10})")

    compare("n120", "n15", "P-1 / H2")
    compare("n60", "n15", "P-1 / H2")
    compare("n120", "n60", "P-1 / H2")
    compare("cal2", "n120", "P-2 / H4 ranking")

    print("\n== P-2 / H4 invariance metrics (mean over replicates; lower SD / higher pooled = better)")
    for arm in ("n120", "cal2"):
        sd = [extra[(arm, r)]["normal_score_sd_across_cat"] for r in range(a.reps)]
        pa = [extra[(arm, r)]["balanced_pooled_auroc"] for r in range(a.reps)]
        print(f"  {arm:<5} normal-score SD across categories {np.mean(sd):.4f} "
              f"(reps {', '.join(f'{x:.4f}' for x in sd)})   balanced pooled AUROC {np.mean(pa):.4f} "
              f"(reps {', '.join(f'{x:.4f}' for x in pa)})")

    ref = pd.read_csv(a.ref).set_index("Category")["AUROC-IMG"]
    common = [c for c in cats if c in ref.index]
    print(f"\n== Each arm (replicate mean) vs AnomalyVFM-RADIO as reported, {len(common)} categories")
    for arm in ARMS:
        m = pd.concat([per_cat[(arm, r)].rename(r) for r in range(a.reps)], axis=1).mean(1)
        d = (m[common] - ref[common]).to_numpy()
        lo_ci, hi_ci = boot_ci(d)
        print(f"  {arm:<5} ours {m[common].mean():.4f}  ref {ref[common].mean():.4f}  diff {d.mean():+.4f} "
              f"[{lo_ci:+.4f}, {hi_ci:+.4f}]  wins {(d > 0).sum()}/{len(d)}  Wilcoxon p={wilcoxon(d).pvalue:.4f}")


if __name__ == "__main__":
    main()
