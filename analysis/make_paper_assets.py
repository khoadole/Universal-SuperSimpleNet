"""Rebuild every table and number of the paper from saved score files.

    python analysis/make_paper_assets.py            # final lists -> docs/paper/icip2027/{numbers.tex,tables/}
    python analysis/make_paper_assets.py --dev      # dry run on development scores, prints only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from study import (RUNS, external, exists, few_shot, mean_stats, ours, stats, target_only, zero_shot)  # noqa: E402
from ussn import metrics as M                                                                            # noqa: E402
from ussn.scores import SR, macro_auroc                                                                  # noqa: E402

OUT = Path("docs/paper/icip2027")
SEEDS = (0, 1, 2)
NUM = {}                       # macro name -> string


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def rank_metrics(reps):
    a = {"auroc": [macro_auroc(r.data) for r in reps], "sr": [SR()(r.data) for r in reps],
         "oracle": [M.per_category_recall(r.data, .05) for r in reps]}
    if reps[0].pixel:
        a |= {"pix_auroc": [r.pixel[0] for r in reps], "pix_ap": [r.pixel[1] for r in reps], "aupro": [r.pixel[2] for r in reps]}
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for k, v in a.items()}


def detectors(ev, shots, dev=False):
    D = {}
    if dev:
        runs = [f"EXP-G-dinov3_b-s{s}" for s in SEEDS]
        kw = dict(src="src120", cal=None, shots=None)
        for n, h in (("abs-B", "abs"), ("cal-B", "cal"), ("ussn-B", "U")):
            D[n] = ours("EXP-G-dinov3_b", runs, ev, h, **kw)
        D["vfm"] = external("vfm", ev, src="src120", cal=None)
        return D
    for z in "SB":
        if exists(f"FINAL-{z}_{ev}"):
            runs = [f"FINAL-{z}-s{s}" for s in SEEDS]
            for n, h in ((f"abs-{z}", "abs"), (f"cal-{z}", "cal"), (f"ussn-{z}", "U")):
                D[n] = ours(f"FINAL-{z}", runs, ev, h, shots=shots)
    for n, p in (("vfm", "VFM"), ("clip", "CLIP")):
        if exists(f"{p}_{ev}") and exists(f"{p}_src92_normal60"):
            D[n] = external(p, ev, shots=shots)
    return D


LABEL = {"clip": r"AnomalyCLIP~\cite{zhou2024anomalyclip}", "vfm": r"AnomalyVFM~\cite{fucka2026anomalyvfm}",
         "abs-S": r"SuperSimpleNet head, ViT-S", "abs-B": r"SuperSimpleNet head, ViT-B",
         "cal-S": r"\ + balanced loss, variance", "cal-B": r"\ + balanced loss, variance",
         "ussn-S": r"\ + blind heads (U-SSN-S)", "ussn-B": r"\ + blind heads (U-SSN-B)"}


def table_ranking(D):
    rows = []
    for n in ("clip", "vfm", "abs-S", "cal-S", "ussn-S", "abs-B", "cal-B", "ussn-B"):
        if n not in D:
            continue
        m = rank_metrics(D[n])
        cells = [f"{pct(m[k][0])}" + (f"{{\\tiny$\\pm${pct(m[k][1])}}}" if len(D[n]) > 1 else "")
                 for k in ("auroc", "sr", "oracle", "pix_ap", "aupro") if k in m]
        rows.append(f"{LABEL[n]} & " + " & ".join(cells) + r" \\")
        for k, v in m.items():
            NUM[f"{n}.{k}"] = pct(v[0])
        if n in ("vfm", "ussn-S"):
            rows.append(r"\midrule")
    return "\n".join(rows)


def table_threshold(D, order=("abs-B", "ussn-S", "ussn-B", "vfm", "clip")):
    """Realised FPR and recall at a frozen 5 % threshold from each source."""
    src_name = {"seen": "images of seen products", "cal": "20 held-out products", "blind": "blind source products"}
    rows = []
    for n in order:
        if n not in D:
            continue
        first = True
        for s in ("seen", "cal", "blind"):
            if getattr(D[n][0], s) is None:
                continue
            m = mean_stats([stats(*zero_shot(r, s)) for r in D[n]])
            rows.append(f"{LABEL[n].replace(chr(92) + ' + blind heads (', '').replace(')', '') if first else ''} & {src_name[s]} & "
                        f"{pct(m['fpr'])} & {pct(m['recall'])} & {pct(m['p90'], 0)} & {pct(m['worst'], 0)} & {pct(m['over10'], 0)} \\\\")
            first = False
            for k, v in m.items():
                NUM[f"{n}.{s}.{k}"] = pct(v)
        rows.append(r"\midrule")
    return "\n".join(rows[:-1])


def shots_block(D, names, ns=(0, 1, 2, 5, 10, 20)):
    res = {}
    for n in names:
        if n not in D or D[n][0].shots is None:
            continue
        res[n] = {}
        for k in ns:
            r = [stats(*(few_shot(x, k) if k else zero_shot(x, "blind"))) for x in D[n]]
            res[n][k] = mean_stats(r)
            for q, v in res[n][k].items():
                NUM[f"{n}.n{k}.{q}"] = pct(v)
        for k in (5, 10, 20):
            m = mean_stats([stats(*target_only(x, k)) for x in D[n]])
            res[n][f"target{k}"] = m
            NUM[f"{n}.target{k}.fpr"], NUM[f"{n}.target{k}.recall"] = pct(m["fpr"]), pct(m["recall"])
        m = mean_stats([stats(*few_shot(x, 1, shrink=False)) for x in D[n]])
        res[n]["noshrink1"] = m
        if D[n][0].seen is not None:
            for k in (1, 5):
                res[n][f"seenprior{k}"] = mean_stats([stats(*few_shot(x, k, source="seen")) for x in D[n]])
    return res


def confirmatory(D, main="ussn-B", base="abs-B", n=2000):
    a, b = [r.data for r in D[main]], [r.data for r in D[base]]
    out = {"C1": M.bootstrap_diff(a, b, SR(), n=n), "C1_reps": [SR()(x) - SR()(y) for x, y in zip(a, b)],
           "AUROC": M.bootstrap_diff(a, b, macro_auroc, n=n)}
    rng, cats = np.random.default_rng(0), sorted(a[0])
    F = {s: np.mean([zero_shot(r, s)[0] for r in D[main]], 0) for s in ("blind", "seen") if getattr(D[main][0], s) is not None}
    if len(F) == 2:
        dev = lambda ix: abs(F["seen"][ix].mean() - .05) - abs(F["blind"][ix].mean() - .05)   # noqa: E731
        bs = [dev(rng.integers(0, len(cats), len(cats))) for _ in range(n)]
        out["C2"] = (float(dev(np.arange(len(cats)))), *map(float, np.percentile(bs, [2.5, 97.5])))
        for s, f in F.items():
            b2 = [f[rng.integers(0, len(f), len(f))].mean() for _ in range(n)]
            out[f"fpr_{s}"] = (float(f.mean()), *map(float, np.percentile(b2, [2.5, 97.5])))
    for ref in ("vfm", "clip"):
        if ref in D:
            out[f"SR_vs_{ref}"] = M.bootstrap_diff(a, [r.data for r in D[ref]] * len(a), SR(), n=n)
            out[f"AUROC_vs_{ref}"] = M.bootstrap_diff(a, [r.data for r in D[ref]] * len(a), macro_auroc, n=n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    if a.dev:
        D = detectors("dev40", None, True)
        print(table_ranking(D)), print(table_threshold(D)), print(json.dumps(confirmatory(D, n=200), indent=1))
        return
    D = detectors("tvar", "tvar_shots")
    res = {"tvar": {"confirmatory": confirmatory(D), "shots": shots_block(D, ("ussn-S", "ussn-B", "vfm", "clip"))}}
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "tables/ranking.tex").write_text(table_ranking(D) + "\n")
    (OUT / "tables/threshold.tex").write_text(table_threshold(D) + "\n")
    base = dict(NUM)
    for ev, sh in (("rtest", "rtest_shots"), ("visa_test", "visa_train"), ("btad_test", "btad_train"), ("mvtec_test", "mvtec_train")):
        NUM.clear()
        d = detectors(ev, sh)
        if d:
            table_ranking(d), table_threshold(d)
            res[ev] = {"shots": shots_block(d, ("ussn-S", "ussn-B", "vfm", "clip"), (0, 1, 5, 20)), "numbers": dict(NUM)}
    NUM.clear(), NUM.update(base)
    res["numbers"] = base
    (RUNS / "final_results.json").write_text(json.dumps(res, indent=1, default=float))
    Path("results/final").mkdir(parents=True, exist_ok=True)
    Path("results/final/final_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["tvar"]["confirmatory"], indent=1))


if __name__ == "__main__":
    main()
