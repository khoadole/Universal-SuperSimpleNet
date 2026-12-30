"""Rebuild every table and number of the paper from saved score files.

    python analysis/make_paper_assets.py compute [part ...]   # scores -> results/final/<part>.json
    python analysis/make_paper_assets.py render               # json -> docs/paper/icip2027/{numbers.tex,tables/}

Parts: tvar rtest visa btad mvtec dev posthoc. The registered numbers are those of tag final-scores-v1.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from study import RUNS, Rep, exists, external, few_shot, mean_stats, ours, scores, stats, target_only, zero_shot  # noqa: E402
from ussn import metrics as M                                                                    # noqa: E402
from ussn.scores import SR, macro_auroc                                                          # noqa: E402

OUT, RES = Path("docs/paper/icip2027"), Path("results/final")
SEEDS = (0, 1, 2)
SETS = {"tvar": ("tvar", "tvar_shots"), "rtest": ("rtest", "rtest_shots"), "visa": ("visa_test", "visa_train"),
        "btad": ("btad_test", "btad_train"), "mvtec": ("mvtec_test", "mvtec_train")}


def ranking(reps):
    a = {"auroc": [macro_auroc(r.data) for r in reps], "sr": [SR()(r.data) for r in reps],
         "oracle": [M.per_category_recall(r.data, .05) for r in reps]}
    if reps[0].pixel:
        a |= {k: [r.pixel[i] for r in reps] for i, k in enumerate(("pixauroc", "pixap", "aupro"))}
    return {k: float(np.mean(v)) for k, v in a.items()} | {
        k + "_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in a.items()}


def detectors(ev, shots):
    D = {}
    for z in "SB":
        runs = [f"FINAL-{z}-s{s}" for s in SEEDS]
        for n, h in ((f"abs-{z}", "abs"), (f"cal-{z}", "cal"), (f"ussn-{z}", "U")):
            D[n] = ours(f"FINAL-{z}", runs, ev, h, shots=shots)
    for n, p in (("vfm", "VFM"), ("clip", "CLIP")):
        D[n] = external(p, ev, shots=shots)
    return D


def thresholds(reps):
    """Realised FPR and recall at a frozen 5 % threshold from every available source."""
    return {s: mean_stats([stats(*zero_shot(r, s)) for r in reps])
            for s in ("seen", "cal", "blind") if getattr(reps[0], s) is not None}


def shots_block(reps, ns):
    out = {}
    if reps[0].blind:
        out |= {f"n{k}": mean_stats([stats(*(few_shot(x, k) if k else zero_shot(x, "blind"))) for x in reps]) for k in ns}
        out |= {f"noshrink{k}": mean_stats([stats(*few_shot(x, k, shrink=False)) for x in reps]) for k in (1, 5)}
    out |= {f"target{k}": mean_stats([stats(*target_only(x, k)) for x in reps]) for k in (2, 5, 10, 20)}
    if reps[0].cal:                    # the same rule, calibrated on the 20 held-out products
        out |= {f"cal{k}": mean_stats([stats(*few_shot(x, k, source="cal")) for x in reps]) for k in (1, 5)}
    return out


def confirmatory(D, main="ussn-B", base="abs-B", n=2000):
    a, b = [r.data for r in D[main]], [r.data for r in D[base]]
    out = {"C1": M.bootstrap_diff(a, b, SR(), n=n), "C1_reps": [SR()(x) - SR()(y) for x, y in zip(a, b)],
           "AUROC": M.bootstrap_diff(a, b, macro_auroc, n=n),
           "SR_vs_cal": M.bootstrap_diff(a, [r.data for r in D["cal-B"]], SR(), n=n)}
    out |= c2(D[main], n)
    for ref in ("vfm", "clip"):
        out[f"SR_vs_{ref}"] = M.bootstrap_diff(a, [r.data for r in D[ref]] * len(a), SR(), n=n)
        out[f"AUROC_vs_{ref}"] = M.bootstrap_diff(a, [r.data for r in D[ref]] * len(a), macro_auroc, n=n)
    return out


def c2(reps, n=2000):
    """|macro FPR - 5 %| with the seen-product threshold minus the same with the blind one."""
    rng = np.random.default_rng(0)
    F = {s: np.mean([zero_shot(r, s)[0] for r in reps], 0) for s in ("blind", "seen", "cal")}
    k, out = len(F["seen"]), {}
    dev = lambda ix, s: abs(F[s][ix].mean() - .05) - abs(F["blind"][ix].mean() - .05)   # noqa: E731
    for key, s in (("C2", "seen"), ("C2_heldout", "cal")):
        bs = [dev(rng.integers(0, k, k), s) for _ in range(n)]
        out[key] = (float(dev(np.arange(k), s)), *map(float, np.percentile(bs, [2.5, 97.5])))
    for s, f in F.items():
        bs = [f[rng.integers(0, k, k)].mean() for _ in range(n)]
        out[f"fpr_{s}"] = (float(f.mean()), *map(float, np.percentile(bs, [2.5, 97.5])))
    return out


def compute(part):
    if part in SETS:
        D = detectors(*SETS[part])
        ns = (0, 1, 2, 5, 10, 20) if part == "tvar" else (0, 1, 5, 20)
        res = {n: ranking(d) | thresholds(d) | shots_block(d, ns) for n, d in D.items()}
        if part == "tvar":
            res["tests"] = confirmatory(D)
    elif part == "dev":                    # EXP-G: matched heads on four backbones, 40 development products
        res = {}
        for b in ("wrn50", "dinov2_s", "dinov3_s", "dinov3_b"):
            for h, n in (("abs", "abs"), ("U", "ussn")):
                d = ours(f"EXP-G-{b}", [f"EXP-G-{b}-s{s}" for s in SEEDS], "dev40", h, src="src120", cal=None)
                res[f"{n}-{b}"] = ranking(d) | thresholds(d)
        res["motivation"] = motivation()
    elif part == "posthoc":
        res = {}
        if exists("FINAL-BH_tvar"):
            runs = [f"FINAL-BH-s{s}" for s in SEEDS]
            for src, tag in (("src92_held", "held"), ("src92", "all")):
                d = ours("FINAL-BH", runs, "tvar", "U", src=src)
                res[f"ussn-BH-{tag}"] = ranking(d) | thresholds(d) | c2(d)
        if exists("FINAL-BC_tvar"):           # K heads with ordinary (specimen) cross-validation folds
            d = ours("FINAL-BC", [f"FINAL-BC-s{s}" for s in SEEDS], "tvar", "U", shots="tvar_shots")
            u = ours("FINAL-B", [f"FINAL-B-s{s}" for s in SEEDS], "tvar", "U")
            x, y = [r.data for r in u], [r.data for r in d]
            res["control-B"] = ranking(d) | thresholds(d) | shots_block(d, (0, 1, 5))
            fo, fb = (np.mean([zero_shot(r, "blind")[0] for r in z], 0) for z in (d, u))
            ix = np.random.default_rng(0).integers(0, len(fo), (2000, len(fo)))
            gap = lambda i: abs(fo[i].mean() - .05) - abs(fb[i].mean() - .05)   # noqa: E731
            res["control_gap"] = (float(gap(np.arange(len(fo)))), *map(float, np.percentile([gap(i) for i in ix], [2.5, 97.5])))
            res["ussn-B_vs_control"] = {"sr": M.bootstrap_diff(x, y, SR(), n=1000), "auroc": M.bootstrap_diff(x, y, macro_auroc, n=1000)}
        if exists("CLIPT_tvar"):              # the same 16,000 training images for AnomalyCLIP and our models
            E, C, S = (scores(f"CLIPT_{x}") for x in ("tvar", "cal20_normal60", "src92_normal60"))
            nor = lambda sc, j: {c: v[0] for c, v in sc.data(j).items()}   # noqa: E731
            clip = [Rep(E.data(j), seen=nor(S, j), cal=nor(C, j), pixel=tuple(np.nanmean(np.array(E.pixel[n]), 0)))
                    for j, n in enumerate(E.names)]
            res["match-clip"] = ranking(clip) | thresholds(clip)
            for n, h in (("abs", "abs"), ("ussn", "U")):
                d = ours("MATCH-B", [f"MATCH-B-s{s}" for s in SEEDS], "tvar", h)
                res[f"match-{n}"] = ranking(d) | thresholds(d)
                x, y = [r.data for r in d], [r.data for r in clip]
                res[f"match-{n}_vs_clip"] = {"sr": M.bootstrap_diff(x, y, SR(), n=1000), "auroc": M.bootstrap_diff(x, y, macro_auroc, n=1000)}
        for ev, (e, _) in SETS.items():
            if exists(f"FINAL-W_{e}"):
                d = ours("FINAL-W", [f"FINAL-W-s{s}" for s in SEEDS], e, "abs")
                res[f"abs-W-{ev}"] = ranking(d) | thresholds(d)
                if ev == "tvar":            # what the DINOv3 port and the whole method add to the WideResNet-50 model
                    w = [r.data for r in d]
                    for z in "SB":
                        for n, h in (("abs", "abs"), ("ussn", "U")):
                            x = [r.data for r in ours(f"FINAL-{z}", [f"FINAL-{z}-s{s}" for s in SEEDS], e, h)]
                            res[f"{n}-{z}_vs_W"] = {"sr": M.bootstrap_diff(x, w, SR(), n=1000), "auroc": M.bootstrap_diff(x, w, macro_auroc, n=1000)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{part}.json").write_text(json.dumps(res, indent=1, default=float))
    return part


def motivation(b="dinov3_b"):
    """Seen against blind heads on source products of the development runs (16k images), scored on images left
    out of training and on the 72 products that are not in T_var; offsets against AnomalyVFM."""
    skip = set(json.loads(Path("splits/final_v2.json").read_text())["T_var"])
    S, V, VD, out = scores(f"EXP-G-{b}_src120"), scores("vfm_src120"), scores("vfm_dev40"), []
    lvl = lambda s, sc: {c: s[(sc.category == c) & (sc.label == 0)].mean() for c in sc.cats}   # noqa: E731
    vs, vd = lvl(V.logit[:, 0], V), lvl(VD.logit[:, 0], VD)
    for s in SEEDS:
        run = f"EXP-G-{b}-s{s}"
        fold = json.loads((RUNS / run / "meta.json").read_text())["folds"]
        fo, i = np.array([fold[c] for c in S.category]), np.arange(len(S.category))
        L = S.logit[:, [S.head(run, f"U{j}") for j in range(4)]]
        used = set(Path(f"results/paper_pilot/p1/subsets/rep{s}_n120.txt").read_text().split())
        new = np.array([k not in used for k in S.key])
        r = {}
        for name, x in (("seen", L[i, (fo + 1) % 4]), ("blind", L[i, fo])):
            d = {c: tuple(x[(S.category == c) & new & (S.label == y)] for y in (0, 1)) for c in S.cats if c not in skip}
            d = {c: v for c, v in d.items() if len(v[0]) and len(v[1])}
            r[name + "_sr"], r[name + "_oracle"] = SR()(d), M.per_category_recall(d, .05)
        r["products"] = len(d) / 100
        a = lvl(L[i, fo], S)
        cs = [c for c in vs if c not in skip]
        r["r_source"] = np.corrcoef([a[c] for c in cs], [vs[c] for c in cs])[0, 1]
        D = ours(f"EXP-G-{b}", [run], "dev40", "U", src="src120", cal=None)[0].data
        r["r_dev"] = np.corrcoef([D[c][0].mean() for c in vd], [vd[c] for c in vd])[0, 1]
        out.append(r)
    return {k: float(np.mean([r[k] for r in out])) for k in out[0]}


# --- LaTeX -----------------------------------------------------------------------------------
LABEL = {"clip": r"AnomalyCLIP~\cite{zhou2024anomalyclip}", "vfm": r"AnomalyVFM~\cite{fucka2026anomalyvfm}",
         "abs-W": "SSN head, WideResNet-50", "abs-S": "SSN head, DINOv3-S (ours)", "abs-B": "SSN head, DINOv3-B (ours)",
         "cal-S": r"\quad + calibration losses", "cal-B": r"\quad + calibration losses",
         "ussn-S": r"\quad + blind heads (U-SSN-S)", "ussn-B": r"\quad + blind heads (U-SSN-B)"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def flat(x, pre=""):
    for k, v in x.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        elif isinstance(v, (list, tuple)):
            yield from ((f"{pre}{k}.{i}", u) for i, u in enumerate(v))
        else:
            yield pre + k, v


def render():
    R = {p.stem: json.loads(p.read_text()) for p in RES.glob("*.json") if p.stem != "final_results"}
    post = R.get("posthoc", {})
    T = R["tvar"] | ({"abs-W": post["abs-W-tvar"]} if "abs-W-tvar" in post else {})
    (OUT / "tables").mkdir(exist_ok=True)

    def write(name, rows):
        (OUT / f"tables/{name}.tex").write_text("% generated by analysis/make_paper_assets.py\n" + "\n".join(rows) + "\n")

    rows = []
    for n in ("clip", "vfm", None, "abs-W", None, "abs-S", "cal-S", "ussn-S", None, "abs-B", "cal-B", "ussn-B"):
        if n is None:
            rows.append(r"\midrule")
        elif n in T:
            sd = lambda k: f"{{\\tiny$\\pm${pct(T[n][k + '_sd'])}}}" if T[n][k + "_sd"] else ""   # noqa: E731
            rows.append(f"{LABEL[n]} & " + " & ".join(pct(T[n][k]) + sd(k) for k in ("auroc", "sr", "oracle", "pixap") if k in T[n]) + r" \\")
    write("ranking", [r for i, r in enumerate(rows) if not (r == r"\midrule" and i and rows[i - 1] == r)])

    src = {"seen": "seen products", "held": r"seen products, new images$^\dagger$", "oof": r"specimen cross-validation$^\ddagger$", "cal": "20 held-out products", "blind": "blind scores (ours)"}
    rows = []
    if "ussn-BH-held" in post:          # post hoc: same model trained without 20 % of the normal specimens
        T["ussn-B"]["held"] = post["ussn-BH-held"]["seen"]
    if "control-B" in post:
        T["ussn-B"]["oof"] = post["control-B"]["blind"]
    for n, name in (("ussn-S", "U-SSN-S"), ("ussn-B", "U-SSN-B"), ("vfm", "AnomalyVFM"), ("clip", "AnomalyCLIP")):
        rows += [r"\midrule"] if rows else []
        for i, s in enumerate(x for x in src if x in T[n]):
            m = T[n][s]
            label = src[s] if n.startswith("ussn") or s != "blind" else "92 source products"
            rows.append(f"{name if i == 0 else ''} & {label} & {pct(m['fpr'])} & {pct(m['recall'])} & {pct(m['p90'], 0)} & {pct(m['worst'], 0)} \\\\")
    write("threshold", rows)

    if "match-clip" in post:
        rows = []
        for n, name in (("clip", "AnomalyCLIP, retrained"), ("abs", "SSN head, DINOv3-B (ours)"), ("ussn", "U-SSN-B")):
            m = post[f"match-{n}"]
            rows.append(f"{name} & " + " & ".join(pct(m[k]) + f"{{\\tiny$\\pm${pct(m[k + '_sd'])}}}" for k in ("auroc", "sr", "oracle", "pixap")) + r" \\")
        write("matched", rows)

    f = lambda k: " & ".join((pct(U[k]["fpr"]), pct(U[k]["recall"]), pct(U[k]["worst"], 0))) if k in U else "-- & -- & --"   # noqa: E731
    U = R["tvar"]["ussn-B"]
    U = U | {f"oof{k}": post["control-B"][f"n{k}"] for k in (1, 5)}
    write("fewshot", [f"{name} & {f(k + '1')} & {f(k + '5')} \\\\" for k, name in (
        ("n", "Full rule, blind scores"), ("oof", r"specimen cross-validation$^\ddagger$"), ("noshrink", "without shrinkage"), ("cal", "from 20 held-out products"), ("target", "target images only"))])

    rows = []
    for n, name in (("clip", "AnomalyCLIP"), ("vfm", "AnomalyVFM"), ("abs-W", "SSN head, WideResNet-50"), ("abs-B", "SSN head, DINOv3-B"), ("ussn-B", "U-SSN-B")):
        cells = []
        for ev in ("rtest", "visa", "btad", "mvtec"):
            m = post[f"abs-W-{ev}"] if n == "abs-W" else R[ev][n]
            cells += [pct(m["auroc"]), pct(m["sr"]), f"{pct(m['n5']['fpr'])}/{pct(m['n5']['recall'])}" if "n5" in m else "--"]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("transfer", rows)

    name = {"wrn50": "WideResNet-50", "dinov2_s": "DINOv2 ViT-S", "dinov3_s": "DINOv3 ViT-S", "dinov3_b": "DINOv3 ViT-B"}
    write("backbone", [f"{v} & " + " & ".join(pct(R["dev"][f"abs-{b}"][k]) for k in ("auroc", "sr", "pixap")) + " & "
                       + " & ".join(pct(R["dev"][f"ussn-{b}"][k]) for k in ("auroc", "sr", "pixap")) + r" \\" for b, v in name.items()])

    lines = ["% generated by analysis/make_paper_assets.py; use \\N{key}, values in percent",
             r"\makeatletter\newcommand\N[1]{\ifcsname n@#1\endcsname\csname n@#1\endcsname\else\PackageError{numbers}{unknown key #1}{}\fi}"]
    lines += [f"\\@namedef{{n@{p}.{k}}}{{{pct(v)}}}" for p in sorted(R) if p != "cost" for k, v in flat(R[p])]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n\\makeatother\n")
    if "cost" in R:
        with open(OUT / "numbers.tex", "a") as f:
            f.write("\\makeatletter\n" + "\n".join(f"\\@namedef{{n@cost.{k}}}{{{v:.1f}}}" for k, v in flat(R["cost"]) if not isinstance(v, str)) + "\n\\makeatother\n")
    print("rendered", sorted(R))


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render()
    else:
        parts = sys.argv[2:] or [*SETS, "dev", "posthoc"]
        with ProcessPoolExecutor(3) as ex:
            for p in ex.map(compute, parts):
                print("done", p, flush=True)
