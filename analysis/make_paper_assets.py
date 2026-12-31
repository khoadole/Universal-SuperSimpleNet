"""Rebuild every table and number of the paper from saved score files.

    python analysis/make_paper_assets.py compute [part ...]   # scores -> results/final/<part>.json
    python analysis/make_paper_assets.py render               # json -> docs/paper/unified/{numbers.tex,tables/}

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

OUT, RES = Path("docs/paper/unified"), Path("results/final")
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
    R = {p.stem: json.loads(p.read_text()) for p in RES.glob("*.json")}
    post, T = R["posthoc"], R["tvar"]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        (OUT / f"tables/{name}.tex").write_text("% generated by analysis/make_paper_assets.py\n" + "\n".join(rows) + "\n")

    def cells(m, keys):
        return " & ".join(pct(m[k]) + (f"{{\\tiny$\\pm${pct(m[k + '_sd'])}}}" if m[k + "_sd"] else "") for k in keys)

    keys, block = ("auroc", "sr", "oracle", "pixap"), lambda t: rf"\midrule\multicolumn{{5}}{{@{{}}l}}{{\emph{{{t}}}}}\\"   # noqa: E731
    rows = [r"\multicolumn{5}{@{}l}{\emph{Released weights, no Variety image in training}}\\"]
    rows += [f"{n} & {cells(m, keys)} \\\\" for n, m in ((r"AnomalyCLIP~\cite{zhou2024anomalyclip} (MVTec AD)", T["clip"]),
                                                        (r"AnomalyVFM~\cite{fucka2026anomalyvfm} (synthetic)", T["vfm"]))]
    rows += [block(r"Masks of 92 products, the same 16{,}000 images")]
    rows += [f"{n} & {cells(post[k], keys)} \\\\" for n, k in (("AnomalyCLIP, retrained", "match-clip"), ("UniSSN-B", "match-abs"),
                                                              (r"\quad + product-blind calibration", "match-ussn"))]
    rows += [block(r"Masks of 92 products, all 113{,}000 images")]
    rows += [f"{n} & {cells(m, keys)} \\\\" for n, m in (
        ("WideResNet-50 features, same head", post["abs-W-tvar"]),
        ("UniSSN-S", T["abs-S"]), (r"\quad + calibration losses", T["cal-S"]), (r"\quad\quad + product-blind heads", T["ussn-S"]),
        ("UniSSN-B", T["abs-B"]), (r"\quad + calibration losses", T["cal-B"]), (r"\quad\quad + product-blind heads", T["ussn-B"]))]
    write("ranking", rows)

    f = lambda m: " & ".join((pct(m["fpr"]), pct(m["recall"]), pct(m["p90"], 0), pct(m["worst"], 0)))   # noqa: E731
    B, C = T["ussn-B"], post["control-B"]
    write("threshold", [f"{n} & {f(m)} \\\\" for n, m in (
        ("training images of seen products", B["seen"]), (r"new images of seen products$^\dagger$", post["ussn-BH-held"]["seen"]),
        (r"cross-validation over images$^\dagger$", C["blind"]), ("20 held-out products", B["cal"]), ("product-blind calibration", B["blind"]))]
        + [r"\midrule"] + [f"{n} & {f(m)} \\\\" for n, m in (("UniSSN-S, product-blind calibration", T["ussn-S"]["blind"]), ("AnomalyVFM, 92 source products", T["vfm"]["blind"]))])

    g = lambda m: " & ".join((pct(m["fpr"]), pct(m["recall"]), pct(m["worst"], 0))) if m else "-- & -- & --"   # noqa: E731
    write("fewshot", [f"{n} & {g(a)} & {g(b)} \\\\" for n, a, b in (
        ("full rule, blind scores", B["n1"], B["n5"]), (r"cross-validation over images$^\dagger$", C["n1"], C["n5"]),
        ("no shrinkage", B["noshrink1"], B["noshrink5"]), ("20 held-out products", B["cal1"], B["cal5"]),
        ("target images only", None, B["target5"]))])

    rows = []
    for n, name in (("clip", "AnomalyCLIP"), ("vfm", "AnomalyVFM"), ("abs-W", "WideResNet-50, same head"), ("abs-B", "UniSSN-B"),
                    ("ussn-B", r"\quad + product-blind calibration")):
        c = []
        for ev in ("tvar", "rtest", "visa", "btad", "mvtec"):
            m = post[f"abs-W-{ev}"] if n == "abs-W" else R[ev][n]
            c += [pct(m["auroc"]), pct(m["sr"])]
        rows.append(f"{name} & " + " & ".join(c) + r" \\")
    write("transfer", rows)

    keys = ("auroc", "sr", "sd_normal", "pixap")
    h = lambda m: " & ".join(pct(m[k]) if k in m else "--" for k in keys)   # noqa: E731
    F, rows = {k: R[f"factors_{k}"] for k in ("backbone", "products", "images", "readout")}, []
    for title, d in (
            ("Backbone", (("WideResNet-50", F["backbone"]["wrn50"]), ("DINOv2 ViT-S", F["backbone"]["dinov2_s"]),
                          ("DINOv3 ViT-S", F["backbone"]["dinov3_s"]), ("DINOv3 ViT-B", F["backbone"]["dinov3_b"]))),
            ("Products at 16{,}000 images", (("15", F["products"]["n15"]), ("60", F["products"]["n60"]), ("120", F["products"]["n120"]))),
            (r"Images from 92 products$^\ddagger$", (("16{,}000", F["images"]["k16"]), ("113{,}000", F["images"]["k113"]))),
            ("Score readout and losses", (("absolute", F["readout"]["abs"]), (r"absolute, cal.\ losses", F["readout"]["abs_cal"]),
                                          ("contrast", F["readout"]["con"]), (r"contrast, cal.\ losses", F["readout"]["con_cal"]))),
            ("Head grid", ((r"$64{\times}64$", F["readout"]["abs"]), (r"$32{\times}32$", F["readout"]["abs32"])))):
        rows += ([r"\midrule"] if rows else []) + [rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}}\\"]
        rows += [rf"\quad {n} & {h(m)} \\" for n, m in d]
    write("factors", rows)

    lines = ["% generated by analysis/make_paper_assets.py; use \\N{key}, values in percent",
             r"\makeatletter\newcommand\N[1]{\ifcsname n@#1\endcsname\csname n@#1\endcsname\else\PackageError{numbers}{unknown key #1}{}\fi}"]
    lines += [f"\\@namedef{{n@{p}.{k}}}{{{pct(v) if p != 'cost' else format(v, '.1f')}}}"
              for p in sorted(R) for k, v in flat(R[p]) if not isinstance(v, str)]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n\\makeatother\n")
    print("rendered", sorted(R))


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render()
    else:
        parts = sys.argv[2:] or [*SETS, "dev", "posthoc"]
        with ProcessPoolExecutor(3) as ex:
            for p in ex.map(compute, parts):
                print("done", p, flush=True)
