"""Second-stage readouts on out-of-fold vs in-sample evidence (CPU, no new training)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ussn import metrics as M                                    # noqa: E402
from ussn.readout import apply, evidence, fit, pick              # noqa: E402
from ussn.scores import Scores, SR, compare, table               # noqa: E402

RUNS = Path(os.environ["USSN_RUNS"])


class Bank:
    """Fold heads of one replicate with source and development evidence."""

    def __init__(self, src, dev, run, prefix="F", k=4):
        meta = json.loads((RUNS / run / "meta.json").read_text())
        self.src, self.dev, self.run, self.k = src, dev, run, k
        self.fold = np.array([meta["folds"][c] for c in src.category])
        hs = [src.head(run, f"{prefix}{i}") for i in range(k)]
        self.src_ev = [evidence(src, h) for h in hs]
        self.dev_heads = [dev.head(run, f"{prefix}{i}") for i in range(k)]
        self.dev_ev = [evidence(dev, h) for h in self.dev_heads]
        self.oof = pick(self.src_ev, self.fold)                  # head never saw the category
        self.seen = pick(self.src_ev, (self.fold + 1) % k)       # same detectors, category seen

    def dev_score(self, m, ctx=None):
        return np.mean([apply(m, e, ctx) for e in self.dev_ev], 0)

    def cv(self, which="oof", **kw):
        """Readout predictions on source, each fold predicted by a readout fitted on the others."""
        e = getattr(self, which)
        out = np.zeros(len(e), np.float32)
        for f in range(self.k):
            tr = self.fold != f
            m = fit(e[tr], self.src.label[tr], self.src.category[tr], **kw)
            out[~tr] = apply(m, self.oof[~tr])
        return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "EXP-B"
    runs = sys.argv[2:] or [f"{tag}-s{i}" for i in range(3)]
    src, dev = Scores(RUNS / f"scores/{tag}_src120.npz"), Scores(RUNS / f"scores/{tag}_dev40.npz")
    banks = [Bank(src, dev, r) for r in runs]

    print("== Source categories: seen vs never seen by the scoring head (fold heads, raw logit)")
    rows = {"seen": [src.data(b.seen[:, 0]) for b in banks], "out-of-fold": [src.data(b.oof[:, 0]) for b in banks]}
    print(table(rows)[0])
    rows = {"single fold head": [dev.data(b.dev_heads[0]) for b in banks],
            "fold ensemble": [dev.data(np.mean([dev.logit[:, h] for h in b.dev_heads], 0)) for b in banks]}
    for n in ("B0g_abs", "B1g_con_cal", "B2g_con", "B3g_abs_cal"):
        rows[n] = [dev.data(dev.head(r, n)) for r in runs]
    for lab, which, kw in (("readout OOF lin", "oof", {}), ("readout seen lin", "seen", {}),
                           ("readout OOF mlp", "oof", {"hidden": 16}), ("readout seen mlp", "seen", {"hidden": 16}),
                           ("readout OOF tail", "oof", {"tail_w": 1.0})):
        rows[lab] = [dev.data(b.dev_score(fit(getattr(b, which), src.label, src.category, **kw))) for b in banks]
    print("== Development categories")
    print(table(rows)[0])
    for a in ("readout OOF lin", "readout OOF mlp", "readout OOF tail"):
        print(compare(rows[a], rows["fold ensemble"], f"{a} - fold ensemble"))
    print(compare(rows["readout OOF lin"], rows["readout seen lin"], "OOF - seen (lin)"))
    print(compare(rows["fold ensemble"], rows["B0g_abs"], "fold ensemble - B0g"))


if __name__ == "__main__":
    main()
