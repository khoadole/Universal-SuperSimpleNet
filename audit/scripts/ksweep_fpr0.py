"""k-sweep recall@FPR0 / matched-FPR tu cac csv cua fp_operating_point_C.py.

PROTOCOL CHUAN (co dinh tu 2026-10-08, research/08 muc 7.1): per-category threshold
= mean + k*pstdev tren anh TOT split train; sweep k buoc 0.05 den 40; recall tai
FPR tong == 0 va cac muc matched-FPR. Cac so "@FPR0" cu hon (0.452/0.477/0.319,
muc 5.5) la grid tho hon — cung xep hang, khac thang.

  python audit/scripts/ksweep_fpr0.py audit/out/mvtec_scores_C_x74_ep4.csv [...]
"""
import csv
import statistics as st
import sys

import numpy as np


def ksweep(f, ks):
    cal, test = {}, {}
    for r in csv.DictReader(open(f)):
        c = float(r["C"])
        cat = r["category"]
        if r["split"] == "train":
            cal.setdefault(cat, []).append(c)
        elif r["split"] == "test":
            test.setdefault(cat, []).append((int(r["label"]), c))
    stats = {c: (st.mean(v), st.pstdev(v)) for c, v in cal.items()}
    out = []
    for k in ks:
        tp = fn = fp = tn = 0
        for cat, rows in test.items():
            thr = stats[cat][0] + k * stats[cat][1]
            for lab, c in rows:
                p = c > thr
                if lab:
                    tp += p; fn += not p
                else:
                    fp += p; tn += not p
        out.append((k, fp / (fp + tn), tp / (tp + fn)))
    return out


if __name__ == "__main__":
    ks = np.arange(0, 40.001, 0.05)
    for f in sys.argv[1:]:
        s = ksweep(f, ks)
        r0 = max((r for k, fp, r in s if fp == 0), default=0)
        line = f"{f.split('_C_')[-1][:-4]:>22}: @FPR0 {r0:.3f}"
        for tgt in (0.002, 0.005, 0.01):
            line += f"  @{tgt:.1%} {max((r for k, fp, r in s if fp <= tgt), default=0):.3f}"
        print(line)
