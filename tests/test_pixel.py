import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from ussn.score import RES, PixelAcc


def test_histogram_metrics_match_exact():
    torch.manual_seed(0)
    acc, P, L = PixelAcc(1, "cpu"), [], []
    for i in range(3):
        lab = torch.zeros(1, RES, RES, dtype=torch.int32)
        lab[0, 20:40 + 10 * i, 30:60], lab[0, 100:110, 100:140] = 1, 2
        p = torch.sigmoid(torch.randn(1, 1, RES, RES) + 1.5 * (lab > 0))
        acc.accumulate(p, lab, [0])
        P.append(p.flatten().numpy()), L.append(lab.numpy()[0])
    y, p = np.concatenate([x.ravel() > 0 for x in L]), np.concatenate(P)
    au, ap, pro = acc.result()[0]
    assert abs(au - roc_auc_score(y, p)) < 1e-3 and abs(ap - average_precision_score(y, p)) < 2e-3
    # brute-force AUPRO at 0.3
    thr = np.quantile(p[~y], np.linspace(0.7, 1, 400))[::-1]
    fpr = np.array([(p[~y] > t).mean() for t in thr])
    pros = []
    for t in thr:
        v = []
        for m, q in zip(L, P):
            comp, k = ndimage.label(m > 0)
            v += [((q.reshape(RES, RES) > t) & (comp == j)).sum() / (comp == j).sum() for j in range(1, k + 1)]
        pros.append(np.mean(v))
    assert abs(pro - np.trapezoid(pros, fpr) / 0.3) < 5e-3
