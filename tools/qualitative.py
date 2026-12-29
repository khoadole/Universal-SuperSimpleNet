"""Qualitative figure of U-SSN-B on locked products. Images are chosen by rule, not by hand: the image of
the group with the median score. The output contains dataset images (CC BY-NC-SA 4.0) and is not tracked.

    python tools/qualitative.py docs/paper/icip2027/figures/qualitative.pdf
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "analysis")]
from study import RUNS, ours, pooled_threshold, scores   # noqa: E402
from ussn import manifests                                # noqa: E402
from ussn.data import ManifestDataset                     # noqa: E402
from ussn.gpu import log_gpu                              # noqa: E402
from ussn.heads import Backbone, load_heads               # noqa: E402

RUN = "FINAL-B-s0"
# product, label, column title: best AUROC, large negative offset, largest positive offset, lowest AUROC
PICK = [("side_press_switch", 1, "best AUROC"), ("ceramic_wave_filter", 1, "lowest scores"),
        ("boost_converter_module", 0, "highest scores"), ("jam_jar_model", 1, "worst AUROC")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 7, "pdf.fonttype": 42})

E = scores("FINAL-B_tvar")
key = np.load(RUNS / "scores/FINAL-B_tvar.npz")["key"]
s = E.logit[:, [E.head(RUN, f"U{i}") for i in range(4)]].mean(1)
t0 = pooled_threshold(ours("FINAL-B", [RUN], "tvar", "U")[0].blind, 0.05)
items = {i["key"]: i for i in manifests.get("tvar")}
sel = []
for c, y, _ in PICK:
    ix = np.where((E.category == c) & (E.label == y))[0]
    sel.append(ix[np.argsort(s[ix])[len(ix) // 2]])
ds, start = ManifestDataset([items[key[i]] for i in sel], train=False), time.time()
bb = Backbone("dinov3_b").cuda()
heads, _ = load_heads(RUNS / RUN / "heads.pt", bb.dim, names=[f"U{i}" for i in range(4)])
fig, ax = plt.subplots(2, len(sel), figsize=(3.39, 1.95), gridspec_kw={"wspace": 0.04, "hspace": 0.04})
with torch.no_grad():
    for j, (i, (c, y, title)) in enumerate(zip(sel, PICK)):
        x, m, _, _ = ds[j]
        f = bb(x[None].cuda())[64]
        with torch.autocast("cuda", dtype=torch.float16):
            o = [h(f, None) for h in heads]
        a = torch.sigmoid(torch.stack([q[0].float() for q in o]).mean(0))
        a = torch.nn.functional.interpolate(a, size=(512, 512), mode="bilinear")[0, 0].cpu().numpy()
        v = float(torch.stack([q[1].float() for q in o]).mean())
        assert abs(v - s[i]) < 0.05, (v, s[i])          # the figure shows the scored model
        rgb = x.numpy().transpose(1, 2, 0)
        rgb = np.clip(rgb * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406], 0, 1)
        ax[0, j].imshow(rgb)
        ax[1, j].imshow(rgb.mean(2), cmap="gray")
        ax[1, j].imshow(a, cmap="inferno", vmin=0, vmax=1, alpha=0.65)
        if y:
            ax[0, j].contour(m.numpy(), [0.5], colors="#00E5FF", linewidths=0.8)
        ax[0, j].set_title(title, fontsize=6.5, pad=2)
        ax[1, j].set_xlabel(("defect" if y else "normal") + f", {v:+.2f}\n" + ("flagged" if v > t0 else "passed"), fontsize=6.5, labelpad=2)
        print(c, y, round(v, 3), "t0", round(float(t0), 3))
for q in ax.flat:
    q.set_xticks([]), q.set_yticks([])
log_gpu("qualitative", "eval", time.time() - start)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.01, dpi=200)
