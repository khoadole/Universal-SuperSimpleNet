"""Second-stage readout: map statistics + logit of a head -> one comparable image score.

Trained on source categories only. `evidence` are the statistics saved by ussn.score, whose
meaning does not depend on which fold head produced them, so rows from heads that were blind
to the image's category (out-of-fold) can be mixed. CPU only.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def evidence(sc, j, contrast=True):
    """(N, D) evidence of head j: logit, map order statistics and within-map contrasts."""
    s = sc.stats[:, j]
    ix = {n: i for i, n in enumerate(sc.stat_names)}
    cols = [sc.logit[:, j]] + [s[:, i] for i in range(s.shape[1])]
    if contrast:
        med = s[:, ix["median"]]
        cols += [s[:, ix["max"]] - med, s[:, ix["top16"]] - med, (s[:, ix["top16"]] - s[:, ix["mean"]]) / (s[:, ix["std"]] + 1e-3)]
    return np.stack(cols, 1).astype(np.float32)


def pick(rows_by_head, which):
    """Row i from rows_by_head[which[i]]."""
    out = np.empty_like(rows_by_head[0])
    for k, r in enumerate(rows_by_head):
        out[which == k] = r[which == k]
    return out


class Readout(nn.Module):
    def __init__(self, dim, hidden=0, ctx_dim=0, ctx_hidden=32):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.f = nn.Linear(dim, 1) if not hidden else nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.ctx = None
        if ctx_dim:   # appearance-conditioned offset from the frozen image descriptor
            self.register_buffer("cmu", torch.zeros(ctx_dim))
            self.register_buffer("csd", torch.ones(ctx_dim))
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Linear(ctx_hidden, 1))

    def forward(self, e, c=None):
        s = self.f((e - self.mu) / self.sd)[:, 0]
        if self.ctx is not None:
            s = s - self.ctx((c - self.cmu) / self.csd)[:, 0]
        return s


def fit(e, y, cat, ctx=None, hidden=0, wd=1e-3, steps=1500, lr=1e-2, tail_w=0.0, tail_q=0.05,
        focal=0.0, seed=0, ctx_wd=1e-1, val=None):
    """Category- and class-balanced logistic fit on one shared scale.

    tail_w > 0 adds a group tail term: for every category, the mean of its top `tail_q`
    normal scores is pushed below the shared tail level (CVaR of the per-category tails)."""
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    E, Y = torch.tensor(e), torch.tensor(y, dtype=torch.float32)
    _, ci = np.unique(cat, return_inverse=True)
    ci = torch.tensor(ci)
    n_cat = int(ci.max()) + 1
    key = ci * 2 + Y.long()
    cnt = torch.bincount(key, minlength=2 * n_cat).float()
    w = 1.0 / cnt[key]
    w = w / w.sum()
    C = None if ctx is None else torch.tensor(ctx)
    m = Readout(E.shape[1], hidden, 0 if C is None else C.shape[1])
    m.mu.copy_((E * w[:, None]).sum(0))
    m.sd.copy_((((E - m.mu) ** 2) * w[:, None]).sum(0).sqrt() + 1e-6)
    if C is not None:
        m.cmu.copy_(C.mean(0)), m.csd.copy_(C.std(0) + 1e-6)
    groups = [{"params": m.f.parameters(), "weight_decay": wd}]
    if m.ctx is not None:
        groups.append({"params": m.ctx.parameters(), "weight_decay": ctx_wd})
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    normal = [torch.where((ci == c) & (Y == 0))[0] for c in range(n_cat)]
    for _ in range(steps):
        opt.zero_grad()
        s = m(E, C)
        l = F.binary_cross_entropy_with_logits(s, Y, reduction="none")
        if focal:
            p = torch.sigmoid(s)
            l = l * (1 - (p * Y + (1 - p) * (1 - Y))) ** focal
        loss = (l * w).sum()
        if tail_w:
            t = torch.stack([s[i].topk(max(1, int(round(tail_q * len(i))))).values.mean() for i in normal])
            loss = loss + tail_w * F.softplus(t - t.mean().detach()).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
    return m.eval()


@torch.no_grad()
def apply(m, e, ctx=None):
    return m(torch.tensor(e), None if ctx is None else torch.tensor(ctx)).numpy()
