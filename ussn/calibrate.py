"""Thresholds for a product the detector never saw, from zero or a few of its normal images.

Everything is estimated on source products scored by heads that were blind to them. The score
of a normal image of product c is s = mu + b_c + e with offset b_c ~ (0, tau^2) and noise
e ~ (0, s_c^2), where 1 / s_c^2 follows a Gamma law across products. Given n normal images,
both are shrunk towards what the source products suggest,
    b_hat  = tau^2 / (tau^2 + sigma^2 / n) * (mean_n - mu)
    s2_hat = posterior mean of s_c^2 (n >= 2),
and the decision is z = (s - mu - b_hat) / s_hat * sigma > t_n. t_n is the (1 - alpha) quantile
of z when the same n-image procedure is replayed on the source products. n = 0 is one shared
threshold without target data.
"""
from dataclasses import dataclass

import numpy as np

from ussn.metrics import weighted_quantile


@dataclass
class ProductPrior:
    mu: float
    tau2: float      # between-product variance of the mean normal score
    sigma2: float    # mean within-product variance
    a: float         # inverse-gamma prior of the within-product variance
    b: float

    @staticmethod
    def fit(normals):
        """Method of moments on {product: normal scores}, products weighted equally."""
        m = np.array([v.mean() for v in normals.values()])
        s2 = np.array([v.var(ddof=1) for v in normals.values()])
        n = np.array([len(v) for v in normals.values()])
        sig = s2.mean()
        a = sig ** 2 / max(s2.var(), 1e-12) + 2
        return ProductPrior(float(m.mean()), float(max(m.var(ddof=1) - (s2 / n).mean(), 0.0)), float(sig),
                            float(a), float(sig * (a - 1)))

    def adapt(self, shots, scale=True, shrink=True):
        """(offset, relative scale) of a product from its normal scores."""
        n = len(shots)
        if n == 0:
            return 0.0, 1.0
        shots = np.asarray(shots, float)
        w = self.tau2 / (self.tau2 + self.sigma2 / n + 1e-12) if shrink else 1.0
        off = w * (shots.mean() - self.mu)
        if not scale or n < 2:
            return off, 1.0
        ss = ((shots - shots.mean()) ** 2).sum()
        return off, float(np.sqrt((self.b + ss / 2) / (self.a + (n - 1) / 2 - 1) / self.sigma2))

    def correct(self, s, shots, **kw):
        off, sc = self.adapt(shots, **kw)
        return (np.asarray(s) - self.mu - off) / sc + self.mu


def replay_threshold(normals, prior, n, alpha, draws=20, seed=0, **kw):
    """Shared threshold for corrected scores, by replaying the n-image procedure on source."""
    rng = np.random.default_rng(seed)
    v, w = [], []
    for x in normals.values():
        for _ in range(draws if n else 1):
            p = rng.permutation(x)
            v.append(prior.correct(p[n:], p[:n], **kw))
            w.append(np.full(len(p) - n, 1.0 / (len(p) - n)))
    return weighted_quantile(np.concatenate(v), np.concatenate(w), 1 - alpha)
