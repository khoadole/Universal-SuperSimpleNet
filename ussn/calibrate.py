"""Thresholds for a product the detector never saw, from zero or a few of its normal images.

Everything is estimated on source products scored by heads that were blind to them. The score
of a new product is s = mu + b + e, with a product offset b ~ (0, tau^2) and image noise
e ~ (0, sigma^2). With K normal images the offset estimate is shrunk towards zero,
    b_hat = tau^2 / (tau^2 + sigma^2 / K) * (mean_K - mu),
and the decision is s - b_hat > t_K. t_K is the (1 - alpha) quantile of the corrected scores
when the same K-shot procedure is replayed on the source products. K = 0 is one shared
threshold with no target data.
"""
from dataclasses import dataclass

import numpy as np

from ussn.metrics import weighted_quantile


@dataclass
class OffsetPrior:
    mu: float
    tau2: float
    sigma2: float

    @staticmethod
    def fit(normals):
        """Method of moments on {product: normal scores}, products weighted equally."""
        m = np.array([v.mean() for v in normals.values()])
        s2 = np.array([v.var(ddof=1) for v in normals.values()])
        n = np.array([len(v) for v in normals.values()])
        return OffsetPrior(float(m.mean()), float(max(m.var(ddof=1) - (s2 / n).mean(), 0.0)), float(s2.mean()))

    def offset(self, shots):
        k = len(shots)
        if k == 0:
            return 0.0
        return self.tau2 / (self.tau2 + self.sigma2 / k + 1e-12) * (float(np.mean(shots)) - self.mu)


def replay_threshold(normals, prior, k, alpha, draws=20, seed=0):
    """Shared threshold for corrected scores, by replaying the K-shot procedure on source."""
    rng = np.random.default_rng(seed)
    v, w = [], []
    for x in normals.values():
        for _ in range(draws if k else 1):
            p = rng.permutation(x)
            rest = p[k:] - prior.offset(p[:k])
            v.append(rest)
            w.append(np.full(len(rest), 1.0 / len(rest)))
    return weighted_quantile(np.concatenate(v), np.concatenate(w), 1 - alpha)
