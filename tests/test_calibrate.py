import numpy as np

from ussn import metrics as M
from ussn.calibrate import OffsetPrior, replay_threshold


def products(n, tau, sigma, m=200, seed=0, shift=0.0):
    r = np.random.default_rng(seed)
    b = r.normal(0, tau, n)
    return {f"p{i}": r.normal(shift + b[i], sigma, m) for i in range(n)}


def test_prior_recovers_variances():
    p = OffsetPrior.fit(products(3000, 0.5, 0.2, 50))
    assert abs(p.tau2 ** .5 - 0.5) < 0.02 and abs(p.sigma2 ** .5 - 0.2) < 0.01 and abs(p.mu) < 0.03


def test_zero_shot_is_the_plain_pooled_quantile():
    d = products(50, 0.3, 0.2)
    t = replay_threshold(d, OffsetPrior.fit(d), 0, 0.05)
    f = np.mean([(v > t).mean() for v in d.values()])
    assert 0.045 < f <= 0.05 + 1e-9


def test_fpr_transfers_to_new_products_and_shots_tame_the_worst():
    src, new = products(3000, 0.4, 0.2, 60, seed=1), products(3000, 0.4, 0.2, 60, seed=2)
    prior, worst = OffsetPrior.fit(src), []
    r = np.random.default_rng(3)
    for k in (0, 1, 5):
        t = replay_threshold(src, prior, k, 0.05, draws=5)
        f = [(v[k:] - prior.offset(v[:k]) > t).mean() for v in new.values()]
        assert abs(np.mean(f) - 0.05) < 0.012
        worst.append(np.quantile(f, .99))
    assert worst[0] > worst[1] > worst[2]


def test_shrinkage_limits():
    p = OffsetPrior(0.0, 1.0, 1.0)
    assert p.offset([]) == 0 and abs(p.offset([2.0]) - 1.0) < 1e-9 and p.offset([2.0] * 1000) > 1.99
    assert OffsetPrior(0.0, 0.0, 1.0).offset([5.0]) == 0
