import numpy as np

from ussn.calibrate import ProductPrior, replay_threshold


def products(n, tau, sigma, m=60, seed=0, spread=0.0):
    r = np.random.default_rng(seed)
    b, s = r.normal(0, tau, n), sigma * np.exp(r.normal(0, spread, n))
    return {f"p{i}": r.normal(b[i], s[i], m) for i in range(n)}


def test_prior_recovers_variances():
    p = ProductPrior.fit(products(3000, 0.5, 0.2))
    assert abs(p.tau2 ** .5 - 0.5) < 0.02 and abs(p.sigma2 ** .5 - 0.2) < 0.01 and abs(p.mu) < 0.03


def test_zero_shot_is_the_plain_pooled_quantile():
    d = products(50, 0.3, 0.2, 200)
    t = replay_threshold(d, ProductPrior.fit(d), 0, 0.05)
    assert 0.045 < np.mean([(v > t).mean() for v in d.values()]) <= 0.05 + 1e-9


def test_fpr_transfers_to_new_products_and_shots_tame_the_worst():
    src, new = products(3000, 0.4, 0.2, seed=1, spread=.3), products(3000, 0.4, 0.2, seed=2, spread=.3)
    prior, worst = ProductPrior.fit(src), []
    for k in (0, 1, 5, 20):
        t = replay_threshold(src, prior, k, 0.05, draws=5)
        f = [(prior.correct(v[k:], v[:k]) > t).mean() for v in new.values()]
        assert abs(np.mean(f) - 0.05) < 0.012
        worst.append(np.quantile(f, .99))
    assert worst[0] > worst[1] > worst[2] > worst[3]


def test_shrinkage_limits():
    p = ProductPrior(0.0, 1.0, 1.0, 3.0, 2.0)
    assert p.adapt([]) == (0.0, 1.0)
    assert abs(p.adapt([2.0])[0] - 1.0) < 1e-9 and p.adapt([2.0] * 1000)[0] > 1.99
    r = np.random.default_rng(0)
    assert abs(p.adapt(r.normal(0, 2, 5000))[1] - 2) < 0.1          # scale is learned with many images
    assert ProductPrior(0.0, 0.0, 1.0, 3.0, 2.0).adapt([5.0])[0] == 0
