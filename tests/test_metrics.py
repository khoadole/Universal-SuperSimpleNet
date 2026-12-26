import numpy as np
from sklearn.metrics import roc_auc_score

from ussn import metrics as M


def fake(seed=0, shift=0.0, n_cat=8):
    r = np.random.default_rng(seed)
    return {f"c{i}": (r.normal(shift * i, 1, 100 + 13 * i), r.normal(shift * i + 2, 1, 300)) for i in range(n_cat)}


def test_auroc_matches_sklearn_with_ties():
    r = np.random.default_rng(1)
    p, n = r.integers(0, 8, 200), r.integers(0, 6, 150)
    y = np.r_[np.ones(200), np.zeros(150)]
    assert abs(M.auroc(p, n) - roc_auc_score(y, np.r_[p, n])) < 1e-12


def test_shared_threshold_controls_macro_fpr():
    d = fake(shift=0.3)
    for a in (0.01, 0.05, 0.1):
        f, _ = M.rates(d, M.shared_threshold(d, a))
        assert f.mean() <= a + 1e-12
        assert f.mean() > a - 0.01  # and is not needlessly conservative


def test_constant_scores_raise_no_false_alarm():
    d = {"a": (np.zeros(50), np.zeros(50)), "b": (np.zeros(20), np.ones(20))}
    f, r = M.rates(d, M.shared_threshold(d, 0.05))
    assert f.max() == 0 and list(r) == [0, 1]


def test_offsets_hurt_shared_but_not_per_category_recall():
    a, b = fake(shift=0.0), fake(shift=1.0)
    assert abs(M.per_category_recall(a, .05) - M.per_category_recall(b, .05)) < 0.02
    assert M.matched_recall(b, .05) < M.matched_recall(a, .05) - 0.2


def test_monotone_transform_invariance():
    d = fake(shift=0.5)
    e = {c: tuple(1 / (1 + np.exp(-x)) for x in v) for c, v in d.items()}
    assert M.summary(d).keys() == M.summary(e).keys()
    for k in ("macro_auroc", "SR@05", "worst_cat_fpr", "oracle_cat_R@05"):
        assert abs(M.summary(d)[k] - M.summary(e)[k]) < 1e-9


def test_bootstrap_of_identical_runs_is_zero():
    d = fake()
    assert M.bootstrap_diff([d], [d], lambda x: M.matched_recall(x, .05), n=20) == (0, 0, 0)
