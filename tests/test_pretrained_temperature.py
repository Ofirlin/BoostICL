"""temperature="pretrained" (opt-in, multiclass). python -m pytest tests/test_pretrained_temperature.py"""
import pickle

import numpy as np
import pytest

from boosticl import BoostICLClassifier


def data(n, d, classes, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] + rng.normal(scale=0.5, size=n)
    return X, np.digitize(z, np.quantile(z, np.linspace(0, 1, classes + 1)[1:-1]))


def test_off_by_default():
    assert BoostICLClassifier().temperature == 1.0


@pytest.mark.parametrize("n_bags", [1, 2])
def test_multiclass(n_bags):
    X, y = data(1_500, 8, 4)
    base = BoostICLClassifier(n_jobs=8, n_bags=n_bags).fit(X[:1_000], y[:1_000])
    m = BoostICLClassifier(n_jobs=8, n_bags=n_bags, temperature="pretrained").fit(X[:1_000], y[:1_000])
    q = X[1_000:]
    assert 0.3 < m.temperature_ < 6 and m.temperature_ != 1.0
    assert np.array_equal(m.decision_function(q), base.decision_function(q))  # only the temperature differs
    p = m.predict_proba(q)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    assert np.array_equal(m.predict(q), base.predict(q))
    # does not depend on the other test rows, up to the head's half-precision rounding on a GPU
    assert np.allclose(m.predict_proba(q[:7]), p[:7], rtol=0, atol=2e-3)
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(q), p)


def test_binary_is_unchanged():
    X, y = data(1_000, 8, 2)
    a = BoostICLClassifier(n_jobs=8).fit(X, y).predict_proba(X[:200])
    b = BoostICLClassifier(n_jobs=8, temperature="pretrained").fit(X, y).predict_proba(X[:200])
    assert np.array_equal(a, b)


def test_needs_the_head():
    X, y = data(500, 8, 3)
    with pytest.raises(ValueError, match="needs the head"):
        BoostICLClassifier(n_jobs=8, head=False, temperature="pretrained").fit(X, y)
