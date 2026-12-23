"""The 0.4.1 one-configuration defaults and ``fit(time_limit=...)``. Runs on the CPU (a GPU is used when present).
python -m pytest tests/test_one_model.py"""
import numpy as np
import pytest

from boosticl import BoostICLClassifier, FitTimeExceeded


def data(n, d, classes=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] + rng.normal(scale=0.5, size=n)
    return X, np.digitize(z, np.quantile(z, np.linspace(0, 1, classes + 1)[1:-1]))


@pytest.mark.parametrize("n", [2_000, 45_000])
def test_head_and_rounds_do_not_depend_on_rows(n):
    X, y = data(n, 8)
    m = BoostICLClassifier(n_jobs=8).fit(X, y)
    assert m.network_ is not None  # the head is on at every size
    assert not m.joint_leaf_
    assert m.planned_rounds(n) == 768 and 1 <= m.rounds_ <= 768
    assert m.holdout_rows_ == round(0.1 * n)  # no validation rows given: 10% held out for early stopping
    p = m.predict_proba(X[:500])
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


def test_multiclass_softmax():
    X, y = data(3_000, 8, classes=4)
    m = BoostICLClassifier(n_jobs=8).fit(X, y)
    assert m.temperature_ == 1.0 and m.rounds_ == 64  # plain softmax, every round
    z = m.decision_function(X[:100])
    e = np.exp(z - z.max(1, keepdims=True))
    assert np.allclose(m.predict_proba(X[:100]), e / e.sum(1, keepdims=True))


def test_validation_rows_stop_the_rounds():
    X, y = data(4_000, 8, seed=1)
    m = BoostICLClassifier(n_jobs=8).fit(X[:3_000], y[:3_000], X_val=X[3_000:], y_val=y[3_000:])
    assert m.holdout_rows_ == 0 and 1 <= m.rounds_ < 768
    r = BoostICLClassifier(n_jobs=8, rounds_binary=int(round(m.rounds_)), early_stopping=False).fit(X, y)
    assert r.rounds_ == int(round(m.rounds_)) and r.holdout_rows_ == 0  # the refit on all rows


def test_time_limit():
    X, y = data(3_000, 8)
    m = BoostICLClassifier(n_jobs=8)
    with pytest.raises(FitTimeExceeded):
        m.fit(X, y, time_limit=1e-3)
    assert not hasattr(m, "state_")  # nothing was fitted
    m.fit(X, y, time_limit=3600)
    assert m.estimate_fit_seconds(3_000, 8) * 1.5 < 3600
