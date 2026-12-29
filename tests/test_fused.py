"""mode="fused" (opt-in, binary, CUDA). python -m pytest tests/test_fused.py"""
import numpy as np
import pytest
import torch

from boosticl import BoostICLClassifier


def data(n, d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] + rng.normal(scale=0.5, size=n)
    return X, (z > np.median(z)).astype(int)


def test_off_by_default():
    assert BoostICLClassifier().mode == "default"


def test_bad_mode_and_cpu_refused():
    X, y = data(200, 4)
    with pytest.raises(ValueError):
        BoostICLClassifier(mode="fast").fit(X, y)
    with pytest.raises(ValueError):
        BoostICLClassifier(mode="fused", device="cpu").fit(X, y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_binary_gpu():
    X, y = data(3_000, 8)
    m = BoostICLClassifier(mode="fused", n_jobs=8).fit(X[:2_000], y[:2_000])
    p = m.predict_proba(X[2_000:])
    assert p.shape == (1_000, 2) and np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    assert m.fused_ is not None and m.rounds_ >= 1
    assert ((p[:, 1] > 0.5) == y[2_000:]).mean() > 0.8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_multiclass_uses_default_path():
    X, y = data(1_500, 6)
    y = y + (X[:, 3] > 0.7)
    a = BoostICLClassifier(n_jobs=8).fit(X[:1_000], y[:1_000]).predict_proba(X[1_000:])
    b = BoostICLClassifier(mode="fused", n_jobs=8).fit(X[:1_000], y[:1_000]).predict_proba(X[1_000:])
    assert np.array_equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_no_validation_rows():
    X, y = data(1_500, 6)
    m = BoostICLClassifier(mode="fused", early_stopping=False, n_jobs=8).fit(X[:1_000], y[:1_000])
    assert np.isfinite(m.predict_proba(X[1_000:])).all()
