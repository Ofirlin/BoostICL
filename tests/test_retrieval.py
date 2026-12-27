"""Exact agreement uses one vote per distinct retained tree, independently per query."""
import pickle

import numpy as np
import pytest
import torch

from boosticl import BoostICLClassifier
from boosticl.s23_state import HeadCache


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,q", [(1, 2), (17, 3), (64, 513), (16391, 7)])
def test_agreement_rank(device, n, q):
    g = torch.Generator().manual_seed(5)
    support = torch.randint(64, (n, 3), generator=g, device="cpu").to(device)
    query = torch.randint(64, (q, 3), generator=g, device="cpu").to(device)
    # Include a repeated tree and an unused slot. First query has no matches.
    support[:, 0].clamp_max_(62)
    query[0, 0] = 63
    support[:, 1:].clamp_max_(62)
    query[0, 1:] = 63
    cache = HeadCache.__new__(HeadCache)
    cache.n = n
    cache.Ltr = support[:, [0, 1, 0, 2, 2]]
    cache.index_agreement(torch.tensor([4, 2, 4, -1, 7]))
    leaves = query[:, [0, 1, 0, 2, 2]]
    ids = cache.ctx(None, leaves)
    scores = (query[:, None] == support[None]).sum(-1)
    expected = scores.argsort(dim=1, descending=True, stable=True)[:, torch.arange(64, device=device) % n]
    assert ids.shape == (q, 64) and ids.device == support.device
    assert torch.equal(ids, expected)
    assert torch.equal(ids[-1:], cache.ctx(None, leaves[-1:]))
    assert torch.equal(ids.flip(0), cache.ctx(None, leaves.flip(0)))
    assert ids[0].unique().numel() == min(n, 64)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("classes", [2, 3])
def test_public_retrieval(device, classes):
    x = np.random.default_rng(3).normal(size=(208, 5)).astype("float32")
    y = np.arange(192) % classes
    opts = dict(device=device, early_stopping=False, rounds_binary=8, n_jobs=2)
    default = BoostICLClassifier(**opts).fit(x[:192], y)
    native = BoostICLClassifier(**opts, retrieval="native").fit(x[:192], y)
    exact = BoostICLClassifier(**opts).set_params(retrieval="exact_agreement").fit(x[:192], y)
    assert exact.get_params()["retrieval"] == "exact_agreement"
    q = x[192:]
    np.testing.assert_allclose(default.predict_proba(q), native.predict_proba(q), atol=1e-6)
    heads = exact.state_.heads
    for head in (heads if classes == 2 else [h for row in heads for h in row]):
        assert head.agreement_support.device.type == device
    p = exact.predict_proba(q)
    assert p.shape == (len(q), classes)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    # As in test_pretrained_temperature, the GPU head can round differently by batch shape.
    # The selector itself must match exactly, including singleton queries (tested above).
    batch_atol = 2e-3 if device == "cuda" else 1e-5
    np.testing.assert_allclose(p[:1], exact.predict_proba(q[:1]), rtol=0, atol=batch_atol)
    np.testing.assert_allclose(p[::-1], exact.predict_proba(q[::-1].copy()), rtol=0, atol=batch_atol)
    np.testing.assert_allclose(p, pickle.loads(pickle.dumps(exact)).predict_proba(q), atol=1e-5)
    if device == "cuda":
        exact.to("cpu")
        assert all(h.agreement_support.dtype == torch.float32 for h in (heads if classes == 2 else heads[0]))
        np.testing.assert_allclose(p, exact.to("cuda").predict_proba(q), atol=1e-5)


@pytest.mark.parametrize("opts", [dict(head=False), dict(head_max_rows=64)])
def test_disabled_head(opts):
    x = np.random.default_rng(2).normal(size=(128, 4))
    y = np.arange(128) % 2
    model = BoostICLClassifier(**opts, retrieval="exact_agreement", rounds_binary=8, early_stopping=False)
    model.fit(x, y)
    assert not model.state_.heads
    assert np.isfinite(model.predict_proba(x[:2])).all()


def test_invalid_retrieval():
    with pytest.raises(ValueError, match="retrieval"):
        BoostICLClassifier(retrieval="other").fit([[1], [2]], [0, 1])


def test_small_support_public_api():
    x = np.random.default_rng(7).normal(size=(31, 4))
    model = BoostICLClassifier(retrieval="exact_agreement", early_stopping=False, rounds_binary=8)
    model.fit(x, np.arange(31) % 2)
    assert np.isfinite(model.predict_proba(x[:2])).all()
