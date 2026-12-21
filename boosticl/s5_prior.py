"""S5 revised synthetic prior (binary): oblique / linear / smooth / rotated-manifold / local-interaction targets with
heterogeneous noise, on varied marginals with correlations, discretisation, categorical codes and missingness.

sample_table(rng, N) -> (x [N,C] float32 with NaN, y [N] int64 in {0,1}, info dict)
"""
from __future__ import annotations

import numpy as np


def _marginal(rng, z):
    """map a standard-normal column to a random marginal."""
    k = rng.integers(8)
    if k == 0:
        return z
    if k == 1:
        return np.exp(z * rng.uniform(0.3, 1.2))                    # lognormal
    if k == 2:
        from scipy.special import ndtr
        return ndtr(z)                                               # uniform
    if k == 3:
        return np.sign(z) * np.abs(z) ** rng.uniform(1.5, 3)         # heavy-ish tails
    if k == 4:
        return np.floor(np.exp(z * 0.7 + rng.uniform(0, 2)))         # count-like
    if k == 5:
        q = rng.integers(2, 8)
        return np.digitize(z, np.sort(rng.normal(size=q - 1)))      # ordinal
    if k == 6:
        return z + rng.choice([-1.5, 1.5]) * (rng.random(z.shape) < rng.uniform(0.1, 0.5))  # bimodal
    return np.tanh(z * rng.uniform(0.5, 2))


def _design(rng, N, C):
    kind = rng.choice(["indep", "factor", "manifold"], p=[0.3, 0.4, 0.3])
    lat = None
    if kind == "indep":
        Z = rng.normal(size=(N, C))
    elif kind == "factor":
        k = rng.integers(1, max(2, C // 2) + 1)
        A = rng.normal(size=(k, C)) * rng.uniform(0.3, 1.5)
        Z = rng.normal(size=(N, k)) @ A + rng.normal(size=(N, C))
        Z /= Z.std(0, keepdims=True) + 1e-9
    else:  # rotated low-dimensional manifold + ambient noise
        k = rng.integers(1, 5)
        lat = rng.normal(size=(N, k))
        basis = [lat, np.sin(lat * rng.uniform(0.5, 2)), lat ** 2 - 1, np.tanh(2 * lat)]
        Phi = np.concatenate([basis[i] for i in rng.choice(4, size=rng.integers(2, 5), replace=False)], 1)
        Q, _ = np.linalg.qr(rng.normal(size=(max(C, Phi.shape[1]), max(C, Phi.shape[1]))))
        Z = (Phi @ rng.normal(size=(Phi.shape[1], C))) @ Q[:C, :C] + rng.uniform(0.05, 0.5) * rng.normal(size=(N, C))
        Z /= Z.std(0, keepdims=True) + 1e-9
    return Z, lat, kind


def _std(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def _target(rng, X, lat):
    """X [N,d] relevant standardized features -> logit (unit std) and the list of components used."""
    N, d = X.shape
    comps = rng.choice(["linear", "oblique", "smooth", "local", "interact", "manifold"],
                       size=rng.integers(1, 3), replace=False,
                       p=[0.2, 0.2, 0.15, 0.2, 0.15, 0.1])
    out = np.zeros(N)
    used = []
    for c in comps:
        if c == "manifold" and lat is None:
            c = "oblique"
        if c == "linear":
            w = rng.normal(size=d) * (rng.random(d) < rng.uniform(0.3, 1.0))
            v = X @ w if np.any(w) else X[:, 0]
        elif c == "oblique":
            v = np.zeros(N)
            for _ in range(rng.integers(1, 5)):
                a = rng.normal(size=d)
                s = _std(X @ a)
                g = rng.integers(5)
                v += rng.normal() * [np.tanh(2 * s), np.sin(1.5 * s), np.maximum(s - rng.normal(), 0), np.abs(s), s ** 2][g]
        elif c == "smooth":
            m = rng.integers(2, 12)
            ell = rng.uniform(0.5, 2.5)
            W = rng.normal(size=(d, m)) / ell
            v = np.cos(X @ W + rng.uniform(0, 2 * np.pi, m)) @ rng.normal(size=m)
        elif c == "local":
            k = rng.integers(2, 9)
            cen = X[rng.choice(N, k, replace=False)]
            dist = ((X[:, None, :] - cen[None]) ** 2).sum(-1)
            reg = dist.argmin(1)
            W = rng.normal(size=(k, d)) * (rng.random((k, d)) < 0.6)
            v = (X * W[reg]).sum(1) + rng.normal(size=k)[reg] * rng.uniform(0, 1.5)
        elif c == "interact":
            v = np.zeros(N)
            for _ in range(rng.integers(1, 4)):
                i, j = rng.integers(d), rng.integers(d)
                if rng.random() < 0.5:
                    v += rng.normal() * X[:, i] * X[:, j]
                else:
                    v += rng.normal() * (X[:, i] > rng.normal()) * X[:, j]
        else:  # manifold: target is a smooth function of the latent coordinates
            L = (lat - lat.mean(0)) / (lat.std(0) + 1e-9)
            W = rng.normal(size=(L.shape[1], 4))
            v = np.sin(L @ W) @ rng.normal(size=4) + L @ rng.normal(size=L.shape[1])
        out += rng.uniform(0.3, 1.0) * _std(v)
        used.append(c)
    return _std(out), used


def sample_table(rng, N):
    C = int(np.exp(rng.uniform(np.log(2), np.log(64))))
    Z, lat, design = _design(rng, N, C)
    d = int(rng.integers(1, min(C, 12) + 1))
    rel = rng.choice(C, d, replace=False)
    logit, comps = _target(rng, Z[:, rel], lat)
    scale = np.exp(rng.uniform(np.log(1.5), np.log(16)))
    noise = "homo"
    if rng.random() < 0.4:  # heterogeneous noise: signal strength varies over the input space
        a = _std(Z @ rng.normal(size=C))
        scale = scale * np.exp(rng.uniform(0.5, 1.5) * np.tanh(a))
        noise = "hetero"
    s = scale * logit
    pi = rng.uniform(0.08, 0.92)
    s = s - np.quantile(s, 1 - pi)
    y = (rng.random(N) < 1 / (1 + np.exp(-s))).astype(np.int64)
    if rng.random() < 0.15:  # region-dependent label flips
        flip = rng.random(N) < 0.15 * (_std(Z @ rng.normal(size=C)) > rng.normal())
        y = np.where(flip, 1 - y, y)
    X = np.stack([_marginal(rng, Z[:, j]) for j in range(C)], 1).astype(np.float64)
    for j in range(C):
        if rng.random() < 0.1:  # nominal categorical: quantize then permute the codes
            q = int(rng.integers(3, 12))
            codes = np.digitize(Z[:, j], np.sort(rng.normal(size=q - 1)))
            X[:, j] = rng.permutation(q)[codes]
    if rng.random() < 0.3:
        for j in range(C):
            if rng.random() < 0.4:
                rate = rng.uniform(0.01, 0.25)
                m = rng.random(N) < rate if rng.random() < 0.5 else (_std(Z[:, j]) > np.quantile(_std(Z[:, j]), 1 - rate))
                X[m, j] = np.nan
    perm = rng.permutation(C)
    return X[:, perm].astype(np.float32), y, dict(C=C, d=d, design=str(design), comps=comps, noise=noise)
