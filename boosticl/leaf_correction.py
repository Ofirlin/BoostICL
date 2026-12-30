"""Leaf correction (binary, single step after the trees, nothing pretrained): LeafCorrection.

1. Half of the head's 64 context rows are replaced by the query's nearest training rows (k-means index, distance
   weighted by each column's correlation with the target).
2. A Newton step is read from cells (k-means cluster, leaf). The clusters never see the target; the step size is
   chosen on the training rows by leave-one-out, from the trees' out-of-fold logits.
"""
from __future__ import annotations

import torch

from .s5_model import _hash_unif
from .s70_engines import sum_by


def _corr_weights(z, y, floor=0.05):
    zc = z - z.mean(0, keepdim=True)
    yc = y - y.mean()
    c = (zc * yc[:, None]).sum(0).abs() / (zc.square().sum(0).sqrt() * yc.square().sum().sqrt()).clamp_min(1e-6)
    w = (c + floor).sqrt()
    return w / w.square().mean().sqrt().clamp_min(1e-6)


def _clean(z):
    return torch.nan_to_num(z, nan=0.0).clamp(-5.0, 5.0)


def _weights(z, y):
    """(clipped scores * weights, weights)"""
    zc = _clean(z)
    w = _corr_weights(zc, y)
    return zc * w[None, :], w


def _dist(a, c):
    return a.square().sum(1, keepdim=True) + c.square().sum(1)[None, :] - 2.0 * (a @ c.T)


def _kmeans(s, cen, steps):
    K = cen.shape[0]
    for _ in range(steps):
        a = _dist(s, cen).argmin(1)
        cnt = torch.bincount(a, minlength=K)
        new = sum_by(cen, a, s) / cnt.clamp_min(1).float()[:, None]
        cen = torch.where((cnt == 0)[:, None], cen, new)
    return cen


class _Moves:
    def to(self, dev):
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(dev))
            elif isinstance(v, list) and v and torch.is_tensor(v[0]):
                setattr(self, k, [t.to(dev) for t in v])
        return self


class NearRows(_Moves):
    """Approximate nearest training rows: up to ``cand`` rows of each of the two nearest clusters, then the closest."""

    def __init__(self, z, y, cand=64, seed=707):
        dev, n = z.device, z.shape[0]
        self.n, self.cand, self.s0 = n, cand, seed + 919
        self.zw, self.w = _weights(z, y)
        self.zw = self.zw.contiguous()
        self.cen = None
        if n <= 2 * cand:
            return
        K = max(4, min(128, n // 32))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ns = min(n, 8192)
        s = self.zw[torch.randperm(n, generator=gen)[:ns].to(dev)]
        self.cen = _kmeans(s, s[torch.randperm(ns, generator=gen)[:K].to(dev)].clone(), 5)
        cl = _dist(self.zw, self.cen).argmin(1)
        self.order = torch.argsort(cl, stable=True)
        self.counts = torch.bincount(cl, minlength=K)
        self.starts = torch.cumsum(self.counts, 0) - self.counts

    def __call__(self, zq, k, chunk=4096):
        """zq [Q,D] -> training row ids [Q,k]"""
        out = []
        for s in range(0, zq.shape[0], chunk):
            q = _clean(zq[s:s + chunk]) * self.w[None, :]
            if self.cen is None:  # small table: exact
                kk = min(k, self.n)
                i = _dist(q, self.zw).topk(kk, dim=1, largest=False).indices
                out.append(i if kk == k else i[:, torch.arange(k, device=i.device) % kk])
                continue
            near = _dist(q, self.cen).topk(2, dim=1, largest=False).indices
            c, st = self.counts[near], self.starts[near]
            u, ur = _hash_unif(near, self.s0, self.cand)
            pos = st[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
            i = torch.where(c[..., None] > 0, self.order[pos.clamp_max(self.n - 1)], (ur * self.n).long())
            i = i.view(q.shape[0], 2 * self.cand).sort(dim=1).values
            d = (self.zw[i.reshape(-1)].view(q.shape[0], -1, q.shape[1]) - q[:, None, :]).square().sum(-1)
            d[:, 1:].masked_fill_(i[:, 1:] == i[:, :-1], 1e12)  # a row drawn twice counts once
            out.append(i.gather(1, d.topk(k, dim=1, largest=False).indices))
        return torch.cat(out)


class LeafCorrection(_Moves):
    P, K, KAPPA = 8, 32, 4.0  # partitions, clusters of each, shrinkage

    def __init__(self, z, cs, Ltr, oof, y, seed=505, chunk=1 << 17):
        """z [n,D] normal scores, cs head columns, Ltr [n,M] leaf ids, oof [n] out-of-fold logits, y [n] 0/1 (training
        rows only)."""
        y = y.float()
        dev, (n, D), M = z.device, z.shape, Ltr.shape[1]
        self.near = NearRows(z[:, cs], y)
        zw, self.w = _weights(z, y)
        K = min(self.K, max(4, n // 16))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        sub_d, ns = max(1, min(D, max(4, D // 2))), min(n, 4096)
        rows = torch.randperm(n, generator=gen)[:ns].to(dev)
        self.cols, self.cens = [], []
        for _ in range(self.P):
            cols = torch.randperm(D, generator=gen)[:sub_d].to(dev)
            s = zw[rows][:, cols]
            self.cens.append(_kmeans(s, s[torch.randperm(ns, generator=gen)[:K].to(dev)].clone(), 4))
            self.cols.append(cols)
        self.part = torch.arange(M, device=dev) % self.P
        self.off = torch.arange(M, device=dev) * (K * 64)
        p = torch.sigmoid(oof.float())
        r, h = y - p, p * (1 - p)
        G, H = torch.zeros(M * K * 64, device=dev), torch.zeros(M * K * 64, device=dev)
        keys = []
        for s in range(0, n, chunk):
            k = self._key(zw[s:s + chunk], Ltr[s:s + chunk])
            G += sum_by(G, k.flatten(), r[s:s + chunk, None].expand_as(k).flatten())
            H += sum_by(H, k.flatten(), h[s:s + chunk, None].expand_as(k).flatten())
            keys.append(k if n <= 4 * chunk else None)
        num = den = 0.0
        for j, s in enumerate(range(0, n, chunk)):
            k = keys[j] if keys[j] is not None else self._key(zw[s:s + chunk], Ltr[s:s + chunk])
            rs, hs = r[s:s + chunk], h[s:s + chunk]
            d = ((G[k] - rs[:, None]) / (self.KAPPA + H[k] - hs[:, None])).mean(1)
            num, den = num + (rs * d).sum(), den + (hs * d.square()).sum()
        self.D = G / (self.KAPPA + H) * (num / (den + 2.0)).clamp(0.0, 4.0)

    def _key(self, zw, L):
        cl = torch.stack([_dist(zw[:, c], cen).argmin(1) for c, cen in zip(self.cols, self.cens)], 1)
        return cl[:, self.part] * 64 + L.long() + self.off

    def context(self, ctx, zq):
        """Keep the first half of the leaf-sampled context rows; the other half are the nearest rows."""
        k = ctx.shape[1] // 2
        return torch.cat([ctx[:, :ctx.shape[1] - k], self.near(zq, k)], 1)

    def __call__(self, zq, Lq):
        return self.D[self._key(_clean(zq) * self.w[None, :], Lq)].mean(1)

    def to(self, dev):
        self.near.to(dev)
        return super().to(dev)
