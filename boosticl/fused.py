"""Fused binary model: one preprocessing, two tree types, two in-context heads, leaf correction. No size rule.

margins   S = symmetric trees (0.4.1);  M = mean of S and asymmetric trees, leaves half from each
head 1    0.4.1 head + LeafCorrection on margin `m1`;  head 2: UnifiedLeafICLv2 on margin `m2` ("S", "M" or "SM" = both, averaged)
logit     w * head2 + (1 - w) * head1
"""
from __future__ import annotations

import torch

from . import s23_state as S23, s7_backbone as S7, s7_ta as T
from .asym_trees import fit_asym_gpu
from .leaf_correction import LeafCorrection


class Fused:
    def __init__(self, net1, net2, m1="M", m2="S", w=0.65, parts=False):
        self.net1, self.net2, self.m1, self.m2, self.w, self.parts = net1, net2, m1, m2, w, parts

    def fit(self, x_tv, iscat, y_np, yv_np, cfg, cat, seed=0):
        self.cat = cat
        cap, orig = {}, S7.backbone7

        def keep(*a, **kw):
            cap["bb"] = orig(*a, **kw)
            cap["y"] = a[1]
            return cap["bb"]

        S7.backbone7 = keep
        try:
            st = S23.fit_state(x_tv, iscat, y_np, cfg, cat, {}, yval=yv_np, seed0=seed)
        finally:
            S7.backbone7 = orig
        assert cfg.B == 32 and len(st.trees) == 1
        self.st, bb, n = st, cap["bb"], st.n
        y = cap["y"][:n].float()
        z, b = bb["z"][:n], bb["bins"][:n].long()
        side = {"S": (bb["oof"][:n], bb["leaves"][:n].long())}
        self.asym = None
        if "M" in self.m1 + self.m2:
            p = float(y.mean().clamp(1e-3, 1 - 1e-3))
            pq = p * (1 - p)
            _, oof2, lv2, _, self.asym = fit_asym_gpu(
                bb["bins"], y, n, T=cfg.T, K=4, eta=0.22, B=cfg.B, colfrac=0.40, lam=1.5,
                min_child_h=max(0.02, 16 * pq), gamma=max(0.005, 0.35 * pq), split_rows=16384, keep_trees=64,
                patience=16, check=4, mvs=True, yval=None if yv_np is None else torch.as_tensor(yv_np, device=z.device).float(), seed=seed + 101)
            side["M"] = self._mix(side["S"], (oof2[:n], lv2[:n].long()))
        self.h1 = {}
        for m in self._names(self.m1):
            oof, L = side[m]
            self.h1[m] = (S23.HeadCache(self.net1, z[:, st.cs], b[:, st.cs], y, oof, L, seed=seed),
                          LeafCorrection(z, st.cs, L, oof, y))
        self.h2 = {m: self.net2.fit_cache(z, b, y, side[m][0], side[m][1], seed=seed) for m in self._names(self.m2)}
        return self

    @staticmethod
    def _names(s):
        return list(s)

    @staticmethod
    def _mix(a, b):
        return 0.5 * (a[0] + b[0]), torch.cat([a[1][:, ::2], b[1][:, ::2]], 1)

    @torch.no_grad()
    def predict(self, x_all, seed=0):
        st = self.st
        xq = S23._encode(x_all, st.iscat, st.ytr, st.n, self.cat)[st.n:][:, st.ok]
        out = []
        for s in range(0, xq.shape[0], T.QCH):
            _, zq, qb = S7.quantile_feats(st.xtr, xq[s:s + T.QCH], st.cfg.B, st.cfg.nan_bin)
            f, L = st.trees[0].apply(qb)
            side = {"S": (f, L.long())}
            if self.asym is not None:
                f2, L2 = self.asym.apply(qb)
                side["M"] = self._mix(side["S"], (f2, L2.long()))
            r = {}
            for m, (hc, co) in self.h1.items():
                r["1" + m] = hc(self.net1, zq[:, st.cs], *side[m], co) + co(zq, side[m][1])
            for m, c in self.h2.items():
                r["2" + m] = self.net2.predict_cache(c, zq, qb.long(), *side[m], seed=seed)
            if self.parts:
                r["f" + "S"] = f
                if self.asym is not None:
                    r["fM"] = side["M"][0]
                out.append(torch.stack([r[k].double() for k in sorted(r)]))
                self.names = sorted(r)
                continue
            a = sum(r["1" + m] for m in self.h1) / len(self.h1)
            b = sum(r["2" + m] for m in self.h2) / len(self.h2)
            out.append(self.w * b + (1 - self.w) * a)
        return torch.cat(out, -1)


_NET2 = {}


def load_head2(device: str = "cuda"):
    """UnifiedLeafICLv2 with the shipped weights (one shared, frozen instance per device)."""
    import os
    from .unified_leaf_icl_v2 import UnifiedLeafICLv2
    if device not in _NET2:
        ck = torch.load(os.path.join(os.path.dirname(__file__), "weights", "unified_leaf_icl_v2_stage2.pt"),
                        map_location="cpu", weights_only=True)
        net = UnifiedLeafICLv2(**ck["cfg"]).eval().requires_grad_(False)
        net.load_state_dict(ck["state"])
        net.gmax = 2048
        _NET2[device] = net.to(device)
    return _NET2[device]
