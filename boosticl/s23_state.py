"""S23: reusable fitted BoostICL state (binary).

fit_state(x_tr, iscat, ytr, cfg, cat, models) runs the S7 pipeline on the TRAIN ROWS ONLY, once:
categorical encoding, column mask, quantile reference, the boosted trees (splits + leaf values per round, recorded
by s7_backbone rec=...), the head column selection and the head's train-side tensors (feature tokens, train-row
embeddings, leaf index of the context sampler).
predict_state(st, x_all, n) scores the query rows x_all[n:] from the stored state: re-encode (target encoding
needs the train rows, cheap), bin the queries against the train quantiles, walk the stored trees, run the head on
the queries only.

Equivalent to s7_ta.predict(x_all, ...) up to float rounding because (i) S22 made the binning train-only, (ii) the
trees never look at query rows, (iii) with ctx_hash every query's context draw depends only on its own leaves.
Only the D-rank head with ctx_hash (harness c17-c21) is supported.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

if __package__:  # installed package (boosticl.s23_state)
    from . import s7_backbone as S7
    from . import s7_ta as T
    from .s5_model import _hash_unif
else:  # flat research scripts
    import s7_backbone as S7
    import s7_ta as T
    from s5_model import _hash_unif

DEPTH, NLEAF = S7.DEPTH, S7.NLEAF


def _encode(x_np, iscat, ytr, n, cat):
    if T._GPU_CAT:
        return T.apply_cat_gpu(x_np, iscat, ytr.astype(np.float64), n, cat)
    return torch.from_numpy(T.apply_cat(x_np, iscat, ytr.astype(np.float64), n, cat)).to(T.DEV)


# --------------------------------------------------------------------------------------------- trees
class Trees:
    """One boosting chain: rounds [R] of K oblivious trees, f0, eta, t_best rounds used for the logit, and the tree
    behind each of the keep_trees leaf slots (the head's leaf ids), with fit()'s cyclic fill of empty slots."""

    def __init__(self, col, thr, val, f0, t_best, t_done, cfg):
        self.col, self.thr, self.val = col, thr, val  # [R,K,DEPTH] long, [R,K,DEPTH] long, [R,K,NLEAF]
        self.f0, self.tb, self.eta, self.K = float(f0), int(t_best), float(cfg.eta), int(cfg.K)
        if getattr(cfg, "keep_all", False):  # S28: the head's trees are spread over the rounds actually used
            self.slot = S7.keep_sel(self.tb, self.K, cfg.keep_trees)
            self.col, self.thr, self.val = col[:self.tb], thr[:self.tb], val[:self.tb]
            return
        TK = cfg.T * cfg.K
        stride = max(1, TK // cfg.keep_trees)
        keep = [ti for i, ti in enumerate(range(0, TK, stride)) if i < cfg.keep_trees]
        tree = [ti if ti < t_done * cfg.K else -1 for ti in keep] + [-1] * (cfg.keep_trees - len(keep))
        have = [i for i, t in enumerate(tree) if t >= 0]
        miss = [i for i, t in enumerate(tree) if t < 0]
        if have:
            for j, i in enumerate(miss):
                tree[i] = tree[have[j % len(have)]]
        self.slot = torch.tensor(tree, dtype=torch.long)

    def to(self, dev):
        self.col, self.thr, self.val = self.col.to(dev), self.thr.to(dev), self.val.to(dev)
        return self

    def apply(self, qbins):
        """qbins [Q,D] (cfg.B bins) -> (logit [Q], leaves [Q,keep_trees] uint8)."""
        R, K = self.col.shape[:2]
        Q = qbins.shape[0]
        dev = qbins.device
        bT = qbins.T.contiguous()
        cols, thr = self.col.view(R * K, DEPTH), self.thr.view(R * K, DEPTH)
        node = torch.zeros(R * K, Q, dtype=torch.long, device=dev)
        for lv in range(DEPTH):
            node = node * 2 + (bT[cols[:, lv]] > thr[:, lv, None]).long()
        nu = self.tb * K  # S30: the tb rounds behind the logit in one gather (was a Python loop over rounds)
        f = torch.gather(self.val[:self.tb].reshape(nu, NLEAF), 1, node[:nu]).sum(0).mul_(self.eta / self.K).add_(self.f0)
        slot = self.slot.to(dev)
        lv = torch.where(slot[:, None] >= 0, node[slot.clamp_min(0)], 0).T.to(torch.uint8)
        return f, lv


# --------------------------------------------------------------------------------------------- head
class HeadCache:
    """Train-side part of HyperBoost.forward (arm D: global + local, part=boost, ctx_hash) for one bag/seed."""
    agreement_cols = None

    def to(self, dev):
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                if name == "agreement_support":
                    dtype = torch.float16 if torch.device(dev).type == "cuda" else torch.float32
                    value = value.to(device=dev, dtype=dtype)
                else:
                    value = value.to(dev)
                setattr(self, name, value)
        return self

    def index_agreement(self, slots):
        # Early stopping can fill multiple slots with the same tree. Count it once.
        seen, cols = set(), []
        for j, tree in enumerate(slots.tolist()):
            if tree >= 0 and tree not in seen:
                seen.add(tree)
                cols.append(j)
        self.agreement_cols = torch.tensor(cols, device=self.Ltr.device, dtype=torch.long)
        self.agreement_offsets = NLEAF * torch.arange(len(cols), device=self.Ltr.device)
        self.agreement_support = self._encode_agreement(self.Ltr)

    def _encode_agreement(self, leaves):
        # Separate one-hot block per tree. Dot products count identical categorical leaf IDs.
        indices = leaves[:, self.agreement_cols].long() + self.agreement_offsets
        dtype = torch.float16 if leaves.is_cuda else torch.float32
        out = torch.zeros((len(leaves), NLEAF * len(self.agreement_cols)), device=leaves.device, dtype=dtype)
        return out.scatter_(1, indices, 1)

    def _agreement_ctx(self, leaves):
        n, t = self.n, len(self.agreement_cols)
        # Each distance owns n keys. Unique keys also settle ties at the block boundary.
        dtype = torch.int32 if (t + 1) * n <= 2**31 else torch.int64
        ids = torch.arange(n, device=leaves.device, dtype=dtype)
        query = self._encode_agreement(leaves)
        best = None
        for start in range(0, n, 16384):
            stop = start + 16384
            matches = query @ self.agreement_support[start:stop].T
            keys = (t - matches.to(dtype)).mul_(n).add_(ids[start:stop])
            if best is not None:
                keys = torch.cat((best, keys), dim=1)
            best = keys.topk(min(n, 64), dim=1, largest=False, sorted=True).values
        ranked = best.remainder(n).long()
        if n < 64:
            ranked = ranked[:, torch.arange(64, device=leaves.device) % n]
        return ranked

    def __init__(self, m, zt, bt, y, oof, Ltr, seed, chunk=8192):
        assert getattr(m, "ctx_hash", False) and m.use == ("global", "local") and m.part == "boost"
        n = zt.shape[0]
        self.n = n
        p = torch.sigmoid(oof)
        self.y, self.b, self.r, self.h = y, oof, y - p, p * (1 - p)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        self.e, self.c = m.feature_tokens(zt, bt, y, n, self.r, self.h, oof)
        self.g = m.col_gate(self.e) if m.fgate else None
        self.hr = torch.cat([m.row_embed(zt[s:s + chunk], oof[s:s + chunk], self.e, self.c, self.g)
                             for s in range(0, n, chunk)])  # [n,H]
        self.Ltr = Ltr  # [n,keep_trees] long
        Tn = Ltr.shape[1]
        dev = Ltr.device
        # sample_ctx's train-side half (same generator draws, same order)
        self.tsel = torch.randperm(Tn, generator=gen)[: m.trees].to(dev)
        R = len(self.tsel)
        key = Ltr[:, self.tsel] + torch.arange(R, device=dev) * 64
        flat = key.T.flatten()
        self.order = torch.argsort(flat, stable=True) % n
        self.counts = torch.bincount(flat, minlength=R * 64)
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.s0 = int(torch.randint(0, 2 ** 30, (1,), generator=gen))

    def ctx(self, m, Lq):
        if self.agreement_cols is not None:
            return torch.cat([self._agreement_ctx(q) for q in Lq.split(512)])
        R = len(self.tsel)
        kq = Lq[:, self.tsel] + torch.arange(R, device=Lq.device) * 64
        c, s = self.counts[kq], self.starts[kq]
        u, ur = _hash_unif(kq, self.s0, m.per_tree)
        pos = s[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
        idx = self.order[pos.clamp_max(self.order.numel() - 1)]
        rnd = (ur * self.n).long()
        idx = torch.where(c[..., None] > 0, idx, rnd)
        return idx.view(Lq.shape[0], R * m.per_tree)

    def __call__(self, m, zq, fq, Lq):
        """zq [Q,Ch] normal scores of the head columns, fq [Q] backbone logit, Lq [Q,keep_trees] long -> logit [Q]."""
        Q = zq.shape[0]
        ctx = self.ctx(m, Lq)  # [Q,Kc] train rows
        hq = m.row_embed(zq, fq, self.e, self.c, self.g)
        delta = torch.zeros(Q, device=zq.device)
        out_g = m.ghead(hq).squeeze(-1)
        Kc = ctx.shape[1]
        hk = m.rproj(self.hr[ctx.flatten()]).view(Q, Kc, m.d)
        q = m.rproj(hq)
        share = (self.Ltr[ctx] == Lq[:, None, :]).float().mean(-1)
        y, r, b, h = self.y, self.r, self.b, self.h
        aux = torch.stack([y[ctx] * 2 - 1, r[ctx] * 2, b[ctx] / 4, h[ctx] * 4, share * 2 - 1], -1)
        kv = m.ctx_in(torch.cat([hk, hk - q[:, None], aux], -1))
        dh = m.d // m.heads
        for blk in m.xattn:
            qq = blk["q"](blk["lnq"](q)).view(-1, m.heads, 1, dh)
            k_, v_ = blk["kv"](blk["lnk"](kv)).view(-1, Kc, 2, m.heads, dh).permute(2, 0, 3, 1, 4)
            att = torch.nn.functional.scaled_dot_product_attention(qq, k_, v_).reshape(-1, m.d)
            q = q + blk["o"](att)
            q = q + blk["ff"](blk["lnf"](q))
        out_l = m.lhead(q).squeeze(-1)
        delta = delta + out_g
        delta = delta + out_l
        return fq + m.gate * delta


# --------------------------------------------------------------------------------------------- joint-leaf (S45-S47)
class JointLeaf:
    """Training-free pairwise-leaf Newton step on top of one bag's trees (opt-in, binary; S45 code, S47-tested).

    The distinct kept trees (at most keep_trees = 64) are paired along one random cycle (seed 251). A row's cell in a
    pair is (leaf_a, leaf_b), 64 x 64 cells. From the trees' out-of-fold logits on the training rows, each cell holds
    D = sum r / (1 + sum h), r = y - p, h = p (1 - p). A query's update is the mean of D over the pairs, scaled by
    alpha = clip(sum r d_ / (sum h d_^2 + 1), 0, 6), where d_ is each training row's update with its own r, h removed
    (leave-one-out: no validation rows). alpha = 0 switches the correction off on tables where it does not help."""

    def __init__(self, Ltr, oof, y, slot, seed=251, chunk=1 << 17):
        """Ltr [n,keep_trees] leaf ids, oof [n] out-of-fold logits, y [n] 0/1, slot [keep_trees] tree of each slot."""
        seen, pos = set(), []
        for i, t in enumerate(slot.tolist()):
            if t >= 0 and t not in seen:
                seen.add(t); pos.append(i)
        dev = Ltr.device
        self.pos = torch.tensor(pos, dtype=torch.long, device=dev)
        M = len(pos)
        self.alpha, self.D, self.tp = 0.0, None, None
        if M < 2:
            return
        o = np.random.default_rng(seed).permutation(M)
        self.tp = torch.tensor([[o[i], o[(i + 1) % M]] for i in range(M)], dtype=torch.long, device=dev)
        self.off = torch.arange(M, device=dev) * 4096
        p = torch.sigmoid(oof.float())
        r, h = y.float() - p, p * (1 - p)
        G = torch.zeros(M * 4096, device=dev)
        H = torch.zeros(M * 4096, device=dev)
        n = Ltr.shape[0]
        for s in range(0, n, chunk):
            ids = self.key(Ltr[s:s + chunk]); f = ids.flatten()
            G.index_add_(0, f, r[s:s + chunk, None].expand_as(ids).flatten())
            H.index_add_(0, f, h[s:s + chunk, None].expand_as(ids).flatten())
        self.D = G / (1.0 + H)
        num = den = 0.0
        for s in range(0, n, chunk):
            ids, rs, hs = self.key(Ltr[s:s + chunk]), r[s:s + chunk, None], h[s:s + chunk, None]
            dm = ((G[ids] - rs) / (1.0 + H[ids] - hs)).mean(1)
            num = num + (r[s:s + chunk] * dm).sum()
            den = den + (h[s:s + chunk] * dm * dm).sum()
        self.alpha = float((num / (den + 1.0)).clamp(0.0, 6.0))

    def key(self, L):
        L = L[:, self.pos].long()
        return L[:, self.tp[:, 0]] * 64 + L[:, self.tp[:, 1]] + self.off

    def __call__(self, Lq):
        """Lq [Q,keep_trees] leaf ids -> logit update [Q] (alpha already applied)."""
        if self.D is None or self.alpha == 0.0:
            return torch.zeros(Lq.shape[0], device=Lq.device)
        return self.D[self.key(Lq)].mean(1) * self.alpha

    def to(self, dev):
        for k in ("pos", "tp", "off", "D"):
            v = getattr(self, k, None)
            if torch.is_tensor(v):
                setattr(self, k, v.to(dev))
        return self


# --------------------------------------------------------------------------------------------- fit / predict
@dataclasses.dataclass
class State:
    iscat: np.ndarray
    ytr: np.ndarray
    n: int
    cfg: object
    cat: str
    ok: torch.Tensor
    xtr: torch.Tensor  # encoded train rows (masked columns) -> quantile reference
    cs: object  # head columns
    trees: list
    heads: list  # HeadCache per bag ([] = trees only)
    joints: list = dataclasses.field(default_factory=list)  # JointLeaf per bag ([] = off)

    def to(self, dev):
        """Move every tensor (for pickling to CPU and back)."""
        mv = lambda t: t.to(dev) if torch.is_tensor(t) else t
        self.ok, self.xtr, self.cs = mv(self.ok), mv(self.xtr), mv(self.cs)
        for tr in self.trees:
            tr.to(dev)
        for jl in getattr(self, "joints", []):
            jl.to(dev)
        for hc in self.heads:
            hc.to(dev)
        return self


@torch.no_grad()
def fit_state(x_tr, iscat, ytr, cfg, cat, models, yval=None, seed0=0, joint=False):
    """x_tr [n,C] float (encode_frame / order_cols output of the train frame), ytr [n] 0/1.
    S28 yval [nv] 0/1: x_tr then holds n train rows followed by nv validation rows; with cfg.es the trees stop on the
    validation rows' loss (never in split search or leaf values). The state keeps the train rows only.
    joint: also build the opt-in joint-leaf correction (JointLeaf) of every bag."""
    assert float(getattr(cfg, "screen", 0.0)) <= 0 and float(getattr(cfg, "bagrows", 0.0)) <= 0
    assert int(getattr(cfg, "hsel", 0)) == 0
    n = len(ytr)
    x = _encode(x_tr, iscat, ytr, n, cat)
    ok = ~torch.isnan(x).all(0)
    x0 = torch.nan_to_num(x, nan=1e30)
    ok &= (x0 != x0[:1]).any(0)
    if yval is None:
        assert x.shape[0] == n
    else:
        assert x.shape[0] == n + len(yval)
        ok = ~torch.isnan(x[:n]).all(0)
        ok &= (x0[:n] != x0[:1]).any(0)
        yval = (yval if torch.is_tensor(yval) else torch.from_numpy(np.asarray(yval))).to(T.DEV, torch.float32)
    x = x[:, ok]
    y = torch.from_numpy(ytr).to(T.DEV)
    K = max(1, int(getattr(cfg, "bag", 1)))
    nfb = max(1, int(np.ceil(x.shape[1] * cfg.colfrac - 1e-9))) if cfg.colfrac < 1 else x.shape[1]
    nsb = min(n, cfg.split_rows or n)
    bbs, trees = [], []
    if K > 1 and int(getattr(cfg, "bagb", 0)) and K * cfg.K * nsb * nfb <= 2 ** 28:
        rec = {}
        bbs = S7.backbone7_bag(x, y, n, cfg, [seed0 + b for b in range(K)], rec=rec, yval=yval)
        if "col" in rec:  # S30 graph path hands the stacked rounds directly
            cvt = rec["col"], rec["thr"], rec["val"]
        else:
            cvt = tuple(torch.stack([r[i] for r in rec["rounds"]]) for i in range(3))
        col, thr, val = (c.view(-1, K, cfg.K, d) for c, d in zip(cvt, (DEPTH, DEPTH, NLEAF)))
        f0 = float(torch.log(y.float().mean().clamp(1e-3, 1 - 1e-3) / (1 - y.float().mean().clamp(1e-3, 1 - 1e-3))))
        for b in range(K):
            trees.append(Trees(col[:, b].contiguous(), thr[:, b].contiguous(), val[:, b].contiguous(), f0,
                               bbs[b]["t_best"], rec["t_done"][b], cfg))
    else:
        for b in range(K):
            rec = {}
            bb = S7.backbone7(x, y, n, cfg, seed=seed0 + b, rec=rec, yval=yval)
            bbs.append(bb)
            pr = y.float().mean().clamp(1e-3, 1 - 1e-3)
            if "col" in rec:  # S30 graph path hands the stacked rounds directly
                cvt = rec["col"], rec["thr"], rec["val"]
            else:
                cvt = tuple(torch.stack([r[i] for r in rec["rounds"]]) for i in range(3))
            trees.append(Trees(*cvt, float(torch.log(pr / (1 - pr))), bb["t_best"], rec["t_done"], cfg))
    z, bins = bbs[0]["z"][:n], bbs[0]["bins"][:n]
    C = z.shape[1]
    cs = T.corr_top(z, y.float(), n, T.CMAX) if C > T.CMAX else slice(None)
    heads = []
    if models:
        (m,) = models.values()
        for b in range(K):
            heads.append(HeadCache(m, z[:, cs], bins[:, cs], y.float(), bbs[b]["oof"], bbs[b]["leaves"][:n].long(),
                                    seed=seed0 + b))
    joints = [JointLeaf(bbs[b]["leaves"][:n], bbs[b]["oof"][:n], y, trees[b].slot) for b in range(K)] if joint else []
    return State(iscat, ytr, n, cfg, cat, ok, x[:n], cs, trees, heads, joints)


@torch.no_grad()
def predict_state(st, x_all, models, qch=T.QCH):
    """x_all [n+Q,C]: the train rows (same as at fit) followed by the queries -> query logits [Q] (head, else trees)."""
    n, cfg = st.n, st.cfg
    xq = _encode(x_all, st.iscat, st.ytr, n, st.cat)[n:][:, st.ok]
    m = next(iter(models.values())) if models and st.heads else None
    out = []
    for s in range(0, xq.shape[0], qch):
        _, zq, qb = S7.quantile_feats(st.xtr, xq[s:s + qch], cfg.B, cfg.nan_bin)
        hb = qb if cfg.B == 32 else (qb * 32 // cfg.B).clamp(0, 31)  # noqa: F841 (heads use z only for queries)
        acc = 0
        K = len(st.trees)
        for b, tr in enumerate(st.trees):
            fq, Lq = tr.apply(qb)
            lg = st.heads[b](m, zq[:, st.cs], fq, Lq.long()) if m is not None else fq
            if getattr(st, "joints", None):
                lg = lg + st.joints[b](Lq)
            acc = acc + lg / K
        out.append(acc)
    return torch.cat(out)


# --------------------------------------------------------------------------------------------- multiclass (S30)
@dataclasses.dataclass
class StateOvr:
    """Fitted one-vs-rest model: per class the encoded train rows, the stored trees of every bag and the head's
    train-side state. What T.predict_ovr recomputes at every call, kept."""
    iscat: np.ndarray
    Y: np.ndarray
    n: int
    C: int
    cfg: object
    cat: str
    ok: torch.Tensor
    xtr: torch.Tensor  # [C,n,D] encoded train rows (masked columns) -> quantile reference per class
    cs: list  # head columns per class
    trees: list  # [C][bags] Trees
    heads: list  # [C][bags] HeadCache ([] = trees only)

    def to(self, dev):
        mv = lambda t: t.to(dev) if torch.is_tensor(t) else t
        self.ok, self.xtr, self.cs = mv(self.ok), mv(self.xtr), [mv(c) for c in self.cs]
        for row in self.trees:
            for tr in row:
                tr.to(dev)
        for row in self.heads:
            for hc in row:
                hc.to(dev)
        return self


@torch.no_grad()
def fit_state_ovr(x_tr, iscat, Y, C, cfg, cat, models, cells=None, seed0=0):
    """x_tr [n,Craw] float (encode_frame / order_cols output of the train frame), Y [n] in 0..C-1. Same model as
    T.predict_ovr(train rows + queries) grows for its queries (classes x bags in batched S7.fit_bag calls, same
    work-budget chunking), fitted once on the train rows."""
    assert float(getattr(cfg, "screen", 0.0)) <= 0 and float(getattr(cfg, "bagrows", 0.0)) <= 0
    assert int(getattr(cfg, "hsel", 0)) == 0
    Y = np.asarray(Y, np.int64)
    n = len(Y)
    X = T.ovr_X(x_tr, iscat, Y, C, n, cat)
    assert X.shape[1] == n
    ok = (~torch.isnan(X).all(1)).any(0)
    x0 = torch.nan_to_num(X, nan=1e30)
    ok &= (x0 != x0[:, :1]).any(1).any(0)
    X = X[:, :, ok]
    zs, bins = [], []
    for k in range(C):
        _, z, b = S7.quantile_feats(X[k], X[k], cfg.B, cfg.nan_bin)
        zs.append(z); bins.append(b)
    bins = torch.stack(bins)  # [C,n,D]
    hb = bins if cfg.B == 32 else (bins * 32 // cfg.B).clamp(0, 31)
    Yt = torch.from_numpy(Y).to(T.DEV)
    yk = torch.stack([(Yt == k).float() for k in range(C)])  # [C,n]
    K = max(1, int(getattr(cfg, "bag", 1)))
    groups = [(k, b) for k in range(C) for b in range(K)]
    nfb = max(1, int(np.ceil(X.shape[2] * cfg.colfrac - 1e-9))) if cfg.colfrac < 1 else X.shape[2]
    per = cfg.K * min(n, cfg.split_rows or n) * nfb
    step = max(1, int(2 ** 28 // per))
    if cells is not None:
        step = min(step, max(1, int(cells // (min(n, cfg.split_rows or n) * X.shape[2]))))
    trees = [[None] * K for _ in range(C)]
    side = {}
    for s0 in range(0, len(groups), step):
        gs = groups[s0:s0 + step]
        kk = torch.tensor([k for k, _ in gs], device=T.DEV)
        rec = {}
        res = S7.fit_bag(bins, yk[kk], n, cfg, [seed0 + b for _, b in gs], bidx=kk, rec=rec)
        if "col" in rec:  # S30 graph path hands the stacked rounds directly
            cvt = rec["col"], rec["thr"], rec["val"]
        else:
            cvt = tuple(torch.stack([r[i] for r in rec["rounds"]]) for i in range(3))
        col, thr, val = (c.view(-1, len(gs), cfg.K, d) for c, d in zip(cvt, (DEPTH, DEPTH, NLEAF)))
        for gi, ((k, b), (f, floo, lv, tb, im)) in enumerate(zip(gs, res)):
            pr = yk[k].mean().clamp(1e-3, 1 - 1e-3)
            trees[k][b] = Trees(col[:, gi].contiguous(), thr[:, gi].contiguous(), val[:, gi].contiguous(),
                                float(torch.log(pr / (1 - pr))), tb, rec["t_done"][gi], cfg)
            side[(k, b)] = (floo, lv)
    cs, heads = [], []
    for k in range(C):
        cs.append(T.corr_top(zs[k], yk[k], n, T.CMAX) if zs[k].shape[1] > T.CMAX else slice(None))
    if models:
        (m,) = models.values()
        for k in range(C):
            heads.append([HeadCache(m, zs[k][:, cs[k]], hb[k][:, cs[k]], yk[k], side[(k, b)][0],
                                    side[(k, b)][1][:n].long(), seed=seed0 + b) for b in range(K)])
    return StateOvr(iscat, Y, n, C, cfg, cat, ok, X, cs, trees, heads)


@torch.no_grad()
def predict_state_ovr(st, x_all, models, qch=T.QCH):
    """x_all [n+Q,Craw]: the train rows (same as at fit) followed by the queries -> one-vs-rest query logits [Q,C]."""
    n, cfg, C = st.n, st.cfg, st.C
    Xq = T.ovr_X(x_all, st.iscat, st.Y, C, n, st.cat)[:, n:][:, :, st.ok]
    m = next(iter(models.values())) if models and st.heads else None
    K = len(st.trees[0])
    out = []
    for s in range(0, Xq.shape[1], qch):
        cols = []
        for k in range(C):
            _, zq, qb = S7.quantile_feats(st.xtr[k], Xq[k, s:s + qch], cfg.B, cfg.nan_bin)
            acc = 0
            for b in range(K):
                fq, Lq = st.trees[k][b].apply(qb)
                lg = st.heads[k][b](m, zq[:, st.cs[k]], fq, Lq.long()) if m is not None else fq
                acc = acc + lg / K
            cols.append(acc)
        out.append(torch.stack(cols, 1))
    return torch.cat(out)
