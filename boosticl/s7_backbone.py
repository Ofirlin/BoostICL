"""S7 higher-capacity backbone (one fit, LOO honest train logits, split-row subsample as in s6) with knobs:

  T, K, eta   T sequential rounds of K averaged oblivious depth-6 trees (s6 = 8 x 32, eta 0.5)
  B           quantile bins per column (s6 = 32)
  nan_bin     missing values get their own bin 0 (quantiles from the observed train values only); s6 = median fill
  es          early stopping on the LOO log loss: keep the round with the lowest honest train loss, stop after
              `patience` rounds without improvement (checked every `check` rounds -> few host syncs)
  colfrac     feature fraction per tree (s6 = 0.5)

backbone7(x_all, y, n, cfg) -> dict(z, bins, f, oof, leaves, t_best). z/bins are what the heads consume.
With cfg = S6 (T8 K32 eta .5 B32 nan_bin False es False) it equals s6_backbone.backbone_fast(..., oof="loo").
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from . import kernels

DEPTH, NLEAF = 6, 64


EXACT = int(os.environ.get("BOOSTICL_EXACT", "1"))  # S31: integer (fixed-point) histograms and leaf sums -> repeated fits identical
GRAPH_V = int(os.environ.get("BOOSTICL_GRAPH_V", "2"))  # S30: 2 = whole round loop inside the CUDA graph, 1 = S7-S28 path
_GRAPH_WARM = False  # S30: the first graph fit of a process runs round 0 eagerly (library warm-up), later ones do not
_GRAPH_KEEP = None  # S30: last small-table graph, kept alive so the next capture reuses its private memory pool
GRAPH_POOL = int(os.environ.get("BOOSTICL_GRAPH_POOL", "0"))  # 1 = share the pool (measured: <= 1 ms per fit, not adopted)
GRAPH_POOL_ELEMS = 2 ** 24  # share the pool only below this many K * rows * columns (pool memory stays reserved)
TB_LOG = []  # S28 diagnostics: best round of every fit()/_fit_graph() call
STAGE_AT = None  # S28 diagnostic: set of round counts at which the query logits are snapshotted into STAGES
STAGES = {}
INIT = None  # S32: optional base margin (f [N], floo [n]) for fit(); None = log prior (unchanged)


MVS_LAM, MVS_FLOOR, MVS_WMAX = 1.0, 0.2, 5.0  # S50: score sqrt(r^2 + LAM h^2); inclusion >= FLOOR * ns / n
_M1, _M2, _M3 = -7046029254386353131, -4658895280553007687, -7723592293110705685  # splitmix64 constants (signed)


def _lsr(z, k):
    return (z >> k) & ((1 << (64 - k)) - 1)


def _hash_unif(ar, tpos, salt):
    """Deterministic uniforms in (0, 1) for rows ar [n] (int64) at round tpos ([1] long tensor): splitmix64 in int64
    arithmetic (wraps), so it runs inside a CUDA graph and repeats exactly from fit to fit."""
    z = ar * _M1 + tpos * _M2 + salt
    z = (z ^ _lsr(z, 30)) * _M2
    z = (z ^ _lsr(z, 27)) * _M3
    z = z ^ _lsr(z, 31)
    return (_lsr(z, 40).float() + 0.5) / float(1 << 24)


def _mvs_pick(rhn, ns, tpos, ar, salt):
    """S50 minimum-variance sampling of ns split-search rows out of n from rhn [n,2] (residual, hessian).
    Returns sorted row ids [ns] and weights [ns] scaled so a uniform draw would weigh 1 (lam keeps its scale)."""
    n = rhn.shape[0]
    q = ns / n
    s = torch.sqrt(torch.square(rhn[:, 0]) + MVS_LAM * torch.square(rhn[:, 1]))
    c = ns / s.sum().clamp_min(1e-12)
    for _ in range(8):  # c such that sum(clamp(c s, floor, 1)) ~= ns (fixed iterations: no host sync)
        c = c * ns / (c * s).clamp(q * MVS_FLOOR, 1.0).sum()
    pi = (c * s).clamp(q * MVS_FLOOR, 1.0)
    u = _hash_unif(ar, tpos, salt)
    key = u / (1 - u) * (1 - pi).clamp_min(1e-6) / pi  # Pareto (order) sampling: ns smallest keys ~ inclusion pi
    sidx = torch.topk(key, ns, largest=False, sorted=False).indices.sort().values
    w = (q / pi.index_select(0, sidx)).clamp(max=MVS_WMAX)
    return sidx, w


def _fixed_scales(ns, lam):
    """S31 fixed-point scales of (residual, hessian). CUDA index_add_ sums floats in a different order every run, so
    exactly tied splits (columns with the same partition) were broken differently from fit to fit. Integer sums do not
    depend on the order: split histograms in int32 (|cell sum| <= ns * SH <= 2^30), leaf sums in int64."""
    sh = min(24, 30 - max(ns - 1, 1).bit_length())
    while lam * 2.0 ** sh > 2.0 ** 28 and sh > 0:
        sh -= 1
    return float(2 ** sh), float(2 ** 24)


def keep_sel(tb, K, kt):
    """keep_all: the kt trees (evenly spaced over the tb*K trees actually used) whose leaf ids the head reads.
    Integer arithmetic, so fit / fit_bag / s23_state.Trees agree exactly."""
    m = tb * K - 1
    return (torch.arange(kt) * (2 * m) + (kt - 1)) // (2 * (kt - 1))


def _es_loss(f, floo, y, n, hon, yval=None):
    """Early-stopping loss. yval [nv] float: labels of the first nv QUERY rows (a validation fold; those rows are
    never in split search or leaf values) -> their loss. Otherwise the leave-one-out train loss."""
    if yval is not None:
        return float(F.binary_cross_entropy_with_logits(f[n:n + yval.numel()], yval))
    if hon is not None:
        return float(F.binary_cross_entropy_with_logits(floo[hon], y[hon]))
    return float(F.binary_cross_entropy_with_logits(floo, y))


@dataclass
class Cfg:
    T: int = 8
    K: int = 32
    eta: float = 0.5
    B: int = 32
    nan_bin: bool = False
    es: bool = False
    patience: int = 24
    check: int = 4
    colfrac: float = 0.5
    lam: float = 1.0
    split_rows: int | None = 4096
    keep_trees: int = 64
    graph: bool = False  # CUDA-graph one round and replay it (launch-bound small-K regime)
    keep_all: bool = False  # S28: record every tree's leaves, hand the head keep_trees of them spread evenly over
    #                         the rounds actually kept by early stopping (default: fixed stride over the T-round cap)
    sr_cycle: bool = False  # S37: split search takes a fresh split_rows slice of one row permutation every round
    #                         (all rows seen over the rounds at the cost of split_rows); es_hon rows stay out of it
    mvs: int = 0  # S50: split search takes split_rows rows drawn every round by minimum-variance sampling (inclusion
    #               probability ~ sqrt(r^2 + h^2), floored, Pareto fixed-size draw) with 1/p weights; replaces sr_cycle
    es_hon: float = 0.0  # S28: >0 -> early stopping reads the LOO loss only on rows kept OUT of split search
    #                      (free above split_rows; below it, this fraction of rows is withheld from split search)


S6 = Cfg()


def quantile_feats(xtr, xall, B=32, nan_bin=False):
    """train-rank quantiles u, normal scores z, bins. nan_bin: quantiles from observed train values, NaN -> bin 0,
    observed values -> bins 1..B-1, z(NaN) = z(train median). Otherwise identical to s5_backbone.quantile_feats."""
    n = xtr.shape[0]
    med = torch.nanmedian(xtr, 0).values.nan_to_num(0.0)
    if not nan_bin:
        xt = torch.where(torch.isnan(xtr), med, xtr)
        xa = torch.where(torch.isnan(xall), med, xall)
        srt = xt.T.contiguous().sort(-1).values
        v = xa.T.contiguous()
        lo = torch.searchsorted(srt, v, right=False).float()
        hi = torch.searchsorted(srt, v, right=True).float()
        u = ((lo + hi) / (2 * n)).clamp(0.5 / n, 1 - 0.5 / n).T
        z = math.sqrt(2) * torch.erfinv(2 * u - 1)
        return u, z, (u * B).long().clamp(0, B - 1)
    nant = torch.isnan(xtr)
    cnt = (~nant).sum(0).clamp_min(1).float()  # [C]
    srt = torch.where(nant, torch.inf, xtr).T.contiguous().sort(-1).values
    isn = torch.isnan(xall)
    xa = torch.where(isn, med, xall)
    v = xa.T.contiguous()
    lo = torch.searchsorted(srt, v, right=False).float()
    hi = torch.searchsorted(srt, v, right=True).float()
    u = ((lo + hi) / (2 * cnt[:, None])).T
    u = torch.minimum(torch.maximum(u, 0.5 / cnt), 1 - 0.5 / cnt)
    z = math.sqrt(2) * torch.erfinv(2 * u - 1)
    # S22: the binning scheme is a property of the train rows only (was isn.any(0) over train + queries, so one
    # NaN query flipped every train bin of that column). A NaN query in a column with no train NaN falls back to
    # the train-median bin of the plain scheme (xa above).
    hasnan = nant.any(0)
    b_plain = (u * B).long().clamp(0, B - 1)
    b_nan = torch.where(isn, 0, 1 + (u * (B - 1)).long().clamp(0, B - 2))
    bins = torch.where(hasnan[None], b_nan, b_plain)
    return u, z, bins


@torch.no_grad()
def fit(bins, y, n, cfg: Cfg, seed=0, max_elems=2 ** 26, imp=None, rec=None, yval=None):
    """imp: optional [D] tensor; if given, the best split gain of every tree level is added to its column (S10).
    rec: optional dict; S23 records every round's trees (rec['rounds'] = [(col [K,DEPTH], thr [K,DEPTH], leaf value
    [K,NLEAF])]) and rec['t_done'], so queries can be scored later from the stored trees (s23_state)."""
    dev = bins.device
    N, D = bins.shape
    B, T, K = cfg.B, cfg.T, cfg.K
    g = torch.Generator(device="cpu").manual_seed(seed)
    nf = max(1, math.ceil(D * cfg.colfrac - 1e-9)) if cfg.colfrac < 1 else D
    feats = torch.stack([torch.randperm(D, generator=g)[:nf] for _ in range(T * K)]).view(T, K, nf).to(dev)
    binsT = bins.T.contiguous()
    if cfg.split_rows is not None and n > cfg.split_rows:
        g2 = torch.Generator(device="cpu").manual_seed(seed + 7)
        sidx = torch.randperm(n, generator=g2)[: cfg.split_rows].sort().values.to(dev)
    else:
        sidx = torch.arange(n, device=dev)
    hon = None
    cyc = None
    mvs = bool(cfg.mvs) and cfg.split_rows is not None and n > cfg.split_rows
    if mvs:
        assert cfg.es_hon == 0, "mvs and es_hon are exclusive"
    elif cfg.sr_cycle and cfg.split_rows is not None and n > cfg.split_rows:
        pr = torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(seed + 7)).to(dev)
        nh = int(round(n * cfg.es_hon)) if cfg.es_hon > 0 else 0
        cyc = pr[nh:]  # rows that take turns in split search
        sidx = cyc[: cfg.split_rows].clone()
        if nh:
            hon = torch.zeros(n, dtype=torch.bool, device=dev)
            hon[pr[:nh]] = True
    elif cfg.es_hon > 0:  # S28 structure-honest rows: never seen by split search, still in the leaf values (LOO)
        if sidx.numel() == n:
            g2 = torch.Generator(device="cpu").manual_seed(seed + 7)
            sidx = torch.randperm(n, generator=g2)[int(round(n * cfg.es_hon)):].sort().values.to(dev)
        hon = torch.ones(n, dtype=torch.bool, device=dev)
        hon[sidx] = False
    ns = sidx.numel()
    bsub = bins[sidx]
    ys = y[sidx]
    pr = y.mean().clamp(1e-3, 1 - 1e-3)
    f = torch.full((N,), float(torch.log(pr / (1 - pr))), device=dev)
    floo = f[:n].clone()
    if INIT is not None:
        f, floo = INIT[0].to(dev, torch.float32).clone(), INIT[1].to(dev, torch.float32).clone()
    stride = max(1, (T * K) // cfg.keep_trees)
    keep = {t: i for i, t in enumerate(range(0, T * K, stride)) if i < cfg.keep_trees}
    nkeep = cfg.keep_trees
    if cfg.keep_all:
        keep, nkeep = {t: t for t in range(T * K)}, T * K
    kc = max(1, min(K, max_elems // max(1, ns * nf)))
    if cfg.graph and kc >= K and dev.type == "cuda" and GRAPH_V >= 2:
        return _fit_graph2(binsT, bsub, y, ys, sidx, n, N, nf, feats, f, floo, keep, nkeep, cfg, imp, rec, hon, yval,
                           cyc=cyc, mvs=mvs, seed=seed)
    leaves = torch.zeros(N, nkeep, dtype=torch.uint8, device=dev)
    got = torch.zeros(nkeep, dtype=torch.bool)
    ar_nf = torch.arange(nf, device=dev)
    lam = cfg.lam
    if cfg.graph and kc >= K and dev.type == "cuda" and cyc is None and not mvs:
        return _fit_graph(binsT, bsub, y, ys, sidx, n, N, nf, feats, f, floo, keep, leaves, got, cfg, imp, rec, hon, yval)
    best = (float("inf"), 0, f.clone(), floo.clone())
    t_done = 0
    for t in range(T):
        if cyc is not None:  # S37: this round's slice of the row permutation (as in _fit_graph2)
            sidx = cyc[torch.remainder(t * ns + torch.arange(ns, device=dev), cyc.numel())]
            bsub, ys = bins[sidx], y[sidx]
        p = torch.sigmoid(f[:n])
        r, h = y - p, p * (1 - p)
        if mvs:  # S50
            sidx, wm = _mvs_pick(torch.stack([r, h], -1), ns, torch.tensor([t], device=dev),
                                 torch.arange(n, device=dev), seed + 11)
            bsub, ys = bins[sidx], y[sidx]
        ps = p[sidx]
        rs, hs = ys - ps, ps * (1 - ps)
        if mvs:
            rs, hs = rs * wm, hs * wm
        upd = torch.zeros(N, device=dev)
        updl = torch.zeros(n, device=dev)
        if rec is not None:
            rcol = torch.zeros(K, DEPTH, dtype=torch.long, device=dev)
            rthr = torch.zeros(K, DEPTH, dtype=torch.long, device=dev)
            rval = torch.zeros(K, NLEAF, device=dev)
        for k0 in range(0, K, kc):
            ks = torch.arange(k0, min(K, k0 + kc), device=dev)
            Kc = len(ks)
            fe = feats[t, ks]
            bf = bsub[:, fe].permute(1, 0, 2)  # [Kc,ns,nf]
            nodes = torch.zeros(Kc, ns, dtype=torch.long, device=dev)
            node = torch.zeros(Kc, N, dtype=torch.long, device=dev)
            blk = torch.arange(Kc, device=dev).view(Kc, 1, 1)
            for lv in range(DEPTH):
                L = 2 ** lv
                idx = ((nodes[..., None] * nf + ar_nf) * B + bf) + blk * (L * nf * B)
                M = Kc * L * nf * B
                Hr = torch.zeros(M, device=dev).index_add_(0, idx.flatten(), rs[None, :, None].expand(Kc, ns, nf).flatten())
                Hh = torch.zeros(M, device=dev).index_add_(0, idx.flatten(), hs[None, :, None].expand(Kc, ns, nf).flatten())
                del idx
                Hr = Hr.view(Kc, L, nf, B).cumsum(-1)
                Hh = Hh.view(Kc, L, nf, B).cumsum(-1)
                Gl, Hl, Gt, Ht = Hr[..., :-1], Hh[..., :-1], Hr[..., -1:], Hh[..., -1:]
                gain = (Gl ** 2 / (Hl + lam) + (Gt - Gl) ** 2 / (Ht - Hl + lam) - Gt ** 2 / (Ht + lam)).sum(1)
                am = gain.flatten(1).argmax(-1)
                j, c = am // (B - 1), am % (B - 1)
                col = fe[torch.arange(Kc, device=dev), j]
                if imp is not None:
                    imp.index_add_(0, col, gain.flatten(1).max(-1).values.clamp_min(0))
                if rec is not None:
                    rcol[ks, lv] = col
                    rthr[ks, lv] = c
                go = binsT[col] > c[:, None]  # [Kc,N]
                node = node * 2 + go.long()
                nodes = nodes * 2 + go[:, sidx].long()
            gidx = (node[:, :n] + torch.arange(Kc, device=dev).view(Kc, 1) * NLEAF).flatten()
            G = torch.zeros(Kc * NLEAF, device=dev).index_add_(0, gidx, r[None].expand(Kc, n).flatten())
            Hs = torch.zeros(Kc * NLEAF, device=dev).index_add_(0, gidx, h[None].expand(Kc, n).flatten())
            v = (G / (Hs + lam)).view(Kc, NLEAF)
            if rec is not None:
                rval[ks] = v
            upd += torch.gather(v, 1, node).sum(0)
            Gi = G.view(Kc, NLEAF).gather(1, node[:, :n])
            Hi = Hs.view(Kc, NLEAF).gather(1, node[:, :n])
            updl += ((Gi - r) / (Hi - h + lam)).sum(0)
            for i, kk in enumerate(ks.tolist()):
                ti = t * K + kk
                if ti in keep:
                    leaves[:, keep[ti]] = node[i].to(torch.uint8)
                    got[keep[ti]] = True
        f = f + cfg.eta * upd / K
        floo = floo + cfg.eta * updl / K
        t_done = t + 1
        if rec is not None:
            rec.setdefault("rounds", []).append((rcol, rthr, rval))
        if STAGE_AT is not None and t_done in STAGE_AT:
            STAGES[t_done] = f[n:].clone()
        if cfg.es and (t_done % cfg.check == 0 or t_done == T):
            loss = _es_loss(f, floo, y, n, hon, yval)
            if loss < best[0]:
                best = (loss, t_done, f.clone(), floo.clone())
            elif t_done - best[1] >= cfg.patience:
                break
    if cfg.es:
        _, t_best, f, floo = best
    else:
        t_best = t_done
    if rec is not None:
        rec["t_done"] = t_done
    if cfg.keep_all:
        sel = keep_sel(t_best, K, cfg.keep_trees).to(leaves.device)
        leaves = leaves[:, sel]
    elif not bool(got.all()):  # early stop left later leaf slots empty -> reuse recorded trees cyclically
        have = torch.nonzero(got).flatten()
        if len(have):
            miss = torch.nonzero(~got).flatten()
            leaves[:, miss] = leaves[:, have[torch.arange(len(miss)) % len(have)]]
    TB_LOG.append(t_best)
    return f, floo, leaves, t_best


@torch.no_grad()
def backbone7(x, y, n, cfg: Cfg, seed=0, rec=None, yval=None):
    """x [N,C] float (NaN ok, constant train columns already dropped), y [n or N] long. Bins for the heads are
    clamped to 0..31 (the heads' feature tokens use 32 bins) when cfg.B != 32."""
    u, z, bins = quantile_feats(x[:n], x, cfg.B, cfg.nan_bin)
    imp = torch.zeros(bins.shape[1], device=bins.device)
    f, floo, leaves, tb = fit(bins, y[:n].float(), n, cfg, seed, imp=imp, rec=rec, yval=yval)
    hb = bins if cfg.B == 32 else (bins * 32 // cfg.B).clamp(0, 31)
    return dict(z=z, bins=hb, f=f, oof=floo, leaves=leaves, t_best=tb, imp=imp)


def _fit_graph(binsT, bsub, y, ys, sidx, n, N, nf, feats, f, floo, keep, leaves, got, cfg, imp=None, rec=None,
               hon=None, yval=None):
    """Same round as fit() (all K trees in one chunk), Hr/Hh in one 2-channel scatter, captured once as a CUDA graph."""
    dev = binsT.device
    B, T, K, lam = cfg.B, cfg.T, cfg.K, cfg.lam
    ns = sidx.numel()
    ar_nf = torch.arange(nf, device=dev)
    arK = torch.arange(K, device=dev)
    blk = arK.view(K, 1, 1)
    gofs = arK.view(K, 1) * NLEAF
    fe = feats[0].clone()  # static input
    node_out = torch.zeros(K, N, dtype=torch.uint8, device=dev)  # static output
    if rec is not None:  # S23 static outputs: this round's splits and leaf values
        col_out = torch.zeros(K, DEPTH, dtype=torch.long, device=dev)
        thr_out = torch.zeros(K, DEPTH, dtype=torch.long, device=dev)
        val_out = torch.zeros(K, NLEAF, device=dev)

    def rnd():
        p = torch.sigmoid(f[:n])
        r, h = y - p, p * (1 - p)
        ps = p[sidx]
        rh = torch.stack([ys - ps, ps * (1 - ps)], -1)  # [ns,2]
        src = rh[None, :, None, :].expand(K, ns, nf, 2).reshape(-1, 2)
        bf = bsub[:, fe].permute(1, 0, 2)  # [K,ns,nf]
        nodes = torch.zeros(K, ns, dtype=torch.long, device=dev)
        node = torch.zeros(K, N, dtype=torch.long, device=dev)
        for lv in range(DEPTH):
            L = 2 ** lv
            idx = ((nodes[..., None] * nf + ar_nf) * B + bf) + blk * (L * nf * B)
            H = torch.zeros(K * L * nf * B, 2, device=dev).index_add_(0, idx.flatten(), src)
            H = H.view(K, L, nf, B, 2).cumsum(3)
            Hr, Hh = H[..., 0], H[..., 1]
            Gl, Hl, Gt, Ht = Hr[..., :-1], Hh[..., :-1], Hr[..., -1:], Hh[..., -1:]
            gain = (Gl ** 2 / (Hl + lam) + (Gt - Gl) ** 2 / (Ht - Hl + lam) - Gt ** 2 / (Ht + lam)).sum(1)
            am = gain.flatten(1).argmax(-1)
            j, c = am // (B - 1), am % (B - 1)
            col = fe[arK, j]
            if imp is not None:
                imp.index_add_(0, col, gain.flatten(1).max(-1).values.clamp_min(0))
            if rec is not None:
                col_out[:, lv].copy_(col)
                thr_out[:, lv].copy_(c)
            go = binsT[col] > c[:, None]
            node = node * 2 + go.long()
            nodes = nodes * 2 + go[:, sidx].long()
        gidx = (node[:, :n] + gofs).flatten()
        GH = torch.zeros(K * NLEAF, 2, device=dev).index_add_(
            0, gidx, torch.stack([r, h], -1)[None].expand(K, n, 2).reshape(-1, 2)).view(K, NLEAF, 2)
        v = GH[..., 0] / (GH[..., 1] + lam)
        if rec is not None:
            val_out.copy_(v)
        upd = torch.gather(v, 1, node).sum(0)
        Gi = GH[..., 0].gather(1, node[:, :n])
        Hi = GH[..., 1].gather(1, node[:, :n])
        updl = ((Gi - r) / (Hi - h + lam)).sum(0)
        f.add_(upd, alpha=cfg.eta / K)
        floo.add_(updl, alpha=cfg.eta / K)
        node_out.copy_(node)

    def record(t):
        if cfg.keep_all:
            leaves[:, t * K:(t + 1) * K] = node_out.T
            got[t * K:(t + 1) * K] = True
        else:
            for kk in range(K):
                ti = t * K + kk
                if ti in keep:
                    leaves[:, keep[ti]] = node_out[kk]
                    got[keep[ti]] = True
        if rec is not None:
            rec.setdefault("rounds", []).append((col_out.clone(), thr_out.clone(), val_out.clone()))

    best = (float("inf"), 0, f.clone(), floo.clone())
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        rnd()  # round 0, eager on a side stream (graph warm-up)
    torch.cuda.current_stream().wait_stream(st)
    record(0)
    t_done = 1
    if T > 1:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=kernels.capture_stream()):
            rnd()
        for t in range(1, T):
            fe.copy_(feats[t])
            gr.replay()
            record(t)
            t_done = t + 1
            if STAGE_AT is not None and t_done in STAGE_AT:
                STAGES[t_done] = f[n:].clone()
            if cfg.es and (t_done % cfg.check == 0 or t_done == T):
                loss = _es_loss(f, floo, y, n, hon, yval)
                if loss < best[0]:
                    best = (loss, t_done, f.clone(), floo.clone())
                elif t_done - best[1] >= cfg.patience:
                    break
        del gr
    if cfg.es and best[1] > 0:
        _, t_best, fo, flo = best
    else:
        t_best, fo, flo = t_done, f.clone(), floo.clone()
    if rec is not None:
        rec["t_done"] = t_done
    if cfg.keep_all:
        sel = keep_sel(t_best, K, cfg.keep_trees).to(leaves.device)
        leaves = leaves[:, sel]
    elif not bool(got.all()):
        have = torch.nonzero(got).flatten()
        if len(have):
            miss = torch.nonzero(~got).flatten()
            leaves[:, miss] = leaves[:, have[torch.arange(len(miss)) % len(have)]]
    TB_LOG.append(t_best)
    return fo, flo, leaves, t_best


def _fit_graph2(binsT, bsub, y, ys, sidx, n, N, nf, feats, f, floo, keep, nkeep, cfg, imp=None, rec=None, hon=None,
                yval=None, cyc=None, mvs=False, seed=0):
    """S30: the _fit_graph round with about half the kernels and NO per-round host work (small tables are bound by
    the number of kernels per round, not by data). Same trees up to float rounding / tie-breaks:
      * the graph carries its round counter (tpos): column sample, kept leaves, recorded trees and the early-stopping
        bookkeeping (best loss / round / f / floo) are read / written inside the replay; the host loop is T replays
        plus one sync when a patience stop becomes possible; round 0 is a replay too (after the process's first fit);
      * rows carry the global node id g = tree * 2^level + node, so the histogram index is one add;
      * lam is planted in the histogram (hessian of bin 0 and of one extra bin B), so cumsum gives Hl + lam and
        (last entry) - cumsum gives Hr + lam; the parent term of the gain (constant over a tree's candidates) is
        only computed when the split-gain importance is wanted;
      * with all rows in split search (n <= split_rows) the subsample copies of residual / hessian / node vanish."""
    global _GRAPH_WARM, _GRAPH_KEEP
    dev = binsT.device
    B, T, K, lam = cfg.B, cfg.T, cfg.K, cfg.lam
    Bp = B + 1
    ns = sidx.numel()
    full = ns == n
    arB = torch.arange(nf, device=dev) * Bp
    g0 = torch.arange(K, device=dev).view(K, 1).expand(K, N).contiguous()
    tpos = torch.zeros(1, dtype=torch.long, device=dev)  # static: round about to run
    slot = torch.full((T * K,), nkeep, dtype=torch.long)  # tree -> leaf slot, nkeep = scratch row
    slot[torch.tensor(list(keep.keys()), dtype=torch.long)] = torch.tensor(list(keep.values()), dtype=torch.long)
    slot_tab = slot.view(T, K).to(dev)
    leavesT = torch.zeros(nkeep + 1, N, dtype=torch.uint8, device=dev)
    u8 = K * NLEAF <= 256  # global leaf id fits a byte -> strip the tree offset once, after the loop
    SH, SL = _fixed_scales(int(ns * MVS_WMAX) if mvs else ns, lam) if EXACT else (0.0, 0.0)  # 0 = float sums (the S30 round)
    H0 = []
    for lv in range(DEPTH):
        h0 = torch.zeros(K * 2 ** lv * nf, Bp, 2, device=dev, dtype=torch.int32 if SH else None)
        h0[:, 0, 1] = round(lam * SH) if SH else lam
        h0[:, B, 1] = round(lam * SH) if SH else lam
        H0.append(h0.view(-1, 2))
    GH0 = torch.zeros(K * NLEAF, 2, device=dev, dtype=torch.int64 if SH else None)
    GH0[:, 1] = round(lam * SL) if SH else lam
    lamH = round(lam * SH) if SH else lam  # what the histogram carries as lam
    if rec is not None:
        am_all = torch.zeros(T, K, DEPTH, dtype=torch.long, device=dev)
        val_all = torch.zeros(T, K, NLEAF, device=dev)
    es = bool(cfg.es)
    chk = [((t + 1) % cfg.check == 0 or t + 1 == T) and t > 0 for t in range(T)]  # _fit_graph never checks round 0
    if es:
        chk_tab = torch.tensor(chk, device=dev)
        best_loss = torch.full((1,), float("inf"), device=dev)
        best_t = torch.zeros(1, dtype=torch.long, device=dev)
        f_best, floo_best = f.clone(), floo.clone()
        nv = yval.numel() if yval is not None else 0
        if yval is None and hon is not None:
            hidx = torch.nonzero(hon).flatten()
            yh = y[hidx]

    if cyc is not None:
        ar_ns = torch.arange(ns, device=dev)
        ncyc = cyc.numel()
    if mvs:
        ar_n = torch.arange(n, device=dev)
    kr = None
    if SH and cyc is None and hon is None and (full or mvs) and K * NLEAF <= 1024 and kernels.get() is not None:
        kr = kernels.Round(binsT, n, ns, feats, K, B, lam, SH, SL, True, cfg.eta / K)
        yk = y[:n].float().contiguous()

    def rnd_k():  # S88k: the round below in a few hand-written kernels
        kr.grad(f, yk, not mvs)
        if mvs:
            si, wm = kr.pick(tpos, ar_n, seed + 11, MVS_LAM, MVS_FLOOR, MVS_WMAX)
            kr.sample(si, wm)
        kr.trees(tpos, am_all if rec is not None else None, None, imp)
        kr.leaves(tpos, f, floo, leavesT, slot_tab, val_all if rec is not None else None)
        if es:
            xl, tl = (f[n:n + nv], yval) if yval is not None else (floo, y)
            loss = torch.addcmul(F.softplus(xl), tl, xl, value=-1.0).mean()
            better = chk_tab.index_select(0, tpos) & (loss < best_loss)
            torch.where(better, loss, best_loss, out=best_loss)
            torch.where(better, tpos + 1, best_t, out=best_t)
            kr.keep_best(better, f, f_best, floo, floo_best)
        tpos.add_(1)

    def rnd():
        if kr is not None:
            return rnd_k()
        fe = feats.index_select(0, tpos)[0]  # [K,nf]
        if cyc is not None:  # S37: this round's slice of the permutation (in place: the graph reads sidx / bsub)
            sidx.copy_(cyc.index_select(0, torch.remainder(tpos * ns + ar_ns, ncyc)))
            bsub.copy_(binsT.index_select(1, sidx).T)
        p = torch.sigmoid(f[:n])
        rhn = torch.stack([y - p, torch.addcmul(p, p, p, value=-1.0)], -1)  # [n,2] residual, hessian
        if mvs:  # S50: this round's weighted draw (in place: the graph reads sidx / bsub)
            si, wm = _mvs_pick(rhn, ns, tpos, ar_n, seed + 11)
            sidx.copy_(si)
            bsub.copy_(binsT.index_select(1, sidx).T)
            rhs = rhn.index_select(0, sidx) * wm[:, None]
        else:
            rhs = rhn if full else rhn.index_select(0, sidx)
        if SH:
            rhs = torch.round(rhs * SH).to(torch.int32)
        src = rhs[None, :, None, :].expand(K, ns, nf, 2).reshape(-1, 2)
        off0 = bsub.index_select(1, fe.reshape(-1)).view(ns, K, nf).permute(1, 0, 2) + arB  # [K,ns,nf]
        g = g0
        ams = []
        for lv in range(DEPTH):
            L = 2 ** lv
            gs = g[:, :n] if full else g.index_select(1, sidx)
            idx = torch.add(off0, gs[..., None], alpha=nf * Bp)
            H = H0[lv].clone().index_add_(0, idx.reshape(-1), src)
            X = torch.empty(2, K, L, nf, Bp, 2, device=dev)
            if SH:
                X[0].copy_(torch.cumsum(H.view(K, L, nf, Bp, 2), 3, dtype=torch.int32))  # exact prefix sums (< 2^31), scaled by SH
            else:
                torch.cumsum(H.view(K, L, nf, Bp, 2), 3, out=X[0])
            torch.sub(X[0, :, :, :, B:], X[0], out=X[1])
            Xs = X[:, :, :, :, :B - 1]
            gain = (torch.square(Xs[..., 0]) / Xs[..., 1]).sum((0, 2))  # [K,nf,B-1], parent term dropped
            if imp is None:
                am = gain.flatten(1).argmax(-1)
            else:
                gm, am = gain.flatten(1).max(-1)
                par = (torch.square(X[0, :, :, 0, B, 0]) / (X[0, :, :, 0, B, 1] - lamH)).sum(1)
            j = am // (B - 1)
            col = fe.gather(1, j[:, None])[:, 0]
            if imp is not None:
                imp.index_add_(0, col, (gm - par).clamp_min(0) / SH if SH else (gm - par).clamp_min(0))
            ams.append(am)
            g = torch.add(binsT.index_select(0, col) > (am - j * (B - 1))[:, None], g, alpha=2)
        gl = g[:, :n].reshape(-1)
        if SH:
            rhq = torch.round(rhn * SL).to(torch.int64)
            GH = GH0.clone().index_add_(0, gl, rhq[None].expand(K, n, 2).reshape(-1, 2))  # exact, scaled by SL
            Xl = (GH.index_select(0, gl).view(K, n, 2) - rhq).to(rhn.dtype)
            GH = GH.to(rhn.dtype)
        else:
            GH = GH0.clone().index_add_(0, gl, rhn[None].expand(K, n, 2).reshape(-1, 2))  # [K*NLEAF,2], hessian + lam
            Xl = GH.index_select(0, gl).view(K, n, 2) - rhn
        v = GH[:, 0] / GH[:, 1]
        upd = v.index_select(0, g.reshape(-1)).view(K, N).sum(0)
        f.add_(upd, alpha=cfg.eta / K)
        floo.add_((Xl[..., 0] / Xl[..., 1]).sum(0), alpha=cfg.eta / K)
        leavesT.index_copy_(0, slot_tab.index_select(0, tpos)[0],
                            g.to(torch.uint8) if u8 else (g & (NLEAF - 1)).to(torch.uint8))
        if rec is not None:
            am_all.index_copy_(0, tpos, torch.stack(ams, 1)[None])
            val_all.index_copy_(0, tpos, v.view(1, K, NLEAF))
        if es:
            if yval is not None:
                xl, tl = f[n:n + nv], yval
            elif hon is not None:
                xl, tl = floo.index_select(0, hidx), yh
            else:
                xl, tl = floo, y
            loss = torch.addcmul(F.softplus(xl), tl, xl, value=-1.0).mean()  # BCE with logits
            better = chk_tab.index_select(0, tpos) & (loss < best_loss)  # [1]
            torch.where(better, loss, best_loss, out=best_loss)
            torch.where(better, tpos + 1, best_t, out=best_t)
            torch.where(better, f, f_best, out=f_best)
            torch.where(better, floo, floo_best, out=floo_best)
        tpos.add_(1)

    r0 = 0
    if not _GRAPH_WARM:
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            rnd()  # round 0 eager on a side stream (graph warm-up), once per process
        torch.cuda.current_stream().wait_stream(st)
        _GRAPH_WARM = True
        r0 = 1
        if STAGE_AT is not None and 1 in STAGE_AT:
            STAGES[1] = f[n:].clone()
    t_done = r0
    if T > r0:
        # Every tensor rnd() allocates is an intermediate (results are written in place into tensors made above), and
        # fits run one after another, so the dead previous graph's pool can back this capture: no cudaMalloc / cudaFree
        # of a fresh private pool per fit.
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=_GRAPH_KEEP.pool() if _GRAPH_KEEP is not None else None, stream=kernels.capture_stream()):
            rnd()
        _GRAPH_KEEP = gr if GRAPH_POOL and cfg.K * N * nf <= GRAPH_POOL_ELEMS else None
        known_bt = 0
        for t in range(r0, T):
            gr.replay()
            t_done = t + 1
            if STAGE_AT is not None and t_done in STAGE_AT:
                STAGES[t_done] = f[n:].clone()
            if es and chk[t] and t_done < T and t_done - known_bt >= cfg.patience:
                known_bt = int(best_t)  # the only sync inside the loop
                if t_done - known_bt >= cfg.patience:
                    break
        del gr
    else:
        _GRAPH_KEEP = None
    bt = int(best_t) if es else 0
    if es and bt > 0:
        t_best, fo, flo = bt, f_best, floo_best
    else:
        t_best, fo, flo = t_done, f, floo
    if u8:
        leavesT.bitwise_and_(NLEAF - 1)
    if rec is not None:
        am = am_all[:t_done]
        jj = am // (B - 1)
        rec["t_done"] = t_done
        rec["col"], rec["thr"], rec["val"] = feats[:t_done].gather(2, jj), am - jj * (B - 1), val_all[:t_done]
    if cfg.keep_all:
        leaves = leavesT[keep_sel(t_best, K, cfg.keep_trees).to(dev)].T.contiguous()
    else:
        leaves = leavesT[:nkeep]
        got = torch.zeros(nkeep, dtype=torch.bool)
        sd = slot[: t_done * K]
        got[sd[sd < nkeep]] = True
        if not bool(got.all()):  # early stop left later leaf slots empty -> reuse recorded trees cyclically
            have = torch.nonzero(got).flatten()
            if len(have):
                miss = torch.nonzero(~got).flatten()
                leaves[miss.to(dev)] = leaves[have[torch.arange(len(miss)) % len(have)].to(dev)]
        leaves = leaves.T.contiguous()
    TB_LOG.append(t_best)
    return fo, flo, leaves, t_best


# ---------------------------------------------------------------------------------------------------------------
# S11: G bagged backbones (seeds) fitted in ONE batched round: G*K trees per round, every bag keeps its own boosting
# chain (f, floo), column sample (seed), split-row subsample (seed+7) and early stopping. Per bag this is the same
# computation as fit(seed) / _fit_graph(seed); on CUDA the round is captured once as a graph and replayed.
@torch.no_grad()
def fit_bag(bins, y, n, cfg: Cfg, seeds, graph=None, bidx=None, rec=None, yval=None):
    """S20b: bins may be [Cb,N,D] with bidx [G] (group g uses bins[bidx[g]]) and y may be [G,n] (one target per group),
    so one call fits several one-vs-rest classes x bags. The 2-D path is unchanged.
    yval [nv] float (single target only): labels of the first nv query rows; all bags then stop TOGETHER, at the round
    where the validation loss of the bag-averaged logit (what predict returns) is lowest."""
    assert yval is None or y.dim() == 1
    dev = bins.device
    N, D = bins.shape[-2:]
    B, T, K, lam = cfg.B, cfg.T, cfg.K, cfg.lam
    G = len(seeds)
    nf = max(1, math.ceil(D * cfg.colfrac - 1e-9)) if cfg.colfrac < 1 else D
    feats, sidxs = [], []
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(s)
        feats.append(torch.stack([torch.randperm(D, generator=g)[:nf] for _ in range(T * K)]).view(T, K, nf))
        if cfg.split_rows is not None and n > cfg.split_rows:
            g2 = torch.Generator(device="cpu").manual_seed(s + 7)
            sidxs.append(torch.randperm(n, generator=g2)[: cfg.split_rows].sort().values)
        else:
            sidxs.append(torch.arange(n))
    feats = torch.stack(feats).to(dev)  # [G,T,K,nf]
    sidx = torch.stack(sidxs).to(dev)  # [G,ns]
    ns = sidx.shape[1]
    if bins.dim() == 3:
        bidx = torch.as_tensor(bidx, device=dev)
        binsT = bins.transpose(1, 2).contiguous()  # [Cb,D,N]
        bsub = bins[bidx[:, None], sidx]  # [G,ns,D]
    else:
        binsT = bins.T.contiguous()
        bsub = bins[sidx]  # [G,ns,D]
    if y.dim() == 2:
        yG = y
        ys = y.gather(1, sidx)
        pr = y.mean(1).clamp(1e-3, 1 - 1e-3)
        f = torch.log(pr / (1 - pr))[:, None].repeat(1, N)
    else:
        yG = y[None].expand(G, n)
        ys = y[sidx]  # [G,ns]
        pr = y.mean().clamp(1e-3, 1 - 1e-3)
        f = torch.full((G, N), float(torch.log(pr / (1 - pr))), device=dev)
    floo = f[:, :n].clone()
    stride = max(1, (T * K) // cfg.keep_trees)
    keep = {t: i for i, t in enumerate(range(0, T * K, stride)) if i < cfg.keep_trees}
    nkeep = cfg.keep_trees
    if cfg.keep_all:
        keep, nkeep = {t: t for t in range(T * K)}, T * K
    if GRAPH_V >= 2 and (cfg.graph if graph is None else graph) and dev.type == "cuda":
        return _fit_bag2(bins.dim() == 3, binsT, bsub, bidx, yG, sidx, n, N, D, nf, feats, f, floo, keep, nkeep, cfg,
                         rec, yval)
    leaves = torch.zeros(G, N, nkeep, dtype=torch.uint8, device=dev)
    got = torch.zeros(G, nkeep, dtype=torch.bool)
    GK = G * K
    arGK = torch.arange(GK, device=dev)
    blk = arGK.view(GK, 1, 1)
    gofs = arGK.view(GK, 1) * NLEAF
    bagof = torch.arange(G, device=dev).repeat_interleave(K)
    bgk = bidx[bagof] if bins.dim() == 3 else None  # [GK] bins slab of each tree
    ar_nf = torch.arange(nf, device=dev)
    fe = feats[:, 0].clone()  # [G,K,nf] static input
    act = torch.ones(G, device=dev)  # static: 1 while the bag is still boosting (masks split-gain importance)
    imp = torch.zeros(G * D, device=dev)
    node_out = torch.zeros(GK, N, dtype=torch.uint8, device=dev)
    if rec is not None:  # S23: rec['rounds'] entries are [GK, ...] (bag-major); rec['t_done'] per bag
        col_out = torch.zeros(GK, DEPTH, dtype=torch.long, device=dev)
        thr_out = torch.zeros(GK, DEPTH, dtype=torch.long, device=dev)
        val_out = torch.zeros(GK, NLEAF, device=dev)
    sidxK = sidx[:, None, :].expand(G, K, ns)

    def rnd():
        p = torch.sigmoid(f[:, :n])
        r, h = yG - p, p * (1 - p)  # [G,n]
        ps = p.gather(1, sidx)
        rh = torch.stack([ys - ps, ps * (1 - ps)], -1)  # [G,ns,2]
        src = rh[:, None, :, None, :].expand(G, K, ns, nf, 2).reshape(-1, 2)
        bf = torch.gather(bsub[:, None].expand(G, K, ns, D), 3, fe[:, :, None, :].expand(G, K, ns, nf)).reshape(GK, ns, nf)
        fef = fe.reshape(GK, nf)
        nodes = torch.zeros(GK, ns, dtype=torch.long, device=dev)
        node = torch.zeros(GK, N, dtype=torch.long, device=dev)
        for lv in range(DEPTH):
            L = 2 ** lv
            idx = ((nodes[..., None] * nf + ar_nf) * B + bf) + blk * (L * nf * B)
            H = torch.zeros(GK * L * nf * B, 2, device=dev).index_add_(0, idx.flatten(), src)
            H = H.view(GK, L, nf, B, 2).cumsum(3)
            Hr, Hh = H[..., 0], H[..., 1]
            Gl, Hl, Gt, Ht = Hr[..., :-1], Hh[..., :-1], Hr[..., -1:], Hh[..., -1:]
            gain = (Gl ** 2 / (Hl + lam) + (Gt - Gl) ** 2 / (Ht - Hl + lam) - Gt ** 2 / (Ht + lam)).sum(1)
            am = gain.flatten(1).argmax(-1)
            j, c = am // (B - 1), am % (B - 1)
            col = fef[arGK, j]
            imp.index_add_(0, bagof * D + col, gain.flatten(1).max(-1).values.clamp_min(0) * act[bagof])
            if rec is not None:
                col_out[:, lv].copy_(col)
                thr_out[:, lv].copy_(c)
            go = (binsT[col] if bgk is None else binsT[bgk, col]) > c[:, None]  # [GK,N]
            node = node * 2 + go.long()
            nodes = nodes * 2 + go.view(G, K, N).gather(2, sidxK).reshape(GK, ns).long()
        gidx = (node[:, :n] + gofs).flatten()
        rhn = torch.stack([r, h], -1)  # [G,n,2]
        GH = torch.zeros(GK * NLEAF, 2, device=dev).index_add_(
            0, gidx, rhn[:, None].expand(G, K, n, 2).reshape(-1, 2)).view(GK, NLEAF, 2)
        v = GH[..., 0] / (GH[..., 1] + lam)
        if rec is not None:
            val_out.copy_(v)
        upd = torch.gather(v, 1, node).view(G, K, N).sum(1)
        Gi = GH[..., 0].gather(1, node[:, :n]).view(G, K, n)
        Hi = GH[..., 1].gather(1, node[:, :n]).view(G, K, n)
        updl = ((Gi - r[:, None]) / (Hi - h[:, None] + lam)).sum(1)
        f.add_(upd, alpha=cfg.eta / K)
        floo.add_(updl, alpha=cfg.eta / K)
        node_out.copy_(node)

    alive = [True] * G
    t_done = [0] * G
    best = [(float("inf"), 0, None, None) for _ in range(G)]

    def record(t):
        nv = node_out.view(G, K, N)
        if cfg.keep_all and all(alive):
            leaves[:, :, t * K:(t + 1) * K] = nv.transpose(1, 2)
            got[:, t * K:(t + 1) * K] = True
        else:
            for kk in range(K):
                ti = t * K + kk
                if ti in keep:
                    for gi in range(G):
                        if alive[gi]:
                            leaves[gi, :, keep[ti]] = nv[gi, kk]
                            got[gi, keep[ti]] = True
        for gi in range(G):
            if alive[gi]:
                t_done[gi] = t + 1
        if rec is not None:
            rec.setdefault("rounds", []).append((col_out.clone(), thr_out.clone(), val_out.clone()))

    def es_check(t1):
        if yval is not None:
            lv_ = float(F.binary_cross_entropy_with_logits(f[:, n:n + yval.numel()].mean(0), yval))
            if lv_ < best[0][0]:
                for gi in range(G):
                    best[gi] = (lv_, t1, f[gi].clone(), floo[gi].clone())
            elif t1 - best[0][1] >= cfg.patience:
                for gi in range(G):
                    alive[gi] = False
                    act[gi] = 0.0
            return
        loss = F.binary_cross_entropy_with_logits(floo, yG, reduction="none").mean(1).tolist()
        for gi in range(G):
            if not alive[gi]:
                continue
            if loss[gi] < best[gi][0]:
                best[gi] = (loss[gi], t1, f[gi].clone(), floo[gi].clone())
            elif t1 - best[gi][1] >= cfg.patience:
                alive[gi] = False
                act[gi] = 0.0

    use_graph = (cfg.graph if graph is None else graph) and dev.type == "cuda"
    if use_graph:
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            rnd()  # round 0 eager on a side stream (graph warm-up)
        torch.cuda.current_stream().wait_stream(st)
        step = None
        if T > 1:
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=kernels.capture_stream()):
                rnd()
            step = gr.replay
    else:
        rnd()
        step = rnd
    record(0)
    if cfg.es and (1 % cfg.check == 0 or T == 1):
        es_check(1)
    for t in range(1, T):
        if not any(alive):
            break
        fe.copy_(feats[:, t])
        step()
        record(t)
        if cfg.es and ((t + 1) % cfg.check == 0 or t + 1 == T):
            es_check(t + 1)
    if rec is not None:
        rec["t_done"] = list(t_done)
    out = []
    for gi in range(G):
        if cfg.es and best[gi][1] > 0:
            _, tb, fo, flo = best[gi]
        else:
            tb, fo, flo = t_done[gi], f[gi].clone(), floo[gi].clone()
        lv = leaves[gi]
        if cfg.keep_all:
            lv = lv[:, keep_sel(tb, K, cfg.keep_trees).to(dev)]
        elif not bool(got[gi].all()):
            have = torch.nonzero(got[gi]).flatten()
            if len(have):
                miss = torch.nonzero(~got[gi]).flatten()
                lv[:, miss] = lv[:, have[torch.arange(len(miss)) % len(have)]]
        out.append((fo, flo, lv, tb, imp.view(G, D)[gi]))
    TB_LOG.extend(o[3] for o in out)
    return out


_GRAPH_WARM_BAG = False  # S30: as _GRAPH_WARM, for the bagged round


def _fit_bag2(bins3, binsT, bsub, bidx, yG, sidx, n, N, D, nf, feats, f, floo, keep, nkeep, cfg, rec=None, yval=None):
    """S30: fit_bag's round in the _fit_graph2 design (global node ids, lam planted in the histogram, about half the
    kernels) with NO per-round host work: column sample, kept leaves, recorded trees and the per-bag early stopping
    (alive / best loss / best round / best f, floo / rounds done) live inside the replayed graph. The host loop is T
    replays plus one sync when 'every bag has stopped' becomes possible. Same trees per bag as fit_bag up to float
    rounding / tie-breaks. The split-gain importance is only computed when the head column selection reads it
    (cfg.hsel != 0), else zeros are returned. rec: rec['col'|'thr'|'val'] = [rounds, G*K, ...] (bag-major),
    rec['t_done'] per bag."""
    global _GRAPH_WARM_BAG
    dev = binsT.device
    B, T, K, lam = cfg.B, cfg.T, cfg.K, cfg.lam
    Bp = B + 1
    G, ns = sidx.shape
    GK = G * K
    full = ns == n
    want_imp = int(getattr(cfg, "hsel", 0)) != 0
    arB = torch.arange(nf, device=dev) * Bp
    arG = torch.arange(G, device=dev)
    bagof = arG.repeat_interleave(K)
    g0 = torch.arange(GK, device=dev).view(GK, 1).expand(GK, N).contiguous()
    featsT = feats.permute(1, 0, 2, 3).contiguous()  # [T,G,K,nf]
    if bins3:
        binsF, colofs = binsT.reshape(-1, N), bidx[bagof] * D  # [Cb*D,N], row offset of each tree's bins slab
    else:
        binsF, colofs = binsT, None
    if not full:
        sflat = (sidx + arG[:, None] * n).flatten()  # rows of rhn.view(G*n, 2)
        sidxGK = sidx[bagof].contiguous()  # [GK,ns]
    tpos = torch.zeros(1, dtype=torch.long, device=dev)  # static: round about to run
    slot = torch.full((T * K,), nkeep, dtype=torch.long)  # tree -> leaf slot, nkeep = scratch row
    slot[torch.tensor(list(keep.keys()), dtype=torch.long)] = torch.tensor(list(keep.values()), dtype=torch.long)
    slot_tab = slot.view(T, K).to(dev)
    lbase = (arG * (nkeep + 1))[:, None]  # [G,1] first leaf row of each bag
    leavesT = torch.zeros(G * (nkeep + 1), N, dtype=torch.uint8, device=dev)
    SH, SL = _fixed_scales(ns, lam) if EXACT else (0.0, 0.0)  # 0 = float sums (the S30 round)
    H0 = []
    for lv in range(DEPTH):
        h0 = torch.zeros(GK * 2 ** lv * nf, Bp, 2, device=dev, dtype=torch.int32 if SH else None)
        h0[:, 0, 1] = round(lam * SH) if SH else lam
        h0[:, B, 1] = round(lam * SH) if SH else lam
        H0.append(h0.view(-1, 2))
    GH0 = torch.zeros(GK * NLEAF, 2, device=dev, dtype=torch.int64 if SH else None)
    GH0[:, 1] = round(lam * SL) if SH else lam
    lamH = round(lam * SH) if SH else lam  # what the histogram carries as lam
    imp = torch.zeros(G * D, device=dev)
    alive = torch.ones(G, dtype=torch.bool, device=dev)  # static: bag still boosting
    tdone = torch.zeros(G, dtype=torch.long, device=dev)
    if rec is not None:
        am_all = torch.zeros(T, GK, DEPTH, dtype=torch.long, device=dev)
        val_all = torch.zeros(T, GK, NLEAF, device=dev)
    es = bool(cfg.es)
    chk = [(t + 1) % cfg.check == 0 or t + 1 == T for t in range(T)]
    if es:
        chk_tab = torch.tensor(chk, device=dev)
        best_loss = torch.full((G,), float("inf"), device=dev)
        best_t = torch.zeros(G, dtype=torch.long, device=dev)
        f_best, floo_best = f.clone(), floo.clone()
        nv = yval.numel() if yval is not None else 0

    def rnd():
        fe = featsT.index_select(0, tpos)[0].view(GK, nf)
        p = torch.sigmoid(f[:, :n])
        rhn = torch.stack([yG - p, torch.addcmul(p, p, p, value=-1.0)], -1)  # [G,n,2] residual, hessian
        rhs = rhn if full else rhn.view(G * n, 2).index_select(0, sflat).view(G, ns, 2)
        if SH:
            rhs = torch.round(rhs * SH).to(torch.int32)
        src = rhs[:, None, :, None, :].expand(G, K, ns, nf, 2).reshape(-1, 2)
        off0 = torch.gather(bsub[:, None].expand(G, K, ns, D), 3,
                            fe.view(G, K, 1, nf).expand(G, K, ns, nf)).view(GK, ns, nf) + arB
        if want_imp:
            act = alive.to(rhn.dtype).index_select(0, bagof)
        g = g0
        ams = []
        for lv in range(DEPTH):
            L = 2 ** lv
            gs = g[:, :n] if full else torch.gather(g, 1, sidxGK)
            idx = torch.add(off0, gs[..., None], alpha=nf * Bp)
            H = H0[lv].clone().index_add_(0, idx.reshape(-1), src)
            X = torch.empty(2, GK, L, nf, Bp, 2, device=dev)
            if SH:
                X[0].copy_(torch.cumsum(H.view(GK, L, nf, Bp, 2), 3, dtype=torch.int32))  # exact prefix sums (< 2^31), scaled by SH
            else:
                torch.cumsum(H.view(GK, L, nf, Bp, 2), 3, out=X[0])
            torch.sub(X[0, :, :, :, B:], X[0], out=X[1])
            Xs = X[:, :, :, :, :B - 1]
            gain = (torch.square(Xs[..., 0]) / Xs[..., 1]).sum((0, 2))  # [GK,nf,B-1], parent term dropped
            if not want_imp:
                am = gain.flatten(1).argmax(-1)
            else:
                gm, am = gain.flatten(1).max(-1)
                par = (torch.square(X[0, :, :, 0, B, 0]) / (X[0, :, :, 0, B, 1] - lamH)).sum(1)
            j = am // (B - 1)
            col = fe.gather(1, j[:, None])[:, 0]
            if want_imp:
                imp.index_add_(0, bagof * D + col, (gm - par).clamp_min(0) * (act / SH if SH else act))
            ams.append(am)
            g = torch.add(binsF.index_select(0, col if colofs is None else col + colofs) > (am - j * (B - 1))[:, None],
                          g, alpha=2)
        gl = g[:, :n].reshape(-1)
        if SH:
            rhq = torch.round(rhn * SL).to(torch.int64)
            GH = GH0.clone().index_add_(0, gl, rhq[:, None].expand(G, K, n, 2).reshape(-1, 2))  # exact, scaled by SL
            Xl = (GH.index_select(0, gl).view(G, K, n, 2) - rhq[:, None]).to(rhn.dtype)
            GH = GH.to(rhn.dtype)
        else:
            GH = GH0.clone().index_add_(0, gl, rhn[:, None].expand(G, K, n, 2).reshape(-1, 2))  # hessian + lam
            Xl = GH.index_select(0, gl).view(G, K, n, 2) - rhn[:, None]
        v = GH[:, 0] / GH[:, 1]
        upd = v.index_select(0, g.reshape(-1)).view(G, K, N).sum(1)
        f.add_(upd, alpha=cfg.eta / K)
        floo.add_((Xl[..., 0] / Xl[..., 1]).sum(1), alpha=cfg.eta / K)
        srow = torch.where(alive[:, None], slot_tab.index_select(0, tpos) + lbase, lbase + nkeep).reshape(-1)  # [GK]
        leavesT.index_copy_(0, srow, (g & (NLEAF - 1)).to(torch.uint8))  # stopped bags / unkept trees -> scratch row
        if rec is not None:
            am_all.index_copy_(0, tpos, torch.stack(ams, 1)[None])
            val_all.index_copy_(0, tpos, v.view(1, GK, NLEAF))
        tdone.add_(alive)
        if es:
            if yval is not None:  # all bags stop together, on the loss of the bag-averaged logit
                xl = f[:, n:n + nv].mean(0)
                loss = torch.addcmul(F.softplus(xl), yval, xl, value=-1.0).mean().expand(G)
            else:
                loss = torch.addcmul(F.softplus(floo), yG, floo, value=-1.0).mean(1)  # BCE with logits, per bag
            c = chk_tab.index_select(0, tpos) & alive
            better = c & (loss < best_loss)
            t1 = tpos + 1
            dead = c & ~better & (t1 - best_t >= cfg.patience)
            torch.where(better, loss, best_loss, out=best_loss)
            torch.where(better, t1, best_t, out=best_t)
            torch.where(better[:, None], f, f_best, out=f_best)
            torch.where(better[:, None], floo, floo_best, out=floo_best)
            alive.logical_and_(~dead)
        tpos.add_(1)

    r0 = 0
    if not _GRAPH_WARM_BAG:
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            rnd()  # round 0 eager on a side stream (graph warm-up), once per process
        torch.cuda.current_stream().wait_stream(st)
        _GRAPH_WARM_BAG = True
        r0 = 1
    t_run = r0
    if T > r0:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=kernels.capture_stream()):
            rnd()
        known = 0  # max over bags of the best round at the last sync: no bag-wide stop before known + patience
        for t in range(r0, T):
            gr.replay()
            t_run = t + 1
            if es and chk[t] and t_run < T and t_run - known >= cfg.patience:
                na, known = torch.stack([alive.sum(), best_t.max()]).tolist()
                if na == 0:
                    break
        del gr
    td = tdone.tolist()
    bt = best_t.tolist() if es else [0] * G
    if rec is not None:
        am = am_all[:t_run]
        jj = am // (B - 1)
        rec["t_done"] = td
        rec["col"] = featsT[:t_run].reshape(t_run, GK, nf).gather(2, jj)
        rec["thr"], rec["val"] = am - jj * (B - 1), val_all[:t_run]
    lv3 = leavesT.view(G, nkeep + 1, N)
    out = []
    for gi in range(G):
        if es and bt[gi] > 0:
            tb, fo, flo = bt[gi], f_best[gi].clone(), floo_best[gi].clone()
        else:
            tb, fo, flo = td[gi], f[gi].clone(), floo[gi].clone()
        if cfg.keep_all:
            lv = lv3[gi, keep_sel(tb, K, cfg.keep_trees).to(dev)]
        else:
            lv = lv3[gi, :nkeep]
            got = torch.zeros(nkeep, dtype=torch.bool)
            sd = slot[: td[gi] * K]
            got[sd[sd < nkeep]] = True
            if not bool(got.all()):  # early stop left later leaf slots empty -> reuse recorded trees cyclically
                have = torch.nonzero(got).flatten()
                if len(have):
                    miss = torch.nonzero(~got).flatten()
                    lv[miss.to(dev)] = lv[have[torch.arange(len(miss)) % len(have)].to(dev)]
        out.append((fo, flo, lv.T.contiguous(), tb, imp.view(G, D)[gi]))
    TB_LOG.extend(o[3] for o in out)
    return out


@torch.no_grad()
def backbone7_bag(x, y, n, cfg: Cfg, seeds, rec=None, yval=None):
    """S11: list of backbone7(x, y, n, cfg, seed=s) dicts for s in seeds, from one batched fit (shared quantiles)."""
    u, z, bins = quantile_feats(x[:n], x, cfg.B, cfg.nan_bin)
    hb = bins if cfg.B == 32 else (bins * 32 // cfg.B).clamp(0, 31)
    return [dict(z=z, bins=hb, f=f, oof=floo, leaves=lv, t_best=tb, imp=im)
            for f, floo, lv, tb, im in fit_bag(bins, y[:n].float(), n, cfg, seeds, rec=rec, yval=yval)]
