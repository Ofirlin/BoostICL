"""S5 / S3-arms: HyperBoost = exact boosting backbone + zero-initialised learned corrections.

    logit_q = f_boost(q) + g * (D_global(q) + D_local(q) + D_leaf(q))        (all D heads zero-init -> exact rule)

Per-table inputs (from the s5 cache): z [N,C] normal scores, bins [N,C] (32 quantile bins), y [n], f [N] full-fit
logits, oof [n] 5-fold cross-fitted logits, leaves [N,64] leaf ids of 64 of the backbone's 256 trees.
Base logit b = oof on training rows, f on queries; residual r = y - sigmoid(oof), h = p(1-p).

Components
  FeatTok   per-feature statistic tokens -> 2-layer transformer across FEATURES (+ a dataset token).
            tok='free': label-free statistics only (bin occupancy, ties)  -> a shared, dataset-agnostic encoder
            tok='sup' : + per-bin label rate, per-bin cross-fitted residual, corr(z, y / r / oof) -> hypernetwork
  RowEnc    generated low-rank first layer: h_i = sum_j psi(z_ij) P_j Q_j / sqrt(C), P_j [16x8], Q_j [8xH] from e_j,
            + base-logit embedding, FiLM from the dataset token.  Only evaluated on the rows that are needed.
  global    MLP(h_q) -> D_global
  local     tree-induced local ICL: per query, 8 random trees x 8 training rows sampled from the query's leaf
            (64 context rows, O(Q*64)); context tokens carry y, cross-fitted residual, base logit and the
            shared-leaf fraction; 2 cross-attention layers -> D_local.  part='random': leaves of 64 random
            oblivious depth-6 trees instead of the boosting trees (control).
  leaf      leaf hypernetwork: for 32 trees x 64 leaves, per (leaf, feature) residual-moment statistics
            (h-weighted mean/var of z_j, residual covariance, univariate Newton slope) -> generated local linear
            predictor a_l + sum_j beta_lj (z_j - m_lj) -> D_leaf = mean over trees.

Arms: A free+global | B sup+global | C free+local | D sup+global+local | E sup+leaf | F free+local(random)
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_M31 = (1 << 31) - 1
EXACT = int(os.environ.get("BOOSTICL_EXACT", "1"))  # S31: order-independent (fixed-point) sums on CUDA
_BSC = float(2 ** 40)  # fixed-point scale of the per-bin label / residual / hessian sums


def _mix31(x):
    """Integer hash on int64 tensors holding values < 2**31 (every product stays < 2**62, no overflow)."""
    for mul in (0x2C1B3C6D, 0x297A2D39, 0x5BD1E995 & _M31):
        x = x ^ (x >> 15)
        x = (x * mul) & _M31
    return x ^ (x >> 16)


def _hash_unif(kq, seed, per_tree):
    """kq [Q,R] int leaf keys -> two [Q,R,per_tree] uniforms in [0,1), a function of (seed, the row of kq) only."""
    Q, R = kq.shape
    dev = kq.device
    k = kq.long() & _M31
    row = torch.full((Q,), seed & _M31, dtype=torch.long, device=dev)
    for r in range(R):  # order-dependent fold over the query's own leaf keys
        row = _mix31(row ^ k[:, r])
    slot = torch.arange(R, device=dev).view(1, R, 1) * (2 * per_tree) + torch.arange(2 * per_tree, device=dev).view(1, 1, -1)
    x = _mix31(row.view(Q, 1, 1) ^ _mix31(slot + 0x3243F6A8))
    u = (x >> 7).float() / float(1 << 24)  # 24 bits: exact in float32, strictly below 1
    return u[..., :per_tree], u[..., per_tree:]

ARMS = {
    "A": dict(tok="free", use=("global",), part="boost"),
    "B": dict(tok="sup", use=("global",), part="boost"),
    "C": dict(tok="free", use=("local",), part="boost"),
    "D": dict(tok="sup", use=("global", "local"), part="boost"),
    "E": dict(tok="sup", use=("leaf",), part="boost"),
    "F": dict(tok="free", use=("local",), part="random"),
    # S10: D + amortised per-column gate (hard concrete / STG) on the row encoder, and/or RFF cell embedding
    "Dg": dict(tok="sup", use=("global", "local"), part="boost", gate="hc"),
    "Ds": dict(tok="sup", use=("global", "local"), part="boost", gate="stg"),
    "Dr": dict(tok="sup", use=("global", "local"), part="boost", emb="rff"),
    "Dgr": dict(tok="sup", use=("global", "local"), part="boost", gate="hc", emb="rff"),
    # S11: D + big-context ICL: every query cross-attends over up to kbig training rows (uniform subsample), with a
    # learned per-head tree-kernel bias (fraction of 16 backbone trees where query and context row share a leaf) and
    # one induced-set (ISAB) mixing layer over the context; zero-init so the arm starts at P0 like the others.
    "Db": dict(tok="sup", use=("global", "local", "big"), part="boost"),
}
HC_BETA, HC_GAMMA, HC_ZETA = 2 / 3, -0.1, 1.1
NB16 = 16


def mlp(i, h, o, zero=False):
    m = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero:
        nn.init.zeros_(m[-1].weight)
        nn.init.zeros_(m[-1].bias)
    return m


def _corr(a, b):
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    return (a * b).sum(0) / (a.pow(2).sum(0).sqrt() * b.pow(2).sum(0).sqrt() + 1e-6)


class RFFCell(nn.Module):
    """S10: scalar cell embedding from random Fourier features with learnable frequencies (PLR-style):
    z -> [z, sin(w z + b), cos(w z + b)] -> MLP -> m."""
    def __init__(self, m, k=16, scale=2.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k) * scale)
        self.b = nn.Parameter(torch.rand(k) * 2 * math.pi)
        self.net = mlp(1 + 2 * k, 32, m)

    def forward(self, x):  # x [...,1]
        ang = x * self.w + self.b
        return self.net(torch.cat([x, torch.sin(ang), torch.cos(ang)], -1))


def rand_leaves(bins, ntree=64, depth=6, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = bins.shape[1]
    fe = torch.randint(0, C, (ntree, depth), generator=g).to(bins.device)
    th = torch.randint(4, 28, (ntree, depth), generator=g).to(bins.device)
    bits = (bins[:, fe] > th).long()  # [N,ntree,depth]
    return (bits * (2 ** torch.arange(depth, device=bins.device))).sum(-1)


class HyperBoost(nn.Module):
    def __init__(self, arm="D", d=64, H=128, m=16, rank=8, layers=2, heads=4, trees=8, per_tree=8, leaf_trees=32):
        super().__init__()
        cfg = ARMS[arm]
        self.arm, self.tok, self.use, self.part = arm, cfg["tok"], cfg["use"], cfg["part"]
        self.fgate, self.emb = cfg.get("gate"), cfg.get("emb", "mlp")
        self.aux = torch.zeros(())
        self.d, self.H, self.m, self.rank, self.heads = d, H, m, rank, heads
        self.trees, self.per_tree, self.leaf_trees = trees, per_tree, leaf_trees
        nstat = NB16 + 2 + (2 * NB16 + 3 if self.tok == "sup" else 0)
        ndst = 2 + (3 if self.tok == "sup" else 0)
        self.tok_in = mlp(nstat, 2 * d, d)
        self.ds_in = mlp(ndst, 2 * d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.fenc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.fln = nn.LayerNorm(d)
        need_rows = "global" in self.use or "local" in self.use or "big" in self.use
        if need_rows:
            self.cell = RFFCell(m) if self.emb == "rff" else mlp(1, 32, m)
            if self.fgate:
                self.gmlp = mlp(d, d, 1)
                nn.init.zeros_(self.gmlp[-1].weight)
                nn.init.constant_(self.gmlp[-1].bias, 3.0 if self.fgate == "hc" else 0.5)  # start fully open
            self.genP = nn.Linear(d, m * rank)
            self.genQ = nn.Linear(d, rank * H)
            self.base_emb = mlp(3, H, H)
            self.film = nn.Linear(d, 2 * H)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            self.rln = nn.LayerNorm(H)
        if "global" in self.use:
            self.ghead = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1))
            nn.init.zeros_(self.ghead[-1].weight)
            nn.init.zeros_(self.ghead[-1].bias)
        if "local" in self.use:
            self.rproj = nn.Linear(H, d)
            self.ctx_in = mlp(2 * d + 5, 2 * d, d)
            self.xattn = nn.ModuleList()
            for _ in range(layers):
                self.xattn.append(nn.ModuleDict(dict(lnq=nn.LayerNorm(d), lnk=nn.LayerNorm(d), q=nn.Linear(d, d),
                                                     kv=nn.Linear(d, 2 * d), o=nn.Linear(d, d), lnf=nn.LayerNorm(d),
                                                     ff=mlp(d, 4 * d, d))))
            self.lhead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            nn.init.zeros_(self.lhead[-1].weight)
            nn.init.zeros_(self.lhead[-1].bias)
        if "big" in self.use:
            self.kbig, self.kmin, self.btrees, self.bchunk = 4096, 512, 16, 4096
            self.bproj = nn.Linear(H, d)
            self.bctx_in = mlp(d + 4, 2 * d, d)
            self.ind = nn.Parameter(torch.randn(16, d) * 0.1)
            mk = lambda: nn.ModuleDict(dict(lnq=nn.LayerNorm(d), lnk=nn.LayerNorm(d), q=nn.Linear(d, d),
                                            kv=nn.Linear(d, 2 * d), o=nn.Linear(d, d), lnf=nn.LayerNorm(d),
                                            ff=mlp(d, 4 * d, d)))
            self.isab = nn.ModuleList([mk(), mk()])  # inducing <- context, context <- inducing
            self.bx = nn.ModuleList([mk() for _ in range(layers)])
            self.bshare = nn.Parameter(torch.full((layers, heads), 2.0))
            self.bhead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            nn.init.zeros_(self.bhead[-1].weight)
            nn.init.zeros_(self.bhead[-1].bias)
        if "leaf" in self.use:
            dl = 32
            self.lf_in = nn.Linear(6, dl)
            self.lf_e = nn.Linear(d, dl)
            self.lf_tok = mlp(dl, 2 * dl, dl)
            self.lf_ctx = mlp(dl + 3, 2 * dl, dl)
            self.lf_beta = mlp(2 * dl, 2 * dl, 1, zero=True)
            self.lf_a = mlp(dl, 2 * dl, 1, zero=True)
        self.gate = nn.Parameter(torch.ones(()))

    # ------------------------------------------------------------------ dataset / feature tokens
    def feature_tokens(self, z, bins, y, n, r, h, b):
        C = z.shape[1]
        dev = z.device
        bt = bins[:n]
        col = torch.arange(C, device=dev)[None]
        i32 = (col * 32 + bt).flatten()
        cnt32 = torch.zeros(C * 32, device=dev).index_add_(0, i32, torch.ones(i32.numel(), device=dev)).view(C, 32)
        cnt = cnt32.view(C, NB16, 2).sum(-1)
        frac = cnt / n
        nuniq = (cnt32 > 0).float().sum(-1, keepdim=True) / 32
        ent = -(frac.clamp_min(1e-9) * frac.clamp_min(1e-9).log()).sum(-1, keepdim=True) / math.log(NB16)
        st = [frac * 4, nuniq, ent]
        ds = [torch.full((1,), math.log(n) / 9, device=dev), torch.full((1,), math.log(C) / 4, device=dev)]
        if self.tok == "sup":
            i16 = (col * NB16 + bt // 2).flatten()
            def bsum(v):
                if EXACT and dev.type == "cuda":  # S31: exact fixed-point sums (|v| <= 1), same in every run
                    q = torch.round(v.double() * _BSC).to(torch.int64)
                    o = torch.zeros(C * NB16, device=dev, dtype=torch.int64).index_add_(0, i16, q[:, None].expand(n, C).flatten())
                    return (o.double() / _BSC).float().view(C, NB16)
                return torch.zeros(C * NB16, device=dev).index_add_(0, i16, v[:, None].expand(n, C).flatten()).view(C, NB16)
            ybar = y.mean()
            dev_y = (bsum(y) + 5 * ybar) / (cnt + 5) - ybar
            rb = bsum(r) / (bsum(h) + 1.0)
            zt = z[:n]
            cy, cr, cf = _corr(zt, y[:, None]), _corr(zt, r[:, None]), _corr(zt, b[:n, None])
            st += [dev_y * 4, rb * 4, cy[:, None], cr[:, None], cf[:, None]]
            p = torch.sigmoid(b[:n])
            ll = -(y * p.clamp_min(1e-6).log() + (1 - y) * (1 - p).clamp_min(1e-6).log()).mean()
            ds += [ybar[None], h.mean()[None] * 4, ll[None]]
        tok = self.tok_in(torch.cat(st, -1))  # [C,d]
        dtok = self.ds_in(torch.cat(ds))[None]  # [1,d]
        e = self.fenc(torch.cat([dtok, tok], 0)[None])[0]
        e = self.fln(e)
        return e[1:], e[0]

    # ------------------------------------------------------------------ S10 per-column gate
    def col_gate(self, e):
        la = self.gmlp(e).squeeze(-1)  # [C]
        if self.fgate == "hc":  # hard concrete (Louizos et al. 2018)
            if self.training:
                u = torch.rand_like(la).clamp(1e-6, 1 - 1e-6)
                sg = torch.sigmoid((u.log() - (1 - u).log() + la) / HC_BETA)
            else:
                sg = torch.sigmoid(la)
            g = (sg * (HC_ZETA - HC_GAMMA) + HC_GAMMA).clamp(0, 1)
            self.aux = torch.sigmoid(la - HC_BETA * math.log(-HC_GAMMA / HC_ZETA)).mean()
        else:  # STG (Yamada et al. 2020): clamp(mu + 0.5 + sigma*eps, 0, 1), sigma 0.5
            g = (la + 0.5 + (0.5 * torch.randn_like(la) if self.training else 0)).clamp(0, 1)
            self.aux = 0.5 * (1 + torch.erf((la + 0.5) / 0.5 / math.sqrt(2))).mean()
        return g

    # ------------------------------------------------------------------ generated row encoder
    def row_embed(self, zr, br, e, c, g=None):
        C = zr.shape[1]
        P = self.genP(e).view(C, self.m, self.rank)
        Qm = self.genQ(e).view(C, self.rank, self.H)
        cell = self.cell(zr[..., None])  # [R,C,m]
        a = torch.einsum("rcm,cmk->rck", cell, P)
        if g is not None:
            a = a * g[None, :, None]
            hr = torch.einsum("rck,ckh->rh", a, Qm) / g.sum().clamp_min(1.0).sqrt()
        else:
            hr = torch.einsum("rck,ckh->rh", a, Qm) / math.sqrt(C)
        bb = torch.stack([br / 4, (br / 4) ** 2, torch.sigmoid(br)], -1)
        gam, bet = self.film(c).chunk(2, -1)
        return self.rln(hr + self.base_emb(bb)) * (1 + gam) + bet

    # ------------------------------------------------------------------ neighbours from leaf co-membership
    def sample_ctx(self, Ltr, Lq, gen):
        n, T = Ltr.shape
        Q = Lq.shape[0]
        dev = Ltr.device
        tsel = torch.randperm(T, generator=gen)[: self.trees].to(dev)
        R = len(tsel)
        key = Ltr[:, tsel] + torch.arange(R, device=dev) * 64  # [n,R]
        flat = key.T.flatten()  # tree-major
        order = torch.argsort(flat, stable=True) % n
        counts = torch.bincount(flat, minlength=R * 64)
        starts = torch.cumsum(counts, 0) - counts
        kq = Lq[:, tsel] + torch.arange(R, device=dev) * 64  # [Q,R]
        c, s = counts[kq], starts[kq]
        if getattr(self, "ctx_hash", False):
            # S19d: inductive draws. Each query's uniforms come from a hash of (seed, its own leaf ids in the selected
            # trees, tree slot, draw), never from the batch RNG, so a query's context does not depend on its position,
            # the batch size or duplicate rows (TabArena audit_transduction). Distribution unchanged: uniform per draw.
            s0 = int(torch.randint(0, 2 ** 30, (1,), generator=gen))
            u, ur = _hash_unif(kq, s0, self.per_tree)
        else:
            u = torch.rand(Q, R, self.per_tree, generator=gen).to(dev)
            ur = None
        pos = s[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
        idx = order[pos.clamp_max(order.numel() - 1)]
        rnd = ((ur if ur is not None else torch.rand(Q, R, self.per_tree, generator=gen).to(dev)) * n).long()
        idx = torch.where(c[..., None] > 0, idx, rnd)
        return idx.view(Q, R * self.per_tree)

    # ------------------------------------------------------------------ S11 big-context block
    def _attn(self, blk, q, kv, bias=None):
        """q [B,Lq,d], kv [B,Lk,d] -> pre-norm cross-attention + FF residual block."""
        B, Lq, d = q.shape
        Lk, dh = kv.shape[1], self.d // self.heads
        qq = blk["q"](blk["lnq"](q)).view(B, Lq, self.heads, dh).transpose(1, 2)
        k_, v_ = blk["kv"](blk["lnk"](kv)).view(B, Lk, 2, self.heads, dh).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(qq, k_, v_, attn_mask=bias).transpose(1, 2).reshape(B, Lq, d)
        q = q + blk["o"](att)
        return q + blk["ff"](blk["lnf"](q))

    def big_ctx_idx(self, n, gen, dev):
        if self.training:
            lo, hi = math.log(self.kmin), math.log(self.kbig)
            k = int(math.exp(lo + (hi - lo) * float(torch.rand((), generator=gen))))
        else:
            k = self.kbig
        k = min(n, k)
        if k >= n:
            return torch.arange(n, device=dev)
        return torch.randperm(n, generator=gen)[:k].to(dev)

    def big_delta(self, hq, hb, bidx, y, r, b, h, L, n):
        kv = self.bctx_in(torch.cat([self.bproj(hb), torch.stack([y[bidx] * 2 - 1, r[bidx] * 2, b[bidx] / 4,
                                                                  h[bidx] * 4], -1)], -1))[None]  # [1,Kc,d]
        ind = self._attn(self.isab[0], self.ind[None], kv)
        kv = self._attn(self.isab[1], kv, ind)
        q = self.bproj(hq)[None]  # [1,Q,d]
        Lc = L[bidx, : self.btrees]
        Lq = L[n:, : self.btrees]
        out = []
        for s in range(0, q.shape[1], self.bchunk):
            e = min(q.shape[1], s + self.bchunk)
            share = (Lq[s:e, None, :] == Lc[None]).float().mean(-1)  # [q,Kc]
            qc = q[:, s:e]
            for li, blk in enumerate(self.bx):
                qc = self._attn(blk, qc, kv, (self.bshare[li][:, None, None] * share[None])[None].to(qc.dtype))
            out.append(qc[0])
        return self.bhead(torch.cat(out)).squeeze(-1)

    # ------------------------------------------------------------------ leaf hypernetwork
    def leaf_delta(self, z, n, r, h, L, e, chunk=8):
        C = z.shape[1]
        dev = z.device
        sel = torch.arange(0, L.shape[1], max(1, L.shape[1] // self.leaf_trees), device=dev)[: self.leaf_trees]
        Ls = L[:, sel]
        Tn = Ls.shape[1]
        zt = z[:n]
        vals = torch.cat([h[:, None], r[:, None], torch.ones(n, 1, device=dev), h[:, None] * zt, h[:, None] * zt * zt, r[:, None] * zt], 1)
        exact = EXACT and dev.type == "cuda"
        if exact:
            # S31: CUDA index_add_ sums floats in a different order every run, and Vz below amplifies the rounding
            # (hzz / Sh - Mz^2), so the same fit gave predictions ~1e-4 apart. Fixed-point int64 sums are exact in any
            # order: |value| * sc <= 2^45 and up to 2^17 rows keep every leaf sum below 2^62.
            sc = torch.exp2(torch.floor(45 - max(0, (n - 1).bit_length() - 17)
                                        - torch.log2(vals.abs().amax().double().clamp_min(1.0))))
            vals = torch.round(vals.double() * sc).to(torch.int64)
        S = torch.zeros(Tn * 64, vals.shape[1], device=dev, dtype=vals.dtype)
        for t0 in range(0, Tn, chunk):
            t1 = min(Tn, t0 + chunk)
            gid = (Ls[:n, t0:t1] + torch.arange(t0, t1, device=dev) * 64).flatten()
            S.index_add_(0, gid, vals[:, None, :].expand(n, t1 - t0, vals.shape[1]).reshape(-1, vals.shape[1]))
        if exact:
            S = (S.double() / sc).float()
        Sh, Sr, cnt = S[:, 0], S[:, 1], S[:, 2]
        hz, hzz, rz = S[:, 3:3 + C], S[:, 3 + C:3 + 2 * C], S[:, 3 + 2 * C:]
        Mz = hz / (Sh[:, None] + 1e-3)
        Vz = (hzz / (Sh[:, None] + 1e-3) - Mz ** 2).clamp_min(0)
        Czr = rz - Mz * Sr[:, None]
        slope = Czr / (Sh[:, None] * Vz + 3.0)
        newton = Sr / (Sh + 1.0)
        lc = torch.log1p(cnt) / 5
        phi = torch.stack([slope.clamp(-5, 5), Czr / (Sh[:, None] + 1).sqrt(), Vz, Mz, lc[:, None].expand(-1, C),
                           newton[:, None].expand(-1, C)], -1)  # [M,C,6]
        t = self.lf_tok(F.gelu(self.lf_in(phi) + self.lf_e(e)[None]))  # [M,C,dl]
        pooled = t.mean(1)
        lctx = self.lf_ctx(torch.cat([pooled, newton[:, None], lc[:, None], (Sh / (cnt + 1))[:, None]], -1))
        beta = self.lf_beta(torch.cat([t, lctx[:, None].expand(-1, C, -1)], -1)).squeeze(-1)  # [M,C]
        a = self.lf_a(lctx).squeeze(-1)
        gq = Ls[n:] + torch.arange(Tn, device=dev) * 64  # [Q,Tn]
        zq = z[n:]
        val = a[gq] + (beta[gq] * (zq[:, None, :] - Mz[gq])).sum(-1)
        return val.mean(1)

    # ------------------------------------------------------------------ forward
    def forward(self, tab, seed=None, parts=False):
        z, bins, y, n = tab["z"], tab["bins"], tab["y"], tab["n"]
        N = z.shape[0]
        dev = z.device
        b = torch.cat([tab["oof"], tab["f"][n:]])
        p = torch.sigmoid(tab["oof"])
        r, h = y - p, p * (1 - p)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,))))
        e, c = self.feature_tokens(z, bins, y, n, r, h, b)
        delta = torch.zeros(N - n, device=dev)
        out = {}
        L = None
        if "local" in self.use or "leaf" in self.use:
            L = tab["leaves"] if self.part == "boost" else rand_leaves(bins, seed=int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
        if "global" in self.use or "local" in self.use or "big" in self.use:
            qidx = torch.arange(n, N, device=dev)
            if "local" in self.use:
                ctx = self.sample_ctx(L[:n], L[n:], gen)  # [Q,K] train-row indices
                rows = torch.cat([qidx, ctx.flatten()])
            else:
                rows = qidx
            if "big" in self.use:
                bidx = self.big_ctx_idx(n, gen, dev)
                nb0 = rows.numel()
                rows = torch.cat([rows, bidx])
            uniq, inv = torch.unique(rows, return_inverse=True)
            gcol = self.col_gate(e) if self.fgate else None
            hr = self.row_embed(z[uniq], b[uniq], e, c, gcol)
            hq = hr[inv[: N - n]]
            if "global" in self.use:
                out["global"] = self.ghead(hq).squeeze(-1)
            if "big" in self.use:
                out["big"] = self.big_delta(hq, hr[inv[nb0:]], bidx, y, r, b, h, L, n)
            if "local" in self.use:
                Kc = ctx.shape[1]
                hk = self.rproj(hr[inv[N - n:nb0 if "big" in self.use else None]]).view(N - n, Kc, self.d)
                q = self.rproj(hq)
                share = (L[ctx] == L[n:][:, None, :]).float().mean(-1)  # [Q,K]
                aux = torch.stack([y[ctx] * 2 - 1, r[ctx] * 2, b[ctx] / 4, h[ctx] * 4, share * 2 - 1], -1)
                kv = self.ctx_in(torch.cat([hk, hk - q[:, None], aux], -1))
                dh = self.d // self.heads
                for blk in self.xattn:
                    qq = blk["q"](blk["lnq"](q)).view(-1, self.heads, 1, dh)
                    k_, v_ = blk["kv"](blk["lnk"](kv)).view(-1, Kc, 2, self.heads, dh).permute(2, 0, 3, 1, 4)
                    att = F.scaled_dot_product_attention(qq, k_, v_).reshape(-1, self.d)
                    q = q + blk["o"](att)
                    q = q + blk["ff"](blk["lnf"](q))
                out["local"] = self.lhead(q).squeeze(-1)
        if "leaf" in self.use:
            out["leaf"] = self.leaf_delta(z, n, r, h, L, e)
        for v in out.values():
            delta = delta + v
        logit = b[n:] + self.gate * delta
        return (logit, out) if parts else logit


def build(arm, **kw):
    if arm == "pfn":
        import bmodels
        return bmodels.NanoPFN(**kw)
    return HyperBoost(arm, **kw)


def pfn_forward(model, tab):
    z = tab["z"]
    cm = torch.ones(1, z.shape[1], dtype=torch.bool, device=z.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(z[None], tab["y"][None], cm)[0].float()
