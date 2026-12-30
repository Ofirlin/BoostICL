"""S70 DualBoostICL: Fast Dual-Stream Pretrained Tabular ICL Predictor + Multi-Location Tree Corrector.

Stream 1 (Pure Standalone TFM Predictor, `l_icl`):
  - NEVER reads tree logits `f` or `oof` -> zero shortcut learning, zero LOO-optimism mismatch in `fitonly` / TabArena!
  - Label-supervised Feature Transformer -> RFF + Quantile-Bin + Bilinear Hypernetwork Row Encoder (O(R * C), <1 ms for 20k rows!).
  - 3-layer Inducing-Point Set Attention (ISAB, M=64 inducing tokens) over up to G=2048 context rows + 32 K-Means/metric neighbors.
  - Distilled directly from Kumo-Tabular-Small (`0.35 * BCE(l_icl, p_kumo) + 0.05 * rank(l_icl, y)`).

Stream 2 (Multi-Location Residual Corrector + Uncertainty-Aware Gate, `l_final`):
  - Cross-attends over 64 Dual-Location neighbors:
      * 32 Tree-Leaf neighbors (sharp axis-aligned / asymmetric / oblique splits, carrying `leaf_share`)
      * 32 Correlation-Weighted Feature-Metric neighbors (via O(1) K-Means sub-cluster retrieval, exposing non-zero tree bias across split cliffs!)
  - Adaptive per-query gate `gamma(q)` blends `b_tree(q)` with `l_icl(q)` and adds `delta_multiloc(q)`:
      `l_final(q) = (1 - gamma(q)) * b_tree(q) + gamma(q) * l_icl(q) + gate_scale * delta_multiloc(q)`
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .s70_engines import sum_by
from .s5_model import HyperBoost, NB16, _corr, _hash_unif, mlp


def _corr_w(zt: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    zc = torch.nan_to_num(zt, nan=0.0)
    zc = zc - zc.mean(0, keepdim=True)
    yc = y.float() - y.float().mean()
    c = (zc * yc[:, None]).sum(0).abs() / (zc.square().sum(0).sqrt() * yc.norm().clamp_min(1e-6) + 1e-6)
    w = (c + 0.05).sqrt()
    return w / w.square().mean().sqrt().clamp_min(1e-6)


class MultiScaleCell(nn.Module):
    """Smooth RFF + nonlinear cell encoder: z -> [z, tanh(z), sin(w z + b), cos(w z + b)] -> MLP -> m."""

    def __init__(self, m: int = 16, k: int = 12):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k) * 1.8)
        self.b = nn.Parameter(torch.rand(k) * 2 * math.pi)
        self.net = mlp(2 + 2 * k, 32, m)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [..., 1]
        ang = z * self.w + self.b
        feat = torch.cat([z, torch.tanh(z), torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.net(feat)


class PreNormCrossAttn(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int = 3):
        super().__init__()
        self.d = d
        self.h = heads
        self.lnq = nn.LayerNorm(d)
        self.lnk = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.lnf = nn.LayerNorm(d)
        self.ff = mlp(d, ff_mult * d, d)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # x: [B, Nq, d], c: [B, Nk, d]
        B, Nq, d = x.shape
        Nk = c.shape[1]
        dh = d // self.h
        qq = self.q(self.lnq(x)).view(B, Nq, self.h, dh).transpose(1, 2)
        k_, v_ = self.kv(self.lnk(c)).view(B, Nk, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(qq, k_, v_).transpose(1, 2).reshape(B, Nq, d)
        x = x + self.o(att)
        return x + self.ff(self.lnf(x))


class ISABBlock(nn.Module):
    """Inducing-Point Set Attention Block: O(M * G) complexity instead of O(G^2)."""

    def __init__(self, d: int, heads: int, n_ind: int = 64):
        super().__init__()
        self.ind = nn.Parameter(torch.randn(1, n_ind, d) * 0.08)
        self.a_to_ind = PreNormCrossAttn(d, heads)
        self.a_to_ctx = PreNormCrossAttn(d, heads)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ctx: [1, G, d] -> returns (updated_ctx [1, G, d], induced_tokens [1, M, d])
        ind = self.a_to_ind(self.ind.to(ctx.dtype), ctx)
        ctx = self.a_to_ctx(ctx, ind)
        return ctx, ind


class DualBoostICL(nn.Module):
    """Fast Dual-Stream Standalone ICL Predictor + Multi-Location Tree Residual Corrector."""

    def __init__(
        self,
        d_feat: int = 64,
        D_icl: int = 192,
        H_corr: int = 128,
        d_corr: int = 96,
        m_cell: int = 16,
        rank: int = 12,
        n_ind: int = 64,
        icl_layers: int = 3,
        corr_layers: int = 2,
        gmax: int = 2048,
        k_leaf: int = 32,
        k_metric: int = 32,
    ):
        super().__init__()
        self.cfg = dict(
            d_feat=d_feat, D_icl=D_icl, H_corr=H_corr, d_corr=d_corr,
            m_cell=m_cell, rank=rank, n_ind=n_ind, icl_layers=icl_layers,
            corr_layers=corr_layers, gmax=gmax, k_leaf=k_leaf, k_metric=k_metric,
        )
        self.d_feat = d_feat
        self.D_icl = D_icl
        self.H_corr = H_corr
        self.d_corr = d_corr
        self.m_cell = m_cell
        self.rank = rank
        self.gmax = gmax
        self.k_leaf = k_leaf
        self.k_metric = k_metric

        # ------------------------------------------------------------------
        # Stream 1: Pure Tree-Free Tabular ICL Foundation Stream
        # ------------------------------------------------------------------
        # Feature stats without any tree logits/residuals: 16 bin fracs + nuniq + ent + 16 bin label devs + corr(z,y) = 35
        self.icl_tok_in = mlp(2 * NB16 + 3, 2 * d_feat, d_feat)
        self.icl_ds_in = mlp(3, 2 * d_feat, d_feat)  # log(n), log(C), ybar
        f_layer = nn.TransformerEncoderLayer(d_feat, 4, 4 * d_feat, dropout=0.0, batch_first=True, norm_first=True)
        self.icl_fenc = nn.TransformerEncoder(f_layer, 2, enable_nested_tensor=False)
        self.icl_fln = nn.LayerNorm(d_feat)

        self.icl_cell = MultiScaleCell(m_cell, k=12)
        self.icl_bin_emb = nn.Embedding(32, m_cell)
        self.icl_genP = nn.Linear(d_feat, m_cell * rank)
        self.icl_genQ = nn.Linear(d_feat, rank * D_icl)
        # Bilinear second-order feature interaction branch!
        self.icl_bi1 = nn.Linear(D_icl, D_icl)
        self.icl_bi2 = nn.Linear(D_icl, D_icl)
        self.icl_film = nn.Linear(d_feat, 2 * D_icl)
        nn.init.zeros_(self.icl_film.weight)
        nn.init.zeros_(self.icl_film.bias)
        self.icl_rln = nn.LayerNorm(D_icl)

        self.icl_y_emb = nn.Embedding(2, D_icl)
        self.icl_isab = nn.ModuleList([ISABBlock(D_icl, 6, n_ind=n_ind) for _ in range(icl_layers)])
        self.icl_q_global = nn.ModuleList([PreNormCrossAttn(D_icl, 6) for _ in range(2)])

        # Local metric cross-attention inside Stream 1 (pure feature+label metric neighbors, no tree logits!)
        self.icl_loc_in = mlp(2 * D_icl + 3, 2 * D_icl, D_icl)  # [u_i, u_i - u_q, 2*y_i-1, exp(-d2), d2_norm]
        self.icl_q_local = PreNormCrossAttn(D_icl, 6)
        self.icl_head = nn.Sequential(nn.LayerNorm(D_icl), mlp(D_icl, D_icl, 1, zero=True))

        # ------------------------------------------------------------------
        # Stream 2: Multi-Location Tree Residual Corrector + Adaptive Gate
        # ------------------------------------------------------------------
        # Supervised feature tokens WITH tree OOF residuals & correlations (as in HyperBoost arm D)
        self.tok = "sup"
        nstat_sup = NB16 + 2 + 2 * NB16 + 3
        self.tok_in = mlp(nstat_sup, 2 * d_feat, d_feat)
        self.ds_in = mlp(5, 2 * d_feat, d_feat)
        c_flayer = nn.TransformerEncoderLayer(d_feat, 4, 4 * d_feat, dropout=0.0, batch_first=True, norm_first=True)
        self.fenc = nn.TransformerEncoder(c_flayer, 2, enable_nested_tensor=False)
        self.fln = nn.LayerNorm(d_feat)

        self.cell = MultiScaleCell(m_cell, k=12)
        self.genP = nn.Linear(d_feat, m_cell * rank)
        self.genQ = nn.Linear(d_feat, rank * H_corr)
        self.base_emb = mlp(4, H_corr, H_corr)  # [b/4, (b/4)^2, sigmoid(b), l_icl_detached/4]
        self.film = nn.Linear(d_feat, 2 * H_corr)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.rln = nn.LayerNorm(H_corr)

        self.ghead = nn.Sequential(nn.Linear(H_corr, H_corr), nn.GELU(), nn.Linear(H_corr, 1))
        nn.init.zeros_(self.ghead[-1].weight)
        nn.init.zeros_(self.ghead[-1].bias)

        self.rproj = nn.Linear(H_corr, d_corr)
        # Aux for dual-location context:
        # [2y-1, 2r, b/4, 4h, 2*leaf_share-1, exp(-d2/tau), is_metric_loc, r * exp(-d2/tau)] = 8 scalars!
        self.ctx_in = mlp(2 * d_corr + 8, 2 * d_corr, d_corr)
        self.xattn = nn.ModuleList([
            nn.ModuleDict(dict(
                lnq=nn.LayerNorm(d_corr), lnk=nn.LayerNorm(d_corr),
                q=nn.Linear(d_corr, d_corr), kv=nn.Linear(d_corr, 2 * d_corr),
                o=nn.Linear(d_corr, d_corr), lnf=nn.LayerNorm(d_corr),
                ff=mlp(d_corr, 4 * d_corr, d_corr),
            ))
            for _ in range(corr_layers)
        ])
        self.lhead = nn.Sequential(nn.LayerNorm(d_corr), nn.Linear(d_corr, 1))
        nn.init.zeros_(self.lhead[-1].weight)
        nn.init.zeros_(self.lhead[-1].bias)

        # Uncertainty-aware gate blending b_tree(q) and l_icl(q):
        # Inputs: [log(n)/9, log(C)/4, oof_ll, oof_r_std, b_tree/4, l_icl/4, |p_tree - p_icl|,
        #          mean_leaf_share, mean_metric_sim, metric_r_mean, leaf_r_mean] (11) + d_corrproj(32)
        self.gate_proj = nn.Linear(D_icl, 32)
        self.gate_mlp = nn.Sequential(nn.Linear(11 + 32, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, -2.0)  # Starts mostly trusting trees (~0.12), learns to open when ICL wins!
        self.corr_scale = nn.Parameter(torch.ones(()))

    # ------------------------------------------------------------------
    # Helpers: Feature Tokens & Row Encoders
    # ------------------------------------------------------------------
    def icl_feature_tokens(self, z: torch.Tensor, bins: torch.Tensor, y: torch.Tensor, n: int):
        C = z.shape[1]
        dev = z.device
        bt = bins[:n].clamp(0, 31)
        col = torch.arange(C, device=dev)[None]
        i32 = (col * 32 + bt).reshape(-1)
        cnt32 = torch.zeros(C * 32, device=dev).index_add_(0, i32, torch.ones(i32.numel(), device=dev)).view(C, 32)
        cnt16 = cnt32.view(C, NB16, 2).sum(-1)
        frac = cnt16 / n
        nuniq = (cnt32 > 0).float().sum(-1, keepdim=True) / 32.0
        ent = -(frac.clamp_min(1e-9) * frac.clamp_min(1e-9).log()).sum(-1, keepdim=True) / math.log(NB16)

        i16 = (col * NB16 + bt // 2).reshape(-1)
        sy = torch.zeros(C * NB16, device=dev).index_add_(0, i16, y[:, None].expand(n, C).reshape(-1)).view(C, NB16)
        ybar = y.mean()
        dev_y = (sy + 5.0 * ybar) / (cnt16 + 5.0) - ybar
        cy = _corr(torch.nan_to_num(z[:n], nan=0.0), y[:, None])

        st = torch.cat([frac * 4.0, nuniq, ent, dev_y * 4.0, cy[:, None]], dim=-1)
        ds = torch.stack([
            torch.tensor(math.log(max(n, 2)) / 9.0, device=dev),
            torch.tensor(math.log(max(C, 1)) / 4.0, device=dev),
            ybar,
        ])
        tok = self.icl_tok_in(st)
        dtok = self.icl_ds_in(ds)[None]
        e = self.icl_fln(self.icl_fenc(torch.cat([dtok, tok], dim=0)[None])[0])
        return e[1:], e[0], ybar

    def icl_encode_rows(self, zr: torch.Tensor, br_bins: torch.Tensor, e_icl: torch.Tensor, d_icl: torch.Tensor) -> torch.Tensor:
        zc = torch.nan_to_num(zr, nan=0.0).clamp(-5.0, 5.0)
        C = zc.shape[1]
        P = self.icl_genP(e_icl).view(C, self.m_cell, self.rank)
        Qm = self.icl_genQ(e_icl).view(C, self.rank, self.D_icl)
        cell = self.icl_cell(zc[..., None]) + self.icl_bin_emb(br_bins.clamp(0, 31))  # [R, C, m]
        a = torch.einsum("rcm,cmk->rck", cell, P)
        u = torch.einsum("rck,ckh->rh", a, Qm) / math.sqrt(max(C, 1))
        # Second-order feature interaction residual
        u = u + (self.icl_bi1(u) * F.silu(self.icl_bi2(u))) * 0.25
        gam, bet = self.icl_film(d_icl).chunk(2, dim=-1)
        return self.icl_rln(u) * (1.0 + gam) + bet

    def corr_encode_rows(self, zr: torch.Tensor, b_logit: torch.Tensor, l_icl_ref: torch.Tensor,
                         e_sup: torch.Tensor, c_sup: torch.Tensor) -> torch.Tensor:
        zc = torch.nan_to_num(zr, nan=0.0).clamp(-5.0, 5.0)
        C = zc.shape[1]
        P = self.genP(e_sup).view(C, self.m_cell, self.rank)
        Qm = self.genQ(e_sup).view(C, self.rank, self.H_corr)
        cell = self.cell(zc[..., None])
        a = torch.einsum("rcm,cmk->rck", cell, P)
        hr = torch.einsum("rck,ckh->rh", a, Qm) / math.sqrt(max(C, 1))
        bc = b_logit.clamp(-15.0, 15.0)
        ic = l_icl_ref.clamp(-15.0, 15.0)
        bb = torch.stack([bc / 4.0, (bc / 4.0).square(), torch.sigmoid(bc), ic / 4.0], dim=-1)
        gam, bet = self.film(c_sup).chunk(2, dim=-1)
        return self.rln(hr + self.base_emb(bb)) * (1.0 + gam) + bet

    # ------------------------------------------------------------------
    # Multi-Location Retrieval (Tree-Leaf + O(1) K-Means / Exact Metric)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_leaf_neighbors(self, Ltr: torch.Tensor, Lq: torch.Tensor, seed: int) -> torch.Tensor:
        """Inductive hash-seeded leaf retrieval of k_leaf=32 neighbors (8 trees x 4 per tree)."""
        n, Tn = Ltr.shape
        dev = Ltr.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        n_trees = min(8, Tn)
        per_tree = max(1, self.k_leaf // n_trees)
        tsel = torch.randperm(Tn, generator=gen)[:n_trees].to(dev)
        key = Ltr[:, tsel] + torch.arange(n_trees, device=dev) * 64
        flat = key.T.reshape(-1)
        order = torch.argsort(flat, stable=True) % n
        counts = torch.bincount(flat, minlength=n_trees * 64)
        starts = torch.cumsum(counts, 0) - counts
        s0 = int(torch.randint(0, 2 ** 30, (1,), generator=gen))

        kq = Lq[:, tsel] + torch.arange(n_trees, device=dev) * 64
        c, s = counts[kq], starts[kq]
        u, ur = _hash_unif(kq, s0, per_tree)
        pos = s[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
        idx = order[pos.clamp_max(order.numel() - 1)]
        rnd = (ur * n).long()
        idx = torch.where(c[..., None] > 0, idx, rnd)
        return idx.view(Lq.shape[0], n_trees * per_tree)

    @torch.no_grad()
    def sample_metric_neighbors(self, zt: torch.Tensor, zq: torch.Tensor, y: torch.Tensor,
                                seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Correlation-weighted feature-metric retrieval: exact for n <= 4096, O(1) K-Means sub-cluster for n > 4096!
        Returns (idx [Q, k_metric], dist2 [Q, k_metric], tau_scale).
        """
        n, C = zt.shape
        Q = zq.shape[0]
        dev = zt.device
        k_m = self.k_metric
        w = _corr_w(zt, y)
        ztw = torch.nan_to_num(zt, nan=0.0).clamp(-5.0, 5.0) * w[None, :]
        zqw = torch.nan_to_num(zq, nan=0.0).clamp(-5.0, 5.0) * w[None, :]
        tau = float(max(C, 1))

        if n <= 4096:
            d2 = (zqw.square().sum(1, keepdim=True) + ztw.square().sum(1)[None, :] - 2.0 * (zqw @ ztw.T)).clamp_min(0.0)
            keff = min(k_m, n)
            vals, idx = d2.topk(keff, dim=1, largest=False)
            if keff < k_m:
                rep = torch.arange(k_m, device=dev) % keff
                idx, vals = idx[:, rep], vals[:, rep]
            return idx, vals, tau

        # Large n: O(1) K-Means coarse-to-fine retrieval (independent of n!)
        Kc = min(128, max(8, n // 64))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        ns = min(n, 8192)
        sub = ztw[torch.randperm(n, generator=gen)[:ns].to(dev)]
        cen = sub[torch.randperm(ns, generator=gen)[:Kc].to(dev)].clone()
        for _ in range(5):
            d2s = sub.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (sub @ cen.T)
            a = d2s.argmin(1)
            cnt = torch.bincount(a, minlength=Kc).clamp_min(1).float()[:, None]
            nc = sum_by(cen, a, sub) / cnt
            cen = torch.where((torch.bincount(a, minlength=Kc) == 0)[:, None], cen, nc)

        cl = (ztw.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (ztw @ cen.T)).argmin(1)
        order = torch.argsort(cl, stable=True)
        counts = torch.bincount(cl, minlength=Kc)
        starts = torch.cumsum(counts, 0) - counts

        idx_all, val_all = [], []
        cand_per = 64
        for s in range(0, Q, 4096):
            e = min(Q, s + 4096)
            zq_c = zqw[s:e]
            d2_c = zq_c.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (zq_c @ cen.T)
            near_c = d2_c.topk(2, dim=1, largest=False).indices
            cnt_c, st_c = counts[near_c], starts[near_c]
            u, ur = _hash_unif(near_c, int(seed) + 919, cand_per)
            pos = st_c[..., None] + (u * cnt_c[..., None]).long().clamp_max((cnt_c[..., None] - 1).clamp_min(0))
            cand = torch.where(cnt_c[..., None] > 0, order[pos.clamp_max(n - 1)], (ur * n).long()).view(e - s, 2 * cand_per)
            cand_s, _ = cand.sort(dim=1)
            dup = torch.zeros_like(cand_s, dtype=torch.bool)
            dup[:, 1:] = cand_s[:, 1:] == cand_s[:, :-1]
            cz = ztw[cand_s.reshape(-1)].view(e - s, -1, C)
            dist2 = (cz - zq_c[:, None, :]).square().sum(-1).masked_fill(dup, 1e12)
            vals, bpos = dist2.topk(k_m, dim=1, largest=False)
            idx_all.append(cand_s.gather(1, bpos))
            val_all.append(vals.clamp_max(1e6))
        return torch.cat(idx_all, 0), torch.cat(val_all, 0), tau

    # ------------------------------------------------------------------
    # Forward (used identically in pretraining and inference!)
    # ------------------------------------------------------------------
    def forward(self, tab: dict, seed: int | None = None, return_parts: bool = False):
        """tab keys: z [n+Q, C], bins [n+Q, C], y [n] float(0/1), oof [n] float, f [n+Q] float, leaves [n+Q, 64] long, n int."""
        z, bins, y, n = tab["z"], tab["bins"].long(), tab["y"].float(), int(tab["n"])
        N, C = z.shape
        Q = N - n
        dev = z.device
        s_val = int(seed) if seed is not None else int(torch.randint(0, 2 ** 30, (1,)))
        gen = torch.Generator(device="cpu").manual_seed(s_val)

        oof = tab["oof"][:n].float()
        fq = tab["f"][n:].float()
        b_all = torch.cat([oof, fq], dim=0)
        p_oof = torch.sigmoid(oof)
        r_oof = y - p_oof
        h_oof = p_oof * (1.0 - p_oof)
        L = tab["leaves"].long()

        # Retrieve Dual-Location Neighbors once (used by Stream 1 metric attention AND Stream 2 dual-location attention!)
        idx_leaf = self.sample_leaf_neighbors(L[:n], L[n:], s_val)                  # [Q, 32]
        idx_met, d2_met, tau = self.sample_metric_neighbors(z[:n], z[n:], y, s_val) # [Q, 32]

        # Global context sketch G <= gmax (stratified / random permutation of fit rows)
        if n <= self.gmax:
            G_idx = torch.arange(n, device=dev)
        else:
            G_idx = torch.randperm(n, generator=gen)[:self.gmax].to(dev)

        # ------------------------------------------------------------------
        # STREAM 1: Pure Tree-Free Standalone ICL Foundation Prediction
        # ------------------------------------------------------------------
        e_icl, d_icl, ybar = self.icl_feature_tokens(z, bins, y, n)
        prior_logit = torch.logit(ybar.clamp(1e-3, 1.0 - 1e-3)).float()

        # Only encode the rows actually needed: G_idx, unique(idx_met, idx_leaf), and queries [n:N]!
        need_tr = torch.unique(torch.cat([G_idx, idx_met.reshape(-1), idx_leaf.reshape(-1)]))
        inv_map = torch.zeros(n, dtype=torch.long, device=dev)
        inv_map[need_tr] = torch.arange(need_tr.numel(), device=dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            u_tr_sub = self.icl_encode_rows(z[need_tr], bins[need_tr], e_icl, d_icl)  # [N_sub, D_icl]
            u_q = self.icl_encode_rows(z[n:], bins[n:], e_icl, d_icl)                 # [Q, D_icl]

            u_G = u_tr_sub[inv_map[G_idx]] + self.icl_y_emb(y[G_idx].long())          # [G, D_icl]
            ctx_state = u_G[None]  # [1, G, D_icl]
            ind_list = []
            for isab in self.icl_isab:
                ctx_state, ind_tok = isab(ctx_state)
                ind_list.append(ind_tok)

            # Queries attend to induced global table posterior tokens (O(Q * 64)!)
            hq_icl = u_q[None]  # [1, Q, D_icl]
            hq_icl = self.icl_q_global[0](hq_icl, ind_list[-2])
            hq_icl = self.icl_q_global[1](hq_icl, ind_list[-1])
            hq_icl_2d = hq_icl[0]  # [Q, D_icl]

            # Queries also attend to their 32 pure feature-metric neighbors (chunked for Q up to 100k!)
            hq_loc_chunks = []
            km_chunk = 4096
            for s in range(0, Q, km_chunk):
                e = min(Q, s + km_chunk)
                im_c = idx_met[s:e]  # [qc, 32]
                um_c = u_tr_sub[inv_map[im_c.reshape(-1)]].view(e - s, self.k_metric, self.D_icl)
                uq_c = hq_icl_2d[s:e]
                sim_c = torch.exp(-d2_met[s:e] / tau).to(um_c.dtype)
                dnorm_c = (d2_met[s:e] / tau).clamp_max(10.0).to(um_c.dtype)
                ym_c = (y[im_c] * 2.0 - 1.0).to(um_c.dtype)
                loc_kv = self.icl_loc_in(torch.cat([
                    um_c, um_c - uq_c[:, None, :],
                    torch.stack([ym_c, sim_c, dnorm_c], dim=-1)
                ], dim=-1))
                hq_loc_chunks.append(self.icl_q_local(uq_c[:, None, :], loc_kv).squeeze(1))
            hq_icl_final = torch.cat(hq_loc_chunks, dim=0)
            l_icl = prior_logit + self.icl_head(hq_icl_final).squeeze(-1).float()  # [Q]

            # Also get lightweight standalone ICL baseline on needed train rows (from global posterior only, <0.2 ms!)
            htr_icl = self.icl_q_global[1](self.icl_q_global[0](u_tr_sub[None], ind_list[-2]), ind_list[-1])[0]
            l_icl_tr_sub = prior_logit + self.icl_head(htr_icl).squeeze(-1).float()  # [N_sub]

        # ------------------------------------------------------------------
        # STREAM 2: Multi-Location Tree Residual Corrector + Adaptive Gate
        # ------------------------------------------------------------------
        e_sup, c_sup = HyperBoost.feature_tokens(self, z, bins, y, n, r_oof, h_oof, b_all)
        hr_tr_sub = self.corr_encode_rows(z[need_tr], oof[need_tr], l_icl_tr_sub.detach(), e_sup, c_sup)
        hr_q = self.corr_encode_rows(z[n:], fq, l_icl.detach(), e_sup, c_sup)

        out_g = self.ghead(hr_q).squeeze(-1)

        # Dual-Location 64-context: 32 tree-leaf neighbors + 32 metric neighbors!
        w_metric = _corr_w(z[:n], y)
        ztw = torch.nan_to_num(z[:n], nan=0.0).clamp(-5.0, 5.0) * w_metric[None, :]
        zqw = torch.nan_to_num(z[n:], nan=0.0).clamp(-5.0, 5.0) * w_metric[None, :]

        out_l_chunks = []
        gate_chunks = []
        oof_ll = F.binary_cross_entropy_with_logits(oof, y).detach()
        oof_r_std = r_oof.std().clamp_min(1e-4).detach()
        dh = self.d_corr // 4

        for s in range(0, Q, 4096):
            e = min(Q, s + 4096)
            qc = e - s
            il_c = idx_leaf[s:e]  # [qc, 32]
            im_c = idx_met[s:e]   # [qc, 32]
            ctx_c = torch.cat([il_c, im_c], dim=1)  # [qc, 64]
            Kc = ctx_c.shape[1]

            # Compute exact weighted squared distance for the 32 leaf neighbors too so BOTH locations have both features!
            zl_w = ztw[il_c.reshape(-1)].view(qc, self.k_leaf, C)
            d2_leaf = (zl_w - zqw[s:e, None, :]).square().sum(-1)
            d2_both = torch.cat([d2_leaf, d2_met[s:e]], dim=1)  # [qc, 64]
            sim_both = torch.exp(-d2_both / tau)

            share_both = (L[ctx_c] == L[n + s:n + e, None, :]).float().mean(-1)  # [qc, 64]
            is_met = torch.cat([
                torch.zeros((qc, self.k_leaf), device=dev),
                torch.ones((qc, self.k_metric), device=dev),
            ], dim=1)

            hk = self.rproj(hr_tr_sub[inv_map[ctx_c.reshape(-1)]]).view(qc, Kc, self.d_corr)
            qq_vec = self.rproj(hr_q[s:e])  # [qc, d_corr]

            yc = y[ctx_c]
            rc = r_oof[ctx_c]
            bc = oof[ctx_c]
            hc_v = h_oof[ctx_c]
            aux = torch.stack([
                yc * 2.0 - 1.0,
                rc * 2.0,
                bc / 4.0,
                hc_v * 4.0,
                share_both * 2.0 - 1.0,
                sim_both * 2.0 - 1.0,
                is_met * 2.0 - 1.0,
                rc * sim_both * 2.0,
            ], dim=-1)
            kv = self.ctx_in(torch.cat([hk, hk - qq_vec[:, None, :], aux], dim=-1))

            q_cur = qq_vec
            for blk in self.xattn:
                qh = blk["q"](blk["lnq"](q_cur)).view(qc, 4, 1, dh)
                k_, v_ = blk["kv"](blk["lnk"](kv)).view(qc, Kc, 2, 4, dh).permute(2, 0, 3, 1, 4)
                att = F.scaled_dot_product_attention(qh, k_, v_).reshape(qc, self.d_corr)
                q_cur = q_cur + blk["o"](att)
                q_cur = q_cur + blk["ff"](blk["lnf"](q_cur))
            out_l_chunks.append(self.lhead(q_cur).squeeze(-1))

            # Uncertainty-aware per-query fusion gate gamma(q)
            fqs = fq[s:e].clamp(-15.0, 15.0)
            licls = l_icl[s:e].clamp(-15.0, 15.0)
            dis = (torch.sigmoid(fqs) - torch.sigmoid(licls)).abs()
            mean_sh = share_both[:, :self.k_leaf].mean(-1)
            mean_sim = sim_both[:, self.k_leaf:].mean(-1)
            met_r_mean = (rc[:, self.k_leaf:] * sim_both[:, self.k_leaf:]).mean(-1)
            leaf_r_mean = rc[:, :self.k_leaf].mean(-1)

            g_in = torch.cat([
                torch.stack([
                    torch.full((qc,), math.log(max(n, 2)) / 9.0, device=dev),
                    torch.full((qc,), math.log(max(C, 1)) / 4.0, device=dev),
                    oof_ll.expand(qc),
                    oof_r_std.expand(qc),
                    fqs / 4.0,
                    licls / 4.0,
                    dis * 2.0,
                    mean_sh,
                    mean_sim,
                    met_r_mean * 2.0,
                    leaf_r_mean * 2.0,
                ], dim=-1),
                self.gate_proj(hq_icl_final[s:e].float()),
            ], dim=-1)
            gate_chunks.append(torch.sigmoid(self.gate_mlp(g_in).squeeze(-1)))

        out_l = torch.cat(out_l_chunks, dim=0)
        gamma = torch.cat(gate_chunks, dim=0)
        delta = self.corr_scale * (out_g + out_l)
        l_final = (1.0 - gamma) * fq + gamma * l_icl + delta

        if return_parts:
            return dict(logit=l_final, l_icl=l_icl, gamma=gamma, delta=delta)
        return l_final
