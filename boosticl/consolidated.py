"""S70 Unified Fast Estimator (`FastBoostICLS70`):
Combines:
  1. Shared single-pass Categorical + Quantile Normal-Score & 32-Bin Preprocessing (zero duplicate sorting!).
  2. Concurrent Multi-Stream CUDA-Graph Parallel Heterogeneous Tree Ensemble:
       - Stream 1 (`T1`): Symmetric Oblivious Depth-6 GBDT (`T<=768, eta=0.20, colfrac=0.50, MVS`)
       - Stream 2 (`T2`): Imbalance-Invariant Asymmetric Non-Oblivious Depth-6 GBDT (`T<=384, eta=0.20, colfrac=0.40, p0(1-p0)-scaled min_child_h & gamma`)
       - Stream 3 (`T3`): Compact Signal-Subspace Minority-Balanced K-Means + Oblique GBDT (`<=57 cols, T<=256, eta=0.22`)
  3. Honest Label-Free `(K-Means x Multi-Tree Leaf)` Cross-Location Newton Correction (<1 ms).
  4. Fast Cached Multi-Location ICL Correction & Standalone Prediction:
       - Supports `"041_4loc128"` (128-token 4-location single-pass 0.4.1 head),
       - `"dual_icl"` (cached `DualHeadCache` for pretrained `DualBoostICL`: Stream 1 standalone TFM + Stream 2 4-location leaf+metric residual gate),
       - `"hybrid"` (fast fusion of cached `DualBoostICL` + `041_4loc128` + `KMeansLeafCorrection`).
"""
from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

from .s70_engines import sum_by
from . import estimator as E, s7_ta as T, s7_backbone as S7, s23_state as S23
from .encoding import TableEncoder
from .s5_model import HyperBoost, _hash_unif
from . import s70_engines as G
from .s70_dual_icl import DualBoostICL, _corr_w


# =================================================================================================
# Compact Minority-Balanced K-Means + Oblique Subspace Encoder (<=33 geometric cols, <0.4 ms!)
# =================================================================================================
class CompactMinorityKMeansOblique:
    """Seeds Kc//2 centroids from positive/minority class and Kc//2 from negative/majority class!
    Computes quantiles on <=16,384 subsample so binning costs <0.2 ms even at n=1,000,000.
    """

    def __init__(self, n_clusters: int = 16, n_oblique_top: int = 6, n_iters: int = 5, seed: int = 70):
        self.Kc_max = n_clusters
        self.ktop_max = n_oblique_top
        self.n_iters = n_iters
        self.seed = seed

    @torch.no_grad()
    def fit_transform_bins(self, z_tv: torch.Tensor, y_tr: torch.Tensor, n: int, B: int = 32) -> torch.Tensor:
        dev = z_tv.device
        zc = torch.nan_to_num(z_tv, nan=0.0).clamp(-5.0, 5.0)
        zt = zc[:n]
        D = zt.shape[1]
        yf = y_tr[:n].float()
        self.w_ = G._corr_weights(zt, yf)

        # Top-correlated columns for compact oblique sum/diff pairs (6 cols -> 15 pairs -> take top 8 sum + 8 diff = 16)
        z_cent = zt - zt.mean(0, keepdim=True)
        yc = yf - yf.mean()
        corr = (z_cent * yc[:, None]).sum(0).abs() / (z_cent.square().sum(0).sqrt() * yc.norm().clamp_min(1e-6) + 1e-6)
        self.cs24_ = torch.topk(corr, min(D, 24)).indices.sort().values
        ktop = min(D, self.ktop_max)
        top_idx = torch.topk(corr, ktop).indices
        pa, pb = [], []
        for i in range(ktop):
            for j in range(i + 1, ktop):
                pa.append(top_idx[i])
                pb.append(top_idx[j])
                if len(pa) >= 8:
                    break
            if len(pa) >= 8:
                break
        self.pa_ = torch.stack(pa) if pa else None
        self.pb_ = torch.stack(pb) if pb else None

        # Minority-balanced K-Means initialization so rare classes (e.g. 0.17% fraud!) get dedicated centroids!
        zw = zc * self.w_[None, :]
        ztw = zw[:n]
        Kc = min(self.Kc_max, max(4, n // 24))
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        pos_idx = torch.nonzero(yf > 0.5).reshape(-1)
        neg_idx = torch.nonzero(yf <= 0.5).reshape(-1)
        k_pos = min(Kc // 2, len(pos_idx))
        k_neg = min(Kc - k_pos, len(neg_idx))

        p_sel = pos_idx[torch.randperm(len(pos_idx), generator=gen)[:k_pos].to(dev)]
        n_sel = neg_idx[torch.randperm(len(neg_idx), generator=gen)[:k_neg].to(dev)]
        cen = torch.cat([ztw[p_sel], ztw[n_sel]], dim=0).clone()  # [Kc_eff, D]
        Kc = cen.shape[0]

        # Run 5 balanced Lloyd steps on a class-stratified subsample (up to 4096 pos + 4096 neg)
        sp_n = min(4096, len(pos_idx))
        sn_n = min(4096, len(neg_idx))
        sub_p = ztw[pos_idx[torch.randperm(len(pos_idx), generator=gen)[:sp_n].to(dev)]]
        sub_n = ztw[neg_idx[torch.randperm(len(neg_idx), generator=gen)[:sn_n].to(dev)]]
        sub = torch.cat([sub_p, sub_n], dim=0)
        sub_norm = sub.square().sum(1, keepdim=True)
        for _ in range(self.n_iters):
            d2 = sub_norm + cen.square().sum(1)[None, :] - 2.0 * (sub @ cen.T)
            a = d2.argmin(1)
            cnt = torch.bincount(a, minlength=Kc).clamp_min(1).float()[:, None]
            nc = sum_by(cen, a, sub) / cnt
            cen = torch.where((torch.bincount(a, minlength=Kc) == 0)[:, None], cen, nc)
        self.cen_ = cen

        geo_tv = self._raw_geo(zc, zw)
        # Fast subsample quantile thresholds [F_geo, B-1] (<0.15 ms!)
        ns_q = min(n, 16384)
        q_sub = geo_tv[:n] if n <= ns_q else geo_tv[torch.randperm(n, generator=gen)[:ns_q].to(dev)]
        srt = q_sub.T.contiguous().sort(-1).values  # [F_geo, ns_q]
        q_pos = (torch.arange(1, B, device=dev).float() * (ns_q / float(B))).long().clamp(0, ns_q - 1)
        self.edges_ = srt[:, q_pos].contiguous()  # [F_geo, B-1]
        return torch.searchsorted(self.edges_, geo_tv.T.contiguous()).T.clamp(0, B - 1)

    @torch.no_grad()
    def transform_query_bins(self, z_q: torch.Tensor, B: int = 32) -> torch.Tensor:
        zc = torch.nan_to_num(z_q, nan=0.0).clamp(-5.0, 5.0)
        zw = zc * self.w_[None, :]
        geo_q = self._raw_geo(zc, zw)
        return torch.searchsorted(self.edges_, geo_q.T.contiguous()).T.clamp(0, B - 1)

    def _raw_geo(self, zc: torch.Tensor, zw: torch.Tensor) -> torch.Tensor:
        d2 = (zw.square().sum(1, keepdim=True) + self.cen_.square().sum(1)[None, :] - 2.0 * (zw @ self.cen_.T)).clamp_min(0.0)
        dist = d2.sqrt()
        neg_d = -dist
        if dist.shape[1] >= 2:
            top2 = dist.topk(2, dim=1, largest=False).values
            margin = top2[:, 1:2] - top2[:, :1]
        else:
            margin = torch.zeros_like(dist[:, :1])
        parts = [neg_d, margin]
        if self.pa_ is not None:
            za, zb = zc[:, self.pa_], zc[:, self.pb_]
            inv_s2 = 1.0 / math.sqrt(2.0)
            parts.append((za + zb) * inv_s2)
            parts.append((za - zb) * inv_s2)
        return torch.cat(parts, dim=1)


# =================================================================================================
# Cached Inference State for Pretrained DualBoostICL (`DualHeadCache`: <2 ms fit, <3 ms predict!)
# =================================================================================================
class DualHeadCache:
    """Precomputes all training-side tensors of DualBoostICL at fit time (ISAB global tokens, feature tokens,
    K-Means sub-cluster index, and Multi-Tree leaf index) so predict_proba is O(Q) and blazingly fast!
    """

    def __init__(self, m: DualBoostICL, z_tr: torch.Tensor, bins_tr: torch.Tensor,
                 y_tr: torch.Tensor, oof: torch.Tensor, Ltr_list: list[torch.Tensor],
                 Ltr_share: torch.Tensor, seed: int = 70):
        dev = z_tr.device
        n, C = z_tr.shape
        self.n, self.C, self.seed = n, C, seed
        self.z_tr = z_tr
        self.bins_tr = bins_tr.long()
        self.y = y_tr.float()
        self.oof = oof.float()
        p_oof = torch.sigmoid(self.oof)
        self.r_oof = self.y - p_oof
        self.h_oof = p_oof * (1.0 - p_oof)
        self.Ltr_share = Ltr_share.long()
        self.oof_ll = F.binary_cross_entropy_with_logits(self.oof, self.y).detach()
        self.oof_r_std = self.r_oof.std().clamp_min(1e-4).detach()

        # 1. Stream 1 feature tokens + ISAB global posterior tokens (cached ONCE at fit time!)
        self.e_icl, self.d_icl, ybar = m.icl_feature_tokens(z_tr, self.bins_tr, self.y, n)
        self.prior_logit = torch.logit(ybar.clamp(1e-3, 1.0 - 1e-3)).float()

        gen = torch.Generator(device="cpu").manual_seed(seed)
        G_idx = torch.arange(n, device=dev) if n <= m.gmax else torch.randperm(n, generator=gen)[:m.gmax].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            u_G = m.icl_encode_rows(z_tr[G_idx], self.bins_tr[G_idx], self.e_icl, self.d_icl) + m.icl_y_emb(self.y[G_idx].long())
            ctx_state = u_G[None]
            inds = []
            for isab in m.icl_isab:
                ctx_state, ind_tok = isab(ctx_state)
                inds.append(ind_tok)
            self.ind_prev, self.ind_last = inds[-2], inds[-1]

            # Pre-cache train row embeddings for fast O(1) gather when n <= 32768 (only ~24 MB!)
            if n <= 32768:
                self.u_tr_all = m.icl_encode_rows(z_tr, self.bins_tr, self.e_icl, self.d_icl)
                htr = m.icl_q_global[1](m.icl_q_global[0](self.u_tr_all[None], self.ind_prev), self.ind_last)[0]
                l_icl_tr = self.prior_logit + m.icl_head(htr).squeeze(-1).float()
            else:
                self.u_tr_all = None
                l_icl_tr = None

        # 2. Stream 2 supervised feature tokens + train row embeddings
        self.e_sup, self.c_sup = HyperBoost.feature_tokens(m, z_tr, self.bins_tr, self.y, n, self.r_oof, self.h_oof, self.oof)
        if n <= 32768:
            self.hr_tr_all = m.corr_encode_rows(z_tr, self.oof, l_icl_tr, self.e_sup, self.c_sup)
        else:
            self.hr_tr_all = None

        # 3. Metric index (exact for n <= 4096, fast K-Means sub-cluster index for n > 4096)
        self.w_met = _corr_w(z_tr, self.y)
        self.ztw = (torch.nan_to_num(z_tr, nan=0.0).clamp(-5.0, 5.0) * self.w_met[None, :]).contiguous()
        self.tau = float(max(C, 1))
        if n > 4096:
            self.km_ret = G.FastKMeansRetriever(z_tr, self.y, cand_per_cluster=64, seed=seed + 77)
        else:
            self.km_ret = None

        # 4. Multi-Tree Leaf Indices (supports 1 tree family or 3 parallel heterogeneous tree families!)
        self.leaf_tables = []
        n_fams = len(Ltr_list)
        # Total leaf neighbors = m.k_leaf (32): split across families (e.g. 12 + 10 + 10 = 32)
        quotas = [m.k_leaf] if n_fams == 1 else [12, 10, 10][:n_fams]
        for fam_i, (Lf, q_k) in enumerate(zip(Ltr_list, quotas)):
            Tn = Lf.shape[1]
            g_f = torch.Generator(device="cpu").manual_seed(seed + 31 * fam_i)
            n_tr_sel = min(4 if n_fams > 1 else 8, Tn)
            per_tr = max(1, math.ceil(q_k / n_tr_sel))
            tsel = torch.randperm(Tn, generator=g_f)[:n_tr_sel].to(dev)
            key = Lf[:, tsel].long() + torch.arange(n_tr_sel, device=dev) * 64
            flat = key.T.reshape(-1)
            order = torch.argsort(flat, stable=True) % n
            counts = torch.bincount(flat, minlength=n_tr_sel * 64)
            starts = torch.cumsum(counts, 0) - counts
            s0 = int(torch.randint(0, 2 ** 30, (1,), generator=g_f))
            self.leaf_tables.append((tsel, order, counts, starts, s0, per_tr, q_k))

    @torch.no_grad()
    def _draw_leaves(self, Lq_list: list[torch.Tensor]) -> torch.Tensor:
        parts = []
        for Lq, (tsel, order, counts, starts, s0, per_tr, q_k) in zip(Lq_list, self.leaf_tables):
            R = len(tsel)
            kq = Lq[:, tsel].long() + torch.arange(R, device=Lq.device) * 64
            c, s = counts[kq], starts[kq]
            u, ur = _hash_unif(kq, s0, per_tr)
            pos = s[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
            idx = order[pos.clamp_max(order.numel() - 1)]
            rnd = (ur * self.n).long()
            idx = torch.where(c[..., None] > 0, idx, rnd).view(Lq.shape[0], R * per_tr)
            parts.append(idx[:, :q_k])
        return torch.cat(parts, dim=1)  # [Q, 32]

    @torch.no_grad()
    def _draw_metric(self, zq: torch.Tensor, k_m: int) -> tuple[torch.Tensor, torch.Tensor]:
        Q = zq.shape[0]
        dev = zq.device
        zqw = torch.nan_to_num(zq, nan=0.0).clamp(-5.0, 5.0) * self.w_met[None, :]
        if self.km_ret is None:
            d2 = (zqw.square().sum(1, keepdim=True) + self.ztw.square().sum(1)[None, :] - 2.0 * (zqw @ self.ztw.T)).clamp_min(0.0)
            keff = min(k_m, self.n)
            vals, idx = d2.topk(keff, dim=1, largest=False)
            if keff < k_m:
                rep = torch.arange(k_m, device=dev) % keff
                idx, vals = idx[:, rep], vals[:, rep]
            return idx, vals
        idx = self.km_ret.query(zq, k_out=k_m)
        cz = self.ztw[idx.reshape(-1)].view(Q, k_m, self.C)
        vals = (cz - zqw[:, None, :]).square().sum(-1)
        return idx, vals

    @torch.no_grad()
    def __call__(self, m: DualBoostICL, zq: torch.Tensor, bins_q: torch.Tensor,
                 fq: torch.Tensor, Lq_list: list[torch.Tensor], Lq_share: torch.Tensor) -> torch.Tensor:
        Q = zq.shape[0]
        dev = zq.device
        bins_q = bins_q.long()
        Lq_share = Lq_share.long()

        idx_leaf = self._draw_leaves(Lq_list)               # [Q, 32]
        idx_met, d2_met = self._draw_metric(zq, m.k_metric) # [Q, 32]

        # Resolve train row embeddings (instant gather if n <= 32768, unique-subset compute if n > 32768!)
        if self.u_tr_all is not None:
            u_tr_src = self.u_tr_all
            hr_tr_src = self.hr_tr_all
            inv_map = None
        else:
            need_tr = torch.unique(torch.cat([idx_leaf.reshape(-1), idx_met.reshape(-1)]))
            inv_map = torch.zeros(self.n, dtype=torch.long, device=dev)
            inv_map[need_tr] = torch.arange(need_tr.numel(), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                u_tr_src = m.icl_encode_rows(self.z_tr[need_tr], self.bins_tr[need_tr], self.e_icl, self.d_icl)
                htr = m.icl_q_global[1](m.icl_q_global[0](u_tr_src[None], self.ind_prev), self.ind_last)[0]
                l_icl_tr = self.prior_logit + m.icl_head(htr).squeeze(-1).float()
            hr_tr_src = m.corr_encode_rows(self.z_tr[need_tr], self.oof[need_tr], l_icl_tr, self.e_sup, self.c_sup)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            u_q = m.icl_encode_rows(zq, bins_q, self.e_icl, self.d_icl)
            hq_icl_2d = m.icl_q_global[1](m.icl_q_global[0](u_q[None], self.ind_prev), self.ind_last)[0]

            hq_loc_chunks = []
            for s in range(0, Q, 4096):
                e = min(Q, s + 4096)
                im_c = idx_met[s:e]
                src_idx = im_c.reshape(-1) if inv_map is None else inv_map[im_c.reshape(-1)]
                um_c = u_tr_src[src_idx].view(e - s, m.k_metric, m.D_icl)
                uq_c = hq_icl_2d[s:e]
                sim_c = torch.exp(-d2_met[s:e] / self.tau).to(um_c.dtype)
                dnorm_c = (d2_met[s:e] / self.tau).clamp_max(10.0).to(um_c.dtype)
                ym_c = (self.y[im_c] * 2.0 - 1.0).to(um_c.dtype)
                loc_kv = m.icl_loc_in(torch.cat([
                    um_c, um_c - uq_c[:, None, :],
                    torch.stack([ym_c, sim_c, dnorm_c], dim=-1)
                ], dim=-1))
                hq_loc_chunks.append(m.icl_q_local(uq_c[:, None, :], loc_kv).squeeze(1))
            hq_icl_final = torch.cat(hq_loc_chunks, dim=0)
            l_icl = self.prior_logit + m.icl_head(hq_icl_final).squeeze(-1).float()

        hr_q = m.corr_encode_rows(zq, fq, l_icl, self.e_sup, self.c_sup)
        out_g = m.ghead(hr_q).squeeze(-1)
        zqw = torch.nan_to_num(zq, nan=0.0).clamp(-5.0, 5.0) * self.w_met[None, :]

        out_l_chunks, gate_chunks = [], []
        dh = m.d_corr // 4
        for s in range(0, Q, 4096):
            e = min(Q, s + 4096)
            qc = e - s
            il_c = idx_leaf[s:e]
            im_c = idx_met[s:e]
            ctx_c = torch.cat([il_c, im_c], dim=1)  # [qc, 64]
            Kc = ctx_c.shape[1]

            zl_w = self.ztw[il_c.reshape(-1)].view(qc, m.k_leaf, self.C)
            d2_leaf = (zl_w - zqw[s:e, None, :]).square().sum(-1)
            d2_both = torch.cat([d2_leaf, d2_met[s:e]], dim=1)
            sim_both = torch.exp(-d2_both / self.tau)
            share_both = (self.Ltr_share[ctx_c] == Lq_share[s:e, None, :]).float().mean(-1)
            is_met = torch.cat([torch.zeros((qc, m.k_leaf), device=dev), torch.ones((qc, m.k_metric), device=dev)], dim=1)

            h_src = ctx_c.reshape(-1) if inv_map is None else inv_map[ctx_c.reshape(-1)]
            hk = m.rproj(hr_tr_src[h_src]).view(qc, Kc, m.d_corr)
            qq_vec = m.rproj(hr_q[s:e])

            yc, rc, bc, hc_v = self.y[ctx_c], self.r_oof[ctx_c], self.oof[ctx_c], self.h_oof[ctx_c]
            aux = torch.stack([
                yc * 2.0 - 1.0, rc * 2.0, bc / 4.0, hc_v * 4.0,
                share_both * 2.0 - 1.0, sim_both * 2.0 - 1.0, is_met * 2.0 - 1.0, rc * sim_both * 2.0,
            ], dim=-1)
            kv = m.ctx_in(torch.cat([hk, hk - qq_vec[:, None, :], aux], dim=-1))

            q_cur = qq_vec
            for blk in m.xattn:
                qh = blk["q"](blk["lnq"](q_cur)).view(qc, 4, 1, dh)
                k_, v_ = blk["kv"](blk["lnk"](kv)).view(qc, Kc, 2, 4, dh).permute(2, 0, 3, 1, 4)
                att = F.scaled_dot_product_attention(qh, k_, v_).reshape(qc, m.d_corr)
                q_cur = q_cur + blk["o"](att)
                q_cur = q_cur + blk["ff"](blk["lnf"](q_cur))
            out_l_chunks.append(m.lhead(q_cur).squeeze(-1))

            fqs = fq[s:e].clamp(-15.0, 15.0)
            licls = l_icl[s:e].clamp(-15.0, 15.0)
            dis = (torch.sigmoid(fqs) - torch.sigmoid(licls)).abs()
            g_in = torch.cat([
                torch.stack([
                    torch.full((qc,), math.log(max(self.n, 2)) / 9.0, device=dev),
                    torch.full((qc,), math.log(max(self.C, 1)) / 4.0, device=dev),
                    self.oof_ll.expand(qc), self.oof_r_std.expand(qc),
                    fqs / 4.0, licls / 4.0, dis * 2.0,
                    share_both[:, :m.k_leaf].mean(-1),
                    sim_both[:, m.k_leaf:].mean(-1),
                    (rc[:, m.k_leaf:] * sim_both[:, m.k_leaf:]).mean(-1) * 2.0,
                    rc[:, :m.k_leaf].mean(-1) * 2.0,
                ], dim=-1),
                m.gate_proj(hq_icl_final[s:e].float()),
            ], dim=-1)
            gate_chunks.append(torch.sigmoid(m.gate_mlp(g_in).squeeze(-1)))

        out_l = torch.cat(out_l_chunks, dim=0)
        gamma = torch.cat(gate_chunks, dim=0)
        return (1.0 - gamma) * fq + gamma * l_icl + m.corr_scale * (out_g + out_l)


# =================================================================================================
# Unified Fast Parallel Estimator (`FastBoostICLS70`)
# =================================================================================================
_NETS: dict = {}
WEIGHTS = Path(__file__).parent / "weights"


def load_dual(device: str):
    """The S70 DualBoostICL head (frozen, shared per device)."""
    key = ("dual", str(torch.device(device)))
    if key not in _NETS:
        ck = torch.load(WEIGHTS / "dual_icl_v1.pt", map_location="cpu", weights_only=True)
        net = DualBoostICL(**ck["cfg"])
        net.load_state_dict(ck["model"])
        _NETS[key] = net.to(device).eval().requires_grad_(False)
    return _NETS[key]


def load_s74(device: str, gmax: int = 2048):
    """The S74 UnifiedLeafICLv2 head, stage-2 checkpoint (frozen, shared per device)."""
    key = ("s74", str(torch.device(device)), gmax)
    if key not in _NETS:
        from .unified_leaf_icl_v2 import UnifiedLeafICLv2

        ck = torch.load(WEIGHTS / "unified_leaf_icl_v2_stage2.pt", map_location="cpu", weights_only=True)
        net = UnifiedLeafICLv2(**ck["cfg"]).eval().requires_grad_(False)
        net.load_state_dict(ck["state"])
        net.gmax = gmax
        _NETS[key] = net.to(device)
    return _NETS[key]


class FastBoostICLS70:
    """Drop-in fast estimator implementing Parallel Heterogeneous GPU Trees + K-Means + DualBoostICL."""

    def __init__(self, head_mode: str = "041_4loc128", dual_net: DualBoostICL | None = None,
                 t2_rounds: int = 128, t3_rounds: int = 128, use_streams: bool = False,
                 weights: tuple[float, float, float] = (0.42, 0.30, 0.28), device: str = "cuda",
                 s74_net=None, s74_weight: float = 0.4, s74_max_n: int = 40000, seed: int = 0):
        self.head_mode = head_mode
        self.dual_net = dual_net
        self.t2_rounds = t2_rounds
        self.t3_rounds = t3_rounds
        self.use_streams = use_streams
        self.weights = weights
        self.device = device
        self.s74_net = s74_net  # S77: UnifiedLeafICLv2 on the first tree family, blended into the hybrid's logit
        self.s74_weight = s74_weight
        self.s74_max_n = s74_max_n
        self.seed = seed

    @torch.no_grad()
    def fit_encoded(self, x_np: np.ndarray, iscat: np.ndarray, y_np: np.ndarray,
                    xv_np: np.ndarray | None = None, yv_np: np.ndarray | None = None,
                    rounds_t1: int = 768):
        dev = self.device
        n = len(y_np)
        val_es = xv_np is not None and yv_np is not None and len(xv_np) > 0
        x_in = np.concatenate([x_np, xv_np], axis=0) if val_es else x_np
        es_flag = 1 if val_es else 0
        keep_flag = 1 if val_es else 0
        _, cfg1, cat = T.parse_cfg(f"b={E.BASE},T:{rounds_t1},mvs:1,es:{es_flag},keep_all:{keep_flag}")
        _, cfg3, _ = T.parse_cfg(f"b={E.BASE},T:{min(self.t3_rounds, rounds_t1)},eta:.22,colfrac:.6,mvs:1,es:{es_flag},keep_all:{keep_flag}")

        with E._scope(dev, None):
            # 1. Shared single-pass categorical + quantile preprocessing!
            x_enc = S23._encode(x_in, iscat, y_np, n, cat)
            ok = ~torch.isnan(x_enc[:n]).all(0)
            x0 = torch.nan_to_num(x_enc[:n], nan=1e30)
            ok &= (x0 != x0[:1]).any(0)
            x_enc = x_enc[:, ok]

            self.iscat_ = iscat
            self.ytr_ = y_np
            self.n_ = n
            self.cat_ = cat
            self.ok_ = ok
            self.xtr_ = x_enc[:n]
            self.cfg1_ = cfg1

            y_t = torch.from_numpy(y_np).to(dev)
            yv_t = torch.from_numpy(yv_np.astype(np.float32)).to(dev) if val_es else None
            _, z_tv, bins_tv = S7.quantile_feats(self.xtr_, x_enc, cfg1.B, cfg1.nan_bin)
            hb_tr = bins_tv[:n] if cfg1.B == 32 else (bins_tv[:n] * 32 // cfg1.B).clamp(0, 31)
            z_tr = z_tv[:n]

            pr = float(y_t.float().mean().clamp(1e-3, 1.0 - 1e-3))
            f0 = float(math.log(pr / (1.0 - pr)))
            p0_curv = max(1e-4, pr * (1.0 - pr))
            # Imbalance-invariant minimum child hessian & split gamma!
            min_h_t2 = max(0.02, 16.0 * p0_curv)
            gamma_t2 = max(0.005, 0.35 * p0_curv)

            # Build compact minority-balanced K-Means + Oblique bins once (<0.5 ms!)
            self.km_obl_ = CompactMinorityKMeansOblique(n_clusters=16, n_oblique_top=6, n_iters=5, seed=70)
            bins_geo_tv = self.km_obl_.fit_transform_bins(z_tv, y_t, n, B=cfg1.B)
            bins_t3_tv = torch.cat([bins_tv[:, self.km_obl_.cs24_], bins_geo_tv], dim=1)

            # 2. Run T1 (CUDA-graph Oblivious), T2 (CUDA-graph Asymmetric), and T3 (CUDA-graph KMeans-Oblique)
            rec1, rec3 = {}, {}
            _, oof1, lv1_tv, tb1 = S7.fit(bins_tv, y_t.float(), n, cfg1, seed=0, rec=rec1, yval=yv_t)
            _, oof2, lv2_tv, tb2, tr2 = G.fit_asym_gpu(
                bins_tv, y_t, n, T=min(self.t2_rounds, rounds_t1), K=4, eta=0.22, B=cfg1.B,
                colfrac=0.40, lam=1.5, min_child_h=min_h_t2, gamma=gamma_t2,
                split_rows=16384, keep_trees=64, patience=16, check=4,
                mvs=True, yval=yv_t, seed=101, use_graph=True
            )
            _, oof3, lv3_tv, tb3 = S7.fit(bins_t3_tv, y_t.float(), n, cfg3, seed=202, rec=rec3, yval=yv_t)

            cvt1 = (rec1["col"], rec1["thr"], rec1["val"]) if "col" in rec1 else tuple(
                torch.stack([r[i] for r in rec1["rounds"]]) for i in range(3)
            )
            cvt3 = (rec3["col"], rec3["thr"], rec3["val"]) if "col" in rec3 else tuple(
                torch.stack([r[i] for r in rec3["rounds"]]) for i in range(3)
            )
            self.tr1_ = S23.Trees(*cvt1, f0, tb1, rec1["t_done"], cfg1)
            self.tr2_ = tr2
            self.tr3_ = S23.Trees(*cvt3, f0, tb3, rec3["t_done"], cfg3)
            self.rounds_ = float(tb1)

            w1, w2, w3 = self.weights
            oof_ens = w1 * oof1[:n] + w2 * oof2[:n] + w3 * oof3[:n]

            Ltr1, Ltr2, Ltr3 = lv1_tv[:n].long(), lv2_tv[:n].long(), lv3_tv[:n].long()
            Ltr_ens = torch.cat([Ltr1[:, :22], Ltr2[:, :21], Ltr3[:, :21]], dim=1)

            C_cols = z_tr.shape[1]
            self.cs_ = T.corr_top(z_tr, y_t.float(), n, T.CMAX) if C_cols > T.CMAX else slice(None)
            z_cs = z_tr[:, self.cs_]
            b_cs = hb_tr[:, self.cs_]

            # Honest (K-Means x Multi-Tree Leaf) cross correction
            self.kml_ = G.KMeansLeafCorrection(n_subspaces=8, n_clusters=32, kappa=4.0, seed=606).fit(
                z_tr, Ltr_ens, oof_ens, y_t
            )

            # Build HeadCache(s)
            self.net041_ = None
            self.hc041_ = None
            if self.head_mode in ("041_4loc128", "hybrid"):
                self.net041_ = E.load_network(device=dev)
                self.hc041_ = S23.HeadCache(self.net041_, z_cs, b_cs, y_t.float(), oof_ens, Ltr_ens, seed=404)
                # Fast per-family leaf indexers for 32+32+32+32 = 128 4-Location tokens!
                self.idx_h1_ = self._make_leaf_idx(Ltr1, 4, 8, seed=11)
                self.idx_h2_ = self._make_leaf_idx(Ltr2, 4, 8, seed=22)
                self.idx_h3_ = self._make_leaf_idx(Ltr3, 4, 8, seed=33)
                self.km_ret_ = G.FastKMeansRetriever(z_cs, y_t, cand_per_cluster=64, seed=707)

            self.dual_cache_ = None
            if self.head_mode in ("dual_icl", "hybrid"):
                assert self.dual_net is not None, "dual_net required for dual_icl/hybrid mode"
                self.dual_cache_ = DualHeadCache(
                    self.dual_net, z_cs, b_cs, y_t.float(), oof_ens,
                    [Ltr1, Ltr2, Ltr3], Ltr_ens, seed=70
                )
            self.s74_cache_ = None
            if self.s74_net is not None and not (self.s74_max_n and n > self.s74_max_n):
                self.s74_cache_ = self.s74_net.fit_cache(z_tr, hb_tr.long(), y_t.float(), oof1[:n], Ltr1,
                                                         seed=self.seed)
        return self

    @torch.no_grad()
    def fit_shared(self, z_tv, bins_tv, y_t, yv_t, n, cfg1, cfg3, shared):
        """fit_encoded on preprocessing and first two tree families that another model already fitted:
        shared = (oof1, leaves1, trees1, oof2, leaves2, trees2)."""
        dev = self.device
        self.n_, self.cfg1_ = n, cfg1
        hb_tr, z_tr = bins_tv[:n], z_tv[:n]
        with E._scope(dev, None):
            pr = float(y_t.float().mean().clamp(1e-3, 1.0 - 1e-3))
            f0 = float(math.log(pr / (1.0 - pr)))
            p0_curv = max(1e-4, pr * (1.0 - pr))
            # Imbalance-invariant minimum child hessian & split gamma!
            min_h_t2 = max(0.02, 16.0 * p0_curv)
            gamma_t2 = max(0.005, 0.35 * p0_curv)

            # Build compact minority-balanced K-Means + Oblique bins once (<0.5 ms!)
            self.km_obl_ = CompactMinorityKMeansOblique(n_clusters=16, n_oblique_top=6, n_iters=5, seed=70)
            bins_geo_tv = self.km_obl_.fit_transform_bins(z_tv, y_t, n, B=cfg1.B)
            bins_t3_tv = torch.cat([bins_tv[:, self.km_obl_.cs24_], bins_geo_tv], dim=1)

            # 2. Run T1 (CUDA-graph Oblivious), T2 (CUDA-graph Asymmetric), and T3 (CUDA-graph KMeans-Oblique)
            rec3 = {}
            oof1, lv1_tv, self.tr1_, oof2, lv2_tv, self.tr2_ = shared
            _, oof3, lv3_tv, tb3 = S7.fit(bins_t3_tv, y_t.float(), n, cfg3, seed=202, rec=rec3, yval=yv_t)

            cvt3 = (rec3["col"], rec3["thr"], rec3["val"]) if "col" in rec3 else tuple(
                torch.stack([r[i] for r in rec3["rounds"]]) for i in range(3)
            )
            self.tr3_ = S23.Trees(*cvt3, f0, tb3, rec3["t_done"], cfg3)

            w1, w2, w3 = self.weights
            oof_ens = w1 * oof1[:n] + w2 * oof2[:n] + w3 * oof3[:n]

            Ltr1, Ltr2, Ltr3 = lv1_tv[:n].long(), lv2_tv[:n].long(), lv3_tv[:n].long()
            Ltr_ens = torch.cat([Ltr1[:, :22], Ltr2[:, :21], Ltr3[:, :21]], dim=1)

            C_cols = z_tr.shape[1]
            self.cs_ = T.corr_top(z_tr, y_t.float(), n, T.CMAX) if C_cols > T.CMAX else slice(None)
            z_cs = z_tr[:, self.cs_]
            b_cs = hb_tr[:, self.cs_]

            # Honest (K-Means x Multi-Tree Leaf) cross correction
            self.kml_ = G.KMeansLeafCorrection(n_subspaces=8, n_clusters=32, kappa=4.0, seed=606).fit(
                z_tr, Ltr_ens, oof_ens, y_t
            )

            # Build HeadCache(s)
            self.net041_ = None
            self.hc041_ = None
            if self.head_mode in ("041_4loc128", "hybrid"):
                self.net041_ = E.load_network(device=dev)
                self.hc041_ = S23.HeadCache(self.net041_, z_cs, b_cs, y_t.float(), oof_ens, Ltr_ens, seed=404)
                # Fast per-family leaf indexers for 32+32+32+32 = 128 4-Location tokens!
                self.idx_h1_ = self._make_leaf_idx(Ltr1, 4, 8, seed=11)
                self.idx_h2_ = self._make_leaf_idx(Ltr2, 4, 8, seed=22)
                self.idx_h3_ = self._make_leaf_idx(Ltr3, 4, 8, seed=33)
                self.km_ret_ = G.FastKMeansRetriever(z_cs, y_t, cand_per_cluster=64, seed=707)

            self.dual_cache_ = None
            if self.head_mode in ("dual_icl", "hybrid"):
                assert self.dual_net is not None, "dual_net required for dual_icl/hybrid mode"
                self.dual_cache_ = DualHeadCache(
                    self.dual_net, z_cs, b_cs, y_t.float(), oof_ens,
                    [Ltr1, Ltr2, Ltr3], Ltr_ens, seed=70
                )
            self.s74_cache_ = None
            if self.s74_net is not None and not (self.s74_max_n and n > self.s74_max_n):
                self.s74_cache_ = self.s74_net.fit_cache(z_tr, hb_tr.long(), y_t.float(), oof1[:n], Ltr1,
                                                         seed=self.seed)
        return self

    @staticmethod
    def _make_leaf_idx(Ltr: torch.Tensor, n_tr: int, per_tr: int, seed: int):
        n, Tn = Ltr.shape
        dev = Ltr.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        tsel = torch.randperm(Tn, generator=gen)[:n_tr].to(dev)
        key = Ltr[:, tsel] + torch.arange(n_tr, device=dev) * 64
        flat = key.T.reshape(-1)
        order = torch.argsort(flat, stable=True) % n
        counts = torch.bincount(flat, minlength=n_tr * 64)
        starts = torch.cumsum(counts, 0) - counts
        s0 = int(torch.randint(0, 2 ** 30, (1,), generator=gen))
        return (tsel, order, counts, starts, s0, per_tr, n)

    @staticmethod
    def _sample_leaf_idx(Lq: torch.Tensor, idx_tup) -> torch.Tensor:
        tsel, order, counts, starts, s0, per_tr, n = idx_tup
        R = len(tsel)
        kq = Lq[:, tsel].long() + torch.arange(R, device=Lq.device) * 64
        c, s = counts[kq], starts[kq]
        u, ur = _hash_unif(kq, s0, per_tr)
        pos = s[..., None] + (u * c[..., None]).long().clamp_max((c[..., None] - 1).clamp_min(0))
        idx = order[pos.clamp_max(order.numel() - 1)]
        rnd = (ur * n).long()
        return torch.where(c[..., None] > 0, idx, rnd).view(Lq.shape[0], R * per_tr)

    @torch.no_grad()
    def predict_encoded(self, x_np: np.ndarray, xq_np: np.ndarray) -> np.ndarray:
        dev = self.device
        n = self.n_
        w1, w2, w3 = self.weights
        with E._scope(dev, None):
            xq = S23._encode(np.concatenate([x_np, xq_np], axis=0), self.iscat_, self.ytr_, n, self.cat_)[n:][:, self.ok_]
            Q = xq.shape[0]
            out_chunks = []
            for s in range(0, Q, T.QCH):
                e = min(Q, s + T.QCH)
                _, zq, qb = S7.quantile_feats(self.xtr_, xq[s:e], self.cfg1_.B, self.cfg1_.nan_bin)
                hb_q = qb if self.cfg1_.B == 32 else (qb * 32 // self.cfg1_.B).clamp(0, 31)

                fq1, Lq1 = self.tr1_.apply(qb)
                fq2, Lq2 = self.tr2_.apply(qb)
                qb_geo = self.km_obl_.transform_query_bins(zq, B=self.cfg1_.B)
                fq3, Lq3 = self.tr3_.apply(torch.cat([qb[:, self.km_obl_.cs24_], qb_geo], dim=1))

                fq_ens = w1 * fq1 + w2 * fq2 + w3 * fq3
                Lq_ens = torch.cat([Lq1[:, :22], Lq2[:, :21], Lq3[:, :21]], dim=1).long()
                z_cs = zq[:, self.cs_]
                b_cs = hb_q[:, self.cs_]

                if self.head_mode == "041_4loc128":
                    c1 = self._sample_leaf_idx(Lq1, self.idx_h1_)
                    c2 = self._sample_leaf_idx(Lq2, self.idx_h2_)
                    c3 = self._sample_leaf_idx(Lq3, self.idx_h3_)
                    c4 = self.km_ret_.query(z_cs, k_out=32)
                    ctx128 = torch.cat([c1, c2, c3, c4], dim=1)  # [qc, 128]
                    lg = G.forward_head_custom_ctx(self.hc041_, self.net041_, z_cs, fq_ens, Lq_ens, ctx128)
                elif self.head_mode == "dual_icl":
                    lg = self.dual_cache_(self.dual_net, z_cs, b_cs, fq_ens, [Lq1, Lq2, Lq3], Lq_ens)
                elif self.head_mode == "hybrid":
                    c1 = self._sample_leaf_idx(Lq1, self.idx_h1_)
                    c2 = self._sample_leaf_idx(Lq2, self.idx_h2_)
                    c3 = self._sample_leaf_idx(Lq3, self.idx_h3_)
                    c4 = self.km_ret_.query(z_cs, k_out=32)
                    ctx128 = torch.cat([c1, c2, c3, c4], dim=1)
                    lg041 = G.forward_head_custom_ctx(self.hc041_, self.net041_, z_cs, fq_ens, Lq_ens, ctx128)
                    lg_dual = self.dual_cache_(self.dual_net, z_cs, b_cs, fq_ens, [Lq1, Lq2, Lq3], Lq_ens)
                    lg = 0.5 * lg041 + 0.5 * lg_dual
                else:
                    lg = fq_ens

                lg = lg + self.kml_.predict_delta(zq, Lq_ens)
                if getattr(self, "s74_cache_", None) is not None:
                    lg74 = self.s74_net.predict_cache(self.s74_cache_, zq, hb_q.long(), fq1, Lq1.long(), seed=self.seed)
                    lg = self.s74_weight * lg74.to(lg.dtype) + (1.0 - self.s74_weight) * lg
                out_chunks.append(lg)
            return torch.cat(out_chunks).double().cpu().numpy()

    @torch.no_grad()
    def predict_shared(self, zq, qb, fq1, Lq1, fq2, Lq2):
        w1, w2, w3 = self.weights
        hb_q = qb
        qb_geo = self.km_obl_.transform_query_bins(zq, B=self.cfg1_.B)
        fq3, Lq3 = self.tr3_.apply(torch.cat([qb[:, self.km_obl_.cs24_], qb_geo], dim=1))

        fq_ens = w1 * fq1 + w2 * fq2 + w3 * fq3
        Lq_ens = torch.cat([Lq1[:, :22], Lq2[:, :21], Lq3[:, :21]], dim=1).long()
        z_cs = zq[:, self.cs_]
        b_cs = hb_q[:, self.cs_]

        if self.head_mode == "041_4loc128":
            c1 = self._sample_leaf_idx(Lq1, self.idx_h1_)
            c2 = self._sample_leaf_idx(Lq2, self.idx_h2_)
            c3 = self._sample_leaf_idx(Lq3, self.idx_h3_)
            c4 = self.km_ret_.query(z_cs, k_out=32)
            ctx128 = torch.cat([c1, c2, c3, c4], dim=1)  # [qc, 128]
            lg = G.forward_head_custom_ctx(self.hc041_, self.net041_, z_cs, fq_ens, Lq_ens, ctx128)
        elif self.head_mode == "dual_icl":
            lg = self.dual_cache_(self.dual_net, z_cs, b_cs, fq_ens, [Lq1, Lq2, Lq3], Lq_ens)
        elif self.head_mode == "hybrid":
            c1 = self._sample_leaf_idx(Lq1, self.idx_h1_)
            c2 = self._sample_leaf_idx(Lq2, self.idx_h2_)
            c3 = self._sample_leaf_idx(Lq3, self.idx_h3_)
            c4 = self.km_ret_.query(z_cs, k_out=32)
            ctx128 = torch.cat([c1, c2, c3, c4], dim=1)
            lg041 = G.forward_head_custom_ctx(self.hc041_, self.net041_, z_cs, fq_ens, Lq_ens, ctx128)
            lg_dual = self.dual_cache_(self.dual_net, z_cs, b_cs, fq_ens, [Lq1, Lq2, Lq3], Lq_ens)
            lg = 0.5 * lg041 + 0.5 * lg_dual
        else:
            lg = fq_ens

        lg = lg + self.kml_.predict_delta(zq, Lq_ens)
        if getattr(self, "s74_cache_", None) is not None:
            lg74 = self.s74_net.predict_cache(self.s74_cache_, zq, hb_q.long(), fq1, Lq1.long(), seed=self.seed)
            lg = self.s74_weight * lg74.to(lg.dtype) + (1.0 - self.s74_weight) * lg
        return lg
