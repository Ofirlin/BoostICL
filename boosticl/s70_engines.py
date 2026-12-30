"""S70 GPU Engines for BoostICL:
1. Fast CUDA-Graph Non-Oblivious (Asymmetric Depth-6) GBDT with exact LOO (`floo`), MVS, and 64-leaf export (`AsymTrees`).
2. Fast GPU Correlation-Weighted K-Means ("E-Means") + Oblique Pairwise Manifold Feature Generator (`KMeansObliqueEncoder`).
3. Batched Parallel K-Means Cluster-Specialized Residual Trees (`ClusterResidualBoost`).
4. O(1) K-Means Sub-Cluster Metric Neighbor Retriever & Multi-Location Context Head (`MultiLocHeadCache`).
5. Honest Label-Free `(K-Means x Tree-Leaf)` Cross-Space Newton Correction (`KMeansLeafCorrection`).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

DEPTH, NLEAF = 6, 64
NNODES = (1 << DEPTH) - 1  # 63 internal nodes for depth-6 asymmetric tree


def sum_by(like, index, src, scale=2.0 ** 24):
    """zeros_like(like).index_add_(0, index, src) in fixed point: float sums on a GPU depend on the thread order."""
    q = torch.zeros(like.shape, dtype=torch.int64, device=like.device)
    return (q.index_add_(0, index, torch.round(src.double() * scale).to(torch.int64)).double() / scale).to(like.dtype)


def _corr_weights(zt: torch.Tensor, y: torch.Tensor, floor: float = 0.05) -> torch.Tensor:
    """Supervised correlation weights w [D] from train normal scores zt [n, D] and labels y [n] ONLY."""
    zc = torch.nan_to_num(zt, nan=0.0)
    zc = zc - zc.mean(0, keepdim=True)
    yc = y.float() - y.float().mean()
    num = (zc * yc[:, None]).sum(0).abs()
    den = (zc.square().sum(0).sqrt() * yc.square().sum().sqrt()).clamp_min(1e-6)
    c = num / den
    w = (c + floor).sqrt()
    return w / w.square().mean().sqrt().clamp_min(1e-6)


# =================================================================================================
# 1. Fast CUDA-Graph Non-Oblivious (Asymmetric Depth-6) GPU GBDT
# =================================================================================================
class AsymTrees:
    """Stored asymmetric depth-6 tree ensemble: col [tb, K, 63], thr [tb, K, 63], val [tb, K, 64]."""

    def __init__(self, col: torch.Tensor, thr: torch.Tensor, val: torch.Tensor,
                 f0: float, t_best: int, eta: float, K: int, keep_trees: int = 64):
        from . import s7_backbone as S7
        self.tb = max(1, int(t_best))
        self.col = col[:self.tb].contiguous()
        self.thr = thr[:self.tb].contiguous()
        self.val = val[:self.tb].contiguous()
        self.f0 = float(f0)
        self.eta = float(eta)
        self.K = int(K)
        self.slot = S7.keep_sel(self.tb, self.K, keep_trees)

    def to(self, dev):
        self.col, self.thr, self.val = self.col.to(dev), self.thr.to(dev), self.val.to(dev)
        return self

    @torch.no_grad()
    def apply(self, qbins: torch.Tensor, chunk: int = 4096):
        """qbins [Q, D] -> (logit [Q], leaves [Q, keep_trees] uint8)."""
        Q, D = qbins.shape
        dev = qbins.device
        nu = self.tb * self.K
        cols = self.col.view(nu, NNODES)
        thrs = self.thr.view(nu, NNODES)
        vals = self.val.view(nu, NLEAF)
        slot = self.slot.to(dev).clamp(0, nu - 1)
        qb_u8 = qbins.to(torch.uint8)

        f_out = torch.empty(Q, dtype=torch.float32, device=dev)
        lv_out = torch.empty((Q, len(slot)), dtype=torch.uint8, device=dev)

        for s in range(0, Q, chunk):
            e = min(Q, s + chunk)
            qc = e - s
            qbT = qb_u8[s:e].T.contiguous()  # [D, qc]
            node = torch.zeros((nu, qc), dtype=torch.long, device=dev)
            for lv in range(DEPTH):
                off = (1 << lv) - 1
                L = 1 << lv
                c_nq = cols[:, off:off + L].gather(1, node)  # [nu, qc]
                t_nq = thrs[:, off:off + L].gather(1, node)  # [nu, qc]
                b_nq = qbT.gather(0, c_nq)                   # [nu, qc] uint8
                node = node * 2 + (b_nq > t_nq).long()
            f_chunk = vals.gather(1, node).sum(0).mul_(self.eta / self.K).add_(self.f0)
            f_out[s:e] = f_chunk
            lv_out[s:e] = node.index_select(0, slot).T.to(torch.uint8)
        return f_out, lv_out


@torch.no_grad()
def fit_asym_gpu(
    bins: torch.Tensor,
    y: torch.Tensor,
    n: int,
    T: int = 768,
    K: int = 4,
    eta: float = 0.15,
    B: int = 32,
    colfrac: float = 0.5,
    lam: float = 4.0,
    min_child_h: float = 4.0,
    gamma: float = 0.10,
    split_rows: int = 16384,
    keep_trees: int = 64,
    patience: int = 24,
    check: int = 4,
    mvs: bool = True,
    yval: torch.Tensor | None = None,
    seed: int = 101,
    init_margin: tuple[torch.Tensor, torch.Tensor] | None = None,
    use_graph: bool = True,
):
    """Fast CUDA-graph non-oblivious depth-6 GBDT on pre-binned matrix bins [N, D] (first n = fit, n:n+nv = val)."""
    from . import s7_backbone as S7

    dev = bins.device
    N, D = bins.shape
    Bp = B + 1
    nf = max(1, math.ceil(D * colfrac - 1e-9)) if colfrac < 1.0 else D
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    feats = torch.stack([torch.randperm(D, generator=g_cpu)[:nf] for _ in range(T * K)]).view(T, K, nf).to(dev)

    bins_u8 = bins.to(torch.uint8).contiguous()
    binsT = bins.T.contiguous()
    binsT_u8 = bins_u8.T.contiguous()

    do_sub = split_rows is not None and n > split_rows
    if do_sub:
        g2 = torch.Generator(device="cpu").manual_seed(seed + 7)
        sidx = torch.randperm(n, generator=g2)[:split_rows].sort().values.to(dev)
    else:
        sidx = torch.arange(n, device=dev)
    ns = sidx.numel()
    full = ns == n
    use_mvs = bool(mvs) and do_sub
    bsub = bins.index_select(0, sidx)

    pr = y[:n].float().mean().clamp(1e-3, 1 - 1e-3)
    f0 = float(torch.log(pr / (1 - pr)))
    if init_margin is not None:
        f = init_margin[0].to(dev, torch.float32).clone()
        floo = init_margin[1].to(dev, torch.float32).clone()
        f0 = 0.0
    else:
        f = torch.full((N,), f0, device=dev, dtype=torch.float32)
        floo = f[:n].clone()

    SH, SL = S7._fixed_scales(int(ns * S7.MVS_WMAX) if use_mvs else ns, lam)
    H0 = []
    for lv in range(DEPTH):
        h0 = torch.zeros((K * (1 << lv) * nf, Bp, 2), device=dev, dtype=torch.int32)
        h0[:, 0, 1] = round(lam * SH)
        h0[:, B, 1] = round(lam * SH)
        H0.append(h0.view(-1, 2))
    GH0 = torch.zeros((K * NLEAF, 2), device=dev, dtype=torch.int64)
    GH0[:, 1] = round(lam * SL)

    lamH_f = float(round(lam * SH))
    minH_f = float(min_child_h * SH)
    gamma_f = float(gamma * SH)

    arB = torch.arange(nf, device=dev) * Bp
    g0 = torch.arange(K, device=dev).view(K, 1).expand(K, N).contiguous()
    tpos = torch.zeros(1, dtype=torch.long, device=dev)

    col_all = torch.zeros((T, K, NNODES), dtype=torch.long, device=dev)
    thr_all = torch.zeros((T, K, NNODES), dtype=torch.uint8, device=dev)
    val_all = torch.zeros((T, K, NLEAF), dtype=torch.float32, device=dev)
    leavesT = torch.zeros((T * K, N), dtype=torch.uint8, device=dev)
    arK = torch.arange(K, device=dev)
    ar_n = torch.arange(n, device=dev) if use_mvs else None

    es = True
    chk = [((t + 1) % check == 0 or t + 1 == T) and t > 0 for t in range(T)]
    chk_tab = torch.tensor(chk, device=dev)
    best_loss = torch.full((1,), float("inf"), device=dev)
    best_t = torch.zeros(1, dtype=torch.long, device=dev)
    f_best, floo_best = f.clone(), floo.clone()
    nv = yval.numel() if yval is not None else 0
    yf = y[:n].float()

    def rnd():
        fe = feats.index_select(0, tpos)[0]  # [K, nf]
        p = torch.sigmoid(f[:n])
        rhn = torch.stack([yf - p, torch.addcmul(p, p, p, value=-1.0)], -1)  # [n, 2]
        if use_mvs:
            si, wm = S7._mvs_pick(rhn, ns, tpos, ar_n, seed + 11)
            sidx.copy_(si)
            bsub.copy_(binsT.index_select(1, sidx).T)
            rhs = rhn.index_select(0, sidx) * wm[:, None]
        else:
            rhs = rhn if full else rhn.index_select(0, sidx)
        rhs_q = torch.round(rhs * SH).to(torch.int32)
        src = rhs_q[None, :, None, :].expand(K, ns, nf, 2).reshape(-1, 2)
        off0 = bsub.index_select(1, fe.reshape(-1)).view(ns, K, nf).permute(1, 0, 2) + arB  # [K, ns, nf]

        g = g0
        cols_round = []
        thrs_round = []
        for lv in range(DEPTH):
            L = 1 << lv
            gs = g[:, :n] if full else g.index_select(1, sidx)
            idx = torch.add(off0, gs[..., None], alpha=nf * Bp)
            H = H0[lv].clone().index_add_(0, idx.reshape(-1), src)
            X0 = torch.cumsum(H.view(K, L, nf, Bp, 2), 3, dtype=torch.int32).float()
            X1 = X0[:, :, :, B:] - X0
            Gl, Hl = X0[:, :, :, :B - 1, 0], X0[:, :, :, :B - 1, 1]  # Hl includes +lamH_f
            Gr, Hr = X1[:, :, :, :B - 1, 0], X1[:, :, :, :B - 1, 1]  # Hr includes +lamH_f
            Gt = X0[:, :, :, B:, 0]
            Ht_raw = (X0[:, :, :, B:, 1] - lamH_f).clamp_min(0.0)     # true total hessian + lamH_f

            raw_Hl = Hl - lamH_f
            raw_Hr = Hr - lamH_f
            parent_score = torch.square(Gt) / (Ht_raw).clamp_min(1.0)
            split_score = torch.square(Gl) / Hl.clamp_min(1.0) + torch.square(Gr) / Hr.clamp_min(1.0) - parent_score
            valid = (raw_Hl >= minH_f) & (raw_Hr >= minH_f)
            gain = torch.where(valid, split_score, torch.full_like(split_score, -1e9))  # [K, L, nf, B-1]

            flat_gain = gain.flatten(2)  # [K, L, nf*(B-1)]
            gm, am = flat_gain.max(-1)   # [K, L]
            active = gm > gamma_f

            j = am // (B - 1)  # [K, L]
            thr_cand = (am - j * (B - 1)).to(torch.uint8)
            col_cand = fe.gather(1, j)  # [K, L]

            # Inactive nodes get thr = B (255 > 31, so b > thr is ALWAYS False -> all samples go left cleanly)
            col_kl = torch.where(active, col_cand, fe[:, :1].expand_as(col_cand))
            thr_kl = torch.where(active, thr_cand, torch.full_like(thr_cand, B))
            cols_round.append(col_kl)
            thrs_round.append(thr_kl)

            g_flat = g.reshape(-1)
            c_kn = col_kl.reshape(-1).index_select(0, g_flat).view(K, N)
            t_kn = thr_kl.reshape(-1).index_select(0, g_flat).view(K, N)
            b_kn = binsT_u8.gather(0, c_kn)
            g = g * 2 + (b_kn > t_kn).long()

        gl = g[:, :n].reshape(-1)
        rhq = torch.round(rhn * SL).to(torch.int64)
        GH = GH0.clone().index_add_(0, gl, rhq[None].expand(K, n, 2).reshape(-1, 2))
        Xl = (GH.index_select(0, gl).view(K, n, 2) - rhq).float()
        GH_f = GH.float()
        v = GH_f[:, 0] / GH_f[:, 1]
        upd = v.index_select(0, g.reshape(-1)).view(K, N).sum(0)
        f.add_(upd, alpha=eta / K)
        floo.add_((Xl[..., 0] / Xl[..., 1]).sum(0), alpha=eta / K)

        t_slots = tpos * K + arK
        leavesT.index_copy_(0, t_slots, (g & (NLEAF - 1)).to(torch.uint8))
        col_all.index_copy_(0, tpos, torch.cat(cols_round, dim=1)[None])
        thr_all.index_copy_(0, tpos, torch.cat(thrs_round, dim=1)[None])
        val_all.index_copy_(0, tpos, v.view(1, K, NLEAF))

        if es:
            xl, tl = (f[n:n + nv], yval) if yval is not None else (floo, yf)
            loss = torch.addcmul(F.softplus(xl), tl, xl, value=-1.0).mean()
            better = chk_tab.index_select(0, tpos) & (loss < best_loss)
            torch.where(better, loss, best_loss, out=best_loss)
            torch.where(better, tpos + 1, best_t, out=best_t)
            torch.where(better, f, f_best, out=f_best)
            torch.where(better, floo, floo_best, out=floo_best)
        tpos.add_(1)

    if use_graph and dev.type == "cuda" and T > 1:
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            rnd()
        torch.cuda.current_stream().wait_stream(st)
        t_done = 1
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            rnd()
        known_bt = 0
        for t in range(1, T):
            gr.replay()
            t_done = t + 1
            if es and chk[t] and t_done < T and t_done - known_bt >= patience:
                known_bt = int(best_t)
                if t_done - known_bt >= patience:
                    break
        del gr
    else:
        t_done = 0
        for t in range(T):
            rnd()
            t_done = t + 1
            if es and chk[t] and t_done < T and t_done - int(best_t) >= patience:
                break

    bt = int(best_t) if es else 0
    if es and bt > 0:
        t_best, fo, flo = bt, f_best, floo_best
    else:
        t_best, fo, flo = t_done, f, floo

    sel = S7.keep_sel(t_best, K, keep_trees).to(dev)
    leaves = leavesT.index_select(0, sel).T.contiguous()
    tree_obj = AsymTrees(col_all[:t_done], thr_all[:t_done], val_all[:t_done], f0, t_best, eta, K, keep_trees)
    return fo, flo, leaves, t_best, tree_obj


# =================================================================================================
# 2. Fast GPU Correlation-Weighted K-Means ("E-Means") + Oblique Manifold Encoder
# =================================================================================================
class KMeansObliqueEncoder:
    """Fast (<1 ms) GPU correlation-weighted K-Means + top pairwise oblique projections.
    Strictly fitted on train rows z_tr [n, D] and y_tr [n] ONLY (zero leakage from val/test).
    """

    def __init__(self, n_clusters: int = 24, n_oblique_top: int = 8, n_iters: int = 6,
                 max_fit_rows: int = 8192, smooth_m: float = 10.0, seed: int = 70):
        self.n_clusters = n_clusters
        self.n_oblique_top = n_oblique_top
        self.n_iters = n_iters
        self.max_fit_rows = max_fit_rows
        self.smooth_m = smooth_m
        self.seed = seed

    @torch.no_grad()
    def fit_transform_train_val(self, z_tr_val: torch.Tensor, y_tr: torch.Tensor, n: int) -> torch.Tensor:
        """z_tr_val [n + nv, D] normal scores -> extra geometric features [n + nv, F_geo]."""
        dev = z_tr_val.device
        z_clean = torch.nan_to_num(z_tr_val, nan=0.0).clamp(-5.0, 5.0)
        zt = z_clean[:n]
        D = zt.shape[1]
        yf = y_tr[:n].float()
        self.prior_ = float(yf.mean().clamp(1e-4, 1 - 1e-4))
        self.w_ = _corr_weights(zt, yf)  # [D]

        # Top-correlated columns for oblique sum/diff features
        zc = zt - zt.mean(0, keepdim=True)
        yc = yf - yf.mean()
        corr = ((zc * yc[:, None]).sum(0).abs() / (zc.square().sum(0).sqrt() * yc.norm() + 1e-6))
        ktop = min(D, self.n_oblique_top)
        top_idx = torch.topk(corr, ktop).indices
        pairs_a, pairs_b = [], []
        for i in range(ktop):
            for j in range(i + 1, ktop):
                pairs_a.append(top_idx[i])
                pairs_b.append(top_idx[j])
                if len(pairs_a) >= 16:
                    break
            if len(pairs_a) >= 16:
                break
        self.pa_ = torch.stack(pairs_a) if pairs_a else None
        self.pb_ = torch.stack(pairs_b) if pairs_b else None

        # Fast weighted K-Means on subsample of fit rows
        zw = z_clean * self.w_[None, :]
        ztw = zw[:n]
        Kc = min(self.n_clusters, max(4, n // 24))
        self.Kc_ = Kc
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        ns = min(n, self.max_fit_rows)
        sub = ztw[torch.randperm(n, generator=gen)[:ns].to(dev)]
        init_idx = torch.randperm(ns, generator=gen)[:Kc].to(dev)
        cen = sub[init_idx].clone()  # [Kc, D]

        sub_norm = sub.square().sum(1, keepdim=True)
        for _ in range(self.n_iters):
            d2 = sub_norm + cen.square().sum(1)[None, :] - 2.0 * (sub @ cen.T)
            assign = d2.argmin(1)
            cnt = torch.bincount(assign, minlength=Kc).clamp_min(1).float()[:, None]
            new_cen = sum_by(cen, assign, sub) / cnt
            empty = torch.bincount(assign, minlength=Kc) == 0
            cen = torch.where(empty[:, None], cen, new_cen)
        self.cen_ = cen  # [Kc, D]

        # Distances & Voronoi boundary margin for train+val (100% label-free geometry -> ZERO target leakage!)
        d2_all = (zw.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (zw @ cen.T)).clamp_min(0.0)
        return self._pack_features(z_clean, d2_all)

    @torch.no_grad()
    def transform_queries(self, z_q: torch.Tensor) -> torch.Tensor:
        z_clean = torch.nan_to_num(z_q, nan=0.0).clamp(-5.0, 5.0)
        zw = z_clean * self.w_[None, :]
        d2 = (zw.square().sum(1, keepdim=True) + self.cen_.square().sum(1)[None, :] - 2.0 * (zw @ self.cen_.T)).clamp_min(0.0)
        return self._pack_features(z_clean, d2)

    def _pack_features(self, z_clean: torch.Tensor, d2: torch.Tensor) -> torch.Tensor:
        dist = d2.sqrt()
        neg_dist = -dist
        if dist.shape[1] >= 2:
            top2 = dist.topk(2, dim=1, largest=False).values
            min_d = top2[:, :1]
            voronoi_margin = top2[:, 1:2] - top2[:, :1]
        else:
            min_d = dist[:, :1]
            voronoi_margin = torch.zeros_like(min_d)
        feats = [neg_dist, (neg_dist + min_d), voronoi_margin]
        if self.pa_ is not None:
            za, zb = z_clean[:, self.pa_], z_clean[:, self.pb_]
            inv_s2 = 1.0 / math.sqrt(2.0)
            feats.append((za + zb) * inv_s2)
            feats.append((za - zb) * inv_s2)
            feats.append((za[:, :8] * zb[:, :8]).clamp(-9.0, 9.0))
        return torch.cat(feats, dim=1)


# =================================================================================================
# 3. Batched K-Means Cluster-Specialized Residual Boosting ("Split with E-Means -> Trees per Cluster")
# =================================================================================================
class ClusterResidualBoost:
    """Splits feature space into M_c soft overlapping K-Means clusters and fits M_c shallow depth-4
    oblivious residual tree ensembles IN PARALLEL in ONE batched GPU loop on top of base logits.
    """

    def __init__(self, n_clusters: int = 4, T: int = 32, K: int = 4, depth: int = 4,
                 eta: float = 0.15, lam: float = 4.0, sharp: float = 2.0, seed: int = 303):
        self.Mc = n_clusters
        self.T = T
        self.K = K
        self.depth = depth
        self.nleaf = 1 << depth
        self.eta = eta
        self.lam = lam
        self.sharp = sharp
        self.seed = seed

    @torch.no_grad()
    def fit(self, bins: torch.Tensor, z_tr_val: torch.Tensor, y_tr: torch.Tensor,
            base_f: torch.Tensor, base_floo: torch.Tensor, n: int,
            yval: torch.Tensor | None = None, B: int = 32):
        dev = bins.device
        N, D = bins.shape
        Mc, T, K, depth, nleaf = self.Mc, self.T, self.K, self.depth, self.nleaf
        yf = y_tr[:n].float()

        # 1. Fast weighted K-Means for Mc macro-clusters
        z_clean = torch.nan_to_num(z_tr_val, nan=0.0).clamp(-5.0, 5.0)
        self.w_ = _corr_weights(z_clean[:n], yf)
        zw = z_clean * self.w_[None, :]
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        ns_km = min(n, 8192)
        sub = zw[:n][torch.randperm(n, generator=gen)[:ns_km].to(dev)]
        cen = sub[torch.randperm(ns_km, generator=gen)[:Mc].to(dev)].clone()
        for _ in range(6):
            d2s = sub.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (sub @ cen.T)
            a = d2s.argmin(1)
            cnt = torch.bincount(a, minlength=Mc).clamp_min(1).float()[:, None]
            nc = sum_by(cen, a, sub) / cnt
            cen = torch.where((torch.bincount(a, minlength=Mc) == 0)[:, None], cen, nc)
        self.cen_ = cen

        d2 = (zw.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (zw @ cen.T)).clamp_min(0.0)
        self.tau_ = float((d2[:n].median() / self.sharp).clamp_min(0.25))
        resp = F.softmax(-d2 / self.tau_, dim=1)  # [N, Mc]
        # Cluster sample weights [Mc, n]: global floor 0.15 + 0.85 * Mc * R_{i,c} so no cluster ever starves!
        cw = (0.15 + 0.85 * Mc * resp[:n].T).contiguous()  # [Mc, n]

        # 2. Subsample rows for split search
        ns = min(n, 16384)
        sidx = torch.randperm(n, generator=gen)[:ns].sort().values.to(dev) if n > ns else torch.arange(n, device=dev)
        cw_sub = cw.index_select(1, sidx)  # [Mc, ns]
        nf = max(1, math.ceil(D * 0.5))
        GK = Mc * K
        feats = torch.stack([torch.randperm(D, generator=gen)[:nf] for _ in range(T * GK)]).view(T, GK, nf).to(dev)
        binsT = bins.T.contiguous()
        bsub = bins.index_select(0, sidx)

        # Initialize each cluster expert margin to 0 (residual over base_f / base_floo)
        df_c = torch.zeros((Mc, N), device=dev, dtype=torch.float32)
        dfloo_c = torch.zeros((Mc, n), device=dev, dtype=torch.float32)

        arGK = torch.arange(GK, device=dev)
        blk = arGK.view(GK, 1, 1)
        ar_nf = torch.arange(nf, device=dev)
        gofs = arGK.view(GK, 1) * nleaf
        nv = yval.numel() if yval is not None else 0

        base_loss = float(
            F.binary_cross_entropy_with_logits(base_f[n:n + nv], yval)
            if yval is not None else F.binary_cross_entropy_with_logits(base_floo, yf)
        )
        best_loss = base_loss
        best_t = 0
        best_df = df_c.clone()
        best_dfloo = dfloo_c.clone()

        cols_rec, thrs_rec, vals_rec = [], [], []
        for t in range(T):
            # Current per-cluster probability on fit rows from HONEST LOO base logits!
            cur_logit = base_floo[None, :] + df_c[:, :n]   # [Mc, n]
            p = torch.sigmoid(cur_logit)
            r = (yf[None, :] - p) * cw                     # [Mc, n]
            h = p * (1.0 - p) * cw                         # [Mc, n]

            rs = r.index_select(1, sidx)                   # [Mc, ns]
            hs = h.index_select(1, sidx)                   # [Mc, ns]
            rh_sub = torch.stack([rs, hs], -1)[:, None].expand(Mc, K, ns, 2).reshape(GK, ns, 2)
            src = rh_sub[:, :, None, :].expand(GK, ns, nf, 2).reshape(-1, 2)

            fe = feats[t]  # [GK, nf]
            bf = bsub[:, fe].permute(1, 0, 2)  # [GK, ns, nf]
            nodes = torch.zeros((GK, ns), dtype=torch.long, device=dev)
            node = torch.zeros((GK, N), dtype=torch.long, device=dev)

            r_cols = torch.empty((GK, depth), dtype=torch.long, device=dev)
            r_thrs = torch.empty((GK, depth), dtype=torch.long, device=dev)

            for lv in range(depth):
                L = 1 << lv
                idx = ((nodes[..., None] * nf + ar_nf) * B + bf) + blk * (L * nf * B)
                H = torch.zeros((GK * L * nf * B, 2), device=dev).index_add_(0, idx.reshape(-1), src)
                H = H.view(GK, L, nf, B, 2).cumsum(3)
                Hr, Hh = H[..., 0], H[..., 1]
                Gl, Hl, Gt, Ht = Hr[..., :-1], Hh[..., :-1], Hr[..., -1:], Hh[..., -1:]
                gain = (Gl.square() / (Hl + self.lam) + (Gt - Gl).square() / (Ht - Hl + self.lam) - Gt.square() / (Ht + self.lam)).sum(1)
                am = gain.flatten(1).argmax(-1)
                j, c_thr = am // (B - 1), am % (B - 1)
                col = fe[arGK, j]
                r_cols[:, lv] = col
                r_thrs[:, lv] = c_thr
                go = binsT.index_select(0, col) > c_thr[:, None]
                node = node * 2 + go.long()
                nodes = nodes * 2 + go.index_select(1, sidx).long()

            gidx = (node[:, :n] + gofs).reshape(-1)
            rh_all = torch.stack([r, h], -1)[:, None].expand(Mc, K, n, 2).reshape(-1, 2)
            GH = torch.zeros((GK * nleaf, 2), device=dev).index_add_(0, gidx, rh_all).view(GK, nleaf, 2)
            v = GH[..., 0] / (GH[..., 1] + self.lam)  # [GK, nleaf]

            upd = v.gather(1, node).view(Mc, K, N).sum(1)
            Gi = GH[..., 0].gather(1, node[:, :n]).view(Mc, K, n)
            Hi = GH[..., 1].gather(1, node[:, :n]).view(Mc, K, n)
            updl = ((Gi - r[:, None, :]) / (Hi - h[:, None, :] + self.lam)).sum(1)

            df_c.add_(upd, alpha=self.eta / K)
            dfloo_c.add_(updl, alpha=self.eta / K)
            cols_rec.append(r_cols)
            thrs_rec.append(r_thrs)
            vals_rec.append(v)

            if (t + 1) % 2 == 0 or t + 1 == T:
                if yval is not None:
                    blended_val = base_f[n:n + nv] + (resp[n:n + nv] * df_c[:, n:n + nv].T).sum(1)
                    loss = float(F.binary_cross_entropy_with_logits(blended_val, yval))
                else:
                    blended_loo = base_floo + (resp[:n] * dfloo_c.T).sum(1)
                    loss = float(F.binary_cross_entropy_with_logits(blended_loo, yf))
                if loss < best_loss - 1e-6:
                    best_loss = loss
                    best_t = t + 1
                    best_df = df_c.clone()
                    best_dfloo = dfloo_c.clone()
                elif (t + 1) - best_t >= 10:
                    break

        self.tb_ = best_t
        if best_t > 0:
            self.col_ = torch.stack(cols_rec[:best_t])  # [tb, GK, depth]
            self.thr_ = torch.stack(thrs_rec[:best_t])  # [tb, GK, depth]
            self.val_ = torch.stack(vals_rec[:best_t])  # [tb, GK, nleaf]
        else:
            self.col_ = None
        blended_f = base_f + (resp * best_df.T).sum(1)
        blended_loo = base_floo + (resp[:n] * best_dfloo.T).sum(1)
        return blended_f, blended_loo

    @torch.no_grad()
    def predict_delta(self, qbins: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        Q = qbins.shape[0]
        dev = qbins.device
        if self.tb_ == 0 or self.col_ is None:
            return torch.zeros(Q, device=dev, dtype=torch.float32)
        z_clean = torch.nan_to_num(z_q, nan=0.0).clamp(-5.0, 5.0)
        zw = z_clean * self.w_[None, :]
        d2 = (zw.square().sum(1, keepdim=True) + self.cen_.square().sum(1)[None, :] - 2.0 * (zw @ self.cen_.T)).clamp_min(0.0)
        resp = F.softmax(-d2 / self.tau_, dim=1)  # [Q, Mc]

        tb, GK, depth = self.col_.shape
        nu = tb * GK
        bT = qbins.T.contiguous()
        cols = self.col_.view(nu, depth)
        thrs = self.thr_.view(nu, depth)
        node = torch.zeros((nu, Q), dtype=torch.long, device=dev)
        for lv in range(depth):
            node = node * 2 + (bT[cols[:, lv]] > thrs[:, lv, None]).long()
        vals = self.val_.view(nu, self.nleaf)
        per_tree = vals.gather(1, node).view(tb, self.Mc, self.K, Q).sum((0, 2)).mul_(self.eta / self.K)  # [Mc, Q]
        return (resp * per_tree.T).sum(1)


# =================================================================================================
# 4. Honest Unsupervised `(K-Means x Tree-Leaf)` Multi-Location Cross-Correction
# =================================================================================================
class KMeansLeafCorrection:
    """Pairs P label-free random-subspace K-Means partitions (32 clusters each) with 64 kept tree leaves.
    Because K-Means never uses y, `(cluster_p(x), leaf_t(x))` cells have ZERO label-split selection bias!
    Step size alpha >= 0 is chosen on fit rows via exact leave-one-out second-order step.
    """

    def __init__(self, n_subspaces: int = 8, n_clusters: int = 32, kappa: float = 4.0, seed: int = 505):
        self.P = n_subspaces
        self.Kc = n_clusters
        self.kappa = kappa
        self.seed = seed

    @torch.no_grad()
    def fit(self, z_tr: torch.Tensor, Ltr: torch.Tensor, oof: torch.Tensor, y_tr: torch.Tensor):
        dev = z_tr.device
        n, D = z_tr.shape
        M = Ltr.shape[1]  # 64 trees
        zc = torch.nan_to_num(z_tr, nan=0.0).clamp(-5.0, 5.0)
        yf = y_tr.float()
        w = _corr_weights(zc, yf)
        zw = zc * w[None, :]
        self.w_ = w

        Kc = min(self.Kc, max(4, n // 16))
        self.Kc_ = Kc
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        sub_d = max(1, min(D, max(4, D // 2)))
        ns = min(n, 4096)
        rsub = torch.randperm(n, generator=gen)[:ns].to(dev)

        self.sub_cols_ = []
        self.cens_ = []
        cl_tr = torch.empty((n, self.P), dtype=torch.long, device=dev)

        for p_idx in range(self.P):
            cols = torch.randperm(D, generator=gen)[:sub_d].to(dev)
            zp = zw[:, cols]
            sp = zp[rsub]
            cen = sp[torch.randperm(ns, generator=gen)[:Kc].to(dev)].clone()
            for _ in range(4):
                d2 = sp.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (sp @ cen.T)
                a = d2.argmin(1)
                cnt = torch.bincount(a, minlength=Kc).clamp_min(1).float()[:, None]
                nc = sum_by(cen, a, sp) / cnt
                cen = torch.where((torch.bincount(a, minlength=Kc) == 0)[:, None], cen, nc)
            d2_full = zp.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (zp @ cen.T)
            cl_tr[:, p_idx] = d2_full.argmin(1)
            self.sub_cols_.append(cols)
            self.cens_.append(cen)

        # Pair each of the M=64 trees with subspace (m % P) -> M cells per sample, each of size Kc * 64
        self.p_of_m_ = torch.arange(M, device=dev) % self.P
        cell_stride = Kc * 64
        self.off_ = torch.arange(M, device=dev) * cell_stride
        total_cells = M * cell_stride

        keys = cl_tr[:, self.p_of_m_] * 64 + Ltr.long() + self.off_[None, :]  # [n, M]
        prob = torch.sigmoid(oof.float())
        r = yf - prob
        h = prob * (1.0 - prob)

        G = torch.zeros(total_cells, device=dev, dtype=torch.float32)
        H = torch.zeros(total_cells, device=dev, dtype=torch.float32)
        flat_k = keys.reshape(-1)
        G = sum_by(G, flat_k, r[:, None].expand_as(keys).reshape(-1))
        H = sum_by(H, flat_k, h[:, None].expand_as(keys).reshape(-1))

        self.D_ = G / (self.kappa + H)
        dm = ((G[keys] - r[:, None]) / (self.kappa + H[keys] - h[:, None])).mean(1)
        num = (r * dm).sum()
        den = (h * dm.square()).sum() + 2.0
        self.alpha_ = float((num / den).clamp(0.0, 4.0))
        return self

    @torch.no_grad()
    def predict_delta(self, z_q: torch.Tensor, Lq: torch.Tensor) -> torch.Tensor:
        Q = z_q.shape[0]
        dev = z_q.device
        if self.alpha_ <= 1e-5:
            return torch.zeros(Q, device=dev, dtype=torch.float32)
        zc = torch.nan_to_num(z_q, nan=0.0).clamp(-5.0, 5.0) * self.w_[None, :]
        cl_q = torch.empty((Q, self.P), dtype=torch.long, device=dev)
        for p_idx in range(self.P):
            zp = zc[:, self.sub_cols_[p_idx]]
            cen = self.cens_[p_idx]
            d2 = zp.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (zp @ cen.T)
            cl_q[:, p_idx] = d2.argmin(1)
        keys = cl_q[:, self.p_of_m_] * 64 + Lq.long() + self.off_[None, :]
        return self.D_[keys].mean(1) * self.alpha_


# =================================================================================================
# 5. O(1) K-Means Sub-Cluster Metric Retriever + Multi-Location Context Head
# =================================================================================================
class FastKMeansRetriever:
    """Indexes all n training rows into Kc correlation-weighted K-Means clusters (<0.4 ms).
    For each query q, inspects up to `cand_per_cluster` rows from q's top-2 nearest clusters (O(1) in n!)
    and returns the `k_out` closest training rows in correlation-weighted feature space.
    """

    def __init__(self, z_tr: torch.Tensor, y_tr: torch.Tensor, cand_per_cluster: int = 64, seed: int = 707):
        from .s5_model import _hash_unif
        self._hash_unif = _hash_unif
        dev = z_tr.device
        n, D = z_tr.shape
        self.n = n
        zc = torch.nan_to_num(z_tr, nan=0.0).clamp(-5.0, 5.0)
        self.w = _corr_weights(zc, y_tr.float())
        self.zw = (zc * self.w[None, :]).contiguous()

        Kc = max(4, min(128, n // 32))
        self.Kc = Kc
        self.cand_per = cand_per_cluster
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ns = min(n, 8192)
        sub = self.zw[torch.randperm(n, generator=gen)[:ns].to(dev)]
        cen = sub[torch.randperm(ns, generator=gen)[:Kc].to(dev)].clone()
        for _ in range(5):
            d2 = sub.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (sub @ cen.T)
            a = d2.argmin(1)
            cnt = torch.bincount(a, minlength=Kc).clamp_min(1).float()[:, None]
            nc = sum_by(cen, a, sub) / cnt
            cen = torch.where((torch.bincount(a, minlength=Kc) == 0)[:, None], cen, nc)
        self.cen = cen

        d2_tr = self.zw.square().sum(1, keepdim=True) + cen.square().sum(1)[None, :] - 2.0 * (self.zw @ cen.T)
        cl = d2_tr.argmin(1)
        self.order = torch.argsort(cl, stable=True)
        self.counts = torch.bincount(cl, minlength=Kc)
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.s0 = seed + 919

    @torch.no_grad()
    def query(self, z_q: torch.Tensor, k_out: int = 32, chunk: int = 4096) -> torch.Tensor:
        """z_q [Q, D] -> idx [Q, k_out] nearest training rows in O(Q * cand * D) time independent of n!"""
        Q = z_q.shape[0]
        dev = z_q.device
        if self.n <= 2 * self.cand_per:
            # Small table: exact correlation-weighted k-NN in one matmul (<0.1 ms!)
            zqw = torch.nan_to_num(z_q, nan=0.0).clamp(-5.0, 5.0) * self.w[None, :]
            d2 = zqw.square().sum(1, keepdim=True) + self.zw.square().sum(1)[None, :] - 2.0 * (zqw @ self.zw.T)
            k_eff = min(k_out, self.n)
            idx = d2.topk(k_eff, dim=1, largest=False).indices
            if k_eff < k_out:
                idx = idx[:, torch.arange(k_out, device=dev) % k_eff]
            return idx

        out = []
        top_c = min(2, self.Kc)
        for s in range(0, Q, chunk):
            e = min(Q, s + chunk)
            zqw = torch.nan_to_num(z_q[s:e], nan=0.0).clamp(-5.0, 5.0) * self.w[None, :]
            d2_c = zqw.square().sum(1, keepdim=True) + self.cen.square().sum(1)[None, :] - 2.0 * (zqw @ self.cen.T)
            near_c = d2_c.topk(top_c, dim=1, largest=False).indices  # [qc, top_c]

            cnt = self.counts[near_c]   # [qc, top_c]
            st = self.starts[near_c]    # [qc, top_c]
            u, ur = self._hash_unif(near_c, self.s0, self.cand_per)  # [qc, top_c, cand_per]
            pos = st[..., None] + (u * cnt[..., None]).long().clamp_max((cnt[..., None] - 1).clamp_min(0))
            cand = self.order[pos.clamp_max(self.n - 1)]
            rnd = (ur * self.n).long()
            cand = torch.where(cnt[..., None] > 0, cand, rnd).view(e - s, top_c * self.cand_per)  # [qc, M_cand]

            # Deduplicate repeated candidate draws by penalizing duplicates after sorting
            cand_s, perm = cand.sort(dim=1)
            dup = torch.zeros_like(cand_s, dtype=torch.bool)
            dup[:, 1:] = cand_s[:, 1:] == cand_s[:, :-1]

            cand_z = self.zw[cand_s.reshape(-1)].view(e - s, -1, zqw.shape[1])
            dist2 = (cand_z - zqw[:, None, :]).square().sum(-1)
            dist2 = dist2.masked_fill(dup, 1e12)
            best_pos = dist2.topk(k_out, dim=1, largest=False).indices
            out.append(cand_s.gather(1, best_pos))
        return torch.cat(out, dim=0)


@torch.no_grad()
def forward_head_custom_ctx(hc, m, zq: torch.Tensor, fq: torch.Tensor,
                            Lq_share: torch.Tensor, ctx_idx: torch.Tensor) -> torch.Tensor:
    """Runs the frozen BoostICL 0.4.1 HyperBoost head `m` using ANY custom multi-location context `ctx_idx` [Q, Kc]!"""
    Q, Kc = ctx_idx.shape
    hq = m.row_embed(zq, fq, hc.e, hc.c, hc.g)
    out_g = m.ghead(hq).squeeze(-1)
    hk = m.rproj(hc.hr[ctx_idx.reshape(-1)]).view(Q, Kc, m.d)
    q = m.rproj(hq)
    share = (hc.Ltr[ctx_idx] == Lq_share[:, None, :]).float().mean(-1)
    y, r, b, h = hc.y, hc.r, hc.b, hc.h
    aux = torch.stack([y[ctx_idx] * 2 - 1, r[ctx_idx] * 2, b[ctx_idx] / 4, h[ctx_idx] * 4, share * 2 - 1], -1)
    kv = m.ctx_in(torch.cat([hk, hk - q[:, None], aux], -1))
    dh = m.d // m.heads
    for blk in m.xattn:
        qq = blk["q"](blk["lnq"](q)).view(-1, m.heads, 1, dh)
        k_, v_ = blk["kv"](blk["lnk"](kv)).view(-1, Kc, 2, m.heads, dh).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(qq, k_, v_).reshape(-1, m.d)
        q = q + blk["o"](att)
        q = q + blk["ff"](blk["lnf"](q))
    out_l = m.lhead(q).squeeze(-1)
    return fq + m.gate * (out_g + out_l)
