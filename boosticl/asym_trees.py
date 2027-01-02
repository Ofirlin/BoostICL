"""Asymmetric (every node has its own split) depth-6 trees on the shared bins: fit_asym_gpu, AsymTrees. From s70_engines."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from . import kernels
from .s7_backbone import DEPTH, NLEAF

NNODES = (1 << DEPTH) - 1  # 63 internal nodes for depth-6 asymmetric tree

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

    kr = None
    if (full or use_mvs) and K * NLEAF <= 1024 and dev.type == "cuda" and kernels.get() is not None:
        kr = kernels.Round(binsT_u8, n, ns, feats, K, B, lam, SH, SL, False, eta / K, min_child_h, gamma)
        slot_tab = torch.arange(T * K, device=dev).view(T, K)
        yk = yf.contiguous()

    def rnd_k():  # S88k: the round below in a few hand-written kernels
        kr.grad(f, yk, not use_mvs)
        if use_mvs:
            si, wm = kr.pick(tpos, ar_n, seed + 11, S7.MVS_LAM, S7.MVS_FLOOR, S7.MVS_WMAX)
            kr.sample(si, wm)
        kr.trees(tpos, col_all, thr_all, None)
        kr.leaves(tpos, f, floo, leavesT, slot_tab, val_all)
        xl, tl = (f[n:n + nv], yval) if yval is not None else (floo, yf)
        loss = torch.addcmul(F.softplus(xl), tl, xl, value=-1.0).mean()
        better = chk_tab.index_select(0, tpos) & (loss < best_loss)
        torch.where(better, loss, best_loss, out=best_loss)
        torch.where(better, tpos + 1, best_t, out=best_t)
        kr.keep_best(better, f, f_best, floo, floo_best)
        tpos.add_(1)

    def rnd():
        if kr is not None:
            return rnd_k()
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
        t_done = 0
        if not S7._GRAPH_WARM:  # round 0 eager on a side stream, once per process
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                rnd()
            torch.cuda.current_stream().wait_stream(st)
            S7._GRAPH_WARM, t_done = True, 1
        r0 = t_done
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=kernels.capture_stream()):
            rnd()
        known_bt = 0
        for t in range(r0, T):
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


