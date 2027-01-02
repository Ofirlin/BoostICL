"""S74: UnifiedLeafICL v2 — Scaled (~7M param) bf16 Head with FULL-n Leaf Lookup + CellBlock Global ICL.

Key architectural upgrade over S73 v1:
  - Global CellBlock + 6-layer Global Attention runs on stratified G <= 1536 (2048 infer) context rows
    for O(G) speed (~1.15x Ada).
  - Leaf Neighbor Attention retrieves K_leaf=32 shared-leaf mates across ALL n training rows (up to 100k+!)
    via a lightweight LeafMateEncoder (no CellBlock needed on all n rows!), fixing S73's >5k subsample drop!
  - Metric Neighbor Attention retrieves K_metric=16 nearest neighbors inside G (CellBlock-encoded).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fast_ctx import attend, fold, plain_norm
from .s5_model import HyperBoost, NB16, mlp


MATE_DTYPE = torch.float32


class FeatTok(nn.Module):
    def __init__(self, d: int, heads: int = 6, layers: int = 1):
        super().__init__()
        self.tok = "sup"
        self.tok_in = mlp(NB16 + 2 + 2 * NB16 + 3, 2 * d, d)
        self.ds_in = mlp(5, 2 * d, d)
        self.fenc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True
            ),
            layers,
            enable_nested_tensor=False,
        )
        self.fln = nn.LayerNorm(d)

    def forward(self, *a):
        return HyperBoost.feature_tokens(self, *a)


class Attn(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.lq = nn.LayerNorm(d)
        self.lk = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B, n, d = x.shape
        q = self.q(self.lq(x)).view(B, n, self.h, -1).transpose(1, 2)
        k, v = (
            self.kv(self.lk(c))
            .view(c.shape[0], c.shape[1], self.h, -1)
            .transpose(1, 2)
            .chunk(2, -1)
        )
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, n, d)
        return self.o(out)

    def keys(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kv(self.lk(c)).view(c.shape[0], c.shape[1], self.h, -1).transpose(1, 2).chunk(2, -1)

    def read(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """forward(x, c) with keys(c) already computed."""
        B, n, d = x.shape
        q = self.q(self.lq(x)).view(B, n, self.h, -1).transpose(1, 2)
        return self.o(F.scaled_dot_product_attention(q, *kv).transpose(1, 2).reshape(B, n, d))


class FF(nn.Module):
    def __init__(self, d: int, mult: int = 2):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.net = mlp(d, mult * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.ln(x))


class CellBlock(nn.Module):
    def __init__(self, d: int, heads: int, m: int):
        super().__init__()
        self.ind = nn.Parameter(torch.randn(m, d) * 0.1)
        self.a1 = Attn(d, heads)
        self.a2 = Attn(d, heads)
        self.f1 = FF(d, mult=2)
        self.a3 = Attn(d, heads)
        self.f2 = FF(d, mult=2)

    def induce(self, xg: torch.Tensor) -> torch.Tensor:
        i = self.ind[None].expand(xg.shape[1], -1, -1).to(xg.dtype)
        return i + self.a1(i, xg.transpose(0, 1))

    def forward(self, x: torch.Tensor, I: torch.Tensor, last: bool = False) -> torch.Tensor:
        c = x[:, 2:].transpose(0, 1)
        c = c + self.a2(c, I)
        x = torch.cat([x[:, :2], (c + self.f1(c)).transpose(0, 1)], 1)
        tgt = x[:, :2] if last else x
        x = tgt + self.a3(tgt, x)
        return x + self.f2(x)


class FullNLeafCrossAttn(nn.Module):
    """Cross-attention over K_leaf full-n leaf mates (pre-encoded via fast LeafMateEncoder)."""
    def __init__(self, D: int, heads: int):
        super().__init__()
        self.h = heads
        self.lq = nn.LayerNorm(D)
        self.lk = nn.LayerNorm(D)
        self.q = nn.Linear(D, D)
        self.kv = nn.Linear(D, 2 * D)
        self.o = nn.Linear(D, D)
        self.edge_bias = mlp(2, 16, heads)  # (leaf_share, metric_sim)

    def forward(
        self,
        x: torch.Tensor,         # [R, D]
        kv_tok: torch.Tensor,    # [R, K, D]
        edge: torch.Tensor,      # [R, K, 2]
        valid: torch.Tensor,     # [R, K] bool
    ) -> torch.Tensor:
        R, K, _ = kv_tok.shape
        q = self.q(self.lq(x)).view(R, self.h, 1, -1)
        k, v = self.kv(self.lk(kv_tok)).view(R, K, self.h, -1).transpose(1, 2).chunk(2, -1)
        bias = self.edge_bias(edge.to(x.dtype)).permute(0, 2, 1).to(q.dtype).masked_fill(~valid[:, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, :, None, :])
        return self.o(a.reshape(R, -1) * valid.any(1)[:, None])

    def fast(self, x, x0, edge, valid, some):
        """Same as forward; x0 = plain_norm(kv_tok), some = valid.any(1)[:, None]."""
        bias = self.edge_bias(edge).float().masked_fill(~valid[..., None], -1e4)  # [R, K, h]
        with torch.amp.autocast("cuda", enabled=False):
            a = attend(self.q(self.lq(x.float())).view(len(x), self.h, -1), x0, fold(self, self.lk, self.kv, self.h, True), bias)
        return self.o(a * some)


class UnifiedV2Layer(nn.Module):
    def __init__(self, D: int, heads: int):
        super().__init__()
        self.g = Attn(D, heads)
        self.l = FullNLeafCrossAttn(D, heads)
        self.f = FF(D, mult=3)

    def forward(
        self,
        x: torch.Tensor,
        ctx_g: torch.Tensor,
        leaf_kv: torch.Tensor,
        leaf_edge: torch.Tensor,
        leaf_valid: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.g(x[None], ctx_g[None])[0]
        x = x + self.l(x, leaf_kv, leaf_edge, leaf_valid)
        return x + self.f(x)

    def fast(self, x, g_kv, x0, edge, valid, some):
        x = x + self.g.read(x[None], g_kv)[0]
        x = x + self.l.fast(x, x0, edge, valid, some)
        return x + self.f(x)


@torch.no_grad()
def select_top_cols(z_fit: torch.Tensor, y_fit: torch.Tensor, max_cols: int) -> torch.Tensor | None:
    C = z_fit.shape[1]
    if C <= max_cols:
        return None
    zf = z_fit.float().clamp(-5.0, 5.0)
    zc = zf - zf.mean(0, keepdim=True)
    yf = y_fit.float()
    yc = yf - yf.mean()
    denom = zc.pow(2).sum(0).sqrt() * yc.pow(2).sum().sqrt() + 1e-6
    corr = (zc * yc[:, None]).sum(0).abs() / denom
    return corr.topk(max_cols).indices.sort().values


@torch.no_grad()
def sample_stratified(y_fit: torch.Tensor, gmax: int, seed: int | None = None) -> torch.Tensor:
    n = len(y_fit)
    dev = y_fit.device
    if n <= gmax:
        return torch.arange(n, device=dev, dtype=torch.long)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 19)
    pos = torch.nonzero(y_fit > 0.5, as_tuple=False).squeeze(-1)
    neg = torch.nonzero(y_fit <= 0.5, as_tuple=False).squeeze(-1)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return torch.randperm(n, device=dev, generator=gen)[:gmax]
    k_pos = int(round(gmax * (n_pos / n)))
    floor = min(32, n_pos, n_neg, gmax // 4)
    k_pos = max(floor, min(gmax - floor, k_pos))
    k_pos = min(k_pos, n_pos)
    k_neg = min(gmax - k_pos, n_neg)
    if k_pos + k_neg < gmax:
        k_pos = min(n_pos, gmax - k_neg)
    ip = pos[torch.randperm(n_pos, device=dev, generator=gen)[:k_pos]]
    in_ = neg[torch.randperm(n_neg, device=dev, generator=gen)[:k_neg]]
    return torch.cat([ip, in_], dim=0)


@torch.no_grad()
def leaf_index(Lc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training rows sorted by leaf for every tree: order [T, n], counts and starts [64, T], leaves as uint8 [n, T]."""
    order = Lc.argsort(dim=0, stable=True)
    cnt = torch.zeros(64, Lc.shape[1], device=Lc.device, dtype=torch.long).scatter_add_(
        0, Lc.clamp(0, 63), torch.ones_like(order)
    )
    return order.T.to(torch.int32).contiguous(), cnt, cnt.cumsum(0) - cnt, Lc.to(torch.uint8)


@torch.no_grad()
def leaf_neighbors_full(
    Lr: torch.Tensor,
    Lc: torch.Tensor,
    K: int = 32,
    trees: int = 16,
    per: int = 8,
    self_ids: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
    chunk: int = 16384,
    index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU top-K shared-leaf neighbors across ALL n training rows Lc [n, T_keep]."""
    n, dev = Lc.shape[0], Lc.device
    nt = min(trees, Lc.shape[1])
    ts = torch.randperm(Lc.shape[1], device=dev, generator=gen)[:nt]
    if index is None:
        index = leaf_index(Lc)
    order, cnt, st, Lcu8 = index[0][ts], index[1][:, ts], index[2][:, ts], index[3]
    I, S = [], []
    for a in range(0, Lr.shape[0], chunk):
        lr = Lr[a:a + chunk]
        R = lr.shape[0]
        u = torch.rand(R, nt, per, device=dev, generator=gen)
        q = lr[:, ts].clamp(0, 63)
        c = cnt.gather(0, q)
        s = st.gather(0, q)
        pos = (s[..., None] + (u * c[..., None]).long()).clamp_max(n - 1)
        cand = order[torch.arange(nt, device=dev)[None, :, None], pos].reshape(R, -1).long()
        bad = (c == 0)[..., None].expand(-1, -1, per).reshape(R, -1)
        sh = (lr[:, None].to(torch.uint8) == Lcu8[cand]).float().mean(-1)
        sh = sh.masked_fill(bad, -1.0)
        if self_ids is not None:
            sh = sh.masked_fill(cand == self_ids[a:a + R, None], -1.0)
        cs, o = cand.sort(1)
        sh = sh.gather(1, o)
        sh[:, 1:] = sh[:, 1:].masked_fill(cs[:, 1:] == cs[:, :-1], -1.0)
        k_eff = min(K, sh.shape[1])
        top = sh.topk(k_eff, 1)
        I.append(cs.gather(1, top.indices))
        S.append(top.values)
    return torch.cat(I), torch.cat(S)


class UnifiedLeafICLv2(nn.Module):
    def __init__(
        self,
        d: int = 96,
        D: int = 256,
        cell_layers: int = 2,
        row_layers: int = 6,
        m: int = 12,
        max_cols: int = 32,
        gmax: int = 1536,
        k_leaf: int = 32,
        q_chunk: int = 2048,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, D=D, cell_layers=cell_layers, row_layers=row_layers,
            m=m, max_cols=max_cols, gmax=gmax, k_leaf=k_leaf, q_chunk=q_chunk,
        )
        self.d = d
        self.D = D
        self.max_cols = max_cols
        self.gmax = gmax
        self.k_leaf = k_leaf
        self.q_chunk = q_chunk

        # 1. Feature & CellBlock encoder (runs on G <= 1536/2048 + queries Q)
        self.ft = FeatTok(d, heads=6, layers=1)
        self.z_in = mlp(3, d, d)
        self.b_in = nn.Embedding(32, d)
        self.cls = nn.Parameter(torch.randn(2, d) * 0.1)
        self.cy = nn.Embedding(2, d)
        self.cr = nn.Linear(3, d)
        self.cells = nn.ModuleList(CellBlock(d, 6, m) for _ in range(cell_layers))

        # 2. Fast Full-n LeafMateEncoder (encodes ANY retrieved leaf mate from all n rows without CellBlock!)
        # Per-mate summary: weighted feature projection via e [C, d] + (y, oof, r_oof, h_oof, share, sim, |z_q - z_c| mean)
        self.mate_feat_proj = nn.Linear(d, D)
        self.mate_aux_proj = mlp(8, D, D)
        self.mate_ln = nn.LayerNorm(D)

        # 3. Row state projection + tree/label conditioning
        self.row_proj = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, D))
        self.base_in = mlp(3, D, D)
        self.ry = nn.Embedding(2, D)
        self.rr = nn.Linear(2, D)
        self.ds_proj = nn.Linear(d + 4, D)

        # 4. Auxiliary tree-free TFM head (forces rich raw tabular CellBlock representations)
        self.aux_attn = Attn(D, 8)
        self.aux_head = nn.Sequential(nn.LayerNorm(D), mlp(D, D, 1))

        # 5. 6-layer Unified Global + Full-n Leaf Attention Transformer
        self.layers = nn.ModuleList(UnifiedV2Layer(D, 8) for _ in range(row_layers))
        self.out = nn.Sequential(nn.LayerNorm(D), mlp(D, D, 1))

        for w in (self.cy.weight, self.ry.weight, self.b_in.weight):
            nn.init.normal_(w, std=0.3)
        nn.init.normal_(self.out[1][-1].weight, std=0.01)
        nn.init.zeros_(self.out[1][-1].bias)
        nn.init.normal_(self.aux_head[1][-1].weight, std=0.01)
        nn.init.zeros_(self.aux_head[1][-1].bias)

    def _embed_cells(self, z: torch.Tensor, bins: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        z = z.clamp(-5.0, 5.0)
        x = self.z_in(torch.stack([z, z * z * 0.25, torch.tanh(2.0 * z)], dim=-1))
        x = x + self.b_in(bins.clamp(0, 31)) + e[None]
        cls = self.cls[None].expand(len(x), -1, -1).to(x.dtype)
        return torch.cat([cls, x], dim=1)

    def _encode_base(self, b: torch.Tensor) -> torch.Tensor:
        bc = b.clamp(-12.0, 12.0)
        return self.base_in(torch.stack([bc / 4.0, (bc / 4.0) ** 2, torch.sigmoid(bc)], dim=-1))

    def mate_rows(self, z: torch.Tensor, e: torch.Tensor, bias: bool = True) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p = self.mate_feat_proj
            x = z.float().clamp(-5.0, 5.0) @ (e.float() @ p.weight.float().T) / math.sqrt(max(1, z.shape[1]))
            return x + p.bias.float() if bias else x

    def _encode_leaf_mates(
        self,
        z_r: torch.Tensor,       # [R, C]
        z_all_n: torch.Tensor,   # [n, C]
        y_all_n: torch.Tensor,   # [n]
        oof_n: torch.Tensor,     # [n]
        r_oof_n: torch.Tensor,   # [n]
        h_oof_n: torch.Tensor,   # [n]
        e: torch.Tensor,         # [C, d]
        I_leaf: torch.Tensor,    # [R, K]
        S_leaf: torch.Tensor,    # [R, K]
        mate_tr: torch.Tensor | None = None,  # [n, D] mate_rows(z_all_n, e)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encodes K full-n leaf mates in O(R * K * C) without running CellBlock on all n rows!"""
        C = float(max(1, z_r.shape[1]))
        zr = z_r.float().clamp(-5.0, 5.0)
        zm = z_all_n[I_leaf].float().clamp(-5.0, 5.0)  # [R, K, C]
        diff = zm - zr[:, None, :]
        d2 = diff.pow(2).sum(-1)  # [R, K]
        sim = torch.exp(-d2 / C)  # [R, K]
        sh = S_leaf.clamp_min(0.0)
        valid = S_leaf >= 0.0

        # mate_feat_proj((diff @ e) / sqrt(C)) is linear: training part from fit, minus the row's own part
        if mate_tr is None:
            mate_tr = self.mate_rows(z_all_n, e)
        f_emb = mate_tr[I_leaf] - self.mate_rows(zr, e, bias=False)[:, None, :]

        ym = y_all_n[I_leaf]
        om = oof_n[I_leaf].clamp(-10.0, 10.0)
        rm = r_oof_n[I_leaf]
        hm = h_oof_n[I_leaf]
        aux = torch.stack([
            ym * 2.0 - 1.0,
            om / 4.0,
            rm * 2.0,
            hm * 4.0,
            sh * 2.0 - 1.0,
            sim * 2.0 - 1.0,
            rm * sh * 2.0,
            diff.abs().mean(-1).clamp_max(5.0) / 2.5,
        ], dim=-1).to(e.dtype)
        kv_tok = self.mate_ln(f_emb + self.mate_aux_proj(aux))
        edge = torch.stack([sh, sim], dim=-1)
        return kv_tok, edge, valid

    @torch.no_grad()
    def fit_cache(
        self,
        z_fit: torch.Tensor,
        b_fit: torch.Tensor,
        y_fit: torch.Tensor,
        oof: torch.Tensor,
        L_fit: torch.Tensor,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Precompute context-side tensors once at fit() time for ultra-fast inference."""
        n = len(y_fit)
        dev = z_fit.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 74)

        sel = select_top_cols(z_fit, y_fit, self.max_cols)
        zf_s = z_fit[:, sel] if sel is not None else z_fit
        bf_s = b_fit[:, sel] if sel is not None else b_fit
        yf = y_fit.float()
        oof_f = oof.float()
        p_oof_all = torch.sigmoid(oof_f)
        r_oof_all = yf - p_oof_all
        h_oof_all = p_oof_all * (1.0 - p_oof_all)

        G_sub = sample_stratified(yf, self.gmax, seed=seed)
        ng = len(G_sub)
        zg, bg, yg = zf_s[G_sub], bf_s[G_sub], yf[G_sub]
        oof_g, r_g, h_g = oof_f[G_sub], r_oof_all[G_sub], h_oof_all[G_sub]
        Lg = L_fit[G_sub].long()

        p_fit = yf.mean().clamp(1e-4, 1.0 - 1e-4)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e, ds_raw = self.ft(zg, bg, yg, ng, r_g, h_g, oof_g)
            ds_extra = torch.stack([
                torch.tensor(math.log(max(n, 2)) / 10.0, device=dev, dtype=ds_raw.dtype),
                torch.tensor(math.log(max(z_fit.shape[1], 1)) / 5.0, device=dev, dtype=ds_raw.dtype),
                p_fit.to(ds_raw.dtype),
                F.binary_cross_entropy_with_logits(oof_g, yg).detach().to(ds_raw.dtype),
            ])
            ds_vec = self.ds_proj(torch.cat([ds_raw, ds_extra], dim=0))

            x_g = self._embed_cells(zg, bg, e)
            ctx_cond = (
                self.cy(yg.long())
                + self.cr(torch.stack([oof_g.clamp(-10, 10) / 4.0, r_g, h_g], dim=-1))
            )[:, None, :]
            I_list = []
            for li, cell in enumerate(self.cells):
                I_l = cell.induce(x_g[:, 2:] + ctx_cond)
                I_list.append(I_l)
                x_g = cell(x_g, I_l, last=(li == len(self.cells) - 1))
            raw_g = self.row_proj(x_g.reshape(ng, -1))

            # Full-n leaf mates for G!
            index = leaf_index(L_fit.long())
            mate_tr = self.mate_rows(zf_s, e)
            Il_g, Sl_g = leaf_neighbors_full(Lg, L_fit.long(), K=self.k_leaf, self_ids=G_sub, gen=gen, index=index)
            kv_g, edge_g, val_g = self._encode_leaf_mates(
                zg, zf_s, yf, oof_f, r_oof_all, h_oof_all, e, Il_g, Sl_g, mate_tr
            )

            h_state = (
                raw_g
                + self._encode_base(oof_g)
                + self.ry(yg.long())
                + self.rr(torch.stack([r_g, h_g], dim=-1))
                + ds_vec[None]
            )
            ctx_layers = []
            x0, some = plain_norm(kv_g).to(MATE_DTYPE), val_g.any(1)[:, None]
            for layer in self.layers:
                ctx_layers.append(layer.g.keys(h_state[None]))  # all that a query needs from the context rows
                h_state = layer.fast(h_state, ctx_layers[-1], x0, edge_g, val_g, some)

        return dict(
            sel=sel,
            zf_s=zf_s,
            yf=yf,
            oof_f=oof_f,
            r_oof_all=r_oof_all,
            h_oof_all=h_oof_all,
            L_fit=L_fit.long(),
            index=index,
            mate_tr=mate_tr,
            e=e,
            ds_vec=ds_vec,
            I_list=I_list,
            ctx_layers=ctx_layers,
        )

    @torch.no_grad()
    def predict_cache(
        self,
        cache: dict[str, Any],
        z_q: torch.Tensor,
        b_q: torch.Tensor,
        f_q: torch.Tensor,
        L_q: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        sel = cache["sel"]
        zq_s = z_q[:, sel] if sel is not None else z_q
        bq_s = b_q[:, sel] if sel is not None else b_q
        dev = zq_s.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 74)
        e, ds_vec, I_list, ctx_layers = cache["e"], cache["ds_vec"], cache["I_list"], cache["ctx_layers"]

        outs = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for a in range(0, len(zq_s), self.q_chunk):
                b_ = a + self.q_chunk
                zc = zq_s[a:b_]
                bc = bq_s[a:b_]
                fc = f_q[a:b_].float()
                Lc = L_q[a:b_].long()

                xq = self._embed_cells(zc, bc, e)
                for li, cell in enumerate(self.cells):
                    xq = cell(xq, I_list[li], last=(li == len(self.cells) - 1))
                raw_q = self.row_proj(xq.reshape(len(xq), -1))

                Il_q, Sl_q = leaf_neighbors_full(Lc, cache["L_fit"], K=self.k_leaf, self_ids=None, gen=gen, index=cache["index"])
                kv_q, edge_q, val_q = self._encode_leaf_mates(
                    zc, cache["zf_s"], cache["yf"], cache["oof_f"],
                    cache["r_oof_all"], cache["h_oof_all"], e, Il_q, Sl_q, cache["mate_tr"]
                )

                h_q = raw_q + self._encode_base(fc) + ds_vec[None]
                x0, some = plain_norm(kv_q).to(MATE_DTYPE), val_q.any(1)[:, None]
                for li, layer in enumerate(self.layers):
                    h_q = layer.fast(h_q, ctx_layers[li], x0, edge_q, val_q, some)
                outs.append(fc + self.out(h_q).squeeze(-1).float())
        return torch.cat(outs, dim=0)

    def forward(self, t: dict[str, Any], seed: int | None = None) -> dict[str, torch.Tensor]:
        n = int(t["n"])
        z_all, b_all = t["z"], t["bins"]
        y_fit = t["y"].float()
        f_all = t["f"].float()
        oof = t["oof"].float()
        L_all = t["leaves"].long()

        z_fit, z_q = z_all[:n], z_all[n:]
        b_fit, b_q = b_all[:n], b_all[n:]
        L_fit, L_q = L_all[:n], L_all[n:]
        f_q = f_all[n:]

        dev = z_fit.device
        gen = None
        if seed is not None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) + 74)

        sel = select_top_cols(z_fit, y_fit, self.max_cols)
        zf_s = z_fit[:, sel] if sel is not None else z_fit
        bf_s = b_fit[:, sel] if sel is not None else b_fit
        zq_s = z_q[:, sel] if sel is not None else z_q
        bq_s = b_q[:, sel] if sel is not None else b_q

        p_oof_all = torch.sigmoid(oof)
        r_oof_all = y_fit - p_oof_all
        h_oof_all = p_oof_all * (1.0 - p_oof_all)

        G_sub = sample_stratified(y_fit, self.gmax, seed=seed)
        ng = len(G_sub)
        zg, bg, yg = zf_s[G_sub], bf_s[G_sub], y_fit[G_sub]
        oof_g, r_g, h_g = oof[G_sub], r_oof_all[G_sub], h_oof_all[G_sub]
        Lg = L_fit[G_sub]

        p_fit = y_fit.mean().clamp(1e-4, 1.0 - 1e-4)
        prior_logit = torch.logit(p_fit)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e, ds_raw = self.ft(zg, bg, yg, ng, r_g, h_g, oof_g)
            ds_extra = torch.stack([
                torch.tensor(math.log(max(n, 2)) / 10.0, device=dev, dtype=ds_raw.dtype),
                torch.tensor(math.log(max(z_fit.shape[1], 1)) / 5.0, device=dev, dtype=ds_raw.dtype),
                p_fit.to(ds_raw.dtype),
                F.binary_cross_entropy_with_logits(oof_g, yg).detach().to(ds_raw.dtype),
            ])
            ds_vec = self.ds_proj(torch.cat([ds_raw, ds_extra], dim=0))

            x_g = self._embed_cells(zg, bg, e)
            ctx_cond = (
                self.cy(yg.long())
                + self.cr(torch.stack([oof_g.clamp(-10, 10) / 4.0, r_g, h_g], dim=-1))
            )[:, None, :]
            I_list = []
            for li, cell in enumerate(self.cells):
                I_l = cell.induce(x_g[:, 2:] + ctx_cond)
                I_list.append(I_l)
                x_g = cell(x_g, I_l, last=(li == len(self.cells) - 1))
            raw_g = self.row_proj(x_g.reshape(ng, -1))

            raw_q_parts = []
            for a in range(0, len(zq_s), self.q_chunk):
                xq = self._embed_cells(zq_s[a:a + self.q_chunk], bq_s[a:a + self.q_chunk], e)
                for li, cell in enumerate(self.cells):
                    xq = cell(xq, I_list[li], last=(li == len(self.cells) - 1))
                raw_q_parts.append(self.row_proj(xq.reshape(len(xq), -1)))
            raw_q = torch.cat(raw_q_parts, dim=0)

            # Auxiliary tree-free TFM head
            aux_ctx = raw_g + self.ry(yg.long()) + ds_vec[None]
            aux_q = raw_q + ds_vec[None]
            aux_q = aux_q + self.aux_attn(aux_q[None], aux_ctx[None])[0]
            l_aux = prior_logit.float() + self.aux_head(aux_q).squeeze(-1).float()

            # Full-n leaf mates for BOTH G and Q!
            Il_g, Sl_g = leaf_neighbors_full(Lg, L_fit, K=self.k_leaf, self_ids=G_sub, gen=gen)
            kv_g, edge_g, val_g = self._encode_leaf_mates(
                zg, zf_s, y_fit, oof, r_oof_all, h_oof_all, e, Il_g, Sl_g
            )

            Il_q, Sl_q = leaf_neighbors_full(L_q, L_fit, K=self.k_leaf, self_ids=None, gen=gen)
            kv_q, edge_q, val_q = self._encode_leaf_mates(
                zq_s, zf_s, y_fit, oof, r_oof_all, h_oof_all, e, Il_q, Sl_q
            )

            h_g = (
                raw_g
                + self._encode_base(oof_g)
                + self.ry(yg.long())
                + self.rr(torch.stack([r_g, h_g], dim=-1))
                + ds_vec[None]
            )
            h_q = raw_q + self._encode_base(f_q) + ds_vec[None]

            for layer in self.layers:
                h_g_in = h_g
                h_g = layer(h_g, h_g_in, kv_g, edge_g, val_g)
                hq_out = []
                for a in range(0, len(h_q), self.q_chunk):
                    b_ = a + self.q_chunk
                    hq_out.append(layer(h_q[a:b_], h_g_in, kv_q[a:b_], edge_q[a:b_], val_q[a:b_]))
                h_q = torch.cat(hq_out, dim=0)

            delta_q = self.out(h_q).squeeze(-1).float()
            logit = f_q + delta_q

        return dict(logit=logit, l_aux=l_aux, delta=delta_q)
