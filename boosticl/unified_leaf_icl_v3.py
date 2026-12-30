"""UnifiedLeafICLv3: Amortized Goldberger ModernNCA (<0.5 ms) + Per-Query Tree Recalibration.

Subclasses UnifiedLeafICLv2 (full-n leaf lookup + CellBlock global ICL) and adds:
  1. AmortizedModernNCA: predicts dataset-specific low-rank metric projection A [C, d_nca=24]
     and temperature tau from CellBlock feature + inducing tokens, computes exact soft-kNN
     attention over G in one matmul (~0.2 ms), and injects post-attention ModernNCA summary
     features into every row state.
  2. Per-Query Tree Recalibration: logit(q) = (1 + 0.5*tanh(alpha_head(h_q))) * f_q + delta_q.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unified_leaf_icl_v2 import (
    UnifiedLeafICLv2,
    select_top_cols,
    sample_stratified,
    leaf_neighbors_full,
)


class AmortizedModernNCA(nn.Module):
    """Amortized Goldberger NCA / ModernNCA head (<0.5 ms on GPU)."""
    def __init__(self, d: int = 96, D: int = 256, d_nca: int = 24):
        super().__init__()
        self.d_nca = d_nca
        self.feat_mlp = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, 128), nn.GELU())
        self.a_head = nn.Linear(128, d_nca)
        self.tau_head = nn.Linear(128, 1)
        self.fuse = nn.Sequential(nn.LayerNorm(d_nca + 5), nn.Linear(d_nca + 5, D), nn.GELU(), nn.Linear(D, D))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def predict_metric(self, e: torch.Tensor, I_last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.feat_mlp(torch.cat([e, I_last.mean(dim=1), I_last.amax(dim=1)], dim=-1))
        A = F.normalize(self.a_head(f).float(), dim=0, eps=1e-5)
        log_tau = self.tau_head(f.mean(dim=0)).float().clamp(-2.0, 2.5)
        tau = torch.exp(log_tau) * math.sqrt(float(self.d_nca))
        return A, tau

    def apply_nca(
        self,
        z_r: torch.Tensor,
        u_g: torch.Tensor,
        u_g_norm: torch.Tensor,
        y_g: torch.Tensor,
        oof_g: torch.Tensor,
        r_g: torch.Tensor,
        A: torch.Tensor,
        tau: torch.Tensor,
        self_mask: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            u_r = z_r.float().clamp(-5.0, 5.0) @ A.float()
            u_r_norm = u_r.pow(2).sum(dim=1, keepdim=True)
            u_gf = u_g.float()
            d2 = (u_r_norm + u_g_norm.float()[None, :] - 2.0 * (u_r @ u_gf.T)).clamp_min(0.0)
            tau_f = tau.float().clamp_min(0.25)
            logits = (-d2 / tau_f).clamp(-40.0, 0.0)
            if self_mask and len(u_r) == len(u_gf):
                eye = torch.eye(len(u_r), device=u_r.device, dtype=torch.bool)
                logits = logits.masked_fill(eye, -1e4)
                d2_min = d2.masked_fill(eye, 1e4).amin(dim=1)
            else:
                d2_min = d2.amin(dim=1)

            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            p_y = 0.98 * (p @ y_g.float()) + 0.01
            l_nca = torch.logit(p_y)

            u_ctx = p @ u_gf
            u_diff = (u_ctx - u_r).clamp(-5.0, 5.0)
            oof_ctx = (p @ oof_g.float()).clamp(-10.0, 10.0) / 4.0
            r_ctx = (p @ r_g.float()) * 2.0
            ent = -(p * log_p.clamp_min(-30.0)).sum(dim=-1) / math.log(max(len(u_gf), 2))
            dmin_s = (d2_min / tau_f).clamp_max(10.0) / 5.0

            vec = torch.cat([
                u_diff,
                torch.stack([l_nca.clamp(-10.0, 10.0) / 4.0, oof_ctx, r_ctx, ent, dmin_s], dim=-1),
            ], dim=-1)
        return self.fuse(vec.to(self.fuse[1].weight.dtype)), l_nca


class UnifiedLeafICLv3(UnifiedLeafICLv2):
    def __init__(self, d_nca: int = 24, **kwargs):
        super().__init__(**kwargs)
        self.cfg["d_nca"] = d_nca
        self.nca = AmortizedModernNCA(d=self.d, D=self.D, d_nca=d_nca)
        self.alpha_head = nn.Sequential(nn.LayerNorm(self.D), nn.Linear(self.D, 1))
        nn.init.zeros_(self.alpha_head[-1].weight)
        nn.init.zeros_(self.alpha_head[-1].bias)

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
        n = len(y_fit)
        dev = z_fit.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 75)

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

            A, tau = self.nca.predict_metric(e, I_list[-1])
            u_g = zg.float().clamp(-5.0, 5.0) @ A
            u_g_norm = u_g.pow(2).sum(dim=1)
            nca_g, _ = self.nca.apply_nca(zg, u_g, u_g_norm, yg, oof_g, r_g, A, tau, self_mask=True)

            Il_g, Sl_g = leaf_neighbors_full(Lg, L_fit.long(), K=self.k_leaf, self_ids=G_sub, gen=gen)
            kv_g, edge_g, val_g = self._encode_leaf_mates(
                zg, zf_s, yf, oof_f, r_oof_all, h_oof_all, e, Il_g, Sl_g
            )

            h_state = (
                raw_g
                + nca_g
                + self._encode_base(oof_g)
                + self.ry(yg.long())
                + self.rr(torch.stack([r_g, h_g], dim=-1))
                + ds_vec[None]
            )
            ctx_layers = []
            for layer in self.layers:
                ctx_layers.append(h_state)
                h_state = layer(h_state, h_state, kv_g, edge_g, val_g)

        return dict(
            sel=sel, zf_s=zf_s, yf=yf, oof_f=oof_f, r_oof_all=r_oof_all, h_oof_all=h_oof_all,
            L_fit=L_fit.long(), e=e, ds_vec=ds_vec, I_list=I_list, ctx_layers=ctx_layers,
            A=A, tau=tau, u_g=u_g, u_g_norm=u_g_norm, yg=yg, oof_g=oof_g, r_g=r_g,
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
        gen.manual_seed(int(seed) + 75)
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

                nca_q, _ = self.nca.apply_nca(
                    zc, cache["u_g"], cache["u_g_norm"], cache["yg"],
                    cache["oof_g"], cache["r_g"], cache["A"], cache["tau"], self_mask=False
                )

                Il_q, Sl_q = leaf_neighbors_full(Lc, cache["L_fit"], K=self.k_leaf, self_ids=None, gen=gen)
                kv_q, edge_q, val_q = self._encode_leaf_mates(
                    zc, cache["zf_s"], cache["yf"], cache["oof_f"],
                    cache["r_oof_all"], cache["h_oof_all"], e, Il_q, Sl_q
                )

                h_q = raw_q + nca_q + self._encode_base(fc) + ds_vec[None]
                for li, layer in enumerate(self.layers):
                    h_q = layer(h_q, ctx_layers[li], kv_q, edge_q, val_q)
                alpha_q = 1.0 + 0.5 * torch.tanh(self.alpha_head(h_q).squeeze(-1).float())
                delta_q = self.out(h_q).squeeze(-1).float()
                outs.append(alpha_q * fc + delta_q)
        return torch.cat(outs, dim=0)
