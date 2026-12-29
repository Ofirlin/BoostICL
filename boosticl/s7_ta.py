"""S7 backbone sweep / evaluation: TabArena binary tasks (official folds) and the 36 real val tables.

Each --cfg is name=key:val,... over Cfg fields (T K eta B nan_bin es patience colfrac split_rows) plus cat=code|te|tec
  code  categorical -> category codes (s6)
  te    categorical -> smoothed target mean (5-fold out-of-fold on train rows, full train for queries, m=10)
  tec   both columns
  tecoh tec + one-hot indicators for categoricals with 3..16 train levels
Models per cfg: <tag><name>:P0 and, with --ck, <tag><name>:<head>. Events: case (TabArena, ta_report-compatible),
val (real val table), done. time_ms = encode + transfer + quantile + backbone (+ head), one call after warm-up.

usage: python s7_ta.py --ta ../tabarena/ta.json --folds 0 --val --cfg s6=cat:code --cfg r128=T:128,K:4,eta:.1,es:1,nan_bin:1,cat:te
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

if __package__:  # installed package (boosticl.s7_ta)
    from . import s7_backbone as S7
else:  # flat research scripts
    sys.path.insert(0, str(Path(__file__).parent))
    import s7_backbone as S7  # noqa: E402

DEV = os.environ.get("BOOSTICL_DEVICE", "cuda")  # S21cpu: "cpu" for the CPU timing path
QCH = 16384
CMAX = 64
OH_MAX = 16
FREQ_MIN = 64


def parse_cfg(spec):
    name, _, kv = spec.partition("=")
    cfg, cat = S7.Cfg(), "code"
    for item in filter(None, kv.split(",")):
        k, v = item.split(":")
        if k == "cat":
            cat = v
        elif k in ("nan_bin", "es", "graph", "sr_cycle"):
            setattr(cfg, k, bool(int(v)))
        elif k == "split_rows":
            cfg.split_rows = int(v) or None
        elif k in ("eta", "colfrac", "lam", "screen", "bagrows", "es_hon"):
            setattr(cfg, k, float(v))
        else:
            setattr(cfg, k, int(v))
    return name, cfg, cat


def te_cols(c, y, n, seed=0, m=10.0, nfold=5):
    """c int codes [N] (-1 = missing -> own level), y [n] 0/1. OOF target encoding for train rows."""
    c = c.astype(np.int64).copy()
    c[c < 0] = c.max() + 1
    Kc = int(c.max()) + 1
    prior = y.mean()
    s = np.bincount(c[:n], weights=y, minlength=Kc)
    k = np.bincount(c[:n], minlength=Kc).astype(np.float64)
    out = np.empty(len(c), np.float32)
    out[n:] = (s[c[n:]] + m * prior) / (k[c[n:]] + m)
    fid = np.random.default_rng(seed).permutation(n) % nfold
    for f_ in range(nfold):
        idx = np.nonzero(fid == f_)[0]
        sf = s - np.bincount(c[idx], weights=y[idx], minlength=Kc)
        kf = k - np.bincount(c[idx], minlength=Kc)
        out[idx] = (sf[c[idx]] + m * prior) / (kf[c[idx]] + m)
    return out


def encode_frame(frame):
    cols, iscat = [], []
    for c in frame.columns:
        s = frame[c]
        if not pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype):  # str/object/category/bool
            cols.append(s.astype("category").cat.codes.to_numpy().astype(np.float32))
            iscat.append(True)
        else:
            cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan))
            iscat.append(False)
    return np.stack(cols, 1), np.array(iscat)


def apply_cat(x, iscat, ytr, n, mode):
    """x float [N,C] with category codes (-1 missing) in iscat columns."""
    if mode == "code" or not iscat.any():
        x = x.copy()
        cc = x[:, iscat]
        cc[cc < 0] = np.nan
        x[:, iscat] = cc
        return x
    te = np.stack([te_cols(x[:, j], ytr, n, seed=j) for j in np.nonzero(iscat)[0]], 1)
    return np.concatenate([x[:, ~iscat], te] + _cat_rest(x, iscat, n, mode), 1)


def _cat_rest(x, iscat, n, mode):
    """The y-independent blocks that apply_cat appends after the target encoding."""
    out = []
    if mode in ("tec", "tecoh", "tecohf"):
        cc = x[:, iscat].copy()
        cc[cc < 0] = np.nan
        out.append(cc)
    if mode == "tecohf":  # + frequency encoding for high-cardinality categoricals (> FREQ_MIN train levels)
        for j in np.nonzero(iscat)[0]:
            c = np.nan_to_num(x[:, j], nan=-1).astype(np.int64) + 1
            if len(np.unique(c[:n])) > FREQ_MIN:
                k = np.bincount(c[:n], minlength=c.max() + 1)
                out.append((k[c].astype(np.float32) / n)[:, None])
    if mode in ("tecoh", "tecohf"):  # one-hot indicators for categoricals with <= OH_MAX train levels (missing = its own level)
        for j in np.nonzero(iscat)[0]:
            c = np.nan_to_num(x[:, j], nan=-1).astype(np.int64)
            lv = np.unique(c[:n])
            if 2 < len(lv) <= OH_MAX:
                out.append((c[:, None] == lv[None]).astype(np.float32))
    return out


def te_cols_mc(c, Y, C, n, seed=0, m=10.0, nfold=5):
    """S20b: te_cols(c, (Y == k).astype(float), n, seed) for every class k at once -> [N, C] (identical values:
    the 0/1 sums are exact integers in float64)."""
    c = c.astype(np.int64).copy()
    c[c < 0] = c.max() + 1
    Kc = int(c.max()) + 1
    prior = np.bincount(Y, minlength=C).astype(np.float64) / n
    s = np.bincount(c[:n] * C + Y, minlength=Kc * C).reshape(Kc, C).astype(np.float64)
    k = np.bincount(c[:n], minlength=Kc).astype(np.float64)
    out = np.empty((len(c), C), np.float32)
    out[n:] = (s[c[n:]] + m * prior) / (k[c[n:], None] + m)
    fid = np.random.default_rng(seed).permutation(n) % nfold
    for f_ in range(nfold):
        idx = np.nonzero(fid == f_)[0]
        sf = s - np.bincount(c[idx] * C + Y[idx], minlength=Kc * C).reshape(Kc, C)
        kf = k - np.bincount(c[idx], minlength=Kc)
        out[idx] = (sf[c[idx]] + m * prior) / (kf[c[idx], None] + m)
    return out


_GPU_CAT = True  # S21b: categorical pipeline on the GPU (same values as the numpy reference; False = reference)
_FOLDS = {}
TE_MINLEV = 0  # S21b: target-encode only categoricals with > TE_MINLEV train levels (missing counts as a level); 0 = all.
# 2 drops TE for binary categoricals, whose code column already gives the same split (OOF TE only adds fold noise).


def _te_cols(x_np, cj, n):
    if TE_MINLEV <= 0 or len(cj) == 0:
        return cj
    nl = np.array([len(np.unique(x_np[:n, j])) for j in cj]) if len(cj) < 64 else _nlev_gpu(x_np, cj, n)
    return cj[nl > TE_MINLEV]


def _nlev_gpu(x_np, cj, n):
    gid, _, off, G = _gid(x_np, cj)
    pres = torch.bincount(gid[:n].flatten(), minlength=G) > 0
    kc = torch.diff(torch.cat([off, torch.tensor([G], device=DEV)]))
    colof = torch.repeat_interleave(torch.arange(len(cj), device=DEV), kc)
    return torch.zeros(len(cj), dtype=torch.long, device=DEV).index_add_(0, colof, pres.long()).cpu().numpy()


def _fold_ids(n, js, nfold=5):
    """[n, J] fold of every train row per categorical column j (same draws as te_cols: rng(j).permutation(n) % nfold)."""
    out = np.empty((n, len(js)), np.int64)
    for i, j in enumerate(js):
        key = (n, int(j), nfold)
        if key not in _FOLDS:
            if len(_FOLDS) > 20000:
                _FOLDS.clear()
            _FOLDS[key] = np.random.default_rng(int(j)).permutation(n) % nfold
        out[:, i] = _FOLDS[key]
    return out


def _gid(x_np, cj):
    """Codes of the categorical columns (missing -> own level max+1, as te_cols) offset per column into one global
    level id space. Returns (gid [N, J] long on DEV, codes [N, J] long on DEV with -1 = missing, offsets, levels G)."""
    c = torch.from_numpy(np.ascontiguousarray(x_np[:, cj])).to(DEV).long()  # astype(int64) of the float codes
    mx = c.max(0).values
    ct = torch.where(c < 0, mx[None] + 1, c)
    kc = ct.max(0).values + 1
    off = torch.cumsum(kc, 0) - kc
    return ct + off[None], c, off, int(kc.sum())


def te_gpu(x_np, cj, Y, C, n, m=10.0, nfold=5, binary=False):
    """te_cols_mc for all categorical columns cj at once on the GPU -> [N, J, C] float32 (binary=True: Y is 0/1 and
    the result is te_cols, [N, J]). Integer counts in float64, the same arithmetic as the numpy versions."""
    gid, _, _, G = _gid(x_np, cj)
    N, J = gid.shape
    if binary:
        Yt = torch.from_numpy(np.asarray(Y[:n]).astype(np.int64)).to(DEV); C = 2
    else:
        Yt = torch.from_numpy(np.asarray(Y[:n], np.int64)).to(DEV)
    prior = torch.bincount(Yt, minlength=C).double() / n
    gt = gid[:n]
    s = torch.bincount((gt * C + Yt[:, None]).flatten(), minlength=G * C).view(G, C).double()
    k = torch.bincount(gt.flatten(), minlength=G).double()
    out = torch.empty(N, J, C, dtype=torch.float32, device=DEV)
    gq = gid[n:]
    out[n:] = ((s[gq] + m * prior) / (k[gq][..., None] + m)).float()
    fid = torch.from_numpy(_fold_ids(n, cj, nfold)).to(DEV)
    fg = fid * G + gt
    sf = s.repeat(nfold, 1) - torch.bincount((fg * C + Yt[:, None]).flatten(), minlength=nfold * G * C).view(nfold * G, C).double()
    kf = k.repeat(nfold) - torch.bincount(fg.flatten(), minlength=nfold * G).double()
    out[:n] = ((sf[fg] + m * prior) / (kf[fg][..., None] + m)).float()
    return out[..., 1] if binary else out


def cat_rest_gpu(x_np, iscat, n, mode, dtype=torch.float32):
    """_cat_rest on the GPU -> list of [N, *] tensors (same blocks, column order and values)."""
    out = []
    cj = np.nonzero(iscat)[0]
    if mode not in ("tec", "tecoh", "tecohf") or len(cj) == 0:
        return out
    xc = torch.from_numpy(np.ascontiguousarray(x_np[:, cj])).to(DEV)
    out.append(torch.where(xc < 0, torch.nan, xc).to(dtype))
    if mode == "tec":
        return out
    c = torch.nan_to_num(xc, nan=-1).long() + 1  # missing = level 0 (freq) / -1 (one-hot); same partition
    kc = c.max(0).values + 1
    off = torch.cumsum(kc, 0) - kc
    G = int(kc.sum())
    g = c + off[None]
    cnt = torch.bincount(g[:n].flatten(), minlength=G)
    pres = cnt > 0
    nlev = torch.zeros(len(cj), dtype=torch.long, device=DEV).index_add_(
        0, torch.repeat_interleave(torch.arange(len(cj), device=DEV), kc), pres.long())
    if mode == "tecohf":
        hi = torch.nonzero(nlev > FREQ_MIN).flatten()
        if len(hi):
            out.append((cnt[g[:, hi]].double() / n).to(dtype))  # float64 then round: = numpy's float32 k / n (CUDA scalar div is x * (1/n))
    oh = torch.nonzero((nlev > 2) & (nlev <= OH_MAX)).flatten()
    if len(oh):
        colof = torch.repeat_interleave(torch.arange(len(cj), device=DEV), kc)
        lv = torch.nonzero(pres & torch.isin(colof, oh)).flatten()  # ascending global id = column order, then level order
        out.append((g[:, colof[lv]] == lv[None]).to(dtype))
    return out


def apply_cat_gpu(x_np, iscat, ytr, n, mode):
    """apply_cat on the GPU -> torch [N, D] on DEV (same values and column order)."""
    if mode == "code" or not iscat.any():
        return torch.from_numpy(apply_cat(x_np, iscat, ytr, n, mode)).to(DEV)
    cj = np.nonzero(iscat)[0]
    dt = torch.from_numpy(np.zeros(0, np.result_type(x_np.dtype, np.float32))).dtype
    ct = _te_cols(x_np, cj, n)
    te = te_gpu(x_np, ct, ytr, 2, n, binary=True).to(dt) if len(ct) else torch.zeros(x_np.shape[0], 0, dtype=dt, device=DEV)
    num = torch.from_numpy(np.ascontiguousarray(x_np[:, ~iscat])).to(DEV).to(dt)
    return torch.cat([num, te] + cat_rest_gpu(x_np, iscat, n, mode, dt), 1)


_OVR_CPU_STACK = False
PRE = None  # S32: optional hook on the encoded binary matrix (None = unchanged)


@torch.no_grad()
def ovr_X(x_np, iscat, Y, C, n, cat, share=False):
    """[C, N, D] encoded rows of the C one-vs-rest problems: shared numeric / categorical blocks, target encoding of
    Y == k from the first n rows (the train rows; Y[:n] is all that is read).
    share=True (memfix): when no column depends on the class (no categorical column, or cat == "code"), return the
    one block [1, N, D] instead of C identical copies."""
    if cat == "code" or not iscat.any():
        if share:
            return torch.from_numpy(np.ascontiguousarray(apply_cat(x_np, iscat, None, n, cat))).to(DEV)[None]
        xs = [apply_cat(x_np, iscat, None, n, cat)] * C
    elif _GPU_CAT:  # S21b: TE [N, J, C] and the other categorical blocks built on the GPU (same values)
        cj = np.nonzero(iscat)[0]
        dt = torch.from_numpy(np.zeros(0, np.result_type(x_np.dtype, np.float32))).dtype
        N = x_np.shape[0]
        ct = _te_cols(x_np, cj, n)
        TE = (te_gpu(x_np, ct, Y[:n], C, n).to(dt).permute(2, 0, 1) if len(ct)
              else torch.zeros(C, N, 0, dtype=dt, device=DEV))  # [C, N, J]
        sh = torch.from_numpy(np.ascontiguousarray(x_np[:, ~iscat])).to(DEV).to(dt)
        rest = cat_rest_gpu(x_np, iscat, n, cat, dt)
        X = torch.cat([sh[None].expand(C, N, -1), TE] + [r[None].expand(C, N, -1) for r in rest], 2)
        xs = None
    else:
        cj = np.nonzero(iscat)[0]
        te = np.stack([te_cols_mc(x_np[:, j], Y[:n], C, n, seed=j) for j in cj], 0)  # [ncat, N, C]
        rest = _cat_rest(x_np, iscat, n, cat)
        if _OVR_CPU_STACK:  # pre-S20c reference: C full copies on the CPU
            xs = [np.concatenate([x_np[:, ~iscat], te[:, :, k].T] + rest, 1) for k in range(C)]
        else:  # S20c: shared columns uploaded once, per-class TE block as one contiguous [C, N, ncat]; same values/dtype
            dt = np.result_type(x_np.dtype, te.dtype, *[r.dtype for r in rest])
            N = x_np.shape[0]
            sh = [torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(DEV)
                  for a in ([x_np[:, ~iscat]] + rest)]
            TE = torch.from_numpy(np.ascontiguousarray(te.transpose(2, 1, 0), dtype=dt)).to(DEV)
            X = torch.cat([sh[0][None].expand(C, N, -1), TE] + [r[None].expand(C, N, -1) for r in sh[1:]], 2)
            xs = None
    if xs is not None:
        X = torch.from_numpy(np.stack(xs)).to(DEV)  # [C, N, D]
    return X


@torch.no_grad()
def predict_ovr(x_np, iscat, Y, C, n, cfg, cat, models, cmax=None, cells=None):
    """S20b: one-vs-rest predict() for classes 0..C-1 in one batched tree fit (classes x bags as groups of
    S7.fit_bag). Returns {key: [Q, C] logits}, per class the same computation as predict(x_np, iscat, Y == k, ...)
    with bagb:1 (up to float-atomic GPU noise). Not supported: screen, bagrows.
    cmax: at most this many classes per fit_bag call (None = all, within the memory cap; 1 = per-class tree loop,
    target encoding and binning still batched). cells: work budget per fit_bag call, at most this many
    (split rows x columns) summed over its groups (S20c: 3e6 batches narrow tables fully and fits wide ones class by
    class). Speed only: predictions are the same up to GPU noise."""
    import dataclasses
    assert float(getattr(cfg, "screen", 0.0)) == 0 and float(getattr(cfg, "bagrows", 0.0)) == 0
    Y = np.asarray(Y, np.int64)
    K = max(1, int(getattr(cfg, "bag", 1)))
    X = ovr_X(x_np, iscat, Y, C, n, cat)
    xt = X[:, :n]
    ok = (~torch.isnan(xt).all(1)).any(0)
    xt0 = torch.nan_to_num(xt, nan=1e30)
    ok &= (xt0 != xt0[:, :1]).any(1).any(0)
    X = X[:, :, ok]
    zs, bins = [], []
    for k in range(C):
        _, z, b = S7.quantile_feats(X[k, :n], X[k], cfg.B, cfg.nan_bin)
        zs.append(z); bins.append(b)
    bins = torch.stack(bins)  # [C, N, D]
    hb = bins if cfg.B == 32 else (bins * 32 // cfg.B).clamp(0, 31)
    Yt = torch.from_numpy(Y[:n]).to(DEV)
    yk = torch.stack([(Yt == k).float() for k in range(C)])  # [C, n]
    groups = [(k, b) for k in range(C) for b in range(K)]
    nfb = max(1, int(np.ceil(X.shape[2] * cfg.colfrac - 1e-9))) if cfg.colfrac < 1 else X.shape[2]
    per = cfg.K * min(n, cfg.split_rows or n) * nfb
    step = max(1, int(2 ** 28 // per))
    if cmax is not None:
        step = min(step, max(1, int(cmax)) * K)
    if cells is not None:
        step = min(step, max(1, int(cells // (min(n, cfg.split_rows or n) * X.shape[2]))))
    acc = {}
    for s0 in range(0, len(groups), step):
        gs = groups[s0:s0 + step]
        kk = torch.tensor([k for k, _ in gs], device=DEV)
        res = S7.fit_bag(bins, yk[kk], n, cfg, [b for _, b in gs], bidx=kk)
        for (k, b), (f, floo, lv, tb, im) in zip(gs, res):
            bb = dict(z=zs[k], bins=hb[k], f=f, oof=floo, leaves=lv, t_best=tb, imp=im)
            o1, _ = _one(None, (Yt == k).long(), n, cfg, models, seed=b, bb=bb)
            for key, v in o1.items():
                if key not in acc:
                    acc[key] = torch.zeros(len(v), C, device=v.device, dtype=v.dtype)
                acc[key][:, k] += v / K
    return acc


def corr_top(z, y, n, k):
    zt = z[:n] - z[:n].mean(0)
    yc = y - y.mean()
    c = (zt * yc[:, None]).sum(0) / (zt.norm(dim=0) * yc.norm() + 1e-9)
    return torch.topk(c.abs(), k).indices.sort().values


@torch.no_grad()
def predict(x_np, iscat, ytr, n, cfg, cat, models, yval=None):
    """yval [nv]: 0/1 labels of the first nv query rows (a validation fold). With cfg.es the trees then stop on those
    rows' loss (see s7_backbone._es_loss); they are scored like any other query. info['t_best'] is the round used."""
    if yval is not None:
        yval = (yval if torch.is_tensor(yval) else torch.from_numpy(np.asarray(yval))).to(DEV, torch.float32)
    if _GPU_CAT:  # S21b
        x = apply_cat_gpu(x_np, iscat, ytr.astype(np.float64), n, cat)
    else:
        x = torch.from_numpy(apply_cat(x_np, iscat, ytr.astype(np.float64), n, cat)).to(DEV)
    xt = x[:n]
    ok = ~torch.isnan(xt).all(0)
    xt0 = torch.nan_to_num(xt, nan=1e30)
    ok &= (xt0 != xt0[:1]).any(0)
    x = x[:, ok]
    y = torch.from_numpy(ytr).to(DEV)
    if PRE is not None:  # S32 experiments: PRE(x, y, n) -> x with extra columns (may also set S7.INIT)
        x = PRE(x, y, n)
    scr = float(getattr(cfg, "screen", 0.0))
    if scr > 0 and x.shape[1] > 4:  # S10: pilot fit (16 rounds, no ES) -> drop columns with split-gain share < scr/C
        import dataclasses
        pc = dataclasses.replace(cfg, T=min(16, cfg.T), es=False)
        imp = S7.backbone7(x, y, n, pc)["imp"]
        keep = imp >= scr * imp.sum() / imp.numel()
        if int(keep.sum()) < 4:
            keep = torch.zeros_like(keep); keep[torch.topk(imp, 4).indices] = True
        x = x[:, keep]
    # S10 bagging: bag:K backbones with seeds 0..K-1 (column sampling differs per seed); bagrows:r additionally makes
    # every split search use a random r-fraction of the train rows (stochastic GB). Logits (P0 and heads) are averaged.
    import dataclasses
    K = max(1, int(getattr(cfg, "bag", 1)))
    br = float(getattr(cfg, "bagrows", 0.0))
    acc, info = {}, None
    # S11 bagb:1 -> all K backbones in one batched fit (same per-bag result as the loop, see s7_backbone.fit_bag),
    # guarded by the histogram size (K*cfg.K*rows*cols elements).
    nfb = max(1, int(np.ceil(x.shape[1] * cfg.colfrac - 1e-9))) if cfg.colfrac < 1 else x.shape[1]
    nsb = min(n, cfg.split_rows or n)
    if K > 1 and br <= 0 and int(getattr(cfg, "bagb", 0)) and K * cfg.K * nsb * nfb <= 2 ** 28:
        bbs = S7.backbone7_bag(x, y, n, cfg, list(range(K)), yval=yval)
        for b in range(K):
            o1, info = _one(x, y, n, cfg, models, seed=b, bb=bbs[b])
            for k, v in o1.items():
                acc[k] = acc.get(k, 0) + v / K
        return acc, info
    for b in range(K):
        cb = cfg
        if br > 0:
            sr = max(256, int(br * n))
            if cfg.split_rows is None or sr < cfg.split_rows:
                cb = dataclasses.replace(cfg, split_rows=sr)
        o1, info = _one(x, y, n, cb, models, seed=b, yval=yval)
        for k, v in o1.items():
            acc[k] = acc.get(k, 0) + v / K
    return acc, info


def _one(x, y, n, cfg, models, seed=0, bb=None, yval=None):
    if bb is None:
        bb = S7.backbone7(x, y, n, cfg, seed=seed, yval=yval)
    f, o, L, z, bins = bb["f"], bb["oof"], bb["leaves"].long(), bb["z"], bb["bins"]
    out = {"P0": f[n:]}
    C = z.shape[1]
    if models:
        hs = int(getattr(cfg, "hsel", 0))  # S10: 0 = |corr| top-64; 1 = backbone split-gain top-64; 2 = 1 + drop low-gain cols
        if hs == 0:
            cs = corr_top(z, y.float(), n, CMAX) if C > CMAX else slice(None)
        else:
            imp = bb["imp"]
            order = torch.argsort(imp, descending=True)
            keep = C
            if hs == 2:
                keep = max(min(C, 4), int((imp >= 0.25 * imp.sum() / C).sum()))
            cs = order[: min(keep, CMAX)].sort().values
        zh, bh = z[:, cs], bins[:, cs]
        N = z.shape[0]
        for k, m in models.items():
            parts = []
            for s in range(n, N, QCH):
                e = min(N, s + QCH)
                sel = torch.cat([torch.arange(n, device=DEV), torch.arange(s, e, device=DEV)])
                parts.append(m(dict(z=zh[sel], bins=bh[sel], y=y.float(), n=n, f=f[sel], oof=o, leaves=L[sel]), seed=seed))
            out[k] = torch.cat(parts)
    return out, dict(C=int(C), t_best=int(bb["t_best"]), Ch=int(zh.shape[1]) if models else int(C))


def metrics(logit, yq):
    from sklearn.metrics import roc_auc_score
    p = torch.sigmoid(logit.float().clamp(-30, 30)).cpu().numpy().astype(np.float64)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(-(yq * np.log(pc) + (1 - yq) * np.log(1 - pc)).mean())
    return dict(auc=float(roc_auc_score(yq, p)), ll=ll, acc=float(((p > 0.5) == (yq > 0.5)).mean()))


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ta", type=Path, default=None)
    ap.add_argument("--folds", default="0")
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--ck", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfgs = [parse_cfg(s) for s in a.cfg]
    models = {}
    if a.ck:
        from s5_eval import load
        models = {k: load(p) for k, p in (c.split("=", 1) for c in a.ck.split(","))}
    fo = open(a.out, "a")

    def emit(**rec):
        s = json.dumps(rec)
        fo.write(s + "\n")
        fo.flush()
        print(s, flush=True)

    emit(event="start", cfgs=a.cfg, ck=a.ck, folds=a.folds, gpu=torch.cuda.get_device_name())
    g = np.random.default_rng(0)
    wx = g.normal(size=(5000, 12)).astype(np.float32)
    wy = (wx[:, 0] > 0).astype(np.int64)
    for _, cfg, cat in cfgs:
        for _ in range(2):
            predict(wx, np.zeros(12, bool), wy[:4000], 4000, cfg, cat, models)

    def run_case(x, iscat, ytr, yq, n, base, ev):
        for name, cfg, cat in cfgs:
            try:
                (p0, info), ms = timed(lambda: predict(x, iscat, ytr, n, cfg, cat, {}))
                res = {"P0": (p0["P0"], ms)}
                for k, m in models.items():
                    (pk, _), msk = timed(lambda: predict(x, iscat, ytr, n, cfg, cat, {k: m}))
                    res[k] = (pk[k], msk)
                for k, (lg, t) in res.items():
                    emit(event=ev, model=f"{a.tag}{name}:{k}", cfg=name, **base, **info, **metrics(lg, yq),
                         time_ms=round(t, 1))
            except Exception as exc:
                emit(event="failed", cfg=name, **base, error=repr(exc)[:300], tb=traceback.format_exc(limit=5)[-1000:])
                torch.cuda.empty_cache()

    if a.val:
        import s2_data as D
        D.add_paths()
        for t in D.load_val("real"):
            nc = int(t["ncol"][0])
            x = t["x"][0, :, :nc].numpy().astype(np.float32)
            iscat = t["cat"][0, :nc].numpy().astype(bool)
            for j in np.nonzero(iscat)[0]:  # val stores categoricals as standardized floats -> integer codes
                col = x[:, j]
                ok = ~np.isnan(col)
                codes = np.full(len(col), np.nan, np.float32)
                codes[ok] = np.unique(col[ok], return_inverse=True)[1]
                x[:, j] = codes
            y = t["y"][0].numpy().astype(np.int64)
            n = t["n"]
            run_case(x, iscat, y[:n], y[n:].astype(np.float64), n, dict(name=t["name"], n=n), "val")

    if a.ta:
        meta = json.loads(a.ta.read_text())
        root = a.ta.parent
        ds = sorted([d for d in meta["datasets"] if d["classes"] == 2], key=lambda d: d["rows"])
        if a.only:
            ds = [d for d in ds if d["name"] in a.only.split(",")]
        for fold in [int(f) for f in a.folds.split(",")]:
            for d in ds:
                frame = pd.read_parquet(root / d["parquet"])
                labels = np.load(root / d["labels"], allow_pickle=True)
                y = np.searchsorted(np.unique(labels), labels).astype(np.int64)
                sp = json.loads((root / d["splits"]).read_text())[str(fold)]
                tr, te = np.asarray(sp["train"]), np.asarray(sp["test"])
                te = te[np.random.default_rng(1000 + fold).permutation(len(te))]
                x, iscat = encode_frame(frame.iloc[np.concatenate([tr, te])].reset_index(drop=True))
                n = len(tr)
                base = dict(dataset=d["name"], fold=fold, qperm=True, n=n, q=len(te), d=frame.shape[1], classes=2,
                            ptype="binary")
                run_case(x, iscat, y[tr], y[te].astype(np.float64), n, base, "case")
    emit(event="done")
    fo.close()
    os._exit(0)


if __name__ == "__main__":
    main()
