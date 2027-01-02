"""One query attending to its own K context rows, computed without projecting the K rows (same result up to rounding).

Usual order: K context tokens -> LayerNorm -> keys and values (K * 2 * d * d multiply-adds) -> attention with one query.
Here the query is moved through the key matrix instead (score = x . (W_k^T q)) and the value matrix is applied once, to the
attention-weighted mean token. The weight and bias of each layer's LayerNorm are folded into the key / value matrices, so
all layers share one plain normalisation of the tokens (they do not change between layers).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _once(mod, name, make):
    """Derived weights of a frozen module, computed once per device (kept outside its parameters and buffers)."""
    store = mod.__dict__.setdefault("_derived", {})
    dev = next(mod.parameters()).device
    key = (name, str(dev))
    if key not in store:
        store[key] = make()
    return store[key]


def _fold(ln, kv, heads, per_head):
    W = kv.weight.float() * ln.weight.float()[None, :]
    b = kv.weight.float() @ ln.bias.float() + kv.bias.float()
    d = W.shape[1]
    dh = d // heads
    if per_head:  # output laid out [heads, (k, v), dh]
        W, b = W.view(heads, 2, dh, d).transpose(0, 1), b.view(heads, 2, dh).transpose(0, 1)
    else:  # [(k, v), heads, dh]
        W, b = W.view(2, heads, dh, d), b.view(2, heads, dh)
    return W[0].contiguous(), W[1].transpose(1, 2).contiguous(), b[1][:, None, :].contiguous()


def fold(owner, ln, kv, heads, per_head):
    return _once(owner, "fold", lambda: _fold(ln, kv, heads, per_head))


def plain_norm(x, eps=1e-5):
    return F.layer_norm(x.float(), (x.shape[-1],), None, None, eps)


def attend(q, x0, w, bias=None):
    """q [R, h, dh], x0 [R, K, d] normalised tokens, w from fold(), bias [R, K, h] -> [R, h * dh]. The bias of the keys adds
    the same number to all K scores of a head, so it drops out."""
    Wk, Wv, bv = w
    R, h, dh = q.shape
    t = x0.dtype
    qk = torch.bmm(q.to(t).transpose(0, 1), Wk.to(t))  # [h, R, d]
    s = torch.bmm(x0, qk.permute(1, 2, 0)).float() * dh ** -0.5  # [R, K, h]
    if bias is not None:
        s = s + bias
    c = torch.bmm(s.softmax(1).to(t).transpose(1, 2), x0)  # [R, h, d]
    return (torch.bmm(c.transpose(0, 1), Wv.to(t)) + bv.to(t)).transpose(0, 1).reshape(R, h * dh)


def _plain(x):
    return torch.autocast(x.device.type, enabled=False)


def first_layer_rows(m, hp, mlp=None):
    """Part of the first layer of mlp (default m.ctx_in) that only depends on the training row: hp [n, d] -> [n, width]."""
    lin = (mlp if mlp is not None else m.ctx_in)[0]
    d = hp.shape[1]
    Ws = _once(lin, "sum", lambda: lin.weight.float()[:, :d] + lin.weight.float()[:, d:2 * d])
    with _plain(hp):
        return F.linear(hp.float(), Ws, lin.bias.float())


def pair_tokens(mlp, rows, q, aux):
    """mlp(cat[r, r - q, aux]) with rows = first_layer_rows(r) already gathered: [Q, K, width] -> [Q, K, d]."""
    lin = mlp[0]
    d = q.shape[1]
    with _plain(q):
        x = rows - F.linear(q.float(), lin.weight[:, d:2 * d])[:, None, :] + F.linear(aux.float(), lin.weight[:, 2 * d:])
    return mlp[2](mlp[1](x))


def local_block(b, q, kv):
    """PreNormCrossAttn b for one query per row: q [Q, d], kv [Q, K, d] -> [Q, d]."""
    with _plain(q):
        a = attend(b.q(b.lnq(q.float())).view(len(q), b.h, -1), plain_norm(kv), fold(b, b.lnk, b.kv, b.h, False))
    q = q + b.o(a)
    return q + b.ff(b.lnf(q))


def local_blocks(m, heads, q, kv):
    """The pre-norm cross-attention blocks m.xattn for one query per row: q [Q, d], kv [Q, K, d] -> [Q, d]."""
    x0 = plain_norm(kv)
    for blk in m.xattn:
        a = attend(blk["q"](blk["lnq"](q)).view(len(q), heads, -1), x0, fold(blk, blk["lnk"], blk["kv"], heads, False))
        q = q + blk["o"](a)
        q = q + blk["ff"](blk["lnf"](q))
    return q
