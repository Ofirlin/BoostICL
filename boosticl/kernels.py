"""S88k: hand-written CUDA kernels for one boosting round (symmetric and asymmetric depth-6 trees).

Compiled once per process with the NVRTC that ships with PyTorch. `get()` returns None when that is not possible, and
the callers then use the plain PyTorch round. Split histograms are int32 and leaf sums int64, so nothing depends on the
order in which rows are added."""
from __future__ import annotations

import os
import torch

SRC = r"""
#define NLEAF 64
#define INFINITY __int_as_float(0x7f800000)
#define DEPTH 6
typedef unsigned char u8;
typedef long long i64;

// residual / hessian of the fit rows; with no row sampling also their fixed-point copy
extern "C" __global__ void k_grad(const float* f, const float* y, float2* rhn, int2* rq, int n, int quant, double SH_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float SH = (float)SH_;
    float p = 1.0f / (1.0f + expf(-f[i]));
    float r = y[i] - p, h = p - p * p;  // same rounding as torch.addcmul
    rhn[i] = make_float2(r, h);
    if (quant) rq[i] = make_int2((int)rintf(r * SH), (int)rintf(h * SH));
}

// sampled rows: weighted fixed-point residual / hessian
extern "C" __global__ void k_gather(const float2* rhn, const i64* sidx, const float* w, int2* rq, int ns, double SH_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ns) return;
    float SH = (float)SH_;
    float2 v = rhn[sidx[i]];
    rq[i] = make_int2((int)rintf(v.x * w[i] * SH), (int)rintf(v.y * w[i] * SH));
}

// One block = one (tree, candidate column): histogram of all nodes of the level in shared memory, then its best split.
// sym: gain summed over nodes -> one (gain, bin) ; asym: one (gain, bin) per node.
extern "C" __global__ void k_split(const u8* bsT, const i64* feats, const i64* tpos, const u8* node, const int2* rq,
                                   float* og, u8* ob, float* opar, int K, int nf, int ns, int L, int B, int sym,
                                   int lamq, double minH_) {
    extern __shared__ int H[];                    // [L][B][2]
    float* S = (float*)(H + 2 * L * B);           // [2][L][B] left / right gain per node and bin
    const int kj = blockIdx.x, k = kj / nf, j = kj % nf, t = threadIdx.x, nt = blockDim.x;
    const int ncell = 2 * L * B;
    for (int c = t; c < ncell; c += nt) H[c] = 0;
    __syncthreads();
    const u8* b = bsT + (size_t)feats[(tpos[0] * K + k) * nf + j] * ns;
    const u8* g = node + (size_t)k * ns;
    for (int r = t; r < ns; r += nt) {
        int c = 2 * (g[r] * B + b[r]);
        int2 v = rq[r];
        atomicAdd(&H[c], v.x);
        atomicAdd(&H[c + 1], v.y);
    }
    __syncthreads();
    const float lam = (float)lamq, minH = (float)minH_;
    for (int l = t; l < L; l += nt) {
        int* h = H + 2 * l * B;
        int sg = 0, sh = lamq;
        for (int c = 0; c < B; c++) { sg += h[2 * c]; sh += h[2 * c + 1]; h[2 * c] = sg; h[2 * c + 1] = sh; }
        const float Gt = (float)sg, Hx = (float)(sh + lamq);
        float par = 0.f;
        if (!sym) { float Ht = fmaxf(Hx - lam, 0.f); par = Gt * Gt / fmaxf(Ht, 1.f); }
        float bg = -INFINITY; int bb = 0;
        for (int c = 0; c < B - 1; c++) {
            float Gl = (float)h[2 * c], Hl = (float)h[2 * c + 1], Gr = Gt - Gl, Hr = Hx - Hl, s;
            if (sym) { S[l * B + c] = Gl * Gl / Hl; S[(L + l) * B + c] = Gr * Gr / Hr; }
            else {
                s = Gl * Gl / fmaxf(Hl, 1.f) + Gr * Gr / fmaxf(Hr, 1.f) - par;
                if (!(Hl - lam >= minH && Hr - lam >= minH)) s = -1e9f;
                if (s > bg) { bg = s; bb = c; }
            }
        }
        if (sym) { S[l * B + B - 1] = Gt * Gt / (Hx - lam); S[(L + l) * B + B - 1] = 0.f; }
        else { og[(k * L + l) * nf + j] = bg; ob[(k * L + l) * nf + j] = (u8)bb; }
    }
    if (!sym) return;
    __syncthreads();
    if (t < B) {                                  // sum over nodes; same term order as torch.sum, so same rounding
        const int m = 2 * L, w = (m == 64 && nf * (B - 1) % 4 == 0 && K * nf * (B - 1) >= 128) ? 4 : 1;
        float T[4];
        for (int u = 0; u < w; u++) {
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int l = u, i = 0; l < m; l += w, i++) a[i & 3] += S[l * B + t];
            T[u] = ((a[0] + a[1]) + a[2]) + a[3];
        }
        ((float*)H)[t] = w == 4 ? (T[0] + T[2]) + (T[1] + T[3]) : T[0];
    }
    __syncthreads();
    if (t == 0) {
        float* s = (float*)H; float bg = -INFINITY; int bb = 0;
        for (int c = 0; c < B - 1; c++) if (s[c] > bg) { bg = s[c]; bb = c; }
        og[kj] = bg; ob[kj] = (u8)bb;
        if (j == 0) opar[k] = s[B - 1];
    }
}

// best column of every tree (sym, one block per tree) or node (asym, one block per tree and node); ties -> first column
extern "C" __global__ void k_pick(const float* og, const u8* ob, const float* opar, const i64* feats, const i64* tpos,
                                  int* wcol, int* wthr, i64* rcol, u8* rthr, float* imp, int K, int nf, int L, int B,
                                  int sym, int lv, double gamma_, double SH_) {
    __shared__ float sg[128]; __shared__ int sj[128];
    const int q = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const float* g = og + (size_t)q * nf;
    float bg = -INFINITY; int bj = nf;
    for (int j = t; j < nf; j += nt) if (g[j] > bg) { bg = g[j]; bj = j; }
    sg[t] = bg; sj[t] = bj;
    __syncthreads();
    if (t) return;
    for (int i = 1; i < nt; i++) if (sg[i] > bg || (sg[i] == bg && sj[i] < bj)) { bg = sg[i]; bj = sj[i]; }
    if (bj >= nf) bj = 0;
    const int k = sym ? q : q / L, l = sym ? 0 : q % L;
    const i64* fe = feats + (tpos[0] * K + k) * nf;
    const int b = ob[(size_t)q * nf + bj];
    if (sym) {
        wcol[k * 63 + lv] = (int)fe[bj]; wthr[k * 63 + lv] = b;
        if (rcol) rcol[(tpos[0] * K + k) * DEPTH + lv] = (i64)bj * (B - 1) + b;
        if (imp) atomicAdd(&imp[fe[bj]], fmaxf(bg - opar[k], 0.f) / (float)SH_);
    } else {
        const bool on = bg > (float)gamma_;
        const int s = (1 << lv) - 1 + l, c = (int)fe[on ? bj : 0], th = on ? b : B;
        wcol[k * 63 + s] = c; wthr[k * 63 + s] = th;
        const size_t o = (tpos[0] * K + k) * 63 + s;
        rcol[o] = c; rthr[o] = (u8)th;
    }
}

// node of every split-search row after this level
extern "C" __global__ void k_route(const u8* bsT, u8* node, const int* wcol, const int* wthr, int K, int ns, int lv,
                                   int sym) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= K * ns) return;
    int k = q / ns, r = q % ns, g = lv ? node[q] : 0;
    int s = k * 63 + (sym ? lv : (1 << lv) - 1 + g);
    node[q] = (u8)(2 * g + (bsT[(size_t)wcol[s] * ns + r] > wthr[s]));
}

// leaf of all N rows in the K trees of the round + exact leaf sums over the n fit rows
extern "C" __global__ void k_leaf(const u8* bT, const int* wcol, const int* wthr, const float2* rhn, u8* leaf, i64* GH,
                                  int K, int N, int n, int sym, double SL_) {
    extern __shared__ i64 A[];
    const int t = threadIdx.x, nt = blockDim.x, nc = K * NLEAF * 2;
    const float SL = (float)SL_;
    for (int c = t; c < nc; c += nt) A[c] = 0;
    __syncthreads();
    for (int i = blockIdx.x * nt + t; i < N; i += gridDim.x * nt) {
        i64 r = 0, h = 0;
        if (i < n) { r = (i64)rintf(rhn[i].x * SL); h = (i64)rintf(rhn[i].y * SL); }
        for (int k = 0; k < K; k++) {
            int g = 0;
            for (int lv = 0; lv < DEPTH; lv++) {
                int s = k * 63 + (sym ? lv : (1 << lv) - 1 + g);
                g = 2 * g + (bT[(size_t)wcol[s] * N + i] > wthr[s]);
            }
            leaf[(size_t)k * N + i] = (u8)g;
            if (i < n) {
                atomicAdd((unsigned long long*)&A[2 * (k * NLEAF + g)], (unsigned long long)r);
                atomicAdd((unsigned long long*)&A[2 * (k * NLEAF + g) + 1], (unsigned long long)h);
            }
        }
    }
    __syncthreads();
    for (int c = t; c < nc; c += nt) if (A[c]) atomicAdd((unsigned long long*)&GH[c], (unsigned long long)A[c]);
}

// leaf values
extern "C" __global__ void k_val(const i64* GH, const i64* tpos, float* v, float* vall, int m) {
    int c = threadIdx.x;
    if (c >= m) return;
    v[c] = (float)GH[2 * c] / (float)GH[2 * c + 1];
    if (vall) vall[tpos[0] * m + c] = v[c];
}

// scores of all rows, leave-one-out scores of the fit rows, leaves into their storage rows
extern "C" __global__ void k_update(const u8* leaf, const i64* GH, const float* v, const float2* rhn, float* f,
                                    float* floo, u8* store, const i64* slot, const i64* tpos, int K, int N, int n,
                                    double SL_, double lr_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float SL = (float)SL_, lr = (float)lr_;
    i64 r = 0, h = 0; float s = 0.f, sl = 0.f;
    if (i < n) { r = (i64)rintf(rhn[i].x * SL); h = (i64)rintf(rhn[i].y * SL); }
    for (int k = 0; k < K; k++) {
        int g = leaf[(size_t)k * N + i], c = k * NLEAF + g;
        store[(size_t)slot[tpos[0] * K + k] * N + i] = (u8)g;
        s += v[c];
        if (i < n) sl += (float)(GH[2 * c] - r) / (float)(GH[2 * c + 1] - h);
    }
    f[i] = fmaf(lr, s, f[i]);
    if (i < n) floo[i] = fmaf(lr, sl, floo[i]);
}

// early stopping: keep the scores of the best checked round
extern "C" __global__ void k_best(const bool* better, const float* a, float* b, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (better[0] && i < m) b[i] = a[i];
}

// minimum-variance row sampling (s7_backbone._mvs_pick), same arithmetic, fused. c[j+1] = c[j] * ns / sum[j]
extern "C" __global__ void k_mvs_s(const float2* rhn, float* s, int n, double lam_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = rhn[i];
    s[i] = sqrtf(v.x * v.x + (float)lam_ * (v.y * v.y));
}
extern "C" __global__ void k_mvs_c(const float* s, float* c, const float* sum, float* pi, int n, int ns, int j, double lo_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float cc = j ? c[j - 1] * (float)ns / sum[j - 1] : c[0];
    if (i == 0 && j) c[j] = cc;
    if (i < n) pi[i] = fminf(fmaxf(cc * s[i], (float)lo_), 1.0f);
}
extern "C" __global__ void k_mvs_key(const float* pi, const i64* ar, const i64* tpos, float* key, int n,
                                     int salt_lo, int salt_hi) {  // PyTorch passes integers as 32-bit
    typedef unsigned long long u64;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 M1 = (u64)-7046029254386353131LL, M2 = (u64)-4658895280553007687LL, M3 = (u64)-7723592293110705685LL;
    u64 z = (u64)ar[i] * M1 + (u64)tpos[0] * M2 + (((u64)(unsigned)salt_hi << 32) | (u64)(unsigned)salt_lo);
    z = (z ^ (z >> 30)) * M2;
    z = (z ^ (z >> 27)) * M3;
    z = z ^ (z >> 31);
    float u = ((float)(i64)(z >> 40) + 0.5f) / 16777216.0f;
    key[i] = u / (1.0f - u) * fmaxf(1.0f - pi[i], 1e-6f) / pi[i];
}
extern "C" __global__ void k_mvs_flag(const i64* top, int* flag, int ns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ns) flag[top[i]] = 1;
}
extern "C" __global__ void k_mvs_out(const int* flag, const int* pos, const float* pi, i64* sidx, float* w, int n,
                                     double q_, double wmax_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !flag[i]) return;
    sidx[pos[i] - 1] = i;
    w[pos[i] - 1] = fminf((1.0f / pi[i]) * (float)q_, (float)wmax_);
}
"""
NAMES = ["k_grad", "k_gather", "k_split", "k_pick", "k_route", "k_leaf", "k_val", "k_update", "k_best",
         "k_mvs_s", "k_mvs_c", "k_mvs_key", "k_mvs_flag", "k_mvs_out"]
_CACHE: dict = {}


def get():
    """Compiled kernels of the current device, or None (switched off, no NVRTC, not CUDA)."""
    d = torch.cuda.current_device()
    if d not in _CACHE:
        try:
            if os.environ.get("BOOSTICL_KERNELS", "1") == "0":
                raise RuntimeError("off")
            from torch.cuda import _utils as U
            cap = "".join(map(str, torch.cuda.get_device_capability(d)))
            cubin, _ = U._nvrtc_compile(SRC, NAMES[0], cap, None, ["--fmad=false"])
            _CACHE[d] = U._cuda_load_module(cubin, NAMES)
        except Exception:
            _CACHE[d] = None
    return _CACHE[d]



def _split64(v):
    """(low, high) halves of a 64-bit integer as signed 32-bit values."""
    v &= (1 << 64) - 1
    return tuple(h - (1 << 32) if h >= 1 << 31 else h for h in (v & 0xFFFFFFFF, v >> 32))


_STREAMS: dict = {}


def capture_stream():
    """One graph-capture stream per device. torch.cuda.graph keeps a single one for the process, on the first device
    used, so a fit on a second GPU would fail."""
    d = torch.cuda.current_device()
    if d not in _STREAMS:
        _STREAMS[d] = torch.cuda.Stream(d)
    return _STREAMS[d]


class Round:
    """Work buffers of one fit + the launches that make one boosting round. Launches go to the current stream, so a
    CUDA graph capture records them like any PyTorch call."""

    def __init__(self, binsT, n, ns, feats, K, B, lam, SH, SL, sym, lr, min_h=0.0, gamma=0.0):
        self.k = get()
        dev = binsT.device
        self.bT = binsT.to(torch.uint8).contiguous()  # [D,N]
        self.N, self.n, self.ns, self.K, self.B, self.sym = binsT.shape[1], n, ns, K, B, int(sym)
        self.nf, self.feats = feats.shape[2], feats.contiguous()
        self.SH, self.SL, self.lr = float(SH), float(SL), float(lr)
        self.lamq, self.lamL = round(lam * SH), round(lam * SL)
        self.min_h, self.gamma = float(min_h * SH), float(gamma * SH)
        Lm = 1 if sym else 32
        z = lambda *s, dt: torch.zeros(*s, dtype=dt, device=dev)
        self.rhn, self.rq = z(n, 2, dt=torch.float32), z(ns, 2, dt=torch.int32)
        self.node, self.leaf = z(K, ns, dt=torch.uint8), z(K, self.N, dt=torch.uint8)
        self.og, self.ob = z(K * Lm * self.nf, dt=torch.float32), z(K * Lm * self.nf, dt=torch.uint8)
        self.par, self.v = z(K, dt=torch.float32), z(K * 64, dt=torch.float32)
        self.wcol, self.wthr = z(K, 63, dt=torch.int32), z(K, 63, dt=torch.int32)
        self.GH0 = z(K * 64, 2, dt=torch.int64)
        self.GH0[:, 1] = self.lamL
        self.GH = self.GH0.clone()
        self.bsT = self.bT if ns == self.N else self.bT[:, :ns].contiguous()  # rows of split search (all fit rows)
        self.null = z(0, dt=torch.float32)  # data pointer 0

    def _run(self, name, items, args, bs=256, shm=0, grid=None):
        self.k[name](grid=(grid or max(1, -(-items // bs)), 1, 1), block=(bs, 1, 1), args=[self.null if a is None else a for a in args],
                     shared_mem=shm)

    def grad(self, f, y, quant):
        self._run("k_grad", self.n, [f, y, self.rhn, self.rq, self.n, int(quant), self.SH])

    def sample(self, sidx, w):
        self.bsT.copy_(self.bT.index_select(1, sidx))
        self._run("k_gather", self.ns, [self.rhn, sidx, w, self.rq, self.ns, self.SH])

    def pick(self, tpos, ar, salt, lam, floor, wmax):
        """Same rows and weights as s7_backbone._mvs_pick; rows leave in table order by counting instead of a sort."""
        n, ns = self.n, self.ns
        q = ns / n
        if not hasattr(self, "s"):
            z = lambda m, dt: torch.zeros(m, dtype=dt, device=self.bT.device)
            self.s, self.pi, self.key = z(n, torch.float32), z(n, torch.float32), z(n, torch.float32)
            self.c, self.sum = z(9, torch.float32), z(8, torch.float32)
            self.flag, self.si, self.w = z(n, torch.int32), z(ns, torch.int64), z(ns, torch.float32)
        self._run("k_mvs_s", n, [self.rhn, self.s, n, float(lam)])
        self.c[0] = ns / self.s.sum().clamp_min(1e-12)
        for j in range(9):
            self._run("k_mvs_c", n, [self.s, self.c, self.sum, self.pi, n, ns, j, q * floor])
            if j < 8:
                self.sum[j] = self.pi.sum()
        self._run("k_mvs_key", n, [self.pi, ar, tpos, self.key, n, *_split64(int(salt))])
        top = torch.topk(self.key, ns, largest=False, sorted=False).indices
        self.flag.zero_()
        self._run("k_mvs_flag", ns, [top, self.flag, ns])
        pos = torch.cumsum(self.flag, 0, dtype=torch.int32)
        self._run("k_mvs_out", n, [self.flag, pos, self.pi, self.si, self.w, n, q, float(wmax)])
        return self.si, self.w

    def trees(self, tpos, rcol, rthr, imp):
        K, nf, ns, B, sym = self.K, self.nf, self.ns, self.B, self.sym
        for lv in range(6):
            L = 1 << lv
            if lv == 0:
                self.node.zero_()
            self._run("k_split", 0, [self.bsT, self.feats, tpos, self.node, self.rq, self.og, self.ob, self.par, K, nf,
                                     ns, L, B, sym, self.lamq, self.min_h], bs=256, shm=16 * L * B,
                      grid=K * nf)
            self._run("k_pick", 0, [self.og, self.ob, self.par, self.feats, tpos, self.wcol, self.wthr, rcol, rthr, imp,
                                    K, nf, L, B, sym, lv, self.gamma, self.SH], bs=32, grid=K if sym else K * L)
            if lv < 5:
                self._run("k_route", K * ns, [self.bsT, self.node, self.wcol, self.wthr, K, ns, lv, sym])

    def leaves(self, tpos, f, floo, store, slot, vall):
        K, N, n = self.K, self.N, self.n
        self.GH.copy_(self.GH0)
        self._run("k_leaf", 0, [self.bT, self.wcol, self.wthr, self.rhn, self.leaf, self.GH, K, N, n, self.sym, self.SL],
                  shm=K * 64 * 16, grid=min(512, max(1, -(-N // 256))))
        self._run("k_val", 0, [self.GH, tpos, self.v, vall, K * 64], bs=K * 64, grid=1)
        self._run("k_update", N, [self.leaf, self.GH, self.v, self.rhn, f, floo, store, slot, tpos, K, N, n, self.SL,
                                  self.lr])

    def keep_best(self, better, f, f_best, floo, floo_best):
        self._run("k_best", f.numel(), [better, f, f_best, f.numel()])
        self._run("k_best", floo.numel(), [better, floo, floo_best, floo.numel()])
