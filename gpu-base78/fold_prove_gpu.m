// fold_prove_gpu (s78 special form, v1.0): the fold_prove test for N = k*78^n + 1 with the one big power on the Apple
// Silicon GPU (Metal), using the form of N instead of a general Montgomery reduction.
// Pocklington with F = 78^n (needs 78^n > k): x = a^((N-1)/78) mod N; composite if x^78 != 1, else gcd(x^(78/p) - 1, N) = 1
// for p = 2, 3, 13; next a if a gcd fails. Same test, a sequence, tail and output lines as v1.1.
//
// The form: digits in base beta = 78^4 (balanced), R = beta^J = 78^(4J), J = floor(n/4), K = k*78^(n - 4J), so N = K*R + 1.
// Per step (one squaring):
//   P = x^2 as a plain (linear) product: one forward and one inverse transform of length S (S >= 2J + 8), nothing else.
//   Montgomery with R = 78^(4J): N = 1 mod R, so m = -P mod R is just -(low J digits of P), and
//     q = (P + m*N)/R = P_hi - K*P_lo     (P = P_hi*R + P_lo split at digit J; any loose split works)
//   a digit-local formula: q_t = d_(t+J) - K0*d_t - K1*d_(t-1)  (K = K0 + K1*beta). No product by N' or by N.
//   The top of q is folded back with K*R = -1 (mod N):  x' = K*q_lo - q_hi = K*q (mod N), again digit-local.
//   So x' = c*K*x^2/R (mod N), c = a when the exponent bit is 1, else 1 (applied as an integer on the digits).
//   With f = K/R mod N and y = f*x the steps are y' = c*y^2: start x = 1/f = R/K, end a^E = f*x.
// Exactness: x has J+3 loose digits |d| <= beta/2 + 64 = D, so every coefficient of x^2 is at most (J+3)*D^2 < p
// (p = 2^64 - 2^32 + 1; J <= 32764). That is beyond p/2, so the sign is read from the parity: a coefficient of a square is
// 2*sum(x_j x_l, j<l) + x_(i/2)^2, which is x_(i/2) mod 2 for even i and even for odd i; of the two candidates r and r - p
// (p odd) exactly one has that parity. Every later value fits int64 (< 2^57) and every carry is exact.
// Checks on every step (exit code 3, "result not trusted"): every coefficient within the bound, every digit of P, q and x'
// within D, digits of q at and above J+6 and of x' at and above J+3 exactly 0.
// Per step: 2 transforms of length 2^16 (v1.1: 7 of length 2^15). No seat needs a CPU fallback for gcd reasons (N = 1 mod R).
// MIT License, see LICENSE. NTT/transform kernels unchanged from proth-gpu-metal-general v1.1 / proth-gpu-metal v2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <gmp.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

typedef unsigned __int128 u128;
static const uint64_t P = 0xFFFFFFFF00000001ULL;
static uint64_t mulp(uint64_t a, uint64_t b) { return (uint64_t)(((u128)a * b) % P); }
static uint64_t powp(uint64_t a, uint64_t e) { uint64_t r = 1; while (e) { if (e & 1) r = mulp(r, a); a = mulp(a, a); e >>= 1; } return r; }

#define BETA 37015056LL                                                 // 78^4
#define HB 18507528LL                                                   // beta/2
#define DB (HB + 64)                                                    // loose digit bound
#define JMAXS(S) (((int64_t)(S) - 8) / 2)                               // largest J for transform length S
typedef struct { uint32_t S, ls; uint64_t bmax; } Prm;                 // bmax: |coefficient| / 2^32 bound
typedef struct { int64_t K0, K1; uint32_t J, pad; } SP;                 // per seat: K = K0 + K1*beta, R = beta^J
typedef struct { uint64_t inv, inv3; uint32_t mode, step, per, pad; } TArg;

static NSString *SRC = @R"(
#include <metal_stdlib>
using namespace metal;
constant ulong P = 0xFFFFFFFF00000001UL;
constant ulong E = 0xFFFFFFFFUL;
struct TArg { ulong inv, inv3; uint mode, step, per, pad; };
inline ulong add(ulong a, ulong b) { ulong s = a + b; if (s < a) s += E; else if (s >= P) s -= P; return s; }
inline ulong sub(ulong a, ulong b) { ulong d = a - b; if (a < b) d -= E; return d; }
inline ulong mul(ulong a, ulong b) {
    ulong lo = a * b, hi = mulhi(a, b);
    ulong hh = hi >> 32, hl = hi & E;
    ulong t0 = lo - hh; if (lo < hh) t0 -= E;
    ulong t1 = (hl << 32) - hl;
    ulong r = t0 + t1; if (r < t0) r += E;
    if (r >= P) r -= P;
    return r;
}
template <uint M> kernel void difm(device ulong *a [[buffer(0)]], device const ulong *tw [[buffer(1)]],
                                   constant uint &lh [[buffer(2)]], constant uint &ls [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint l0 = lh - M + 1, q = 1u << l0, j = t & (q - 1), i = ((t >> l0) << (lh + 1)) | j;
    ulong x[1 << M];
    for (uint e = 0; e < (1u << M); e++) x[e] = a[i + e * q];
    for (uint d = 0; d < M; d++) {
        uint L = lh - d, hh = 1u << (M - 1 - d);
        for (uint e = 0; e < (1u << M); e++) if (!(e & hh)) {
            ulong u = x[e], v = x[e + hh];
            x[e] = add(u, v); x[e + hh] = mul(sub(u, v), tw[(j + (e & (hh - 1)) * q) << (ls - 1 - L)]);
        }
    }
    for (uint e = 0; e < (1u << M); e++) a[i + e * q] = x[e];
}
template <uint M> kernel void ditm(device ulong *a [[buffer(0)]], device const ulong *tw [[buffer(1)]],
                                   constant uint &lh [[buffer(2)]], constant uint &ls [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint l0 = lh, q = 1u << l0, j = t & (q - 1), i = ((t >> l0) << (l0 + M)) | j;
    ulong x[1 << M];
    for (uint e = 0; e < (1u << M); e++) x[e] = a[i + e * q];
    for (uint d = 0; d < M; d++) {
        uint L = l0 + d, hh = 1u << d;
        for (uint e = 0; e < (1u << M); e++) if (!(e & hh)) {
            ulong u = x[e], v = mul(x[e + hh], tw[(j + (e & (hh - 1)) * q) << (ls - 1 - L)]);
            x[e] = add(u, v); x[e + hh] = sub(u, v);
        }
    }
    for (uint e = 0; e < (1u << M); e++) a[i + e * q] = x[e];
}
#define INST(K, M) template [[host_name(#K #M)]] kernel void K<M>(device ulong *, device const ulong *, constant uint &, constant uint &, uint);
INST(difm, 1) INST(difm, 2) INST(difm, 3) INST(ditm, 1) INST(ditm, 2) INST(ditm, 3)
// one tile of T = 2^lt: inner forward levels, pointwise op, inner inverse levels, in threadgroup memory.
// mode 0: v = x^2/S.  mode 1: v = x * C.  mode 2: v = x * C + Q.  mode 3: forward only, store x/S.  mode 4: forward only, Q = x^2/S.
kernel void tile_op(device ulong *a [[buffer(0)]], device const ulong *tw [[buffer(1)]], device const ulong *itw [[buffer(2)]],
                    constant uint &lt [[buffer(3)]], constant uint &ls [[buffer(4)]], constant TArg &ta [[buffer(5)]],
                    device ulong *Q [[buffer(6)]], device const ulong *C [[buffer(7)]], uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]], uint nt [[threads_per_threadgroup]]) {
    threadgroup ulong s[1024];
    uint T = 1u << lt; ulong base = (ulong)g * T; device ulong *b = a + base;
    for (uint e = t; e < T; e += nt) s[e] = b[e];
    for (int lh = (int)lt - 1; lh >= 0; lh--) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = t; u < T / 2; u += nt) {
            uint h = 1u << lh, j = u & (h - 1), i = ((u >> lh) << (lh + 1)) | j;
            ulong x = s[i], y = s[i + h];
            s[i] = add(x, y); s[i + h] = mul(sub(x, y), tw[j << (ls - 1 - lh)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ta.mode == 3) { for (uint e = t; e < T; e += nt) b[e] = mul(s[e], ta.inv); return; }
    if (ta.mode == 4) { for (uint e = t; e < T; e += nt) { ulong x = s[e]; Q[base + e] = mul(mul(x, x), ta.inv); } return; }
    if (ta.mode == 0) {
        for (uint e = t; e < T; e += nt) { ulong x = s[e]; s[e] = mul(mul(x, x), ta.inv); }
    } else if (ta.mode == 1) {
        for (uint e = t; e < T; e += nt) s[e] = mul(s[e], C[base + e]);
    } else {
        for (uint e = t; e < T; e += nt) s[e] = add(mul(s[e], C[base + e]), Q[base + e]);
    }
    for (uint lh = 0; lh < lt; lh++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = t; u < T / 2; u += nt) {
            uint h = 1u << lh, j = u & (h - 1), i = ((u >> lh) << (lh + 1)) | j;
            ulong x = s[i], y = mul(s[i + h], itw[j << (ls - 1 - lh)]);
            s[i] = add(x, y); s[i + h] = sub(x, y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < T; e += nt) b[e] = s[e];
}
// ---- base beta = 78^4 digits ----
constant long BETA = 37015056;
constant long HB = 18507528;
constant long DB = 18507528 + 64;
constant ulong MAG = 16722114904883303093UL;                   // ceil(2^89 / beta): floor(u/beta) = mulhi(u, MAG) >> 25 for u < 2^63
constant long OFQ = 1L << 36;                                   // offset OFQ*beta (~2^61.1) makes the argument nonnegative
// balanced split v = lob(v) + hib(v)*beta, lob in [-beta/2, beta/2); exact for |v| < 2^61
inline long hib(long v) { return (long)(mulhi((ulong)(v + HB + OFQ * BETA), MAG) >> 25) - OFQ; }
inline long lob(long v) { return v - hib(v) * BETA; }
inline bool badd(long d) { return d < -DB || d > DB; }
inline ulong fv(long d) { return d < 0 ? P - (ulong)(-d) : (ulong)d; }
struct Prm { uint S, ls; ulong bmax; };
struct SP { long K0, K1; uint J, pad; };
// coefficients of P = x^2 (residues mod p in [0, p)) -> loose digits d of P. The true coefficient z is r or r - p, the one
// with the parity of the square (x_(i/2) for even i, 0 for odd i). z = A + B*2^32 -> three balanced pieces at i, i+1, i+2,
// summed, then one carry round: |d| <= beta/2 + 1.
kernel void pdig(device const ulong *F [[buffer(0)]], device const long *X [[buffer(1)]], device long *D [[buffer(2)]],
                 constant Prm &p [[buffer(3)]], device atomic_uint *err [[buffer(4)]], uint g [[thread_position_in_grid]]) {
    uint S = p.S, per = S >> 3, seat = g / per; int t0 = (g % per) * 8;
    device const ulong *f = F + (ulong)seat * S; device const long *x = X + (ulong)seat * S;
    long a0[11], a1[11], a2[11]; bool fail = false; long bm = (long)p.bmax;
    for (int m = 0; m < 11; m++) {
        int i = t0 - 3 + m;
        if (i < 0) { a0[m] = a1[m] = a2[m] = 0; continue; }
        ulong r = f[i], par = (i & 1) ? 0 : ((ulong)x[i >> 1] & 1);
        long dl = (long)((r & 1) ^ par);                                         // 1: z = r - p
        long A = (long)(r & 0xFFFFFFFFUL) - dl, Bq = (long)(r >> 32) + dl - (dl << 32);   // z = A + Bq*2^32
        fail |= Bq > bm || Bq < -bm;
        long v0 = A + lob(Bq) * (1L << 32), v1 = hib(v0) + hib(Bq) * (1L << 32);
        a0[m] = lob(v0); a1[m] = lob(v1); a2[m] = hib(v1);
    }
    long dr[9];
    for (int m = 0; m < 9; m++) dr[m] = a0[m + 2] + a1[m + 1] + a2[m];            // position t0 - 1 + m
    for (int m = 0; m < 8; m++) { long d = lob(dr[m + 1]) + hib(dr[m]); fail |= badd(d); D[(ulong)seat * S + t0 + m] = d; }
    if (fail) atomic_store_explicit(err, 1u, memory_order_relaxed);
}
inline long dd(device const long *d, int S, int t) { return (t >= 0 && t < S) ? d[t] : 0; }
// digit t of c*q, q = P_hi - K*P_lo
inline long cq(device const long *d, int S, int J, long K0, long K1, long c, int t) {
    if (t < 0) return 0;
    long v = dd(d, S, t + J);
    if (t < J) v -= K0 * d[t];
    if (t >= 1 && t <= J) v -= K1 * d[t - 1];
    return c * v;
}
// digits of P -> x' = K*q_lo - q_hi (q = c*(P_hi - K*P_lo) carried, split at J): loose digits written to X and, as field
// elements, to F (zero above the top, ready for the next forward transform)
kernel void xdig(device const long *D [[buffer(0)]], device long *X [[buffer(1)]], device ulong *F [[buffer(2)]],
                 constant Prm &p [[buffer(3)]], device atomic_uint *err [[buffer(4)]], device const SP *sp [[buffer(5)]],
                 device const ulong *mask [[buffer(6)]], device const ulong *AS [[buffer(7)]], constant uint &step [[buffer(8)]],
                 uint g [[thread_position_in_grid]]) {
    int S = (int)p.S; uint per = p.S >> 3, seat = g / per; int t0 = (g % per) * 8;
    SP s = sp[seat]; int J = (int)s.J; ulong o = (ulong)seat * S;
    if (t0 > J + 16) { for (int m = 0; m < 8; m++) { X[o + t0 + m] = 0; F[o + t0 + m] = 0; } return; }
    device const long *d = D + o;
    long c = ((mask[step] >> seat) & 1) ? (long)AS[seat] : 1;
    long cl[13], ch[12], ul[12], uh[11], ql[11], qh[10], xr[10], e[9]; bool fail = false;
    for (int m = 0; m < 13; m++) cl[m] = cq(d, S, J, s.K0, s.K1, c, t0 - 5 + m);
    for (int m = 0; m < 12; m++) ch[m] = cq(d, S, J, s.K0, s.K1, c, J + t0 - 4 + m);
    for (int m = 0; m < 12; m++) ul[m] = lob(cl[m + 1]) + hib(cl[m]);             // t0 - 4 + m
    for (int m = 0; m < 11; m++) uh[m] = lob(ch[m + 1]) + hib(ch[m]);             // J + t0 - 3 + m
    for (int m = 0; m < 11; m++) { ql[m] = lob(ul[m + 1]) + hib(ul[m]); fail |= badd(ql[m]); }   // q' at t0 - 3 + m
    for (int m = 0; m < 10; m++) { qh[m] = lob(uh[m + 1]) + hib(uh[m]);                         // q' at J + t0 - 2 + m
        fail |= badd(qh[m]) || (t0 - 2 + m >= 6 && qh[m] != 0); }
    for (int m = 0; m < 10; m++) { int t = t0 - 2 + m;
        xr[m] = t < 0 ? 0 : (t < J ? s.K0 * ql[m + 1] : 0) + (t >= 1 && t <= J ? s.K1 * ql[m] : 0) - qh[m]; }
    for (int m = 0; m < 9; m++) e[m] = lob(xr[m + 1]) + hib(xr[m]);              // t0 - 1 + m
    for (int m = 0; m < 8; m++) { int t = t0 + m;
        long v = lob(e[m + 1]) + hib(e[m]);
        fail |= badd(v) || (t >= J + 3 && v != 0);
        X[o + t] = v; F[o + t] = fv(v);
    }
    if (fail) atomic_store_explicit(err, 1u, memory_order_relaxed);
}
)";

typedef struct {
    id<MTLDevice> dev; id<MTLCommandQueue> q; id<MTLLibrary> lib;
    id<MTLComputePipelineState> dif[4], dit[4], tile, pdig, xdig;
    id<MTLBuffer> F, X, D, SPb, mask, tw, itw, err, AS;
    Prm p; uint32_t lt, B, Sal; uint64_t inv, inv3, maskcap;
} Gpu;

static id<MTLComputePipelineState> mkpipe(Gpu *g, NSString *name) {
    NSError *e = nil; id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:[g->lib newFunctionWithName:name] error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, e.description.UTF8String); exit(2); }
    return p;
}
static id<MTLBuffer> mkbuf(Gpu *g, uint64_t bytes) {
    id<MTLBuffer> b = [g->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "buffer alloc failed\n"); exit(2); }
    memset(b.contents, 0, bytes); return b;
}

// transform length: smallest S = 2^ls >= 64 with J <= (S - 8)/2 (x has J+3 digits, P and its carries fit in S points)
static uint32_t pick_ls(uint32_t Jmax) {
    for (uint32_t ls = 6; ls <= 16; ls++) if (JMAXS(1u << ls) >= Jmax) return ls;
    fprintf(stderr, "N too large\n"); exit(2);
}

static void gpu_new(Gpu *g, uint32_t B) {
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) { fprintf(stderr, "no Metal device\n"); exit(2); }
    g->q = [g->dev newCommandQueue]; g->B = B;
    NSError *e = nil; g->lib = [g->dev newLibraryWithSource:SRC options:nil error:&e];
    if (!g->lib) { fprintf(stderr, "metal compile: %s\n", e.description.UTF8String); exit(2); }
    for (int m = 1; m <= 3; m++) { g->dif[m] = mkpipe(g, [NSString stringWithFormat:@"difm%d", m]); g->dit[m] = mkpipe(g, [NSString stringWithFormat:@"ditm%d", m]); }
    g->tile = mkpipe(g, @"tile_op"); g->pdig = mkpipe(g, @"pdig"); g->xdig = mkpipe(g, @"xdig");
    g->err = mkbuf(g, 4); g->AS = mkbuf(g, 64 * 8); g->SPb = mkbuf(g, 64 * sizeof(SP));
}
static void gpu_size(Gpu *g, uint32_t ls) {
    uint64_t S = 1ULL << ls;
    // every coefficient |z| <= (J+3)*D^2 <= (S/2)*D^2 < p (checked once here); kernels check |z| / 2^32 <= bmax
    u128 zmax = (u128)(S / 2) * (u128)(DB * DB);
    if (zmax >= P) { fprintf(stderr, "coefficient bound\n"); exit(2); }
    g->p.S = (uint32_t)S; g->p.ls = ls; g->p.bmax = (uint64_t)(zmax >> 32) + 1;
    if (g->Sal == S) return;
    uint64_t by = S * g->B * 8; g->Sal = (uint32_t)S;
    g->F = mkbuf(g, by); g->X = mkbuf(g, by); g->D = mkbuf(g, by);
    g->tw = mkbuf(g, S * 8); g->itw = mkbuf(g, S * 8);
    g->lt = ls < 10 ? ls : 10;
    // tw[j] = psi^j, psi a primitive 2S-th root; with twiddle shift ls+1 these are the length-S transform's twiddles psi^(2j)
    uint64_t w = powp(7, (P - 1) >> (ls + 1)), wi = powp(w, P - 2);
    uint64_t *tw = g->tw.contents, *itw = g->itw.contents; tw[0] = itw[0] = 1;
    for (uint64_t j = 1; j < S; j++) { tw[j] = mulp(tw[j - 1], w); itw[j] = mulp(itw[j - 1], wi); }
    g->inv = powp(S, P - 2); g->inv3 = mulp(g->inv, 3);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void grid(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger n) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n, MIN(256, p.maxTotalThreadsPerThreadgroup)), 1, 1)];
}
static void stage(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, Gpu *g, id<MTLBuffer> buf, id<MTLBuffer> tw, uint32_t lh, uint32_t m, uint32_t cnt) {
    [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:tw offset:0 atIndex:1];
    uint32_t sh = g->p.ls + 1; [enc setBytes:&lh length:4 atIndex:2]; [enc setBytes:&sh length:4 atIndex:3];
    grid(enc, p, (NSUInteger)(g->p.S >> m) * cnt);
}
// forward transform of buf, pointwise square (mode 0), inverse transform: buf = cyclic square (= the plain square here)
static void xsquare(Gpu *g, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf, uint32_t step, uint32_t cnt) {
    uint32_t ls = g->p.ls, lt = g->lt, sh = ls + 1, m;
    for (int lh = (int)ls - 1; lh >= (int)lt; lh -= m) { m = MIN(3, lh - lt + 1); stage(enc, g->dif[m], g, buf, g->tw, lh, m, cnt); }
    TArg ta = { g->inv, g->inv3, 0, step, g->p.S >> lt, 0 };
    [enc setComputePipelineState:g->tile]; [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:g->tw offset:0 atIndex:1];
    [enc setBuffer:g->itw offset:0 atIndex:2]; [enc setBytes:&lt length:4 atIndex:3]; [enc setBytes:&sh length:4 atIndex:4];
    [enc setBytes:&ta length:sizeof ta atIndex:5]; [enc setBuffer:buf offset:0 atIndex:6]; [enc setBuffer:buf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((g->p.S >> lt) * cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)g->tile.maxTotalThreadsPerThreadgroup, (NSUInteger)1 << (lt - 1)), 1, 1)];
    for (uint32_t u = lt; u < ls; u += m) { m = MIN(3, ls - u); stage(enc, g->dit[m], g, buf, g->itw, u, m, cnt); }
}
// one step x -> c * K * x^2 / R (mod N) for cnt seats
static void encode_step(Gpu *g, id<MTLComputeCommandEncoder> enc, uint32_t step, uint32_t cnt) {
    NSUInteger n = (NSUInteger)(g->p.S / 8) * cnt;
    xsquare(g, enc, g->F, step, cnt);
    [enc setBuffer:g->F offset:0 atIndex:0]; [enc setBuffer:g->X offset:0 atIndex:1]; [enc setBuffer:g->D offset:0 atIndex:2];
    [enc setBytes:&g->p length:sizeof(Prm) atIndex:3]; [enc setBuffer:g->err offset:0 atIndex:4];
    grid(enc, g->pdig, n);                                                       // digits of x^2
    [enc setBuffer:g->D offset:0 atIndex:0]; [enc setBuffer:g->X offset:0 atIndex:1]; [enc setBuffer:g->F offset:0 atIndex:2];
    [enc setBuffer:g->SPb offset:0 atIndex:5]; [enc setBuffer:g->mask offset:0 atIndex:6]; [enc setBuffer:g->AS offset:0 atIndex:7];
    [enc setBytes:&step length:4 atIndex:8];
    grid(enc, g->xdig, n);                                                       // x' = c K x^2 / R
}
static void cbwait(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.description.UTF8String); exit(2); }
}
static void gpu_run(Gpu *g, uint32_t cnt, uint64_t steps) {
    const uint64_t CH = 128; id<MTLCommandBuffer> prev = nil;
    for (uint64_t done = 0; done < steps; ) {
        uint64_t c = MIN(CH, steps - done);
        id<MTLCommandBuffer> cb = [g->q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint64_t i = 0; i < c; i++) encode_step(g, enc, (uint32_t)(done + i), cnt);
        [enc endEncoding]; [cb commit]; done += c;
        if (prev) cbwait(prev);
        prev = cb;
    }
    if (prev) cbwait(prev);
    if (*(uint32_t *)g->err.contents) { fprintf(stderr, "digit range check failed: result not trusted\n"); exit(3); }
}

// base-beta digits, divide and conquer with pw[i] = beta^(2^i)
static mpz_t pw[20]; static int npw;
static void pw_init(void) { mpz_init_set_ui(pw[0], BETA); for (npw = 1; npw < 20; npw++) { mpz_init(pw[npw]); mpz_mul(pw[npw], pw[npw - 1], pw[npw - 1]); } }
// 0 <= v < beta^len -> digits 0 <= a[j] < beta
static void to_digits(int64_t *a, const mpz_t v, uint32_t len) {
    if (len <= 16) { mpz_t t; mpz_init_set(t, v); for (uint32_t j = 0; j < len; j++) a[j] = (int64_t)mpz_fdiv_q_ui(t, t, BETA); mpz_clear(t); return; }
    int i = 0; while ((2u << i) < len) i++;                                    // half = 2^i < len <= 2^(i+1)
    mpz_t q, r; mpz_inits(q, r, NULL); mpz_fdiv_qr(q, r, v, pw[i]);
    to_digits(a, r, 1u << i); to_digits(a + (1u << i), q, len - (1u << i)); mpz_clears(q, r, NULL);
}
// digits (any signs) -> integer
static void from_digits(mpz_t x, const int64_t *a, uint32_t len) {
    if (len <= 16) { mpz_set_ui(x, 0); for (int64_t j = len - 1; j >= 0; j--) { mpz_mul_ui(x, x, BETA); if (a[j] >= 0) mpz_add_ui(x, x, a[j]); else mpz_sub_ui(x, x, -a[j]); } return; }
    int i = 0; while ((2u << i) < len) i++;
    mpz_t h; mpz_init(h); from_digits(h, a + (1u << i), len - (1u << i)); from_digits(x, a, 1u << i);
    mpz_addmul(x, h, pw[i]); mpz_clear(h);
}

typedef struct { mpz_t N, E, x; unsigned long k, n, a; int need; const char *v; } Seat;

static void seat_init(Seat *s, unsigned long b, unsigned long k, unsigned long n) {
    mpz_inits(s->N, s->E, s->x, NULL); s->k = k; s->n = n;
    mpz_ui_pow_ui(s->E, b, n - 1); mpz_mul_ui(s->E, s->E, k);          // E = (N-1)/b = k*b^(n-1)
    mpz_mul_ui(s->N, s->E, b); mpz_add_ui(s->N, s->N, 1);              // N = k*b^n + 1
}
// N = K*R + 1, R = beta^J. GPU path when J >= 4, J <= JMAXS(2^16) and K < 2^43 (q's top fits digits J..J+5, x' fits J+3 digits)
static int seat_form(unsigned long k, unsigned long n, uint32_t *J, uint64_t *K) {
    *J = (uint32_t)(n / 4); u128 v = k; for (unsigned long r = 0; r < n % 4; r++) v *= 78;
    *K = (uint64_t)v;
    return *J >= 4 && *J <= JMAXS(1u << 16) && v < ((u128)1 << 43);
}

static void sp_set(SP *sp, uint32_t J, uint64_t K) {                  // K = K0 + K1*beta, K0 balanced
    int64_t K0 = (int64_t)(K % BETA), K1 = (int64_t)(K / BETA); if (K0 >= HB) { K0 -= BETA; K1++; }
    sp->K0 = K0; sp->K1 = K1; sp->J = J;
}
// x = a^E mod N for every seat (a = the seat's base), on the GPU (seats outside the form's range: on the CPU, mpz_powm)
static void gpu_power(Gpu *g, Seat **s, uint32_t cnt) {
    uint64_t eb = 0; uint32_t Jmax = 4; int cpu[64] = {0}; uint32_t Js[64]; uint64_t Ks[64];
    for (uint32_t i = 0; i < cnt; i++) {
        uint64_t u = mpz_sizeinbase(s[i]->E, 2); if (u > eb) eb = u;
        cpu[i] = !seat_form(s[i]->k, s[i]->n, &Js[i], &Ks[i]);
        if (cpu[i]) fprintf(stderr, "%lu %lu: outside the special-form range, power on the CPU\n", s[i]->k, s[i]->n);
        else if (Js[i] > Jmax) Jmax = Js[i];
    }
    gpu_size(g, pick_ls(Jmax)); Prm p = g->p;
    if (eb > g->maskcap) { g->mask = mkbuf(g, eb * 8); g->maskcap = eb; }
    uint64_t *mk = g->mask.contents, *as = g->AS.contents; memset(mk, 0, eb * 8);
    for (uint32_t i = 0; i < cnt; i++) {
        as[i] = s[i]->a;
        for (uint64_t j = 0; j < eb; j++) if (mpz_tstbit(s[i]->E, eb - 1 - j)) mk[j] |= 1ULL << i;
    }
    size_t by = (size_t)p.S * g->B * 8;
    memset(g->X.contents, 0, by); memset(g->F.contents, 0, by); *(uint32_t *)g->err.contents = 0;
    SP *sp = g->SPb.contents; memset(sp, 0, 64 * sizeof(SP));
    mpz_t R, t; mpz_inits(R, t, NULL);
    for (uint32_t i = 0; i < cnt; i++) {
        if (cpu[i]) { sp[i].J = 4; continue; }                          // all-zero seat on the GPU
        sp_set(&sp[i], Js[i], Ks[i]);
        mpz_ui_pow_ui(R, BETA, Js[i]);
        mpz_set_ui(t, Ks[i]); mpz_invert(t, t, s[i]->N); mpz_mul(t, t, R); mpz_mod(t, t, s[i]->N);   // x0 = R/K = 1/f
        int64_t *x = (int64_t *)g->X.contents + (size_t)i * p.S; uint64_t *f = (uint64_t *)g->F.contents + (size_t)i * p.S;
        to_digits(x, t, Js[i] + 3);
        for (uint32_t j = 0; j < Js[i] + 2; j++) if (x[j] >= HB) { x[j] -= BETA; x[j + 1]++; }   // balanced
        for (uint32_t j = 0; j < Js[i] + 3; j++) f[j] = x[j] < 0 ? P - (uint64_t)(-x[j]) : (uint64_t)x[j];
    }
    gpu_run(g, cnt, getenv("STEPS") ? MIN(eb, strtoull(getenv("STEPS"), 0, 10)) : eb);
    for (uint32_t i = 0; i < cnt; i++) {
        if (cpu[i]) { mpz_set_ui(t, s[i]->a); mpz_powm(s[i]->x, t, s[i]->E, s[i]->N); continue; }
        from_digits(s[i]->x, (int64_t *)g->X.contents + (size_t)i * p.S, Js[i] + 3);
        mpz_ui_pow_ui(R, BETA, Js[i]); mpz_invert(R, R, s[i]->N);
        mpz_mul(s[i]->x, s[i]->x, R); mpz_mul_ui(s[i]->x, s[i]->x, Ks[i]); mpz_mod(s[i]->x, s[i]->x, s[i]->N);   // a^E = f x = K x / R
    }
    mpz_clears(R, t, NULL);
}

// fold_prove.c's verdict loop, split so every base a is powered on the GPU:
// next_a moves to the next a < 200 coprime to N (a = 0: none left); judge uses x = a^E mod N.
static void next_a(Seat *s) {
    do s->a++; while (s->a < 200 && mpz_gcd_ui(NULL, s->N, s->a) != 1);
    if (s->a >= 200) s->a = 0;
}
static void seat_begin(Seat *s, unsigned long b, int np) {
    mpz_t t; mpz_init(t); s->v = "undecided"; s->need = (1 << np) - 1; s->a = 2;
    mpz_ui_pow_ui(t, b, s->n); if (mpz_cmp_ui(t, s->k) <= 0) s->need = -2;      // Pocklington needs b^n > k
    mpz_clear(t); next_a(s);
}
static void judge(Seat *s, unsigned long b, const unsigned long *ps, int np) {
    mpz_t y, gg; mpz_inits(y, gg, NULL);
    mpz_powm_ui(y, s->x, b, s->N);
    if (mpz_cmp_ui(y, 1) != 0) { s->v = "composite"; s->need = -1; }
    else for (int i = 0; i < np; i++) if (s->need & (1 << i)) {
        mpz_powm_ui(y, s->x, b / ps[i], s->N); mpz_sub_ui(y, y, 1); mpz_gcd(gg, y, s->N);
        if (mpz_cmp_ui(gg, 1) == 0) s->need &= ~(1 << i);
    }
    if (s->need == 0) s->v = "PRIME";
    else if (s->need > 0) next_a(s);
    mpz_clears(y, gg, NULL);
}

static void usage(void) {
    fprintf(stderr,
        "fold_prove_gpu 78 [B]          'k n' lines on stdin (n >= 1), B seats per GPU pass (default 64);\n"
        "                               prints 'k n PRIME|composite|undecided seconds' (seconds = batch time / seats)\n"
        "fold_prove_gpu --x 78 [B]      same input; prints 'k n hex(3^((N-1)/78) mod N)' (for checking against GMP)\n"
        "fold_prove_gpu --bench 78 n steps [B]   ms per step per seat (B seats k = 3, 5, ...)\n"
        "(special form k*78^n+1 only: base must be 78)\n");
    exit(1);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) usage();
        pw_init();
        int xmode = !strcmp(argv[1], "--x"), ai = xmode ? 2 : 1;
        Gpu g = {0};
        if (!strcmp(argv[1], "--bench")) {
            if (argc < 5) usage();
            unsigned long b = strtoul(argv[2], 0, 10), n = strtoul(argv[3], 0, 10), st = strtoul(argv[4], 0, 10);
            uint32_t B = argc > 5 ? atoi(argv[5]) : 64; if (b != 78 || B < 1 || B > 64) usage(); gpu_new(&g, B);
            Seat *s = calloc(B, sizeof *s); SP *sp = g.SPb.contents; uint32_t J; uint64_t K;
            for (uint32_t i = 0; i < B; i++) {
                seat_init(&s[i], b, 3 + 2 * i, n);
                if (!seat_form(3 + 2 * i, n, &J, &K)) usage();
                sp_set(&sp[i], J, K); ((uint64_t *)g.AS.contents)[i] = 3;
            }
            gpu_size(&g, pick_ls(J));
            g.mask = mkbuf(&g, (st + 2) * 8); g.maskcap = st + 2; memset(g.mask.contents, 0x55, (st + 2) * 8);
            gpu_run(&g, B, 2);
            double t = now(); gpu_run(&g, B, st); double ms = (now() - t) / st * 1e3;
            printf("b=%lu n=%lu bits=%zu ntt=2^%u digit=78^4 J=%u B=%u  %.4f ms/step = %.5f ms/step/seat  -> %.1f s/seat for the full power\n",
                   b, n, mpz_sizeinbase(s[B - 1].N, 2), g.p.ls, J, B, ms, ms / B, ms / B * mpz_sizeinbase(s[B - 1].E, 2) / 1e3);
            return 0;
        }
        if (argc <= ai) usage();
        unsigned long b = strtoul(argv[ai], 0, 10), ps[16]; int np = 0;
        uint32_t B = argc > ai + 1 ? atoi(argv[ai + 1]) : 64; if (b != 78 || B < 1 || B > 64) usage();
        for (unsigned long t = b, p = 2; t > 1; p++) if (t % p == 0) { ps[np++] = p; while (t % p == 0) t /= p; }
        gpu_new(&g, B);
        Seat *s = calloc(B, sizeof *s); unsigned long k, n; int more = 1;
        while (more) {
            uint32_t c = 0;
            while (c < B && (more = (scanf("%lu %lu", &k, &n) == 2))) { if (n < 1) { fprintf(stderr, "need n >= 1\n"); exit(1); } seat_init(&s[c++], b, k, n); }
            if (!c) break;
            double t0 = now(); Seat *go[64];
            for (uint32_t i = 0; i < c; i++) seat_begin(&s[i], b, np);
            if (xmode) { for (uint32_t i = 0; i < c; i++) { s[i].a = 3; go[i] = &s[i]; } gpu_power(&g, go, c); }
            else for (;;) {                       // a = 3 for every seat, then again for seats still needing a witness
                uint32_t m = 0;
                for (uint32_t i = 0; i < c; i++) if (s[i].need > 0 && s[i].a) go[m++] = &s[i];
                if (!m) break;
                gpu_power(&g, go, m);
                for (uint32_t i = 0; i < m; i++) judge(go[i], b, ps, np);
            }
            double dt = (now() - t0) / c;
            for (uint32_t i = 0; i < c; i++) {
                if (xmode) gmp_printf("%lu %lu %Zx\n", s[i].k, s[i].n, s[i].x);
                else printf("%lu %lu %s %.1f\n", s[i].k, s[i].n, s[i].v, dt);
                mpz_clears(s[i].N, s[i].E, s[i].x, NULL);
            }
            fflush(stdout);
        }
    }
    return 0;
}
