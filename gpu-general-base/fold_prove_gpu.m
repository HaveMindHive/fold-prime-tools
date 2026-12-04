// fold_prove_gpu: the fold_prove test for N = k*b^n + 1 (any base b) with the one big power on the Apple Silicon GPU (Metal).
// Pocklington with F = b^n (needs b^n > k): x = a^((N-1)/b) mod N; composite if x^b != 1, else gcd(x^(b/p) - 1, N) = 1
// for each prime p | b; next a if a gcd fails. The GPU delivers x for a = 3 for a whole batch; the tail runs on the CPU
// with GMP exactly as fold_prove.c does (any further a, rare, is done on the CPU with mpz_powm).
//
// General modulus on the GPU (v1.1): Montgomery multiplication with the special R = M1 = 2^H - 1, H = b*L, and the
// transform length L (a power of 2, one digit of b bits per point). Mod M1 a product is a cyclic convolution of length L;
// mod M2 = 2^H + 1 it is a negacyclic one (weights psi^j, psi^L = -1). So every product is half the size of a plain one:
//   x^2 mod M1 (cyclic) and x^2 mod M2 (negacyclic, kept in the transform domain);
//   m = -(x^2 mod M1) / N  mod M1  (cyclic, N' = -1/N mod M1 transformed once per batch);
//   U = x^2 + m*N is 0 mod M1, and q = U / M1 is read mod M2: M1 = -2 mod M2, so q = U * 2^(H-1) = -2^(b-1) U X^-1 mod M2
//   (X = 2^b): a scale by 2^(b-1) (local carries) and a one-digit negacyclic rotation, both in the last carry kernel.
//   x' = c*q (c = a when the exponent bit is 1, else 1) is also applied there, as an integer on the digits, so the
//   transform coefficients never carry the factor c: |coefficient| <= 2*L*D^2 < p/2 (D = 2^(b-1) + 32), b = 24 up to L = 2^15.
// q is a small integer (|x'| < 2^(b*J)/4, J digits, H >= b*J + bits(a) + 3, b*J >= bits(N) + bits(a) + 4), so its loose
// negacyclic digits spell exactly q. Checks on every step (exit code 3, "result not trusted", on any failure): every digit
// of x^2 mod M1, of m and of x' is range-checked, and the digits of x' at and above J must be exactly 0
// (a wrong m or wrong x^2 mod M1 turns q into a random residue mod M2 and fails this).
// Per step: 7 transforms of length L (v1.0: 6 of length 2L).
// MIT License, see LICENSE. NTT/transform kernels from proth-gpu-metal v2.0 (same authors).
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

typedef struct { uint32_t S, ls, b, J; } Prm;                       // NTT size = digits = S = 2^ls, digit bits b, M1 = 2^(b*S) - 1, |x| < 2^(b*J)/4
typedef struct { uint64_t inv, inv3; uint32_t mode, step, per, pad; } TArg;

static NSString *SRC = @R"(
#include <metal_stdlib>
using namespace metal;
constant ulong P = 0xFFFFFFFF00000001UL;
constant ulong E = 0xFFFFFFFFUL;
struct Prm { uint S, ls, b, J; };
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
inline long sgn(ulong c) { return c > (P >> 1) ? (long)(c - P) : (long)c; }
// balanced split: v = lo(v) + hi(v)*2^b with lo(v) in [-2^(b-1), 2^(b-1))
inline long lo(long v, uint b) { long H = 1L << (b - 1); return ((v + H) & ((1L << b) - 1)) - H; }
inline long hi(long v, uint b) { return (v + (1L << (b - 1))) >> b; }
// two local carry rounds: digit j from coefficients j, j-1, j-2, j-3. Exact (value is kept, spelling is loose).
inline long tdig(long v0, long v1, long v2, uint b) { return lo(v0, b) + lo(hi(v1, b), b) + hi(hi(v2, b), b); }
inline ulong fv(long d) { return d < 0 ? P - (ulong)(-d) : (ulong)d; }
inline bool bad(long d, uint b) { long D = (1L << (b - 1)) + 32; return d < -D || d > D; }
// cyclic: coefficients of a product mod M1 -> loose digits (carries wrap to digit 0, 2^H = 1 mod M1). wt: write digit * psi^j
kernel void cdig(device const ulong *a [[buffer(0)]], device ulong *o [[buffer(1)]], constant Prm &p [[buffer(2)]],
                 device atomic_uint *err [[buffer(3)]], device const ulong *tw [[buffer(4)]], constant uint &wt [[buffer(5)]],
                 uint g [[thread_position_in_grid]]) {
    uint L = p.S, per = L >> 3, seat = g / per, b = p.b; int j0 = (g % per) * 8;
    device const ulong *c = a + (ulong)seat * L; device ulong *out = o + (ulong)seat * L + j0;
    long cc[11], tt[9]; bool fail = false;
    for (int m = 0; m < 11; m++) cc[m] = sgn(c[(j0 - 3 + m) & (L - 1)]);
    for (int m = 0; m < 9; m++) tt[m] = tdig(cc[m + 2], cc[m + 1], cc[m], b);
    for (int e = 0; e < 8; e++) {
        long z = lo(tt[e + 1], b) + hi(tt[e], b); fail |= bad(z, b);
        out[e] = wt ? mul(fv(z), tw[j0 + e]) : fv(z);
    }
    if (fail) atomic_store_explicit(err, 1u, memory_order_relaxed);
}
// negacyclic: weighted coefficients of U mod M2 -> x' = c * U * 2^(H-1) mod M2 as loose digits, written plain (X) and
// weighted by psi^j (XN). Positions t are extended (t < 0 or t >= L mean t mod L); a carry that crosses a multiple of L
// changes sign (2^H = -1 mod M2): ws(from, to).
inline long ws(int f, int t, uint ls) { return (f >> ls) != (t >> ls) ? -1 : 1; }
kernel void ndig(device const ulong *a [[buffer(0)]], device ulong *X [[buffer(1)]], constant Prm &p [[buffer(2)]],
                 device atomic_uint *err [[buffer(3)]], device const ulong *tw [[buffer(4)]], device const ulong *itw [[buffer(5)]],
                 device ulong *XN [[buffer(6)]], device const ulong *mask [[buffer(7)]], device const ulong *AS [[buffer(8)]],
                 constant uint &step [[buffer(9)]], uint g [[thread_position_in_grid]]) {
    uint L = p.S, ls = p.ls, per = L >> 3, seat = g / per, b = p.b; int j0 = (g % per) * 8, B0 = j0 - 6;
    device const ulong *cf = a + (ulong)seat * L;
    long c = ((mask[step] >> seat) & 1) ? (long)AS[seat] : 1;
    long cc[15], tt[13], u[12], gg[11], w[10], e[10], f[9];
    for (int m = 0; m < 15; m++) { uint i = (uint)(B0 + m) & (L - 1); cc[m] = sgn(mul(cf[i], itw[i])); }   // t = B0 + m
    for (int m = 0; m < 13; m++) { int t = B0 + 2 + m;                                                     // tt at t
        tt[m] = lo(cc[m + 2], b) + ws(t - 1, t, ls) * lo(hi(cc[m + 1], b), b) + ws(t - 2, t, ls) * hi(hi(cc[m], b), b); }
    for (int m = 0; m < 12; m++) { int t = B0 + 3 + m; u[m] = lo(tt[m + 1], b) + ws(t - 1, t, ls) * hi(tt[m], b); }   // U digits
    for (int m = 0; m < 11; m++) { int t = B0 + 4 + m;                                                     // 2^(b-1) U, carried
        long v1 = u[m + 1] * (1L << (b - 1)), v0 = u[m] * (1L << (b - 1)); gg[m] = lo(v1, b) + ws(t - 1, t, ls) * hi(v0, b); }
    for (int m = 0; m < 10; m++) { int t = B0 + 5 + m; w[m] = lo(gg[m + 1], b) + ws(t - 1, t, ls) * hi(gg[m], b); }
    for (int m = 0; m < 10; m++) { int t = B0 + 4 + m; e[m] = -c * ws(t + 1, t, ls) * w[m]; }   // q_t = -w_(t+1); e = c q
    for (int m = 0; m < 9; m++) { int t = B0 + 5 + m; f[m] = lo(e[m + 1], b) + ws(t - 1, t, ls) * hi(e[m], b); }
    bool fail = false;
    for (int m = 0; m < 8; m++) { int t = j0 + m;
        long x = lo(f[m + 1], b) + ws(t - 1, t, ls) * hi(f[m], b);
        fail |= bad(x, b) || (t >= (int)p.J && x != 0);
        ulong v = fv(x); X[(ulong)seat * L + t] = v; XN[(ulong)seat * L + t] = mul(v, tw[t]);
    }
    if (fail) atomic_store_explicit(err, 1u, memory_order_relaxed);
}
)";

typedef struct {
    id<MTLDevice> dev; id<MTLCommandQueue> q; id<MTLLibrary> lib;
    id<MTLComputePipelineState> dif[4], dit[4], tile, cdig, ndig;
    id<MTLBuffer> X, XN, Y, Z, Q, NH, NPH, mask, tw, itw, err, AS;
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

// smallest length L (>= 64), digit size b = the largest with 2*L*D^2 < p/2 (D = 2^(b-1) + 32: every coefficient of
// x^2 + m*N is read exactly), J = digits for |x| < 2^(b*J)/4 with b*J >= nbits + bits(amax) + 4, and H = b*L >= b*J + bits(amax) + 3.
static Prm pick(uint64_t nbits, unsigned long amax) {
    uint32_t la = 0; while ((1UL << la) <= amax) la++;
    for (uint32_t ls = 6; ls <= 24; ls++) {
        Prm p = {0}; p.ls = ls; p.S = 1u << ls; p.b = 26;
        while (p.b > 8 && 2.0L * p.S * powl((long double)((1ULL << (p.b - 1)) + 32), 2) >= (long double)(P >> 1)) p.b--;
        p.J = (uint32_t)((nbits + la + 4 + p.b - 1) / p.b);
        if ((uint64_t)p.b * p.S >= (uint64_t)p.b * p.J + la + 3) return p;
    }
    fprintf(stderr, "N too large\n"); exit(2);
}

static void gpu_new(Gpu *g, uint32_t B) {
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) { fprintf(stderr, "no Metal device\n"); exit(2); }
    g->q = [g->dev newCommandQueue]; g->B = B;
    NSError *e = nil; g->lib = [g->dev newLibraryWithSource:SRC options:nil error:&e];
    if (!g->lib) { fprintf(stderr, "metal compile: %s\n", e.description.UTF8String); exit(2); }
    for (int m = 1; m <= 3; m++) { g->dif[m] = mkpipe(g, [NSString stringWithFormat:@"difm%d", m]); g->dit[m] = mkpipe(g, [NSString stringWithFormat:@"ditm%d", m]); }
    g->tile = mkpipe(g, @"tile_op"); g->cdig = mkpipe(g, @"cdig"); g->ndig = mkpipe(g, @"ndig");
    g->err = mkbuf(g, 4); g->AS = mkbuf(g, 64 * 8);
}
static void gpu_size(Gpu *g, Prm p) {
    g->p = p;
    if (g->Sal == p.S) return;
    uint64_t S = p.S, by = S * g->B * 8; g->Sal = p.S;
    g->X = mkbuf(g, by); g->XN = mkbuf(g, by); g->Y = mkbuf(g, by); g->Z = mkbuf(g, by); g->Q = mkbuf(g, by);
    g->NH = mkbuf(g, by); g->NPH = mkbuf(g, by);
    g->tw = mkbuf(g, S * 8); g->itw = mkbuf(g, S * 8);
    g->lt = p.ls < 10 ? p.ls : 10;
    // tw[j] = psi^j, psi a primitive 2S-th root (psi^S = -1): the negacyclic weights, and (with twiddle shift ls+1) the
    // length-S transform's twiddles psi^(2j)
    uint64_t w = powp(7, (P - 1) >> (p.ls + 1)), wi = powp(w, P - 2);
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
// forward transform of buf, pointwise op (mode), inverse transform (not for modes 3, 4)
static void xform(Gpu *g, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf, uint32_t mode, id<MTLBuffer> C, uint32_t step, uint32_t cnt) {
    uint32_t ls = g->p.ls, lt = g->lt, sh = ls + 1, m;
    for (int lh = (int)ls - 1; lh >= (int)lt; lh -= m) { m = MIN(3, lh - lt + 1); stage(enc, g->dif[m], g, buf, g->tw, lh, m, cnt); }
    TArg ta = { g->inv, g->inv3, mode, step, g->p.S >> lt, 0 };
    [enc setComputePipelineState:g->tile]; [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:g->tw offset:0 atIndex:1];
    [enc setBuffer:g->itw offset:0 atIndex:2]; [enc setBytes:&lt length:4 atIndex:3]; [enc setBytes:&sh length:4 atIndex:4];
    [enc setBytes:&ta length:sizeof ta atIndex:5]; [enc setBuffer:g->Q offset:0 atIndex:6]; [enc setBuffer:C offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((g->p.S >> lt) * cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)g->tile.maxTotalThreadsPerThreadgroup, (NSUInteger)1 << (lt - 1)), 1, 1)];
    if (mode >= 3) return;
    for (uint32_t u = lt; u < ls; u += m) { m = MIN(3, ls - u); stage(enc, g->dit[m], g, buf, g->itw, u, m, cnt); }
}
// carry kernel k: in -> out; buffers 4.. as given (every argument is set again: the transform kernels reuse the slots)
static void carry(Gpu *g, id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> k, id<MTLBuffer> in, id<MTLBuffer> out, uint32_t cnt) {
    [enc setBuffer:in offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1]; [enc setBytes:&g->p length:sizeof(Prm) atIndex:2];
    [enc setBuffer:g->err offset:0 atIndex:3]; [enc setBuffer:g->tw offset:0 atIndex:4]; grid(enc, k, (NSUInteger)(g->p.S / 8) * cnt);
}
// one Montgomery step x -> c * x^2 / M1 (mod N) for cnt seats (c = a when the exponent bit is 1, else 1)
static void encode_step(Gpu *g, id<MTLComputeCommandEncoder> enc, uint32_t step, uint32_t cnt) {
    uint32_t w0 = 0, w1 = 1;
    xform(g, enc, g->XN, 4, g->NH, step, cnt);                                   // Q = x^2 mod M2 (transform domain)
    xform(g, enc, g->X, 0, g->NH, step, cnt);                                    // x^2 mod M1
    [enc setBytes:&w0 length:4 atIndex:5]; carry(g, enc, g->cdig, g->X, g->Y, cnt);
    xform(g, enc, g->Y, 1, g->NPH, step, cnt);                                   // m = (x^2 mod M1) N' mod M1
    [enc setBytes:&w1 length:4 atIndex:5]; carry(g, enc, g->cdig, g->Y, g->Z, cnt);   // m digits * psi^j
    xform(g, enc, g->Z, 2, g->NH, step, cnt);                                    // U = m N + x^2 mod M2
    [enc setBuffer:g->itw offset:0 atIndex:5]; [enc setBuffer:g->XN offset:0 atIndex:6]; [enc setBuffer:g->mask offset:0 atIndex:7];
    [enc setBuffer:g->AS offset:0 atIndex:8]; [enc setBytes:&step length:4 atIndex:9];
    carry(g, enc, g->ndig, g->Z, g->X, cnt);                                     // x' = c U / M1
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

// 0 <= v < 2^(b*S) -> S balanced b-bit digits; a carry out of the top digit goes to digit 0 (exact mod M1;
// the values here that are not taken mod M1 (N, R mod N) are far below 2^(b*S) and have no such carry)
static void put_digits(uint64_t *a, const mpz_t v, Prm p) {
    const mp_limb_t *l = mpz_limbs_read(v); size_t nl = mpz_size(v); int64_t M = (1LL << p.b) - 1, H = 1LL << (p.b - 1), c = 0;
    for (uint32_t j = 0; j < p.S; j++) {
        uint64_t bit = (uint64_t)j * p.b, w = bit / 64, o = bit % 64, u = 0;
        if (w < nl) u = l[w] >> o;
        if (o && w + 1 < nl) u |= l[w + 1] << (64 - o);
        int64_t d = (int64_t)(u & M) + c; c = 0;
        if (d >= H) { d -= 1LL << p.b; c = 1; }
        a[j] = d < 0 ? P - (uint64_t)(-d) : (uint64_t)d;
    }
    if (c) a[0] = (a[0] + 1) % P;
}
// loose signed digits 0..S-1 -> integer
static void get_digits(mpz_t x, const uint64_t *a, Prm p) {
    mpz_set_ui(x, 0);
    for (int64_t j = p.S - 1; j >= 0; j--) {
        int64_t v = a[j] > (P >> 1) ? -(int64_t)(P - a[j]) : (int64_t)a[j];
        mpz_mul_2exp(x, x, p.b); if (v >= 0) mpz_add_ui(x, x, v); else mpz_sub_ui(x, x, -v);
    }
}

typedef struct { mpz_t N, E, x; unsigned long k, n, a; int need; const char *v; } Seat;

static void seat_init(Seat *s, unsigned long b, unsigned long k, unsigned long n) {
    mpz_inits(s->N, s->E, s->x, NULL); s->k = k; s->n = n;
    mpz_ui_pow_ui(s->E, b, n - 1); mpz_mul_ui(s->E, s->E, k);          // E = (N-1)/b = k*b^(n-1)
    mpz_mul_ui(s->N, s->E, b); mpz_add_ui(s->N, s->N, 1);              // N = k*b^n + 1
}

// x = a^E mod N for every seat (a = the seat's base), on the GPU (a seat with gcd(N, M1) > 1: on the CPU, mpz_powm)
static void gpu_power(Gpu *g, Seat **s, uint32_t cnt) {
    uint64_t nbits = 0, eb = 0; unsigned long amax = 1;
    for (uint32_t i = 0; i < cnt; i++) {
        uint64_t t = mpz_sizeinbase(s[i]->N, 2), u = mpz_sizeinbase(s[i]->E, 2);
        if (t > nbits) nbits = t; if (u > eb) eb = u; if (s[i]->a > amax) amax = s[i]->a;
    }
    gpu_size(g, pick(nbits, amax)); Prm p = g->p;
    if (eb > g->maskcap) { g->mask = mkbuf(g, eb * 8); g->maskcap = eb; }
    uint64_t *mk = g->mask.contents, *as = g->AS.contents; memset(mk, 0, eb * 8);
    for (uint32_t i = 0; i < cnt; i++) {
        as[i] = s[i]->a;
        for (uint64_t j = 0; j < eb; j++) if (mpz_tstbit(s[i]->E, eb - 1 - j)) mk[j] |= 1ULL << i;
    }
    size_t by = (size_t)p.S * g->B * 8; int cpu[64] = {0};
    memset(g->X.contents, 0, by); memset(g->NH.contents, 0, by); memset(g->NPH.contents, 0, by); *(uint32_t *)g->err.contents = 0;
    mpz_t M1, t; mpz_inits(M1, t, NULL); mpz_setbit(M1, (mp_bitcnt_t)p.b * p.S); mpz_sub_ui(M1, M1, 1);
    const uint64_t *tw = g->tw.contents;
    for (uint32_t i = 0; i < cnt; i++) {
        size_t o = (size_t)i * p.S; uint64_t *nh = (uint64_t *)g->NH.contents + o, *x = (uint64_t *)g->X.contents + o;
        if (!mpz_invert(t, s[i]->N, M1)) { cpu[i] = 1; fprintf(stderr, "%lu %lu: gcd(N, 2^%u - 1) > 1, power on the CPU\n", s[i]->k, s[i]->n, p.b * p.S); continue; }   // all-zero seat on the GPU
        mpz_sub(t, M1, t);                                             // N' = -1/N mod M1
        put_digits((uint64_t *)g->NPH.contents + o, t, p);
        put_digits(nh, s[i]->N, p);
        for (uint32_t j = 0; j < p.S; j++) nh[j] = mulp(nh[j], tw[j]);  // N weighted for the negacyclic product
        mpz_mod(t, M1, s[i]->N);                                       // 1 in Montgomery form
        put_digits(x, t, p);
    }
    for (size_t j = 0; j < (size_t)p.S * cnt; j++) ((uint64_t *)g->XN.contents)[j] = mulp(((uint64_t *)g->X.contents)[j], tw[j & (p.S - 1)]);
    id<MTLCommandBuffer> cb = [g->q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    xform(g, enc, g->NH, 3, g->NH, 0, cnt); xform(g, enc, g->NPH, 3, g->NPH, 0, cnt);
    [enc endEncoding]; [cb commit]; cbwait(cb);
    gpu_run(g, cnt, getenv("STEPS") ? MIN(eb, strtoull(getenv("STEPS"), 0, 10)) : eb);
    if (getenv("DUMP")) { FILE *df = fopen(getenv("DUMP"), "wb"); fwrite(&p, sizeof p, 1, df);
        id<MTLBuffer> bs[] = { g->X, g->XN, g->Y, g->Z, g->Q, g->NH, g->NPH };
        for (int q = 0; q < 7; q++) fwrite(bs[q].contents, 8, p.S, df); fclose(df); }
    for (uint32_t i = 0; i < cnt; i++) {
        if (cpu[i]) { mpz_set_ui(t, s[i]->a); mpz_powm(s[i]->x, t, s[i]->E, s[i]->N); continue; }
        get_digits(s[i]->x, (uint64_t *)g->X.contents + (size_t)i * p.S, p);
        mpz_invert(t, M1, s[i]->N); mpz_mul(s[i]->x, s[i]->x, t); mpz_mod(s[i]->x, s[i]->x, s[i]->N);
    }
    mpz_clears(M1, t, NULL);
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
        "fold_prove_gpu b [B]          'k n' lines on stdin (n >= 1), B seats per GPU pass (default 64);\n"
        "                              prints 'k n PRIME|composite|undecided seconds' (seconds = batch time / seats)\n"
        "fold_prove_gpu --x b [B]      same input; prints 'k n hex(3^((N-1)/b) mod N)' (for checking against GMP)\n"
        "fold_prove_gpu --bench b n steps [B]   ms per step per seat (B seats k = 3, 5, ...)\n");
    exit(1);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) usage();
        int xmode = !strcmp(argv[1], "--x"), ai = xmode ? 2 : 1;
        Gpu g = {0};
        if (!strcmp(argv[1], "--bench")) {
            if (argc < 5) usage();
            unsigned long b = strtoul(argv[2], 0, 10), n = strtoul(argv[3], 0, 10), st = strtoul(argv[4], 0, 10);
            uint32_t B = argc > 5 ? atoi(argv[5]) : 64; gpu_new(&g, B);
            Seat *s = calloc(B, sizeof *s);
            for (uint32_t i = 0; i < B; i++) seat_init(&s[i], b, 3 + 2 * i, n);
            gpu_size(&g, pick(mpz_sizeinbase(s[B - 1].N, 2), 3)); for (uint32_t i = 0; i < B; i++) ((uint64_t *)g.AS.contents)[i] = 3;
            g.mask = mkbuf(&g, (st + 2) * 8); g.maskcap = st + 2; memset(g.mask.contents, 0x55, (st + 2) * 8);
            gpu_run(&g, B, 2);
            double t = now(); gpu_run(&g, B, st); double ms = (now() - t) / st * 1e3;
            printf("b=%lu n=%lu bits=%zu ntt=2^%u digit=%u J=%u B=%u  %.4f ms/step = %.5f ms/step/seat  -> %.1f s/seat for the full power\n",
                   b, n, mpz_sizeinbase(s[B - 1].N, 2), g.p.ls, g.p.b, g.p.J, B, ms, ms / B, ms / B * mpz_sizeinbase(s[B - 1].E, 2) / 1e3);
            return 0;
        }
        if (argc <= ai) usage();
        unsigned long b = strtoul(argv[ai], 0, 10), ps[16]; int np = 0;
        uint32_t B = argc > ai + 1 ? atoi(argv[ai + 1]) : 64; if (b < 2 || B < 1 || B > 64) usage();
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
