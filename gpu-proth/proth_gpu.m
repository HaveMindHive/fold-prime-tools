// proth_gpu v5.2: Proth test for N = k*2^n + 1 on Apple Silicon GPU (Metal), whole squaring loop on the GPU.
// Squaring = NTTs over 31-bit primes with 32-bit Montgomery multiplication, P1 = 15*2^27 + 1, P2 = 127*2^24 + 1 and
// (v5.2) P3 = 63*2^25 + 1. Two layouts, picked per n by bytes per squaring (NP*S planes of 4-byte values per seat):
//   mode A (NP = 2, G = 1): the v5.1 layout. Two residue planes, transform digit = one b-bit digit (b = 16..23).
//   mode B (NP = 3, G = 2): three residue planes, transform digit D = d0 + d1*2^b = TWO b-bit digits (32..46 bits).
// The pick is the smaller NP*S (3*S_B < 2*S_A means B moves fewer bytes); PROTH_PLANES=2|3 forces a mode (testing).
// The strand reduction always works on b-bit digits (same code as v5.1); in mode B the carry kernel splits each
// recombined product coefficient into b-bit pieces first, and joins output digits in pairs at the end.
//
// EXACTNESS (v5.2). Digits d_j of y are in [-16, 2^b + 16] (range-checked on every squaring, exit 3 otherwise).
//   Mode A: as v5.1. D = 2^b + 16, |c_i| <= L*D^2 < S*D^2, pick() requires S*D^2 < P1*P2/2 (2^60.896).
//   Mode B: y has L b-bit digits = Lt = ceil(L/2) transform digits D_J = d_2J + d_(2J+1)*2^b, each with
//     -16*(2^b+1) <= D_J <= (2^b+16) + (2^b+16)*2^b = (2^b+16)(2^b+1) =: DB, so |D_J| <= DB.
//     c_i = sum_J D_J D_(i-J) has at most Lt nonzero terms, so |c_i| <= Lt*DB^2. pick() requires 2*Lt*DB^2 < M = P1*P2*P3
//     (about 2^92.873; checked in 128-bit integers). No wrap: S >= 2*Lt + 4 (product has 2*Lt - 1 coefficients).
//   Each field is exact (2^ls divides P - 1 for ls <= 24, all three primes), so the transform gives c_i mod each P.
//   Recombination (residues to one integer, exact): x1 = c mod P1, x2 = c mod P2, x3 = c mod P3;
//     h2 = (x2 - x1) * P1^-1 mod P2, v12 = x1 + P1*h2 in [0, P1*P2), v12 = c mod P1*P2;
//     h3 = (x3 - v12) * (P1*P2)^-1 mod P3, v = v12 + P1*P2*h3 in [0, M), v = c mod M (128-bit integer arithmetic).
//     Since |c| < M/2: c = v, or v - M when v > M/2.
//   Mode B splits c (signed, |c| < 2^92) into pieces c = p0 + p1*2^b + p2*2^2b + p3*2^3b + p4*2^4b with p0..p3 in [0, 2^b)
//     and p4 = c >> 4b (signed, |p4| < 2^28 since b >= 16). Coefficient i sits at bit 2*b*i, so piece u lands on
//     b-bit position 2i + u; the small coefficient at position m is the sum of the pieces landing there (at most 3,
//     so below 3*2^b + 2^28). This is an exact rewrite of z = y^2; the two v5.1 local carry rounds then run unchanged.
//     The highest landing position is 2L (from c_(2Lt-2)), so z digits reach 2L+3: top = 2L + 4 in mode B (2L + 2 in A).
//   Mode B output: D = d0 + d1*2^b goes into each plane as (d0 mod P) + (d1 mod P)*2^b mod P (one Montgomery multiply
//     by 2^b*2^32 mod P). Both modes skip the always-zero upper half of y (v5.0): the first forward stage does not read
//     it, and the carry kernel writes only transform digits 0 .. S/2-1.
// (100k digits, n = 332193: mode B would need 41-bit transform digits for S = 2^14, Lt*DB^2 = 2^95 > M/2, so it is mode A
//  at S = 2^15, b = 21, as v5.1. 10k digits, n = 33220: mode B, S = 2^11, b = 17 (34-bit transform digits): 3*2^11 vs 2*2^12.)
//
// The GPU holds y = x/k (mod N) instead of x. With z = y^2 = A1*2^(2n) + A0*2^n + B and A1 = q*k + rho:
//   k*z = k*B - A0 + q - rho*2^n  (mod N)      [uses k*2^n = -1 twice; same strand reduction as proth_fast.py]
// and k*z = k*(x/k)^2 = x^2/k, which is y for x^2. So every step is digit-parallel except one small
// division (A1 by k). Digits are kept "almost carried" (each in [-16, 2^b + 16]); exact value is kept
// at every step (all identities are exact integer identities), only the digit spelling is loose.
// At the end x = k*y mod N on the CPU (GMP).
// MIT License, see LICENSE. Copyright (c) 2026 the proth-gpu-metal authors.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <gmp.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <stdlib.h>

static const uint32_t PR[3] = { 2013265921u, 2130706433u, 2113929217u };   // P1 = 15*2^27+1, P2 = 127*2^24+1, P3 = 63*2^25+1 (all < 2^31)
static const long double MM = 2013265921.0L * 2130706433.0L;   // P1*P2 (mode A bound)
static uint64_t mulq(uint64_t a, uint64_t b, uint64_t p) { return a * b % p; }   // a, b < 2^31
static uint64_t powq(uint64_t a, uint64_t e, uint64_t p) { uint64_t r = 1; a %= p; while (e) { if (e & 1) r = mulq(r, a, p); a = mulq(a, a, p); e >>= 1; } return r; }

// S = NTT size per seat (2^ls); digits are b bits; n = s*b + r; 2n = s2*b + r2; y lives in digits [0, L); z digits scanned up to top.
typedef struct { uint32_t S, ls, b, n, s, r, s2, r2, L, top, nq, nr, G; } Prm;   // G: b-bit digits per transform digit (v5.2)
enum { KS = 10 };   // per seat in the k buffer: k as 2 words (k < 2^128), then k as 8 b-bit limbs

static NSString *SRC = @R"(
#include <metal_stdlib>
using namespace metal;
constant uint PR[3] = { 2013265921u, 2130706433u, 2113929217u };      // P1, P2, P3
constant uint PI[3] = { 2281701377u, 2164260865u, 2181038081u };      // P^-1 mod 2^32 (Montgomery), checked on the host
constant uint U21 = 608773230u;                          // P1^-1 * 2^32 mod P2 (Montgomery form of P1^-1), checked on the host
constant uint U31 = 1915798285u;                         // P1 * 2^32 mod P3 (mm(h, U31) = P1*h mod P3), checked on the host
constant uint U3 = 5376u;                                // (P1*P2)^-1 * 2^32 mod P3, checked on the host
constant ulong MQ = 4289678649214369793UL;               // P1*P2
constant ulong MLO = 0xb51a000175000001UL, MHI = 0x1d4cf000UL, HLO = 0x5a8d0000ba800000UL, HHI = 0xea67800UL;   // M = P1*P2*P3 and M/2 (128-bit), checked on the host
struct Prm { uint S, ls, b, n, s, r, s2, r2, L, top, nq, nr, G; };
// all values in [0, p), p < 2^31, so a + b never overflows 32 bits
inline uint add(uint a, uint b, uint p) { uint s = a + b; return s >= p ? s - p : s; }
inline uint sub(uint a, uint b, uint p) { return a >= b ? a - b : a - b + p; }
// Montgomery: a*b/2^32 mod p, for a*b < p*2^32. m*p = a*b (mod 2^32), so (a*b - m*p)/2^32 = hi - mulhi(m, p) exactly, in (-p, p).
inline uint mm(uint a, uint b, uint p, uint pi) {
    uint lo = a * b, hi = mulhi(a, b), m = lo * pi, mh = mulhi(m, p);
    return hi >= mh ? hi - mh : hi - mh + p;
}
// M levels per pass, elements held in registers. Forward = decimation in frequency (natural in, bit-reversed out),
// levels lh, lh-1, ..., lh-M+1. Inverse = decimation in time (bit-reversed in, natural out), levels lh, ..., lh+M-1.
// a seat holds NP planes of S values (mod P1, P2[, P3]); plane index = (i >> ls) % NP. Twiddles: Montgomery form, S/2 per plane.
template <uint M> kernel void difm(device uint *a [[buffer(0)]], device const uint *tw0 [[buffer(1)]],
                                   constant uint &lh [[buffer(2)]], constant uint &ls [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint l0 = lh - M + 1, q = 1u << l0, j = t & (q - 1), i = ((t >> l0) << (lh + 1)) | j;
    uint pl = (i >> ls) % NP, p = PR[pl], pi = PI[pl]; device const uint *tw = tw0 + (pl << (ls - 1));
    uint x[1 << M];
    uint hz = lh + 1 == ls ? 1u << (M - 1) : 1u << M;      // v5.0: first stage, upper half of y is zero, not read
    for (uint e = 0; e < (1u << M); e++) x[e] = e < hz ? a[i + e * q] : 0;
    for (uint d = 0; d < M; d++) {
        uint L = lh - d, hh = 1u << (M - 1 - d);
        for (uint e = 0; e < (1u << M); e++) if (!(e & hh)) {
            uint u = x[e], v = x[e + hh];
            x[e] = add(u, v, p); x[e + hh] = mm(sub(u, v, p), tw[(j + (e & (hh - 1)) * q) << (ls - 1 - L)], p, pi);
        }
    }
    for (uint e = 0; e < (1u << M); e++) a[i + e * q] = x[e];
}
template <uint M> kernel void ditm(device uint *a [[buffer(0)]], device const uint *tw0 [[buffer(1)]],
                                   constant uint &lh [[buffer(2)]], constant uint &ls [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint l0 = lh, q = 1u << l0, j = t & (q - 1), i = ((t >> l0) << (l0 + M)) | j;
    uint pl = (i >> ls) % NP, p = PR[pl], pi = PI[pl]; device const uint *tw = tw0 + (pl << (ls - 1));
    uint x[1 << M];
    for (uint e = 0; e < (1u << M); e++) x[e] = a[i + e * q];
    for (uint d = 0; d < M; d++) {
        uint L = l0 + d, hh = 1u << d;
        for (uint e = 0; e < (1u << M); e++) if (!(e & hh)) {
            uint u = x[e], v = mm(x[e + hh], tw[(j + (e & (hh - 1)) * q) << (ls - 1 - L)], p, pi);
            x[e] = add(u, v, p); x[e + hh] = sub(u, v, p);
        }
    }
    for (uint e = 0; e < (1u << M); e++) a[i + e * q] = x[e];
}
#define INST(K, M) template [[host_name(#K #M)]] kernel void K<M>(device uint *, device const uint *, constant uint &, constant uint &, uint);
INST(difm, 1) INST(difm, 2) INST(difm, 3) INST(difm, 4) INST(difm, 5) INST(ditm, 1) INST(ditm, 2) INST(ditm, 3) INST(ditm, 4) INST(ditm, 5)
// one tile of T = 2^lt of BOTH planes of a seat: forward levels lt-1..0, square (times 1/S), inverse levels 0..lt-1,
// all in threadgroup memory (both planes in one threadgroup: half the barriers of one plane per threadgroup).
// inv[pl] = (1/S) * 2^64 mod p in Montgomery use: mm(mm(x, x), inv) = x^2 / S (mod p)
kernel void tile_square(device uint *a [[buffer(0)]], device const uint *tw0 [[buffer(1)]], device const uint *itw0 [[buffer(2)]],
                        constant uint &lt [[buffer(3)]], constant uint &ls [[buffer(4)]], constant uint *inv [[buffer(5)]],
                        uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]], uint nt [[threads_per_threadgroup]]) {
    threadgroup uint s[NP * TILE];
    uint T = 1u << lt, S = 1u << ls, per = S >> lt, H = T / 2;
    device uint *b = a + (ulong)(g / per) * NP * S + (g % per) * T;    // plane pl tile at b + pl*S
    for (uint e = t; e < NP * T; e += nt) { uint u = e & (T - 1); s[e] = (lt == ls && u >= H) ? 0 : b[(e >> lt) * S + u]; }   // v5.0: one-tile transform, upper half zero
    for (int lh = (int)lt - 1; lh >= 0; lh--) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = t; w < NP * H; w += nt) {
            uint pl = w >> (lt - 1), u = w & (H - 1), p = PR[pl], pi = PI[pl];
            uint h = 1u << lh, j = u & (h - 1), i = pl * T + (((u >> lh) << (lh + 1)) | j);
            uint x = s[i], y = s[i + h];
            s[i] = add(x, y, p); s[i + h] = mm(sub(x, y, p), tw0[(pl << (ls - 1)) + (j << (ls - 1 - lh))], p, pi);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < NP * T; e += nt) { uint pl = e >> lt, p = PR[pl], pi = PI[pl], x = s[e]; s[e] = mm(mm(x, x, p, pi), inv[pl], p, pi); }
    for (uint lh = 0; lh < lt; lh++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = t; w < NP * H; w += nt) {
            uint pl = w >> (lt - 1), u = w & (H - 1), p = PR[pl], pi = PI[pl];
            uint h = 1u << lh, j = u & (h - 1), i = pl * T + (((u >> lh) << (lh + 1)) | j);
            uint x = s[i], y = mm(s[i + h], itw0[(pl << (ls - 1)) + (j << (ls - 1 - lh))], p, pi);
            s[i] = add(x, y, p); s[i + h] = sub(x, y, p);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < NP * T; e += nt) b[(e >> lt) * S + (e & (T - 1))] = s[e];
}
// mode A: coefficient i of a seat (planes c[0..S) mod P1, c[S..2S) mod P2), recombined exactly as a signed number (see EXACTNESS)
inline long rc(device const uint *c, int i, uint S) {
    uint x1 = c[i], x2 = c[S + i], d = x2 + PR[1] - x1; if (d >= PR[1]) d -= PR[1];
    ulong v = (ulong)x1 + (ulong)PR[0] * mm(d, U21, PR[1], PI[1]);
    return v > (MQ >> 1) ? (long)v - (long)MQ : (long)v;
}
// two local carry rounds: v = l + m*2^b + h*2^(2b) -> t_j = l_j + m_(j-1) + h_(j-2) -> d_j = (t_j mod 2^b) + (t_(j-1) >> b). Exact.
inline long tdig(long v0, long v1, long v2, uint b) { long M = (1L << b) - 1; return (v0 & M) + ((v1 >> b) & M) + (v2 >> (2 * b)); }
inline long cdig(long v0, long v1, long v2, long v3, uint b) { return (tdig(v0, v1, v2, b) & ((1L << b) - 1)) + (tdig(v1, v2, v3, b) >> b); }
// mode B: coefficient I (three planes) recombined exactly as a signed 128-bit number, split into 5 pieces of b bits (see EXACTNESS)
inline void pieces(device const uint *c, int I, uint S, uint b, thread long *pc) {
    uint x1 = c[I], x2 = c[S + I], x3 = c[2 * S + I], d = x2 + PR[1] - x1; if (d >= PR[1]) d -= PR[1];
    uint h2 = mm(d, U21, PR[1], PI[1]);                                   // (x2 - x1)/P1 mod P2
    ulong v12 = (ulong)x1 + (ulong)PR[0] * h2;                            // c mod P1*P2
    uint h3 = mm(sub(x3, add(x1, mm(h2, U31, PR[2], PI[2]), PR[2]), PR[2]), U3, PR[2], PI[2]);   // (x3 - v12)/(P1*P2) mod P3
    ulong lo = MQ * h3, hi = mulhi(MQ, (ulong)h3); lo += v12; hi += lo < v12;                   // v = v12 + P1*P2*h3 in [0, M)
    if (hi > HHI || (hi == HHI && lo > HLO)) { ulong bw = lo < MLO; lo -= MLO; hi = hi - MHI - bw; }   // v > M/2: c = v - M
    ulong mk = (1UL << b) - 1;
    for (uint u = 0; u < 4; u++) { uint ps = u * b; ulong w = ps >= 64 ? (ulong)((long)hi >> (ps - 64)) : ps ? (lo >> ps) | (hi << (64 - ps)) : lo; pc[u] = (long)(w & mk); }
    pc[4] = (long)hi >> (4 * b - 64);                                     // 4b >= 64
}
// loose digits z(u) .. z(u+R-1) of z = y^2 from a sliding window of coefficients
template <int R> inline void zrun(device const uint *c, int u, thread const Prm &p, thread long *z) {
    long cc[R + 3], tt[R + 1], M = (1L << p.b) - 1;
#if GG == 1
    for (int m = 0; m < R + 3; m++) { int i = u - 3 + m; cc[m] = (i >= 0 && i < (int)p.S) ? rc(c, i, p.S) : 0; }
#else
    // stream coefficients I = base .. last: piece w of I lands on position 2I + w; acc holds positions 2I .. 2I+4,
    // positions 2I and 2I+1 are complete once I is added (later coefficients start at 2I+2)
    long acc[5] = {0, 0, 0, 0, 0}, pc[5];
    for (int I = (u - 7) >> 1; I <= (u + R - 1) >> 1; I++) {
        if (I >= 0 && I < (int)p.S) { pieces(c, I, p.S, p.b, pc); for (int w = 0; w < 5; w++) acc[w] += pc[w]; }
        for (int w = 0; w < 2; w++) { int m = 2 * I + w - (u - 3); if (m >= 0 && m < R + 3) cc[m] = acc[w]; }
        acc[0] = acc[2]; acc[1] = acc[3]; acc[2] = acc[4]; acc[3] = acc[4] = 0;
    }
#endif
    for (int m = 0; m <= R; m++) tt[m] = tdig(cc[m + 2], cc[m + 1], cc[m], p.b);
    for (int m = 0; m < R; m++) z[m] = (tt[m + 1] & M) + (tt[m] >> p.b);
}
// A += (z >> 2n) as 5 words (exact mod 2^320), z digits s2 .. top read in runs of 8
inline void addsh(thread ulong *A, long v, uint sh);
inline void gatherA(device const uint *c, thread const Prm &p, thread ulong *A) {
    for (uint t0 = p.s2; t0 <= p.top; t0 += 8) {
        long z[8]; zrun<8>(c, (int)t0, p, z);
        for (uint e = 0; e < 8 && t0 + e <= p.top; e++) {
            uint t = t0 + e;
            if (t == p.s2) addsh(A, z[e] >> p.r2, 0); else { uint sh = p.b * (t - p.s2) - p.r2; if (sh < 320) addsh(A, z[e], sh); }
        }
    }
}
// v3 multi-word helpers (A1 = z >> 2n held as 5 words, two's complement, exact mod 2^320; k < 2^128)
inline void addsh(thread ulong *A, long v, uint sh) {          // A += v * 2^sh
    uint w = sh >> 6, o = sh & 63; ulong ext = v < 0 ? ~0UL : 0, c = 0;
    ulong x3[3] = { (ulong)v << o, o ? (ulong)(v >> (64 - o)) : ext, ext };
    for (uint i = w; i < 5; i++) { ulong x = i - w < 3 ? x3[i - w] : ext, t = A[i] + x, c1 = t < x; t += c; c1 += t < c; A[i] = t; c = c1; }
}
inline ulong bits64(thread const ulong *w, uint nw, uint pos, ulong ext) {   // 64 bits of w starting at bit pos
    uint i = pos >> 6, o = pos & 63; ulong lo = i < nw ? w[i] : ext, hi = i + 1 < nw ? w[i + 1] : ext;
    return o ? (lo >> o) | (hi << (64 - o)) : lo;
}
// floor division A1 = q*k + rho, 0 <= rho < k. Native 64-bit when it fits (the v2 path), else bit-serial.
inline void divk(thread ulong *A, ulong k0, ulong k1, thread ulong *q, thread ulong *rho) {
    bool fits = A[1] == (ulong)((long)A[0] >> 63) && A[2] == A[1] && A[3] == A[1] && A[4] == A[1];
    if (fits && k1 == 0 && k0 >> 63 == 0) {
        long a = (long)A[0], k = (long)k0, qq = a / k, r = a - qq * k; if (r < 0) { r += k; qq--; }
        ulong e = qq < 0 ? ~0UL : 0; q[0] = (ulong)qq; q[1] = q[2] = q[3] = q[4] = e; rho[0] = (ulong)r; rho[1] = 0; return;
    }
    bool neg = A[4] >> 63; ulong M[5], c = 1;
    for (int i = 0; i < 5; i++) { M[i] = neg ? ~A[i] + c : A[i]; if (neg) c = c && M[i] == 0; q[i] = 0; }
    ulong r0 = 0, r1 = 0, r2 = 0; int top = 4; while (top > 0 && M[top] == 0) top--;
    for (int i = top * 64 + 63; i >= 0; i--) {
        r2 = (r2 << 1) | (r1 >> 63); r1 = (r1 << 1) | (r0 >> 63); r0 = (r0 << 1) | ((M[i >> 6] >> (i & 63)) & 1);
        if (r2 || r1 > k1 || (r1 == k1 && r0 >= k0)) { ulong b0 = r0 < k0; r0 -= k0; ulong b1 = r1 < k1 + b0 || (b0 && k1 == ~0UL); r1 = r1 - k1 - b0; r2 -= b1; q[i >> 6] |= 1UL << (i & 63); }
    }
    if (!neg) { rho[0] = r0; rho[1] = r1; return; }
    bool rz = !(r0 | r1); ulong cc = rz ? 1 : 0;              // q = -(qm + (r != 0)) = ~qm + (r == 0), rho = k - r
    for (int i = 0; i < 5; i++) { ulong t = ~q[i] + cc; cc = cc && t == 0; q[i] = t; }
    if (rz) { rho[0] = rho[1] = 0; } else { ulong b0 = k0 < r0; rho[0] = k0 - r0; rho[1] = k1 - r1 - b0; }
}
// product coefficients (buffer 0) -> carried, reduced digits of y' as field values (buffer 1), 8 digits per thread,
// with a range check on every digit. KD = k limbs of b bits (k*B is a KD-wide digit convolution).
// v4: one Prm per seat (shared S, ls, b; each seat its own n, s, r, s2, r2, L, top, nq, nr), so seats with different n share a pass.
// v5.2: DPT b-bit digits per thread (DPT/GG transform digits); only transform digits 0 .. S/2-1 are written (v5.0: upper half is zero).
// cb[pl] = 2^b * 2^32 mod P (mode B: joins two b-bit digits into one transform digit mod P).
inline uint tof(long d, uint pl) { return d < 0 ? PR[pl] - (uint)(-d) : (uint)d; }   // |d| < P
template <int KD> kernel void carry(device const uint *a [[buffer(0)]], device uint *o [[buffer(1)]], device const Prm *pa [[buffer(2)]],
                  device const ulong *ks [[buffer(3)]], device atomic_uint *err [[buffer(4)]], constant uint *cb [[buffer(5)]], uint g [[thread_position_in_grid]]) {
    uint per = (pa[0].S * GG) / (2 * DPT), seat = g / per; int j0 = (g % per) * DPT; const Prm p = pa[seat];
    device uint *out = o + (ulong)seat * NP * p.S + j0 / GG;   // plane pl at out + pl*S
    if (j0 >= (int)p.L + 3) { for (int e = 0; e < DPT / GG; e++) for (int pl = 0; pl < NP; pl++) out[pl * p.S + e] = 0; return; }
    device const uint *c = a + (ulong)seat * NP * p.S; device const ulong *K = ks + seat * 10; long M = (1L << p.b) - 1, Mr = (1L << p.r) - 1, Mr2 = (1L << p.r2) - 1;
    long zB[DPT + 2 + KD], zA[DPT + 4], v[DPT + 3];
    zrun<DPT + 2 + KD>(c, j0 - 2 - KD, p, zB); zrun<DPT + 4>(c, (int)p.s + j0 - 3, p, zA);
    ulong q[5], rs[3] = {0, 0, 0};
    bool need = KD > 1 && (j0 - 3 < (int)p.nq || (j0 + DPT - 1 >= (int)p.s && j0 - 3 < (int)(p.s + p.nr)));
    if (need) {                                                  // A1 = z >> 2n, then q, rho = divmod(A1, k)
        ulong A[5] = {0, 0, 0, 0, 0}, rho[2];
        gatherA(c, p, A);
        divk(A, K[0], K[1], q, rho);
        rs[0] = rho[0] << p.r; rs[1] = p.r ? (rho[1] << p.r) | (rho[0] >> (64 - p.r)) : rho[1]; rs[2] = p.r ? rho[1] >> (64 - p.r) : 0;   // rho << r
    }
    for (int m = 0; m < DPT + 3; m++) {
        int j = j0 - 3 + m; v[m] = 0;
        if (j < 0 || j >= (int)p.L) continue;
        long w = 0;
        for (int t = 0; t < KD; t++) { int jj = j - t; if (jj >= 0 && jj <= (int)p.s) w += (long)K[2 + t] * (jj < (int)p.s ? zB[m + KD - 1 - t] : (zB[m + KD - 1 - t] & Mr)); }
        long f = 0;
        uint i = p.s + j;                                       // A0 digit j from z digits i, i+1 (bits n .. 2n)
        long zi = i < p.s2 ? zA[m] : (i == p.s2 ? (zA[m] & Mr2) : 0), zi1 = i + 1 < p.s2 ? zA[m + 1] : (i + 1 == p.s2 ? (zA[m + 1] & Mr2) : 0);
        if (i <= p.s2) { f = zi >> p.r; if (i + 1 <= p.s2) f += (zi1 & Mr) << (p.b - p.r); }
        w -= f;
        if (KD == 1 && (j == 0 || j == (int)p.s)) {           // k < 2^28: the v2 path, A1 < 2^61 in one word
            ulong A5[5] = {0, 0, 0, 0, 0}; gatherA(c, p, A5);    // A1 < 2^61: word 0 holds it
            long k = (long)K[0], A1 = (long)A5[0], qq = A1 / k, rho = A1 - qq * k; if (rho < 0) { rho += k; qq--; }
            if (j == 0) w += qq; else w -= rho << p.r;
        }
        if (need) {
            if (j < (int)p.nq) { long d = (long)bits64(q, 5, j * p.b, q[4]); w += j + 1 < (int)p.nq ? (d & M) : d; }   // + q (top digit signed)
            if (j >= (int)p.s && j < (int)(p.s + p.nr)) w -= (long)(bits64(rs, 3, (j - p.s) * p.b, 0) & M);              // - rho*2^n
        }
        v[m] = w;
    }
    long dd[DPT];
    for (int e = 0; e < DPT; e++) {   // digits j >= L+3 come out 0 (their whole window is 0)
        int j = j0 + e; dd[e] = cdig(v[e + 3], v[e + 2], v[e + 1], v[e], p.b);
        if (dd[e] < -16 || dd[e] > (1L << p.b) + 16 || (j >= (int)p.L && dd[e] != 0)) atomic_store_explicit(err, 1u, memory_order_relaxed);
    }
#if GG == 1
    for (int e = 0; e < DPT; e++) for (int pl = 0; pl < NP; pl++) out[pl * p.S + e] = tof(dd[e], pl);
#else
    for (int e = 0; e < DPT / 2; e++) for (int pl = 0; pl < NP; pl++) out[pl * p.S + e] = add(tof(dd[2 * e], pl), mm(tof(dd[2 * e + 1], pl), cb[pl], PR[pl], PI[pl]), PR[pl]);
#endif
}
template [[host_name("carry1")]] kernel void carry<1>(device const uint *, device uint *, device const Prm *, device const ulong *, device atomic_uint *, constant uint *, uint);
template [[host_name("carry2")]] kernel void carry<2>(device const uint *, device uint *, device const Prm *, device const ulong *, device atomic_uint *, constant uint *, uint);
template [[host_name("carry8")]] kernel void carry<8>(device const uint *, device uint *, device const Prm *, device const ulong *, device atomic_uint *, constant uint *, uint);
)";

typedef struct {
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> dif[6], dit[6], tile, carry;
    id<MTLBuffer> bufs[2], tw, itw, ks, err, pb;   // pb: one Prm per seat (v4)   // digits live in bufs[cur]; the carry pass writes the other one
    Prm p; uint32_t lt, mx, B, cur, kd, np, dpt, inv[3], cb[3];   // np: residue planes (2 or 3)
} Gpu;

static id<MTLComputePipelineState> mkpipe(Gpu *g, id<MTLLibrary> lib, NSString *name) {
    NSError *e = nil; id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, e.description.UTF8String); exit(2); }
    return p;
}
static id<MTLBuffer> mkbuf(Gpu *g, uint64_t bytes) {
    id<MTLBuffer> b = [g->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "buffer alloc failed\n"); exit(2); }
    memset(b.contents, 0, bytes); return b;
}

// Digit layout of one seat at digit size b, G digits per transform digit: S >= 2*Lt + 4 with Lt = ceil(L/G)
// (no wrap: y has Lt transform digits, y^2 plus carries fits). S <= 2^24 (2^24 divides P2 - 1).
static Prm lay(uint64_t n, uint32_t b, uint32_t kbits, uint32_t G) {
    Prm p = {0}; p.b = b; p.G = G; p.n = (uint32_t)n; p.s = n / b; p.r = n % b; p.s2 = 2 * n / b; p.r2 = 2 * n % b;
    uint32_t kd = (kbits + b - 1) / b; p.L = p.s + (kd + 4 > 6 ? kd + 4 : 6);   // v2 layout for k < 2^28
    p.nq = (kbits + 2 + b - 1) / b + 1; p.nr = (kbits + p.r + b - 1) / b;              // q digits, (rho << r) digits
    uint64_t Lt = (p.L + G - 1) / G;
    p.ls = 1; while ((1ULL << p.ls) < 2 * Lt + 4) p.ls++;
    p.S = 1u << p.ls; p.top = 2 * p.L + 2 * G;   // highest z digit: 2L+1 (mode A), 2L+3 (mode B), see EXACTNESS
    return p;
}
static int fits(Prm p) {   // coefficient bound (EXACTNESS at the top)
    unsigned __int128 D = (1ULL << p.b) + 16;
    if (p.G == 1) return 2.0L * p.S * (long double)D * (long double)D < MM;                 // mode A: the v5.1 rule
    unsigned __int128 DB = D * ((1ULL << p.b) + 1), M = (unsigned __int128)PR[0] * PR[1] * PR[2];
    return 2 * (unsigned __int128)((p.L + 1) / 2) * DB * DB < M;                          // mode B: 2*Lt*DB^2 < M
}
// Per mode: smallest NTT size S, then smallest b (most headroom). Then the mode with fewer bytes per seat (NP*S).
static Prm pick(uint64_t n, uint32_t kbits) {
    Prm best[2] = {{0}, {0}};
    for (uint32_t G = 1; G <= 2; G++)
        for (uint32_t b = 16; b <= 23; b++) {
            Prm p = lay(n, b, kbits, G);
            if (p.ls > 24 || !fits(p)) continue;
            if (!best[G - 1].S || p.S < best[G - 1].S) best[G - 1] = p;
        }
    const char *f = getenv("PROTH_PLANES"); int force = f ? atoi(f) : 0;   // testing: 2 = mode A, 3 = mode B
    Prm p = force == 2 ? best[0] : force == 3 ? best[1] : !best[1].S || (best[0].S && 2ULL * best[0].S <= 3ULL * best[1].S) ? best[0] : best[1];
    if (!p.S) { fprintf(stderr, "n too large\n"); exit(2); }
    return p;
}

static void gpu_init(Gpu *g, uint64_t n, uint32_t B, uint32_t kbits) {
    if (n < 64 || n > 0x7FFFFFFF) { fprintf(stderr, "need 64 <= n < 2^31\n"); exit(1); }
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) { fprintf(stderr, "no Metal device\n"); exit(2); }
    g->q = [g->dev newCommandQueue]; g->B = B; g->p = pick(n, kbits); g->np = g->p.G == 1 ? 2 : 3; g->kd = kbits <= 28 ? 1 : (kbits + g->p.b - 1) / g->p.b;   // kd = 1: whole k times a digit, as in v2
    uint32_t ls = g->p.ls; uint64_t S = g->p.S;
    // v5.2: largest tile whose NP planes fit threadgroup memory (32 KB: 2^12 in mode A, 2^11 in mode B; the whole transform
    // when it fits, then no register passes at all). Measured on the quiet GPU at n = 332193: tile 2^12 beat 2^10 and 2^11.
    g->lt = ls; while (g->lt > 1 && (4ULL * g->np << g->lt) > g->dev.maxThreadgroupMemoryLength) g->lt--;   // PROTH_TILE overrides for tuning
    if (getenv("PROTH_TILE")) { uint32_t t = atoi(getenv("PROTH_TILE")); if (t >= 1 && t <= 12) g->lt = MIN(ls, t); }
    g->mx = 3; if (getenv("PROTH_LEVELS")) { uint32_t t = atoi(getenv("PROTH_LEVELS")); if (t >= 1 && t <= 5) g->mx = t; }   // levels per register pass; v5.2: 3 (4 and 5 levels, 16 and 32 values per thread, ran slower on the quiet GPU)
    g->dpt = 8; if (getenv("PROTH_DPT")) { uint32_t t = atoi(getenv("PROTH_DPT")); if (t == 4 || t == 8 || t == 16) g->dpt = t; }   // b-bit digits per carry thread
    while (g->dpt > 4 && (uint64_t)g->p.S * g->p.G < 2ULL * g->dpt) g->dpt /= 2;
    NSError *e = nil; id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithFormat:@"#define TILE %u\n#define NP %u\n#define GG %u\n#define DPT %u\n%@", 1u << g->lt, g->np, g->p.G, g->dpt, SRC] options:nil error:&e];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", e.description.UTF8String); exit(2); }
    for (int m = 1; m <= 5; m++) { g->dif[m] = mkpipe(g, lib, [NSString stringWithFormat:@"difm%d", m]); g->dit[m] = mkpipe(g, lib, [NSString stringWithFormat:@"ditm%d", m]); }
    g->tile = mkpipe(g, lib, @"tile_square"); g->carry = mkpipe(g, lib, g->kd == 1 ? @"carry1" : g->kd <= 2 ? @"carry2" : @"carry8");
    uint32_t np = g->np;
    g->bufs[0] = mkbuf(g, S * B * 4 * np); g->bufs[1] = mkbuf(g, S * B * 4 * np); g->cur = 0;
    g->tw = mkbuf(g, S * 2 * np); g->itw = mkbuf(g, S * 2 * np); g->ks = mkbuf(g, B * KS * 8); g->err = mkbuf(g, 4);   // twiddles: S/2 per prime, Montgomery form
    g->pb = mkbuf(g, B * sizeof(Prm)); for (uint32_t q = 0; q < B; q++) ((Prm *)g->pb.contents)[q] = g->p;   // every seat at n unless --mixed sets its own
    const uint32_t PIh[3] = { 2281701377u, 2164260865u, 2181038081u };   // must match PI / U21 / U31 / U3 / M in the kernels
    unsigned __int128 M3 = (unsigned __int128)PR[0] * PR[1] * PR[2];
    if (PR[0] * PIh[0] != 1u || PR[1] * PIh[1] != 1u || PR[2] * PIh[2] != 1u || (uint64_t)608773230u * PR[0] % PR[1] != (1ULL << 32) % PR[1]
        || 1915798285u != ((uint64_t)PR[0] << 32) % PR[2] || (uint64_t)5376u * ((uint64_t)PR[0] * PR[1] % PR[2]) % PR[2] != (1ULL << 32) % PR[2]
        || (uint64_t)(M3 >> 64) != 0x1d4cf000ULL || (uint64_t)M3 != 0xb51a000175000001ULL || (uint64_t)((M3 >> 1) >> 64) != 0xea67800ULL || (uint64_t)(M3 >> 1) != 0x5a8d0000ba800000ULL)
        { fprintf(stderr, "Montgomery constants wrong\n"); exit(2); }
    for (uint32_t pl = 0; pl < np; pl++) {
        uint64_t p = PR[pl], x = 3, Rm = (1ULL << 32) % p;
        while (powq(x, (p - 1) / 2, p) != p - 1) x++;          // a non-residue has the full power of 2 in its order
        uint64_t w = powq(x, (p - 1) >> ls, p), wi = powq(w, p - 2, p);
        if (powq(w, S / 2, p) != p - 1) { fprintf(stderr, "root of unity check failed\n"); exit(2); }
        uint32_t *tw = (uint32_t *)g->tw.contents + pl * S / 2, *itw = (uint32_t *)g->itw.contents + pl * S / 2;
        g->cb[pl] = (uint32_t)mulq(powq(2, g->p.b, p), Rm, p);   // 2^b * 2^32 mod p (mode B digit join)
        uint64_t a = 1, ai = 1;
        for (uint64_t j = 0; j < S / 2; j++) { tw[j] = (uint32_t)mulq(a, Rm, p); itw[j] = (uint32_t)mulq(ai, Rm, p); a = mulq(a, w, p); ai = mulq(ai, wi, p); }
        g->inv[pl] = (uint32_t)mulq(powq(S, p - 2, p), mulq(Rm, Rm, p), p);   // 1/S * 2^64: mm(mm(x, x), inv) = x^2 / S
    }
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void grid(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger n) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n, MIN(256, p.maxTotalThreadsPerThreadgroup)), 1, 1)];
}
static void stage(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, Gpu *g, id<MTLBuffer> tw, uint32_t lh, uint32_t m, uint32_t cnt) {
    [enc setBuffer:g->bufs[g->cur] offset:0 atIndex:0]; [enc setBuffer:tw offset:0 atIndex:1];
    [enc setBytes:&lh length:4 atIndex:2]; [enc setBytes:&g->p.ls length:4 atIndex:3];
    grid(enc, p, (NSUInteger)(g->np * g->p.S >> m) * cnt);   // NP planes per seat
}
// one squaring + reduction of cnt seats, all on the GPU
static void encode_square(Gpu *g, id<MTLComputeCommandEncoder> enc, uint32_t cnt) {
    uint32_t ls = g->p.ls, lt = g->lt, m;
    for (int lh = (int)ls - 1; lh >= (int)lt; lh -= m) { m = MIN(g->mx, lh - lt + 1); stage(enc, g->dif[m], g, g->tw, lh, m, cnt); }
    [enc setComputePipelineState:g->tile]; [enc setBuffer:g->bufs[g->cur] offset:0 atIndex:0]; [enc setBuffer:g->tw offset:0 atIndex:1];
    [enc setBuffer:g->itw offset:0 atIndex:2]; [enc setBytes:&lt length:4 atIndex:3]; [enc setBytes:&ls length:4 atIndex:4]; [enc setBytes:g->inv length:4 * g->np atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((g->p.S >> lt) * cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)g->tile.maxTotalThreadsPerThreadgroup, (NSUInteger)1 << (lt - (lt > 9))), 1, 1)];   // one threadgroup per tile, both planes
    for (uint32_t u = lt; u < ls; u += m) { m = MIN(g->mx, ls - u); stage(enc, g->dit[m], g, g->itw, u, m, cnt); }
    [enc setBuffer:g->bufs[g->cur] offset:0 atIndex:0]; [enc setBuffer:g->bufs[g->cur ^ 1] offset:0 atIndex:1]; [enc setBuffer:g->pb offset:0 atIndex:2];
    [enc setBuffer:g->ks offset:0 atIndex:3]; [enc setBuffer:g->err offset:0 atIndex:4]; [enc setBytes:g->cb length:4 * g->np atIndex:5];
    grid(enc, g->carry, (NSUInteger)(g->p.S * g->p.G / (2 * g->dpt)) * cnt);   // lower half only (v5.0)
    g->cur ^= 1;
}
// m squarings of cnt seats; up to 2 command buffers in flight, CH squarings each
static void gpu_run(Gpu *g, uint32_t cnt, unsigned long m) {
    const unsigned long CH = 256; id<MTLCommandBuffer> prev = nil;
    for (unsigned long done = 0; done < m; ) {
        unsigned long c = MIN(CH, m - done);
        id<MTLCommandBuffer> cb = [g->q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (unsigned long i = 0; i < c; i++) encode_square(g, enc, cnt);
        [enc endEncoding]; [cb commit]; done += c;
        if (prev) { [prev waitUntilCompleted]; if (prev.error) { fprintf(stderr, "GPU error: %s\n", prev.error.description.UTF8String); exit(2); } }
        prev = cb;
    }
    if (prev) { [prev waitUntilCompleted]; if (prev.error) { fprintf(stderr, "GPU error: %s\n", prev.error.description.UTF8String); exit(2); } }
    if (*(uint32_t *)g->err.contents) { fprintf(stderr, "digit range check failed: result not trusted\n"); exit(3); }
}

typedef struct { mpz_t N, x, k; unsigned long n, base; int square; } Seat;

static void seat_start(Seat *s, const char *k, unsigned long n) {
    mpz_inits(s->N, s->x, s->k, NULL); s->n = n; s->base = 0;
    if (mpz_set_str(s->k, k, 10) || mpz_sgn(s->k) <= 0 || mpz_even_p(s->k) || mpz_sizeinbase(s->k, 2) > 128 || mpz_sizeinbase(s->k, 2) > n) {
        fprintf(stderr, "need odd k < 2^128 and k < 2^n (got k=%s n=%lu)\n", k, n); exit(1); }
    mpz_mul_2exp(s->N, s->k, n); mpz_add_ui(s->N, s->N, 1);
    s->square = mpz_perfect_square_p(s->N);           // no base with Jacobi -1 exists: not prime
    if (s->square) { mpz_set_ui(s->x, 1); return; }
    mpz_t A; mpz_init_set_ui(A, 3);                   // same base choice as proth_fast.py
    while (mpz_jacobi(A, s->N) != -1) mpz_nextprime(A, A);
    s->base = mpz_get_ui(A); mpz_powm(s->x, A, s->k, s->N); mpz_clear(A);
}
static void seat_end(Seat *s) { mpz_clears(s->N, s->x, s->k, NULL); }

// load x of each seat as y = x/k mod N, in b-bit digits
static void load(Gpu *g, Seat *s, uint32_t cnt) {
    Prm p = g->p; uint32_t *A = g->bufs[g->cur].contents; uint64_t *K = g->ks.contents; int64_t M = (1LL << p.b) - 1;
    uint32_t bt = p.G * p.b, Lt = (p.L + p.G - 1) / p.G; uint64_t Mt = (1ULL << bt) - 1;   // transform digits of bt bits
    memset(A, 0, (size_t)p.S * g->B * 4 * g->np); *(uint32_t *)g->err.contents = 0;
    mpz_t y, kk; mpz_inits(y, kk, NULL);
    for (uint32_t q = 0; q < cnt; q++) {
        uint64_t *kq = K + (size_t)q * KS; memset(kq, 0, KS * 8); mpz_export(kq, NULL, -1, 8, 0, 0, s[q].k);   // k words
        for (int t = 0; t < 8; t++) { mpz_tdiv_q_2exp(kk, s[q].k, (mp_bitcnt_t)t * p.b); kq[2 + t] = g->kd == 1 ? (t ? 0 : mpz_get_ui(s[q].k)) : mpz_getlimbn(kk, 0) & M; }   // k limbs
        if (!mpz_invert(y, s[q].k, s[q].N)) { fprintf(stderr, "k not invertible\n"); exit(2); }
        mpz_mul(y, y, s[q].x); mpz_mod(y, y, s[q].N);
        const mp_limb_t *l = mpz_limbs_read(y); size_t nl = mpz_size(y); uint32_t *a = A + (size_t)q * g->np * p.S;
        for (uint32_t j = 0; j < Lt; j++) {
            uint64_t bit = (uint64_t)j * bt, w = bit / 64, o = bit % 64, v = 0;
            if (w < nl) v = l[w] >> o;
            if (o && w + 1 < nl) v |= l[w + 1] << (64 - o);
            for (uint32_t pl = 0; pl < g->np; pl++) a[pl * p.S + j] = (uint32_t)((v & Mt) % PR[pl]);
        }
    }
    for (uint32_t q = cnt; q < g->B; q++) { memset(K + (size_t)q * KS, 0, KS * 8); K[q * KS] = K[q * KS + 2] = 1; }   // unused seats: k = 1, all-zero digits stay zero
    mpz_clears(y, kk, NULL);
}
// read y back (carry the loose digits on the CPU once), x = k*y mod N
static void unload(Gpu *g, Seat *s, uint32_t q) {
    Prm p = g->p; const uint32_t *a = (const uint32_t *)g->bufs[g->cur].contents + (size_t)q * g->np * p.S; int64_t c = 0;
    uint32_t bt = p.G * p.b, Lt = (p.L + p.G - 1) / p.G; int64_t M = (1LL << bt) - 1, M12 = (int64_t)PR[0] * PR[1];
    uint64_t i1 = powq(PR[0], PR[1] - 2, PR[1]);   // P1^-1 mod P2
    size_t nl = ((size_t)Lt * bt + 63) / 64 + 1; mp_limb_t *l = mpz_limbs_write(s->x, nl); memset(l, 0, nl * 8);
    for (uint32_t j = 0; j < Lt; j++) {   // transform digit from planes P1, P2 (|D| < 2^48 < P1*P2/2), then carry
        uint64_t x1 = a[j], x2 = a[p.S + j], h = mulq((x2 + PR[1] - x1 % PR[1]) % PR[1], i1, PR[1]);
        int64_t d = (int64_t)(x1 + PR[0] * h); if (d > M12 / 2) d -= M12;
        int64_t v = d + c; uint64_t e = v & M; c = v >> bt;
        uint64_t bit = (uint64_t)j * bt, w = bit / 64, o = bit % 64;
        l[w] |= e << o; if (o && o + bt > 64) l[w + 1] |= e >> (64 - o);
    }
    mpz_limbs_finish(s->x, nl);
    mpz_t t; mpz_init_set_si(t, c); mpz_mul_2exp(t, t, (mp_bitcnt_t)Lt * bt); mpz_add(s->x, s->x, t); mpz_clear(t);
    mpz_mul(s->x, s->x, s->k); mpz_mod(s->x, s->x, s->N);
}

// Proth test on cnt seats sharing one n: a^(k*2^(n-1)) == -1 mod N  <=>  N prime
static void proth_many(Gpu *g, char **ks, uint32_t cnt, unsigned long n) {
    Seat s[cnt]; double t = now();
    for (uint32_t i = 0; i < cnt; i++) seat_start(&s[i], ks[i], n);
    load(g, s, cnt); gpu_run(g, cnt, n - 1);
    for (uint32_t i = 0; i < cnt; i++) {
        unload(g, &s[i], i); mpz_add_ui(s[i].x, s[i].x, 1);
        gmp_printf("%Zd %lu %s %lu %.3f\n", s[i].k, n, (!s[i].square && !mpz_cmp(s[i].x, s[i].N)) ? "PRIME" : "COMPOSITE", s[i].base, now() - t);
        seat_end(&s[i]);
    }
    fflush(stdout);
}

// v4 --mixed: cnt seats with their own n (sorted ascending) in one GPU pass. The layout (S, b) is the one of the largest n
// (gpu_init); each seat gets its own Prm at that b (smaller n: fewer digits L, still S >= 2L + 4 and the same coefficient bound).
// All seats square together; when the next seat reaches its n-1 squarings the GPU drains, that seat is read out, and the
// pass goes on (finished seats keep squaring harmlessly until the largest n is done).
static void proth_mixed(Gpu *g, char **ks, unsigned long *ns, uint32_t cnt, uint32_t kb) {
    Seat s[cnt]; double t = now(); Prm *pb = g->pb.contents;
    for (uint32_t i = 0; i < cnt; i++) {
        if (ns[i] < 64 || ns[i] > 0x7FFFFFFF) { fprintf(stderr, "need 64 <= n < 2^31 (got n=%lu)\n", ns[i]); exit(1); }
        seat_start(&s[i], ks[i], ns[i]);
        pb[i] = lay(ns[i], g->p.b, kb, g->p.G); pb[i].S = g->p.S; pb[i].ls = g->p.ls;
        if (2ULL * ((pb[i].L + g->p.G - 1) / g->p.G) + 4 > g->p.S) { fprintf(stderr, "mixed layout: n=%lu does not fit\n", ns[i]); exit(2); }
    }
    for (uint32_t i = cnt; i < g->B; i++) pb[i] = pb[0];   // unused seats: k = 1, zero digits
    load(g, s, cnt); unsigned long done = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        if (ns[i] - 1 > done) { gpu_run(g, cnt, ns[i] - 1 - done); done = ns[i] - 1; }
        unload(g, &s[i], i); mpz_add_ui(s[i].x, s[i].x, 1);
        gmp_printf("%Zd %lu %s %lu %.3f\n", s[i].k, ns[i], (!s[i].square && !mpz_cmp(s[i].x, s[i].N)) ? "PRIME" : "COMPOSITE", s[i].base, now() - t);
        seat_end(&s[i]); fflush(stdout);
    }
}
typedef struct { char *k; unsigned long n; } KN;
static int kn_cmp(const void *a, const void *b) { unsigned long x = ((const KN *)a)->n, y = ((const KN *)b)->n; return (x > y) - (x < y); }

static void usage(void) {
    fprintf(stderr,
        "proth_gpu k n                     one seat: prints 'k n PRIME|COMPOSITE base seconds'\n"
        "proth_gpu --batch n [B]           k values on stdin (odd, k < 2^128 and k < 2^n), B seats per GPU pass (default 64), one line per k\n"
        "proth_gpu --mixed [B]             lines 'k n' on stdin, any n; seats sorted by n, grouped by transform size, B seats per GPU pass\n"
        "proth_gpu --residue k n m         start a^k mod N, square m times mod N on the GPU, print hex residue\n"
        "proth_gpu --bench n iters [B]     ms per squaring: GPU with B seats (default 64) vs GMP on one CPU core\n");
    exit(1);
}

static uint32_t kbits(char **ks, uint32_t c) {   // largest bit length of the k's (sets digit layout and carry kernel)
    uint32_t mx = 28; mpz_t k; mpz_init(k);
    for (uint32_t i = 0; i < c; i++) if (!mpz_set_str(k, ks[i], 10) && mpz_sizeinbase(k, 2) > mx) mx = (uint32_t)mpz_sizeinbase(k, 2);
    mpz_clear(k); return mx;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc >= 2 && !strcmp(argv[1], "--mixed")) {
            uint32_t B = argc > 2 ? atoi(argv[2]) : 64; if (B < 1) usage();
            uint32_t c = 0, cap = 1024; KN *v = malloc(cap * sizeof *v); char buf[64]; unsigned long n;
            while (scanf("%63s %lu", buf, &n) == 2) { if (c == cap) v = realloc(v, (cap *= 2) * sizeof *v); v[c].k = strdup(buf); v[c++].n = n; }
            if (!c) return 0;
            qsort(v, c, sizeof *v, kn_cmp);
            char **ks = malloc(c * sizeof *ks); unsigned long *ns = malloc(c * sizeof *ns);
            for (uint32_t i = 0; i < c; i++) { ks[i] = v[i].k; ns[i] = v[i].n; }
            uint32_t kb = kbits(ks, c);
            for (uint32_t i = 0; i < c; ) {               // group: consecutive seats with the same transform size
                Prm pi = pick(ns[i], kb); uint32_t j = i;
                while (j < c && pick(ns[j], kb).S == pi.S && pick(ns[j], kb).G == pi.G) j++;   // same transform size and mode
                Gpu g = {0}; gpu_init(&g, ns[j - 1], B, kb);
                for (uint32_t u = i; u < j; u += B) proth_mixed(&g, ks + u, ns + u, MIN(B, j - u), kb);
                i = j;
            }
            return 0;
        }
        if (argc < 3) usage();
        Gpu g = {0};
        if (!strcmp(argv[1], "--batch")) {
            unsigned long n = strtoul(argv[2], 0, 10); uint32_t B = argc > 3 ? atoi(argv[3]) : 64; if (B < 1) usage();
            uint32_t c = 0, cap = 1024; char **ks = malloc(cap * sizeof *ks), buf[64];
            while (scanf("%63s", buf) == 1) { if (c == cap) ks = realloc(ks, (cap *= 2) * sizeof *ks); ks[c++] = strdup(buf); }   // all k first: layout fits the largest
            gpu_init(&g, n, B, kbits(ks, c));
            for (uint32_t i = 0; i < c; i += B) proth_many(&g, ks + i, MIN(B, c - i), n);
        } else if (!strcmp(argv[1], "--residue") && argc == 5) {
            unsigned long n = strtoul(argv[3], 0, 10), m = strtoul(argv[4], 0, 10);
            Seat s; seat_start(&s, argv[2], n); gpu_init(&g, n, 1, kbits(argv + 2, 1));
            load(&g, &s, 1); gpu_run(&g, 1, m); unload(&g, &s, 0);
            gmp_printf("%Zx\n", s.x);
        } else if (!strcmp(argv[1], "--bench") && argc >= 4) {   // optional 5th arg: k0, seats use k0, k0+2, ...
            unsigned long n = strtoul(argv[2], 0, 10), it = strtoul(argv[3], 0, 10); uint32_t B = argc > 4 ? atoi(argv[4]) : 64; if (B < 1) usage();
            mpz_t k0; mpz_init_set_str(k0, argc > 5 ? argv[5] : "3", 10);
            char **ks = malloc(B * sizeof *ks);
            for (uint32_t i = 0; i < B; i++) { ks[i] = mpz_get_str(NULL, 10, k0); mpz_add_ui(k0, k0, 2); }
            gpu_init(&g, n, B, kbits(ks, B));
            Seat *s = malloc(B * sizeof *s);
            for (uint32_t i = 0; i < B; i++) seat_start(&s[i], ks[i], n);
            mpz_t c; mpz_init_set(c, s[0].x);
            load(&g, s, B); gpu_run(&g, B, 2);                  // warm up
            for (int i = 0; i < 2; i++) { mpz_mul(c, c, c); mpz_mod(c, c, s[0].N); }
            double t = now(); gpu_run(&g, B, it); double tg = (now() - t) / it * 1e3;
            t = now(); for (unsigned long i = 0; i < it; i++) { mpz_mul(c, c, c); mpz_mod(c, c, s[0].N); } double tc = (now() - t) / it * 1e3;
            unload(&g, &s[0], 0);
            gmp_printf("n=%lu k0=%Zd ntt=2^%u planes=%u digit=%u bits kd=%u B=%u  GPU %.4f ms/pass = %.5f ms/sq/seat  GMP 1 core %.4f ms/sq  match=%s\n",
                   n, s[0].k, g.p.ls, g.np, g.p.G * g.p.b, g.kd, B, tg, tg / B, tc, mpz_cmp(c, s[0].x) ? "NO" : "yes");
        } else if (argc == 3) {
            unsigned long n = strtoul(argv[2], 0, 10);
            gpu_init(&g, n, 1, kbits(argv + 1, 1)); proth_many(&g, argv + 1, 1, n);
        } else usage();
    }
    return 0;
}
