// fold_landings: throw away every seat N = k*b^n + 1 that a small block q lands on.
// Block q lands on seat (k, n) when k*b^n = -1 mod q, i.e. b^n = -(1/k) mod q.
// For each q, every n in [nmin, nmax] for every k is read at once with baby/giant steps
// (Shanks 1971), so the cost per block is about 2*sqrt(K*L), not K*L.
// Survivors (no block <= Q lands on them) go to the proof.
//
// usage: fold_landings b kfile nmin nmax Q threads out_survivors [Qfrom survivors_in]
//   with Qfrom + survivors_in: lay only blocks Qfrom < q <= Q on seats still in survivors_in (deepen a pass)
// build: cc -O3 -o fold_landings_fast fold_landings_fast.c -lpthread
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

typedef uint64_t u64; typedef uint32_t u32;
static u64 B, NMIN, NMAX, QMAX, QFROM; static int K; static u64 *KS; static u64 L;
static u32 *small; static int nsmall;            // primes up to sqrt(QMAX), for making the prime list
static _Atomic u64 next_seg; static const u64 SEG = 1 << 20;
static uint8_t *gone;                             // gone[k*L + (n-NMIN)] = 1 when a block landed
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic u64 blocks_done;

// v1.1: Montgomery form per block (values held as x*2^64 mod q), no 128-bit division in the hot loops.
// Same map x -> x*2^64 is one-to-one, so every landing found is the same as v1.0 (byte-identical output).
static _Thread_local u64 QI, ONE, R2;              // 1/q mod 2^64, 2^64 mod q, 2^128 mod q
static inline u64 mulm(u64 a, u64 b, u64 q) {      // a*b/2^64 mod q
    __uint128_t t = (__uint128_t)a * b; u64 mu = (u64)t * QI, ph = (u64)(((__uint128_t)mu * q) >> 64), hi = (u64)(t >> 64);
    return hi >= ph ? hi - ph : hi - ph + q;
}
static void mont_setup(u64 q) {
    u64 x = q; for (int i = 0; i < 5; i++) x *= 2 - q * x; QI = x;
    ONE = (0 - q) % q; R2 = (u64)(((__uint128_t)ONE * ONE) % q);
}
static inline u64 tom(u64 a, u64 q) { return mulm(a % q, R2, q); }
static u64 powm(u64 a, u64 e, u64 q) { u64 r = ONE; while (e) { if (e & 1) r = mulm(r, a, q); a = mulm(a, a, q); e >>= 1; } return r; }
static u64 inv(u64 a, u64 q) { return powm(a, q - 2, q); }   // q prime

typedef struct { u64 *key; u32 *val, *stamp; u32 mask, gen; uint8_t *mine; } ctx;

static inline void put(ctx *c, u64 k, u32 v) {
    u32 h = (u32)((k * 0x9E3779B97F4A7C15ull) >> 32) & c->mask;
    while (c->stamp[h] == c->gen) { if (c->key[h] == k) return; h = (h + 1) & c->mask; }   // keep smallest j
    c->stamp[h] = c->gen; c->key[h] = k; c->val[h] = v;
}
static inline int get(ctx *c, u64 k, u32 *v) {
    u32 h = (u32)((k * 0x9E3779B97F4A7C15ull) >> 32) & c->mask;
    while (c->stamp[h] == c->gen) { if (c->key[h] == k) { *v = c->val[h]; return 1; } h = (h + 1) & c->mask; }
    return 0;
}

static void one_block(ctx *c, u64 q, u64 m, u64 *h) {
    if (B % q == 0) return;                           // q divides b: N = 1 mod q, never lands
    mont_setup(q); u64 g = tom(B, q);
    c->gen++;
    u64 x = ONE, order = 0;
    for (u64 j = 0; j < m; j++) {                     // baby steps g^j
        if (j > 0 && x == ONE) { order = j; break; }
        put(c, x, (u32)j); x = mulm(x, g, q);
    }
    u64 *pre = h + K, acc = ONE;                        // batch inverse of every k mod q
    for (int i = 0; i < K; i++) { u64 kq = tom(KS[i], q); pre[i] = acc; if (kq) acc = mulm(acc, kq, q); }
    u64 ia = inv(acc, q);
    for (int i = K - 1; i >= 0; i--) {
        u64 kq = tom(KS[i], q);
        if (kq == 0) { h[i] = UINT64_MAX; continue; } // q divides k: never lands
        u64 ik = mulm(ia, pre[i], q); ia = mulm(ia, kq, q);
        h[i] = (q - ik) % q;                          // target value of b^n: -(1/k)
    }
    if (order) {                                      // small order: b^n cycles with period `order`
        for (int i = 0; i < K; i++) {
            u32 j; if (h[i] == UINT64_MAX || !get(c, h[i], &j)) continue;
            u64 first = NMIN + ((j + order - NMIN % order) % order);
            for (u64 n = first; n <= NMAX; n += order) c->mine[(u64)i * L + (n - NMIN)] = 1;
        }
        return;
    }
    u64 gm_inv = inv(powm(g, m, q), q), g0_inv = inv(powm(g, NMIN, q), q);
    for (int i = 0; i < K; i++) if (h[i] != UINT64_MAX) h[i] = mulm(h[i], g0_inv, q);
    for (u64 base = 0; base < L; base += m) {        // giant steps: window [NMIN+base, NMIN+base+m)
        for (int i = 0; i < K; i++) {
            if (h[i] == UINT64_MAX) continue;
            u32 j; if (get(c, h[i], &j) && base + j < L) c->mine[(u64)i * L + base + j] = 1;
            h[i] = mulm(h[i], gm_inv, q);
        }
    }
}

static void *worker(void *arg) {
    (void)arg;
    // v1.1 tuning (measured 11-29-2026, K=120, L=25,000): fewer baby steps (0.6*sqrt(K*L)) and a sparse table
    // (load <= 1/8) so most giant-step lookups miss on the first probe: 28.0 -> 12.2 CPU-s at Q = 1e7, same output.
    // ponytail: constants tuned for this K*L; re-measure if K or L change a lot.
    u64 m = (u64)ceil(0.6 * sqrt((double)K * (double)L)); if (m > L) m = L; if (m < 1) m = 1;
    u32 tsize = 1; while (tsize < 8 * m) tsize <<= 1;
    ctx c = { calloc(tsize, 8), calloc(tsize, 4), calloc(tsize, 4), tsize - 1, 0, calloc((size_t)K * L, 1) };
    u64 *h = malloc(sizeof(u64) * 2 * K);
    uint8_t *comp = malloc(SEG);
    for (;;) {
        u64 lo = atomic_fetch_add(&next_seg, SEG); if (lo > QMAX) break;
        u64 hi = lo + SEG; if (hi > QMAX + 1) hi = QMAX + 1;
        memset(comp, 0, SEG);                          // mark composites in [lo, hi) to list the primes there
        for (int s = 0; s < nsmall; s++) {
            u64 p = small[s]; if (p * p >= hi) break;
            u64 st = (lo + p - 1) / p * p; if (st < p * p) st = p * p;
            for (u64 v = st; v < hi; v += p) comp[v - lo] = 1;
        }
        u64 cnt = 0;
        for (u64 v = lo < 3 ? 3 : lo; v < hi; v++) if (!comp[v - lo] && (v & 1) && v > QFROM) { one_block(&c, v, m, h); cnt++; }
        atomic_fetch_add(&blocks_done, cnt);
    }
    pthread_mutex_lock(&mu);
    for (u64 t = 0; t < (u64)K * L; t++) gone[t] |= c.mine[t];
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 8 && argc != 10) { fprintf(stderr, "usage: %s b kfile nmin nmax Q threads out [Qfrom survivors_in]\n", argv[0]); return 1; }
    B = strtoull(argv[1], 0, 10); NMIN = strtoull(argv[3], 0, 10); NMAX = strtoull(argv[4], 0, 10);
    QMAX = strtoull(argv[5], 0, 10); int T = atoi(argv[6]); L = NMAX - NMIN + 1;
    FILE *f = fopen(argv[2], "r"); KS = malloc(sizeof(u64) * 100000); u64 kv;
    while (fscanf(f, "%llu", &kv) == 1) KS[K++] = kv; fclose(f);
    u64 r = (u64)sqrt((double)QMAX) + 2; uint8_t *cm = calloc(r + 1, 1); small = malloc(sizeof(u32) * (r + 1));
    for (u64 i = 2; i <= r; i++) if (!cm[i]) { small[nsmall++] = (u32)i; for (u64 j = i * i; j <= r; j += i) cm[j] = 1; }
    gone = calloc((size_t)K * L, 1);
    if (argc == 10) {                                  // deepen: only seats still in survivors_in are open
        QFROM = strtoull(argv[8], 0, 10); memset(gone, 1, (size_t)K * L);
        FILE *g = fopen(argv[9], "r"); u64 sk, sn;
        while (fscanf(g, "%llu %llu", &sk, &sn) == 2) for (int i = 0; i < K; i++)
            if (KS[i] == sk && sn >= NMIN && sn <= NMAX) gone[(u64)i * L + (sn - NMIN)] = 0;
        fclose(g);
        atomic_store(&next_seg, QFROM / SEG * SEG);
    }
    pthread_t th[256]; for (int t = 0; t < T; t++) pthread_create(&th[t], 0, worker, 0);
    for (int t = 0; t < T; t++) pthread_join(th[t], 0);
    FILE *o = fopen(argv[7], "w"); u64 left = 0;
    for (u64 n = NMIN; n <= NMAX; n++) for (int i = 0; i < K; i++) if (!gone[(u64)i * L + (n - NMIN)]) { fprintf(o, "%llu %llu\n", KS[i], n); left++; }
    fclose(o);
    printf("b=%llu k=%d n=%llu..%llu blocks<=%llu: %llu blocks read, %llu of %llu seats left\n",
           B, K, NMIN, NMAX, QMAX, (u64)blocks_done, left, (u64)K * L);
    return 0;
}
