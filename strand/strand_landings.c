// strand_landings: lay every block 3 <= q <= Q (q prime, Qfrom < q) on the base-2 strand N = k*2^n + 1, n fixed.
// Block q lands on k = k0 = -(2^n)^-1 mod q and on every k = k0 (mod q): one power per block, then the
// landings are written out by stepping q (or, when q > every k, the single landing k0 is read directly).
// usage: strand_landings n Qfrom Q threads kfile_in out   (out = kfile_in minus every k a block landed on; Qfrom = 2 for a fresh pass)
// build: cc -O3 -o strand_landings strand_landings.c -lpthread
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

typedef uint64_t u64; typedef uint32_t u32;
static u64 N, QFROM, QMAX, KMAX; static uint8_t *open_k; static _Atomic uint8_t *hit;
static u32 *small; static int nsmall; static _Atomic u64 next_seg; static const u64 SEG = 1 << 21;

static _Thread_local u64 QI, ONE, R2;               // Montgomery per block, same as fold_landings_v1.1
static inline u64 mulm(u64 a, u64 b, u64 q) {
    __uint128_t t = (__uint128_t)a * b; u64 mu = (u64)t * QI, ph = (u64)(((__uint128_t)mu * q) >> 64), hi = (u64)(t >> 64);
    return hi >= ph ? hi - ph : hi - ph + q;
}
static void mont_setup(u64 q) {
    u64 x = q; for (int i = 0; i < 5; i++) x *= 2 - q * x; QI = x;
    ONE = (0 - q) % q; R2 = (u64)(((__uint128_t)ONE * ONE) % q);
}
static u64 powm(u64 a, u64 e, u64 q) { u64 r = ONE; while (e) { if (e & 1) r = mulm(r, a, q); a = mulm(a, a, q); e >>= 1; } return r; }

static void *worker(void *arg) {
    uint8_t *comp = malloc(SEG);
    for (;;) {
        u64 lo = atomic_fetch_add(&next_seg, SEG); if (lo > QMAX) break;
        u64 hi = lo + SEG; if (hi > QMAX + 1) hi = QMAX + 1;
        memset(comp, 0, SEG);
        for (int s = 1; s < nsmall; s++) {             // odd small primes mark composites in [lo, hi)
            u64 p = small[s]; if (p * p >= hi) break;
            u64 st = (lo + p - 1) / p * p; if (st < p * p) st = p * p; if (!(st & 1)) st += p;
            for (u64 v = st; v < hi; v += 2 * p) comp[v - lo] = 1;
        }
        for (u64 q = (lo | 1); q < hi; q += 2) if (!comp[q - lo] && q > QFROM) {
            mont_setup(q);
            u64 x = powm(mulm((q + 1) / 2, R2, q), N, q);   // (1/2)^n in Montgomery form
            u64 k = q - mulm(x, 1, q);                       // -(2^n)^-1 mod q
            if (q > KMAX) { if (k <= KMAX && open_k[k]) hit[k] = 1; }
            else for (; k <= KMAX; k += q) if (open_k[k]) hit[k] = 1;   // k0 is never 0 mod q, and q < N, so a landing is a proper factor
        }
    }
    free(comp); return NULL;
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s n Qfrom Q threads kfile_in out\n", argv[0]); return 1; }
    N = strtoull(argv[1], 0, 10); QFROM = strtoull(argv[2], 0, 10); QMAX = strtoull(argv[3], 0, 10); int T = atoi(argv[4]);
    FILE *f = fopen(argv[5], "r"); u64 k, *ks = malloc(8 << 20), nk = 0;
    while (fscanf(f, "%llu", &k) == 1) { ks[nk++] = k; if (k > KMAX) KMAX = k; } fclose(f);
    open_k = calloc(KMAX + 1, 1); hit = calloc(KMAX + 1, 1); for (u64 i = 0; i < nk; i++) open_k[ks[i]] = 1;
    u64 r = (u64)sqrt((double)QMAX) + 2; uint8_t *cm = calloc(r + 1, 1); small = malloc(sizeof(u32) * (r + 1));
    for (u64 i = 2; i <= r; i++) if (!cm[i]) { small[nsmall++] = (u32)i; for (u64 j = i * i; j <= r; j += i) cm[j] = 1; }
    atomic_store(&next_seg, QFROM / SEG * SEG);
    pthread_t th[256]; for (int t = 0; t < T; t++) pthread_create(&th[t], 0, worker, 0);
    for (int t = 0; t < T; t++) pthread_join(th[t], 0);
    FILE *o = fopen(argv[6], "w"); u64 left = 0;
    for (u64 i = 0; i < nk; i++) if (!hit[ks[i]]) { fprintf(o, "%llu\n", ks[i]); left++; }
    fclose(o);
    printf("n=%llu blocks %llu..%llu: %llu of %llu k left\n", N, QFROM, QMAX, left, nk);
    return 0;
}
