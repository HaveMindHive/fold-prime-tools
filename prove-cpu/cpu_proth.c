// cpu_proth: Proth proof of N = k*2^n + 1 on one CPU core, strand reduction k*2^n = -1 (mod N).
// usage: cpu_proth n < k-list     prints 'k n PRIME|COMPOSITE base seconds' per k (same line as proth_gpu)
// Base: 3, then next prime until Jacobi(a, N) = -1 (same choice as gpu-proth/proth_gpu).
// build: cc -O3 -o cpu_proth cpu_proth.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <gmp.h>

static void reduce(mpz_t x, const mpz_t N, const mpz_t k, unsigned long n, mpz_t a, mpz_t c, mpz_t d) {
    while (mpz_sgn(x) < 0 || mpz_cmp(x, N) >= 0) {          // x = a*2^n + lo, a = k*c + d -> lo + d*2^n - c
        if (mpz_sgn(x) < 0) { mpz_add(x, x, N); continue; }
        mpz_fdiv_q_2exp(a, x, n); mpz_fdiv_r_2exp(x, x, n);
        mpz_fdiv_qr(c, d, a, k); mpz_mul_2exp(d, d, n); mpz_add(x, x, d); mpz_sub(x, x, c);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s n < k-list\n", argv[0]); return 1; }
    unsigned long n = strtoul(argv[1], 0, 10);
    mpz_t k, N, x, a, c, d, A; mpz_inits(k, N, x, a, c, d, A, NULL);
    char buf[256];
    while (fgets(buf, sizeof buf, stdin)) {
        if (gmp_sscanf(buf, "%Zd", k) != 1) continue;
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        mpz_mul_2exp(N, k, n); mpz_add_ui(N, N, 1);
        int prime = 0; unsigned long base = 0;
        if (!mpz_perfect_square_p(N)) {
            mpz_set_ui(A, 3); while (mpz_jacobi(A, N) != -1) mpz_nextprime(A, A);
            base = mpz_get_ui(A);
            mpz_set_ui(x, 1);                                // x = A^k, then n-1 squarings: A^((N-1)/2)
            for (long i = (long)mpz_sizeinbase(k, 2) - 1; i >= 0; i--) {
                mpz_mul(x, x, x); reduce(x, N, k, n, a, c, d);
                if (mpz_tstbit(k, i)) { mpz_mul_ui(x, x, base); reduce(x, N, k, n, a, c, d); }
            }
            for (unsigned long i = 1; i < n; i++) { mpz_mul(x, x, x); reduce(x, N, k, n, a, c, d); }
            mpz_add_ui(x, x, 1); prime = !mpz_cmp(x, N);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        gmp_printf("%Zd %lu %s %lu %.3f\n", k, n, prime ? "PRIME" : "COMPOSITE", base,
                   (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9);
        fflush(stdout);
    }
    return 0;
}
