// fold_prove: deterministic proof for seats N = k*b^n + 1 left after the landings.
// Pocklington (1914): F = b^n divides N-1 and F > sqrt(N) (k < b^n). If for every prime p | b
// some a has a^(N-1) = 1 and gcd(a^((N-1)/p) - 1, N) = 1, then N is prime.
// One big power x = a^((N-1)/b); then a^(N-1) = x^b and a^((N-1)/p) = x^(b/p) are tiny extra work.
// If x^b != 1 for any a, N is composite (Fermat).
//
// usage: fold_prove b < "k n" lines     prints "k n PRIME|composite|undecided seconds"
// build: cc -O3 -o fold_prove fold_prove.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
#include <stdio.h>
#include <stdlib.h>
#include <gmp.h>
#include <time.h>

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s b < kn-lines\n", argv[0]); return 1; }
    unsigned long b = strtoul(argv[1], 0, 10), ps[16]; int np = 0;
    for (unsigned long t = b, p = 2; t > 1; p++) if (t % p == 0) { ps[np++] = p; while (t % p == 0) t /= p; }
    unsigned long k, n;
    mpz_t N, E, x, y, g;
    mpz_inits(N, E, x, y, g, NULL);
    while (scanf("%lu %lu", &k, &n) == 2) {
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        mpz_ui_pow_ui(E, b, n - 1); mpz_mul_ui(E, E, k);            // E = (N-1)/b = k*b^(n-1)
        mpz_mul_ui(N, E, b); mpz_add_ui(N, N, 1);                   // N = k*b^n + 1
        const char *verdict = "undecided";
        int need = (1 << np) - 1;
        mpz_ui_pow_ui(g, b, n); if (mpz_cmp_ui(g, k) <= 0) need = -2;   // Pocklington needs b^n > k                                   // primes p | b still without a witness
        for (unsigned long a = 3; a < 200 && need > 0; a++) {
            if (mpz_gcd_ui(NULL, N, a) != 1) continue;
            mpz_set_ui(x, a); mpz_powm(x, x, E, N);                 // the one big power
            mpz_powm_ui(y, x, b, N);
            if (mpz_cmp_ui(y, 1) != 0) { verdict = "composite"; need = -1; break; }
            for (int i = 0; i < np; i++) if (need & (1 << i)) {
                mpz_powm_ui(y, x, b / ps[i], N); mpz_sub_ui(y, y, 1); mpz_gcd(g, y, N);
                if (mpz_cmp_ui(g, 1) == 0) need &= ~(1 << i);
            }
        }
        if (need == 0) verdict = "PRIME";
        clock_gettime(CLOCK_MONOTONIC, &t1);
        printf("%lu %lu %s %.1f\n", k, n, verdict, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9);
        fflush(stdout);
    }
    return 0;
}
