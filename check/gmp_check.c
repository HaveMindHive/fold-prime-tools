// gmp_check: recompute GPU residues with plain GMP and compare, line by line.
// Input lines "k n hex" as printed by  fold_prove_gpu --x b  (hex = a^((N-1)/b) mod N, N = k*b^n + 1, a = 3).
// usage: gmp_check b [a] < lines     prints each mismatch and a final "checked C, identical I" line; exit 1 on any mismatch
// build: cc -O3 -o gmp_check gmp_check.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s b [a] < 'k n hex' lines\n", argv[0]); return 2; }
    unsigned long b = strtoul(argv[1], 0, 10), a = argc > 2 ? strtoul(argv[2], 0, 10) : 3, k, n;
    static char hex[1 << 22];
    mpz_t N, E, x, g;
    mpz_inits(N, E, x, g, NULL);
    unsigned long checked = 0, same = 0;
    while (scanf("%lu %lu %4194303s", &k, &n, hex) == 3) {
        mpz_ui_pow_ui(E, b, n - 1); mpz_mul_ui(E, E, k);          // E = (N-1)/b
        mpz_mul_ui(N, E, b); mpz_add_ui(N, N, 1);                 // N = k*b^n + 1
        mpz_set_ui(x, a); mpz_powm(x, x, E, N);
        if (mpz_set_str(g, hex, 16) != 0) { printf("%lu %lu bad hex\n", k, n); checked++; continue; }
        checked++;
        if (mpz_cmp(x, g) == 0) same++; else printf("%lu %lu MISMATCH\n", k, n);
        fflush(stdout);
    }
    printf("checked %lu, identical %lu\n", checked, same);
    return checked == same ? 0 : 1;
}
