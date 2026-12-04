// x = 3^((N-1)/78) mod N with GMP mpz_powm, N = k*78^n+1; prints "k n hex" like --x
#include <gmp.h>
#include <stdio.h>
int main(void) { unsigned long k, n; mpz_t N, E, x, a; mpz_inits(N, E, x, a, NULL);
  while (scanf("%lu %lu", &k, &n) == 2) { mpz_ui_pow_ui(E, 78, n - 1); mpz_mul_ui(E, E, k); mpz_mul_ui(N, E, 78); mpz_add_ui(N, N, 1);
    mpz_set_ui(a, 3); mpz_powm(x, a, E, N); gmp_printf("%lu %lu %Zx\n", k, n, x); fflush(stdout); } return 0; }
