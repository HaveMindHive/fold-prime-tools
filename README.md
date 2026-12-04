# fold-prime-tools

Method and code: Turaq Rayn-McLean.

There is no single formula for the primes pattern. It is a method. Every prime makes its own ripples and has its own formula, and the method is how the pattern is constructed from them. Primes are seated without checking up to the prime: each prime is named from the midpoint. The seat is read from the closures the blocks have already laid, never by dividing the seat.

**The offset number line and the midpoint.** Lay the number line against its mirror at an offset Q, so that n faces Q − n; the middle of the offset, Q/2, is the midpoint. Two neighbouring primes p < q face each other across their midpoint (p + q)/2. A walker leaving p reads, at each x, the seat 2x − p that p faces, from the closures the blocks have already laid, and the first open one is q, reached when the walker stands on the midpoint. From 23: 25 is closed by 5, 27 by 3, and at 26 the walker faces 29, open. 29 is named from the midpoint, 26. The run is in https://github.com/HaveMindHive/mirror-numbers, and its proof for every split, `MidpointSeat.midpoint_seats_next_prime`, is in https://github.com/HaveMindHive/mirror-primes-pattern-lean.

**This repository** carries the same blocks to large seats N = k·b^n + 1. Each pair (k, n) is a seat. A block q writes every seat it lands on before any seat is visited: for each k, none, or exactly the n with n ≡ n₀ (mod ord_q(b)). Block 5 on 78^n + 1: 78 ≡ 3 (mod 5), its order is 4, and 5 lands exactly on n ≡ 2 (mod 4); 78^2 + 1 = 6085 = 5 · 1217. Over the base-78 range n = 100,001 to 125,000, the landings close 2,901,225 of the 3,000,000 seats without visiting them. The 98,775 open seats go to an exact proof (Pocklington for any b, Proth for b = 2), and every PRIME these tools report is proved. 60513·78^101075 + 1 (191,249 digits) is prime.

Written in C with GMP. The GPU kernels are Metal, and each GPU host file (`.m`) is C plus the few Objective-C calls Apple's Metal API needs.

## Seats, landings, proof

**1. Seats.** Fix the base b, the list of k and the range of n. Each pair (k, n) is a seat: one candidate N = k·b^n + 1.

**2. Landings.** A block q (an odd prime) lands on seat (k, n) when q divides k·b^n + 1. If q divides k, or q divides b (with n ≥ 1, as in every range used), it never lands. Otherwise landing means b^n ≡ −k⁻¹ (mod q). Then either q lands on no seat of that k, or it lands on exactly the n with n ≡ n₀ (mod ord_q(b)). So the rule for every block is fixed before any seat is visited, and the open seats are what is left once every block up to the depth Q has written its rule.

- `landings/fold_landings.c` reads the landings for all k at once per q. It builds one table of b^j mod q for j < m, with m ≈ √(K·L) for K values of k and L values of n. Each k then needs one lookup per stretch of m values of n (baby/giant steps, Shanks 1971). When ord_q(b) < m, every landing is written out from n₀ and the period. A block therefore costs about 2√(K·L) operations instead of K·L. `fold_landings_fast.c` gives the same output, using Montgomery arithmetic.
- `strand/strand_landings.c` handles a fixed n with many k (the strand). Block q lands on k ≡ k₀ = −(2^n)⁻¹ (mod q), so one power per block gives every landing.

**3. Proof.** Every open seat goes to a proof, and the answer is exact:
- b = 2, k odd, k < 2^n: Proth (1878). N is prime if and only if a^((N−1)/2) ≡ −1 (mod N) for a base a with Jacobi(a, N) = −1.
- any b with b^n > k: Pocklington (1914), with the factored part F = b^n of N − 1 (F > √N). N is prime when, for every prime p dividing b, some a has a^(N−1) ≡ 1 and gcd(a^((N−1)/p) − 1, N) = 1. A base a coprime to N with a^(N−1) ≢ 1 proves N composite.

The output is PRIME or composite. The Pocklington provers print "undecided" only if b^n ≤ k, or if no base a < 200 completes the proof. Neither has happened in any range reported here. These standard certificates are used on purpose, so anyone can check any result with their own software.

## Programs

| Folder | Program | Usage | Output |
|---|---|---|---|
| `landings/` | `fold_landings.c`, `fold_landings_fast.c` | `fold_landings b kfile nmin nmax Q threads out [Qfrom survivors_in]` | open seats, "k n" per line |
| `strand/` | `strand_landings.c` | `strand_landings n Qfrom Q threads kfile out` (Qfrom = 2 for a fresh pass) | open k |
| `prove-cpu/` | `fold_prove.c` (Pocklington, any b, GMP) | `fold_prove b < "k n" lines` | `k n PRIME\|composite\|undecided seconds` |
| `prove-cpu/` | `cpu_proth.c` (Proth, b = 2, GMP) | `cpu_proth n < k lines` | `k n PRIME\|COMPOSITE base seconds` |
| `gpu-proth/` | `proth_gpu.m` (Proth on the GPU; odd k, k < 2^n, k < 2^128, n ≥ 64) | `proth_gpu --batch n [B] < k lines`, `proth_gpu --mixed [B] < "k n" lines` | `k n PRIME\|COMPOSITE base seconds` |
| `gpu-general-base/` | `fold_prove_gpu.m` (Pocklington, any b, GPU) | `fold_prove_gpu b [B] < "k n" lines` | same as `fold_prove` |
| `gpu-base78/` | `fold_prove_gpu.m` (Pocklington, b = 78, GPU) | `fold_prove_gpu 78 [B] < "k n" lines`, `--x 78 [B]` prints 3^((N−1)/78) mod N | same as `fold_prove` |
| `check/` | `gmp_check.c` | `gmp_check b [a] < "k n hex"` lines from `--x` | mismatches, then a count |
| `check/` | `coverage.c` | `coverage seats_file result_files...` | seats without a verdict, disagreements, PRIMEs |

**The base-78 prover.** It uses the form of N itself. N = K·R + 1 with R = 78^(4J), so N ≡ 1 (mod R), and Montgomery reduction with that R needs no multiply by N or N′. One step is one plain square: 2 transforms of length 2^16, against 7 of length 2^15 in the general-base prover. That is 1.70 to 1.72 times faster per step, measured back to back under the same load.

The prime counter (the wall walk) is a separate repository: https://github.com/HaveMindHive/wall-walk

All three GPU provers range-check every digit on every step, and any failed check stops the run with exit code 3, "result not trusted". Each GPU folder's `NOTES.txt` gives the exactness bounds, the development checks and the timings.

## Checks

One command builds everything and cross-checks it in about a minute: the two landing builds against each other, the strand pass against the first search, every prover against the GMP reference and known primes, residues against GMP, and result-file coverage:

```
sh check/selftest.sh
```

Recorded checks:

- `gpu-base78` against plain GMP (`check/gmp_check.c`): 720 of 720 residues identical (120 k at n = 500–503 and 3000–3001). Development checks: 364/364 verdicts identical to `fold_prove.c`; residues identical to the general-base GPU prover (16/16 at n ≈ 100,100 and at n ≈ 125,000) and to plain GMP (3/3 at each).
- `gpu-proth`: re-proves 480699·2^332193 + 1 and 72821·2^332193 + 1 (100,006 and 100,005 digits). In development checks it matched GMP on 1,740 of 1,740 test runs (about 920 distinct seats, several batch sizes and layouts).
- `strand_landings.c`: for n = 332193 and odd k < 500,000, blocks below 10^9 leave 13,523 of 250,000 k, identical k for k to the first search pass. Both 100K-digit primes are among them.

## Build

macOS on Apple Silicon, Xcode command line tools, Homebrew GMP.

```
cc -O3 -o landings/fold_landings landings/fold_landings.c -lpthread
cc -O3 -o landings/fold_landings_fast landings/fold_landings_fast.c -lpthread
cc -O3 -o strand/strand_landings strand/strand_landings.c -lpthread
cc -O3 -o prove-cpu/fold_prove prove-cpu/fold_prove.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
cc -O3 -o prove-cpu/cpu_proth prove-cpu/cpu_proth.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
cc -O3 -o check/gmp_check check/gmp_check.c -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
cc -O3 -o check/coverage check/coverage.c
sh gpu-proth/build.sh; sh gpu-general-base/build.sh; sh gpu-base78/build.sh
```

## Results: Sierpinski base 78 (Conjectures 'R Us)

Range: all 120 remaining k, n = 100,001 to 125,000. Screening used `fold_landings` to q ≤ 10^11 for n = 100,001–100,999 and `fold_landings_fast` to q ≤ 10^12 for n = 101,000–125,000. The range holds 3,000,000 seats. The landings close 2,901,225 of them without visiting them, and 98,775 stay open (`results/sierp78/seats-n100001-125000.txt`). Only the open seats go to a proof.

Proving the open seats is in progress, in n order. n < 100,646 was tested with `fold_prove.c` and the general-base GPU prover; from 100,646 on, the base-78 prover is used. All verdict files are in `results/sierp78/`. To check coverage:

```
check/coverage results/sierp78/seats-n100001-125000.txt results/sierp78/results-*.txt
```

At publication, every open seat below the n being tested had a verdict, with no disagreements and no undecided.

- **60513·78^101075 + 1 (191,249 digits) is prime.** It was proven three ways with separate code: `gpu-base78`, `gpu-general-base` (4,685 s) and `prove-cpu/fold_prove.c` (plain GMP, 3 h 49 min). factordb id 1100000015430660559. k = 60513 is then retired from the run, as usual once a k has a prime.

## Lean

The statements above are machine-checked in Lean 4 with Mathlib (`lean/`). Zero `sorry`, no `native_decide`; `#print axioms` for every theorem shows only `propext`, `Classical.choice`, `Quot.sound`.

| README statement | Lean theorem (namespace `FoldPrimeTools`) |
|---|---|
| "If q divides k, or q divides b (with n ≥ 1, as in every range used), it never lands." | `landing_never` |
| "Otherwise landing means b^n ≡ −k⁻¹ (mod q)." (needs only q ∤ k) | `landing_iff` |
| "either q lands on no seat of that k, or it lands on exactly the n with n ≡ n₀ (mod ord_q(b))" | `landing_set` |
| The strand: "Block q lands on k ≡ k₀ = −(2^n)⁻¹ (mod q)" | `strand_landing` |
| Pocklington with F = b^n > k: "N is prime when, for every prime p dividing b, some a has a^(N−1) ≡ 1 and gcd(a^((N−1)/p) − 1, N) = 1" | `fold_prove_prime` (general form `pocklington`) |
| "A base a coprime to N with a^(N−1) ≢ 1 proves N composite" | `fold_prove_composite` |
| Proth: "N is prime if and only if a^((N−1)/2) ≡ −1 (mod N) for a base a with Jacobi(a, N) = −1" (0 < k < 2^n) | `proth_iff` (`proth_prime`, `proth_of_prime`) |
| Base-78 prover: N ≡ 1 (mod R), N′ = −1 | `s78_nprime` |
| q = (P + m·N)/R = P_hi − K·P_lo, exact for any split | `s78_reduce`, `s78_reduce_modEq` |
| Fold-back x′ = K·q_lo − q_hi ≡ K·q (mod N) | `s78_foldback` |
| Each step is x′ = c·K·x²/R (mod N) | `s78_step` |
| Start x = R/K, steps y′ = c·y², end a^E = K·x/R | `s78_ladder`, `s78_ladder_zmod` |

Build (Lean toolchain from `lean/lean-toolchain`, Mathlib v4.36.0-rc2):

```
cd lean && lake exe cache get && lake build && lake env lean Axioms.lean
```

### The 100,000-digit primes in Lean

`lean/Certificates/` holds a kernel-checked Lean proof for each 100K-digit prime the strand walk found:

| Prime | Digits | Lean theorem |
|---|---|---|
| 72821·2^332193 + 1 | 100,005 | `strand_prime_72821_332193` |
| 480699·2^332193 + 1 | 100,006 | `strand_prime_480699_332193` |
| 693533·2^332193 + 1 | 100,006 | `strand_prime_693533_332193` |

`lean/StrandPrimes.lean` proves Proth's theorem in Lean from Mathlib (`proth`, `proth_of_chain`). Each certificate gives the witness a, the value a^k mod N, and the n − 1 squarings in chunks, each written in as a number and checked by `decide +kernel`. It ends in `Nat.Prime (k * 2 ^ n + 1)` and prints its axioms: `propext`, `Classical.choice`, `Quot.sound`. No `native_decide`. Each file is about 11 MB and takes 11 to 54 minutes to check, depending on machine load, and a few GB of memory. The times are in `lean/Certificates/check-log.txt`.

```
cd lean && lake build StrandPrimes && lake env lean Certificates/Prime_693533_332193.lean
```

`lean/make_certificate.py k n` writes the certificate for any Proth prime k·2^n + 1 (Python with gmpy2). It writes nothing if the Proth test fails.

## License

MIT. See LICENSE.
