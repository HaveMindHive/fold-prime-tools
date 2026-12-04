#!/bin/sh
# selftest: build everything, then check each program against an independent one and against known primes.
# usage: sh check/selftest.sh        (from the repo root; macOS on Apple Silicon, Homebrew GMP; about a minute)
set -e
cd "$(dirname "$0")/.."
G="-I/opt/homebrew/include -L/opt/homebrew/lib -lgmp"
cc -O3 -o landings/fold_landings landings/fold_landings.c -lpthread
cc -O3 -o landings/fold_landings_fast landings/fold_landings_fast.c -lpthread
cc -O3 -o strand/strand_landings strand/strand_landings.c -lpthread
cc -O3 -o prove-cpu/fold_prove prove-cpu/fold_prove.c $G
cc -O3 -o prove-cpu/cpu_proth prove-cpu/cpu_proth.c $G
cc -O3 -o check/gmp_check check/gmp_check.c $G
cc -O3 -o check/coverage check/coverage.c
sh gpu-proth/build.sh; sh gpu-general-base/build.sh; sh gpu-base78/build.sh
T=$(mktemp -d); fail=0
ok() { if [ "$1" = "$2" ]; then echo "PASS  $3"; else echo "FAIL  $3 (got: $1, want: $2)"; fail=1; fi; }

# 1. landings: the two builds give the same open seats
head -60 results/sierp78/k-remaining-s78.txt > $T/k.txt
landings/fold_landings 78 $T/k.txt 100001 100400 10000000 4 $T/a.txt > /dev/null
landings/fold_landings_fast 78 $T/k.txt 100001 100400 10000000 4 $T/b.txt > /dev/null
ok "$(cmp -s $T/a.txt $T/b.txt && echo same)" same "fold_landings = fold_landings_fast (60 k, n 100001-100400, q <= 1e7)"

# 2. strand: the first pass of the 100K-digit Proth search (n = 332193, odd k < 500000, q < 1e9)
seq 1 2 499999 > $T/odd.txt
strand/strand_landings 332193 2 1000000000 4 $T/odd.txt $T/open.txt > /dev/null
ok "$(wc -l < $T/open.txt | tr -d ' ')" 13523 "strand_landings leaves 13523 of 250000 k"
ok "$(grep -cxE '480699|72821' $T/open.txt)" 2 "both 100K-digit primes are open seats"

# 3. Pocklington: GMP reference vs both GPU provers. k = 1..399 at n = 12, 25, 40, 77, 120: 47 of these are prime.
for n in 12 25 40 77 120; do seq 1 399 | awk -v n=$n '{print $1, n}'; done > $T/s78.txt
prove-cpu/fold_prove 78 < $T/s78.txt | awk '{print $1,$2,$3}' | sort > $T/c.txt
gpu-general-base/fold_prove_gpu 78 64 < $T/s78.txt 2>/dev/null | awk '{print $1,$2,$3}' | sort > $T/g1.txt
gpu-base78/fold_prove_gpu 78 64 < $T/s78.txt 2>/dev/null | awk '{print $1,$2,$3}' | sort > $T/g2.txt
ok "$(grep -c PRIME $T/c.txt)" 47 "fold_prove finds the 47 known primes k*78^n+1 (k < 400, n = 12, 25, 40, 77, 120)"
ok "$(cmp -s $T/c.txt $T/g1.txt && echo same)" same "gpu-general-base = fold_prove ($(wc -l < $T/c.txt | tr -d ' ') seats)"
ok "$(cmp -s $T/c.txt $T/g2.txt && echo same)" same "gpu-base78 = fold_prove ($(wc -l < $T/c.txt | tr -d ' ') seats)"

# 4. residues: gpu-base78 --x against plain GMP
for n in 500 501 502 503; do awk -v n=$n 'NR<=30{print $1, n}' results/sierp78/k-remaining-s78.txt; done > $T/x.txt
gpu-base78/fold_prove_gpu --x 78 64 < $T/x.txt > $T/xo.txt
ok "$(check/gmp_check 78 < $T/xo.txt | tail -1)" "checked 120, identical 120" "gpu-base78 residues = GMP"

# 5. Proth (proth_gpu needs n >= 64): GPU vs CPU. Odd k < 400 at n = 66, 189, 534: 15 of these are prime.
for n in 66 189 534; do seq 1 2 399 | awk -v n=$n '{print $1, n}'; done > $T/p.txt
gpu-proth/proth_gpu --mixed 64 < $T/p.txt | awk '{print $1,$2,$3}' | sort > $T/pg.txt
for n in 66 189 534; do seq 1 2 399 | prove-cpu/cpu_proth $n; done | awk '{print $1,$2,$3}' | sort > $T/pc.txt
ok "$(grep -c PRIME $T/pc.txt)" 15 "cpu_proth finds the 15 known primes k*2^n+1 (odd k < 400, n = 66, 189, 534)"
ok "$(cmp -s $T/pg.txt $T/pc.txt && echo same)" same "proth_gpu = cpu_proth ($(wc -l < $T/pc.txt | tr -d ' ') seats)"

# 6. results: S78 coverage and no disagreements between provers
check/coverage results/sierp78/seats-n100001-125000.txt results/sierp78/results-*.txt | tail -1
ok "$(check/coverage results/sierp78/seats-n100001-125000.txt results/sierp78/results-*.txt | grep -c DISAGREE || true)" 0 "no two result files disagree"

rm -rf $T
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME CHECKS FAILED"; exit 1; }
