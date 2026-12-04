#!/usr/bin/env python3
"""Write Certificates/Prime_<k>_<n>.lean: a Lean proof that k*2^n+1 is prime (Proth, 1878).

usage: python3 make_certificate.py [--native] [--chunk S] k n [k n ...]
Finds the witness a (Jacobi(a,N) = -1), then writes the .lean file:
x0 = a^k mod N, then the n-1 squarings in chunks of S (default 2e9 // n, so each
kernel check stays near 2 GB), each chunk its own lemma with the gmpy2 value at its
end written in as a number, glued by sqIter_trans. Exits if the Proth test fails.
Check it with:  lake env lean Certificates/Prime_<k>_<n>.lean
--native uses native_decide (adds native_decide axioms: trusts the compiler) instead of the kernel.
"""
import os, sys
import gmpy2
from gmpy2 import mpz

HERE = os.path.dirname(os.path.abspath(__file__))
sys.set_int_max_str_digits(0)


def witness(k, n):
    N = mpz(k) * (mpz(1) << n) + 1
    assert 0 < k < (1 << n) and n > 0
    for a in range(3, 10000, 2):
        if gmpy2.is_prime(a) and gmpy2.jacobi(a, N) == -1:
            return a
    sys.exit(f"k={k} n={n}: no witness under 10000")


def write(k, n, native=False, chunk=None):
    a = witness(k, n)
    N = mpz(k) * (mpz(1) << n) + 1
    chunk = chunk or max(1, 2_000_000_000 // n)
    tac = "native_decide" if native else "decide +kernel"
    name = f"strand_prime_{k}_{n}"
    Nexpr = f"({k} * 2 ^ {n} + 1)"
    x0 = x = gmpy2.powmod(a, k, N)
    lines = [f"import StrandPrimes\nopen StrandPrimes\nset_option maxHeartbeats 0\n",
             f"theorem {name}_x0 : powMod {a} {k} {Nexpr} = {x0} := by {tac}\n"]
    steps, lens, left = [], [], n - 1
    while left > 0:
        L = min(chunk, left)
        y = gmpy2.powmod(x, mpz(1) << L, N)  # L squarings
        s = f"{name}_s{len(steps)}"
        end = y if left > L else f"{k} * 2 ^ {n}"  # last chunk must land on N - 1
        lines.append(f"theorem {s} : sqIter {L} {Nexpr} {x} = {end} := by {tac}\n")
        steps.append(s); lens.append(L)
        x, left = y, left - L
    if x != N - 1:
        sys.exit(f"k={k} n={n}: a={a} fails Proth test, N is composite")
    chain, total = steps[-1], str(lens[-1])
    for s, L in zip(reversed(steps[:-1]), reversed(lens[:-1])):
        chain, total = f"(sqIter_trans {s} {chain})", f"({L} + {total})"
    lines.append(f"""
/-- {k} * 2^{n} + 1 is prime. Proth witness a = {a}: a^({k}*2^{n - 1}) = -1 mod N,
{n - 1} squarings in {len(steps)} chunk(s), each checked by `{tac}`. -/
theorem {name} : Nat.Prime {Nexpr} :=
  proth_of_chain {k} {n} {a} _ {total} (by {tac}) (by {tac}) (by {tac}) (by {tac})
    {name}_x0
    {chain}

#print axioms {name}
""")
    path = os.path.join(HERE, "Certificates", f"Prime_{k}_{n}.lean")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"{path}  a={a} chunks={len(steps)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    native = "--native" in args
    chunk = None
    if "--chunk" in args:
        j = args.index("--chunk"); chunk = int(args[j + 1]); del args[j:j + 2]
    nums = [int(x) for x in args if x != "--native"]
    assert nums and len(nums) % 2 == 0, __doc__
    for i in range(0, len(nums), 2):
        write(nums[i], nums[i + 1], native, chunk)
