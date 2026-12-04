import Mathlib.FieldTheory.Finite.Basic

/-!
# Strand primes: Proth certificates checked by Lean

`powModAux fuel m b e acc` is square-and-multiply, structural recursion on `fuel`
(one step per bit of `e`). Every step is `*`, `%`, `/` on `Nat`, which the Lean
kernel runs on GMP, so `decide +kernel` can check huge modular powers.

`proth` is Proth's theorem (F. Proth, 1878): if `0 < k < 2^n`, `0 < n`, and
`a^(k*2^(n-1)) ≡ -1 (mod k*2^n+1)` then `k*2^n+1` is prime.
Mathlib lemmas used: `ZMod.orderOf_dvd_card_sub_one`, `orderOf_eq_prime_pow`,
`Nat.minFac_sq_le_self`, `Nat.minFac_prime`, `ZMod.natCast_eq_zero_iff`,
`ZMod.neg_one_ne_one`.
-/

namespace StrandPrimes

/-- `force x k = k x`. The `match` makes the kernel reduce `x` to a literal and
hand `k` that literal, so the terms do not grow step after step (without it the
kernel keeps a growing chain of unevaluated `b * b % m` and slows to a crawl). -/
def force (x : Nat) (k : Nat → Nat) : Nat :=
  match x with
  | 0 => k 0
  | n + 1 => k (n + 1)

theorem force_eq (x : Nat) (k : Nat → Nat) : force x k = k x := by
  cases x <;> rfl

/-- Square-and-multiply with explicit fuel (structural recursion: kernel friendly). -/
def powModAux : Nat → Nat → Nat → Nat → Nat → Nat
  | 0, _, _, _, acc => acc
  | fuel + 1, m, b, e, acc =>
    if e = 0 then acc
    else force (b * b % m) fun b' =>
      force (if e % 2 = 1 then acc * b % m else acc) fun acc' =>
        powModAux fuel m b' (e / 2) acc'

/-- Modular power; `powMod_mod` shows it agrees with `a^e % m` modulo `m`. -/
def powMod (a e m : Nat) : Nat := powModAux (Nat.log2 e + 1) m a e 1

theorem powModAux_mod (m : Nat) :
    ∀ fuel b e acc, e < 2 ^ fuel →
      powModAux fuel m b e acc % m = acc * b ^ e % m := by
  intro fuel
  induction fuel with
  | zero =>
    intro b e acc he
    have : e = 0 := by simpa using he
    subst this
    simp [powModAux]
  | succ f ih =>
    intro b e acc he
    by_cases h0 : e = 0
    · subst h0; simp [powModAux]
    have he2 : e / 2 < 2 ^ f := by
      rw [pow_succ] at he; omega
    have hsplit : b ^ e = b ^ (e % 2) * (b * b) ^ (e / 2) := by
      rw [← pow_two, ← pow_mul, ← pow_add]; congr 1; omega
    simp only [powModAux, h0, ite_false, force_eq]
    rw [ih _ _ _ he2]
    change _ ≡ _ [MOD m]
    have h1 : (b * b % m) ^ (e / 2) ≡ (b * b) ^ (e / 2) [MOD m] := (Nat.mod_modEq _ _).pow _
    rw [hsplit]
    rcases Nat.mod_two_eq_zero_or_one e with h | h
    · simp only [h, zero_ne_one, ite_false, pow_zero, one_mul]
      exact (Nat.ModEq.refl acc).mul h1
    · simp only [h, ite_true, pow_one, ← mul_assoc]
      exact (Nat.mod_modEq (acc * b) m).mul h1

theorem powMod_mod (a e m : Nat) : powMod a e m % m = a ^ e % m := by
  unfold powMod
  rw [powModAux_mod m _ _ _ _ (Nat.lt_log2_self), one_mul]

/-- Proth's theorem (Proth 1878). -/
theorem proth (k n a : Nat) (hk0 : 0 < k) (hn : 0 < n) (hk : k < 2 ^ n)
    (h : a ^ (k * 2 ^ (n - 1)) % (k * 2 ^ n + 1) = k * 2 ^ n) :
    Nat.Prime (k * 2 ^ n + 1) := by
  have hpos : 0 < k * 2 ^ n := by positivity
  have hev : 2 ∣ k * 2 ^ n := Dvd.dvd.mul_left (dvd_pow_self 2 (by omega)) k
  set N := k * 2 ^ n + 1 with hN
  by_contra hNp
  set p := N.minFac
  have hp : p.Prime := Nat.minFac_prime (by omega)
  have hsq : p ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hNp
  have hdvd : p ∣ N := Nat.minFac_dvd N
  have : Fact p.Prime := ⟨hp⟩
  -- N is odd, so p > 2
  have hN_odd : N % 2 = 1 := by omega
  have hp2 : 2 < p := by
    rcases hp.eq_two_or_odd with h2 | h2
    · exfalso; rw [h2] at hdvd; omega
    · have := hp.two_le; omega
  have : Fact (2 < p) := ⟨hp2⟩
  -- in ZMod p, k*2^n = -1
  have hN0 : ((N : Nat) : ZMod p) = 0 := (ZMod.natCast_eq_zero_iff N p).2 hdvd
  have hkm : ((k * 2 ^ n : Nat) : ZMod p) = -1 := by
    rw [hN] at hN0; push_cast at hN0 ⊢; linear_combination hN0
  -- a^(k 2^(n-1)) = -1 in ZMod p
  have hpow : ((a : ZMod p) ^ k) ^ 2 ^ (n - 1) = -1 := by
    have e := Nat.div_add_mod (a ^ (k * 2 ^ (n - 1))) N
    rw [h] at e
    have e' := congrArg (fun x : Nat => (x : ZMod p)) e
    simp only [Nat.cast_add, Nat.cast_mul, hN0, zero_mul, zero_add] at e'
    rw [← pow_mul, ← Nat.cast_pow, ← e', ← Nat.cast_mul, hkm]
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at hpow
  have hord : orderOf ((a : ZMod p) ^ k) = 2 ^ (m + 1) := by
    have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
    apply orderOf_eq_prime_pow
    · rw [hpow]; exact ZMod.neg_one_ne_one
    · rw [pow_succ, pow_mul, hpow]; norm_num
  have hne : ((a : ZMod p) ^ k) ≠ 0 := by
    intro h0; rw [h0, zero_pow (by positivity)] at hpow
    exact one_ne_zero (neg_eq_zero.mp hpow.symm)
  have h2dvd : 2 ^ (m + 1) ∣ p - 1 := hord ▸ ZMod.orderOf_dvd_card_sub_one hne
  have hle : 2 ^ (m + 1) + 1 ≤ p := by
    have := Nat.le_of_dvd (by have := hp.two_le; omega) h2dvd; omega
  have : (2 ^ (m + 1) + 1) ^ 2 ≤ N := le_trans (Nat.pow_le_pow_left hle 2) hsq
  rw [hN] at this
  nlinarith

/-- `sqIter j m x` squares `x` mod `m`, `j` times. The Proth exponent is
`k * 2^(n-1)`, so the check is `a^k mod N` then `n - 1` squarings: the kernel never
handles the huge exponent itself (its trailing zero bits made the kernel's cache slow). -/
def sqIter : Nat → Nat → Nat → Nat
  | 0, _, x => x
  | j + 1, m, x => force (x * x % m) fun y => sqIter j m y

theorem sqIter_mod (m : Nat) : ∀ j x, sqIter j m x % m = x ^ 2 ^ j % m := by
  intro j
  induction j with
  | zero => intro x; simp [sqIter]
  | succ j ih =>
    intro x
    simp only [sqIter, force_eq]
    rw [ih, ← Nat.pow_mod, ← sq, ← pow_mul, pow_succ']

theorem sqIter_add (m : Nat) : ∀ i j x, sqIter (i + j) m x = sqIter j m (sqIter i m x) := by
  intro i
  induction i with
  | zero => intro j x; simp [sqIter]
  | succ i ih =>
    intro j x
    rw [Nat.add_right_comm, sqIter, force_eq, ih, sqIter, force_eq]

/-- Glue two checked runs of squarings: `x → y` in `i` steps, `y → z` in `j` steps. -/
theorem sqIter_trans {m i j x y z : Nat} (h1 : sqIter i m x = y) (h2 : sqIter j m y = z) :
    sqIter (i + j) m x = z := by
  rw [sqIter_add, h1, h2]

/-- Proth certificate in checkable pieces: `x0 = a^k mod N`, then `n - 1` squarings
land on `N - 1`. The squarings can be split into chunks with `sqIter_trans`, so each
kernel check stays small in memory. -/
theorem proth_of_chain (k n a x0 s : Nat) (hk0 : 0 < k) (hn : 0 < n) (hk : k < 2 ^ n)
    (hs : n - 1 = s) (h0 : powMod a k (k * 2 ^ n + 1) = x0)
    (h1 : sqIter s (k * 2 ^ n + 1) x0 = k * 2 ^ n) :
    Nat.Prime (k * 2 ^ n + 1) := by
  subst hs
  refine proth k n a hk0 hn hk ?_
  have h := sqIter_mod (k * 2 ^ n + 1) (n - 1) x0
  rw [h1, Nat.mod_eq_of_lt (Nat.lt_succ_self _), ← h0, Nat.pow_mod, powMod_mod, ← Nat.pow_mod,
    ← pow_mul] at h
  exact h.symm

end StrandPrimes
