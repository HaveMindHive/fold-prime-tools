import Mathlib

/-!
# The exact proofs used on open seats

Method and code: Turaq Rayn-McLean. These theorems prove the statements in the
fold-prime-tools README section "3. Proof": Pocklington (1914) as implemented in
`prove-cpu/fold_prove.c` and the GPU provers, and Proth (1878) as implemented in
`prove-cpu/cpu_proth.c` and `gpu-proth/proth_gpu.m`.
-/

namespace FoldPrimeTools

/-- Pocklington's theorem, general form. `F ∣ N - 1`, `N < (F + 1)^2`, and for every
prime `p ∣ F` a witness `a` with `a^(N-1) = 1` and `a^((N-1)/p) - 1` a unit mod `N`. -/
theorem pocklington (N F : ℕ) (hN : 1 < N) (hF : F ∣ N - 1) (hbig : N < (F + 1) ^ 2)
    (hw : ∀ p : ℕ, p.Prime → p ∣ F →
      ∃ a : ZMod N, a ^ (N - 1) = 1 ∧ IsUnit (a ^ ((N - 1) / p) - 1)) :
    N.Prime := by
  by_contra hnp
  set r := N.minFac with hr_def
  have hr : r.Prime := Nat.minFac_prime (by omega)
  have hrN : r ∣ N := Nat.minFac_dvd N
  have := Fact.mk hr
  have hFr : F ∣ r - 1 := by
    rw [Nat.dvd_iff_prime_pow_dvd_dvd]
    intro p e hp hpe
    rcases Nat.eq_zero_or_pos e with rfl | he
    · simp
    obtain ⟨e', rfl⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
    have := Fact.mk hp
    have hpF : p ∣ F := (dvd_pow_self p (by omega)).trans hpe
    obtain ⟨a, ha1, hau⟩ := hw p hp hpF
    obtain ⟨m, hm⟩ := hpe.trans hF
    let φ := ZMod.castHom hrN (ZMod r)
    have ha1r : (φ a) ^ (N - 1) = 1 := by rw [← map_pow, ha1, map_one]
    have haur : IsUnit ((φ a) ^ ((N - 1) / p) - 1) := by
      have := hau.map φ
      rwa [map_sub, map_pow, map_one] at this
    have hdiv : (N - 1) / p = m * p ^ e' := by
      rw [hm, pow_succ]
      rw [show p ^ e' * p * m = p * (m * p ^ e') by ring]
      exact Nat.mul_div_cancel_left _ hp.pos
    set x := (φ a) ^ m with hx
    have hfin : x ^ p ^ (e' + 1) = 1 := by
      rw [hx, ← pow_mul, show m * p ^ (e' + 1) = N - 1 by rw [hm]; ring, ha1r]
    have hnot : ¬ x ^ p ^ e' = 1 := by
      intro h
      have h' : (φ a) ^ ((N - 1) / p) = 1 := by rw [hdiv, pow_mul]; exact h
      rw [h', sub_self] at haur
      exact not_isUnit_zero haur
    have hx0 : x ≠ 0 := by
      intro h
      rw [h, zero_pow (pow_ne_zero _ hp.ne_zero)] at hfin
      exact zero_ne_one hfin
    rw [← orderOf_eq_prime_pow hnot hfin]
    exact ZMod.orderOf_dvd_card_sub_one hx0
  have hF0 : F ≠ 0 := by
    rintro rfl
    rw [zero_dvd_iff] at hF
    omega
  have hr1 : 1 < r := hr.one_lt
  have hle : F + 1 ≤ r := by
    have := Nat.le_of_dvd (by omega) hFr
    omega
  have hsq : r ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hnp
  have : (F + 1) ^ 2 ≤ r ^ 2 := Nat.pow_le_pow_left hle 2
  omega

/-- An integer coprime to `N` is a unit mod `N`. -/
theorem isUnit_of_int_gcd_eq_one (x : ℤ) (N : ℕ) (h : Int.gcd x N = 1) :
    IsUnit (x : ZMod N) := by
  obtain ⟨u, v, huv⟩ := Int.isCoprime_iff_gcd_eq_one.mpr h
  refine IsUnit.of_mul_eq_one (u : ZMod N) ?_
  have := congrArg (Int.cast : ℤ → ZMod N) huv
  push_cast at this
  rw [ZMod.natCast_self, mul_zero, add_zero] at this
  rw [mul_comm]
  exact this

/-- README, Pocklington as `fold_prove.c` uses it: N = k·b^n + 1 with b^n > k, F = b^n.
"N is prime when, for every prime p dividing b, some a has a^(N−1) ≡ 1 and
gcd(a^((N−1)/p) − 1, N) = 1." (k ≥ 1 in every range used.) -/
theorem fold_prove_prime (b k n N : ℕ) (hN : N = k * b ^ n + 1) (hk : 0 < k) (hkF : k < b ^ n)
    (hw : ∀ p : ℕ, p.Prime → p ∣ b →
      ∃ a : ℕ, a ^ (N - 1) ≡ 1 [MOD N] ∧ Int.gcd ((a : ℤ) ^ ((N - 1) / p) - 1) N = 1) :
    N.Prime := by
  have hN1 : N - 1 = k * b ^ n := by omega
  refine pocklington N (b ^ n) (by nlinarith) ⟨k, by rw [hN1, mul_comm]⟩
    (by rw [hN]; nlinarith) ?_
  intro p hp hpF
  obtain ⟨a, ha1, hg⟩ := hw p hp (hp.dvd_of_dvd_pow hpF)
  refine ⟨(a : ZMod N), ?_, ?_⟩
  · have := (ZMod.natCast_eq_natCast_iff _ _ _).mpr ha1
    push_cast at this
    exact this
  · have := isUnit_of_int_gcd_eq_one _ N hg
    push_cast at this
    exact this

/-- README: "A base with a^(N−1) ≢ 1 proves N composite." The base must not be a
multiple of N; `fold_prove.c` only uses bases with gcd(a, N) = 1. -/
theorem fold_prove_composite (N a : ℕ) (ha : ¬ N ∣ a) (h : ¬ a ^ (N - 1) ≡ 1 [MOD N]) :
    ¬ N.Prime := by
  intro hp
  have := Fact.mk hp
  apply h
  rw [← ZMod.natCast_eq_natCast_iff]
  push_cast
  exact ZMod.pow_card_sub_one_eq_one (by rwa [Ne, ZMod.natCast_eq_zero_iff])

/-- Proth, the direction the provers use to print PRIME: N = k·2^n + 1 with 0 < k < 2^n,
and a^((N−1)/2) ≡ −1 (mod N) for some integer a. -/
theorem proth_prime (k n N : ℕ) (a : ℤ) (hN : N = k * 2 ^ n + 1) (hk : 0 < k) (hkn : k < 2 ^ n)
    (h : a ^ ((N - 1) / 2) ≡ -1 [ZMOD N]) : N.Prime := by
  have hn : n ≠ 0 := by rintro rfl; simp at hkn; omega
  have hN1 : N - 1 = k * 2 ^ n := by omega
  have hodd : N = 2 * (k * 2 ^ (n - 1)) + 1 := by
    rw [hN]
    obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    simp [pow_succ]
    ring
  have hh : (a : ZMod N) ^ ((N - 1) / 2) = -1 := by
    have := (ZMod.intCast_eq_intCast_iff _ _ _).mpr h
    push_cast at this
    exact this
  refine pocklington N (2 ^ n) (by nlinarith) ⟨k, by rw [hN1, mul_comm]⟩
    (by rw [hN]; nlinarith) ?_
  intro p hp hpF
  have hp2 : p = 2 := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp (hp.dvd_of_dvd_pow hpF)
  subst hp2
  refine ⟨(a : ZMod N), ?_, ?_⟩
  · rw [show N - 1 = (N - 1) / 2 * 2 by omega, pow_mul, hh]
    norm_num
  · rw [hh, show (-1 : ZMod N) - 1 = -((2 : ℕ) : ZMod N) by push_cast; ring]
    refine IsUnit.neg ((ZMod.isUnit_iff_coprime 2 N).mpr ?_)
    rw [Nat.Prime.coprime_iff_not_dvd Nat.prime_two]
    omega

/-- Proth, the other direction: if N is prime and Jacobi(a, N) = −1, then
a^((N−1)/2) ≡ −1 (mod N). -/
theorem proth_of_prime (N : ℕ) (a : ℤ) (hp : N.Prime) (hj : jacobiSym a N = -1) :
    a ^ ((N - 1) / 2) ≡ -1 [ZMOD N] := by
  have := Fact.mk hp
  rcases hp.eq_two_or_odd with h2 | h2
  · subst h2
    norm_num [Int.ModEq]
  have hodd : N / 2 = (N - 1) / 2 := by omega
  rw [← ZMod.intCast_eq_intCast_iff]
  push_cast
  rw [← hodd, ← legendreSym.eq_pow, jacobiSym.legendreSym.to_jacobiSym, hj]
  push_cast
  rfl

/-- README: "Proth (1878). N is prime if and only if a^((N−1)/2) ≡ −1 (mod N) for a base a
with Jacobi(a, N) = −1." Here N = k·2^n + 1 with 0 < k < 2^n (k odd is not needed). -/
theorem proth_iff (k n N : ℕ) (a : ℤ) (hN : N = k * 2 ^ n + 1) (hk : 0 < k) (hkn : k < 2 ^ n)
    (hj : jacobiSym a N = -1) :
    N.Prime ↔ a ^ ((N - 1) / 2) ≡ -1 [ZMOD N] :=
  ⟨fun hp => proth_of_prime N a hp hj, proth_prime k n N a hN hk hkn⟩

end FoldPrimeTools
