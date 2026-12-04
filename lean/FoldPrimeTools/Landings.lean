import Mathlib

/-!
# Landings of a block on the seats of k·b^n + 1

Method: Turaq Rayn-McLean. A block q (a prime) lands on seat (k, n) when q ∣ k·b^n + 1.
These theorems prove the landing rule stated in the fold-prime-tools README
(`landings/fold_landings.c`, `strand/strand_landings.c`).
-/

namespace FoldPrimeTools

/-- README: "If q divides k or b, it never lands." (For q ∣ b the seat needs n ≥ 1,
which every seat range in the tools has.) -/
theorem landing_never (q k b n : ℕ) (hq : q.Prime) (h : q ∣ k ∨ (q ∣ b ∧ 1 ≤ n)) :
    ¬ q ∣ k * b ^ n + 1 := by
  intro hd
  have h1 : q ∣ k * b ^ n := by
    rcases h with h | ⟨h, hn⟩
    · exact Dvd.dvd.mul_right h _
    · exact Dvd.dvd.mul_left (dvd_pow h (by omega)) _
  exact hq.one_lt.ne' (Nat.dvd_one.mp ((Nat.dvd_add_right h1).mp hd))

/-- README: "Otherwise landing means b^n ≡ −k⁻¹ (mod q)." Only q ∤ k is needed. -/
theorem landing_iff (q k b n : ℕ) (hq : q.Prime) (hk : ¬ q ∣ k) :
    q ∣ k * b ^ n + 1 ↔ (b : ZMod q) ^ n = -((k : ZMod q)⁻¹) := by
  have := Fact.mk hq
  have hk0 : (k : ZMod q) ≠ 0 := by rwa [Ne, ZMod.natCast_eq_zero_iff]
  rw [← ZMod.natCast_eq_zero_iff]
  push_cast
  constructor
  · intro h
    field_simp
    linear_combination h
  · intro h
    rw [h]
    field_simp
    ring

/-- README: "Then either q lands on no seat of that k, or it lands on exactly the n with
n ≡ n₀ (mod ord_q(b))." Here ord_q(b) = `orderOf (b : ZMod q)`, and n₀ < ord_q(b). -/
theorem landing_set (q k b : ℕ) (hq : q.Prime) (hk : ¬ q ∣ k) (hb : ¬ q ∣ b) :
    {n : ℕ | q ∣ k * b ^ n + 1} = ∅ ∨
      ∃ n₀ < orderOf (b : ZMod q),
        {n : ℕ | q ∣ k * b ^ n + 1} = {n : ℕ | n ≡ n₀ [MOD orderOf (b : ZMod q)]} := by
  have := Fact.mk hq
  rcases Set.eq_empty_or_nonempty {n : ℕ | q ∣ k * b ^ n + 1} with h | ⟨n₁, hn₁⟩
  · exact Or.inl h
  right
  have hb0 : (b : ZMod q) ≠ 0 := by rwa [Ne, ZMod.natCast_eq_zero_iff]
  have hfin : IsOfFinOrder (b : ZMod q) := isOfFinOrder_iff_pow_eq_one.mpr
    ⟨q - 1, by have := hq.two_le; omega, ZMod.pow_card_sub_one_eq_one hb0⟩
  have hpos : 0 < orderOf (b : ZMod q) := hfin.orderOf_pos
  refine ⟨n₁ % orderOf (b : ZMod q), Nat.mod_lt _ hpos, ?_⟩
  ext n
  simp only [Set.mem_ofPred_eq] at hn₁ ⊢
  rw [landing_iff q k b n hq hk, ← (landing_iff q k b n₁ hq hk).mp hn₁, hfin.pow_eq_pow_iff_modEq]
  constructor
  · intro h; exact h.trans (Nat.mod_modEq _ _).symm
  · intro h; exact h.trans (Nat.mod_modEq _ _)

/-- README, the strand (b = 2, n fixed, q an odd prime): "Block q lands on
k ≡ k₀ = −(2^n)⁻¹ (mod q)". -/
theorem strand_landing (q k n : ℕ) (hq : q.Prime) (hq2 : q ≠ 2) :
    q ∣ k * 2 ^ n + 1 ↔ (k : ZMod q) = -(((2 : ZMod q) ^ n)⁻¹) := by
  have := Fact.mk hq
  have h2 : (2 : ZMod q) ≠ 0 := by
    intro h
    have : ((2 : ℕ) : ZMod q) = 0 := by exact_mod_cast h
    rw [ZMod.natCast_eq_zero_iff] at this
    exact hq2 ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_two).mp this)
  have h2n : (2 : ZMod q) ^ n ≠ 0 := pow_ne_zero _ h2
  rw [← ZMod.natCast_eq_zero_iff]
  push_cast
  constructor
  · intro h
    field_simp
    linear_combination h
  · intro h
    rw [h]
    field_simp
    ring

end FoldPrimeTools
