import Mathlib

/-!
# The base-78 prover step is exact

Method and code: Turaq Rayn-McLean (`gpu-base78/fold_prove_gpu.m`, `gpu-base78/NOTES.txt`).
The prover writes N = K·R + 1 with R = 78^(4J). These theorems prove the identities in
NOTES.txt "WHAT CHANGED": Montgomery reduction with N' = −1, the fold-back with
K·R ≡ −1 (mod N), and that the whole ladder of steps x' = c·K·x²/R (mod N) ends at a^E.
All splits below are over arbitrary integers, so any loose (unnormalized) split is exact.
-/

namespace FoldPrimeTools

/-- "N ≡ 1 (mod R), so N' = −1": N·(−1) ≡ −1 (mod R). -/
theorem s78_nprime (K R : ℤ) : (K * R + 1) * (-1) ≡ -1 [ZMOD R] := by
  rw [Int.ModEq, show (K * R + 1) * (-1) = -1 + R * (-K) by ring, Int.add_mul_emod_self_left]

/-- Montgomery reduction with N' = −1: m = −P_lo and
q = (P + m·N)/R = P_hi − K·P_lo, exactly (no remainder), for any split P = P_hi·R + P_lo. -/
theorem s78_reduce (K R Phi Plo : ℤ) :
    (Phi * R + Plo) + (-Plo) * (K * R + 1) = (Phi - K * Plo) * R := by ring

/-- So q·R ≡ P (mod N). -/
theorem s78_reduce_modEq (K R Phi Plo : ℤ) :
    (Phi - K * Plo) * R ≡ Phi * R + Plo [ZMOD K * R + 1] := by
  rw [← s78_reduce]
  exact (Int.modEq_iff_dvd.mpr ⟨Plo, by ring⟩)

/-- Fold-back with K·R ≡ −1 (mod N): for any split q = q_hi·R + q_lo,
x' = K·q_lo − q_hi ≡ K·q (mod N). -/
theorem s78_foldback (K R qhi qlo : ℤ) :
    K * qlo - qhi ≡ K * (qhi * R + qlo) [ZMOD K * R + 1] :=
  Int.modEq_iff_dvd.mpr ⟨qhi, by ring⟩

/-- One step: from P = c·x², the step's output x' = K·q_lo − q_hi with
q = P_hi − K·P_lo = q_hi·R + q_lo satisfies x'·R ≡ c·K·x² (mod N), i.e. x' = c·K·x²/R. -/
theorem s78_step (K R c x Phi Plo qhi qlo : ℤ) (hP : c * x ^ 2 = Phi * R + Plo)
    (hq : Phi - K * Plo = qhi * R + qlo) :
    (K * qlo - qhi) * R ≡ c * K * x ^ 2 [ZMOD K * R + 1] := by
  have h1 := (s78_foldback K R qhi qlo).mul_right R
  rw [← hq] at h1
  have h2 := (s78_reduce_modEq K R Phi Plo).mul_left K
  rw [← hP] at h2
  refine h1.trans ?_
  rw [show K * (Phi - K * Plo) * R = K * ((Phi - K * Plo) * R) by ring]
  refine h2.trans ?_
  ring_nf
  rfl

section Ladder

variable {A : Type*} [CommRing A]

/-- The prover's step on residues mod N, with `Rinv` the inverse of R:
x' = c·K·x²/R, c = a for a 1 bit, else 1. -/
def s78Step (K Rinv a : A) (x : A) (bit : Bool) : A :=
  (if bit then a else 1) * K * x ^ 2 * Rinv

/-- The exponent read from the bits, top bit first. -/
def bitsValue (bits : List Bool) : ℕ :=
  bits.foldl (fun e bit => 2 * e + if bit then 1 else 0) 0

theorem foldl_square_mul (a : A) (bits : List Bool) (e : ℕ) :
    bits.foldl (fun y bit => (if bit then a else 1) * y ^ 2) (a ^ e) =
      a ^ (bits.foldl (fun e bit => 2 * e + if bit then 1 else 0) e) := by
  induction bits generalizing e with
  | nil => rfl
  | cons bit bits ih =>
    simp only [List.foldl_cons]
    rw [← ih]
    congr 1
    cases bit <;> simp [pow_add, pow_mul, mul_comm]

/-- NOTES.txt: "With f = K/R mod N and y = f·x the steps are exactly y' = c·y²: start x = R/K
(y = 1), end a^E = K·x/R." Here `Rinv`, `Kinv` are inverses of R and K. -/
theorem s78_ladder (K R Kinv Rinv a : A) (hR : R * Rinv = 1) (hK : K * Kinv = 1)
    (bits : List Bool) :
    K * (bits.foldl (s78Step K Rinv a) (R * Kinv)) * Rinv = a ^ bitsValue bits := by
  have key : ∀ (x : A) (bits : List Bool),
      K * (bits.foldl (s78Step K Rinv a) x) * Rinv =
        bits.foldl (fun y bit => (if bit then a else 1) * y ^ 2) (K * x * Rinv) := by
    intro x bits
    induction bits generalizing x with
    | nil => rfl
    | cons bit bits ih =>
      simp only [List.foldl_cons]
      rw [ih]
      congr 1
      simp only [s78Step]
      ring
  rw [key, show K * (R * Kinv) * Rinv = a ^ 0 by
    rw [pow_zero, show K * (R * Kinv) * Rinv = (K * Kinv) * (R * Rinv) by ring, hR, hK, one_mul]]
  exact foldl_square_mul a bits 0

/-- The same ladder in ZMod N for N = K·R + 1: K·R ≡ −1 gives R⁻¹ = −K and K⁻¹ = −R,
so every step x' = c·K·x²/R is exact and the end value K·x/R is a^E. -/
theorem s78_ladder_zmod (K R : ℕ) (a : ZMod (K * R + 1)) (bits : List Bool) :
    (R : ZMod (K * R + 1)) * (-(K : ZMod (K * R + 1))) = 1 ∧
    (K : ZMod (K * R + 1)) * (-(R : ZMod (K * R + 1))) = 1 ∧
    (K : ZMod (K * R + 1)) *
        (bits.foldl (s78Step (K : ZMod (K * R + 1)) (-(K : ZMod (K * R + 1))) a)
          ((R : ZMod (K * R + 1)) * (-(R : ZMod (K * R + 1))))) *
        (-(K : ZMod (K * R + 1))) = a ^ bitsValue bits := by
  have hN : ((K * R + 1 : ℕ) : ZMod (K * R + 1)) = 0 := ZMod.natCast_self _
  push_cast at hN
  have hR : (R : ZMod (K * R + 1)) * (-(K : ZMod (K * R + 1))) = 1 := by
    linear_combination -hN
  have hK : (K : ZMod (K * R + 1)) * (-(R : ZMod (K * R + 1))) = 1 := by
    linear_combination -hN
  exact ⟨hR, hK, s78_ladder _ _ _ _ a hR hK bits⟩

end Ladder

end FoldPrimeTools
