/-
DRiPPI Caustics — Module 16 (`DRiPPIInstant.lean`):
Exact Fundamental-Theorem-of-Calculus Quadrature for Rotated-Pixel `A₂` Fold Slabs.

  16a. `instant_fold_antiderivative_exact`:
       Exact derivative `d/ds (2 A s^(1/2) + (2/3) B s^(3/2)) = (A + B s) * s^(-1/2)` for `s > 0`.
  16b. `instant_slab_intervalIntegral_exact`:
       Genuine FTC proof via `intervalIntegral.integral_eq_sub_of_hasDerivAt` that for EVERY
       rotated-pixel trapezoid slab `[s_lo, s_hi]` with `0 < s_lo ≤ s_hi`:
         `∫ s in s_lo..s_hi, (A + B * s) * s^(-1/2) = instantFoldAntideriv A B s_hi - instantFoldAntideriv A B s_lo`.
-/
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

namespace DRiPPI

noncomputable def instantFoldAntideriv (A B s : ℝ) : ℝ :=
  2 * A * s ^ (1 / 2 : ℝ) + (2 / 3 : ℝ) * B * s ^ (3 / 2 : ℝ)

theorem instant_fold_antiderivative_exact
    (A B : ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (instantFoldAntideriv A B) ((A + B * s) * s ^ (-(1 / 2 : ℝ))) s := by
  unfold instantFoldAntideriv
  have h1 : HasDerivAt (fun x : ℝ => x ^ (1 / 2 : ℝ)) ((1 / 2 : ℝ) * s ^ ((1 / 2 : ℝ) - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl (ne_of_gt hs))
  have h2 : HasDerivAt (fun x : ℝ => x ^ (3 / 2 : ℝ)) ((3 / 2 : ℝ) * s ^ ((3 / 2 : ℝ) - 1)) s :=
    Real.hasDerivAt_rpow_const (Or.inl (ne_of_gt hs))
  have hcomb := (h1.const_mul (2 * A)).add (h2.const_mul ((2 / 3 : ℝ) * B))
  convert hcomb using 1
  have he1 : (1 / 2 : ℝ) - 1 = -(1 / 2 : ℝ) := by norm_num
  have he2 : (3 / 2 : ℝ) - 1 = (1 / 2 : ℝ) := by norm_num
  rw [he1, he2]
  have hs_rel : s ^ (1 / 2 : ℝ) = s * s ^ (-(1 / 2 : ℝ)) := by
    conv_lhs => rw [show (1 / 2 : ℝ) = 1 + (-(1 / 2 : ℝ)) by norm_num]
    rw [Real.rpow_add hs, Real.rpow_one]
  rw [hs_rel]
  ring

/--
Theorem 16b (Exact FTC Integral Identity for Rotated-Pixel `A₂` Fold Slabs):
For any linear cross-section `L₁(s) = A + B s` over `[s_lo, s_hi]` with `0 < s_lo ≤ s_hi`,
the exact Lebesgue/interval integral of `(A + B s) * s^(-1/2)` equals
`instantFoldAntideriv A B s_hi - instantFoldAntideriv A B s_lo`!
-/
theorem instant_slab_intervalIntegral_exact
    (A B : ℝ) {s_lo s_hi : ℝ} (hlo : 0 < s_lo) (hle : s_lo ≤ s_hi) :
    ∫ s in s_lo..s_hi, (A + B * s) * s ^ (-(1 / 2 : ℝ))
      = instantFoldAntideriv A B s_hi - instantFoldAntideriv A B s_lo := by
  have hderiv : ∀ s ∈ Set.uIcc s_lo s_hi,
      HasDerivAt (instantFoldAntideriv A B) ((A + B * s) * s ^ (-(1 / 2 : ℝ))) s := by
    intro s hs
    rw [Set.uIcc_of_le hle] at hs
    exact instant_fold_antiderivative_exact A B (lt_of_lt_of_le hlo hs.1)
  have hint : IntervalIntegrable (fun s => (A + B * s) * s ^ (-(1 / 2 : ℝ)))
      MeasureTheory.volume s_lo s_hi := by
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le hle]
    refine ContinuousOn.mul ?_ ?_
    · exact (continuous_const.add (continuous_const.mul continuous_id)).continuousOn
    · intro s hs
      exact (Real.continuousAt_rpow_const s (-(1 / 2 : ℝ))
        (Or.inl (ne_of_gt (lt_of_lt_of_le hlo hs.1)))).continuousWithinAt
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint

end DRiPPI
