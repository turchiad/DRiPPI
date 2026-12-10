/-
DRiPPI Caustics — Theorem 3:
Strict Finite Variance (L²) of DRiPPI vs. Infinite Variance (L¹ \ L²) of Uniform
Backward Manifold Solvers on A₂ Fold (1/√s) and A₃ Cusp (r⁻²/³) Normal Forms.
-/
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
import Mathlib.Analysis.SpecialFunctions.NonIntegrable
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import DRiPPIProofs.MIS

open MeasureTheory Set

namespace DRiPPI

/--
Theorem 3a (A₂ Fold Normal Form — Uniform Backward Solver is in L¹ but NOT in L²):
On the canonical A₂ fold normal form `s = u²`, uniform pixel sampling evaluates
`f(s) = 1 / (2 √s) = ½ s^(-1/2)` on `(0, S]`:
  (1) `f` is Lebesgue integrable on `(0, S]` (finite mean),
  (2) `f²(s) = ¼ s⁻¹` is NOT Lebesgue integrable on `(0, S]` (STRICT INFINITE VARIANCE!).
-/
theorem a2_fold_uniform_in_L1 {S : ℝ} (hS : 0 < S) :
    IntegrableOn (fun s : ℝ => (1 / 2 : ℝ) * s ^ (-(1 / 2 : ℝ))) (Ioc 0 S) volume := by
  have hIoo : IntegrableOn (fun s : ℝ => s ^ (-(1 / 2 : ℝ))) (Ioo 0 S) volume :=
    (intervalIntegral.integrableOn_Ioo_rpow_iff hS).mpr (by norm_num)
  exact (hIoo.congr_set_ae Ioo_ae_eq_Ioc.symm).const_mul (1 / 2 : ℝ)

theorem a2_fold_uniform_not_in_L2 {S : ℝ} (hS : 0 < S) :
    ¬ IntegrableOn (fun s : ℝ => ((1 / 2 : ℝ) * s ^ (-(1 / 2 : ℝ))) ^ 2) (Ioc 0 S) volume := by
  intro hL2
  have h4 : IntegrableOn (fun s : ℝ => 4 * (((1 / 2 : ℝ) * s ^ (-(1 / 2 : ℝ))) ^ 2)) (Ioo 0 S) volume :=
    (hL2.mono_set Ioo_subset_Ioc_self).const_mul 4
  have hScaled : IntegrableOn (fun s : ℝ => s ^ (-1 : ℝ)) (Ioo 0 S) volume := by
    refine h4.congr_fun ?_ measurableSet_Ioo
    intro s hs
    have hs_pos : 0 < s := hs.1
    dsimp only
    rw [mul_pow, ← Real.rpow_natCast (s ^ (-(1 / 2 : ℝ))) 2, ← Real.rpow_mul (le_of_lt hs_pos)]
    norm_num
    ring
  have hlt : (-1 : ℝ) < (-1 : ℝ) := (intervalIntegral.integrableOn_Ioo_rpow_iff hS).mp hScaled
  exact lt_irrefl _ hlt

/--
Theorem 3b (A₃ Cusp Normal Form — Uniform Backward Solver is in L¹ but NOT in L²):
Along the canonical A₃ cusp ridge (`r^(-2/3)` singularity) on `(0, R]`:
  (1) `g(r) = r^(-2/3)` is Lebesgue integrable on `(0, R]` (finite mean),
  (2) `g²(r) = r^(-4/3)` is NOT Lebesgue integrable on `(0, R]` (STRICT INFINITE VARIANCE!).
-/
theorem a3_cusp_uniform_in_L1 {R : ℝ} (hR : 0 < R) :
    IntegrableOn (fun r : ℝ => r ^ (-(2 / 3 : ℝ))) (Ioc 0 R) volume := by
  have hIoo : IntegrableOn (fun r : ℝ => r ^ (-(2 / 3 : ℝ))) (Ioo 0 R) volume :=
    (intervalIntegral.integrableOn_Ioo_rpow_iff hR).mpr (by norm_num)
  exact hIoo.congr_set_ae Ioo_ae_eq_Ioc.symm

theorem a3_cusp_uniform_not_in_L2 {R : ℝ} (hR : 0 < R) :
    ¬ IntegrableOn (fun r : ℝ => (r ^ (-(2 / 3 : ℝ))) ^ 2) (Ioc 0 R) volume := by
  intro hL2
  have hIoo : IntegrableOn (fun r : ℝ => (r ^ (-(2 / 3 : ℝ))) ^ 2) (Ioo 0 R) volume :=
    hL2.mono_set Ioo_subset_Ioc_self
  have hScaled : IntegrableOn (fun r : ℝ => r ^ (-(4 / 3 : ℝ))) (Ioo 0 R) volume := by
    refine hIoo.congr_fun ?_ measurableSet_Ioo
    intro r hr
    dsimp only
    rw [← Real.rpow_natCast (r ^ (-(2 / 3 : ℝ))) 2, ← Real.rpow_mul (le_of_lt hr.1)]
    norm_num
  have hlt : (-1 : ℝ) < -(4 / 3 : ℝ) := (intervalIntegral.integrableOn_Ioo_rpow_iff hR).mp hScaled
  linarith

/--
Theorem 3c (Strict Finite Second Moment / Finite Variance of DRiPPI across BOTH A₂ Folds & A₃ Cusps):
Because `sds_mis_uniform_bound` bounds the manifold-space MIS contribution `g(u)` uniformly by
`B = Φ_max / (N₁ * J_e_min * p_min)` independently of `|det J_Φ| → 0`, the second moment
of ANY sample drawn from a normalized probability measure `ν` (`ν(M) = 1`) is strictly finite:
`∫⁻ u, (g u)² ∂ν ≤ B² < ⊤`, proving finite variance (`O(N⁻¹/²)` convergence) simultaneously on
A₂ folds, crossing multi-fold webs, and A₃ cusps.
-/
theorem drippi_finite_second_moment
    {M : Type*} [MeasurableSpace M] (ν : Measure M) [IsProbabilityMeasure ν]
    {g : M → ENNReal} {B : ENNReal} (hB : B ≠ ⊤)
    (hbound : ∀ᵐ u ∂ν, g u ≤ B) :
    ∫⁻ u, (g u) ^ 2 ∂ν < ⊤ := by
  have hle : ∫⁻ u, (g u) ^ 2 ∂ν ≤ ∫⁻ _, B ^ 2 ∂ν := by
    refine lintegral_mono_ae ?_
    filter_upwards [hbound] with u hu
    exact pow_le_pow_left' hu 2
  rw [lintegral_const, measure_univ, mul_one] at hle
  exact lt_of_le_of_lt hle (ENNReal.pow_lt_top (lt_top_iff_ne_top.mpr hB))

end DRiPPI
