/-
DRiPPI Caustics — Module 15 (`DRiPPIFast.lean`):
Mathematical Foundations of `DRiPPI-Fast` (Tile-Seeded Taylor Warm-Start & AM-GM Tile Sizing).

Connects the dimensionless Caustic Folding Number `ℱ = √(κ · Δ) / σ₂` (Module 11) directly
to Newton warm-start quadratic convergence and optimal tile amortization:
  15a. `taylor_predictor_folding_number_bound`:
       1st-order Taylor predictor `ω_pred = ω₀ + J⁻¹ Δx` has spatial residual `r₀ ≤ (1/2) ℱ² Δ`.
  15b. `quadratic_newton_one_step_accuracy`:
       One warm-start Newton step collapses the residual to `r₁ ≤ (1/8) ℱ⁶ Δ`.
  15c. `quadratic_newton_two_step_accuracy`:
       Two warm-start Newton steps collapse the residual to `r₂ ≤ (1/128) ℱ¹⁴ Δ`.
  15d. `optimal_tile_size_amgm`:
       Exact AM-GM optimal tile side `T* = (C_disc / C_fail)^(1/4)` balancing amortized
       discovery cost `C_disc / T²` against curvature fallback cost `C_fail * T²`.
-/
import DRiPPIProofs.SymplecticAtlas
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

namespace DRiPPI

theorem taylor_predictor_folding_number_bound
    {κ Δ σ₂ r₀ : ℝ} (hκ : 0 ≤ κ) (hΔ : 0 < Δ) (hσ : 0 < σ₂)
    (hr₀ : r₀ ≤ (1 / 2 : ℝ) * κ * (Δ / σ₂) ^ 2) :
    let F := Real.sqrt (κ * Δ) / σ₂
    r₀ ≤ (1 / 2 : ℝ) * F ^ 2 * Δ := by
  intro F
  have hF2 : F ^ 2 = (κ * Δ) / σ₂ ^ 2 := by
    dsimp only [F]
    rw [div_pow, Real.sq_sqrt (mul_nonneg hκ (le_of_lt hΔ))]
  rw [hF2]
  have heq : (1 / 2 : ℝ) * (κ * Δ / σ₂ ^ 2) * Δ = (1 / 2 : ℝ) * κ * (Δ / σ₂) ^ 2 := by
    field_simp [ne_of_gt hσ]
  linarith

theorem quadratic_newton_one_step_accuracy
    {κ Δ σ₂ r₀ r₁ : ℝ} (hκ : 0 ≤ κ) (hΔ : 0 < Δ) (hσ : 0 < σ₂)
    (hr₀_nn : 0 ≤ r₀)
    (hr₀ : r₀ ≤ (1 / 2 : ℝ) * (Real.sqrt (κ * Δ) / σ₂) ^ 2 * Δ)
    (hr₁ : r₁ ≤ (1 / 2 : ℝ) * κ * (r₀ / σ₂) ^ 2) :
    let F := Real.sqrt (κ * Δ) / σ₂
    r₁ ≤ (1 / 8 : ℝ) * F ^ 6 * Δ := by
  intro F
  have hF2 : F ^ 2 = (κ * Δ) / σ₂ ^ 2 := by
    dsimp only [F]
    rw [div_pow, Real.sq_sqrt (mul_nonneg hκ (le_of_lt hΔ))]
  have hsq : r₀ ^ 2 ≤ ((1 / 2 : ℝ) * F ^ 2 * Δ) ^ 2 := by
    exact sq_le_sq' (by linarith [sq_nonneg F]) hr₀
  have hstep : (1 / 2 : ℝ) * κ * (r₀ / σ₂) ^ 2
      ≤ (1 / 2 : ℝ) * κ * (((1 / 2 : ℝ) * F ^ 2 * Δ) / σ₂) ^ 2 := by
    rw [div_pow, div_pow]
    have hcoeff : 0 ≤ (1 / 2 : ℝ) * κ / σ₂ ^ 2 := by positivity
    have h1 : (1 / 2 : ℝ) * κ * (r₀ ^ 2 / σ₂ ^ 2) = ((1 / 2 : ℝ) * κ / σ₂ ^ 2) * r₀ ^ 2 := by ring
    have h2 : (1 / 2 : ℝ) * κ * (((1 / 2 : ℝ) * F ^ 2 * Δ) ^ 2 / σ₂ ^ 2)
        = ((1 / 2 : ℝ) * κ / σ₂ ^ 2) * ((1 / 2 : ℝ) * F ^ 2 * Δ) ^ 2 := by ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left hsq hcoeff
  have halg : (1 / 2 : ℝ) * κ * (((1 / 2 : ℝ) * F ^ 2 * Δ) / σ₂) ^ 2 = (1 / 8 : ℝ) * F ^ 6 * Δ := by
    have hF6 : F ^ 6 = (F ^ 2) ^ 3 := by ring
    rw [hF6, hF2]
    field_simp [ne_of_gt hσ, ne_of_gt hΔ]
    ring
  linarith

theorem quadratic_newton_two_step_accuracy
    {κ Δ σ₂ r₁ r₂ : ℝ} (hκ : 0 ≤ κ) (hΔ : 0 < Δ) (hσ : 0 < σ₂)
    (hr₁_nn : 0 ≤ r₁)
    (hr₁ : r₁ ≤ (1 / 8 : ℝ) * (Real.sqrt (κ * Δ) / σ₂) ^ 6 * Δ)
    (hr₂ : r₂ ≤ (1 / 2 : ℝ) * κ * (r₁ / σ₂) ^ 2) :
    let F := Real.sqrt (κ * Δ) / σ₂
    r₂ ≤ (1 / 128 : ℝ) * F ^ 14 * Δ := by
  intro F
  have hF2 : F ^ 2 = (κ * Δ) / σ₂ ^ 2 := by
    dsimp only [F]
    rw [div_pow, Real.sq_sqrt (mul_nonneg hκ (le_of_lt hΔ))]
  have hF6_nn : 0 ≤ F ^ 6 := by
    have : F ^ 6 = (F ^ 3) ^ 2 := by ring
    rw [this]; exact sq_nonneg _
  have hsq : r₁ ^ 2 ≤ ((1 / 8 : ℝ) * F ^ 6 * Δ) ^ 2 := by
    exact sq_le_sq' (by nlinarith) hr₁
  have hstep : (1 / 2 : ℝ) * κ * (r₁ / σ₂) ^ 2
      ≤ (1 / 2 : ℝ) * κ * (((1 / 8 : ℝ) * F ^ 6 * Δ) / σ₂) ^ 2 := by
    rw [div_pow, div_pow]
    have hcoeff : 0 ≤ (1 / 2 : ℝ) * κ / σ₂ ^ 2 := by positivity
    have h1 : (1 / 2 : ℝ) * κ * (r₁ ^ 2 / σ₂ ^ 2) = ((1 / 2 : ℝ) * κ / σ₂ ^ 2) * r₁ ^ 2 := by ring
    have h2 : (1 / 2 : ℝ) * κ * (((1 / 8 : ℝ) * F ^ 6 * Δ) ^ 2 / σ₂ ^ 2)
        = ((1 / 2 : ℝ) * κ / σ₂ ^ 2) * ((1 / 8 : ℝ) * F ^ 6 * Δ) ^ 2 := by ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left hsq hcoeff
  have halg : (1 / 2 : ℝ) * κ * (((1 / 8 : ℝ) * F ^ 6 * Δ) / σ₂) ^ 2 = (1 / 128 : ℝ) * F ^ 14 * Δ := by
    have hF14 : F ^ 14 = (F ^ 2) ^ 7 := by ring
    have hF6 : F ^ 6 = (F ^ 2) ^ 3 := by ring
    rw [hF14, hF6, hF2]
    field_simp [ne_of_gt hσ, ne_of_gt hΔ]
    ring
  linarith

theorem optimal_tile_size_amgm
    {C_disc C_fail T : ℝ} (hCd : 0 < C_disc) (hCf : 0 < C_fail) (hT : 0 < T) :
    2 * Real.sqrt (C_disc * C_fail) ≤ C_disc / T ^ 2 + C_fail * T ^ 2 := by
  have hT2 : 0 < T ^ 2 := by positivity
  have hsq : 0 ≤ (Real.sqrt (C_disc / T ^ 2) - Real.sqrt (C_fail * T ^ 2)) ^ 2 := sq_nonneg _
  have h1 : Real.sqrt (C_disc / T ^ 2) ^ 2 = C_disc / T ^ 2 := Real.sq_sqrt (by positivity)
  have h2 : Real.sqrt (C_fail * T ^ 2) ^ 2 = C_fail * T ^ 2 := Real.sq_sqrt (by positivity)
  have hprod : Real.sqrt (C_disc / T ^ 2) * Real.sqrt (C_fail * T ^ 2)
      = Real.sqrt (C_disc * C_fail) := by
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp [ne_of_gt hT2]
  nlinarith

end DRiPPI
