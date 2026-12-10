/-
DRiPPI Caustics — Theorem 4:
Calculative Simplification Identities, Arbitrary K-Fold Overlapping Mixture MIS,
and 3D Arbitrary Orthonormal-Frame Invariance of the Parabolic Solid-Angle Jacobian.
-/
import Mathlib.MeasureTheory.Integral.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.Basic.ENNReal.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic
import DRiPPIProofs.MIS
import DRiPPIProofs.ParabolicJacobian

open MeasureTheory BigOperators

namespace DRiPPI

/--
Theorem 4a-i (Cleared Eye-Jacobian Denominator Identity — Calculative Bonus 1):
Multiplying `J_e` directly into the SDS MIS denominator eliminates the `J_Φ / J_e`
division and FP32 `1e-5 ↔ 1e+5` dynamic-range round-trip identically:
  `Φ_L / (J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e))) = Φ_L / (N₁ * p₁ * J_e + N₂ * J_Φ)`.
-/
theorem sds_mis_cleared_denom_eq
    {N₁ N₂ Φ_L J_e J_Φ p₁ : ℝ} (hJe : J_e ≠ 0) :
    Φ_L / (J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e))) = Φ_L / (N₁ * p₁ * J_e + N₂ * J_Φ) := by
  have hden : J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e)) = N₁ * p₁ * J_e + N₂ * J_Φ := by
    field_simp [hJe]
  rw [hden]

/--
Theorem 4b-iii (Measure-Theoretic Unbiasedness of Adaptive Cell-Wise Mixture MIS — DRiPPI-Adaptive):
In `DRiPPI-Adaptive` (`R = 2`), Pass 1 draws an independent pilot grid to construct a
measurable boundary-straddling cell mask `B ⊆ M` (discarding pilot radiance so `B` is
independent of the accumulated Pass-2 samples). The estimator then draws `N_c` coarse strata
over `M` with density `p_c(u)` and `N_f` refined samples inside `B` with density
`p_f(u) = B.indicator q_f u` (zero outside `B`).
Setting the effective forward MIS weight to `W_fwd(u) = N_c * p_c u + N_f * B.indicator q_f u`
and total denominator `D(u) = W_fwd(u) + N₂ * (J_Φ u / J_e u)` preserves STRICT UNBIASEDNESS
over `(M, μ)` for ANY independent measurable refinement mask `B`!
-/
theorem sds_adaptive_cell_mis_lintegral_unbiased
    {M : Type*} [MeasurableSpace M] (μ : Measure M)
    {B : Set M}
    {N_c N_f N₂ : ENNReal}
    {Φ_L J_e J_Φ p_c q_f : M → ENNReal}
    (hC_meas : Measurable (fun u =>
      let D := N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)
      N_c * (Φ_L u / (J_e u * D)) * p_c u))
    (hF_meas : Measurable (fun u =>
      let D := N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)
      N_f * (Φ_L u / (J_e u * D)) * B.indicator q_f u))
    (h_supp : ∀ᵐ u ∂μ,
      let D := N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)
      Φ_L u ≠ 0 → D ≠ 0 ∧ D ≠ ⊤) :
    (∫⁻ u, N_c * (Φ_L u / (J_e u * (N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)))) * p_c u ∂μ)
    + (∫⁻ u, N_f * (Φ_L u / (J_e u * (N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)))) * B.indicator q_f u ∂μ)
    + (∫⁻ u, N₂ * (Φ_L u / (J_e u * (N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)))) * (J_Φ u / J_e u) ∂μ)
    = ∫⁻ u, Φ_L u / J_e u ∂μ := by
  rw [← lintegral_add_left hC_meas]
  have hCF_meas : Measurable (fun u =>
      N_c * (Φ_L u / (J_e u * (N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)))) * p_c u
      + N_f * (Φ_L u / (J_e u * (N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)))) * B.indicator q_f u) :=
    hC_meas.add hF_meas
  rw [← lintegral_add_left hCF_meas]
  refine lintegral_congr_ae ?_
  filter_upwards [h_supp] with u hu
  set D := N_c * p_c u + N_f * B.indicator q_f u + N₂ * (J_Φ u / J_e u)
  by_cases hΦ : Φ_L u = 0
  · simp [hΦ]
  · obtain ⟨hD0, hDtop⟩ := hu hΦ
    have hcomb :
        N_c * (Φ_L u / (J_e u * D)) * p_c u
        + N_f * (Φ_L u / (J_e u * D)) * B.indicator q_f u
        + N₂ * (Φ_L u / (J_e u * D)) * (J_Φ u / J_e u)
          = (Φ_L u / (J_e u * D)) * D := by
      dsimp only [D]; ring
    rw [hcomb]
    rw [ENNReal.div_eq_inv_mul, ENNReal.mul_inv (Or.inr hDtop) (Or.inr hD0)]
    calc (J_e u)⁻¹ * D⁻¹ * Φ_L u * D
        = (J_e u)⁻¹ * Φ_L u * (D⁻¹ * D) := by ring
      _ = (J_e u)⁻¹ * Φ_L u * 1 := by rw [ENNReal.inv_mul_cancel hD0 hDtop]
      _ = Φ_L u / J_e u := by rw [mul_one, ENNReal.div_eq_inv_mul]

/--
Theorem 4b-i (Arbitrary K-Fold Overlapping Mixture MIS — Pointwise Cancellation):
On crossing multi-fold caustic webs (e.g., 2+ overlapping water folds with 5+ roots),
DRiPPI builds `K` compact parabolic pre-images with sample counts `N₁ : Fin K → ℝ` and
densities `p₁ : Fin K → ℝ`. In cleared-denominator form `D = (∑ k, N₁ k * p₁ k) * J_e + N₂ * J_Φ`,
the sum of all `K` forward pre-image expectations plus the backward SDS expectation
recovers `Φ_L / J_e` identically!
-/
theorem sds_multifold_mis_pointwise_cancel
    {K : ℕ} {N₁ p₁ : Fin K → ℝ} {N₂ Φ_L J_e J_Φ : ℝ}
    (hJe : J_e ≠ 0)
    (hD : (∑ k : Fin K, N₁ k * p₁ k) * J_e + N₂ * J_Φ ≠ 0) :
    let D := (∑ k : Fin K, N₁ k * p₁ k) * J_e + N₂ * J_Φ
    (∑ k : Fin K, N₁ k * (Φ_L / D) * p₁ k) + N₂ * (Φ_L / D) * (J_Φ / J_e) = Φ_L / J_e := by
  intro D
  have hD' : D ≠ 0 := hD
  have hsum :
      (∑ k : Fin K, N₁ k * (Φ_L / D) * p₁ k) = (Φ_L / D) * (∑ k : Fin K, N₁ k * p₁ k) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  rw [hsum]
  have hcomb :
      (Φ_L / D) * (∑ k : Fin K, N₁ k * p₁ k) + N₂ * (Φ_L / D) * (J_Φ / J_e)
        = (Φ_L / (J_e * D)) * ((∑ k : Fin K, N₁ k * p₁ k) * J_e + N₂ * J_Φ) := by
    field_simp [hJe, hD']
  rw [hcomb]
  change (Φ_L / (J_e * D)) * D = Φ_L / J_e
  field_simp [hJe, hD']

/--
Theorem 4b-ii (Arbitrary K-Fold Overlapping Mixture MIS — Measure-Theoretic Unbiasedness):
Over any measurable manifold `(M, μ)` and `K` overlapping pre-images, the sum of expected
forward contributions across all `K` folds plus the backward SDS contribution equals the
exact SDS pixel integral `∫⁻ u, Φ_L u / J_e u ∂μ`.
-/
theorem sds_multifold_mis_lintegral_unbiased
    {M : Type*} [MeasurableSpace M] (μ : Measure M)
    {K : ℕ} {N₁ : Fin K → ENNReal} {p₁ : Fin K → M → ENNReal}
    {N₂ : ENNReal} {Φ_L J_e J_Φ : M → ENNReal}
    (hF_meas : ∀ k : Fin K, Measurable (fun u =>
      let D := (∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)
      N₁ k * (Φ_L u / (J_e u * D)) * p₁ k u))
    (h_supp : ∀ᵐ u ∂μ,
      let D := (∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)
      Φ_L u ≠ 0 → D ≠ 0 ∧ D ≠ ⊤) :
    (∑ k : Fin K, ∫⁻ u,
      N₁ k * (Φ_L u / (J_e u * ((∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)))) * p₁ k u ∂μ)
    + (∫⁻ u,
      N₂ * (Φ_L u / (J_e u * ((∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)))) * (J_Φ u / J_e u) ∂μ)
    = ∫⁻ u, Φ_L u / J_e u ∂μ := by
  have h_finset_sum : ∀ (s : Finset (Fin K)) (g : Fin K → M → ENNReal),
      (∀ k ∈ s, Measurable (g k)) →
      (∑ k ∈ s, ∫⁻ u, g k u ∂μ) = ∫⁻ u, ∑ k ∈ s, g k u ∂μ := by
    intro s g hg
    classical
    induction s using Finset.induction_on with
    | empty => simp
    | @insert a t ha ih =>
      rw [Finset.sum_insert ha, ih (fun k hk => hg k (Finset.mem_insert_of_mem hk))]
      have ha_m : Measurable (g a) := hg a (Finset.mem_insert_self a t)
      rw [← lintegral_add_left ha_m]
      refine lintegral_congr fun u => ?_
      rw [Finset.sum_insert ha]
  have hsum_int :
      (∑ k : Fin K, ∫⁻ u,
        N₁ k * (Φ_L u / (J_e u * ((∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)))) * p₁ k u ∂μ)
      = ∫⁻ u, ∑ k : Fin K,
        N₁ k * (Φ_L u / (J_e u * ((∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)))) * p₁ k u ∂μ :=
    h_finset_sum Finset.univ _ (fun k _ => hF_meas k)
  rw [hsum_int]
  have hsum_meas : Measurable (fun u => ∑ k : Fin K,
      N₁ k * (Φ_L u / (J_e u * ((∑ j : Fin K, N₁ j * p₁ j u) + N₂ * (J_Φ u / J_e u)))) * p₁ k u) :=
    Finset.measurable_sum Finset.univ (fun k _ => hF_meas k)
  rw [← lintegral_add_left hsum_meas]
  refine lintegral_congr_ae ?_
  filter_upwards [h_supp] with u hu
  set S := ∑ j : Fin K, N₁ j * p₁ j u
  set D := S + N₂ * (J_Φ u / J_e u)
  by_cases hΦ : Φ_L u = 0
  · simp [hΦ]
  · obtain ⟨hD0, hDtop⟩ := hu hΦ
    have hpull :
        (∑ k : Fin K, N₁ k * (Φ_L u / (J_e u * D)) * p₁ k u)
          = (Φ_L u / (J_e u * D)) * S := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hpull]
    have hcomb :
        (Φ_L u / (J_e u * D)) * S + N₂ * (Φ_L u / (J_e u * D)) * (J_Φ u / J_e u)
          = (Φ_L u / (J_e u * D)) * D := by
      dsimp only [D]; ring
    rw [hcomb]
    rw [ENNReal.div_eq_inv_mul, ENNReal.mul_inv (Or.inr hDtop) (Or.inr hD0)]
    calc (J_e u)⁻¹ * D⁻¹ * Φ_L u * D
        = (J_e u)⁻¹ * Φ_L u * (D⁻¹ * D) := by ring
      _ = (J_e u)⁻¹ * Φ_L u * 1 := by rw [ENNReal.inv_mul_cancel hD0 hDtop]
      _ = Φ_L u / J_e u := by rw [mul_one, ENNReal.div_eq_inv_mul]

/--
Theorem 4c (Exact `cos⁻³ θ_c` Solid-Angle Shortcut — Calculative Bonus 2):
For ANY unit direction `ω ∈ ℝ³` (`normSq3 ω = 1`) with `cosC = ω · c > 0`, the raw
tangent-plane vector `raw = ω / cosC` satisfies `‖raw‖³ = (1 / cosC)³` identically,
eliminating `dot` and `sqrt` in `drippi_pdf_omega`!
-/
def dot3 (v w : ℝ × ℝ × ℝ) : ℝ :=
  v.1 * w.1 + v.2.1 * w.2.1 + v.2.2 * w.2.2

def scale3 (t : ℝ) (v : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (t * v.1, t * v.2.1, t * v.2.2)

def add3 (v w : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (v.1 + w.1, v.2.1 + w.2.1, v.2.2 + w.2.2)

theorem invCos_cubed_eq_rawNorm_cubed
    {ω : ℝ × ℝ × ℝ} {cosC : ℝ}
    (hunit : normSq3 ω = 1) (hcos : 0 < cosC) :
    (Real.sqrt (normSq3 (scale3 (1 / cosC) ω))) ^ 3 = (1 / cosC) ^ 3 := by
  have hsq : normSq3 (scale3 (1 / cosC) ω) = (1 / cosC) ^ 2 := by
    unfold normSq3 scale3 at *
    nlinarith [hunit]
  rw [hsq, Real.sqrt_sq (by positivity)]

/--
Theorem 4d (3D Arbitrary Orthonormal-Frame Invariance Lift for Theorem 2):
For ANY 3D orthonormal frame `(d_f, e₁, e₂)` in `ℝ³`, the norm squared of
`r(a₁, a₂) = d_f + (a₁ + γ a₂²) e₁ + a₂ e₂` equals `1 + (a₁ + γ a₂²)² + a₂²` identically,
and Lagrange's identity `‖u × v‖² = ‖u‖²‖v‖² - (u · v)²` ensures that the cross-product
solid-angle Jacobian `‖∂ω/∂a₁ × ∂ω/∂a₂‖ = ‖r‖⁻³` holds in EVERY 3D orthonormal frame!
-/
theorem orthonormal_frame_rawNormSq_eq
    {d e₁ e₂ : ℝ × ℝ × ℝ} {γ a₁ a₂ : ℝ}
    (hd : normSq3 d = 1) (he₁ : normSq3 e₁ = 1) (he₂ : normSq3 e₂ = 1)
    (hde₁ : dot3 d e₁ = 0) (hde₂ : dot3 d e₂ = 0) (he₁e₂ : dot3 e₁ e₂ = 0) :
    normSq3 (add3 d (add3 (scale3 (a₁ + γ * a₂ ^ 2) e₁) (scale3 a₂ e₂)))
      = normSq3 (rawVec γ a₁ a₂) := by
  unfold normSq3 dot3 add3 scale3 rawVec at *
  linear_combination hd + (a₁ + γ * a₂ ^ 2) ^ 2 * he₁ + a₂ ^ 2 * he₂
    + 2 * (a₁ + γ * a₂ ^ 2) * hde₁ + 2 * a₂ * hde₂ + 2 * (a₁ + γ * a₂ ^ 2) * a₂ * he₁e₂

theorem lagrange_cross_normSq_identity (v w : ℝ × ℝ × ℝ) :
    normSq3 (cross3 v w) = normSq3 v * normSq3 w - (dot3 v w) ^ 2 := by
  unfold normSq3 cross3 dot3
  ring

end DRiPPI
