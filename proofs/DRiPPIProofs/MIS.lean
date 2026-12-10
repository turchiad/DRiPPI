/-
DRiPPI Caustics — Theorem 1:
Exact SDS Manifold-Space Balance-Heuristic MIS Unbiasedness,
Singularity Cancellation, Zero Clipping Bias, and Untruncated Stochastic SMS MIS.
-/
import Mathlib.MeasureTheory.Integral.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.Basic.ENNReal.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Tactic

open MeasureTheory

namespace DRiPPI

/--
Theorem 1a (Pointwise SDS Manifold-Space Balance-Heuristic Partition & Exact Singularity Cancellation):
For arbitrary sample counts `N₁, N₂ > 0`, light flux `Φ_L`, eye-side Jacobian `J_e > 0`,
light-side Jacobian `J_Φ ≥ 0` (explicitly allowing `J_Φ = 0` directly on an A₂ fold or A₃ cusp!),
and forward parabolic pre-image density `p₁ ≥ 0` (explicitly allowing `p₁ = 0` outside supp(p₁),
proving zero clipping bias!), the combined forward + backward manifold-space MIS integrand equals
the exact SDS manifold integrand `Φ_L / J_e` with ZERO division by `J_Φ`.
-/
theorem sds_mis_pointwise_cancel
    {N₁ N₂ Φ_L J_e J_Φ p₁ : ℝ}
    (hJe : J_e ≠ 0)
    (hD : N₁ * p₁ + N₂ * (J_Φ / J_e) ≠ 0) :
    let D := N₁ * p₁ + N₂ * (J_Φ / J_e)
    (N₁ * (Φ_L / (J_e * D)) * p₁) + (N₂ * (Φ_L / (J_e * D)) * (J_Φ / J_e)) = Φ_L / J_e := by
  intro D
  have hD' : D ≠ 0 := hD
  have hfactor :
      N₁ * (Φ_L / (J_e * D)) * p₁ + N₂ * (Φ_L / (J_e * D)) * (J_Φ / J_e)
        = (Φ_L / (J_e * D)) * (N₁ * p₁ + N₂ * (J_Φ / J_e)) := by ring
  rw [hfactor]
  change (Φ_L / (J_e * D)) * D = Φ_L / J_e
  field_simp [hJe, hD']

/--
Corollary 1a-i (Exact Fold/Cusp Singularity Evaluation `J_Φ = 0`):
Directly on an A₂ fold or A₃ cusp where `|det J_Φ| = 0`, whenever the forward pre-image
covers the fold (`p₁ > 0`), the backward term vanishes identically and the forward term
recovers `Φ_L / J_e` with zero singularity blowup.
-/
theorem sds_mis_at_fold_singularity
    {N₁ N₂ Φ_L J_e p₁ : ℝ}
    (hN₁ : N₁ ≠ 0) (hp₁ : p₁ ≠ 0) (hJe : J_e ≠ 0) :
    let D := N₁ * p₁ + N₂ * (0 / J_e)
    (N₁ * (Φ_L / (J_e * D)) * p₁) + (N₂ * (Φ_L / (J_e * D)) * (0 / J_e)) = Φ_L / J_e := by
  apply sds_mis_pointwise_cancel hJe
  simp [mul_ne_zero hN₁ hp₁]

/--
Corollary 1a-ii (Zero Clipping Bias Outside `supp(p₁)`):
Outside the compact parabolic pre-image (`p₁ = 0`, e.g., distant smooth branches or
displaced C⁰ mesh facets), whenever `J_Φ ≠ 0` and `N₂ ≠ 0`, the forward term vanishes
and the backward term recovers `Φ_L / J_e` with zero clipping bias.
-/
theorem sds_mis_zero_clipping_bias
    {N₁ N₂ Φ_L J_e J_Φ : ℝ}
    (hN₂ : N₂ ≠ 0) (hJΦ : J_Φ ≠ 0) (hJe : J_e ≠ 0) :
    let D := N₁ * 0 + N₂ * (J_Φ / J_e)
    (N₁ * (Φ_L / (J_e * D)) * 0) + (N₂ * (Φ_L / (J_e * D)) * (J_Φ / J_e)) = Φ_L / J_e := by
  apply sds_mis_pointwise_cancel hJe
  simp [mul_ne_zero hN₂ (div_ne_zero hJΦ hJe)]

/--
Theorem 1b (Pointwise Uniform Upper Bound of DRiPPI MIS Integrand):
Whenever the forward parabolic pre-image covers a fold/cusp neighborhood with density
`p₁ ≥ p_min > 0`, bounded light flux `0 ≤ Φ_L ≤ Φ_max`, and locally diffeomorphic eye
Jacobian `J_e ≥ J_e_min > 0`, the DRiPPI MIS contribution `Φ_L / (J_e * (N₁*p₁ + N₂*J_Φ/J_e))`
is uniformly bounded by `Φ_max / (N₁ * J_e_min * p_min)` — completely independent of
`J_Φ → 0` for BOTH the forward and backward branches!
-/
theorem sds_mis_uniform_bound
    {N₁ N₂ Φ_L Φ_max J_e J_e_min J_Φ p₁ p_min : ℝ}
    (hN₁ : 0 < N₁) (hN₂ : 0 ≤ N₂)
    (hΦ0 : 0 ≤ Φ_L) (hΦm : Φ_L ≤ Φ_max)
    (hJemin : 0 < J_e_min) (hJe : J_e_min ≤ J_e)
    (hJΦ : 0 ≤ J_Φ)
    (hpmin : 0 < p_min) (hp₁ : p_min ≤ p₁) :
    Φ_L / (J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e))) ≤ Φ_max / (N₁ * J_e_min * p_min) := by
  have hJe_pos : 0 < J_e := lt_of_lt_of_le hJemin hJe
  have hterm2 : 0 ≤ N₂ * (J_Φ / J_e) := mul_nonneg hN₂ (div_nonneg hJΦ (le_of_lt hJe_pos))
  have hdenom_lb : N₁ * J_e_min * p_min ≤ J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e)) := by
    have h1 : N₁ * p_min ≤ N₁ * p₁ + N₂ * (J_Φ / J_e) := by
      linarith [mul_le_mul_of_nonneg_left hp₁ (le_of_lt hN₁)]
    have h2 : J_e_min * (N₁ * p_min) ≤ J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e)) := by
      exact mul_le_mul hJe h1 (mul_nonneg (le_of_lt hN₁) (le_of_lt hpmin)) (le_of_lt hJe_pos)
    linarith
  have hlb_pos : 0 < N₁ * J_e_min * p_min := mul_pos (mul_pos hN₁ hJemin) hpmin
  have hΦm_nn : 0 ≤ Φ_max := le_trans hΦ0 hΦm
  calc Φ_L / (J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e)))
      ≤ Φ_max / (J_e * (N₁ * p₁ + N₂ * (J_Φ / J_e))) :=
        div_le_div_of_nonneg_right hΦm (le_of_lt (lt_of_lt_of_le hlb_pos hdenom_lb))
    _ ≤ Φ_max / (N₁ * J_e_min * p_min) :=
        div_le_div_of_nonneg_left hΦm_nn hlb_pos hdenom_lb

/--
Theorem 1c (Measure-Theoretic Unbiasedness of Arbitrary-(N₁, N₂) SDS Manifold-Space MIS):
Over any measurable manifold domain `(M, μ)` and non-negative measurable functions
`Φ_L, J_e, J_Φ, p₁ : M → ENNReal`, the sum of expected forward and backward DRiPPI
contributions equals the exact SDS pixel integral `∫⁻ u, Φ_L u / J_e u ∂μ`, assuming
only that `N₁ * p₁ u + N₂ * (J_Φ u / J_e u)` is finite and positive wherever `Φ_L u > 0`.
-/
theorem sds_mis_lintegral_unbiased
    {M : Type*} [MeasurableSpace M] (μ : Measure M)
    {N₁ N₂ : ENNReal}
    {Φ_L J_e J_Φ p₁ : M → ENNReal}
    (hF_meas : Measurable (fun u => N₁ * (Φ_L u / (J_e u * (N₁ * p₁ u + N₂ * (J_Φ u / J_e u)))) * p₁ u))
    (h_supp : ∀ᵐ u ∂μ,
      let D := N₁ * p₁ u + N₂ * (J_Φ u / J_e u)
      Φ_L u ≠ 0 → D ≠ 0 ∧ D ≠ ⊤) :
    (∫⁻ u, N₁ * (Φ_L u / (J_e u * (N₁ * p₁ u + N₂ * (J_Φ u / J_e u)))) * p₁ u ∂μ)
      + (∫⁻ u, N₂ * (Φ_L u / (J_e u * (N₁ * p₁ u + N₂ * (J_Φ u / J_e u)))) * (J_Φ u / J_e u) ∂μ)
      = ∫⁻ u, Φ_L u / J_e u ∂μ := by
  rw [← lintegral_add_left hF_meas]
  refine lintegral_congr_ae ?_
  filter_upwards [h_supp] with u hu
  set D := N₁ * p₁ u + N₂ * (J_Φ u / J_e u)
  by_cases hΦ : Φ_L u = 0
  · simp [hΦ]
  · obtain ⟨hD0, hDtop⟩ := hu hΦ
    have hcomb :
        N₁ * (Φ_L u / (J_e u * D)) * p₁ u + N₂ * (Φ_L u / (J_e u * D)) * (J_Φ u / J_e u)
          = (Φ_L u / (J_e u * D)) * (N₁ * p₁ u + N₂ * (J_Φ u / J_e u)) := by ring
    rw [hcomb]
    change (Φ_L u / (J_e u * D)) * D = Φ_L u / J_e u
    rw [ENNReal.div_eq_inv_mul, ENNReal.mul_inv (Or.inr hDtop) (Or.inr hD0)]
    calc (J_e u)⁻¹ * D⁻¹ * Φ_L u * D
        = (J_e u)⁻¹ * Φ_L u * (D⁻¹ * D) := by ring
      _ = (J_e u)⁻¹ * Φ_L u * 1 := by rw [ENNReal.inv_mul_cancel hD0 hDtop]
      _ = Φ_L u / J_e u := by rw [mul_one, ENNReal.div_eq_inv_mul]

/--
Theorem 1d (Untruncated Geometric-Series Stochastic SMS + DRiPPI MIS Unbiasedness,
and Strict Negative Bias of Hard-Capped M-Step Bernoulli Truncation):
Part 1: In an untruncated geometric trial with per-attempt discovery probability `P_b ∈ (0, 1]`,
the expected reciprocal-probability weight is the infinite geometric series
`∑' k : ℕ, (1 - P_b)^k = 1 / P_b`. Multiplying by the discovery probability `P_b` recovers
the exact deterministic MIS weight `N₂`, preserving strict unbiasedness.
Part 2: Truncating the geometric trial at `M` steps yields the finite partial sum
`∑ k ∈ Finset.range M, (1 - P_b)^k = (1 - (1 - P_b)^M) / P_b`, which is STRICTLY LESS
than the infinite series `∑' k : ℕ, (1 - P_b)^k = 1 / P_b` whenever `0 < P_b < 1`,
proving that hard-capped Bernoulli SMS is strictly biased.
-/
theorem stochastic_sms_mis_untruncated_unbiased
    {N₁ N₂ Φ_L J_e J_Φ p₁ P_b : ℝ}
    (hJe : J_e ≠ 0) (hPb0 : 0 < P_b) (hPb1 : P_b ≤ 1)
    (hD : N₁ * p₁ + N₂ * (J_Φ / J_e) ≠ 0) :
    let D := N₁ * p₁ + N₂ * (J_Φ / J_e)
    let E_geom := ∑' k : ℕ, (1 - P_b) ^ k
    (N₁ * (Φ_L / (J_e * D)) * p₁)
      + (N₂ * P_b * E_geom * (Φ_L / (J_e * D)) * (J_Φ / J_e)) = Φ_L / J_e := by
  intro D E_geom
  have htsum : E_geom = 1 / P_b := by
    dsimp only [E_geom]
    rw [tsum_geometric_of_lt_one (by linarith) (by linarith)]
    have hsub : 1 - (1 - P_b) = P_b := by ring
    rw [hsub, one_div]
  rw [htsum]
  have hPb_cancel : N₂ * P_b * (1 / P_b) = N₂ := by field_simp [ne_of_gt hPb0]
  rw [hPb_cancel]
  exact sds_mis_pointwise_cancel hJe hD

theorem truncated_bernoulli_strict_bias
    {P_b : ℝ} (M : ℕ) (hPb0 : 0 < P_b) (hPb1 : P_b < 1) :
    (∑ k ∈ Finset.range M, (1 - P_b) ^ k) = (1 - (1 - P_b) ^ M) / P_b ∧
    (∑ k ∈ Finset.range M, (1 - P_b) ^ k) < ∑' k : ℕ, (1 - P_b) ^ k := by
  have hne : (1 - P_b : ℝ) ≠ 1 := by linarith
  have hpartial : (∑ k ∈ Finset.range M, (1 - P_b) ^ k) = (1 - (1 - P_b) ^ M) / P_b := by
    rw [geom_sum_eq hne]
    have h1 : (1 - P_b) - 1 = -P_b := by ring
    rw [h1]
    field_simp [ne_of_gt hPb0]
    ring
  have hinf : (∑' k : ℕ, (1 - P_b) ^ k) = 1 / P_b := by
    rw [tsum_geometric_of_lt_one (by linarith) (by linarith)]
    have hsub : 1 - (1 - P_b) = P_b := by ring
    rw [hsub, one_div]
  refine ⟨hpartial, ?_⟩
  rw [hpartial, hinf]
  have hpow : 0 < (1 - P_b) ^ M := pow_pos (by linarith) M
  exact div_lt_div_of_pos_right (by linarith) hPb0

end DRiPPI
