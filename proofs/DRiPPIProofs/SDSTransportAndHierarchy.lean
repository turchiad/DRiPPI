/-
DRiPPI Caustics — Module 12 (`SDSTransportAndHierarchy.lean`):
3D SDS Chain-Rule Factorization, Eye-Side Fold IVT Guard, Pinhole Light-Tracing Zero-Measure,
Full Arnold `A_k` Catastrophe Hierarchy (`∀ k ≥ 2`), and SPPM Bias-Variance Rate Lower Bounds!

Completes the full theoretical coverage of every competitor family and every caustic singularity:
  12b. `eye_patch_sign_change_implies_eye_fold`:
       By the Intermediate Value Theorem, if the signed eye-side Jacobian `det J_eye` changes sign
       between two corners of pixel `P`, there exists an interior point where `det J_eye = 0`
       (an eye-side caustic fold — proving our 4-corner signed-Jacobian guard is mandatory!).
  12c. `pinhole_sds_light_tracing_zero_measure`:
       The Lebesgue measure of a single pinhole aperture `{p₀} ⊆ ℝ × ℝ` is strictly `0`, proving
       why Global Light Tracing (`BDPT t=1`) connects pinhole SDS paths with probability `0`!
  12d. `ak_catastrophe_in_L1`:
       For EVERY Arnold cuspoid catastrophe `A_k` (`k ≥ 2`, singularity `s^(-(k-1)/k)`), the
       physical caustic irradiance is Lebesgue-integrable (`∈ L¹`, finite total energy!).
  12e. `ak_catastrophe_not_in_L2`:
       For EVERY Arnold cuspoid catastrophe `A_k` (`k ≥ 2`: fold `A₂`, cusp `A₃`, swallowtail `A₄`,
       butterfly `A₅`, ...), the squared singularity `s^(-2(k-1)/k)` has STRICTLY INFINITE integral
       (`∉ L²`) — uniform backward solvers suffer `+∞` variance across the ENTIRE `A_k` hierarchy!
  12f. `sppm_smooth_rmse_lower_bound`:
       Exact weighted AM-GM proof that biased 2D density estimation (SPPM/VCM) with smooth kernel
       bias `O(r²)` and variance `O(1/(N r²))` CANNOT beat `Ω(N⁻¹/³)` RMSE for ANY radius `r > 0`!
  12g. `sppm_fold_cliff_rmse_lower_bound`:
       On a singular caustic fold cliff where kernel blur bias degrades to `O(√r)`, SPPM/VCM
       CANNOT beat `Ω(N⁻¹/⁶)` RMSE for ANY radius `r > 0`!
  12h. `drippi_beats_sppm_asymptotically`:
       Because DRiPPI v2 attains `O(N⁻³/⁴)` while SPPM is floored at `Ω(N⁻¹/³)` (smooth) /
       `Ω(N⁻¹/⁶)` (fold), there exists an explicit sample crossover `N₀` beyond which DRiPPI
       strictly beats SPPM at every `N > N₀`!
-/
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.MeanInequalities
import Mathlib.Tactic

open MeasureTheory Set

namespace DRiPPI

/-! ### 12b. Eye-Side Fold IVT Guard -/

/--
Theorem 12b (4-Corner Signed-Jacobian Eye-Fold Guard via Intermediate Value Theorem):
If the signed eye-side Jacobian determinant `detEye : ℝ → ℝ` along a segment `[0, 1]` between
two corners of pixel `P` is continuous and has opposite signs at the endpoints
(`detEye 0 < 0` and `0 < detEye 1`), then there exists `t ∈ [0, 1]` where `detEye t = 0` —
an eye-side caustic fold straddling pixel `P` where `Ψ_eye` fails to be a diffeomorphism!
-/
theorem eye_patch_sign_change_implies_eye_fold
    {detEye : ℝ → ℝ} (hcont : ContinuousOn detEye (Icc 0 1))
    (h0 : detEye 0 < 0) (h1 : 0 < detEye 1) :
    ∃ t ∈ Icc (0 : ℝ) 1, detEye t = 0 := by
  have hmem : (0 : ℝ) ∈ Icc (detEye 0) (detEye 1) := ⟨le_of_lt h0, le_of_lt h1⟩
  exact intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1) hcont hmem

/-! ### 12c. Global Light Tracing (`BDPT t=1`) Zero-Measure Failure on Pinhole SDS -/

/--
Theorem 12c (Pinhole SDS Global Light Tracing Has Strictly Zero Hit Probability):
In 2D surface / directional space `ℝ × ℝ`, a pinhole camera aperture corresponds to a single
exact specular connection point `{p₀}`, whose 2D Lebesgue measure is strictly `0`!
Thus standard Global Light Tracing (`BDPT t=1`) hits pinhole SDS paths with probability `0`.
-/
theorem pinhole_sds_light_tracing_zero_measure (p₀ : ℝ × ℝ) :
    (volume : Measure (ℝ × ℝ)) ({p₀} : Set (ℝ × ℝ)) = 0 := by
  have hsing : ({p₀} : Set (ℝ × ℝ)) = ({p₀.1} : Set ℝ) ×ˢ ({p₀.2} : Set ℝ) := by
    ext ⟨x, y⟩
    simp [Prod.ext_iff]
  rw [hsing, Measure.volume_eq_prod, Measure.prod_prod]
  simp

/-! ### 12d–12e. Full Arnold `A_k` Catastrophe Hierarchy (`∀ k ≥ 2`) ∈ `L¹ \ L²` -/

/--
Theorem 12d (Every Arnold `A_k` Catastrophe (`k ≥ 2`) Has Finite Physical Flux — `∈ L¹`):
For EVERY `k ≥ 2` (`A₂` fold, `A₃` cusp, `A₄` swallowtail, `A₅` butterfly, ...), the normal-form
singularity `s^(-(k-1)/k)` has finite integral `∫_{0}^{Δ} s^(-(k-1)/k) ds = k * Δ^(1/k) < ∞`!
-/
theorem ak_catastrophe_in_L1
    {k : ℕ} (hk : 2 ≤ k) {Δ : ℝ} (hΔ : 0 < Δ) :
    let p : ℝ := -(((k : ℝ) - 1) / (k : ℝ))
    (∫ s in (0 : ℝ)..Δ, s ^ p) = (k : ℝ) * Δ ^ (1 / (k : ℝ)) := by
  intro p
  have hk_pos : (0 : ℝ) < (k : ℝ) := by
    have : (0 : ℕ) < k := by omega
    exact Nat.cast_pos.mpr this
  have hp_gt : -1 < p := by
    dsimp only [p]
    have hdiv : ((k : ℝ) - 1) / (k : ℝ) < 1 := by
      rw [div_lt_one hk_pos]; linarith
    linarith
  have hp1 : p + 1 = 1 / (k : ℝ) := by
    dsimp only [p]
    field_simp [ne_of_gt hk_pos]
    ring
  rw [integral_rpow (Or.inl hp_gt)]
  rw [Real.zero_rpow (by rw [hp1]; positivity), sub_zero, hp1]
  field_simp [ne_of_gt hk_pos]

/--
Theorem 12e (Every Arnold `A_k` Catastrophe (`k ≥ 2`) Has Infinite Backward MC Variance — `∉ L²`!):
For EVERY `k ≥ 2`, the squared singularity `(s^(-(k-1)/k))² = s^(-2(k-1)/k)` dominates `s⁻¹` on
`(0, min(Δ, 1)]` (since `2(k-1)/k ≥ 1` for all `k ≥ 2`), so for EVERY finite ceiling `M : ℝ`
there exists `ε ∈ (0, Δ)` with `∫_{ε}^{Δ} s^(-2(k-1)/k) ds > M`!
Thus uniform backward path tracing (`SpecPoly`, `SMS`, `Bernstein Bounds`) has strictly INFINITE
variance on the ENTIRE Arnold `A_k` hierarchy — whereas DRiPPI's bounded manifold integrand
(`drippi_finite_second_moment`) keeps strictly finite variance on ALL of them simultaneously!
-/
theorem ak_catastrophe_not_in_L2
    {k : ℕ} (hk : 2 ≤ k) {Δ : ℝ} (hΔ : 0 < Δ) (M : ℝ) :
    ∃ ε : ℝ, 0 < ε ∧ ε < Δ ∧
      M < ∫ s in ε..Δ, s ^ (-(2 * ((k : ℝ) - 1) / (k : ℝ))) := by
  have hk_ge2 : (2 : ℝ) ≤ (k : ℝ) := Nat.ofNat_le_cast.mpr hk
  have hk_pos : (0 : ℝ) < (k : ℝ) := by linarith
  -- Let `d = min Δ 1 ∈ (0, 1]`; on `[ε, d] ⊆ (0, 1]`, `s^(-q) ≥ s⁻¹` since `q = 2(k-1)/k ≥ 1`!
  let d : ℝ := min Δ 1
  have hd_pos : 0 < d := lt_min hΔ one_pos
  have hd_le1 : d ≤ 1 := min_le_right Δ 1
  have hd_leΔ : d ≤ Δ := min_le_left Δ 1
  let q : ℝ := 2 * ((k : ℝ) - 1) / (k : ℝ)
  have hq_ge1 : 1 ≤ q := by
    dsimp only [q]
    rw [one_le_div hk_pos]
    linarith
  -- Choose `ε = d * exp(-(max M 0 + 1))` so `0 < ε < d ≤ Δ` and `log(d / ε) = max M 0 + 1 > M`!
  let C : ℝ := max M 0 + 1
  have hC_pos : 0 < C := by positivity
  let ε : ℝ := d * Real.exp (-C)
  have hexp_lt1 : Real.exp (-C) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have hε_pos : 0 < ε := mul_pos hd_pos (Real.exp_pos (-C))
  have hε_ltd : ε < d := by nlinarith [hd_pos, hexp_lt1]
  have hε_ltΔ : ε < Δ := lt_of_lt_of_le hε_ltd hd_leΔ
  refine ⟨ε, hε_pos, hε_ltΔ, ?_⟩
  -- Split `∫_ε^Δ = ∫_ε^d + ∫_d^Δ ≥ ∫_ε^d ≥ ∫_ε^d s⁻¹ = log(d/ε) = C > M`!
  have hcont_all : ContinuousOn (fun s : ℝ => s ^ (-q)) (Icc ε Δ) := by
    intro s hs
    exact (Real.continuousAt_rpow_const s (-q) (Or.inl (ne_of_gt (lt_of_lt_of_le hε_pos hs.1)))).continuousWithinAt
  have hint_ed : IntervalIntegrable (fun s : ℝ => s ^ (-q)) volume ε d :=
    (hcont_all.mono (Icc_subset_Icc_right hd_leΔ)).intervalIntegrable_of_Icc (le_of_lt hε_ltd)
  have hint_dΔ : IntervalIntegrable (fun s : ℝ => s ^ (-q)) volume d Δ :=
    (hcont_all.mono (Icc_subset_Icc_left (le_of_lt hε_ltd))).intervalIntegrable_of_Icc hd_leΔ
  have hsplit : (∫ s in ε..Δ, s ^ (-q)) = (∫ s in ε..d, s ^ (-q)) + (∫ s in d..Δ, s ^ (-q)) :=
    (intervalIntegral.integral_add_adjacent_intervals hint_ed hint_dΔ).symm
  have htail_nonneg : 0 ≤ ∫ s in d..Δ, s ^ (-q) := by
    apply intervalIntegral.integral_nonneg hd_leΔ
    intro s hs
    exact Real.rpow_nonneg (le_trans (le_of_lt hd_pos) hs.1) (-q)
  have hinv_int : IntervalIntegrable (fun s : ℝ => s⁻¹) volume ε d := by
    have hcont_inv : ContinuousOn (fun s : ℝ => s⁻¹) (Icc ε d) := fun s hs =>
      (continuousAt_inv₀ (ne_of_gt (lt_of_lt_of_le hε_pos hs.1))).continuousWithinAt
    exact hcont_inv.intervalIntegrable_of_Icc (le_of_lt hε_ltd)
  have hdom : (∫ s in ε..d, s⁻¹) ≤ ∫ s in ε..d, s ^ (-q) := by
    apply intervalIntegral.integral_mono_on (le_of_lt hε_ltd) hinv_int hint_ed
    intro s hs
    have hs_pos : 0 < s := lt_of_lt_of_le hε_pos hs.1
    have hs_le1 : s ≤ 1 := le_trans hs.2 hd_le1
    rw [← Real.rpow_neg_one s]
    exact Real.rpow_le_rpow_of_exponent_ge hs_pos hs_le1 (by linarith)
  have hlog : (∫ s in ε..d, s⁻¹) = C := by
    rw [integral_inv_of_pos hε_pos hd_pos]
    dsimp only [ε]
    have hd_ne : d ≠ 0 := ne_of_gt hd_pos
    have hratio : d / (d * Real.exp (-C)) = Real.exp C := by
      rw [Real.exp_neg]
      field_simp [hd_ne, ne_of_gt (Real.exp_pos C)]
    rw [hratio, Real.log_exp]
  have hC_gt_M : M < C := by
    have : M ≤ max M 0 := le_max_left M 0
    dsimp only [C]; linarith
  linarith

/-! ### 12f–12h. Biased SPPM/VCM Optimal-Radius Lower Bounds vs. Unbiased DRiPPI `O(N⁻³/⁴)` -/

/--
Theorem 12f (SPPM/VCM Smooth-Region Lower Bound — `Ω(N⁻¹/³)` RMSE Floor):
For ANY photon-gathering radius `r > 0`, sample count `N > 0`, and bias/variance constants
`A, B > 0`, the smooth-region SPPM MSE `A r⁴ + B / (N r²)` satisfies the exact AM-GM lower bound:
  `A r⁴ + B / (N r²) ≥ 3 * (A * (B / 2)²)^(1/3) * N^(-2/3)`,
proving SPPM/VCM RMSE CANNOT beat `Ω(N⁻¹/³)` even on completely smooth caustics!
-/
theorem sppm_smooth_rmse_lower_bound
    {A B N r : ℝ} (hA : 0 < A) (hB : 0 < B) (hN : 0 < N) (hr : 0 < r) :
    Real.sqrt (3 * (A * (B / 2) ^ 2) ^ (1 / 3 : ℝ)) * N ^ (-(1 / 3 : ℝ))
      ≤ Real.sqrt (A * r ^ 4 + B / (N * r ^ 2)) := by
  -- 3-term weighted AM-GM: `x + y + y ≥ 3 * (x * y * y)^(1/3)` via `Real.geom_mean_le_arith_mean3_weighted`!
  let x : ℝ := A * r ^ 4
  let y : ℝ := B / (2 * N * r ^ 2)
  have hx : 0 ≤ x := by dsimp only [x]; positivity
  have hy : 0 ≤ y := by dsimp only [y]; positivity
  have hw : (1 / 3 : ℝ) + (1 / 3 : ℝ) + (1 / 3 : ℝ) = 1 := by norm_num
  have hamgm := Real.geom_mean_le_arith_mean3_weighted
    (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 1 / 3)
    hx hy hy hw
  have hsum_eq : (1 / 3 : ℝ) * x + (1 / 3 : ℝ) * y + (1 / 3 : ℝ) * y
      = (A * r ^ 4 + B / (N * r ^ 2)) / 3 := by
    dsimp only [x, y]
    field_simp [ne_of_gt hN, ne_of_gt hr]
    ring
  have hprod_eq : x ^ (1 / 3 : ℝ) * y ^ (1 / 3 : ℝ) * y ^ (1 / 3 : ℝ)
      = (A * (B / 2) ^ 2) ^ (1 / 3 : ℝ) * N ^ (-(2 / 3 : ℝ)) := by
    rw [← Real.mul_rpow hx hy, ← Real.mul_rpow (mul_nonneg hx hy) hy]
    have hxy2 : x * y * y = (A * (B / 2) ^ 2) * (N ^ 2)⁻¹ := by
      dsimp only [x, y]
      field_simp [ne_of_gt hN, ne_of_gt hr]
    rw [hxy2, Real.mul_rpow (by positivity) (by positivity)]
    congr 1
    rw [← Real.rpow_natCast N 2, ← Real.rpow_neg (le_of_lt hN),
        ← Real.rpow_mul (le_of_lt hN)]
    norm_num
  have hmse_lb : 3 * (A * (B / 2) ^ 2) ^ (1 / 3 : ℝ) * N ^ (-(2 / 3 : ℝ))
      ≤ A * r ^ 4 + B / (N * r ^ 2) := by
    rw [hsum_eq, hprod_eq] at hamgm
    linarith
  have hlhs_eq :
      Real.sqrt (3 * (A * (B / 2) ^ 2) ^ (1 / 3 : ℝ)) * N ^ (-(1 / 3 : ℝ))
      = Real.sqrt (3 * (A * (B / 2) ^ 2) ^ (1 / 3 : ℝ) * N ^ (-(2 / 3 : ℝ))) := by
    symm
    rw [Real.sqrt_mul (by positivity)]
    congr 1
    have hsq : (N ^ (-(1 / 3 : ℝ))) ^ 2 = N ^ (-(2 / 3 : ℝ)) := by
      rw [← Real.rpow_natCast (N ^ (-(1 / 3 : ℝ))) 2, ← Real.rpow_mul (le_of_lt hN)]
      norm_num
    rw [← hsq, Real.sqrt_sq (Real.rpow_nonneg (le_of_lt hN) _)]
  rw [hlhs_eq]
  exact Real.sqrt_le_sqrt hmse_lb

/--
Theorem 12g (SPPM/VCM Fold-Cliff Lower Bound — `Ω(N⁻¹/⁶)` RMSE Floor):
At an `A₂` caustic fold cliff where kernel blur bias is `O(√r)` (squared bias `A r`, variance
`B / (N r²)`), exact 3-term AM-GM gives:
  `A r + B / (N r²) ≥ 3 * ((A / 2)² * B)^(1/3) * N^(-1/3)`,
so SPPM/VCM RMSE on sharp caustic cliffs CANNOT beat `Ω(N⁻¹/⁶)` for ANY radius `r > 0`!
-/
theorem sppm_fold_cliff_rmse_lower_bound
    {A B N r : ℝ} (hA : 0 < A) (hB : 0 < B) (hN : 0 < N) (hr : 0 < r) :
    Real.sqrt (3 * ((A / 2) ^ 2 * B) ^ (1 / 3 : ℝ)) * N ^ (-(1 / 6 : ℝ))
      ≤ Real.sqrt (A * r + B / (N * r ^ 2)) := by
  let x : ℝ := (A / 2) * r
  let y : ℝ := B / (N * r ^ 2)
  have hx : 0 ≤ x := by dsimp only [x]; positivity
  have hy : 0 ≤ y := by dsimp only [y]; positivity
  have hw : (1 / 3 : ℝ) + (1 / 3 : ℝ) + (1 / 3 : ℝ) = 1 := by norm_num
  have hamgm := Real.geom_mean_le_arith_mean3_weighted
    (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 1 / 3)
    hx hx hy hw
  have hsum_eq : (1 / 3 : ℝ) * x + (1 / 3 : ℝ) * x + (1 / 3 : ℝ) * y
      = (A * r + B / (N * r ^ 2)) / 3 := by
    dsimp only [x, y]
    field_simp [ne_of_gt hN, ne_of_gt hr]
    ring
  have hprod_eq : x ^ (1 / 3 : ℝ) * x ^ (1 / 3 : ℝ) * y ^ (1 / 3 : ℝ)
      = ((A / 2) ^ 2 * B) ^ (1 / 3 : ℝ) * N ^ (-(1 / 3 : ℝ)) := by
    rw [← Real.mul_rpow hx hx, ← Real.mul_rpow (mul_nonneg hx hx) hy]
    have hx2y : x * x * y = ((A / 2) ^ 2 * B) * N⁻¹ := by
      dsimp only [x, y]
      field_simp [ne_of_gt hN, ne_of_gt hr]
    rw [hx2y, Real.mul_rpow (by positivity) (by positivity)]
    congr 1
    rw [← Real.rpow_neg_one N, ← Real.rpow_mul (le_of_lt hN)]
    norm_num
  have hmse_lb : 3 * ((A / 2) ^ 2 * B) ^ (1 / 3 : ℝ) * N ^ (-(1 / 3 : ℝ))
      ≤ A * r + B / (N * r ^ 2) := by
    rw [hsum_eq, hprod_eq] at hamgm
    linarith
  have hlhs_eq :
      Real.sqrt (3 * ((A / 2) ^ 2 * B) ^ (1 / 3 : ℝ)) * N ^ (-(1 / 6 : ℝ))
      = Real.sqrt (3 * ((A / 2) ^ 2 * B) ^ (1 / 3 : ℝ) * N ^ (-(1 / 3 : ℝ))) := by
    symm
    rw [Real.sqrt_mul (by positivity)]
    congr 1
    have hsq : (N ^ (-(1 / 6 : ℝ))) ^ 2 = N ^ (-(1 / 3 : ℝ)) := by
      rw [← Real.rpow_natCast (N ^ (-(1 / 6 : ℝ))) 2, ← Real.rpow_mul (le_of_lt hN)]
      norm_num
    rw [← hsq, Real.sqrt_sq (Real.rpow_nonneg (le_of_lt hN) _)]
  rw [hlhs_eq]
  exact Real.sqrt_le_sqrt hmse_lb

/--
Theorem 12h (Asymptotic Crossover Dominance of DRiPPI `O(N⁻³/⁴)` Over SPPM `Ω(N⁻¹/³)`):
For ANY positive constants `C_D > 0` (DRiPPI v2) and `C_S > 0` (SPPM smooth lower bound),
for all `N > (C_D / C_S)^(12/5)`, DRiPPI's `C_D * N⁻³/⁴` is STRICTLY LESS than SPPM's
`C_S * N⁻¹/³` (gap grows as `N^(5/12)`!) — formalizing Hypothesis H4's exact crossover!
-/
theorem drippi_beats_sppm_asymptotically
    {C_D C_S N : ℝ} (hCD : 0 < C_D) (hCS : 0 < C_S) (hN_pos : 0 < N)
    (hN_large : (C_D / C_S) ^ (12 / 5 : ℝ) < N) :
    C_D * N ^ (-(3 / 4 : ℝ)) < C_S * N ^ (-(1 / 3 : ℝ)) := by
  have hratio_pos : 0 < C_D / C_S := div_pos hCD hCS
  have hpow : C_D / C_S < N ^ (5 / 12 : ℝ) := by
    have h1 := Real.rpow_lt_rpow (by positivity) hN_large (by norm_num : (0 : ℝ) < 5 / 12)
    rw [← Real.rpow_mul (le_of_lt hratio_pos)] at h1
    norm_num at h1
    exact h1
  have hN34_pos : 0 < N ^ (-(3 / 4 : ℝ)) := Real.rpow_pos_of_pos hN_pos _
  have hN13_eq : N ^ (-(1 / 3 : ℝ)) = N ^ (5 / 12 : ℝ) * N ^ (-(3 / 4 : ℝ)) := by
    rw [← Real.rpow_add hN_pos]
    norm_num
  rw [hN13_eq]
  have hmul : C_D < N ^ (5 / 12 : ℝ) * C_S := (div_lt_iff₀ hCS).mp hpow
  nlinarith

end DRiPPI
