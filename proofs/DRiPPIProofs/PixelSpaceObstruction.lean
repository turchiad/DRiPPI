/-
DRiPPI Caustics — Module 9 (`PixelSpaceObstruction.lean`):
The Pixel-Space Discretization Obstruction Theorem vs. Manifold-Space Open-Set Robustness!

Directly answers the foundational question:
  "Can A₂ folds / A₃ cusps be discretized directly in pixel space to eliminate infinite variance?"

Machine-checked verdict (9 theorems):
  9a. POSITIVE 1D CASE (`pixel_space_exact_warp_1d_zero_variance`):
      If the EXACT fold position `s* = 0` is known with ZERO geometric error, the 1D pixel-space
      warp `q*(s) = 1 / (2 √Δ √s)` cancels `1 / (2 √s)` identically (zero variance!).
  9b. 1D PIXEL-SPACE FRAGILITY / OBSTRUCTION THEOREM (`pixel_space_misalignment_infinite_variance`):
      For ANY pixel-space proposal density `q(s)` that is bounded above (`0 < q(s) ≤ Q_max`) on
      ANY right-neighborhood `(s*, s* + ε]` of the true fold `s*` — which happens AUTOMATICALLY
      whenever ANY pixel-space discretization misses `s*` by even an arbitrarily tiny `δ > 0`! —
      the importance-sampled second moment `∫ f(s)² / q(s) ds` is STILL NON-INTEGRABLE (`= +∞`,
      STRICT INFINITE VARIANCE)!
  9c. 2D CURVED-FOLD DISCRETIZATION OBSTRUCTION (`pixel_space_curved_2d_discretization_fails`):
      On a 2D pixel with a curved fold `y = γ(x)` (e.g., `γ(x) = ½ c x²`), ANY discrete
      pixel-space proposal `q(x, y)` bounded above by `Q_max` on a positive-width misaligned
      crescent strip `{(x, y) | x ∈ (x₁, x₂], γ(x) < y ≤ γ(x) + ε}` STILL HAS STRICTLY
      INFINITE 2D VARIANCE under `volume.prod volume`!
  9d. A₃ CUSP PIXEL-SPACE OBSTRUCTION (`pixel_space_a3_cusp_obstruction`):
      Same exact impossibility for ANY bounded-above pixel-space proposal on an A₃ cusp `r⁻²/³`!
  9e. CONTRAST — MANIFOLD-SPACE OPEN-SET ROBUSTNESS (`manifold_preimage_open_set_robustness`):
      In manifold / light-direction space `W_ω` (DRiPPI), ANY coarse density `p₁(u) ≥ p_min > 0`
      on an open neighborhood of the fold pre-image (tolerant to arbitrary O(1) geometric shift
      and coarse 3×3 discretization!) guarantees STRICTLY FINITE VARIANCE!
-/
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.LocalExtr.Rolle
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Tactic
import DRiPPIProofs.FiniteVariance

open MeasureTheory Set Real

namespace DRiPPI

/--
Theorem 9a (Positive 1D Exact-Alignment Case):
If the exact fold coordinate `s* = 0` is known with ZERO error, the exact 1D pixel-space
importance density `q*(s) = 1 / (2 √Δ √s)` cancels `f(s) = 1 / (2 √s)` identically on `(0, Δ]`,
producing a constant (zero-variance!) estimator `f(s) / q*(s) = √Δ`.
-/
theorem pixel_space_exact_warp_1d_zero_variance
    {Δ s : ℝ} (hΔ : 0 < Δ) (hs : 0 < s) :
    ((1 / 2 : ℝ) * s ^ (-(1 / 2 : ℝ))) / ((1 / (2 * Real.sqrt Δ)) * s ^ (-(1 / 2 : ℝ)))
      = Real.sqrt Δ := by
  have hs_ne : s ^ (-(1 / 2 : ℝ)) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hs _)
  have hΔ_ne : Real.sqrt Δ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hΔ)
  field_simp [hs_ne, hΔ_ne]

/--
Theorem 9b (1D Pixel-Space Misalignment Obstruction / Infinite-Variance Theorem):
Suppose the true A₂ fold lies at `s* ∈ ℝ`, giving integrand `f(s) = ½ (s - s*)^(-1/2)` on
`(s*, s* + ε]` (`ε > 0`). For ANY pixel-space importance density `q : ℝ → ℝ` satisfying
`0 < q(s) ≤ Q_max` on `(s*, s* + ε]` (which holds AUTOMATICALLY whenever a discretized
pixel-space fold curve `s̃ ≠ s*` misses the true fold by ANY positive error `δ = |s* - s̃| > 0`,
e.g. `q(s) = ½ |s - s̃|^(-1/2) ≤ ½ (δ/2)^(-1/2)` for `ε = δ/2`!), the importance-sampled
second moment `f(s)² / q(s)` is NOT Lebesgue integrable on `(s*, s* + ε]` (STRICT INFINITE VARIANCE!).
-/
theorem pixel_space_misalignment_infinite_variance
    {s_star ε Q_max : ℝ} (hε : 0 < ε) (hQ : 0 < Q_max)
    {q : ℝ → ℝ}
    (hq_pos : ∀ s ∈ Ioc s_star (s_star + ε), 0 < q s)
    (hq_ub : ∀ s ∈ Ioc s_star (s_star + ε), q s ≤ Q_max) :
    ¬ IntegrableOn
        (fun s : ℝ => (((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2) / q s)
        (Ioc s_star (s_star + ε)) volume := by
  intro hInt
  -- Lower-bound `f(s)² / q(s) ≥ (1 / Q_max) * f(s)²` on `(s*, s* + ε]`, then shift by `-s*`!
  have hLower : IntegrableOn
      (fun s : ℝ => (((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2) / Q_max)
      (Ioc s_star (s_star + ε)) volume := by
    refine hInt.mono' ?_ ?_
    · have hm : Measurable (fun s : ℝ => (((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2) / Q_max) := by
        fun_prop
      exact hm.aestronglyMeasurable
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
      have hnum_nn : 0 ≤ ((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2 := sq_nonneg _
      have hq_p : 0 < q s := hq_pos s hs
      have hq_le : q s ≤ Q_max := hq_ub s hs
      rw [Real.norm_of_nonneg (div_nonneg hnum_nn (le_of_lt hQ))]
      exact div_le_div_of_nonneg_left hnum_nn hq_p hq_le
  have hMul : IntegrableOn
      (fun s : ℝ => ((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2)
      (Ioc s_star (s_star + ε)) volume := by
    have h1 : IntegrableOn
        (fun s : ℝ => Q_max * ((((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2) / Q_max))
        (Ioc s_star (s_star + ε)) volume := hLower.const_mul Q_max
    refine h1.congr_fun ?_ measurableSet_Ioc
    intro s _; dsimp only; field_simp [ne_of_gt hQ]
  -- Translate `(s*, s* + ε]` back to `(0, ε]` via `IntervalIntegrable.comp_add_right`!
  have hShift : IntegrableOn (fun t : ℝ => ((1 / 2 : ℝ) * t ^ (-(1 / 2 : ℝ))) ^ 2)
      (Ioc 0 ε) volume := by
    have hIntI : IntervalIntegrable
        (fun s : ℝ => ((1 / 2 : ℝ) * (s - s_star) ^ (-(1 / 2 : ℝ))) ^ 2) volume s_star (s_star + ε) :=
      (intervalIntegrable_iff_integrableOn_Ioc_of_le (by linarith)).mpr hMul
    have htr : IntervalIntegrable
        (fun t : ℝ => ((1 / 2 : ℝ) * ((t + s_star) - s_star) ^ (-(1 / 2 : ℝ))) ^ 2)
        volume (s_star - s_star) ((s_star + ε) - s_star) :=
      hIntI.comp_add_right s_star
    have htr0 : IntervalIntegrable
        (fun t : ℝ => ((1 / 2 : ℝ) * ((t + s_star) - s_star) ^ (-(1 / 2 : ℝ))) ^ 2)
        volume 0 ε := by
      simpa [sub_self, add_sub_cancel_left] using htr
    have hmap : IntegrableOn
        (fun t : ℝ => ((1 / 2 : ℝ) * ((t + s_star) - s_star) ^ (-(1 / 2 : ℝ))) ^ 2)
        (Ioc 0 ε) volume :=
      (intervalIntegrable_iff_integrableOn_Ioc_of_le (le_of_lt hε)).mp htr0
    refine hmap.congr_fun ?_ measurableSet_Ioc
    intro t _; simp
  exact a2_fold_uniform_not_in_L2 hε hShift

/--
Theorem 9c (2D Curved-Fold Pixel-Space Discretization Obstruction Theorem):
On a 2D pixel strip where the true fold curve is `y = γ(x)` (`x ∈ (x₁, x₂]`, `x₁ < x₂`)
and ANY discrete pixel-space proposal density `q(x, y)` is bounded above (`0 < q(x, y) ≤ Q_max`)
on the curved lit strip `{(x, y) | x ∈ (x₁, x₂], γ(x) < y ≤ γ(x) + ε}` (e.g., whenever ANY
straight-line or piecewise-linear pixel-space fold approximation misses a curved fold `γ(x)`
on an interval `(x₁, x₂]`!), the 2D importance-sampled second moment is STRICTLY INFINITE
(non-integrable on the sheared strip under 2D product measure `volume.prod volume`)!
-/
theorem pixel_space_curved_2d_discretization_fails
    {x₁ x₂ ε Q_max : ℝ} (hx : x₁ < x₂) (hε : 0 < ε) (hQ : 0 < Q_max)
    (γ : ℝ → ℝ)
    {q : ℝ × ℝ → ℝ}
    (hq_pos : ∀ x ∈ Ioc x₁ x₂, ∀ t ∈ Ioc 0 ε, 0 < q (x, γ x + t))
    (hq_ub : ∀ x ∈ Ioc x₁ x₂, ∀ t ∈ Ioc 0 ε, q (x, γ x + t) ≤ Q_max) :
    ¬ IntegrableOn
        (fun p : ℝ × ℝ => (((1 / 2 : ℝ) * p.2 ^ (-(1 / 2 : ℝ))) ^ 2) / q (p.1, γ p.1 + p.2))
        (Ioc x₁ x₂ ×ˢ Ioc 0 ε) (volume.prod volume) := by
  intro h2D
  have hProd : Integrable
      (fun p : ℝ × ℝ => (((1 / 2 : ℝ) * p.2 ^ (-(1 / 2 : ℝ))) ^ 2) / q (p.1, γ p.1 + p.2))
      ((volume.restrict (Ioc x₁ x₂)).prod (volume.restrict (Ioc 0 ε))) := by
    rw [Measure.prod_restrict]
    exact h2D
  have hAE := hProd.prod_right_ae
  have hne : (volume.restrict (Ioc x₁ x₂)) ≠ 0 := by
    intro hzero
    have hvol : volume (Ioc x₁ x₂) = 0 := by
      have h1 : (volume.restrict (Ioc x₁ x₂)) Set.univ = 0 := by simp [hzero]
      simpa using h1
    rw [Real.volume_Ioc] at hvol
    have hpos : (0 : ENNReal) < ENNReal.ofReal (x₂ - x₁) :=
      ENNReal.ofReal_pos.mpr (sub_pos.mpr hx)
    exact (ne_of_gt hpos) hvol
  have : NeZero (volume.restrict (Ioc x₁ x₂)) := ⟨hne⟩
  -- Pick a.e. `x ∈ (x₁, x₂]` where the vertical slice is integrable!
  have hBoth : ∀ᵐ x ∂(volume.restrict (Ioc x₁ x₂)),
      x ∈ Ioc x₁ x₂ ∧
      Integrable (fun t : ℝ => (((1 / 2 : ℝ) * t ^ (-(1 / 2 : ℝ))) ^ 2) / q (x, γ x + t))
        (volume.restrict (Ioc 0 ε)) :=
    (ae_restrict_mem measurableSet_Ioc).and hAE
  obtain ⟨x, hx_mem, hSlice⟩ := hBoth.exists
  have hZeroShift : ¬ IntegrableOn
      (fun t : ℝ => (((1 / 2 : ℝ) * (t - 0) ^ (-(1 / 2 : ℝ))) ^ 2) / q (x, γ x + t))
      (Ioc 0 (0 + ε)) volume :=
    pixel_space_misalignment_infinite_variance hε hQ
      (fun t ht => hq_pos x hx_mem t (by simpa using ht))
      (fun t ht => hq_ub x hx_mem t (by simpa using ht))
  apply hZeroShift
  have hSlice' : IntegrableOn
      (fun t : ℝ => (((1 / 2 : ℝ) * (t - 0) ^ (-(1 / 2 : ℝ))) ^ 2) / q (x, γ x + t))
      (Ioc 0 (0 + ε)) volume := by
    simpa [IntegrableOn, sub_zero, zero_add] using hSlice
  exact hSlice'

/--
Theorem 9d (A₃ Cusp Pixel-Space Obstruction Theorem):
For ANY pixel-space proposal density `q(r)` bounded above (`0 < q(r) ≤ Q_max`) on `(0, ε]`
near an A₃ cusp ridge `g(r) = r^(-2/3)` (which holds automatically for any misaligned or
defensive pixel-space discretization), the importance-sampled second moment `g(r)² / q(r)`
is strictly NON-integrable (`= +∞`, infinite variance!).
-/
theorem pixel_space_a3_cusp_obstruction
    {ε Q_max : ℝ} (hε : 0 < ε) (hQ : 0 < Q_max)
    {q : ℝ → ℝ}
    (hq_pos : ∀ r ∈ Ioc 0 ε, 0 < q r)
    (hq_ub : ∀ r ∈ Ioc 0 ε, q r ≤ Q_max) :
    ¬ IntegrableOn (fun r : ℝ => ((r ^ (-(2 / 3 : ℝ))) ^ 2) / q r) (Ioc 0 ε) volume := by
  intro hInt
  have hLower : IntegrableOn (fun r : ℝ => ((r ^ (-(2 / 3 : ℝ))) ^ 2) / Q_max) (Ioc 0 ε) volume := by
    refine hInt.mono' ?_ ?_
    · have hm : Measurable (fun r : ℝ => ((r ^ (-(2 / 3 : ℝ))) ^ 2) / Q_max) := by fun_prop
      exact hm.aestronglyMeasurable
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with r hr
      have hnum_nn : 0 ≤ (r ^ (-(2 / 3 : ℝ))) ^ 2 := sq_nonneg _
      have hq_p : 0 < q r := hq_pos r hr
      have hq_le : q r ≤ Q_max := hq_ub r hr
      rw [Real.norm_of_nonneg (div_nonneg hnum_nn (le_of_lt hQ))]
      exact div_le_div_of_nonneg_left hnum_nn hq_p hq_le
  have hMul : IntegrableOn (fun r : ℝ => (r ^ (-(2 / 3 : ℝ))) ^ 2) (Ioc 0 ε) volume := by
    have h1 : IntegrableOn (fun r : ℝ => Q_max * (((r ^ (-(2 / 3 : ℝ))) ^ 2) / Q_max))
        (Ioc 0 ε) volume := hLower.const_mul Q_max
    refine h1.congr_fun ?_ measurableSet_Ioc
    intro r _; dsimp only; field_simp [ne_of_gt hQ]
  exact a3_cusp_uniform_not_in_L2 hε hMul

/--
Theorem 9e (Contrast — Manifold-Space Open-Set Structural Stability of DRiPPI):
In stark contrast to pixel-space discretization's measure-zero fragility (Theorems 9b–9d),
in manifold / light-direction space `W_ω`, ANY coarse proposal density `p₁(u) ≥ p_min > 0`
covering an open neighborhood of the fold/cusp pre-image (regardless of O(1) center shift,
curved 2D fold geometry, A₃ cusp multiplicity, or crossing webs!) produces a strictly
finite second moment `∫⁻ g² dν ≤ (Φ_max / (N₁ * J_e_min * p_min))² < ⊤`!
-/
theorem manifold_preimage_open_set_robustness
    {M : Type*} [MeasurableSpace M] (ν : Measure M) [IsProbabilityMeasure ν]
    {N₁ N₂ Φ_max J_e_min p_min : ℝ}
    (hN₁ : 0 < N₁) (hN₂ : 0 ≤ N₂) (hJemin : 0 < J_e_min) (hpmin : 0 < p_min)
    {Φ_L J_e J_Φ p₁ : M → ℝ}
    (h_bounds : ∀ᵐ u ∂ν,
      0 ≤ Φ_L u ∧ Φ_L u ≤ Φ_max ∧ J_e_min ≤ J_e u ∧ 0 ≤ J_Φ u ∧ p_min ≤ p₁ u) :
    ∫⁻ u, (ENNReal.ofReal (Φ_L u / (J_e u * (N₁ * p₁ u + N₂ * (J_Φ u / J_e u))))) ^ 2 ∂ν < ⊤ := by
  let B : ENNReal := ENNReal.ofReal (Φ_max / (N₁ * J_e_min * p_min))
  refine drippi_finite_second_moment ν (B := B) ENNReal.ofReal_ne_top ?_
  filter_upwards [h_bounds] with u ⟨hΦ0, hΦle, hJele, hJΦ0, hp1le⟩
  exact ENNReal.ofReal_le_ofReal
    (sds_mis_uniform_bound hN₁ hN₂ hΦ0 hΦle hJemin hJele hJΦ0 hpmin hp1le)

/-! ### 9f. Transverse Curved-Fold Warp Impossibility & A₃ Cusp Curvature Blowup -/

/--
Theorem 9f-i (Exact Transverse Curved-Fold Warp Impossibility Theorem):
Suppose `γ` is a continuous true 2D caustic fold curve and `γ̃` is ANY continuous pixel-space
approximation (straight tangent, exact-curvature osculating parabola, degree-`k` Taylor
polynomial, or `M`-segment spline) used to define the exact curved transverse square-root
importance density:
  `q_γ̃(x, y) = c / √|y - γ̃(x)|`  (`c > 0`).
If `γ̃` differs from `γ` at EVEN A SINGLE POINT `x₀ ∈ (a, b)` (`γ(x₀) ≠ γ̃(x₀)`), then there
exists a positive-width 2D curved lit strip `(x₁, x₂] × (0, ε]` (`a ≤ x₁ < x₂ ≤ b, ε > 0`)
on which the 2D importance-sampled second moment is **STRICTLY INFINITE**!
In short: achieving finite 2D variance via a transverse pixel-space warp requires
`γ̃(x) = γ(x)` IDENTICALLY at every point `x` (zero geometric error everywhere!).
-/
theorem pixel_space_transverse_warp_infinite_variance
    {a b x₀ c : ℝ} (hc : 0 < c) (hx₀ : x₀ ∈ Ioo a b)
    {γ γ_approx : ℝ → ℝ}
    (hγ : Continuous γ) (hγa : Continuous γ_approx)
    (hne : γ x₀ ≠ γ_approx x₀) :
    ∃ x₁ x₂ ε : ℝ, a ≤ x₁ ∧ x₁ < x₂ ∧ x₂ ≤ b ∧ 0 < ε ∧
      ¬ IntegrableOn
          (fun p : ℝ × ℝ =>
            (((1 / 2 : ℝ) * p.2 ^ (-(1 / 2 : ℝ))) ^ 2) /
            (c / Real.sqrt |γ p.1 + p.2 - γ_approx p.1|))
          (Ioc x₁ x₂ ×ˢ Ioc 0 ε) (volume.prod volume) := by
  set d := |γ x₀ - γ_approx x₀|
  have hd_pos : 0 < d := abs_pos.mpr (sub_ne_zero.mpr hne)
  -- By continuity of `x ↦ |γ x - γ_approx x|`, there is an open neighborhood `(x₀ - r, x₀ + r)`
  -- inside `(a, b)` where `|γ x - γ_approx x| > d / 2`!
  have hcont : Continuous (fun x : ℝ => |γ x - γ_approx x|) := (hγ.sub hγa).abs
  have hnhds : {x : ℝ | d / 2 < |γ x - γ_approx x|} ∈ nhds x₀ :=
    (isOpen_lt continuous_const hcont).mem_nhds (by show d / 2 < |γ x₀ - γ_approx x₀|; linarith)
  have hIoo : Ioo a b ∈ nhds x₀ := isOpen_Ioo.mem_nhds hx₀
  obtain ⟨r, hr_pos, hr_sub⟩ := Metric.mem_nhds_iff.mp (Filter.inter_mem hnhds hIoo)
  set x₁ := x₀ - r / 2
  set x₂ := x₀ + r / 2
  set ε := d / 4
  have hax₁ : a ≤ x₁ := by
    have hmem : x₁ ∈ Metric.ball x₀ r := by
      rw [Metric.mem_ball, Real.dist_eq]; dsimp only [x₁]
      rw [show x₀ - r / 2 - x₀ = -(r / 2) by ring, abs_neg, abs_of_pos (by linarith)]; linarith
    exact le_of_lt (hr_sub hmem).2.1
  have hx₂b : x₂ ≤ b := by
    have hmem : x₂ ∈ Metric.ball x₀ r := by
      rw [Metric.mem_ball, Real.dist_eq]; dsimp only [x₂]
      rw [show x₀ + r / 2 - x₀ = r / 2 by ring, abs_of_pos (by linarith)]; linarith
    exact le_of_lt (hr_sub hmem).2.2
  refine ⟨x₁, x₂, ε, hax₁, by dsimp only [x₁, x₂]; linarith, hx₂b, by positivity, ?_⟩
  -- For every `x ∈ (x₁, x₂]` and `t ∈ (0, d/4]`, `|γ x + t - γ_approx x| ≥ d/2 - d/4 = d/4 > 0`,
  -- so `0 < c / √|γ x + t - γ_approx x| ≤ c / √(d/4)` uniformly!
  have hsep : ∀ x ∈ Ioc x₁ x₂, ∀ t ∈ Ioc 0 ε, d / 4 ≤ |γ x + t - γ_approx x| := by
    intro x hx t ht
    have hball : x ∈ Metric.ball x₀ r := by
      rw [Metric.mem_ball, Real.dist_eq, abs_lt]
      dsimp only [x₁, x₂] at hx
      constructor <;> linarith [hx.1, hx.2]
    have hdx : d / 2 < |γ x - γ_approx x| := (hr_sub hball).1
    have htri : |γ x - γ_approx x| - |t| ≤ |(γ x - γ_approx x) + t| :=
      abs_sub_abs_le_abs_add (γ x - γ_approx x) t
    have hrew : (γ x - γ_approx x) + t = γ x + t - γ_approx x := by ring
    rw [hrew] at htri
    have ht_abs : |t| ≤ d / 4 := by
      rw [abs_of_pos ht.1]; exact ht.2
    linarith
  have hQ_pos : 0 < c / Real.sqrt (d / 4) := by positivity
  exact pixel_space_curved_2d_discretization_fails
    (hx := by dsimp only [x₁, x₂]; linarith)
    (hε := by positivity)
    (hQ := hQ_pos)
    (γ := γ)
    (q := fun p => c / Real.sqrt |p.2 - γ_approx p.1|)
    (hq_pos := fun x hx t ht => by
      have hpos : 0 < |γ x + t - γ_approx x| := lt_of_lt_of_le (by positivity) (hsep x hx t ht)
      exact div_pos hc (Real.sqrt_pos.mpr hpos))
    (hq_ub := fun x hx t ht => by
      have hle : Real.sqrt (d / 4) ≤ Real.sqrt |γ x + t - γ_approx x| :=
        Real.sqrt_le_sqrt (hsep x hx t ht)
      exact div_le_div_of_nonneg_left (le_of_lt hc) (Real.sqrt_pos.mpr (by positivity)) hle)

/--
Theorem 9f-ii (Exact 1D Curvature Osculating Parabola Still Fails on ANY Cubic Fold `c₃ ≠ 0`):
Even if `γ̃₂(x) = ½ κ x²` matches the true fold `γ(x) = ½ κ x² + (1/6) c₃ x³` (`c₃ ≠ 0`)
in exact position, exact tangent, AND exact 1D curvature `κ` at `x = 0`, inside EVERY pixel
width `(0, W]` (`W > 0`) there is a positive-width 2D strip where the transverse curved warp
`q_{γ̃₂}` STILL HAS STRICTLY INFINITE 2D VARIANCE!
-/
theorem pixel_space_osculating_parabola_fails_on_cubic_fold
    {W κ c₃ c : ℝ} (hW : 0 < W) (hc₃ : c₃ ≠ 0) (hc : 0 < c) :
    let γ := fun x : ℝ => (1 / 2 : ℝ) * κ * x ^ 2 + (1 / 6 : ℝ) * c₃ * x ^ 3
    let γ_parab := fun x : ℝ => (1 / 2 : ℝ) * κ * x ^ 2
    ∃ x₁ x₂ ε : ℝ, 0 ≤ x₁ ∧ x₁ < x₂ ∧ x₂ ≤ W ∧ 0 < ε ∧
      ¬ IntegrableOn
          (fun p : ℝ × ℝ =>
            (((1 / 2 : ℝ) * p.2 ^ (-(1 / 2 : ℝ))) ^ 2) /
            (c / Real.sqrt |γ p.1 + p.2 - γ_parab p.1|))
          (Ioc x₁ x₂ ×ˢ Ioc 0 ε) (volume.prod volume) := by
  intro γ γ_parab
  have hx₀ : W / 2 ∈ Ioo (0 : ℝ) W := ⟨by linarith, by linarith⟩
  have hne : γ (W / 2) ≠ γ_parab (W / 2) := by
    intro heq
    dsimp only [γ, γ_parab] at heq
    have h0 : (1 / 6 : ℝ) * c₃ * (W / 2) ^ 3 = 0 := by linarith
    have hW3 : (W / 2) ^ 3 ≠ 0 := pow_ne_zero 3 (by linarith)
    have hc3_zero : c₃ = 0 := by
      have h1 : (1 / 6 : ℝ) * c₃ = 0 := (mul_eq_zero.mp h0).resolve_right hW3
      exact (mul_eq_zero.mp h1).resolve_left (by norm_num)
    exact hc₃ hc3_zero
  exact pixel_space_transverse_warp_infinite_variance hc hx₀
    (by dsimp only [γ]; fun_prop) (by dsimp only [γ_parab]; fun_prop) hne

/--
Theorem 9f-iii (A₃ Cusp Infinite-Curvature Blowup Theorem):
On the canonical semicubical A₃ cusp fold curve `γ_cusp(x) = a * x^(2/3)` (`a > 0, x > 0`):
  (1) Exact derivatives: `γ_cusp'(x) = (2/3) a x^(-1/3)` and `γ_cusp''(x) = -(2/9) a x^(-4/3)`,
  (2) Unbounded curvature: for EVERY finite curvature ceiling `K > 0`, there exists `x₀ > 0`
      such that `∀ x ∈ (0, x₀), |γ_cusp''(x)| > K` — proving no finite-curvature osculating
      parabola or transverse curved frame even exists at an A₃ cusp tip!
-/
theorem a3_cusp_second_deriv_and_curvature_blowup
    {a : ℝ} (ha : 0 < a) :
    (∀ x : ℝ, 0 < x →
      HasDerivAt (fun t : ℝ => a * t ^ (2 / 3 : ℝ)) ((2 / 3 : ℝ) * a * x ^ (-(1 / 3 : ℝ))) x ∧
      HasDerivAt (fun t : ℝ => (2 / 3 : ℝ) * a * t ^ (-(1 / 3 : ℝ)))
        (-(2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ))) x) ∧
    (∀ K : ℝ, 0 < K → ∃ x₀ : ℝ, 0 < x₀ ∧
      ∀ x : ℝ, 0 < x → x < x₀ → K < |-(2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ))|) := by
  constructor
  · intro x hx
    have hx_ne : x ≠ 0 := ne_of_gt hx
    constructor
    · have h1 := (Real.hasDerivAt_rpow_const (p := (2 / 3 : ℝ)) (Or.inl hx_ne)).const_mul a
      convert h1 using 1
      have he : (2 / 3 : ℝ) - 1 = -(1 / 3 : ℝ) := by norm_num
      rw [he]; ring
    · have h2 := (Real.hasDerivAt_rpow_const (p := -(1 / 3 : ℝ)) (Or.inl hx_ne)).const_mul ((2 / 3 : ℝ) * a)
      convert h2 using 1
      have he : -(1 / 3 : ℝ) - 1 = -(4 / 3 : ℝ) := by norm_num
      rw [he]; ring
  · intro K hK
    set M := (9 * K) / (2 * a)
    have hM_pos : 0 < M := by positivity
    refine ⟨M ^ (-(3 / 4 : ℝ)), Real.rpow_pos_of_pos hM_pos _, fun x hx hlt => ?_⟩
    have hpow_gt : M < x ^ (-(4 / 3 : ℝ)) := by
      have h1 : (M ^ (-(3 / 4 : ℝ))) ^ (-(4 / 3 : ℝ)) < x ^ (-(4 / 3 : ℝ)) :=
        Real.rpow_lt_rpow_of_neg hx hlt (by norm_num)
      have h2 : (M ^ (-(3 / 4 : ℝ))) ^ (-(4 / 3 : ℝ)) = M := by
        rw [← Real.rpow_mul (le_of_lt hM_pos)]; norm_num
      rwa [h2] at h1
    have hpos_val : 0 < (2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ)) := by
      exact mul_pos (by positivity) (Real.rpow_pos_of_pos hx _)
    have habs : |-(2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ))| = (2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ)) := by
      rw [show -(2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ)) = -((2 / 9 : ℝ) * a * x ^ (-(4 / 3 : ℝ))) by ring,
          abs_neg, abs_of_pos hpos_val]
    rw [habs]
    have hK_eq : K = (2 / 9 : ℝ) * a * M := by dsimp only [M]; field_simp [ne_of_gt ha]
    rw [hK_eq]
    exact mul_lt_mul_of_pos_left hpow_gt (by positivity)

/-! ### 9g. Exotic Straight-Line Space Unfolding / Fold-Necessity Theorem (Rolle's Theorem) -/

/--
Theorem 9g-i (Exotic Straight-Line Space Fold-Necessity Theorem via Rolle's Theorem):
Let `T : ℝ → ℝ` be ANY smooth ("detransformation") map from an exotic straight-line ray
space into real receiver space. Whenever two distinct straight rays `u₁ < u₂` converge onto
the same physical floor point (`T u₁ = T u₂`, forming a multi-branch caustic):
  (1) `T` cannot be injective (no global 1-to-1 inverse `T⁻¹` exists on `[u₁, u₂]`), AND
  (2) By Rolle's Theorem, there MUST exist a fold crease `u_f ∈ (u₁, u₂)` where `deriv T u_f = 0`!
Thus ANY straight-line transformation optics space MUST fold onto itself when detransformed
back to real space — explaining mathematically why one must integrate in the unfolded straight-line
space `W_ω` (DRiPPI) before detransforming!
-/
theorem unfolding_detransform_must_fold
    {T : ℝ → ℝ} {u₁ u₂ : ℝ} (hu : u₁ < u₂)
    (hcont : ContinuousOn T (Icc u₁ u₂))
    (hdiff : DifferentiableOn ℝ T (Ioo u₁ u₂))
    (hcross : T u₁ = T u₂) :
    (¬ Function.Injective T) ∧ (∃ u_f ∈ Ioo u₁ u₂, HasDerivAt T 0 u_f) := by
  constructor
  · intro hinj
    exact (ne_of_lt hu) (hinj hcross)
  · obtain ⟨u_f, hmem, hderiv⟩ := exists_deriv_eq_zero hu hcont hcross
    have hda : HasDerivAt T (deriv T u_f) u_f :=
      (hdiff.differentiableAt (isOpen_Ioo.mem_nhds hmem)).hasDerivAt
    rw [hderiv] at hda
    exact ⟨u_f, hmem, hda⟩

end DRiPPI
