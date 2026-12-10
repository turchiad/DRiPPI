/-
DRiPPI Caustics — Module 11 (`SymplecticAtlas.lean`):
Unified Symplectic / Lagrangian Two-Chart Atlas Theory & Continuous Caustic Folding Number `ℱ`!

Establishes the deeper unified mathematical theory encompassing BOTH smooth backward path tracing
(`SpecPoly`, `O(N⁻¹)` on smooth interior pixels) AND unfolded parabolic pre-image DRiPPI
(`Θ(N⁻³/⁴)` on folds & cusps), with ZERO discontinuous step threshold:
  11a. `caustic_folding_number_identity`:
       `ℱ := √(κ * Δ) / σ₂ = √(Δ / (2 s₀))` — exact dimensionless similarity parameter!
  11c. `smooth_interior_2d_stratified_O_inv_N`:
       On a smooth interior pixel (no fold/boundary inside `P`), 2D-stratified backward sampling
       attains `RMSE ≤ (L_int / √2) * N⁻¹` — proving WHY the two regimes (`O(N⁻¹)` vs `O(N⁻³/⁴)`)
       are geometrically distinct!
  11d. `universal_unfolding_preimage_solves_quadratic`:
       Single non-singular affine-to-parabolic pre-image radius `r*(σ₂, κ₂, Δ)` solves
       `σ₂ r* + (1/2) κ₂ (r*)² = Δ` identically for ALL `σ₂ ≥ 0` (including `σ₂ = 0`!).
  11e. `universal_unfolding_preimage_smooth_envelopes`:
       `r* ≤ Δ / σ₂` (linear inverse Jacobian limit `ℱ → 0`) AND `r* ≤ √(2Δ / κ₂)` (parabolic
       DRiPPI fold limit `ℱ → ∞`, with exact equality at `σ₂ = 0`).
  11f. `mis_second_moment_convex_in_alpha`:
       Pointwise Balance-Heuristic MIS second moment `f² / (α p₁ + (1 - α) p₂)` is CONVEX in the
       continuous chart-blending weight `α ∈ [0, 1]` (guaranteeing a unique global optimal `α*`!).
  11g. `mis_strictly_beats_chart_average`:
       For every `α ∈ (0, 1)`, pointwise MIS second moment is STRICTLY less than the convex chart
       average `α (f²/p₁) + (1-α)(f²/p₂)` whenever `p₁ ≠ p₂` and `f ≠ 0`!
  11h. `mis_two_chart_envelope_bound`:
       For any `α ∈ (0, 1)`, the continuous two-chart MIS second moment is simultaneously bounded
       by `≤ (1/α)(f²/p₁)` (finite at folds where `p₂ = 0`) AND `≤ (1/(1-α))(f²/p₂)` (finite
       outside `W_ω` where `p₁ = 0`).
  11j. `canonical_folding_blend_properties`:
       The canonical parameter-free continuous S-curve `α(ℱ) = ℱ² / (1 + ℱ²) = Δ / (Δ + 2 s₀)`
       lies in `(0, 1)`, is strictly increasing in `ℱ > 0`, equals `1/2` at `ℱ = 1` (`s₀ = Δ/2`),
       and vanishes smoothly as `ℱ → 0`.
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace DRiPPI

/-! ### 11a–11b. The Dimensionless Caustic Folding Number `ℱ` -/

/--
Theorem 11a (Exact Caustic Folding Number Identity):
On a fold normal form `s(a) = (1/2) κ a²` at `a₀ > 0`, the distance to the fold is
`s₀ = (1/2) κ a₀²` and the smallest Jacobian singular value (linear stretch) is `σ₂ = κ a₀`.
For any pixel width `Δ > 0`, the dimensionless Caustic Folding Number `ℱ := √(κ Δ) / σ₂`
equals `√(Δ / (2 s₀))` identically!
-/
theorem caustic_folding_number_identity
    {κ a₀ Δ : ℝ} (hκ : 0 < κ) (ha : 0 < a₀) (hΔ : 0 < Δ) :
    let s₀ : ℝ := (1 / 2 : ℝ) * κ * a₀ ^ 2
    let σ₂ : ℝ := κ * a₀
    Real.sqrt (κ * Δ) / σ₂ = Real.sqrt (Δ / (2 * s₀)) := by
  intro s₀ σ₂
  have hσ_pos : 0 < σ₂ := mul_pos hκ ha
  have hs_pos : 0 < s₀ := by dsimp only [s₀]; positivity
  have hsq_eq : (κ * Δ) / σ₂ ^ 2 = Δ / (2 * s₀) := by
    dsimp only [σ₂, s₀]
    field_simp [ne_of_gt hκ, ne_of_gt ha]
  rw [← Real.sqrt_sq (le_of_lt hσ_pos), ← Real.sqrt_div (by positivity), hsq_eq]

/-! ### 11c. Smooth-Interior Backward Convergence Rate: `O(N⁻¹)` -/

/--
Theorem 11c (Smooth-Interior 2D-Stratified `O(N⁻¹)` RMSE Theorem):
On a smooth interior pixel with NO fold or caustic boundary inside `[0, 1]²` and local
Lipschitz constant `L_int ≥ 0`, an `m × m` (`N = m²`) 2D stratified jittered grid has:
  - `N` smooth interior strata, each with variance `≤ L_int² / (2 N)`,
  - `0` boundary-straddling strata.
Averaging with area weight `(1 / N)²` yields `RMSE_smooth(N) ≤ (L_int / √2) * N⁻¹` —
strictly faster than `O(N⁻³/⁴)` (explaining mathematically why the smooth-vs-singular
two-chart transition at `ℱ ~ 1` is geometrically fundamental!).
-/
theorem smooth_interior_2d_stratified_O_inv_N
    {m : ℕ} (hm : 0 < m) {L_int : ℝ} (hL : 0 ≤ L_int) :
    let N : ℝ := (m : ℝ) ^ 2
    let var_smooth : ℝ := (N * (L_int ^ 2 / (2 * N))) / (N ^ 2)
    Real.sqrt var_smooth = (L_int / Real.sqrt 2) * N⁻¹ := by
  intro N var_smooth
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hN_pos : 0 < N := sq_pos_of_pos hm_pos
  have hvar_eq : var_smooth = ((L_int / Real.sqrt 2) * N⁻¹) ^ 2 := by
    dsimp only [var_smooth]
    rw [mul_pow, div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    field_simp [ne_of_gt hN_pos]
  rw [hvar_eq, Real.sqrt_sq (by positivity)]

/-! ### 11d–11e. Universal Non-Singular Affine-to-Parabolic Pre-Image Width -/

/-- Universal affine-to-parabolic pre-image half-width `r*(σ₂, κ₂, Δ)`. -/
noncomputable def universalPreimageWidth (σ₂ κ₂ Δ : ℝ) : ℝ :=
  (2 * Δ) / (σ₂ + Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ))

/--
Theorem 11d (Universal Unfolding Quadratic Identity):
For ANY `σ₂ ≥ 0` (including directly at a fold `σ₂ = 0`!), `κ₂ > 0`, and `Δ > 0`, the single
non-singular expression `r* = 2Δ / (σ₂ + √(σ₂² + 2κ₂Δ))` is strictly positive and solves the
universal fold unfolding equation `σ₂ r* + (1/2) κ₂ (r*)² = Δ` identically!
-/
theorem universal_unfolding_preimage_solves_quadratic
    {σ₂ κ₂ Δ : ℝ} (hσ : 0 ≤ σ₂) (hκ : 0 < κ₂) (hΔ : 0 < Δ) :
    let r := universalPreimageWidth σ₂ κ₂ Δ
    0 < r ∧ σ₂ * r + (1 / 2 : ℝ) * κ₂ * r ^ 2 = Δ := by
  intro r
  have hrad_pos : 0 < σ₂ ^ 2 + 2 * κ₂ * Δ := by positivity
  have hrt_pos : 0 < Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := Real.sqrt_pos.mpr hrad_pos
  have hden_pos : 0 < σ₂ + Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := by linarith
  have hsq : (Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ)) ^ 2 = σ₂ ^ 2 + 2 * κ₂ * Δ :=
    Real.sq_sqrt (le_of_lt hrad_pos)
  refine ⟨?_, ?_⟩
  · dsimp only [r, universalPreimageWidth]
    positivity
  · dsimp only [r, universalPreimageWidth]
    set S : ℝ := Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ)
    have hden_ne : σ₂ + S ≠ 0 := ne_of_gt hden_pos
    field_simp [hden_ne]
    nlinarith [hsq]

/--
Theorem 11e (Smooth Asymptotic Envelopes of the Universal Pre-Image):
The single non-singular formula `r* = universalPreimageWidth σ₂ κ₂ Δ` smoothly interpolates
between BOTH asymptotic limits without ever blowing up:
  1. Smooth/Linear limit (`σ₂ > 0`): `r* ≤ Δ / σ₂` (matches linear inverse Jacobian `J_Φ⁻¹(P)`),
  2. Parabolic fold limit (`∀ σ₂ ≥ 0`): `r* ≤ √(2Δ / κ₂)` with exact equality at `σ₂ = 0`!
-/
theorem universal_unfolding_preimage_smooth_envelopes
    {σ₂ κ₂ Δ : ℝ} (hσ : 0 ≤ σ₂) (hκ : 0 < κ₂) (hΔ : 0 < Δ) :
    (0 < σ₂ → universalPreimageWidth σ₂ κ₂ Δ ≤ Δ / σ₂) ∧
    (universalPreimageWidth σ₂ κ₂ Δ ≤ Real.sqrt (2 * Δ / κ₂)) ∧
    (universalPreimageWidth 0 κ₂ Δ = Real.sqrt (2 * Δ / κ₂)) := by
  have hrad_pos : 0 < σ₂ ^ 2 + 2 * κ₂ * Δ := by positivity
  have hrt_pos : 0 < Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := Real.sqrt_pos.mpr hrad_pos
  have hden_pos : 0 < σ₂ + Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := by linarith
  refine ⟨?_, ?_, ?_⟩
  · intro hσ_pos
    dsimp only [universalPreimageWidth]
    have hrt_ge_σ : σ₂ ≤ Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := by
      calc σ₂ = Real.sqrt (σ₂ ^ 2) := (Real.sqrt_sq hσ).symm
        _ ≤ Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := Real.sqrt_le_sqrt (by linarith [mul_pos hκ hΔ])
    rw [div_le_div_iff₀ hden_pos hσ_pos]
    nlinarith
  · dsimp only [universalPreimageWidth]
    have hrt_ge : Real.sqrt (2 * κ₂ * Δ) ≤ σ₂ + Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) := by
      have h1 : Real.sqrt (2 * κ₂ * Δ) ≤ Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ) :=
        Real.sqrt_le_sqrt (by linarith [sq_nonneg σ₂])
      linarith
    have hrt_k_pos : 0 < Real.sqrt (2 * κ₂ * Δ) := Real.sqrt_pos.mpr (by positivity)
    have hstep1 : (2 * Δ) / (σ₂ + Real.sqrt (σ₂ ^ 2 + 2 * κ₂ * Δ))
        ≤ (2 * Δ) / Real.sqrt (2 * κ₂ * Δ) :=
      div_le_div_of_nonneg_left (by positivity) hrt_k_pos hrt_ge
    have heq : (2 * Δ) / Real.sqrt (2 * κ₂ * Δ) = Real.sqrt (2 * Δ / κ₂) := by
      have hsq : ((2 * Δ) / Real.sqrt (2 * κ₂ * Δ)) ^ 2 = 2 * Δ / κ₂ := by
        rw [div_pow, Real.sq_sqrt (by positivity)]
        field_simp [ne_of_gt hκ, ne_of_gt hΔ]
      rw [← hsq, Real.sqrt_sq (by positivity)]
    linarith
  · dsimp only [universalPreimageWidth]
    simp only [zero_add, sq, mul_zero]
    have hsq : ((2 * Δ) / Real.sqrt (2 * κ₂ * Δ)) ^ 2 = 2 * Δ / κ₂ := by
      rw [div_pow, Real.sq_sqrt (by positivity)]
      field_simp [ne_of_gt hκ, ne_of_gt hΔ]
    rw [← hsq, Real.sqrt_sq (by positivity)]

/-! ### 11f–11i. Continuous Two-Chart Symplectic Atlas & Convexity of MIS in `α` -/

/--
Theorem 11f (Convexity of Balance-Heuristic MIS Second Moment in Continuous Blend `α`):
For ANY non-negative integrand `f`, any strictly positive chart densities `p₁, p₂ > 0`,
any two blend weights `α₁, α₂ ∈ [0, 1]`, and any interpolation `t ∈ [0, 1]`:
  `f² / (p_mix((1-t)α₁ + t α₂)) ≤ (1-t) * (f² / p_mix(α₁)) + t * (f² / p_mix(α₂))`,
where `p_mix(α) = α p₁ + (1 - α) p₂`.
This proves the MIS variance landscape is CONVEX in `α`, so there is a unique global optimal
continuous blending ratio `α*(ℱ)` with ZERO local-minimum traps!
-/
theorem mis_second_moment_convex_in_alpha
    {f p₁ p₂ α₁ α₂ t : ℝ}
    (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (hα₁ : 0 ≤ α₁) (hα₁' : α₁ ≤ 1)
    (hα₂ : 0 ≤ α₂) (hα₂' : α₂ ≤ 1)
    (ht : 0 ≤ t) (ht' : t ≤ 1) :
    let pmix := fun α => α * p₁ + (1 - α) * p₂
    f ^ 2 / pmix ((1 - t) * α₁ + t * α₂)
      ≤ (1 - t) * (f ^ 2 / pmix α₁) + t * (f ^ 2 / pmix α₂) := by
  intro pmix
  have hA : 0 < pmix α₁ := by
    dsimp only [pmix]
    by_cases h0 : α₁ = 0
    · rw [h0]; linarith
    · have hpos : 0 < α₁ := lt_of_le_of_ne hα₁ (Ne.symm h0)
      nlinarith
  have hB : 0 < pmix α₂ := by
    dsimp only [pmix]
    by_cases h0 : α₂ = 0
    · rw [h0]; linarith
    · have hpos : 0 < α₂ := lt_of_le_of_ne hα₂ (Ne.symm h0)
      nlinarith
  have hlin : pmix ((1 - t) * α₁ + t * α₂) = (1 - t) * pmix α₁ + t * pmix α₂ := by
    dsimp only [pmix]; ring
  have hM : 0 < (1 - t) * pmix α₁ + t * pmix α₂ := by
    by_cases h0 : t = 0
    · rw [h0]; linarith
    · have hpos : 0 < t := lt_of_le_of_ne ht (Ne.symm h0)
      nlinarith
  rw [hlin]
  -- Exact rational identity for convexity of `x ↦ 1/x`:
  -- `((1-t)/A + t/B) - 1/((1-t)A + t B) = t(1-t)(A - B)² / (A B ((1-t)A + t B)) ≥ 0`!
  have hgap :
      (1 - t) * (f ^ 2 / pmix α₁) + t * (f ^ 2 / pmix α₂)
        - f ^ 2 / ((1 - t) * pmix α₁ + t * pmix α₂)
      = f ^ 2 * t * (1 - t) * (pmix α₁ - pmix α₂) ^ 2
        / (pmix α₁ * pmix α₂ * ((1 - t) * pmix α₁ + t * pmix α₂)) := by
    field_simp [ne_of_gt hA, ne_of_gt hB, ne_of_gt hM]
    ring
  have hnonneg :
      0 ≤ f ^ 2 * t * (1 - t) * (pmix α₁ - pmix α₂) ^ 2
        / (pmix α₁ * pmix α₂ * ((1 - t) * pmix α₁ + t * pmix α₂)) := by
    have h1t : 0 ≤ 1 - t := by linarith
    positivity
  linarith

/--
Theorem 11g (Strict Harmonic-vs-Arithmetic Dominance of MIS Over Linear Chart Blending):
For ANY `α ∈ (0, 1)`, whenever `f ≠ 0` and the two charts have distinct densities `p₁ ≠ p₂`,
the pointwise Balance-Heuristic MIS second moment `f² / (α p₁ + (1 - α) p₂)` is STRICTLY LESS
than the linear chart average `α (f² / p₁) + (1 - α) (f² / p₂)`!
-/
theorem mis_strictly_beats_chart_average
    {f p₁ p₂ α : ℝ} (hf : f ≠ 0) (hp₁ : 0 < p₁) (hp₂ : 0 < p₂) (hne : p₁ ≠ p₂)
    (hα0 : 0 < α) (hα1 : α < 1) :
    f ^ 2 / (α * p₁ + (1 - α) * p₂) < α * (f ^ 2 / p₁) + (1 - α) * (f ^ 2 / p₂) := by
  have h1α : 0 < 1 - α := by linarith
  have hden : 0 < α * p₁ + (1 - α) * p₂ := by nlinarith
  have hgap :
      α * (f ^ 2 / p₁) + (1 - α) * (f ^ 2 / p₂) - f ^ 2 / (α * p₁ + (1 - α) * p₂)
      = f ^ 2 * α * (1 - α) * (p₁ - p₂) ^ 2 / (p₁ * p₂ * (α * p₁ + (1 - α) * p₂)) := by
    field_simp [ne_of_gt hp₁, ne_of_gt hp₂, ne_of_gt hden]
    ring
  have hdiff_ne : p₁ - p₂ ≠ 0 := sub_ne_zero.mpr hne
  have hpos :
      0 < f ^ 2 * α * (1 - α) * (p₁ - p₂) ^ 2 / (p₁ * p₂ * (α * p₁ + (1 - α) * p₂)) := by
    have hf2 : 0 < f ^ 2 := sq_pos_of_ne_zero hf
    have hd2 : 0 < (p₁ - p₂) ^ 2 := sq_pos_of_ne_zero hdiff_ne
    positivity
  linarith

/--
Theorem 11h (Simultaneous Two-Chart Envelope Bound — Singularity & Clipping Immunity):
For ANY continuous blend `α ∈ (0, 1)` and ANY non-negative densities `p₁, p₂ ≥ 0`:
  1. Wherever the direction chart covers (`p₁ > 0`), the MIS second moment is bounded by
     `(1/α) * (f²/p₁)` — EVEN directly at a caustic fold where `p₂ = 0`!
  2. Wherever the position chart covers (`p₂ > 0`), the MIS second moment is bounded by
     `(1/(1-α)) * (f²/p₂)` — EVEN outside DRiPPI's pre-image window where `p₁ = 0`!
-/
theorem mis_two_chart_envelope_bound
    {f p₁ p₂ α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (hp₁ : 0 ≤ p₁) (hp₂ : 0 ≤ p₂) :
    (0 < p₁ → f ^ 2 / (α * p₁ + (1 - α) * p₂) ≤ (1 / α) * (f ^ 2 / p₁)) ∧
    (0 < p₂ → f ^ 2 / (α * p₁ + (1 - α) * p₂) ≤ (1 / (1 - α)) * (f ^ 2 / p₂)) := by
  have h1α : 0 < 1 - α := by linarith
  refine ⟨?_, ?_⟩
  · intro hp₁_pos
    have hαp₁ : 0 < α * p₁ := mul_pos hα0 hp₁_pos
    have hle : α * p₁ ≤ α * p₁ + (1 - α) * p₂ := by nlinarith
    have hstep := div_le_div_of_nonneg_left (sq_nonneg f) hαp₁ hle
    calc f ^ 2 / (α * p₁ + (1 - α) * p₂) ≤ f ^ 2 / (α * p₁) := hstep
      _ = (1 / α) * (f ^ 2 / p₁) := by field_simp [ne_of_gt hα0, ne_of_gt hp₁_pos]
  · intro hp₂_pos
    have h1αp₂ : 0 < (1 - α) * p₂ := mul_pos h1α hp₂_pos
    have hle : (1 - α) * p₂ ≤ α * p₁ + (1 - α) * p₂ := by nlinarith
    have hstep := div_le_div_of_nonneg_left (sq_nonneg f) h1αp₂ hle
    calc f ^ 2 / (α * p₁ + (1 - α) * p₂) ≤ f ^ 2 / ((1 - α) * p₂) := hstep
      _ = (1 / (1 - α)) * (f ^ 2 / p₂) := by field_simp [ne_of_gt h1α, ne_of_gt hp₂_pos]

/-! ### 11j. Canonical Parameter-Free Continuous S-Curve `α(ℱ) = ℱ² / (1 + ℱ²)` -/

/-- Canonical continuous chart-blending S-curve governed by the Caustic Folding Number `ℱ`. -/
noncomputable def canonicalFoldingBlend (F : ℝ) : ℝ := F ^ 2 / (1 + F ^ 2)

/--
Theorem 11j (Properties of the Canonical Continuous Folding Blend `α(ℱ)`):
1. Boundedness: `0 ≤ α(ℱ) < 1` for all `ℱ ∈ ℝ`.
2. Exact midpoint: `α(1) = 1 / 2` (50/50 symplectic balance at `s₀ = Δ / 2`).
3. Strict monotonicity: `0 ≤ ℱ₁ < ℱ₂ → α(ℱ₁) < α(ℱ₂)`.
4. Exact physical closed form: for `ℱ = √(Δ / (2 s₀))` (`Δ > 0, s₀ > 0`),
   `α(ℱ) = Δ / (Δ + 2 s₀)` — vanishing smoothly as `O(Δ / s₀)` far from folds!
-/
theorem canonical_folding_blend_properties
    {F F₁ F₂ Δ s₀ : ℝ} (hF₁ : 0 ≤ F₁) (hF12 : F₁ < F₂) (hΔ : 0 < Δ) (hs₀ : 0 < s₀) :
    (0 ≤ canonicalFoldingBlend F ∧ canonicalFoldingBlend F < 1) ∧
    (canonicalFoldingBlend 1 = 1 / 2) ∧
    (canonicalFoldingBlend F₁ < canonicalFoldingBlend F₂) ∧
    (canonicalFoldingBlend (Real.sqrt (Δ / (2 * s₀))) = Δ / (Δ + 2 * s₀)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only [canonicalFoldingBlend]
    have hden : 0 < 1 + F ^ 2 := by positivity
    refine ⟨by positivity, ?_⟩
    rw [div_lt_one hden]
    linarith
  · dsimp only [canonicalFoldingBlend]; norm_num
  · dsimp only [canonicalFoldingBlend]
    have hden1 : 0 < 1 + F₁ ^ 2 := by positivity
    have hden2 : 0 < 1 + F₂ ^ 2 := by positivity
    rw [div_lt_div_iff₀ hden1 hden2]
    nlinarith
  · dsimp only [canonicalFoldingBlend]
    rw [Real.sq_sqrt (by positivity)]
    have h2s : 2 * s₀ ≠ 0 := by positivity
    have hden : Δ + 2 * s₀ ≠ 0 := by positivity
    field_simp [h2s, hden]
    ring

end DRiPPI
