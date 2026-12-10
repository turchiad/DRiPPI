/-
DRiPPI Caustics — Module 7 (`LyapunovSchmidt.lean`):
Formal Analysis of Corank-1 Lyapunov-Schmidt Double-Root Reduction:
  7a. Dark-Side Certification (`Δ = σ² - 2 κ c₀ < 0 ⇒ ∀ β ∈ ℝ, q(β) ≠ 0`)
  7b. Simultaneous Twin-Root Splitting (`Δ > 0 ⇒` two distinct exact real roots `β₊ ≠ β₋`
      symmetric about the fold vertex `-σ / κ`)
  7c. Fold Vertex Double-Root Uniqueness (`Δ = 0 ⇒ q(β) = 0 ↔ β = -σ / κ` & `q'(β_f) = 0`)
  7d. Optimal FP32 Central Finite-Difference Step (`ε* = (B ε_mach / A)^(1/4)`) via AM-GM!
-/
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace DRiPPI

/-- 1D Lyapunov-Schmidt reduced constraint polynomial along the nullspace `v_{2m}`:
    `q(β) = c₀ + σ * β + (1/2) * κ * β²`. -/
noncomputable def lsQuad (c₀ σ κ β : ℝ) : ℝ :=
  c₀ + σ * β + (1 / 2 : ℝ) * κ * β ^ 2

/-- Discriminant of the 1D Lyapunov-Schmidt fold equation: `Δ = σ² - 2 κ c₀`. -/
def lsDisc (c₀ σ κ : ℝ) : ℝ :=
  σ ^ 2 - 2 * κ * c₀

/--
Theorem 7a (Dark-Side Certification Theorem):
Whenever `κ ≠ 0` and the Lyapunov-Schmidt discriminant is strictly negative (`Δ = σ² - 2 κ c₀ < 0`),
the reduced 1D fold equation `q(β) = c₀ + σ β + ½ κ β²` has **ZERO real roots** on all of `ℝ`
(allowing immediate certified dark-side termination without wasting Newton iterations).
-/
theorem ls_quadratic_dark_certification
    {c₀ σ κ : ℝ} (hΔ : lsDisc c₀ σ κ < 0) :
    ∀ β : ℝ, lsQuad c₀ σ κ β ≠ 0 := by
  intro β hq
  unfold lsQuad at hq
  unfold lsDisc at hΔ
  have hcomplete : (κ * β + σ) ^ 2 = σ ^ 2 - 2 * κ * c₀ := by
    have hmul : 2 * κ * (c₀ + σ * β + 1 / 2 * κ * β ^ 2) = 0 := by rw [hq]; ring
    linarith
  nlinarith [sq_nonneg (κ * β + σ)]

/--
Theorem 7b (Simultaneous Twin-Root Splitting Theorem):
Whenever `κ ≠ 0` and `Δ = σ² - 2 κ c₀ > 0`, the two explicit branches
  `β₊ = (-σ + √Δ) / κ`  and  `β₋ = (-σ - √Δ) / κ`
are distinct exact roots of `lsQuad c₀ σ κ`, symmetric around the fold vertex `-σ / κ`,
with exact twin-root separation `β₊ - β₋ = 2 √Δ / κ`.
-/
theorem ls_quadratic_twin_roots
    {c₀ σ κ : ℝ} (hκ : κ ≠ 0) (hΔ : 0 < lsDisc c₀ σ κ) :
    let βp := (-σ + Real.sqrt (lsDisc c₀ σ κ)) / κ
    let βm := (-σ - Real.sqrt (lsDisc c₀ σ κ)) / κ
    lsQuad c₀ σ κ βp = 0 ∧
    lsQuad c₀ σ κ βm = 0 ∧
    βp ≠ βm ∧
    (βp + βm) / 2 = -σ / κ ∧
    βp - βm = 2 * Real.sqrt (lsDisc c₀ σ κ) / κ := by
  intro βp βm
  have hsq : (Real.sqrt (lsDisc c₀ σ κ)) ^ 2 = σ ^ 2 - 2 * κ * c₀ :=
    Real.sq_sqrt (le_of_lt hΔ)
  have hrt_pos : 0 < Real.sqrt (lsDisc c₀ σ κ) := Real.sqrt_pos.mpr hΔ
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold lsQuad; dsimp only [βp]
    field_simp [hκ]
    nlinarith [hsq]
  · unfold lsQuad; dsimp only [βm]
    field_simp [hκ]
    nlinarith [hsq]
  · intro heq
    have hdiff : βp - βm = 0 := sub_eq_zero.mpr heq
    have hval : βp - βm = 2 * Real.sqrt (lsDisc c₀ σ κ) / κ := by
      dsimp only [βp, βm]; field_simp [hκ]; ring
    rw [hval] at hdiff
    have hnum : 2 * Real.sqrt (lsDisc c₀ σ κ) = 0 := (div_eq_zero_iff.mp hdiff).resolve_right hκ
    linarith
  · dsimp only [βp, βm]; field_simp [hκ]; ring
  · dsimp only [βp, βm]; field_simp [hκ]; ring

/--
Theorem 7c (Fold Vertex Double-Root Uniqueness):
Directly on the caustic fold (`Δ = 0`, `κ ≠ 0`), `β_f = -σ / κ` is the UNIQUE root of
`lsQuad c₀ σ κ` AND satisfies the vanishing-derivative fold condition `q'(β_f) = 0`.
-/
theorem ls_fold_vertex_double_root
    {c₀ σ κ : ℝ} (hκ : κ ≠ 0) (hΔ : lsDisc c₀ σ κ = 0) :
    (∀ β : ℝ, lsQuad c₀ σ κ β = 0 ↔ β = -σ / κ) ∧
    HasDerivAt (lsQuad c₀ σ κ) 0 (-σ / κ) := by
  unfold lsDisc at hΔ
  constructor
  · intro β
    constructor
    · intro hq
      unfold lsQuad at hq
      have hsq : (κ * β + σ) ^ 2 = 0 := by
        have hmul : 2 * κ * (c₀ + σ * β + 1 / 2 * κ * β ^ 2) = 0 := by rw [hq]; ring
        linarith
      have hlin : κ * β + σ = 0 := sq_eq_zero_iff.mp hsq
      field_simp [hκ]
      linarith
    · intro hβ
      subst hβ
      unfold lsQuad
      field_simp [hκ]
      linarith
  · have h1 : HasDerivAt (fun x : ℝ => σ * x) (σ * 1) (-σ / κ) :=
      (hasDerivAt_id (-σ / κ)).const_mul σ
    have h2 : HasDerivAt (fun x : ℝ => (1 / 2 : ℝ) * κ * x ^ 2)
        ((1 / 2 : ℝ) * κ * (2 * (-σ / κ))) (-σ / κ) := by
      simpa using (hasDerivAt_pow 2 (-σ / κ)).const_mul ((1 / 2 : ℝ) * κ)
    have h3 : HasDerivAt (fun x : ℝ => c₀ + σ * x + (1 / 2 : ℝ) * κ * x ^ 2)
        (0 + σ * 1 + (1 / 2 : ℝ) * κ * (2 * (-σ / κ))) (-σ / κ) :=
      ((hasDerivAt_const (-σ / κ) c₀).add h1).add h2
    have hfn : lsQuad c₀ σ κ = fun x : ℝ => c₀ + σ * x + (1 / 2 : ℝ) * κ * x ^ 2 := rfl
    rw [hfn]
    convert h3 using 1
    field_simp [hκ]
    ring

/--
Theorem 7d (Optimal FP32 Central Finite-Difference Step `ε* = (B ε_mach / A)^(1/4)`):
Balancing 2nd-order truncation error `A * ε²` against FP32 roundoff error `B * ε_mach / ε²`
(`A, B, ε_mach > 0`) via AM-GM proves:
  (1) Universal lower bound: `∀ ε > 0, 2 √(A B ε_mach) ≤ A ε² + B ε_mach / ε²`,
  (2) Exact attainment at `ε* = (B ε_mach / A)^(1/4) ≈ 10⁻²` in FP32 (`ε_mach ≈ 1.2e-7`)!
-/
theorem fp32_optimal_step_amgm_bound
    {A B eps_mach ε : ℝ} (hA : 0 < A) (hB : 0 < B) (hm : 0 < eps_mach) (hε : 0 < ε) :
    2 * Real.sqrt (A * B * eps_mach) ≤ A * ε ^ 2 + B * eps_mach / ε ^ 2 := by
  have h1 : 0 ≤ Real.sqrt (A * ε ^ 2) := Real.sqrt_nonneg _
  have h2 : 0 ≤ Real.sqrt (B * eps_mach / ε ^ 2) := Real.sqrt_nonneg _
  have hsq1 : (Real.sqrt (A * ε ^ 2)) ^ 2 = A * ε ^ 2 := Real.sq_sqrt (by positivity)
  have hsq2 : (Real.sqrt (B * eps_mach / ε ^ 2)) ^ 2 = B * eps_mach / ε ^ 2 :=
    Real.sq_sqrt (by positivity)
  have hprod : Real.sqrt (A * ε ^ 2) * Real.sqrt (B * eps_mach / ε ^ 2)
      = Real.sqrt (A * B * eps_mach) := by
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp [ne_of_gt hε]
  nlinarith [sq_nonneg (Real.sqrt (A * ε ^ 2) - Real.sqrt (B * eps_mach / ε ^ 2))]

theorem fp32_optimal_step_attained
    {A B eps_mach : ℝ} (hA : 0 < A) (hB : 0 < B) (hm : 0 < eps_mach) :
    let ε_star := (B * eps_mach / A) ^ (1 / 4 : ℝ)
    A * ε_star ^ 2 + B * eps_mach / ε_star ^ 2 = 2 * Real.sqrt (A * B * eps_mach) := by
  intro ε_star
  have hq : 0 < B * eps_mach / A := by positivity
  have hε_sq : ε_star ^ 2 = Real.sqrt (B * eps_mach / A) := by
    dsimp only [ε_star]
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hq), Real.sqrt_eq_rpow]
    norm_num
  have hsqrt_pos : 0 < Real.sqrt (B * eps_mach / A) := Real.sqrt_pos.mpr hq
  have hterm1 : A * Real.sqrt (B * eps_mach / A) = Real.sqrt (A * B * eps_mach) := by
    calc A * Real.sqrt (B * eps_mach / A)
        = Real.sqrt (A ^ 2) * Real.sqrt (B * eps_mach / A) := by rw [Real.sqrt_sq (le_of_lt hA)]
      _ = Real.sqrt (A ^ 2 * (B * eps_mach / A)) := (Real.sqrt_mul (sq_nonneg A) _).symm
      _ = Real.sqrt (A * B * eps_mach) := by congr 1; field_simp [ne_of_gt hA]
  have hterm2 : B * eps_mach / Real.sqrt (B * eps_mach / A) = Real.sqrt (A * B * eps_mach) := by
    have hmul : Real.sqrt (A * B * eps_mach) * Real.sqrt (B * eps_mach / A) = B * eps_mach := by
      rw [← Real.sqrt_mul (by positivity)]
      have heq : A * B * eps_mach * (B * eps_mach / A) = (B * eps_mach) ^ 2 := by
        field_simp [ne_of_gt hA]
      rw [heq, Real.sqrt_sq (by positivity)]
    exact (div_eq_iff (ne_of_gt hsqrt_pos)).mpr hmul.symm
  rw [hε_sq, hterm1, hterm2]
  ring

end DRiPPI
