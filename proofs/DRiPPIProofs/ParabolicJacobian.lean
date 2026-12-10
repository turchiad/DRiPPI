/-
DRiPPI Caustics — Theorem 2:
Exact Unit-Jacobian Parabolic Shear (det Dτ ≡ 1) and
Exact Central-Projection Light-Direction Solid-Angle Jacobian (‖∂ω/∂a₁ × ∂ω/∂a₂‖ = ‖r‖⁻³).
-/
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

namespace DRiPPI

/-- Parabolic shear map `τ(a₁, a₂) = (a₁ + γ a₂², a₂)` used by DRiPPI's `W_ω` pre-image. -/
def parabolicShear (γ a₁ a₂ : ℝ) : ℝ × ℝ := (a₁ + γ * a₂ ^ 2, a₂)

/-- Exact 2×2 Jacobian matrix of `parabolicShear γ` at `(a₁, a₂)`. -/
def parabolicShearJacobian (γ a₂ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, 2 * γ * a₂; 0, 1]

/-- Analytic verification of the partial derivatives of `parabolicShear`. -/
theorem parabolicShear_hasDerivAt_fst (γ a₁ a₂ : ℝ) :
    HasDerivAt (fun x => (parabolicShear γ x a₂).1) 1 a₁ ∧
    HasDerivAt (fun y => (parabolicShear γ a₁ y).1) (2 * γ * a₂) a₂ := by
  constructor
  · simpa [parabolicShear] using (hasDerivAt_id a₁).add_const (γ * a₂ ^ 2)
  · dsimp only [parabolicShear]
    have hpow : HasDerivAt (fun y : ℝ => y ^ 2) (2 * a₂) a₂ := by
      simpa using (hasDerivAt_pow 2 a₂)
    have hmul : HasDerivAt (fun y : ℝ => γ * y ^ 2) (γ * (2 * a₂)) a₂ :=
      hpow.const_mul γ
    have hadd : HasDerivAt (fun y : ℝ => a₁ + γ * y ^ 2) (0 + γ * (2 * a₂)) a₂ :=
      (hasDerivAt_const a₂ a₁).add hmul
    convert hadd using 1
    ring

/--
Theorem 2a (Unit-Jacobian Parabolic Shear Identity):
For ALL curvatures `γ ∈ ℝ` and coordinates `(a₁, a₂) ∈ ℝ²`, the parabolic shear map
`τ(a₁, a₂) = (a₁ + γ a₂², a₂)` is globally area-preserving: `det(Dτ) = 1`.
-/
theorem parabolic_shear_det_eq_one (γ a₂ : ℝ) :
    (parabolicShearJacobian γ a₂).det = 1 := by
  simp [parabolicShearJacobian, Matrix.det_fin_two]

/--
Minimal 3D vector operations in orthonormal local frame `(d_f, e₁, e₂)` coordinates:
any point `r = d_f + (a₁ + γ a₂²) e₁ + a₂ e₂` has orthonormal coordinates `(1, u₁, u₂)`
where `u₁ = a₁ + γ a₂²` and `u₂ = a₂`.
-/
def cross3 (v w : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (v.2.1 * w.2.2 - v.2.2 * w.2.1,
   v.2.2 * w.1 - v.1 * w.2.2,
   v.1 * w.2.1 - v.2.1 * w.1)

def normSq3 (v : ℝ × ℝ × ℝ) : ℝ :=
  v.1 ^ 2 + v.2.1 ^ 2 + v.2.2 ^ 2

/-- Central projection `ω(a₁, a₂) = r(a₁, a₂) / ‖r(a₁, a₂)‖` in local frame `(d_f, e₁, e₂)`. -/
noncomputable def rawVec (γ a₁ a₂ : ℝ) : ℝ × ℝ × ℝ :=
  (1, a₁ + γ * a₂ ^ 2, a₂)

noncomputable def rawNorm (γ a₁ a₂ : ℝ) : ℝ :=
  Real.sqrt (normSq3 (rawVec γ a₁ a₂))

lemma rawNormSq_pos (γ a₁ a₂ : ℝ) : 0 < normSq3 (rawVec γ a₁ a₂) := by
  unfold normSq3 rawVec
  nlinarith [sq_nonneg (a₁ + γ * a₂ ^ 2), sq_nonneg a₂]

lemma rawNorm_pos (γ a₁ a₂ : ℝ) : 0 < rawNorm γ a₁ a₂ :=
  Real.sqrt_pos.mpr (rawNormSq_pos γ a₁ a₂)

noncomputable def omegaDir (γ a₁ a₂ : ℝ) : ℝ × ℝ × ℝ :=
  let ρ := rawNorm γ a₁ a₂
  let r := rawVec γ a₁ a₂
  (r.1 / ρ, r.2.1 / ρ, r.2.2 / ρ)

/-- Closed-form partial derivatives `∂ω/∂a₁` and `∂ω/∂a₂` in the orthonormal frame `(d_f, e₁, e₂)`. -/
noncomputable def dOmega_da1 (γ a₁ a₂ : ℝ) : ℝ × ℝ × ℝ :=
  let u₁ := a₁ + γ * a₂ ^ 2
  let ρ := rawNorm γ a₁ a₂
  let ρ3 := ρ ^ 3
  (-u₁ / ρ3, (1 + a₂ ^ 2) / ρ3, -(u₁ * a₂) / ρ3)

noncomputable def dOmega_da2 (γ a₁ a₂ : ℝ) : ℝ × ℝ × ℝ :=
  let u₁ := a₁ + γ * a₂ ^ 2
  let k := 2 * γ * a₂
  let ρ := rawNorm γ a₁ a₂
  let ρ3 := ρ ^ 3
  let dot_r_dr := u₁ * k + a₂
  (-dot_r_dr / ρ3, (k * (1 + u₁ ^ 2 + a₂ ^ 2) - dot_r_dr * u₁) / ρ3,
   ((1 + u₁ ^ 2 + a₂ ^ 2) - dot_r_dr * a₂) / ρ3)

/-- Exact calculus verification of `∂ω/∂a₁` componentwise via `HasDerivAt`. -/
theorem omegaDir_hasDerivAt_a1 (γ a₁ a₂ : ℝ) :
    HasDerivAt (fun x => (omegaDir γ x a₂).1) (dOmega_da1 γ a₁ a₂).1 a₁ ∧
    HasDerivAt (fun x => (omegaDir γ x a₂).2.1) (dOmega_da1 γ a₁ a₂).2.1 a₁ ∧
    HasDerivAt (fun x => (omegaDir γ x a₂).2.2) (dOmega_da1 γ a₁ a₂).2.2 a₁ := by
  set u₁ := a₁ + γ * a₂ ^ 2
  set s := 1 + u₁ ^ 2 + a₂ ^ 2
  have hs_pos : 0 < s := by nlinarith [sq_nonneg u₁, sq_nonneg a₂]
  have hs_ne : s ≠ 0 := ne_of_gt hs_pos
  have hρ_pos : 0 < Real.sqrt s := Real.sqrt_pos.mpr hs_pos
  have hρ_ne : Real.sqrt s ≠ 0 := ne_of_gt hρ_pos
  have hρ_sq : (Real.sqrt s) ^ 2 = s := Real.sq_sqrt (le_of_lt hs_pos)
  have hu : HasDerivAt (fun x : ℝ => x + γ * a₂ ^ 2) 1 a₁ := by
    simpa using (hasDerivAt_id a₁).add_const (γ * a₂ ^ 2)
  have hsq : HasDerivAt (fun x : ℝ => 1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2) (2 * u₁) a₁ := by
    have h1 : HasDerivAt (fun x : ℝ => (x + γ * a₂ ^ 2) ^ 2) (2 * u₁ * 1) a₁ := by
      convert hu.pow 2 using 1; dsimp only [u₁]; ring
    have h2 : HasDerivAt (fun x : ℝ => 1 + (x + γ * a₂ ^ 2) ^ 2) (0 + 2 * u₁ * 1) a₁ :=
      (hasDerivAt_const a₁ (1 : ℝ)).add h1
    have h3 : HasDerivAt (fun x : ℝ => 1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2) (0 + 2 * u₁ * 1) a₁ :=
      h2.add_const (a₂ ^ 2)
    convert h3 using 1; ring
  have hρ : HasDerivAt (fun x : ℝ => Real.sqrt (1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2))
      (u₁ / Real.sqrt s) a₁ := by
    have h := hsq.sqrt hs_ne
    convert h using 1
    rw [show 1 + (a₁ + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2 = s from rfl]
    field_simp [hρ_ne]
  have heq_ρ : ∀ x, rawNorm γ x a₂ = Real.sqrt (1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2) := by
    intro x; simp [rawNorm, normSq3, rawVec]
  have hraw : rawNorm γ a₁ a₂ = Real.sqrt s := by
    unfold rawNorm normSq3 rawVec; congr 1; dsimp only [s, u₁]; ring
  have hρ3 : (Real.sqrt s) ^ 3 = s * Real.sqrt s := by
    calc (Real.sqrt s) ^ 3 = (Real.sqrt s) ^ 2 * Real.sqrt s := by ring
      _ = s * Real.sqrt s := by rw [hρ_sq]
  have hs_eq2 : 1 + (a₁ + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2 = s := rfl
  refine ⟨?_, ?_, ?_⟩
  · have h1 := (hasDerivAt_const a₁ (1 : ℝ)).div hρ hρ_ne
    have hfn : (fun x => (omegaDir γ x a₂).1) = (fun x => 1 / Real.sqrt (1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2)) := by
      ext x; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]
    convert h1 using 1
    simp only [dOmega_da1, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]
    dsimp only [s, u₁]; ring
  · have h2 := hu.div hρ hρ_ne
    have hfn : (fun x => (omegaDir γ x a₂).2.1) = (fun x => (x + γ * a₂ ^ 2) / Real.sqrt (1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2)) := by
      ext x; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]
    convert h2 using 1
    simp only [dOmega_da1, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]
    dsimp only [s, u₁]; rw [hρ_sq]; dsimp only [s, u₁]; ring
  · have h3 := (hasDerivAt_const a₁ a₂).div hρ hρ_ne
    have hfn : (fun x => (omegaDir γ x a₂).2.2) = (fun x => a₂ / Real.sqrt (1 + (x + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2)) := by
      ext x; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]
    convert h3 using 1
    simp only [dOmega_da1, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]
    dsimp only [s, u₁]; ring

/-- Exact calculus verification of `∂ω/∂a₂` componentwise via `HasDerivAt`. -/
theorem omegaDir_hasDerivAt_a2 (γ a₁ a₂ : ℝ) :
    HasDerivAt (fun y => (omegaDir γ a₁ y).1) (dOmega_da2 γ a₁ a₂).1 a₂ ∧
    HasDerivAt (fun y => (omegaDir γ a₁ y).2.1) (dOmega_da2 γ a₁ a₂).2.1 a₂ ∧
    HasDerivAt (fun y => (omegaDir γ a₁ y).2.2) (dOmega_da2 γ a₁ a₂).2.2 a₂ := by
  set u₁ := a₁ + γ * a₂ ^ 2
  set k := 2 * γ * a₂
  set s := 1 + u₁ ^ 2 + a₂ ^ 2
  have hs_pos : 0 < s := by nlinarith [sq_nonneg u₁, sq_nonneg a₂]
  have hs_ne : s ≠ 0 := ne_of_gt hs_pos
  have hρ_pos : 0 < Real.sqrt s := Real.sqrt_pos.mpr hs_pos
  have hρ_ne : Real.sqrt s ≠ 0 := ne_of_gt hρ_pos
  have hρ_sq : (Real.sqrt s) ^ 2 = s := Real.sq_sqrt (le_of_lt hs_pos)
  have hu : HasDerivAt (fun y : ℝ => a₁ + γ * y ^ 2) k a₂ := (parabolicShear_hasDerivAt_fst γ a₁ a₂).2
  have hsq : HasDerivAt (fun y : ℝ => 1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2) (2 * (u₁ * k + a₂)) a₂ := by
    have h1 : HasDerivAt (fun y : ℝ => (a₁ + γ * y ^ 2) ^ 2) (2 * u₁ * k) a₂ := by
      convert hu.pow 2 using 1; dsimp only [u₁, k]; ring
    have h2 : HasDerivAt (fun y : ℝ => 1 + (a₁ + γ * y ^ 2) ^ 2) (0 + 2 * u₁ * k) a₂ :=
      (hasDerivAt_const a₂ (1 : ℝ)).add h1
    have h3 : HasDerivAt (fun y : ℝ => y ^ 2) (2 * a₂) a₂ := by
      simpa using (hasDerivAt_pow 2 a₂)
    convert h2.add h3 using 1; ring
  have hρ : HasDerivAt (fun y : ℝ => Real.sqrt (1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2))
      ((u₁ * k + a₂) / Real.sqrt s) a₂ := by
    have h := hsq.sqrt hs_ne
    convert h using 1
    rw [show 1 + (a₁ + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2 = s from rfl]
    field_simp [hρ_ne]
  have heq_ρ : ∀ y, rawNorm γ a₁ y = Real.sqrt (1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2) := by
    intro y; simp [rawNorm, normSq3, rawVec]
  have hρ3 : (Real.sqrt s) ^ 3 = s * Real.sqrt s := by
    calc (Real.sqrt s) ^ 3 = (Real.sqrt s) ^ 2 * Real.sqrt s := by ring
      _ = s * Real.sqrt s := by rw [hρ_sq]
  have hraw : rawNorm γ a₁ a₂ = Real.sqrt s := by
    unfold rawNorm normSq3 rawVec; congr 1; dsimp only [s, u₁]; ring
  have hs_eq2 : 1 + (a₁ + γ * a₂ ^ 2) ^ 2 + a₂ ^ 2 = s := rfl
  refine ⟨?_, ?_, ?_⟩
  · have h1 := (hasDerivAt_const a₂ (1 : ℝ)).div hρ hρ_ne
    have hfn : (fun y => (omegaDir γ a₁ y).1) = (fun y => 1 / Real.sqrt (1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2)) := by
      ext y; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]; convert h1 using 1
    simp only [dOmega_da2, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]; dsimp only [s, u₁, k]; ring
  · have h2 := hu.div hρ hρ_ne
    have hfn : (fun y => (omegaDir γ a₁ y).2.1) = (fun y => (a₁ + γ * y ^ 2) / Real.sqrt (1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2)) := by
      ext y; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]; convert h2 using 1
    simp only [dOmega_da2, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]; rw [hρ_sq]; dsimp only [s, u₁, k]; ring
  · have h3 := (hasDerivAt_id' a₂).div hρ hρ_ne
    have hfn : (fun y => (omegaDir γ a₁ y).2.2) = (fun y => y / Real.sqrt (1 + (a₁ + γ * y ^ 2) ^ 2 + y ^ 2)) := by
      ext y; simp [omegaDir, rawVec, heq_ρ]
    rw [hfn]; convert h3 using 1
    simp only [dOmega_da2, hraw, hs_eq2, hρ3, hρ_sq]
    field_simp [hρ_ne, hs_ne]; rw [hρ_sq]; dsimp only [s, u₁, k]; ring

/--
Theorem 2b (Exact Central-Projection Parabolic Light-Direction Solid-Angle Jacobian):
For ANY curvature `γ ∈ ℝ` and ANY parabolic parameters `(a₁, a₂) ∈ ℝ²`, the exact
differential solid angle area element `‖∂ω/∂a₁ × ∂ω/∂a₂‖` of the parabolic light-direction
cone `W_ω` equals `1 / ‖r(a₁, a₂)‖³` identically (independent of `γ` beyond `r`!).
-/
theorem parabolic_lightdir_solid_angle_jacobian (γ a₁ a₂ : ℝ) :
    Real.sqrt (normSq3 (cross3 (dOmega_da1 γ a₁ a₂) (dOmega_da2 γ a₁ a₂)))
      = 1 / (rawNorm γ a₁ a₂) ^ 3 := by
  set u₁ := a₁ + γ * a₂ ^ 2
  set s := 1 + u₁ ^ 2 + a₂ ^ 2
  have hs_pos : 0 < s := by nlinarith [sq_nonneg u₁, sq_nonneg a₂]
  have hs_ne : s ≠ 0 := ne_of_gt hs_pos
  have hρ_pos : 0 < rawNorm γ a₁ a₂ := rawNorm_pos γ a₁ a₂
  have hρ_ne : rawNorm γ a₁ a₂ ≠ 0 := ne_of_gt hρ_pos
  have hρ_sq : (rawNorm γ a₁ a₂) ^ 2 = s := by
    unfold rawNorm normSq3 rawVec
    have h : (1 : ℝ) ^ 2 + u₁ ^ 2 + a₂ ^ 2 = s := by ring
    rw [h, Real.sq_sqrt (le_of_lt hs_pos)]
  have hcross_sq :
      normSq3 (cross3 (dOmega_da1 γ a₁ a₂) (dOmega_da2 γ a₁ a₂))
        = (1 / (rawNorm γ a₁ a₂) ^ 3) ^ 2 := by
    unfold normSq3 cross3 dOmega_da1 dOmega_da2
    have hρ6 : (rawNorm γ a₁ a₂) ^ 6 = s ^ 3 := by
      calc (rawNorm γ a₁ a₂) ^ 6 = ((rawNorm γ a₁ a₂) ^ 2) ^ 3 := by ring
        _ = s ^ 3 := by rw [hρ_sq]
    field_simp [hρ_ne]
    rw [hρ6]
    dsimp only [s, u₁]
    ring
  rw [hcross_sq, Real.sqrt_sq (by positivity)]

end DRiPPI
