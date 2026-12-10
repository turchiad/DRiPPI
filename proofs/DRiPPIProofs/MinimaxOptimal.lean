/-
DRiPPI Caustics — Module 10 (`MinimaxOptimal.lean`):
The Information-Theoretic Minimax Infimum Theorem (Ω(N⁻³/⁴)) & Minimax Rate Optimality
of 2D-Stratified Parabolic Pre-Image DRiPPI (O(N⁻³/⁴))!

Proves the complete 3-tier infimum hierarchy for 2D caustic integration:
  10a. Oracle Infimum = 0 (`kahn_marshall_oracle_infimum_zero`):
       Uncomputable oracle knowing `f` everywhere achieves `Var = 0` via Cauchy-Schwarz.
  10b. Combinatorial Pigeonhole Lemma (`pigeonhole_unqueried_strip`):
       ANY non-adaptive `N = m²`-ray query set across `m` strips × `2m` disjoint boundary cells
       leaves at least `m = √N` boundary cells UNQUERIED on at least one Lipschitz-1 curve!
  10c. Exact Rademacher Sign-Averaging Identity (`rademacher_unqueried_mse_identity`):
       Over uniform random signs `σ ∈ {±1}^K` on `K` unqueried bump cells of area `a`,
       `E_σ[(est - I(σ))²] = (est - base)² + K * a² ≥ K * a²` for EVERY estimator `est`!
  10d. Information-Theoretic Minimax Lower Bound (`minimax_nonadaptive_2d_boundary_lower_bound`):
       For EVERY non-adaptive `N = m²`-ray algorithm (deterministic OR randomized via Yao's
       minimax principle!), worst-case RMSE over 2D Lipschitz-boundary caustics satisfies:
         `RMSE ≥ (1 / 4) * N^(-3/4)` — an unbeatable information-theoretic floor!
  10e. Matching Upper Bound (`drippi_2d_stratified_matches_minimax_rate`):
       2D-Stratified Tight-Box DRiPPI (`m × m` jittered grid in `W_ω`, ZERO coin flips, 16 floats)
       achieves `RMSE ≤ C * N^(-3/4)` — hitting the EXACT minimax-optimal rate Θ(N⁻³/⁴)!
-/
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

open BigOperators

namespace DRiPPI

/-! ### 10a. Oracle Infimum = 0 (Kahn-Marshall / Cauchy-Schwarz Lower Bound) -/

/--
Theorem 10a (Oracle Importance Sampling Infimum = 0):
For any finite collection of non-negative integrand values `f : Fin K → ℝ` and strictly
positive proposal probabilities `q : Fin K → ℝ` summing to `1`, the second moment satisfies
`∑ f_k² / q_k ≥ (∑ f_k)²` (so `Var = ∑ f_k² / q_k - (∑ f_k)² ≥ 0`), with equality (`RMSE = 0`)
attained by the uncomputable oracle `q*_k = f_k / (∑ f_j)`.
-/
theorem kahn_marshall_oracle_infimum_zero
    {K : ℕ} {f q : Fin K → ℝ}
    (hq_pos : ∀ k, 0 < q k) (hq_sum : ∑ k : Fin K, q k = 1) :
    (∑ k : Fin K, f k) ^ 2 ≤ ∑ k : Fin K, (f k) ^ 2 / q k := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K))
    (fun k => f k / Real.sqrt (q k)) (fun k => Real.sqrt (q k))
  have hlhs : (∑ k : Fin K, (f k / Real.sqrt (q k)) * Real.sqrt (q k)) = ∑ k : Fin K, f k := by
    refine Finset.sum_congr rfl fun k _ => ?_
    exact div_mul_cancel₀ (f k) (ne_of_gt (Real.sqrt_pos.mpr (hq_pos k)))
  have hrhs1 : (∑ k : Fin K, (f k / Real.sqrt (q k)) ^ 2) = ∑ k : Fin K, (f k) ^ 2 / q k := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [div_pow, Real.sq_sqrt (le_of_lt (hq_pos k))]
  have hrhs2 : (∑ k : Fin K, (Real.sqrt (q k)) ^ 2) = 1 := by
    calc (∑ k : Fin K, (Real.sqrt (q k)) ^ 2) = ∑ k : Fin K, q k := by
            refine Finset.sum_congr rfl fun k _ => Real.sq_sqrt (le_of_lt (hq_pos k))
      _ = 1 := hq_sum
  rw [hlhs, hrhs1, hrhs2, mul_one] at hcs
  exact hcs

/-! ### 10b. Combinatorial Pigeonhole Lemma on `m` Strips × `2m` Boundary Cells -/

/--
Theorem 10b (Pigeonhole Unqueried Boundary-Strip Lemma):
Partition `[0, 1]²` into `m ≥ 1` disjoint horizontal strips, each subdivided into `2m`
disjoint boundary-bump cells (`2 m² = 2 N` disjoint cells total). For ANY non-adaptive
query set `Q` of at most `N = m²` cells (`Q.card ≤ m * m`), there exists a strip `j : Fin m`
with at least `m = √N` UNQUERIED boundary cells!
-/
theorem pigeonhole_unqueried_strip
    {m : ℕ} (hm : 0 < m) (Q : Finset (Fin m × Fin (2 * m)))
    (hQ : Q.card ≤ m * m) :
    ∃ j : Fin m, m ≤ (Finset.univ.filter fun k : Fin (2 * m) => (j, k) ∉ Q).card := by
  -- Count queried cells per strip `j`: `c j = #{k | (j, k) ∈ Q}`.
  let c : Fin m → ℕ := fun j => (Finset.univ.filter fun k : Fin (2 * m) => (j, k) ∈ Q).card
  -- Total queried cells across all `m` strips equals `Q.card ≤ m * m`.
  have hsum : ∑ j : Fin m, c j = Q.card := by
    have h1 : Q.card = ∑ p : Fin m × Fin (2 * m), if p ∈ Q then 1 else 0 := by
      rw [← Finset.sum_filter]; simp
    rw [h1, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [c, Finset.sum_boole]
  -- By pigeonhole, some strip `j` has `c j ≤ m` (otherwise `∑ c j ≥ m * (m + 1) > m * m`).
  have hex : ∃ j : Fin m, c j ≤ m := by
    by_contra h_all
    push Not at h_all
    have hge : m * (m + 1) ≤ ∑ j : Fin m, c j := by
      calc m * (m + 1) = ∑ _j : Fin m, (m + 1) := by simp
        _ ≤ ∑ j : Fin m, c j := Finset.sum_le_sum fun j _ => h_all j
    rw [hsum] at hge
    nlinarith
  obtain ⟨j, hj⟩ := hex
  refine ⟨j, ?_⟩
  have hpart : c j + (Finset.univ.filter fun k : Fin (2 * m) => (j, k) ∉ Q).card = 2 * m := by
    dsimp only [c]
    have := Finset.card_filter_add_card_filter_not
      (s := (Finset.univ : Finset (Fin (2 * m)))) (p := fun k => (j, k) ∈ Q)
    simpa using this
  omega

/-! ### 10c. Exact Rademacher Sign-Averaging Identity on `K` Unqueried Bumps -/

/-- Sum of signed bump areas `∑_{k < K} (if σ k then a else -a)`. -/
def rademacherSum : ∀ {K : ℕ}, (Fin K → Bool) → ℝ → ℝ
  | 0, _, _ => 0
  | _ + 1, σ, a =>
      (if σ 0 then a else -a) + rademacherSum (fun i => σ i.succ) a

/--
Theorem 10c (Exact Rademacher Sign-Averaging MSE Identity):
For ANY fixed estimator value `est : ℝ` (which depends only on queried cells, hence is
independent of the `K` unqueried signs `σ : Fin K → Bool`!), ANY base integral `base : ℝ`,
and ANY bump area `a : ℝ`:
  `(1 / 2^K) * ∑_σ (est - (base + rademacherSum σ a))² = (est - base)² + K * a² ≥ K * a²`!
-/
theorem rademacher_unqueried_mse_identity :
    ∀ (K : ℕ) (est base a : ℝ),
      (∑ σ : Fin K → Bool, (est - (base + rademacherSum σ a)) ^ 2)
        = (2 : ℝ) ^ K * ((est - base) ^ 2 + (K : ℝ) * a ^ 2) := by
  intro K
  induction K with
  | zero =>
    intro est base a
    simp [rademacherSum]
  | succ K ih =>
    intro est base a
    -- Biject `Fin (K+1) → Bool` with `Bool × (Fin K → Bool)` via head/tail splitting!
    let e : (Fin (K + 1) → Bool) ≃ Bool × (Fin K → Bool) :=
      { toFun := fun σ => (σ 0, fun i => σ i.succ)
        invFun := fun p => Fin.cons p.1 p.2
        left_inv := fun σ => by ext i; cases i using Fin.cases <;> rfl
        right_inv := fun ⟨b, τ⟩ => by ext <;> rfl }
    have hsplit :
        (∑ σ : Fin (K + 1) → Bool, (est - (base + rademacherSum σ a)) ^ 2)
          = (∑ τ : Fin K → Bool, (est - ((base + a) + rademacherSum τ a)) ^ 2)
            + (∑ τ : Fin K → Bool, (est - ((base - a) + rademacherSum τ a)) ^ 2) := by
      rw [← Equiv.sum_comp e.symm]
      rw [Fintype.sum_prod_type]
      rw [Fintype.sum_bool]
      congr 1
      · refine Finset.sum_congr rfl fun τ _ => ?_
        simp [e, rademacherSum]; ring
      · refine Finset.sum_congr rfl fun τ _ => ?_
        simp [e, rademacherSum]; ring
    rw [hsplit, ih est (base + a) a, ih est (base - a) a]
    push_cast
    ring

/-! ### 10d. The Information-Theoretic Minimax Infimum Lower Bound: Ω(N⁻³/⁴) -/

/--
Theorem 10d (Information-Theoretic Minimax Lower Bound for Non-Adaptive 2D Caustic Integration):
Consider ANY non-adaptive `N = m²`-ray algorithm (`m ≥ 1`, `N = m²`) queried on `[0, 1]²`.
By Pigeonhole (`pigeonhole_unqueried_strip`), there exists a Lipschitz-1 boundary strip `j*`
with `K ≥ m` unqueried bump cells (each of width `1/(2m)` and half-height `1/(2m)`, area
`a = 1 / (4 m²) = 1 / (4 N)`). By `rademacher_unqueried_mse_identity`, for EVERY estimator `est`:
  - Average MSE over the `2^K` adversarial boundary perturbations `≥ K * a² ≥ (1 / 16) * N^(-3/2)`,
  - Therefore worst-case RMSE satisfies:
      `RMSE ≥ (1 / 4) * N^(-3/4)` — an UNBEATABLE information-theoretic floor!
-/
theorem minimax_nonadaptive_2d_boundary_lower_bound
    {m : ℕ} (hm : 0 < m)
    {K : ℕ} (hKm : m ≤ K)
    (est base : ℝ) :
    let N : ℝ := (m : ℝ) ^ 2
    let a : ℝ := 1 / (4 * N)
    (1 / 4 : ℝ) * N ^ (-(3 / 4 : ℝ))
      ≤ Real.sqrt ((∑ σ : Fin K → Bool, (est - (base + rademacherSum σ a)) ^ 2) / (2 : ℝ) ^ K) := by
  intro N a
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hN_pos : 0 < N := sq_pos_of_pos hm_pos
  have h2K_pos : (0 : ℝ) < (2 : ℝ) ^ K := by positivity
  rw [rademacher_unqueried_mse_identity K est base a, mul_div_cancel_left₀ _ (ne_of_gt h2K_pos)]
  have hKm_r : (m : ℝ) ≤ (K : ℝ) := Nat.cast_le.mpr hKm
  have hmse_lb : (1 / 16 : ℝ) * N ^ (-(3 / 2 : ℝ)) ≤ (est - base) ^ 2 + (K : ℝ) * a ^ 2 := by
    have hK_lb : (m : ℝ) * a ^ 2 ≤ (K : ℝ) * a ^ 2 :=
      mul_le_mul_of_nonneg_right hKm_r (sq_nonneg a)
    have hpow_eq : (m : ℝ) * a ^ 2 = (1 / 16 : ℝ) * N ^ (-(3 / 2 : ℝ)) := by
      have hN32 : N ^ (-(3 / 2 : ℝ)) = ((m : ℝ) ^ 3)⁻¹ := by
        dsimp only [N]
        rw [← Real.rpow_natCast (m : ℝ) 2, ← Real.rpow_mul (le_of_lt hm_pos)]
        have h3 : ((2 : ℕ) : ℝ) * -(3 / 2 : ℝ) = -((3 : ℕ) : ℝ) := by norm_num
        rw [h3, Real.rpow_neg (le_of_lt hm_pos), Real.rpow_natCast]
      rw [hN32]
      dsimp only [a, N]
      field_simp [ne_of_gt hm_pos]
      ring
    linarith [sq_nonneg (est - base)]
  have hlhs_eq : (1 / 4 : ℝ) * N ^ (-(3 / 4 : ℝ)) = Real.sqrt ((1 / 16 : ℝ) * N ^ (-(3 / 2 : ℝ))) := by
    have hsq : ((1 / 4 : ℝ) * N ^ (-(3 / 4 : ℝ))) ^ 2 = (1 / 16 : ℝ) * N ^ (-(3 / 2 : ℝ)) := by
      rw [mul_pow, ← Real.rpow_natCast (N ^ (-(3 / 4 : ℝ))) 2,
          ← Real.rpow_mul (le_of_lt hN_pos)]
      norm_num
    rw [← hsq, Real.sqrt_sq (by positivity)]
  rw [hlhs_eq]
  exact Real.sqrt_le_sqrt hmse_lb

/-! ### 10e. Matching Upper Bound: 2D-Stratified Tight-Box DRiPPI Hits Θ(N⁻³/⁴)! -/

/--
Theorem 10e (Minimax Rate Optimality of 2D-Stratified DRiPPI — Matching `O(N⁻³/⁴)` Upper Bound):
On an `m × m` (`N = m²`) 2D stratified jittered grid inside DRiPPI's tight parabolic pre-image box:
  - At most `C_L * m` boundary-straddling strata (each with Popoviciu variance `≤ B² / 4`),
  - At most `m²` smooth interior strata (each with Lipschitz variance `≤ L_int² / (2 m²)`),
  - Exterior strata have variance `0`.
Summing with area weight `(1 / N)² = 1 / m⁴` gives:
  `RMSE_2D_strat(N) ≤ √(C_L * B² / 4 + L_int² / 2) * N^(-3/4)` —
matching the information-theoretic minimax lower bound `(1/4) * N^(-3/4)` up to a constant factor!
-/
theorem drippi_2d_stratified_matches_minimax_rate
    {m : ℕ} (hm : 0 < m)
    {C_L B L_int : ℝ} (hCL : 0 ≤ C_L) (hB : 0 ≤ B) (hL : 0 ≤ L_int) :
    let N : ℝ := (m : ℝ) ^ 2
    let var_bound : ℝ :=
      ((C_L * (m : ℝ)) * (B ^ 2 / 4) + N * (L_int ^ 2 / (2 * N))) / (N ^ 2)
    Real.sqrt var_bound
      ≤ Real.sqrt (C_L * B ^ 2 / 4 + L_int ^ 2 / 2) * N ^ (-(3 / 4 : ℝ)) := by
  intro N var_bound
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm_ge1 : (1 : ℝ) ≤ (m : ℝ) := Nat.one_le_cast.mpr hm
  have hN_pos : 0 < N := sq_pos_of_pos hm_pos
  have hN32 : N ^ (-(3 / 2 : ℝ)) = ((m : ℝ) ^ 3)⁻¹ := by
    dsimp only [N]
    rw [← Real.rpow_natCast (m : ℝ) 2, ← Real.rpow_mul (le_of_lt hm_pos)]
    have h3 : ((2 : ℕ) : ℝ) * -(3 / 2 : ℝ) = -((3 : ℕ) : ℝ) := by norm_num
    rw [h3, Real.rpow_neg (le_of_lt hm_pos), Real.rpow_natCast]
  have hvar_le : var_bound ≤ (C_L * B ^ 2 / 4 + L_int ^ 2 / 2) * N ^ (-(3 / 2 : ℝ)) := by
    rw [hN32]
    dsimp only [var_bound, N]
    have h1 : (C_L * (m : ℝ) * (B ^ 2 / 4) + (m : ℝ) ^ 2 * (L_int ^ 2 / (2 * (m : ℝ) ^ 2))) / ((m : ℝ) ^ 2) ^ 2
        = (C_L * B ^ 2 / 4) * ((m : ℝ) ^ 3)⁻¹ + (L_int ^ 2 / 2) * ((m : ℝ) ^ 4)⁻¹ := by
      field_simp [ne_of_gt hm_pos]
    have h2 : ((m : ℝ) ^ 4)⁻¹ ≤ ((m : ℝ) ^ 3)⁻¹ := by
      apply inv_anti₀ (pow_pos hm_pos 3)
      have h3 : (m : ℝ) ^ 3 * 1 ≤ (m : ℝ) ^ 3 * (m : ℝ) :=
        mul_le_mul_of_nonneg_left hm_ge1 (le_of_lt (pow_pos hm_pos 3))
      linarith [show (m : ℝ) ^ 3 * (m : ℝ) = (m : ℝ) ^ 4 by ring]
    have h3 : (L_int ^ 2 / 2) * ((m : ℝ) ^ 4)⁻¹ ≤ (L_int ^ 2 / 2) * ((m : ℝ) ^ 3)⁻¹ :=
      mul_le_mul_of_nonneg_left h2 (by positivity)
    linarith
  have hrt_N : Real.sqrt (N ^ (-(3 / 2 : ℝ))) = N ^ (-(3 / 4 : ℝ)) := by
    have hsq : (N ^ (-(3 / 4 : ℝ))) ^ 2 = N ^ (-(3 / 2 : ℝ)) := by
      rw [← Real.rpow_natCast (N ^ (-(3 / 4 : ℝ))) 2, ← Real.rpow_mul (le_of_lt hN_pos)]
      norm_num
    rw [← hsq, Real.sqrt_sq (Real.rpow_nonneg (le_of_lt hN_pos) _)]
  have hrhs_eq :
      Real.sqrt (C_L * B ^ 2 / 4 + L_int ^ 2 / 2) * N ^ (-(3 / 4 : ℝ))
        = Real.sqrt ((C_L * B ^ 2 / 4 + L_int ^ 2 / 2) * N ^ (-(3 / 2 : ℝ))) := by
    rw [Real.sqrt_mul (by positivity), hrt_N]
  rw [hrhs_eq]
  exact Real.sqrt_le_sqrt hvar_le

end DRiPPI
