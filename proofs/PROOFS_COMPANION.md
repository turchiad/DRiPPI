# DRiPPI Caustics — Supplementary Mathematical Proofs Companion

**Companion to:** *DRiPPI Caustics: Finite-Variance Unbiased SDS Rendering via Parabolic Pre-Image Unfolding*  
**Author:** Daniel Turchiano (`turchiad@gmail.com`)  
**Formalization:** Lean 4 (`leanprover/lean4:v4.36.0`) with Mathlib (`v4.36.0`) — 16 modules, **108 theorems and supporting lemmas**, zero `sorry`, zero custom axioms.

---

## Table of Contents

1. [Overview and Verification Scope](#1-overview-and-verification-scope)
2. [Module Summary Table (108 Declarations)](#2-module-summary-table-108-declarations)
3. [How to Verify in Lean 4](#3-how-to-verify-in-lean-4)
4. [Group I — Singularity Obstructions & Catastrophe Hierarchy (26 Declarations)](#group-i--singularity-obstructions--catastrophe-hierarchy)
   - [I.1 `PixelSpaceObstruction` (9)](#i1-pixelspaceobstruction-9)
   - [I.2 `AreaLightAndGlossy` (5)](#i2-arealightandglossy-5)
   - [I.3 `SDSTransportAndHierarchy` (7)](#i3-sdstransportandhierarchy-7)
   - [I.4 `FiniteVariance` (5)](#i4-finitevariance-5)
5. [Group II — Parabolic Unfolding, MIS, Variance, Atlas & Minimax Floors (57 Declarations)](#group-ii--parabolic-unfolding-mis-variance-atlas--minimax-floors)
   - [II.1 `ParabolicJacobian` (7)](#ii1-parabolicjacobian-7)
   - [II.2 `MIS` (7)](#ii2-mis-7)
   - [II.3 `MultiFold` (7)](#ii3-multifold-7)
   - [II.4 `VarianceBounds` (16)](#ii4-variancebounds-16)
   - [II.5 `SymplecticAtlas` (8)](#ii5-symplecticatlas-8)
   - [II.6 `MinimaxOptimal` (5)](#ii6-minimaxoptimal-5)
   - [II.7 `AdaptiveAndComplexity` (7)](#ii7-adaptiveandcomplexity-7)
6. [Group III — Algorithmic & Supplementary Design Bounds (25 Declarations)](#group-iii--algorithmic--supplementary-design-bounds)
   - [III.1 `LyapunovSchmidt` (5)](#iii1-lyapunovschmidt-5)
   - [III.2 `DRiPPIFast` (4)](#iii2-drippifast-4)
   - [III.3 `DRiPPIInstant` (2)](#iii3-drippiinstant-2)
   - [III.4 `BeyondDRiPPI` (8)](#iii4-beyonddrippi-8)
   - [III.5 `OptimalConfiguration` (6)](#iii5-optimalconfiguration-6)

---

## 1. Overview and Verification Scope

This document provides complete, self-contained, human-readable mathematical statements and proofs in exact 1-to-1 correspondence with all **108 `theorem` and `lemma` declarations** across the 16 Lean 4 modules in `proofs/DRiPPIProofs/`. Modules are ordered identically to Appendix C (Table 5) of the paper.

Consistent with Section 6 (*Formal Verification and Scope Boundaries*) of the paper, the formal library consists of two distinct layers:

1. **Analytic, Measure-Theoretic, and Combinatorial Core (Layer 1):** Full proofs in exact real ($\mathbb{R}$) and extended nonnegative real (`ENNReal`, $[0, \infty]$) arithmetic. This layer covers all singularity obstructions, Fubini/Tonelli 2D $L^1 \setminus L^2$ divergence theorems, `ENNReal` Balance-Heuristic MIS unbiasedness, exact differential solid-angle Jacobians (`HasDerivAt`), Popoviciu and Hoeffding tail bounds, combinatorial pigeonhole and Rademacher minimax lower bounds, SPPM weighted AM-GM floors, and exact Fundamental Theorem of Calculus (FTC) slab quadrature.
2. **Algebraic Scaling Recurrences and Design Bounds (Layer 2):** Closed-form algebraic inequalities and recurrences proved conditional on explicit stratum-variance, Lipschitz, Brent work-depth, or local $C^2$ residual hypotheses. Every theorem in this layer is explicitly marked below with its exact conditional hypotheses.

Lean 4 verifies mathematical identities and bounds in exact real arithmetic; it does not verify 3D BVH ray-triangle traversal or FP32 GPU execution end-to-end. Section 6 of the paper enumerates the five concrete boundaries between the real-arithmetic proofs and the FP32 Vulkan implementation (4-corner eye-fold checking and 6-step eye Newton tolerance, finite multi-start defensive root discovery, capped $M \in \{4,8\}$ and $k_{\text{sub}} \in \{2,3,4\}$ adaptive masks, binary proximity/dilation activation with outer-halo $N_2$ safeguard, and FP32 stopping residuals measured empirically via 32-seed GPU $z$-tests).

---

## 2. Module Summary Table (108 Declarations)

| Group | Lean 4 Module | Count | Source File | Primary Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| **I** | `PixelSpaceObstruction` | 9 | [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean) | Sec. 4.1, Theorem 1 (Eq. 2), Rolle fold necessity |
| **I** | `AreaLightAndGlossy` | 5 | [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean) | Sec. 4.1, Proposition 2 (Eq. 3), conditional unfolding |
| **I** | `SDSTransportAndHierarchy` | 7 | [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean) | Sec. 4.1 ($A_k \in L^1 \setminus L^2$, pinhole LT, eye folds) & Thm. 4 Part 3 (SPPM) |
| **I** | `FiniteVariance` | 5 | [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean) | Sec. 4.1–4.2 ($A_2/A_3$ $L^1 \setminus L^2$, finite $L^2$ in $W_\omega$) |
| **II** | `ParabolicJacobian` | 7 | [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean) | Sec. 4.2, Theorem 3 Part 1 (Eqs. 4, 7) |
| **II** | `MIS` | 7 | [MIS.lean](DRiPPIProofs/MIS.lean) | Sec. 4.2, Theorem 3 Part 2 (Eqs. 5–6), SMS truncation bias |
| **II** | `MultiFold` | 7 | [MultiFold.lean](DRiPPIProofs/MultiFold.lean) | Sec. 4.2, Theorem 3 ($K$-fold MIS, Eq. 8, frame lift) & Sec. 5.2 ($R=2$ cell MIS) |
| **II** | `VarianceBounds` | 16 | [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean) | Sec. 4.2, Theorem 3 Part 3 (Eq. 9), exact $A_2/A_3$ moments & dominance |
| **II** | `SymplecticAtlas` | 8 | [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean) | Sec. 4.3, Eqs. 10–11 ($\mathcal{F}$, $r^*$), $O(N^{-1})$ interior, two-chart MIS |
| **II** | `MinimaxOptimal` | 5 | [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean) | Sec. 4.3, Theorem 4 Part 1 ($\Omega(N^{-3/4})$ floor & matching $\Theta(N^{-3/4})$) |
| **II** | `AdaptiveAndComplexity` | 7 | [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean) | Sec. 4.3, Theorem 4 Part 2 ($\Omega(N^{-3/2})$, $R$-round rate, Brent crossover) |
| **III** | `LyapunovSchmidt` | 5 | [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean) | Sec. 5.1 (1D double-root snap, dark certification, $\varepsilon_{\text{LS}}$) |
| **III** | `DRiPPIFast` | 4 | [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean) | Sec. 5.2 (`DRiPPI-Fast` $\mathcal{F}_{\text{tile}}$ Newton contraction & tile sizing) |
| **III** | `DRiPPIInstant` | 2 | [DRiPPIInstant.lean](DRiPPIProofs/DRiPPIInstant.lean) | Sec. 5.2 & 7.5 (`DRiPPI-Instant` exact FTC slab quadrature) |
| **III** | `BeyondDRiPPI` | 8 | [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean) | Sec. 4.2, Theorem 3 Part 2 (Balance optimality) + power-2, CV & ANOVA bounds |
| **III** | `OptimalConfiguration` | 6 | [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean) | Supplementary design bounds (aspect ratio, $N_2^* \propto (N_1^*)^{5/6}$, $\rho^{3/2}$) |
| **Total** | **16 modules** | **108** | [DRiPPIProofs.lean](DRiPPIProofs.lean) | **All paper theorems, propositions, and supplementary bounds** |

---

## 3. How to Verify in Lean 4

The Lean 4 project is configured via [lean-toolchain](lean-toolchain) (`leanprover/lean4:v4.36.0`) and [lakefile.toml](lakefile.toml) (Mathlib `v4.36.0`). From the `proofs/` directory, compile and machine-check all 16 modules with:

```bash
cd proofs
lake build
```

The root aggregator [DRiPPIProofs.lean](DRiPPIProofs.lean) imports all 16 modules and executes `#print axioms` on all 105 top-level theorems (the remaining 3 of the 108 declarations are supporting lemmas in `ParabolicJacobian.lean`—`parabolicShear_hasDerivAt_fst`, `rawNormSq_pos`, and `rawNorm_pos`—directly invoked by the audited theorems). Running `lake env lean DRiPPIProofs.lean` confirms that every theorem depends solely on standard Lean/Mathlib foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorryAx` and zero custom axioms.

---

# Group I — Singularity Obstructions & Catastrophe Hierarchy

---

## I.1 `PixelSpaceObstruction` (9)

**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Paper Connection:** Section 4.1, **Theorem 1** (*Failure of Pixel-Space Importance Warping*, Eq. 2), and the Rolle's theorem fold-necessity remark.  
**Overview:** This module establishes why importance-sampling or discretizing a caustic singularity directly in receiver (pixel) space cannot eliminate infinite variance. While an exact zero-error 1D pixel-space warp yields zero variance, any misalignment on even a single point of a continuous 2D fold curve—including an osculating parabola matching exact position, tangent, and curvature on a cubic fold—leaves a positive-width curved strip with infinite 2D second moment; furthermore, the $A_3$ cusp exhibits diverging second derivatives, and Rolle's theorem shows any multi-branch ray map must fold. By contrast, unfolding into light-direction space $W_\omega$ is open-set stable and yields strictly finite variance.

---

### 1. `DRiPPI.pixel_space_exact_warp_1d_zero_variance`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** When a 1D fold location is known with zero geometric error, the exact inverse-square-root pixel density cancels the $A_2$ singularity identically, giving a constant (zero-variance) estimator.

**Statement.** For all $\Delta > 0$ and $s > 0$,
$$\frac{\frac{1}{2} s^{-1/2}}{\frac{1}{2\sqrt{\Delta}} s^{-1/2}} = \sqrt{\Delta}.$$

**Proof.** Since $s > 0$ and $\Delta > 0$, both $s^{-1/2} > 0$ and $\sqrt{\Delta} > 0$ are nonzero. Canceling the common nonzero factor $\frac{1}{2} s^{-1/2}$ from numerator and denominator yields $1 / (1/\sqrt{\Delta}) = \sqrt{\Delta}$. $\square$

---

### 2. `DRiPPI.pixel_space_misalignment_infinite_variance`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** Any 1D pixel-space proposal density that is bounded above on any right-neighborhood of the true $A_2$ fold—as occurs automatically under any nonzero curve-location error—leaves the importance-sampled second moment strictly non-integrable ($+\infty$).

**Statement.** Let $s^* \in \mathbb{R}$, $\varepsilon > 0$, and $Q_{\max} > 0$. Let $q : \mathbb{R} \to \mathbb{R}$ satisfy $0 < q(s) \le Q_{\max}$ for all $s \in (s^*, s^* + \varepsilon]$. Then the importance-sampled second moment is not Lebesgue integrable on $(s^*, s^* + \varepsilon]$:
$$\frac{\left(\frac{1}{2}(s - s^*)^{-1/2}\right)^2}{q(s)} \notin L^1\!\big((s^*, s^* + \varepsilon],\, \mathrm{d}s\big).$$

**Proof.** Suppose for contradiction that $s \mapsto f(s)^2 / q(s)$ is integrable on $(s^*, s^* + \varepsilon]$, where $f(s) = \frac{1}{2}(s - s^*)^{-1/2}$. On $(s^*, s^* + \varepsilon]$ we have $f(s)^2 \ge 0$ and $0 < q(s) \le Q_{\max}$, so
$$0 \le \frac{f(s)^2}{Q_{\max}} \le \frac{f(s)^2}{q(s)}.$$
Since $s \mapsto f(s)^2 / Q_{\max}$ is measurable, domination implies $f(s)^2 / Q_{\max}$ is integrable on $(s^*, s^* + \varepsilon]$. Multiplying by the positive constant $Q_{\max}$ shows that $f(s)^2$ is integrable on $(s^*, s^* + \varepsilon]$. By translation invariance of the interval Lebesgue integral under the shift $t = s - s^*$, it follows that $t \mapsto (\frac{1}{2} t^{-1/2})^2$ is integrable on $(0, \varepsilon]$. This contradicts `DRiPPI.a2_fold_uniform_not_in_L2` (Module I.4). $\square$

---

### 3. `DRiPPI.pixel_space_curved_2d_discretization_fails`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** If a 2D pixel-space proposal density is bounded above on a positive-width sheared strip along a curved fold $y = \gamma(x)$, then the 2D importance-sampled second moment diverges under 2D product Lebesgue measure.

**Statement.** Let $x_1 < x_2$, $\varepsilon > 0$, $Q_{\max} > 0$, and let $\gamma : \mathbb{R} \to \mathbb{R}$ be any function. Let $q : \mathbb{R} \times \mathbb{R} \to \mathbb{R}$ satisfy $0 < q(x, \gamma(x) + t) \le Q_{\max}$ for all $x \in (x_1, x_2]$ and $t \in (0, \varepsilon]$. Then
$$(x, t) \longmapsto \frac{\left(\frac{1}{2} t^{-1/2}\right)^2}{q(x, \gamma(x) + t)} \notin L^1\!\big((x_1, x_2] \times (0, \varepsilon],\, \mathrm{d}x \otimes \mathrm{d}t\big).$$

**Proof.** Suppose for contradiction that the function is integrable on $(x_1, x_2] \times (0, \varepsilon]$ with respect to $\mathrm{d}x \otimes \mathrm{d}t$. By Fubini's theorem (`Integrable.prod_right_ae`), for Lebesgue-almost every $x \in (x_1, x_2]$ the vertical slice $t \mapsto (\frac{1}{2} t^{-1/2})^2 / q(x, \gamma(x) + t)$ is integrable on $(0, \varepsilon]$. Because $x_1 < x_2$, the restricted Lebesgue measure on $(x_1, x_2]$ has strictly positive measure $x_2 - x_1 > 0$, so there exists at least one $x \in (x_1, x_2]$ whose vertical slice is integrable on $(0, \varepsilon]$. Applying `DRiPPI.pixel_space_misalignment_infinite_variance` with $s^* = 0$ and slice proposal $t \mapsto q(x, \gamma(x) + t) \in (0, Q_{\max}]$ yields a contradiction. $\square$

---

### 4. `DRiPPI.pixel_space_a3_cusp_obstruction`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** Any pixel-space proposal density bounded above on a neighborhood $(0, \varepsilon]$ of an $A_3$ cusp ridge $r^{-2/3}$ also yields an infinite second moment.

**Statement.** Let $\varepsilon > 0$, $Q_{\max} > 0$, and $q : \mathbb{R} \to \mathbb{R}$ satisfy $0 < q(r) \le Q_{\max}$ for all $r \in (0, \varepsilon]$. Then
$$r \longmapsto \frac{(r^{-2/3})^2}{q(r)} \notin L^1\!\big((0, \varepsilon],\, \mathrm{d}r\big).$$

**Proof.** Assume for contradiction that $(r^{-2/3})^2 / q(r)$ is integrable on $(0, \varepsilon]$. Since $(r^{-2/3})^2 \ge 0$ and $0 < q(r) \le Q_{\max}$, we have $0 \le (r^{-2/3})^2 / Q_{\max} \le (r^{-2/3})^2 / q(r)$ on $(0, \varepsilon]$. By measurability and domination, $(r^{-2/3})^2 / Q_{\max}$ is integrable on $(0, \varepsilon]$; multiplying by $Q_{\max}$ yields integrability of $(r^{-2/3})^2$ on $(0, \varepsilon]$, contradicting `DRiPPI.a3_cusp_uniform_not_in_L2` (Module I.4). $\square$

---

### 5. `DRiPPI.manifold_preimage_open_set_robustness`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** In contrast to pixel-space fragility, any coarse manifold-space proposal density bounded below by $p_{\min} > 0$ on an open neighborhood of the fold pre-image guarantees a strictly finite second moment.

**Statement.** Let $(M, \nu)$ be a probability space, let $N_1 > 0$, $N_2 \ge 0$, $J_{e,\min} > 0$, $p_{\min} > 0$, and $\Phi_{\max} \in \mathbb{R}$. Let $\Phi_L, J_e, J_\Phi, p_1 : M \to \mathbb{R}$ satisfy, for $\nu$-almost every $u \in M$,
$$0 \le \Phi_L(u) \le \Phi_{\max}, \quad J_{e,\min} \le J_e(u), \quad 0 \le J_\Phi(u), \quad p_{\min} \le p_1(u).$$
Then the extended-real second moment of the MIS contribution is strictly finite:
$$\int_M \left(\operatorname{ofReal}\!\left(\frac{\Phi_L(u)}{J_e(u)\bigl(N_1 p_1(u) + N_2 J_\Phi(u)/J_e(u)\bigr)}\right)\right)^2 \mathrm{d}\nu(u) < \infty.$$

**Proof.** Let $B := \operatorname{ofReal}\!\left(\Phi_{\max} / (N_1 J_{e,\min} p_{\min})\right) \in [0, \infty)$. By `DRiPPI.sds_mis_uniform_bound` (Module II.2), for $\nu$-almost every $u \in M$ the integrand is bounded above by $\Phi_{\max} / (N_1 J_{e,\min} p_{\min})$, so its `ENNReal` lift is bounded almost everywhere by $B < \infty$. Applying `DRiPPI.drippi_finite_second_moment` (Module I.4) gives $\int_M g(u)^2\,\mathrm{d}\nu(u) \le B^2 < \infty$. $\square$

---

### 6. `DRiPPI.pixel_space_transverse_warp_infinite_variance`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** A transverse square-root pixel-space warp centered on any continuous approximate fold curve $\tilde{\gamma}$ has infinite 2D variance whenever $\tilde{\gamma}$ disagrees with the true continuous fold curve $\gamma$ at even a single point.

**Statement.** Let $a < b$, $x_0 \in (a, b)$, $c > 0$, and let $\gamma, \tilde{\gamma} : \mathbb{R} \to \mathbb{R}$ be continuous functions with $\gamma(x_0) \ne \tilde{\gamma}(x_0)$. Then there exist $x_1, x_2, \varepsilon \in \mathbb{R}$ with $a \le x_1 < x_2 \le b$ and $\varepsilon > 0$ such that
$$(x, t) \longmapsto \frac{\left(\frac{1}{2} t^{-1/2}\right)^2}{c / \sqrt{|\gamma(x) + t - \tilde{\gamma}(x)|}} \notin L^1\!\big((x_1, x_2] \times (0, \varepsilon],\, \mathrm{d}x \otimes \mathrm{d}t\big).$$

**Proof.** Set $d := |\gamma(x_0) - \tilde{\gamma}(x_0)| > 0$. Because $x \mapsto |\gamma(x) - \tilde{\gamma}(x)|$ is continuous and exceeds $d/2$ at $x_0 \in (a, b)$, there exists $r > 0$ such that the open ball $B(x_0, r) \subseteq (a, b)$ satisfies $|\gamma(x) - \tilde{\gamma}(x)| > d/2$ for all $x \in B(x_0, r)$. Set $x_1 := x_0 - r/2$, $x_2 := x_0 + r/2$, and $\varepsilon := d/4 > 0$. Clearly $a \le x_1 < x_2 \le b$ and every $x \in (x_1, x_2]$ lies in $B(x_0, r)$. For all $x \in (x_1, x_2]$ and $t \in (0, d/4]$, the reverse triangle inequality gives
$$|\gamma(x) + t - \tilde{\gamma}(x)| \ge |\gamma(x) - \tilde{\gamma}(x)| - |t| > \frac{d}{2} - \frac{d}{4} = \frac{d}{4} > 0.$$
Consequently, the transverse proposal $q(x, y) := c / \sqrt{|y - \tilde{\gamma}(x)|}$ satisfies $0 < q(x, \gamma(x) + t) \le c / \sqrt{d/4} =: Q_{\max}$ uniformly on $(x_1, x_2] \times (0, \varepsilon]$. Applying `DRiPPI.pixel_space_curved_2d_discretization_fails` proves non-integrability. $\square$

---

### 7. `DRiPPI.pixel_space_osculating_parabola_fails_on_cubic_fold`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** Even an osculating parabola matching exact position, tangent, and curvature at $x = 0$ yields infinite 2D variance on any cubic fold ($c_3 \ne 0$) inside every pixel width $W > 0$.

**Statement.** Let $W > 0$, $\kappa \in \mathbb{R}$, $c_3 \ne 0$, and $c > 0$. Define $\gamma(x) := \frac{1}{2}\kappa x^2 + \frac{1}{6} c_3 x^3$ and $\gamma_{\text{parab}}(x) := \frac{1}{2}\kappa x^2$. Then there exist $0 \le x_1 < x_2 \le W$ and $\varepsilon > 0$ such that
$$(x, t) \longmapsto \frac{\left(\frac{1}{2} t^{-1/2}\right)^2}{c / \sqrt{|\gamma(x) + t - \gamma_{\text{parab}}(x)|}} \notin L^1\!\big((x_1, x_2] \times (0, \varepsilon],\, \mathrm{d}x \otimes \mathrm{d}t\big).$$

**Proof.** Take $x_0 = W/2 \in (0, W)$. Since $W/2 > 0$ and $c_3 \ne 0$, we have $\gamma(W/2) - \gamma_{\text{parab}}(W/2) = \frac{1}{6} c_3 (W/2)^3 \ne 0$. Both $\gamma$ and $\gamma_{\text{parab}}$ are continuous polynomials, so `DRiPPI.pixel_space_transverse_warp_infinite_variance` applies directly on $(0, W)$. $\square$

---

### 8. `DRiPPI.a3_cusp_second_deriv_and_curvature_blowup`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** Along the canonical $A_3$ semicubical cusp $\gamma_{\text{cusp}}(x) = a x^{2/3}$, the second derivative blows up as $-\frac{2}{9} a x^{-4/3}$, exceeding every finite curvature ceiling near the tip.

**Statement.** Let $a > 0$. Then:
1. For every $x > 0$, $\gamma_{\text{cusp}}(t) = a t^{2/3}$ has first derivative $\frac{2}{3} a x^{-1/3}$ at $x$, and $t \mapsto \frac{2}{3} a t^{-1/3}$ has derivative $-\frac{2}{9} a x^{-4/3}$ at $x$.
2. For every $K > 0$, there exists $x_0 > 0$ such that for all $x \in (0, x_0)$, $\left|-\frac{2}{9} a x^{-4/3}\right| > K$.

*(Note: In Theorem 1 of the paper, the extrinsic curvature blowup $|g''|/(1 + g'^2)^{3/2} \sim \frac{3}{4a^2} x^{-1/3} \to \infty$ follows immediately by substituting the verified exact derivatives $g'$ and $g''$ from Part 1; Lean explicitly formalizes the exact derivatives and the unboundedness of $|g''|$.)*

**Proof.**
1. For $x > 0$ ($x \ne 0$), applying the real power derivative rule $\frac{\mathrm{d}}{\mathrm{d}t} t^p = p t^{p-1}$ with $p = 2/3$ and multiplying by $a$ gives $\frac{2}{3} a x^{-1/3}$; applying it again with $p = -1/3$ and multiplying by $\frac{2}{3} a$ gives $-\frac{2}{9} a x^{-4/3}$.
2. Given $K > 0$, set $M := \frac{9K}{2a} > 0$ and $x_0 := M^{-3/4} > 0$. For any $x \in (0, x_0)$, monotonicity of $t \mapsto t^{-4/3}$ on $(0, \infty)$ gives $x^{-4/3} > (M^{-3/4})^{-4/3} = M$. Multiplying both sides by $\frac{2}{9} a > 0$ yields $\left|-\frac{2}{9} a x^{-4/3}\right| = \frac{2}{9} a x^{-4/3} > \frac{2}{9} a M = K$. $\square$

---

### 9. `DRiPPI.unfolding_detransform_must_fold`
**Source:** [PixelSpaceObstruction.lean](DRiPPIProofs/PixelSpaceObstruction.lean)  
**Intuition:** By Rolle's theorem, any smooth ray-to-receiver map that sends two distinct rays to the same receiver point cannot be injective and must possess an interior fold where its derivative vanishes.

**Statement.** Let $u_1 < u_2$ and let $T : \mathbb{R} \to \mathbb{R}$ be continuous on $[u_1, u_2]$, differentiable on $(u_1, u_2)$, and satisfy $T(u_1) = T(u_2)$. Then:
1. $T$ is not injective, and
2. there exists $u_f \in (u_1, u_2)$ such that $T$ has derivative $0$ at $u_f$ (`HasDerivAt T 0 u_f`).

**Proof.**
1. Because $u_1 \ne u_2$ and $T(u_1) = T(u_2)$, $T$ fails injectivity immediately.
2. By Rolle's theorem (`exists_deriv_eq_zero`), there exists $u_f \in (u_1, u_2)$ with $\operatorname{deriv} T(u_f) = 0$. Since $(u_1, u_2)$ is open and $T$ is differentiable on $(u_1, u_2)$, $T$ is differentiable at $u_f$, giving `HasDerivAt T 0 u_f`. $\square$

---

## I.2 `AreaLightAndGlossy` (5)

**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Paper Connection:** Section 4.1, **Proposition 2** (*Infinite Conditional Variance under Area Lights*, Eq. 3), and Section 8 (*Limitations and Future Work*).  
**Overview:** This module resolves the area-light and glossy-microfacet paradox: although convolving an $A_2$ fold with a finite light or roughness scale $\sigma > 0$ produces a bounded physical marginal image bounded everywhere by $1/\sqrt{\sigma}$ (and an exact closed-form regularized second moment $\frac{1}{4\Delta}\log(1 + \Delta/\sigma)$ if the convolution were evaluated analytically), standard backward Monte Carlo samples light position $\ell$ and pixel offset $s$ jointly, leaving the squared conditional integrand non-integrable on $(0, \sigma] \times (0, \Delta]$. Conditional DRiPPI unfolding restores strictly finite total variance on the product space.

---

### 10. `DRiPPI.smoothed_fold_box_peak`
**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Intuition:** Convolving the $A_2$ fold $\frac{1}{2} t^{-1/2}$ with a box kernel of width $\sigma > 0$ produces an exact finite peak height of $1/\sqrt{\sigma}$.

**Statement.** For every $\sigma > 0$,
$$\frac{1}{\sigma} \int_0^\sigma \frac{1}{2} t^{-1/2}\,\mathrm{d}t = \frac{1}{\sqrt{\sigma}}.$$

**Proof.** Pulling out $\frac{1}{2}$ and integrating $t^{-1/2}$ on $[0, \sigma]$ (valid since $-1/2 > -1$) yields
$$\frac{1}{\sigma} \cdot \frac{1}{2} \cdot \frac{\sigma^{1/2} - 0^{1/2}}{1/2} = \frac{\sqrt{\sigma}}{\sigma} = \frac{1}{\sqrt{\sigma}},$$
using $(\sqrt{\sigma})^2 = \sigma$ and $\sqrt{\sigma} > 0$. $\square$

---

### 11. `DRiPPI.smoothed_fold_exact_second_moment`
**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Intuition:** Replacing the singular distance $s$ by a $\sigma$-regularized offset $s + \sigma$ gives an exact logarithmic second moment $\frac{1}{4\Delta} \log(1 + \Delta/\sigma)$ over $[0, \Delta]$.

**Statement.** For every $\sigma > 0$ and $\Delta > 0$,
$$\frac{1}{\Delta} \int_0^\Delta \left(\frac{1}{2\sqrt{s + \sigma}}\right)^2 \mathrm{d}s = \frac{1}{4\Delta} \log\!\left(1 + \frac{\Delta}{\sigma}\right).$$

**Proof.** For all $s \in [0, \Delta]$, $s + \sigma > 0$, so $\left(\frac{1}{2\sqrt{s + \sigma}}\right)^2 = \frac{1}{4}(s + \sigma)^{-1}$. Shifting variables $u = s + \sigma$ maps $[0, \Delta]$ to $[\sigma, \Delta + \sigma]$ where $u > 0$:
$$\frac{1}{\Delta} \cdot \frac{1}{4} \int_\sigma^{\Delta + \sigma} u^{-1}\,\mathrm{d}u = \frac{1}{4\Delta} \log\!\left(\frac{\Delta + \sigma}{\sigma}\right) = \frac{1}{4\Delta} \log\!\left(1 + \frac{\Delta}{\sigma}\right). \qquad \square$$

---

### 12. `DRiPPI.area_light_marginal_image_bounded`
**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Intuition:** Integrating the conditional fold integrand over a finite area light $\ell \in (0, \sigma]$ produces a physical marginal irradiance uniformly bounded by $1/\sqrt{\sigma}$ at every pixel position $s > 0$.

**Statement.** For every $\sigma > 0$ and $s > 0$,
$$\frac{1}{\sigma} \int_0^{\min(\sigma, s)} \frac{1}{2}(s - \ell)^{-1/2}\,\mathrm{d}\ell \le \frac{1}{\sqrt{\sigma}}.$$

**Proof.** Let $m := \min(\sigma, s) \in (0, \min(\sigma, s)]$. Substituting $u = s - \ell$ turns the integral into
$$\frac{1}{\sigma} \cdot \frac{1}{2} \int_{s - m}^{s} u^{-1/2}\,\mathrm{d}u = \frac{\sqrt{s} - \sqrt{s - m}}{\sigma}.$$
Since $0 \le s - m \le s$, we have $\sqrt{s - m} \le \sqrt{s}$, hence $s - m = (\sqrt{s - m})^2 \le \sqrt{s}\sqrt{s - m}$. Expanding gives
$$(\sqrt{s} - \sqrt{s - m})^2 = s + (s - m) - 2\sqrt{s}\sqrt{s - m} \le s + (s - m) - 2(s - m) = m.$$
Taking nonnegative square roots yields $\sqrt{s} - \sqrt{s - m} \le \sqrt{m} \le \sqrt{\sigma}$, and dividing by $\sigma > 0$ gives $(\sqrt{s} - \sqrt{s - m})/\sigma \le \sqrt{\sigma}/\sigma = 1/\sqrt{\sigma}$. $\square$

---

### 13. `DRiPPI.area_light_conditional_backward_mc_infinite_variance`
**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Intuition:** Despite the bounded marginal image, sampling $(\ell, s)$ jointly in backward Monte Carlo integrates the squared conditional fold before marginalizing, producing infinite variance for every $\sigma > 0$ and $\Delta > 0$.

**Statement.** Define $\operatorname{condFoldIntegrand}(\ell, s) := \frac{1}{2}(s - \ell)^{-1/2}$ if $\ell < s$, and $0$ otherwise. For every $\sigma > 0$ and $\Delta > 0$,
$$(\ell, s) \longmapsto \big(\operatorname{condFoldIntegrand}(\ell, s)\big)^2 \notin L^1\!\big((0, \sigma] \times (0, \Delta],\, \mathrm{d}\ell \otimes \mathrm{d}s\big).$$

**Proof.** Suppose for contradiction that the squared integrand is integrable on $(0, \sigma] \times (0, \Delta]$. Let $\delta := \frac{1}{2}\min(\sigma, \Delta) > 0$; then $\delta \le \sigma$ and $2\delta \le \Delta$. Restricting to $(0, \delta] \times (0, \Delta]$ preserves integrability. By Fubini's theorem (`Integrable.prod_right_ae`) and the fact that $(0, \delta]$ has positive Lebesgue measure $\delta > 0$, there exists $\ell \in (0, \delta]$ such that $s \mapsto (\operatorname{condFoldIntegrand}(\ell, s))^2$ is integrable on $(0, \Delta]$. Because $\ell \in (0, \delta]$ and $2\delta \le \Delta$, we have $(\ell, \ell + \delta] \subseteq (0, \Delta]$. Restricting further to $(\ell, \ell + \delta]$, where $s > \ell$ holds identically, shows that $s \mapsto (\frac{1}{2}(s - \ell)^{-1/2})^2 / 1$ is integrable on $(\ell, \ell + \delta]$, contradicting `DRiPPI.pixel_space_misalignment_infinite_variance` with $q \equiv 1$, $Q_{\max} = 1$, and $\varepsilon = \delta$. $\square$

---

### 14. `DRiPPI.area_light_conditional_drippi_finite_variance`
**Source:** [AreaLightAndGlossy.lean](DRiPPIProofs/AreaLightAndGlossy.lean)  
**Intuition:** Conditioning DRiPPI's manifold MIS estimator on each sampled emitter or microfacet coordinate $\ell$ restores strictly finite total variance over the joint product probability space.

**Statement.** Let $(L, \nu_L)$ and $(M, \nu_M)$ be probability spaces, let $N_1 > 0$, $N_2 \ge 0$, $J_{e,\min} > 0$, $p_{\min} > 0$, and $\Phi_{\max} \in \mathbb{R}$. Let $\Phi_L, J_e, J_\Phi, p_1 : L \times M \to \mathbb{R}$ satisfy, for $(\nu_L \otimes \nu_M)$-almost every $p = (\ell, u)$,
$$0 \le \Phi_L(p) \le \Phi_{\max}, \quad J_{e,\min} \le J_e(p), \quad 0 \le J_\Phi(p), \quad p_{\min} \le p_1(p).$$
Then
$$\int_{L \times M} \left(\operatorname{ofReal}\!\left(\frac{\Phi_L(p)}{J_e(p)\bigl(N_1 p_1(p) + N_2 J_\Phi(p)/J_e(p)\bigr)}\right)\right)^2 \mathrm{d}(\nu_L \otimes \nu_M)(p) < \infty.$$

**Proof.** Because $\nu_L \otimes \nu_M$ is a probability measure on $L \times M$, the result is an immediate specialization of `DRiPPI.manifold_preimage_open_set_robustness` to the product probability space $(L \times M, \nu_L \otimes \nu_M)$. $\square$

---

## I.3 `SDSTransportAndHierarchy` (7)

**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Paper Connection:** Section 4.1 (Arnold $A_k$ cuspoid hierarchy), Section 5.1 (4-corner eye-fold guard), Section 1 & 7.1 (pinhole SDS Light Tracing $= 0$), and **Theorem 4 Part 3** (SPPM $\Omega(N^{-1/3})$ and $\Omega(N^{-1/6})$ RMSE lower bounds).  
**Overview:** This module formalizes the geometric and asymptotic boundaries of competing SDS transport strategies: why opposite-sign eye Jacobians mandate disabling unfolding on eye folds, why forward light tracing misses pinhole SDS cameras with probability zero, why every Arnold cuspoid catastrophe $A_k$ ($k \ge 2$) belongs to $L^1 \setminus L^2$, and why 2D kernel density estimation (SPPM/VCM) cannot beat $\Omega(N^{-1/3})$ on smooth caustics or $\Omega(N^{-1/6})$ on fold cliffs—guaranteeing an explicit asymptotic crossover where DRiPPI's $O(N^{-3/4})$ strictly dominates SPPM.

---

### 15. `DRiPPI.eye_patch_sign_change_implies_eye_fold`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** If the signed eye-side Jacobian changes sign between two pixel corners, the Intermediate Value Theorem forces an interior eye fold where $\Psi_{\text{eye}}$ fails to be a diffeomorphism.

**Statement.** Let $\operatorname{detEye} : \mathbb{R} \to \mathbb{R}$ be continuous on $[0, 1]$ with $\operatorname{detEye}(0) < 0 < \operatorname{detEye}(1)$. Then there exists $t \in [0, 1]$ such that $\operatorname{detEye}(t) = 0$.

**Proof.** Since $\operatorname{detEye}(0) < 0 < \operatorname{detEye}(1)$, we have $0 \in [\operatorname{detEye}(0), \operatorname{detEye}(1)]$. Applying the Intermediate Value Theorem (`intermediate_value_Icc`) on $[0, 1]$ yields $t \in [0, 1]$ with $\operatorname{detEye}(t) = 0$. $\square$

---

### 16. `DRiPPI.pinhole_sds_light_tracing_zero_measure`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** A pinhole aperture corresponds to a single target point $\{p_0\}$ in 2D space, which has strictly zero Lebesgue measure, explaining why forward light tracing (`BDPT t=1`) connects pinhole SDS paths with probability zero.

**Statement.** For every $p_0 \in \mathbb{R} \times \mathbb{R}$, the 2D Lebesgue measure of the singleton $\{p_0\}$ satisfies
$$\operatorname{volume}(\{p_0\}) = 0.$$

**Proof.** Write $\{p_0\} = \{p_{0,1}\} \times \{p_{0,2}\}$. Using the product-measure decomposition of 2D Lebesgue measure,
$$\operatorname{volume}(\{p_0\}) = \operatorname{volume}(\{p_{0,1}\}) \cdot \operatorname{volume}(\{p_{0,2}\}) = 0 \cdot 0 = 0. \qquad \square$$

---

### 17. `DRiPPI.ak_catastrophe_in_L1`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** Every Arnold cuspoid catastrophe $A_k$ ($k \ge 2$) integrates to finite total energy $k \Delta^{1/k}$ over $(0, \Delta]$.

**Statement.** For every integer $k \ge 2$ and $\Delta > 0$, setting $p := -(k - 1)/k$,
$$\int_0^\Delta s^p\,\mathrm{d}s = k\,\Delta^{1/k}.$$

**Proof.** Since $k \ge 2$, $k > 0$ and $(k - 1)/k < 1$, so $p > -1$ and $p + 1 = 1/k > 0$. By the power-function interval integral formula (`integral_rpow`),
$$\int_0^\Delta s^p\,\mathrm{d}s = \frac{\Delta^{p+1} - 0^{p+1}}{p + 1} = \frac{\Delta^{1/k}}{1/k} = k\,\Delta^{1/k}. \qquad \square$$

---

### 18. `DRiPPI.ak_catastrophe_not_in_L2`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** The squared $A_k$ singularity $s^{-2(k-1)/k}$ has an unbounded integral near $0$ for every $k \ge 2$, so backward point-sampling has infinite variance across the entire cuspoid hierarchy.

**Statement.** For every integer $k \ge 2$, every $\Delta > 0$, and every $M \in \mathbb{R}$, there exists $\varepsilon \in (0, \Delta)$ such that
$$\int_\varepsilon^\Delta s^{-2(k-1)/k}\,\mathrm{d}s > M.$$

**Proof.** Set $d := \min(\Delta, 1) \in (0, 1]$, $q := 2(k - 1)/k$, and $C := \max(M, 0) + 1 > 0$. Since $k \ge 2$, we have $2(k - 1) \ge k$, hence $q \ge 1$. Choose $\varepsilon := d e^{-C}$; since $C > 0$, $e^{-C} < 1$, so $0 < \varepsilon < d \le \Delta$. Because $s \mapsto s^{-q}$ is continuous and nonnegative on $[\varepsilon, \Delta]$, splitting the integral at $d$ gives
$$\int_\varepsilon^\Delta s^{-q}\,\mathrm{d}s = \int_\varepsilon^d s^{-q}\,\mathrm{d}s + \int_d^\Delta s^{-q}\,\mathrm{d}s \ge \int_\varepsilon^d s^{-q}\,\mathrm{d}s.$$
On $[\varepsilon, d] \subseteq (0, 1]$, since $q \ge 1$ (i.e., $-q \le -1$), we have $s^{-q} \ge s^{-1}$. Therefore,
$$\int_\varepsilon^d s^{-q}\,\mathrm{d}s \ge \int_\varepsilon^d s^{-1}\,\mathrm{d}s = \log\!\left(\frac{d}{\varepsilon}\right) = \log(e^C) = C = \max(M, 0) + 1 > M. \qquad \square$$

---

### 19. `DRiPPI.sppm_smooth_rmse_lower_bound`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** Balancing squared smooth-kernel bias $A r^4$ against photon-count variance $B / (N r^2)$ via 3-term AM-GM floors smooth-region SPPM/VCM RMSE at $\Omega(N^{-1/3})$ for every gather radius $r > 0$.

**Statement.** *(Conditional algebraic MSE model)* For all $A, B, N, r > 0$,
$$\sqrt{3 \left(A (B/2)^2\right)^{1/3}}\, N^{-1/3} \le \sqrt{A r^4 + \frac{B}{N r^2}}.$$

**Proof.** Set $x := A r^4 > 0$ and $y := \frac{B}{2 N r^2} > 0$, so $A r^4 + \frac{B}{N r^2} = x + y + y$. Applying the equal-weight 3-term AM-GM inequality (`Real.geom_mean_le_arith_mean3_weighted` with weights $1/3, 1/3, 1/3$) gives
$$\frac{A r^4 + B/(N r^2)}{3} = \frac{x + y + y}{3} \ge (x y^2)^{1/3} = \left(A \left(\frac{B}{2}\right)^2 N^{-2}\right)^{1/3} = \left(A (B/2)^2\right)^{1/3} N^{-2/3}.$$
Multiplying by $3$ and taking nonnegative square roots yields the claimed lower bound. $\square$

---

### 20. `DRiPPI.sppm_fold_cliff_rmse_lower_bound`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** On a singular $A_2$ fold cliff where kernel blur bias degrades to $O(\sqrt{r})$ (squared bias $A r$), 3-term AM-GM floors SPPM/VCM RMSE at $\Omega(N^{-1/6})$ for every radius $r > 0$.

**Statement.** *(Conditional algebraic MSE model)* For all $A, B, N, r > 0$,
$$\sqrt{3 \left((A/2)^2 B\right)^{1/3}}\, N^{-1/6} \le \sqrt{A r + \frac{B}{N r^2}}.$$

**Proof.** Set $x := \frac{A}{2} r > 0$ and $y := \frac{B}{N r^2} > 0$, so $A r + \frac{B}{N r^2} = x + x + y$. Applying the equal-weight 3-term AM-GM inequality yields
$$\frac{A r + B/(N r^2)}{3} = \frac{x + x + y}{3} \ge (x^2 y)^{1/3} = \left(\left(\frac{A}{2}\right)^2 B N^{-1}\right)^{1/3} = \left((A/2)^2 B\right)^{1/3} N^{-1/3}.$$
Multiplying by $3$ and taking nonnegative square roots gives $\sqrt{3 ((A/2)^2 B)^{1/3}}\, N^{-1/6} \le \sqrt{A r + B/(N r^2)}$. $\square$

---

### 21. `DRiPPI.drippi_beats_sppm_asymptotically`
**Source:** [SDSTransportAndHierarchy.lean](DRiPPIProofs/SDSTransportAndHierarchy.lean)  
**Intuition:** For any positive constants, DRiPPI's $O(N^{-3/4})$ curve strictly undercuts SPPM's $\Omega(N^{-1/3})$ floor past the explicit crossover $N > (C_D / C_S)^{12/5}$.

**Statement.** *(Conditional algebraic rate comparison)* For all $C_D, C_S, N > 0$, if $N > (C_D / C_S)^{12/5}$, then
$$C_D N^{-3/4} < C_S N^{-1/3}.$$

**Proof.** Raising both sides of $(C_D / C_S)^{12/5} < N$ to the positive power $5/12$ gives $C_D / C_S < N^{5/12}$, hence $C_D < C_S N^{5/12}$. Multiplying both sides by $N^{-3/4} > 0$ and using $N^{5/12} N^{-3/4} = N^{-1/3}$ yields $C_D N^{-3/4} < C_S N^{-1/3}$. $\square$

---

## I.4 `FiniteVariance` (5)

**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Paper Connection:** Section 4.1–4.2 (foundational $L^1 \setminus L^2$ proofs for $A_2$ folds and $A_3$ cusps, and finite second moment in $W_\omega$).  
**Overview:** This module proves directly via Mathlib's `integrableOn_Ioo_rpow_iff` criterion that both the canonical $A_2$ fold integrand $\frac{1}{2} s^{-1/2}$ and the canonical $A_3$ cusp integrand $r^{-2/3}$ lie in $L^1 \setminus L^2$, whereas any `ENNReal`-valued DRiPPI MIS contribution bounded almost everywhere by a finite constant $B < \infty$ has strictly finite second moment on any probability space.

---

### 22. `DRiPPI.a2_fold_uniform_in_L1`
**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Intuition:** The canonical $A_2$ fold integrand $\frac{1}{2} s^{-1/2}$ is Lebesgue integrable on $(0, S]$ for every $S > 0$.

**Statement.** For every $S > 0$,
$$s \longmapsto \frac{1}{2} s^{-1/2} \in L^1\!\big((0, S],\, \mathrm{d}s\big).$$

**Proof.** Since $-1/2 > -1$, Mathlib's power-function integrability criterion (`intervalIntegral.integrableOn_Ioo_rpow_iff`) gives $s \mapsto s^{-1/2} \in L^1((0, S))$. Because $(0, S)$ and $(0, S]$ agree almost everywhere, scaling by $\frac{1}{2}$ yields $s \mapsto \frac{1}{2} s^{-1/2} \in L^1((0, S])$. $\square$

---

### 23. `DRiPPI.a2_fold_uniform_not_in_L2`
**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Intuition:** The squared $A_2$ fold integrand $(\frac{1}{2} s^{-1/2})^2 = \frac{1}{4} s^{-1}$ fails Lebesgue integrability on $(0, S]$ for every $S > 0$, proving infinite variance.

**Statement.** For every $S > 0$,
$$s \longmapsto \left(\frac{1}{2} s^{-1/2}\right)^2 \notin L^1\!\big((0, S],\, \mathrm{d}s\big).$$

**Proof.** Assume for contradiction that $(\frac{1}{2} s^{-1/2})^2$ is integrable on $(0, S]$. Restricting to $(0, S)$ and multiplying by $4$ gives integrability of $4(\frac{1}{2} s^{-1/2})^2 = s^{-1}$ on $(0, S)$ (using $(s^{-1/2})^2 = s^{-1}$ for $s > 0$). By `intervalIntegral.integrableOn_Ioo_rpow_iff`, this implies $-1 < -1$, a contradiction. $\square$

---

### 24. `DRiPPI.a3_cusp_uniform_in_L1`
**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Intuition:** The canonical $A_3$ cusp ridge integrand $r^{-2/3}$ is Lebesgue integrable on $(0, R]$ for every $R > 0$.

**Statement.** For every $R > 0$,
$$r \longmapsto r^{-2/3} \in L^1\!\big((0, R],\, \mathrm{d}r\big).$$

**Proof.** Because $-2/3 > -1$, `intervalIntegral.integrableOn_Ioo_rpow_iff` gives $r \mapsto r^{-2/3} \in L^1((0, R))$, and almost-everywhere equality of $(0, R)$ and $(0, R]$ extends integrability to $(0, R]$. $\square$

---

### 25. `DRiPPI.a3_cusp_uniform_not_in_L2`
**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Intuition:** The squared $A_3$ cusp ridge integrand $(r^{-2/3})^2 = r^{-4/3}$ fails Lebesgue integrability on $(0, R]$ for every $R > 0$, proving infinite variance.

**Statement.** For every $R > 0$,
$$r \longmapsto \left(r^{-2/3}\right)^2 \notin L^1\!\big((0, R],\, \mathrm{d}r\big).$$

**Proof.** Assume for contradiction that $(r^{-2/3})^2$ is integrable on $(0, R]$. Restricting to $(0, R)$, where $(r^{-2/3})^2 = r^{-4/3}$ pointwise, yields $r \mapsto r^{-4/3} \in L^1((0, R))$. By `intervalIntegral.integrableOn_Ioo_rpow_iff`, this forces $-1 < -4/3$, a contradiction. $\square$

---

### 26. `DRiPPI.drippi_finite_second_moment`
**Source:** [FiniteVariance.lean](DRiPPIProofs/FiniteVariance.lean)  
**Intuition:** Any `ENNReal` integrand bounded almost everywhere by a finite constant $B < \infty$ on a probability space has strictly finite second moment ($\le B^2 < \infty$).

**Statement.** Let $(M, \nu)$ be a probability space, let $g : M \to [0, \infty]$, and let $B \in [0, \infty)$ satisfy $g(u) \le B$ for $\nu$-almost every $u \in M$. Then
$$\int_M g(u)^2\,\mathrm{d}\nu(u) < \infty.$$

**Proof.** By monotonicity of the Lebesgue integral (`lintegral_mono_ae`) and squaring the almost-everywhere inequality $g(u) \le B$,
$$\int_M g(u)^2\,\mathrm{d}\nu(u) \le \int_M B^2\,\mathrm{d}\nu(u) = B^2 \cdot \nu(M) = B^2 < \infty,$$
since $\nu(M) = 1$ and $B < \infty$. $\square$

---

# Group II — Parabolic Unfolding, MIS, Variance, Atlas & Minimax Floors

---

## II.1 `ParabolicJacobian` (7)

**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Paper Connection:** Section 4.2, **Theorem 3 Part 1** (*Exact solid-angle Jacobian and inverse PDF*, Eqs. 4 and 7).  
**Overview:** This module proves in exact differential calculus (`HasDerivAt`) that DRiPPI's parabolic shear map $\tau(a_1, a_2) = (a_1 + \gamma a_2^2, a_2)$ has unit Jacobian determinant $\det D\tau \equiv 1$ for every curvature $\gamma \in \mathbb{R}$, computes the exact componentwise partial derivatives $\partial\boldsymbol{\omega}/\partial a_1$ and $\partial\boldsymbol{\omega}/\partial a_2$ of the central projection $\boldsymbol{\omega}(a_1, a_2) = \mathbf{r}(a_1, a_2)/\|\mathbf{r}(a_1, a_2)\|$ in local orthonormal frame coordinates $\mathbf{r} = (1, a_1 + \gamma a_2^2, a_2)$, and establishes the exact solid-angle Jacobian $\|\partial\boldsymbol{\omega}/\partial a_1 \times \partial\boldsymbol{\omega}/\partial a_2\| = \|\mathbf{r}\|^{-3}$.

---

### 27. `DRiPPI.parabolicShear_hasDerivAt_fst`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** The sheared first coordinate $u_1(a_1, a_2) = a_1 + \gamma a_2^2$ has exact partial derivatives $\partial u_1/\partial a_1 = 1$ and $\partial u_1/\partial a_2 = 2\gamma a_2$.

**Statement.** Define $\operatorname{parabolicShear}(\gamma, a_1, a_2) := (a_1 + \gamma a_2^2, a_2)$. For all $\gamma, a_1, a_2 \in \mathbb{R}$,
$$\frac{\partial}{\partial x}(x + \gamma a_2^2)\Big|_{x=a_1} = 1 \quad\text{and}\quad \frac{\partial}{\partial y}(a_1 + \gamma y^2)\Big|_{y=a_2} = 2\gamma a_2$$
in the sense of Mathlib's `HasDerivAt`.

**Proof.** Differentiating $x \mapsto x + \gamma a_2^2$ at $a_1$ via `hasDerivAt_id` plus a constant gives $1$. Differentiating $y \mapsto a_1 + \gamma y^2$ at $a_2$ via the power rule `hasDerivAt_pow 2`, constant multiplication by $\gamma$, and addition of the constant $a_1$ gives $0 + \gamma(2a_2) = 2\gamma a_2$. $\square$

---

### 28. `DRiPPI.parabolic_shear_det_eq_one`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** The parabolic shear $\tau(a_1, a_2) = (a_1 + \gamma a_2^2, a_2)$ is globally area-preserving ($\det D\tau = 1$) for every shear curvature $\gamma \in \mathbb{R}$.

**Statement.** Define the $2 \times 2$ Jacobian matrix
$$D\tau(\gamma, a_2) := \begin{pmatrix} 1 & 2\gamma a_2 \\ 0 & 1 \end{pmatrix}.$$
Then $\det\bigl(D\tau(\gamma, a_2)\bigr) = 1$ for all $\gamma, a_2 \in \mathbb{R}$.

**Proof.** Direct $2 \times 2$ determinant expansion (`Matrix.det_fin_two`) gives $1 \cdot 1 - (2\gamma a_2) \cdot 0 = 1$. $\square$

---

### 29. `DRiPPI.rawNormSq_pos`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** Because the unnormalized ray $\mathbf{r}(a_1, a_2) = (1, a_1 + \gamma a_2^2, a_2)$ has unit component along $\mathbf{d}_f$, its squared Euclidean norm is strictly positive everywhere.

**Statement.** Let $\mathbf{r}(\gamma, a_1, a_2) := (1, a_1 + \gamma a_2^2, a_2)$ and $\|\mathbf{v}\|_3^2 := v_1^2 + v_2^2 + v_3^2$. For all $\gamma, a_1, a_2 \in \mathbb{R}$,
$$\|\mathbf{r}(\gamma, a_1, a_2)\|_3^2 = 1 + (a_1 + \gamma a_2^2)^2 + a_2^2 > 0.$$

**Proof.** Both $(a_1 + \gamma a_2^2)^2 \ge 0$ and $a_2^2 \ge 0$, so adding $1^2 = 1$ yields a strictly positive sum ($\ge 1 > 0$). $\square$

---

### 30. `DRiPPI.rawNorm_pos`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** The Euclidean norm $\rho = \|\mathbf{r}(\gamma, a_1, a_2)\|$ is strictly positive everywhere, ensuring central projection $\boldsymbol{\omega} = \mathbf{r}/\rho$ never divides by zero.

**Statement.** Defining $\rho(\gamma, a_1, a_2) := \sqrt{\|\mathbf{r}(\gamma, a_1, a_2)\|_3^2}$, we have $\rho(\gamma, a_1, a_2) > 0$ for all $\gamma, a_1, a_2 \in \mathbb{R}$.

**Proof.** Immediate from `Real.sqrt_pos` applied to `DRiPPI.rawNormSq_pos`. $\square$

---

### 31. `DRiPPI.omegaDir_hasDerivAt_a1`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** Differentiating $\boldsymbol{\omega}(a_1, a_2) = \mathbf{r}/\rho$ with respect to $a_1$ yields the exact closed-form partial derivative vector $\partial\boldsymbol{\omega}/\partial a_1$.

**Statement.** Let $u_1 := a_1 + \gamma a_2^2$, $\rho := \sqrt{1 + u_1^2 + a_2^2}$, and $\boldsymbol{\omega}(\gamma, a_1, a_2) := (1/\rho,\, u_1/\rho,\, a_2/\rho)$. For all $\gamma, a_1, a_2 \in \mathbb{R}$, the three components of $x \mapsto \boldsymbol{\omega}(\gamma, x, a_2)$ satisfy `HasDerivAt` at $x = a_1$ with derivative vector
$$\frac{\partial\boldsymbol{\omega}}{\partial a_1} = \left(-\frac{u_1}{\rho^3},\; \frac{1 + a_2^2}{\rho^3},\; -\frac{u_1 a_2}{\rho^3}\right).$$

**Proof.** Let $s(x) := 1 + (x + \gamma a_2^2)^2 + a_2^2 > 0$. By the chain rule, $s'(a_1) = 2u_1$, so $\rho'(a_1) = \frac{2u_1}{2\sqrt{s}} = \frac{u_1}{\rho}$. Applying the quotient rule (`HasDerivAt.div`) to each component and substituting $\rho^2 = s = 1 + u_1^2 + a_2^2$ and $\rho^3 = s\rho$:
- Component 1: $(1/\rho)' = -\rho'/\rho^2 = -u_1/\rho^3$.
- Component 2: $(u_1/\rho)' = (\rho - u_1\rho')/\rho^2 = (s - u_1^2)/\rho^3 = (1 + a_2^2)/\rho^3$.
- Component 3: $(a_2/\rho)' = -a_2\rho'/\rho^2 = -u_1 a_2/\rho^3$. $\square$

---

### 32. `DRiPPI.omegaDir_hasDerivAt_a2`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** Differentiating $\boldsymbol{\omega}(a_1, a_2) = \mathbf{r}/\rho$ with respect to $a_2$ (incorporating the shear derivative $k = 2\gamma a_2$) yields the exact closed-form partial derivative vector $\partial\boldsymbol{\omega}/\partial a_2$.

**Statement.** With $u_1 := a_1 + \gamma a_2^2$, $k := 2\gamma a_2$, $\rho := \sqrt{1 + u_1^2 + a_2^2}$, $s := 1 + u_1^2 + a_2^2$, and $d := u_1 k + a_2$, the three components of $y \mapsto \boldsymbol{\omega}(\gamma, a_1, y)$ satisfy `HasDerivAt` at $y = a_2$ with derivative vector
$$\frac{\partial\boldsymbol{\omega}}{\partial a_2} = \left(-\frac{d}{\rho^3},\; \frac{k s - d u_1}{\rho^3},\; \frac{s - d a_2}{\rho^3}\right).$$

**Proof.** By `DRiPPI.parabolicShear_hasDerivAt_fst`, $\frac{\partial u_1}{\partial a_2} = k$. Differentiating $s(y) = 1 + (a_1 + \gamma y^2)^2 + y^2$ gives $s'(a_2) = 2(u_1 k + a_2) = 2d$, so $\rho'(a_2) = d/\rho$. Applying the quotient rule componentwise and using $\rho^2 = s$ and $\rho^3 = s\rho$:
- Component 1: $(1/\rho)' = -d/\rho^3$.
- Component 2: $(u_1/\rho)' = (k\rho - u_1 d/\rho)/\rho^2 = (ks - d u_1)/\rho^3$.
- Component 3: $(a_2/\rho)' = (\rho - a_2 d/\rho)/\rho^2 = (s - d a_2)/\rho^3$. $\square$

---

### 33. `DRiPPI.parabolic_lightdir_solid_angle_jacobian`
**Source:** [ParabolicJacobian.lean](DRiPPIProofs/ParabolicJacobian.lean)  
**Intuition:** The solid-angle area element $\|\partial\boldsymbol{\omega}/\partial a_1 \times \partial\boldsymbol{\omega}/\partial a_2\|$ of the sheared parabolic cone $W_\omega$ equals $\|\mathbf{r}(a_1, a_2)\|^{-3}$ identically, independent of the shear slope $2\gamma a_2$ beyond $\mathbf{r}$ itself.

**Statement.** For all $\gamma, a_1, a_2 \in \mathbb{R}$,
$$\left\|\frac{\partial\boldsymbol{\omega}}{\partial a_1} \times \frac{\partial\boldsymbol{\omega}}{\partial a_2}\right\|_3 = \frac{1}{\rho(\gamma, a_1, a_2)^3}.$$

**Proof.** Let $u_1 := a_1 + \gamma a_2^2$, $s := 1 + u_1^2 + a_2^2 > 0$, and $\rho := \sqrt{s} > 0$, so $\rho^2 = s$ and $\rho^6 = s^3$. Computing the three components of the cross product $\mathbf{c} := \frac{\partial\boldsymbol{\omega}}{\partial a_1} \times \frac{\partial\boldsymbol{\omega}}{\partial a_2}$ directly from the formulas in Theorems 31–32 and summing their squares in exact polynomial algebra (`field_simp` + `ring` after substituting $\rho^6 = s^3$) shows that every factor involving $k = 2\gamma a_2$ cancels identically, leaving
$$\|\mathbf{c}\|_3^2 = \frac{s^3}{\rho^{12}} = \frac{\rho^6}{\rho^{12}} = \left(\frac{1}{\rho^3}\right)^2.$$
Taking the nonnegative square root (since $1/\rho^3 > 0$) yields $\|\mathbf{c}\|_3 = 1/\rho^3$. $\square$

---

## II.2 `MIS` (7)

**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Paper Connection:** Section 4.2, **Theorem 3 Part 2** (*Exact unbiasedness*, Eqs. 5–6), and Section 7.1 (SMS truncation bias).  
**Overview:** This module formalizes single-fold SDS Manifold-Space Balance-Heuristic MIS: exact pointwise cancellation of $J_\Phi = 0$, zero clipping bias outside $\operatorname{supp}(p_1)$, a uniform upper bound independent of $J_\Phi \to 0$, full measure-theoretic `ENNReal` unbiasedness over arbitrary measurable manifolds, untruncated geometric-series stochastic SMS MIS unbiasedness, and strict negative bias of any hard-capped $M$-step Bernoulli SMS estimator.

---

### 34. `DRiPPI.sds_mis_pointwise_cancel`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Weighting forward and backward manifold densities by Balance-Heuristic MIS cancels the denominator identically to recover the exact SDS integrand $\Phi_L / J_e$ without dividing by $J_\Phi$.

**Statement.** For all $N_1, N_2, \Phi_L, J_e, J_\Phi, p_1 \in \mathbb{R}$ with $J_e \ne 0$ and $D := N_1 p_1 + N_2 (J_\Phi / J_e) \ne 0$,
$$N_1 \frac{\Phi_L}{J_e D}\, p_1 + N_2 \frac{\Phi_L}{J_e D}\, \frac{J_\Phi}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Factoring out $\frac{\Phi_L}{J_e D}$ on the left gives $\frac{\Phi_L}{J_e D}\bigl(N_1 p_1 + N_2 (J_\Phi / J_e)\bigr) = \frac{\Phi_L}{J_e D} \cdot D = \frac{\Phi_L}{J_e}$ because $J_e \ne 0$ and $D \ne 0$. $\square$

---

### 35. `DRiPPI.sds_mis_at_fold_singularity`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Directly on a caustic fold or cusp where $J_\Phi = 0$, any nonzero forward coverage $p_1 \ne 0$ keeps the denominator nonzero and recovers $\Phi_L / J_e$ exactly.

**Statement.** For all $N_1, N_2, \Phi_L, J_e, p_1 \in \mathbb{R}$ with $N_1 \ne 0$, $p_1 \ne 0$, and $J_e \ne 0$, setting $D := N_1 p_1 + N_2 (0 / J_e)$,
$$N_1 \frac{\Phi_L}{J_e D}\, p_1 + N_2 \frac{\Phi_L}{J_e D}\, \frac{0}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Here $D = N_1 p_1 \ne 0$ since $N_1 \ne 0$ and $p_1 \ne 0$. Applying `DRiPPI.sds_mis_pointwise_cancel` with $J_\Phi = 0$ completes the proof. $\square$

---

### 36. `DRiPPI.sds_mis_zero_clipping_bias`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Outside the compact pre-image box where $p_1 = 0$, the defensive backward branch ($N_2 \ne 0$, $J_\Phi \ne 0$) recovers $\Phi_L / J_e$ with zero clipping bias.

**Statement.** For all $N_1, N_2, \Phi_L, J_e, J_\Phi \in \mathbb{R}$ with $N_2 \ne 0$, $J_\Phi \ne 0$, and $J_e \ne 0$, setting $D := N_1 \cdot 0 + N_2 (J_\Phi / J_e)$,
$$N_1 \frac{\Phi_L}{J_e D}\cdot 0 + N_2 \frac{\Phi_L}{J_e D}\, \frac{J_\Phi}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Since $N_2 \ne 0$, $J_\Phi \ne 0$, and $J_e \ne 0$, we have $D = N_2 (J_\Phi / J_e) \ne 0$. Applying `DRiPPI.sds_mis_pointwise_cancel` with $p_1 = 0$ yields the identity. $\square$

---

### 37. `DRiPPI.sds_mis_uniform_bound`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Whenever the pre-image covers a neighborhood with $p_1 \ge p_{\min} > 0$, dropping the nonnegative backward term $N_2 J_\Phi / J_e$ uniformly caps the MIS contribution independently of $J_\Phi \to 0$.

**Statement.** Let $N_1 > 0$, $N_2 \ge 0$, $0 \le \Phi_L \le \Phi_{\max}$, $0 < J_{e,\min} \le J_e$, $0 \le J_\Phi$, and $0 < p_{\min} \le p_1$. Then
$$\frac{\Phi_L}{J_e\bigl(N_1 p_1 + N_2 (J_\Phi / J_e)\bigr)} \le \frac{\Phi_{\max}}{N_1 J_{e,\min} p_{\min}}.$$

**Proof.** Since $J_e \ge J_{e,\min} > 0$, $N_2 \ge 0$, and $J_\Phi \ge 0$, we have $N_2 (J_\Phi / J_e) \ge 0$. Hence
$$N_1 p_1 + N_2 (J_\Phi / J_e) \ge N_1 p_{\min} > 0,$$
and multiplying by $J_e \ge J_{e,\min} > 0$ gives $J_e(N_1 p_1 + N_2 J_\Phi / J_e) \ge N_1 J_{e,\min} p_{\min} > 0$. Combining $\Phi_L \le \Phi_{\max}$ (with $\Phi_{\max} \ge \Phi_L \ge 0$) with this positive denominator lower bound yields
$$\frac{\Phi_L}{J_e(N_1 p_1 + N_2 J_\Phi / J_e)} \le \frac{\Phi_{\max}}{J_e(N_1 p_1 + N_2 J_\Phi / J_e)} \le \frac{\Phi_{\max}}{N_1 J_{e,\min} p_{\min}}. \qquad \square$$

---

### 38. `DRiPPI.sds_mis_lintegral_unbiased`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Over any measurable manifold $(M, \mu)$, the sum of the expected forward and backward `ENNReal` Lebesgue integrals equals the exact SDS integral $\int_M (\Phi_L / J_e)\,\mathrm{d}\mu$.

**Statement.** Let $(M, \mu)$ be a measure space, $N_1, N_2 \in [0, \infty]$, and $\Phi_L, J_e, J_\Phi, p_1 : M \to [0, \infty]$. Define $D(u) := N_1 p_1(u) + N_2 (J_\Phi(u) / J_e(u))$. Assume:
1. $u \mapsto N_1 \frac{\Phi_L(u)}{J_e(u) D(u)} p_1(u)$ is measurable, and
2. for $\mu$-almost every $u \in M$, $\Phi_L(u) \ne 0 \implies D(u) \ne 0 \land D(u) \ne \infty$.

Then
$$\int_M N_1 \frac{\Phi_L(u)}{J_e(u) D(u)} p_1(u)\,\mathrm{d}\mu(u) + \int_M N_2 \frac{\Phi_L(u)}{J_e(u) D(u)} \frac{J_\Phi(u)}{J_e(u)}\,\mathrm{d}\mu(u) = \int_M \frac{\Phi_L(u)}{J_e(u)}\,\mathrm{d}\mu(u).$$

**Proof.** By `lintegral_add_left` (using measurability of the first integrand), the sum of the two extended-real integrals equals the integral of their pointwise sum. It suffices to prove almost-everywhere equality of integrands. Fix $u$ satisfying the support hypothesis:
- If $\Phi_L(u) = 0$, both sides equal $0$.
- If $\Phi_L(u) \ne 0$, then $0 < D(u) < \infty$, so $D(u)^{-1} D(u) = 1$ in `ENNReal` (`ENNReal.inv_mul_cancel`). Factoring out $\Phi_L(u) / (J_e(u) D(u))$ and applying `ENNReal.mul_inv` gives
$$\frac{\Phi_L(u)}{J_e(u) D(u)} \cdot D(u) = J_e(u)^{-1} \Phi_L(u) (D(u)^{-1} D(u)) = \frac{\Phi_L(u)}{J_e(u)}. \qquad \square$$

---

### 39. `DRiPPI.stochastic_sms_mis_untruncated_unbiased`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** When the backward branch uses an untruncated geometric trial to estimate $1/P_b$, the infinite geometric series cancels $P_b$ identically and preserves unbiased MIS.

**Statement.** Let $N_1, N_2, \Phi_L, J_e, J_\Phi, p_1, P_b \in \mathbb{R}$ with $J_e \ne 0$, $0 < P_b \le 1$, and $D := N_1 p_1 + N_2 (J_\Phi / J_e) \ne 0$. Let $E_{\text{geom}} := \sum_{k=0}^\infty (1 - P_b)^k$. Then
$$N_1 \frac{\Phi_L}{J_e D}\, p_1 + N_2 P_b E_{\text{geom}} \frac{\Phi_L}{J_e D}\, \frac{J_\Phi}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Since $0 \le 1 - P_b < 1$, the geometric series evaluates (`tsum_geometric_of_lt_one`) to $E_{\text{geom}} = \frac{1}{1 - (1 - P_b)} = \frac{1}{P_b}$. Therefore $N_2 P_b E_{\text{geom}} = N_2$, reducing the left-hand side directly to `DRiPPI.sds_mis_pointwise_cancel`. $\square$

---

### 40. `DRiPPI.truncated_bernoulli_strict_bias`
**Source:** [MIS.lean](DRiPPIProofs/MIS.lean)  
**Intuition:** Capping SMS's geometric reciprocal-probability trials at any finite step count $M$ strictly underestimates $1/P_b$ whenever $0 < P_b < 1$, proving hard-capped Bernoulli SMS is strictly negatively biased.

**Statement.** For every $M \in \mathbb{N}$ and every $P_b \in (0, 1)$,
$$\sum_{k=0}^{M-1} (1 - P_b)^k = \frac{1 - (1 - P_b)^M}{P_b} \;<\; \sum_{k=0}^\infty (1 - P_b)^k.$$

**Proof.** Because $1 - P_b \ne 1$, the finite geometric sum formula (`geom_sum_eq`) yields
$$\sum_{k=0}^{M-1} (1 - P_b)^k = \frac{(1 - P_b)^M - 1}{(1 - P_b) - 1} = \frac{1 - (1 - P_b)^M}{P_b}.$$
Meanwhile, the infinite series equals $1 / P_b$. Since $1 - P_b > 0$, we have $(1 - P_b)^M > 0$, so $1 - (1 - P_b)^M < 1$; dividing by $P_b > 0$ gives the strict inequality. $\square$

---

## II.3 `MultiFold` (7)

**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Paper Connection:** Section 4.2, **Theorem 3** (Eqs. 5, 8; $K$-fold overlapping mixture MIS and arbitrary 3D orthonormal-frame invariance), and Section 5.2 (`DRiPPI-Adaptive` $R = 2$ independent-mask cell MIS unbiasedness).  
**Overview:** This module extends single-fold MIS and local-frame Jacobians to the full 3D GPU setting: clearing $J_e$ into the denominator eliminates $J_\Phi / J_e$ round-trips, an arbitrary independent refinement mask $B$ in `DRiPPI-Adaptive` preserves exact `ENNReal` unbiasedness, an arbitrary $K$-fold mixture of overlapping boxes $W_{\omega,1}, \dots, W_{\omega,K}$ preserves unbiasedness, the identity $\|\boldsymbol{\omega}/\cos\theta_c\|^3 = \cos^{-3}\theta_c$ eliminates square roots from `drippi_pdf_omega`, and orthonormal-frame norm invariance plus Lagrange's identity lift the solid-angle Jacobian from canonical coordinates to any 3D frame $(\mathbf{d}_f, \mathbf{e}_1, \mathbf{e}_2)$.

---

### 41. `DRiPPI.sds_mis_cleared_denom_eq`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Multiplying $J_e$ into the MIS denominator removes the intermediate quotient $J_\Phi / J_e$ identically, yielding Eq. (5) of the paper.

**Statement.** For all $N_1, N_2, \Phi_L, J_e, J_\Phi, p_1 \in \mathbb{R}$ with $J_e \ne 0$,
$$\frac{\Phi_L}{J_e\bigl(N_1 p_1 + N_2 (J_\Phi / J_e)\bigr)} = \frac{\Phi_L}{N_1 p_1 J_e + N_2 J_\Phi}.$$

**Proof.** Since $J_e \ne 0$, distributing $J_e$ across the sum gives $J_e(N_1 p_1 + N_2 J_\Phi / J_e) = N_1 p_1 J_e + N_2 J_\Phi$. $\square$

---

### 42. `DRiPPI.sds_adaptive_cell_mis_lintegral_unbiased`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Adding a second independent boundary-refinement sampling strategy supported on any measurable mask $B \subseteq M$ preserves exact Balance-Heuristic MIS unbiasedness in `DRiPPI-Adaptive`.

**Statement.** Let $(M, \mu)$ be a measure space, $B \subseteq M$, $N_c, N_f, N_2 \in [0, \infty]$, and $\Phi_L, J_e, J_\Phi, p_c, q_f : M \to [0, \infty]$. Define
$$D(u) := N_c p_c(u) + N_f \mathbf{1}_B(u) q_f(u) + N_2 \frac{J_\Phi(u)}{J_e(u)}.$$
Assume both forward integrands $u \mapsto N_c \frac{\Phi_L(u)}{J_e(u) D(u)} p_c(u)$ and $u \mapsto N_f \frac{\Phi_L(u)}{J_e(u) D(u)} \mathbf{1}_B(u) q_f(u)$ are measurable, and that $\Phi_L(u) \ne 0 \implies D(u) \ne 0 \land D(u) \ne \infty$ holds $\mu$-almost everywhere. Then
$$\int_M N_c \frac{\Phi_L}{J_e D} p_c\,\mathrm{d}\mu + \int_M N_f \frac{\Phi_L}{J_e D} \mathbf{1}_B q_f\,\mathrm{d}\mu + \int_M N_2 \frac{\Phi_L}{J_e D} \frac{J_\Phi}{J_e}\,\mathrm{d}\mu = \int_M \frac{\Phi_L}{J_e}\,\mathrm{d}\mu.$$

**Proof.** Applying `lintegral_add_left` twice (using measurability of the first integrand and of the sum of the first two integrands) merges all three extended-real integrals into a single integral. Almost everywhere, if $\Phi_L(u) = 0$ both sides vanish; otherwise $0 < D(u) < \infty$, and factoring $\frac{\Phi_L(u)}{J_e(u) D(u)}$ multiplies it by $D(u)$, canceling $D(u)^{-1} D(u) = 1$ in `ENNReal` to leave $\Phi_L(u) / J_e(u)$. $\square$

---

### 43. `DRiPPI.sds_multifold_mis_pointwise_cancel`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Combining $K$ overlapping forward pre-image boxes with a defensive backward branch in cleared-denominator form recovers $\Phi_L / J_e$ identically.

**Statement.** Let $K \in \mathbb{N}$, $N_1, p_1 : \operatorname{Fin} K \to \mathbb{R}$, $N_2, \Phi_L, J_e, J_\Phi \in \mathbb{R}$ with $J_e \ne 0$ and $D := \bigl(\sum_{k=1}^K N_{1,k} p_{1,k}\bigr) J_e + N_2 J_\Phi \ne 0$. Then
$$\sum_{k=1}^K N_{1,k} \frac{\Phi_L}{D}\, p_{1,k} + N_2 \frac{\Phi_L}{D}\, \frac{J_\Phi}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Pull the common factor $\Phi_L / D$ out of the finite sum to obtain
$$\frac{\Phi_L}{D} \sum_{k=1}^K N_{1,k} p_{1,k} + \frac{\Phi_L}{D}\frac{N_2 J_\Phi}{J_e} = \frac{\Phi_L}{J_e D}\left[\left(\sum_{k=1}^K N_{1,k} p_{1,k}\right) J_e + N_2 J_\Phi\right] = \frac{\Phi_L}{J_e D} \cdot D = \frac{\Phi_L}{J_e}. \qquad \square$$

---

### 44. `DRiPPI.sds_multifold_mis_lintegral_unbiased`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Over any measurable manifold $(M, \mu)$, the $K$-fold overlapping mixture MIS estimator is strictly unbiased in `ENNReal`.

**Statement.** Let $(M, \mu)$ be a measure space, $K \in \mathbb{N}$, $N_1 : \operatorname{Fin} K \to [0, \infty]$, $p_1 : \operatorname{Fin} K \to M \to [0, \infty]$, $N_2 \in [0, \infty]$, and $\Phi_L, J_e, J_\Phi : M \to [0, \infty]$. Define $D(u) := \sum_{j=1}^K N_{1,j} p_{1,j}(u) + N_2 (J_\Phi(u)/J_e(u))$. Assume each forward integrand $g_k(u) := N_{1,k} \frac{\Phi_L(u)}{J_e(u) D(u)} p_{1,k}(u)$ is measurable and $\Phi_L(u) \ne 0 \implies D(u) \ne 0 \land D(u) \ne \infty$ holds $\mu$-almost everywhere. Then
$$\sum_{k=1}^K \int_M g_k(u)\,\mathrm{d}\mu(u) + \int_M N_2 \frac{\Phi_L(u)}{J_e(u) D(u)} \frac{J_\Phi(u)}{J_e(u)}\,\mathrm{d}\mu(u) = \int_M \frac{\Phi_L(u)}{J_e(u)}\,\mathrm{d}\mu(u).$$

**Proof.** By finite induction on `Finset (Fin K)` using `lintegral_add_left`, $\sum_{k=1}^K \int_M g_k\,\mathrm{d}\mu = \int_M \bigl(\sum_{k=1}^K g_k\bigr)\,\mathrm{d}\mu$. Because a finite sum of measurable functions is measurable (`Finset.measurable_sum`), one more application of `lintegral_add_left` combines the backward integral. Pointwise almost everywhere, when $\Phi_L(u) = 0$ both sides are $0$; when $\Phi_L(u) \ne 0$, factoring $\frac{\Phi_L(u)}{J_e(u) D(u)}$ gives $\frac{\Phi_L(u)}{J_e(u) D(u)} \cdot D(u) = \frac{\Phi_L(u)}{J_e(u)}$ using $0 < D(u) < \infty$. $\square$

---

### 45. `DRiPPI.invCos_cubed_eq_rawNorm_cubed`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** For any unit direction $\boldsymbol{\omega}$ with $\cos\theta_c = \boldsymbol{\omega}\cdot\mathbf{d}_f > 0$, the tangent-plane vector $\mathbf{r} = \boldsymbol{\omega}/\cos\theta_c$ satisfies $\|\mathbf{r}\|^3 = \cos^{-3}\theta_c$, justifying Eq. (8) with zero square roots.

**Statement.** Let $\boldsymbol{\omega} \in \mathbb{R}^3$ satisfy $\|\boldsymbol{\omega}\|_3^2 = 1$, and let $c > 0$. Then
$$\left(\sqrt{\left\|\frac{1}{c}\boldsymbol{\omega}\right\|_3^2}\right)^3 = \left(\frac{1}{c}\right)^3.$$

**Proof.** By homogeneity of the squared norm and $\|\boldsymbol{\omega}\|_3^2 = 1$, $\|(1/c)\boldsymbol{\omega}\|_3^2 = (1/c)^2 \|\boldsymbol{\omega}\|_3^2 = (1/c)^2$. Since $1/c > 0$, taking the square root gives $1/c$, and cubing yields $(1/c)^3$. $\square$

---

### 46. `DRiPPI.orthonormal_frame_rawNormSq_eq`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Expanding $\mathbf{r}(a_1, a_2) = \mathbf{d}_f + (a_1 + \gamma a_2^2)\mathbf{e}_1 + a_2\mathbf{e}_2$ in any 3D orthonormal frame preserves $\|\mathbf{r}\|_3^2 = 1 + (a_1 + \gamma a_2^2)^2 + a_2^2$ identically.

**Statement.** Let $\mathbf{d}, \mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^3$ satisfy $\|\mathbf{d}\|_3^2 = \|\mathbf{e}_1\|_3^2 = \|\mathbf{e}_2\|_3^2 = 1$ and $\mathbf{d}\cdot\mathbf{e}_1 = \mathbf{d}\cdot\mathbf{e}_2 = \mathbf{e}_1\cdot\mathbf{e}_2 = 0$. Then for all $\gamma, a_1, a_2 \in \mathbb{R}$,
$$\bigl\|\mathbf{d} + (a_1 + \gamma a_2^2)\mathbf{e}_1 + a_2\mathbf{e}_2\bigr\|_3^2 = \|\mathbf{r}_{\text{canon}}(\gamma, a_1, a_2)\|_3^2 = 1 + (a_1 + \gamma a_2^2)^2 + a_2^2.$$

**Proof.** Expanding the squared norm of the linear combination yields
$$\|\mathbf{d}\|_3^2 + u_1^2\|\mathbf{e}_1\|_3^2 + a_2^2\|\mathbf{e}_2\|_3^2 + 2u_1(\mathbf{d}\cdot\mathbf{e}_1) + 2a_2(\mathbf{d}\cdot\mathbf{e}_2) + 2u_1 a_2(\mathbf{e}_1\cdot\mathbf{e}_2),$$
where $u_1 = a_1 + \gamma a_2^2$. Substituting unit norms and zero dot products leaves $1 + u_1^2 + a_2^2$. $\square$

---

### 47. `DRiPPI.lagrange_cross_normSq_identity`
**Source:** [MultiFold.lean](DRiPPIProofs/MultiFold.lean)  
**Intuition:** Lagrange's identity expresses $\|\mathbf{v} \times \mathbf{w}\|_3^2$ purely in terms of inner products, which are invariant under every 3D orthogonal frame rotation.

**Statement.** For all $\mathbf{v}, \mathbf{w} \in \mathbb{R}^3$,
$$\|\mathbf{v} \times \mathbf{w}\|_3^2 = \|\mathbf{v}\|_3^2 \|\mathbf{w}\|_3^2 - (\mathbf{v} \cdot \mathbf{w})^2.$$

**Proof.** Direct polynomial expansion of both sides in coordinates $(v_1, v_2, v_3)$ and $(w_1, w_2, w_3)$ confirms exact equality (`ring`). $\square$

---

## II.4 `VarianceBounds` (16)

**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Paper Connection:** Section 4.2, **Theorem 3 Part 3** (*Uniform bound and exponential firefly suppression*, Eq. 9), plus exact closed-form near-fold / near-cusp moments and equal-compute dominance over `SpecPoly*`.  
**Overview:** This module contains 16 results quantifying variance and tail behavior: a full 2D product-measure $L^1 \setminus L^2$ proof on a 2D pixel; Popoviciu's $M^2/4$ bound and explicit $O(1/N)$ variance / $O(N^{-1/2})$ RMSE ceilings; exact closed-form second moments and means for near-fold $A_2$ pixels ($\frac{1}{4\Delta}\log(1 + \Delta/s_0)$) and near-cusp $A_3$ pixels; a finite-variance crossover dominance theorem and far-field $1/(4s_0)$ decay justifying DRiPPI's proximity activation gate; Hoeffding's exponential firefly tail bound; Cauchy-Schwarz optimal cost-weighted $(N_1, N_2)$ allocation; and equal-compute RMSE dominance over deterministic backward sampling on both $A_2$ folds and $A_3$ cusps even after accounting for DRiPPI's build overhead $c_{\text{build}}$.

---

### 48. `DRiPPI.a2_fold_2d_pixel_not_in_L2`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Extending `a2_fold_uniform_not_in_L2` to a full 2D pixel $(0, W] \times (0, S]$ under 2D product Lebesgue measure confirms that 2D pixel integration of an $A_2$ fold still has infinite variance.

**Statement.** For every $W > 0$ and $S > 0$,
$$(x, s) \longmapsto \left(\frac{1}{2} s^{-1/2}\right)^2 \notin L^1\!\big((0, W] \times (0, S],\, \mathrm{d}x \otimes \mathrm{d}s\big).$$

**Proof.** Suppose for contradiction that the function is 2D integrable on $(0, W] \times (0, S]$. By Fubini's theorem (`Integrable.prod_right_ae`), for almost every $x \in (0, W]$ the slice $s \mapsto (\frac{1}{2} s^{-1/2})^2$ is integrable on $(0, S]$. Since $W > 0$, the restricted measure on $(0, W]$ is nonzero, so at least one integrable slice exists, contradicting `DRiPPI.a2_fold_uniform_not_in_L2`. $\square$

---

### 49. `DRiPPI.popoviciu_variance_bound`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Any nonnegative random variable bounded almost surely by $M$ has variance at most $M^2 / 4$.

**Statement.** Let $(\Omega, \nu)$ be a probability space, $Y : \Omega \to \mathbb{R}$ be `AEMeasurable`, and $M \in \mathbb{R}$ satisfy $Y(\omega) \in [0, M]$ for $\nu$-almost every $\omega$. Then
$$\operatorname{Var}_\nu(Y) \le \frac{M^2}{4}.$$

**Proof.** Mathlib's bounded-range variance inequality (`variance_le_sq_of_bounded`) gives $\operatorname{Var}_\nu(Y) \le ((M - 0)/2)^2 = M^2 / 4$. $\square$

---

### 50. `DRiPPI.drippi_spp_variance_O_inv_N`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Scaling forward and backward sample counts proportionally ($N_1 = k_1 N$, $N_2 = k_2 N$) with Popoviciu ceiling $M = C / N_1$ yields an exact $O(1/N)$ variance ceiling.

**Statement.** *(Conditional algebraic variance ceiling)* Let $C, k_1, k_2, N \in \mathbb{R}$ with $k_1 > 0$ and $N > 0$. Setting $N_1 := k_1 N$, $N_2 := k_2 N$, and $M := C / N_1$,
$$N_1 \frac{M^2}{4} + N_2 \frac{M^2}{4} = \frac{\frac{C^2}{4 k_1}\left(1 + \frac{k_2}{k_1}\right)}{N}.$$

**Proof.** Substituting $M = C / (k_1 N)$ gives
$$(k_1 N + k_2 N)\frac{C^2}{4 k_1^2 N^2} = \frac{(1 + k_2/k_1) C^2}{4 k_1 N}. \qquad \square$$

---

### 51. `DRiPPI.drippi_spp_rmse_O_inv_sqrt_N`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Taking the square root of the $O(1/N)$ Popoviciu variance ceiling yields an explicit $O(N^{-1/2})$ RMSE ceiling for i.i.d. sampling.

**Statement.** *(Conditional algebraic RMSE ceiling)* Let $C \ge 0$, $k_1 > 0$, $k_2 \ge 0$, and $N > 0$. With $N_1 := k_1 N$, $N_2 := k_2 N$, and $M := C / N_1$,
$$\sqrt{N_1 \frac{M^2}{4} + N_2 \frac{M^2}{4}} = \frac{C}{2\sqrt{k_1}} \sqrt{1 + \frac{k_2}{k_1}} \, \frac{1}{\sqrt{N}}.$$

**Proof.** Substitute `DRiPPI.drippi_spp_variance_O_inv_N` and distribute $\sqrt{\cdot}$ across the nonnegative factors using $\sqrt{C^2} = C$ and $\sqrt{4} = 2$. $\square$

---

### 52. `DRiPPI.a2_near_fold_exact_second_moment`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** On a lit pixel $[s_0, s_0 + \Delta]$ separated from an $A_2$ fold by $s_0 > 0$, uniform backward sampling has exact finite second moment $\frac{1}{4\Delta}\log(1 + \Delta/s_0)$.

**Statement.** For every $s_0 > 0$ and $\Delta > 0$,
$$\frac{1}{\Delta} \int_{s_0}^{s_0 + \Delta} \left(\frac{1}{2} s^{-1/2}\right)^2 \mathrm{d}s = \frac{1}{4\Delta} \log\!\left(1 + \frac{\Delta}{s_0}\right).$$

**Proof.** For $s \in [s_0, s_0 + \Delta] \subset (0, \infty)$, $(\frac{1}{2} s^{-1/2})^2 = \frac{1}{4} s^{-1}$. Integrating (`integral_inv_of_pos`) gives
$$\frac{1}{\Delta} \cdot \frac{1}{4} \log\!\left(\frac{s_0 + \Delta}{s_0}\right) = \frac{1}{4\Delta} \log\!\left(1 + \frac{\Delta}{s_0}\right). \qquad \square$$

---

### 53. `DRiPPI.a3_near_cusp_exact_second_moment`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** On a near-cusp pixel $[r_0, r_0 + \Delta]$ ($r_0 > 0$), uniform backward sampling on the $A_3$ cusp ridge $r^{-2/3}$ has exact second moment $\frac{3}{\Delta}(r_0^{-1/3} - (r_0 + \Delta)^{-1/3})$, which diverges algebraically as $r_0 \to 0^+$.

**Statement.** For every $r_0 > 0$ and $\Delta > 0$,
$$\frac{1}{\Delta} \int_{r_0}^{r_0 + \Delta} \left(r^{-2/3}\right)^2 \mathrm{d}r = \frac{3}{\Delta}\left(r_0^{-1/3} - (r_0 + \Delta)^{-1/3}\right).$$

**Proof.** On $[r_0, r_0 + \Delta] \subset (0, \infty)$, $0 \notin [r_0, r_0 + \Delta]$ and $(r^{-2/3})^2 = r^{-4/3}$. By `integral_rpow` with exponent $-4/3 \ne -1$,
$$\frac{1}{\Delta} \cdot \frac{(r_0 + \Delta)^{-1/3} - r_0^{-1/3}}{-1/3} = \frac{3}{\Delta}\left(r_0^{-1/3} - (r_0 + \Delta)^{-1/3}\right). \qquad \square$$

---

### 54. `DRiPPI.a2_finite_variance_crossover_dominance`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Even on near-fold pixels where backward sampling has strictly finite variance ($s_0 > 0$), for any target factor $K > 0$ there is an explicit threshold $s^* > 0$ below which backward's second moment exceeds $K V_D$.

**Statement.** For all $\Delta > 0$, $K > 0$, and $V_D > 0$, there exists $s^* > 0$ (explicitly $s^* = \Delta \exp(-4\Delta K V_D)$) such that for every $s_0 \in (0, s^*)$,
$$K V_D < \frac{1}{4\Delta}\log\!\left(1 + \frac{\Delta}{s_0}\right).$$

**Proof.** Take $s^* := \Delta / \exp(4\Delta K V_D) > 0$. For $0 < s_0 < s^*$, we have $\Delta / s_0 > \exp(4\Delta K V_D)$, so $1 + \Delta / s_0 > \exp(4\Delta K V_D)$. Taking $\log$ gives $\log(1 + \Delta/s_0) > 4\Delta K V_D$, and dividing by $4\Delta > 0$ yields the inequality. $\square$

---

### 55. `DRiPPI.a2_far_field_variance_decay`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Far from a fold ($s_0 > 0$), uniform backward's second moment decays at least as $1 / (4 s_0)$, explaining mathematically why smooth far-field pixels should bypass unfolding.

**Statement.** For every $s_0 > 0$ and $\Delta > 0$,
$$\frac{1}{4\Delta}\log\!\left(1 + \frac{\Delta}{s_0}\right) \le \frac{1}{4 s_0}.$$

**Proof.** Using the elementary inequality $\log(1 + x) \le x$ for $x = \Delta / s_0 > 0$ (`Real.log_le_sub_one_of_pos`),
$$\frac{1}{4\Delta}\log\!\left(1 + \frac{\Delta}{s_0}\right) \le \frac{1}{4\Delta}\cdot\frac{\Delta}{s_0} = \frac{1}{4 s_0}. \qquad \square$$

---

### 56. `DRiPPI.drippi_hoeffding_firefly_tail_bound`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Because each independent unfolded DRiPPI sample lies in $[0, C / N_1]$ uniformly, Hoeffding's inequality guarantees exponential suppression of firefly spikes (Eq. 9 of the paper).

**Statement.** Let $(\Omega, \mu)$ be a probability space, $N_1 \in \mathbb{N}$ with $N_1 > 0$, $C > 0$, and $\varepsilon \ge 0$. Let $Y : \mathbb{N} \to \Omega \to \mathbb{R}$ be mutually independent (`iIndepFun`), with each $Y_i$ ($i < N_1$) `AEMeasurable` and satisfying $Y_i(\omega) \in [0, C / N_1]$ for $\mu$-almost every $\omega$. Then
$$\mu_{\text{real}}\!\left(\left\{\omega : \sum_{i=0}^{N_1 - 1}\bigl(Y_i(\omega) - \mathbb{E}[Y_i]\bigr) \ge \varepsilon\right\}\right) \le \exp\!\left(-\frac{2 N_1 \varepsilon^2}{C^2}\right).$$

**Proof.** Each centered random variable $Z_i := Y_i - \mathbb{E}[Y_i]$ inherits independence from $Y$ and, since $Y_i \in [0, C/N_1]$ a.e., satisfies Hoeffding's lemma (`hasSubgaussianMGF_of_mem_Icc`) with sub-Gaussian variance proxy
$$c_i = \left(\frac{C / N_1 - 0}{2}\right)^2 = \frac{C^2}{4 N_1^2}.$$
Applying the sub-Gaussian tail bound for independent sums (`HasSubgaussianMGF.measure_sum_range_ge_le_of_iIndepFun`) yields
$$\Pr\!\left(\sum_{i=0}^{N_1 - 1} Z_i \ge \varepsilon\right) \le \exp\!\left(-\frac{\varepsilon^2}{2 N_1 (C^2 / (4 N_1^2))}\right) = \exp\!\left(-\frac{2 N_1 \varepsilon^2}{C^2}\right). \qquad \square$$

---

### 57. `DRiPPI.optimal_allocation_cauchy_schwarz`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** For fixed compute budget $T = c_1 N_1 + c_2 N_2$ and two-branch variance $V_1/N_1 + V_2/N_2$, Cauchy-Schwarz lower-bounds the variance-cost product by $(\sqrt{c_1 V_1} + \sqrt{c_2 V_2})^2$.

**Statement.** *(Conditional algebraic allocation bound)* Let $c_1, c_2, N_1, N_2 > 0$ and $V_1, V_2 \ge 0$. Then
$$\left(\sqrt{c_1 V_1} + \sqrt{c_2 V_2}\right)^2 \le \left(\frac{V_1}{N_1} + \frac{V_2}{N_2}\right)(c_1 N_1 + c_2 N_2).$$

**Proof.** Direct algebraic expansion gives the exact sum-of-squares difference
$$\left(\frac{V_1}{N_1} + \frac{V_2}{N_2}\right)(c_1 N_1 + c_2 N_2) - \left(\sqrt{c_1 V_1} + \sqrt{c_2 V_2}\right)^2 = \left(\sqrt{V_1 c_2 \frac{N_2}{N_1}} - \sqrt{V_2 c_1 \frac{N_1}{N_2}}\right)^2 \ge 0. \qquad \square$$

---

### 58. `DRiPPI.a2_near_fold_exact_mean`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** On a near-fold pixel $[s_0, s_0 + \Delta]$, the exact mean of $\frac{1}{2} s^{-1/2}$ is $(\sqrt{s_0 + \Delta} - \sqrt{s_0}) / \Delta$.

**Statement.** For every $s_0 > 0$ and $\Delta > 0$,
$$\frac{1}{\Delta} \int_{s_0}^{s_0 + \Delta} \frac{1}{2} s^{-1/2}\,\mathrm{d}s = \frac{\sqrt{s_0 + \Delta} - \sqrt{s_0}}{\Delta}.$$

**Proof.** Since $0 \notin [s_0, s_0 + \Delta]$, pulling out $\frac{1}{2}$ and integrating $s^{-1/2}$ via `integral_rpow` yields $\frac{1}{\Delta} \cdot \frac{1}{2} \cdot \frac{(s_0 + \Delta)^{1/2} - s_0^{1/2}}{1/2} = \frac{\sqrt{s_0 + \Delta} - \sqrt{s_0}}{\Delta}$. $\square$

---

### 59. `DRiPPI.a2_near_fold_mean_sq_le`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** The squared mean of an $A_2$ near-fold pixel is bounded uniformly by $1/\Delta$, independent of how close $s_0 \to 0^+$ approaches the fold.

**Statement.** For every $s_0 > 0$ and $\Delta > 0$,
$$\left(\frac{\sqrt{s_0 + \Delta} - \sqrt{s_0}}{\Delta}\right)^2 \le \frac{1}{\Delta}.$$

**Proof.** Because $\sqrt{s_0} \le \sqrt{s_0 + \Delta}$, we have $s_0 = \sqrt{s_0}\sqrt{s_0} \le \sqrt{s_0 + \Delta}\sqrt{s_0}$, so
$$(\sqrt{s_0 + \Delta} - \sqrt{s_0})^2 = (s_0 + \Delta) + s_0 - 2\sqrt{s_0 + \Delta}\sqrt{s_0} \le \Delta.$$
Dividing by $\Delta^2 > 0$ gives $(\sqrt{s_0 + \Delta} - \sqrt{s_0})^2 / \Delta^2 \le \Delta / \Delta^2 = 1 / \Delta$. $\square$

---

### 60. `DRiPPI.a2_specpoly_exact_variance_lower_bound`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** Subtracting the universal squared-mean cap $1/\Delta$ from the exact logarithmic second moment yields an explicit lower bound on deterministic backward sampling's single-sample variance near an $A_2$ fold.

**Statement.** For every $s_0 > 0$ and $\Delta > 0$,
$$\frac{\log(1 + \Delta/s_0) - 4}{4\Delta} \le \frac{1}{\Delta}\int_{s_0}^{s_0+\Delta}\left(\frac{1}{2} s^{-1/2}\right)^2\mathrm{d}s - \left(\frac{1}{\Delta}\int_{s_0}^{s_0+\Delta}\frac{1}{2} s^{-1/2}\,\mathrm{d}s\right)^2.$$

**Proof.** Rewrite the right-hand side via `DRiPPI.a2_near_fold_exact_second_moment` and `DRiPPI.a2_near_fold_exact_mean`, then apply `DRiPPI.a2_near_fold_mean_sq_le` to obtain
$$\frac{1}{4\Delta}\log\!\left(1 + \frac{\Delta}{s_0}\right) - \frac{1}{\Delta} = \frac{\log(1 + \Delta/s_0) - 4}{4\Delta}. \qquad \square$$

---

### 61. `DRiPPI.a2_equal_compute_rmse_drippi_lt_specpoly`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** At any equal compute budget $T > c_{\text{build}}$ and any desired speedup factor $\alpha \ge 1$, there exists an explicit near-fold distance $s^* > 0$ inside which DRiPPI's RMSE is strictly smaller than $(1/\alpha)$ times `SpecPoly*`'s finite RMSE—even after paying DRiPPI's build cost $c_{\text{build}}$.

**Statement.** *(Conditional equal-compute cost model)* Let $\Delta > 0$, $0 \le c_{\text{build}} < T$, $c_{\text{SP}} > 0$, $A_D > 0$, and $\alpha \ge 1$. Then there exists $s^* > 0$ such that for all $s_0 \in (0, s^*)$, defining
$$\operatorname{var}_{\text{SP}} := \frac{1}{\Delta}\int_{s_0}^{s_0+\Delta}\left(\frac{1}{2} s^{-1/2}\right)^2\mathrm{d}s - \left(\frac{1}{\Delta}\int_{s_0}^{s_0+\Delta}\frac{1}{2} s^{-1/2}\,\mathrm{d}s\right)^2,$$
we have
$$\sqrt{\frac{A_D}{T - c_{\text{build}}}} \;<\; \frac{1}{\alpha}\sqrt{\frac{\operatorname{var}_{\text{SP}}}{T / c_{\text{SP}}}}.$$

**Proof.** Set $M := 4 + 4\Delta \alpha^2 (T / c_{\text{SP}}) (A_D / (T - c_{\text{build}}))$ and $s^* := \Delta / e^M > 0$. For $0 < s_0 < s^*$, we have $1 + \Delta / s_0 > \Delta / s_0 > e^M$, hence $\log(1 + \Delta / s_0) > M$. By `DRiPPI.a2_specpoly_exact_variance_lower_bound`,
$$\operatorname{var}_{\text{SP}} \ge \frac{\log(1 + \Delta/s_0) - 4}{4\Delta} > \alpha^2 \frac{T}{c_{\text{SP}}} \frac{A_D}{T - c_{\text{build}}}.$$
Dividing by $\alpha^2 (T / c_{\text{SP}}) > 0$ gives $\frac{A_D}{T - c_{\text{build}}} < \frac{1}{\alpha^2}\frac{\operatorname{var}_{\text{SP}}}{T / c_{\text{SP}}}$, and taking square roots yields the claimed strict inequality. $\square$

---

### 62. `DRiPPI.a3_near_cusp_exact_mean`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** On a near-cusp pixel $[r_0, r_0 + \Delta]$, the exact mean of $r^{-2/3}$ is $\frac{3}{\Delta}\bigl((r_0 + \Delta)^{1/3} - r_0^{1/3}\bigr)$.

**Statement.** For every $r_0 > 0$ and $\Delta > 0$,
$$\frac{1}{\Delta}\int_{r_0}^{r_0+\Delta} r^{-2/3}\,\mathrm{d}r = \frac{3}{\Delta}\left((r_0 + \Delta)^{1/3} - r_0^{1/3}\right).$$

**Proof.** Since $0 \notin [r_0, r_0 + \Delta]$, applying `integral_rpow` with exponent $-2/3 \ne -1$ gives $\frac{1}{\Delta} \cdot \frac{(r_0 + \Delta)^{1/3} - r_0^{1/3}}{1/3} = \frac{3}{\Delta}((r_0 + \Delta)^{1/3} - r_0^{1/3})$. $\square$

---

### 63. `DRiPPI.a3_equal_compute_rmse_drippi_lt_specpoly`
**Source:** [VarianceBounds.lean](DRiPPIProofs/VarianceBounds.lean)  
**Intuition:** At any equal compute budget $T > c_{\text{build}}$ and any factor $\alpha \ge 1$, there exists an explicit near-cusp distance $r^* > 0$ inside which DRiPPI's RMSE is strictly smaller than $(1/\alpha)$ times `SpecPoly*`'s finite RMSE on an $A_3$ cusp.

**Statement.** *(Conditional equal-compute cost model)* Let $\Delta > 0$, $0 \le c_{\text{build}} < T$, $c_{\text{SP}} > 0$, $A_D > 0$, and $\alpha \ge 1$. Then there exists $r^* > 0$ such that for all $r_0 \in (0, r^*)$, defining
$$\operatorname{var}_{\text{SP}} := \frac{1}{\Delta}\int_{r_0}^{r_0+\Delta}\left(r^{-2/3}\right)^2\mathrm{d}r - \left(\frac{1}{\Delta}\int_{r_0}^{r_0+\Delta} r^{-2/3}\,\mathrm{d}r\right)^2,$$
we have
$$\sqrt{\frac{A_D}{T - c_{\text{build}}}} \;<\; \frac{1}{\alpha}\sqrt{\frac{\operatorname{var}_{\text{SP}}}{T / c_{\text{SP}}}}.$$

**Proof.** First, subadditivity of $x \mapsto x^{1/3}$ holds because $(r_0^{1/3} + \Delta^{1/3})^3 = r_0 + \Delta + 3 r_0^{2/3}\Delta^{1/3} + 3 r_0^{1/3}\Delta^{2/3} \ge r_0 + \Delta$, hence $(r_0 + \Delta)^{1/3} - r_0^{1/3} \le \Delta^{1/3}$. Together with `DRiPPI.a3_near_cusp_exact_mean`, this bounds the squared mean uniformly by $\bigl(\frac{3}{\Delta}\Delta^{1/3}\bigr)^2$. Also $(r_0 + \Delta)^{-1/3} \le \Delta^{-1/3}$ since $r_0 + \Delta > \Delta > 0$. Define
$$K_{\text{req}} := \frac{\Delta}{3}\left(\alpha^2 \frac{T}{c_{\text{SP}}}\frac{A_D}{T - c_{\text{build}}} + \left(\frac{3}{\Delta}\Delta^{1/3}\right)^2\right) + \Delta^{-1/3} > 0, \qquad r^* := K_{\text{req}}^{-3} > 0.$$
For $0 < r_0 < r^*$, we obtain $r_0^{-1/3} > (K_{\text{req}}^{-3})^{-1/3} = K_{\text{req}}$. Combining this with `DRiPPI.a3_near_cusp_exact_second_moment` gives
$$\operatorname{var}_{\text{SP}} \ge \frac{3}{\Delta}\bigl(r_0^{-1/3} - \Delta^{-1/3}\bigr) - \left(\frac{3}{\Delta}\Delta^{1/3}\right)^2 > \alpha^2 \frac{T}{c_{\text{SP}}}\frac{A_D}{T - c_{\text{build}}}.$$
Dividing by $\alpha^2(T/c_{\text{SP}}) > 0$ and taking square roots finishes the proof. $\square$

---

## II.5 `SymplecticAtlas` (8)

**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Paper Connection:** Section 4.3, Eqs. (10)–(11) (Caustic Folding Number $\mathcal{F}$ and universal pre-image half-width $r^*$), smooth interior $O(N^{-1})$ scaling, and continuous two-chart MIS atlas theory.  
**Overview:** This module unifies the smooth backward regime ($\mathcal{F} \ll 1$, where 2D-stratified sampling achieves $O(N^{-1})$) and the unfolded near-fold regime ($\mathcal{F} \gtrsim 1$) under the dimensionless Caustic Folding Number $\mathcal{F} = \sqrt{\kappa\Delta}/\sigma_2 = \sqrt{\Delta/(2s_0)}$. It verifies that the Citardauq universal pre-image half-width $r^*$ solves $\sigma_2 r^* + \frac{1}{2}\kappa_2 (r^*)^2 = \Delta$ identically for all $\sigma_2 \ge 0$ while interpolating cleanly between $\Delta/\sigma_2$ and $\sqrt{2\Delta/\kappa_2}$, proves convexity and strict dominance of Balance MIS in the continuous chart blend $\alpha$, and characterizes the canonical S-curve $\alpha(\mathcal{F}) = \mathcal{F}^2/(1+\mathcal{F}^2)$.

---

### 64. `DRiPPI.caustic_folding_number_identity`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** Under the quadratic fold normal form $s(a) = \frac{1}{2}\kappa a^2$, the dimensionless ratio $\sqrt{\kappa\Delta}/\sigma_2$ equals $\sqrt{\Delta/(2s_0)}$ identically (Eq. 10 of the paper).

**Statement.** For all $\kappa > 0$, $a_0 > 0$, and $\Delta > 0$, setting $s_0 := \frac{1}{2}\kappa a_0^2$ and $\sigma_2 := \kappa a_0$,
$$\frac{\sqrt{\kappa\Delta}}{\sigma_2} = \sqrt{\frac{\Delta}{2 s_0}}.$$

**Proof.** Since $\sigma_2 = \kappa a_0 > 0$ and $s_0 > 0$, we have $\sigma_2 = \sqrt{\sigma_2^2}$ and
$$\frac{\kappa\Delta}{\sigma_2^2} = \frac{\kappa\Delta}{\kappa^2 a_0^2} = \frac{\Delta}{\kappa a_0^2} = \frac{\Delta}{2 s_0}.$$
Taking square roots yields $\sqrt{\kappa\Delta}/\sigma_2 = \sqrt{(\kappa\Delta)/\sigma_2^2} = \sqrt{\Delta/(2s_0)}$. $\square$

---

### 65. `DRiPPI.smooth_interior_2d_stratified_O_inv_N`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** On a fold-free smooth interior pixel, $N = m^2$ 2D-stratified strata with Lipschitz variance $L_{\text{int}}^2/(2N)$ per stratum yield $O(N^{-1})$ RMSE, faster than the $O(N^{-3/4})$ boundary rate.

**Statement.** *(Conditional algebraic stratum-variance model)* Let $m \in \mathbb{N}$ with $m > 0$ and $L_{\text{int}} \ge 0$. With $N := m^2$ and $\operatorname{var}_{\text{smooth}} := \frac{N \cdot (L_{\text{int}}^2 / (2 N))}{N^2}$,
$$\sqrt{\operatorname{var}_{\text{smooth}}} = \frac{L_{\text{int}}}{\sqrt{2}}\, N^{-1}.$$

**Proof.** Since $N > 0$, $\operatorname{var}_{\text{smooth}} = \frac{L_{\text{int}}^2}{2 N^2} = \left(\frac{L_{\text{int}}}{\sqrt{2}} N^{-1}\right)^2$. Taking the nonnegative square root gives the identity. $\square$

---

### 66. `DRiPPI.universal_unfolding_preimage_solves_quadratic`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** The Citardauq universal pre-image half-width $r^*(\sigma_2, \kappa_2, \Delta)$ (Eq. 11) is strictly positive and solves $\sigma_2 r^* + \frac{1}{2}\kappa_2 (r^*)^2 = \Delta$ identically for every $\sigma_2 \ge 0$, including $\sigma_2 = 0$.

**Statement.** Define $\operatorname{universalPreimageWidth}(\sigma_2, \kappa_2, \Delta) := \frac{2\Delta}{\sigma_2 + \sqrt{\sigma_2^2 + 2\kappa_2\Delta}}$. For all $\sigma_2 \ge 0$, $\kappa_2 > 0$, and $\Delta > 0$, letting $r := \operatorname{universalPreimageWidth}(\sigma_2, \kappa_2, \Delta)$,
$$r > 0 \quad\text{and}\quad \sigma_2 r + \frac{1}{2}\kappa_2 r^2 = \Delta.$$

**Proof.** Let $S := \sqrt{\sigma_2^2 + 2\kappa_2\Delta} > 0$, so $S^2 = \sigma_2^2 + 2\kappa_2\Delta$ and $\sigma_2 + S > 0$. Positivity of $r = 2\Delta / (\sigma_2 + S)$ is immediate. Clearing the nonzero denominator $(\sigma_2 + S)^2$ in $\sigma_2 r + \frac{1}{2}\kappa_2 r^2 - \Delta$ gives
$$2\Delta\sigma_2(\sigma_2 + S) + 2\kappa_2\Delta^2 - \Delta(\sigma_2 + S)^2 = \Delta\bigl(\sigma_2^2 + 2\kappa_2\Delta - S^2\bigr) = 0. \qquad \square$$

---

### 67. `DRiPPI.universal_unfolding_preimage_smooth_envelopes`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** The universal half-width $r^*$ is bounded simultaneously by the linear inverse Jacobian width $\Delta/\sigma_2$ and the parabolic fold width $\sqrt{2\Delta/\kappa_2}$, attaining exact equality with $\sqrt{2\Delta/\kappa_2}$ at $\sigma_2 = 0$.

**Statement.** For all $\sigma_2 \ge 0$, $\kappa_2 > 0$, and $\Delta > 0$,
1. if $\sigma_2 > 0$, then $r^*(\sigma_2, \kappa_2, \Delta) \le \Delta / \sigma_2$;
2. $r^*(\sigma_2, \kappa_2, \Delta) \le \sqrt{2\Delta / \kappa_2}$;
3. $r^*(0, \kappa_2, \Delta) = \sqrt{2\Delta / \kappa_2}$.

**Proof.**
1. Since $2\kappa_2\Delta > 0$, $\sqrt{\sigma_2^2 + 2\kappa_2\Delta} \ge \sqrt{\sigma_2^2} = \sigma_2$, so $\sigma_2 + \sqrt{\sigma_2^2 + 2\kappa_2\Delta} \ge 2\sigma_2$. Dividing $2\Delta$ by both sides gives $r^* \le \Delta/\sigma_2$.
2. Since $\sigma_2 \ge 0$ and $\sigma_2^2 \ge 0$, $\sigma_2 + \sqrt{\sigma_2^2 + 2\kappa_2\Delta} \ge \sqrt{2\kappa_2\Delta} > 0$, whence
$$r^* \le \frac{2\Delta}{\sqrt{2\kappa_2\Delta}} = \sqrt{\frac{4\Delta^2}{2\kappa_2\Delta}} = \sqrt{\frac{2\Delta}{\kappa_2}}.$$
3. Setting $\sigma_2 = 0$ makes the inequality in (2) an exact equality: $\frac{2\Delta}{\sqrt{2\kappa_2\Delta}} = \sqrt{\frac{2\Delta}{\kappa_2}}$. $\square$

---

### 68. `DRiPPI.mis_second_moment_convex_in_alpha`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** The pointwise Balance-Heuristic MIS second moment $f^2 / (\alpha p_1 + (1 - \alpha) p_2)$ is convex in the chart blend $\alpha \in [0, 1]$, ruling out spurious local minima.

**Statement.** Let $f \in \mathbb{R}$, $p_1, p_2 > 0$, $\alpha_1, \alpha_2, t \in [0, 1]$, and define $p_{\text{mix}}(\alpha) := \alpha p_1 + (1 - \alpha) p_2$. Then
$$\frac{f^2}{p_{\text{mix}}((1 - t)\alpha_1 + t\alpha_2)} \le (1 - t)\frac{f^2}{p_{\text{mix}}(\alpha_1)} + t\frac{f^2}{p_{\text{mix}}(\alpha_2)}.$$

**Proof.** Set $A := p_{\text{mix}}(\alpha_1) > 0$ and $B := p_{\text{mix}}(\alpha_2) > 0$. By linearity of $p_{\text{mix}}$, $p_{\text{mix}}((1 - t)\alpha_1 + t\alpha_2) = (1 - t)A + tB > 0$. A direct rational identity gives
$$(1 - t)\frac{f^2}{A} + t\frac{f^2}{B} - \frac{f^2}{(1 - t)A + tB} = \frac{f^2 \, t(1 - t)(A - B)^2}{AB\bigl((1 - t)A + tB\bigr)} \ge 0. \qquad \square$$

---

### 69. `DRiPPI.mis_strictly_beats_chart_average`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** Whenever $f \ne 0$ and the two chart densities differ ($p_1 \ne p_2$), Balance MIS has strictly lower pointwise second moment than a convex average of the two individual charts.

**Statement.** Let $f \ne 0$, $p_1 > 0$, $p_2 > 0$, $p_1 \ne p_2$, and $\alpha \in (0, 1)$. Then
$$\frac{f^2}{\alpha p_1 + (1 - \alpha) p_2} \;<\; \alpha\frac{f^2}{p_1} + (1 - \alpha)\frac{f^2}{p_2}.$$

**Proof.** Expanding the difference over the common positive denominator $p_1 p_2 (\alpha p_1 + (1 - \alpha) p_2)$ gives
$$\alpha\frac{f^2}{p_1} + (1 - \alpha)\frac{f^2}{p_2} - \frac{f^2}{\alpha p_1 + (1 - \alpha) p_2} = \frac{f^2\,\alpha(1 - \alpha)(p_1 - p_2)^2}{p_1 p_2 (\alpha p_1 + (1 - \alpha) p_2)} > 0,$$
because $f^2 > 0$, $\alpha > 0$, $1 - \alpha > 0$, and $(p_1 - p_2)^2 > 0$. $\square$

---

### 70. `DRiPPI.mis_two_chart_envelope_bound`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** A continuous two-chart MIS blend simultaneously inherits boundedness from the direction chart at folds ($p_2 = 0$) and from the position chart outside $W_\omega$ ($p_1 = 0$).

**Statement.** For all $f \in \mathbb{R}$, $\alpha \in (0, 1)$, and $p_1, p_2 \ge 0$,
1. if $p_1 > 0$, then $\dfrac{f^2}{\alpha p_1 + (1 - \alpha) p_2} \le \dfrac{1}{\alpha}\dfrac{f^2}{p_1}$;
2. if $p_2 > 0$, then $\dfrac{f^2}{\alpha p_1 + (1 - \alpha) p_2} \le \dfrac{1}{1 - \alpha}\dfrac{f^2}{p_2}$.

**Proof.** Since $\alpha, 1 - \alpha > 0$ and $p_1, p_2 \ge 0$, we have both $\alpha p_1 + (1 - \alpha) p_2 \ge \alpha p_1$ and $\alpha p_1 + (1 - \alpha) p_2 \ge (1 - \alpha) p_2$. Dividing the nonnegative numerator $f^2$ by these smaller positive denominators yields (1) and (2) directly. $\square$

---

### 71. `DRiPPI.canonical_folding_blend_properties`
**Source:** [SymplecticAtlas.lean](DRiPPIProofs/SymplecticAtlas.lean)  
**Intuition:** The parameter-free continuous blend $\alpha(\mathcal{F}) = \mathcal{F}^2 / (1 + \mathcal{F}^2)$ maps $[0, \infty)$ strictly monotonically onto $[0, 1)$ with midpoint $\alpha(1) = 1/2$ and physical closed form $\Delta / (\Delta + 2 s_0)$.

**Statement.** Define $\alpha(\mathcal{F}) := \mathcal{F}^2 / (1 + \mathcal{F}^2)$. For all $\mathcal{F} \in \mathbb{R}$, $0 \le \mathcal{F}_1 < \mathcal{F}_2$, $\Delta > 0$, and $s_0 > 0$:
1. $0 \le \alpha(\mathcal{F}) < 1$;
2. $\alpha(1) = 1/2$;
3. $\alpha(\mathcal{F}_1) < \alpha(\mathcal{F}_2)$;
4. $\alpha\!\left(\sqrt{\Delta / (2 s_0)}\right) = \dfrac{\Delta}{\Delta + 2 s_0}$.

**Proof.**
1. Since $0 \le \mathcal{F}^2 < 1 + \mathcal{F}^2$, dividing by $1 + \mathcal{F}^2 > 0$ gives $0 \le \alpha(\mathcal{F}) < 1$.
2. $\alpha(1) = 1^2 / (1 + 1^2) = 1/2$.
3. Cross-multiplying over positive denominators gives $\mathcal{F}_1^2(1 + \mathcal{F}_2^2) < \mathcal{F}_2^2(1 + \mathcal{F}_1^2) \iff \mathcal{F}_1^2 < \mathcal{F}_2^2$, which holds since $0 \le \mathcal{F}_1 < \mathcal{F}_2$.
4. Substituting $(\sqrt{\Delta/(2 s_0)})^2 = \Delta/(2 s_0)$ yields $\frac{\Delta/(2 s_0)}{1 + \Delta/(2 s_0)} = \frac{\Delta}{\Delta + 2 s_0}$. $\square$

---

## II.6 `MinimaxOptimal` (5)

**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Paper Connection:** Section 4.3, **Theorem 4 Part 1** (*Minimax Convergence Floors for Caustics* — non-adaptive $\Omega(N^{-3/4})$ floor and matching $\Theta(N^{-3/4})$ rate of `DRiPPI-General`).  
**Overview:** This module formalizes the information-theoretic non-adaptive minimax hierarchy: (i) Kahn–Marshall's zero-variance oracle via Cauchy-Schwarz, (ii) a finite combinatorial pigeonhole proof showing any $N = m^2$ non-adaptive queries across $m \times 2m$ boundary cells leave a strip with $\ge m$ unqueried cells, (iii) an exact Rademacher sign-averaging MSE identity parameterized by arbitrary bump area $a$, (iv) the resulting $\Omega(N^{-3/4})$ non-adaptive RMSE lower bound, and (v) the matching $O(N^{-3/4})$ upper bound for 2D-stratified `DRiPPI-General`.

> **Note on Bump-Area Parameterization ($a = w^2$ vs. $a = w^2/4$):** Theorem 74 (`rademacher_unqueried_mse_identity`) holds for any bump area $a \in \mathbb{R}$. Theorem 75 (`minimax_nonadaptive_2d_boundary_lower_bound`) instantiates the cell-area scale $a = w^2 = \frac{1}{4 m^2} = \frac{1}{4N}$ (for cell width $w = \frac{1}{2m}$), yielding $\mathrm{RMSE} \ge \frac{1}{4} N^{-3/4}$. As noted in Section 4.3 and Section 6 of the paper, a Lipschitz-1 triangular hat of base $w = \frac{1}{2m}$ and peak $\pm w/2$ has exact bump area $a_{\text{Lip-1}} = \frac{1}{2} w \cdot \frac{w}{2} = \frac{w^2}{4} = \frac{1}{16N}$, which immediately rescales the identical Rademacher bound by $1/4$ to $\mathrm{RMSE} \ge \frac{1}{16} N^{-3/4}$ (Theorem 4 Part 1 of the paper).

---

### 72. `DRiPPI.kahn_marshall_oracle_infimum_zero`
**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Intuition:** By Cauchy-Schwarz, any discrete importance sampling distribution $q$ has second moment at least $(\sum f_k)^2$, with zero variance attained only by an uncomputable oracle $q^* \propto f$.

**Statement.** Let $K \in \mathbb{N}$ and $f, q : \operatorname{Fin} K \to \mathbb{R}$ satisfy $q_k > 0$ for all $k$ and $\sum_{k=1}^K q_k = 1$. Then
$$\left(\sum_{k=1}^K f_k\right)^2 \le \sum_{k=1}^K \frac{f_k^2}{q_k}.$$

**Proof.** Apply Cauchy-Schwarz (`Finset.sum_mul_sq_le_sq_mul_sq`) to $u_k := f_k / \sqrt{q_k}$ and $v_k := \sqrt{q_k}$:
$$\left(\sum_{k=1}^K f_k\right)^2 = \left(\sum_{k=1}^K \frac{f_k}{\sqrt{q_k}}\sqrt{q_k}\right)^2 \le \left(\sum_{k=1}^K \frac{f_k^2}{q_k}\right)\left(\sum_{k=1}^K q_k\right) = \sum_{k=1}^K \frac{f_k^2}{q_k}. \qquad \square$$

---

### 73. `DRiPPI.pigeonhole_unqueried_strip`
**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Intuition:** Any non-adaptive query set of size at most $m^2$ across $m$ strips of $2m$ cells must leave at least one strip with at least $m$ unqueried cells.

**Statement.** Let $m \in \mathbb{N}$ with $m > 0$, and let $Q \subseteq \operatorname{Fin} m \times \operatorname{Fin}(2m)$ satisfy $|Q| \le m^2$. Then there exists $j \in \operatorname{Fin} m$ such that
$$\bigl|\{k \in \operatorname{Fin}(2m) : (j, k) \notin Q\}\bigr| \ge m.$$

**Proof.** Let $c(j) := |\{k \in \operatorname{Fin}(2m) : (j, k) \in Q\}|$. Summing indicator counts over all strips gives $\sum_{j \in \operatorname{Fin} m} c(j) = |Q| \le m^2$. If every strip had $c(j) \ge m + 1$, then $\sum_j c(j) \ge m(m + 1) > m^2$, a contradiction. Hence some strip $j$ has $c(j) \le m$, and since $c(j) + |\{k : (j, k) \notin Q\}| = 2m$, that strip has at least $2m - m = m$ unqueried cells. $\square$

---

### 74. `DRiPPI.rademacher_unqueried_mse_identity`
**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Intuition:** Averaging squared error uniformly over all $2^K$ independent $\pm a$ perturbations on $K$ unqueried cells decomposes exactly into $(\text{est} - \text{base})^2 + K a^2$.

**Statement.** Define recursively $\operatorname{rademacherSum}(\sigma, a) := \sum_{i=0}^{K-1} (\text{if } \sigma_i \text{ then } a \text{ else } -a)$ for $\sigma : \operatorname{Fin} K \to \operatorname{Bool}$. For all $K \in \mathbb{N}$ and all $\operatorname{est}, \operatorname{base}, a \in \mathbb{R}$,
$$\sum_{\sigma : \operatorname{Fin} K \to \operatorname{Bool}} \bigl(\operatorname{est} - (\operatorname{base} + \operatorname{rademacherSum}(\sigma, a))\bigr)^2 = 2^K \Bigl((\operatorname{est} - \operatorname{base})^2 + K a^2\Bigr).$$

**Proof.** Proceed by induction on $K$.
- *Base case ($K = 0$):* There is one empty tuple with $\operatorname{rademacherSum} = 0$, giving $(\operatorname{est} - \operatorname{base})^2 = 2^0((\operatorname{est} - \operatorname{base})^2 + 0)$.
- *Inductive step ($K \to K + 1$):* Split $\sigma : \operatorname{Fin}(K+1) \to \operatorname{Bool}$ via the head-tail bijection $(\sigma_0, \tau) \in \operatorname{Bool} \times (\operatorname{Fin} K \to \operatorname{Bool})$. Summing over $\sigma_0 \in \{\text{true}, \text{false}\}$ and applying the inductive hypothesis with shifted base values $\operatorname{base} + a$ and $\operatorname{base} - a$ gives
$$2^K\bigl((\operatorname{est} - (\operatorname{base} + a))^2 + K a^2\bigr) + 2^K\bigl((\operatorname{est} - (\operatorname{base} - a))^2 + K a^2\bigr) = 2^{K+1}\bigl((\operatorname{est} - \operatorname{base})^2 + (K + 1)a^2\bigr),$$
since $(x - a)^2 + (x + a)^2 = 2(x^2 + a^2)$. $\square$

---

### 75. `DRiPPI.minimax_nonadaptive_2d_boundary_lower_bound`
**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Intuition:** Combining at least $m$ unqueried cells on one strip with the Rademacher MSE identity forces every non-adaptive $N = m^2$-ray estimator to incur worst-case RMSE $\Omega(N^{-3/4})$.

**Statement.** Let $m, K \in \mathbb{N}$ with $0 < m \le K$, and let $\operatorname{est}, \operatorname{base} \in \mathbb{R}$. Setting $N := m^2$ and $a := \frac{1}{4N}$ (full-cell bump scale $w^2$ with $w = \frac{1}{2m}$; for Lipschitz-1 hats with $a = \frac{w^2}{4} = \frac{1}{16N}$, the constant $\frac{1}{4}$ becomes $\frac{1}{16}$),
$$\frac{1}{4} N^{-3/4} \le \sqrt{\frac{1}{2^K} \sum_{\sigma : \operatorname{Fin} K \to \operatorname{Bool}} \bigl(\operatorname{est} - (\operatorname{base} + \operatorname{rademacherSum}(\sigma, a))\bigr)^2}.$$

**Proof.** By `DRiPPI.rademacher_unqueried_mse_identity`, the radicand equals $(\operatorname{est} - \operatorname{base})^2 + K a^2$. Dropping $(\operatorname{est} - \operatorname{base})^2 \ge 0$ and using $K \ge m$ gives
$$(\operatorname{est} - \operatorname{base})^2 + K a^2 \ge m a^2 = \frac{m}{16 m^4} = \frac{1}{16 m^3} = \frac{1}{16} N^{-3/2} = \left(\frac{1}{4} N^{-3/4}\right)^2.$$
Taking nonnegative square roots yields the claimed lower bound. $\square$

---

### 76. `DRiPPI.drippi_2d_stratified_matches_minimax_rate`
**Source:** [MinimaxOptimal.lean](DRiPPIProofs/MinimaxOptimal.lean)  
**Intuition:** An $m \times m$ ($N = m^2$) 2D-stratified grid inside DRiPPI's pre-image box achieves $O(N^{-3/4})$ RMSE, matching the non-adaptive minimax floor up to a constant factor.

**Statement.** *(Conditional algebraic stratum-variance model)* Let $m \in \mathbb{N}$ with $m > 0$ and $C_L, B, L_{\text{int}} \ge 0$. Set $N := m^2$ and
$$\operatorname{var}_{\text{bound}} := \frac{(C_L m)(B^2 / 4) + N(L_{\text{int}}^2 / (2 N))}{N^2}.$$
Then
$$\sqrt{\operatorname{var}_{\text{bound}}} \le \sqrt{\frac{C_L B^2}{4} + \frac{L_{\text{int}}^2}{2}}\, N^{-3/4}.$$

**Proof.** Expanding $\operatorname{var}_{\text{bound}}$ using $N = m^2$ gives
$$\operatorname{var}_{\text{bound}} = \frac{C_L B^2}{4} m^{-3} + \frac{L_{\text{int}}^2}{2} m^{-4}.$$
Since $m \ge 1$, $m^4 \ge m^3 > 0$, hence $m^{-4} \le m^{-3} = N^{-3/2}$. Therefore $\operatorname{var}_{\text{bound}} \le \bigl(\frac{C_L B^2}{4} + \frac{L_{\text{int}}^2}{2}\bigr) N^{-3/2}$. Taking square roots and using $\sqrt{N^{-3/2}} = N^{-3/4}$ completes the proof. $\square$

---

## II.7 `AdaptiveAndComplexity` (7)

**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Paper Connection:** Section 4.3, **Theorem 4 Part 2** (*Adaptive $\Omega(N^{-3/2})$ floor and $R$-round geometric cascade rate $\Theta(N^{-\frac{3}{2}(1 - 2^{-R})})$*), plus Section 6 parallel work-depth crossover bounds.  
**Overview:** This module extends the minimax analysis to adaptive algorithms and parallel hardware complexity: (i) a 1D pigeonhole lemma and Rademacher lower bound establishing the universal adaptive $\Omega(N^{-3/2})$ floor, (ii) a matching $O(N^{-3/2})$ upper bound for full boundary-chasing subdivision, (iii) Brent work-depth wall-clock time lower bounds for non-adaptive and adaptive algorithms on $P$-lane parallel machines, (iv) the exact GPU-nonadaptive vs. CPU-adaptive accuracy phase boundary $\varepsilon^*$, and (v) the unified $R$-round geometric refinement cascade rate $\Theta(N^{-\frac{3}{2}(1 - 2^{-R})})$ linking `DRiPPI-General` ($R = 1$, $N^{-3/4}$) and `DRiPPI-Adaptive` ($R = 2$, $N^{-9/8}$).

> **Note on Bump-Area Parameterization:** As in `MinimaxOptimal`, Theorem 78 (`adaptive_1d_boundary_minimax_lower_bound`) instantiates $a = w^2 = \frac{1}{4 N^2}$ (for segment width $w = \frac{1}{2N}$), giving $\frac{1}{4} N^{-3/2}$; Lipschitz-1 triangular hats ($a = \frac{w^2}{4} = \frac{1}{16 N^2}$) rescale this directly to $\frac{1}{16} N^{-3/2}$ (Theorem 4 Part 2 of the paper).

---

### 77. `DRiPPI.pigeonhole_1d_adaptive_unqueried`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Even along a known 1D boundary curve partitioned into $2N$ segments, at most $N$ adaptive queries leave at least $N$ segments unqueried.

**Statement.** For every $N \in \mathbb{N}$ and every subset $Q \subseteq \operatorname{Fin}(2N)$ with $|Q| \le N$,
$$\bigl|\{k \in \operatorname{Fin}(2N) : k \notin Q\}\bigr| \ge N.$$

**Proof.** Partitioning $\operatorname{Fin}(2N)$ into $Q$ and its complement gives $|Q| + |\{k : k \notin Q\}| = 2N$. Since $|Q| \le N$, $|\{k : k \notin Q\}| = 2N - |Q| \ge N$. $\square$

---

### 78. `DRiPPI.adaptive_1d_boundary_minimax_lower_bound`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Combining $K \ge N$ unqueried 1D segments of bump scale $a = 1/(4N^2)$ with Rademacher sign averaging floors every adaptive $N$-ray algorithm at $\Omega(N^{-3/2})$ RMSE.

**Statement.** Let $N, K \in \mathbb{N}$ with $0 < N \le K$, and let $\operatorname{est}, \operatorname{base} \in \mathbb{R}$. Setting $a := \frac{1}{4 N^2}$ (full-cell scale $w^2$ with $w = \frac{1}{2N}$; Lipschitz-1 hats with $a = \frac{1}{16 N^2}$ yield $\frac{1}{16}$),
$$\frac{1}{4} N^{-3/2} \le \sqrt{\frac{1}{2^K} \sum_{\sigma : \operatorname{Fin} K \to \operatorname{Bool}} \bigl(\operatorname{est} - (\operatorname{base} + \operatorname{rademacherSum}(\sigma, a))\bigr)^2}.$$

**Proof.** By `DRiPPI.rademacher_unqueried_mse_identity`, the average MSE is $(\operatorname{est} - \operatorname{base})^2 + K a^2$. Since $(\operatorname{est} - \operatorname{base})^2 \ge 0$ and $K \ge N$,
$$(\operatorname{est} - \operatorname{base})^2 + K a^2 \ge N a^2 = \frac{N}{16 N^4} = \frac{1}{16} N^{-3} = \left(\frac{1}{4} N^{-3/2}\right)^2.$$
Taking square roots yields the claimed lower bound. $\square$

---

### 79. `DRiPPI.adaptive_boundary_chasing_upper_bound`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Concentrating $N$ boundary-straddling strata of side $c / N$ inside $W_\omega$ achieves exact RMSE $(c^2 B / 2) N^{-3/2}$, matching the adaptive minimax rate.

**Statement.** *(Conditional algebraic stratum-variance model)* For all $N > 0$, $c \ge 0$, and $B \ge 0$,
$$\sqrt{N \left(\frac{c^2}{N^2}\right)^2 \frac{B^2}{4}} = \frac{c^2 B}{2}\, N^{-3/2}.$$

**Proof.** Squaring the right-hand side gives $\frac{c^4 B^2}{4} N^{-3} = N \cdot \frac{c^4}{N^4} \cdot \frac{B^2}{4}$, matching the radicand identically. Since the right-hand side is nonnegative, taking square roots yields equality. $\square$

---

### 80. `DRiPPI.nonadaptive_time_complexity_lower_bound`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Inverting the non-adaptive minimax floor under Brent's parallel work law $T_{\text{wall}} \ge (W / P) T_{\text{ray}}$ yields a wall-clock lower bound $\Omega(\varepsilon^{-4/3} / P)$.

**Statement.** *(Conditional algebraic work-depth bound)* Let $\varepsilon, W, P, T_{\text{ray}} > 0$ and $T_{\text{wall}} \in \mathbb{R}$. If $\frac{1}{4} W^{-3/4} \le \varepsilon$ and $(W / P) T_{\text{ray}} \le T_{\text{wall}}$, then
$$\frac{(4\varepsilon)^{-4/3}}{P}\, T_{\text{ray}} \le T_{\text{wall}}.$$

**Proof.** Rewriting $\frac{1}{4} W^{-3/4} \le \varepsilon$ as $W^{-3/4} \le 4\varepsilon$ and inverting both positive sides gives $(4\varepsilon)^{-1} \le W^{3/4}$. Raising both sides to the positive power $4/3$ yields $(4\varepsilon)^{-4/3} \le W$. Dividing by $P > 0$ and multiplying by $T_{\text{ray}} > 0$ gives $\frac{(4\varepsilon)^{-4/3}}{P} T_{\text{ray}} \le \frac{W}{P} T_{\text{ray}} \le T_{\text{wall}}$. $\square$

---

### 81. `DRiPPI.adaptive_time_complexity_lower_bound`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Inverting the adaptive minimax floor under Brent's work-depth law $T_{\text{wall}} \ge \max(W / P, D) T_{\text{ray}}$ bounds adaptive wall-clock time from below by $\max((4\varepsilon)^{-2/3}/P, D) T_{\text{ray}}$.

**Statement.** *(Conditional algebraic work-depth bound)* Let $\varepsilon, W, P, T_{\text{ray}} > 0$ and $D, T_{\text{wall}} \in \mathbb{R}$. If $\frac{1}{4} W^{-3/2} \le \varepsilon$ and $\max(W / P, D) T_{\text{ray}} \le T_{\text{wall}}$, then
$$\max\!\left(\frac{(4\varepsilon)^{-2/3}}{P},\; D\right) T_{\text{ray}} \le T_{\text{wall}}.$$

**Proof.** From $W^{-3/2} \le 4\varepsilon$, inverting gives $(4\varepsilon)^{-1} \le W^{3/2}$, and raising to the positive power $2/3$ gives $(4\varepsilon)^{-2/3} \le W$. Dividing by $P > 0$, taking $\max(\cdot, D)$, and multiplying by $T_{\text{ray}} > 0$ yields the claimed lower bound. $\square$

---

### 82. `DRiPPI.gpu_nonadaptive_vs_cpu_adaptive_exact_crossover`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** Comparing $P_{\text{GPU}}$-lane non-adaptive throughput against serial adaptive scaling exposes an exact accuracy crossover $\varepsilon^* = C_{\text{na}}^2 / (C_{\text{ad}} P_{\text{GPU}}^{3/2})$ where parallel non-adaptive wins for $\varepsilon > \varepsilon^*$ and adaptive wins for $\varepsilon < \varepsilon^*$.

**Statement.** *(Conditional algebraic complexity model)* Let $C_{\text{na}}, C_{\text{ad}}, P_{\text{GPU}}, \varepsilon > 0$. Define
$$\varepsilon^* := \frac{C_{\text{na}}^2}{C_{\text{ad}} P_{\text{GPU}}^{3/2}}, \qquad T_{\text{gpu}} := \frac{(C_{\text{na}}/\varepsilon)^{4/3}}{P_{\text{GPU}}}, \qquad T_{\text{cpu}} := \left(\frac{C_{\text{ad}}}{\varepsilon}\right)^{2/3}.$$
Then:
1. $\varepsilon > \varepsilon^* \implies T_{\text{gpu}} < T_{\text{cpu}}$;
2. $\varepsilon < \varepsilon^* \implies T_{\text{cpu}} < T_{\text{gpu}}$;
3. $\varepsilon = \varepsilon^* \implies T_{\text{gpu}} = T_{\text{cpu}}$.

**Proof.** Computing the ratio using power laws gives the exact identity
$$\frac{T_{\text{gpu}}}{T_{\text{cpu}}} = \frac{C_{\text{na}}^{4/3} \varepsilon^{-4/3} P_{\text{GPU}}^{-1}}{C_{\text{ad}}^{2/3} \varepsilon^{-2/3}} = \left(\frac{C_{\text{na}}^2}{C_{\text{ad}} P_{\text{GPU}}^{3/2}\,\varepsilon}\right)^{2/3} = \left(\frac{\varepsilon^*}{\varepsilon}\right)^{2/3}.$$
Because $x \mapsto x^{2/3}$ is strictly increasing on $(0, \infty)$ with $1^{2/3} = 1$, comparing $\varepsilon^*/\varepsilon$ against $1$ immediately yields all three cases. $\square$

---

### 83. `DRiPPI.fixed_depth_R_round_adaptive_rate`
**Source:** [AdaptiveAndComplexity.lean](DRiPPIProofs/AdaptiveAndComplexity.lean)  
**Intuition:** An $R$-round geometric boundary-refinement cascade with linear boundary resolution $M_R = N^{1 - 2^{-R}}$ attains exact boundary RMSE $\propto N^{-\frac{3}{2}(1 - 2^{-R})}$, unifying `DRiPPI-General` ($R = 1$, $N^{-3/4}$) and `DRiPPI-Adaptive` ($R = 2$, $N^{-9/8}$).

**Statement.** *(Conditional algebraic stratum-variance model)* Let $R \in \mathbb{N}$, $N > 0$, $C_L \ge 0$, and $B \ge 0$. Set $e_R := 1 - 2^{-R}$ and $M_R := N^{e_R}$. Then
$$\sqrt{C_L M_R \left(M_R^{-2}\right)^2 \frac{B^2}{4}} = \frac{\sqrt{C_L}\, B}{2}\, N^{-\frac{3}{2} e_R}.$$

**Proof.** Using $M_R > 0$, we simplify $M_R (M_R^{-2})^2 = M_R^1 M_R^{-4} = M_R^{-3} = (N^{e_R})^{-3} = N^{-3 e_R}$. Squaring the nonnegative right-hand side gives $\frac{C_L B^2}{4} N^{-3 e_R}$, matching the radicand identically. Taking square roots finishes the proof. $\square$

---

# Group III — Algorithmic & Supplementary Design Bounds

---

## III.1 `LyapunovSchmidt` (5)

**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Paper Connection:** Section 5.1 (*Double-Root Fold Snapping and Analytical Box*).  
**Overview:** This module formalizes the 1D Lyapunov-Schmidt reduced fold polynomial $q(\beta) = c_0 + \sigma\beta + \frac{1}{2}\kappa\beta^2$ along the collapsing singular direction $\mathbf{v}_2$: negative discriminant $\Delta = \sigma^2 - 2\kappa c_0 < 0$ certifies zero real roots (dark side), positive discriminant produces two symmetric twin roots around the fold vertex $-\sigma/\kappa$, zero discriminant characterizes $-\sigma/\kappa$ as the unique double root with $q'(-\sigma/\kappa) = 0$, and AM-GM yields the optimal FP32 central finite-difference step $\varepsilon^* = (B\varepsilon_{\text{mach}}/A)^{1/4}$ motivating $\varepsilon_{\text{LS}}$.

---

### 84. `DRiPPI.ls_quadratic_dark_certification`
**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Intuition:** When the 1D Lyapunov-Schmidt discriminant $\Delta = \sigma^2 - 2\kappa c_0$ is strictly negative, the reduced fold parabola has zero real roots anywhere on $\mathbb{R}$.

**Statement.** Define $\operatorname{lsQuad}(c_0, \sigma, \kappa, \beta) := c_0 + \sigma\beta + \frac{1}{2}\kappa\beta^2$ and $\operatorname{lsDisc}(c_0, \sigma, \kappa) := \sigma^2 - 2\kappa c_0$. If $\operatorname{lsDisc}(c_0, \sigma, \kappa) < 0$, then for every $\beta \in \mathbb{R}$,
$$\operatorname{lsQuad}(c_0, \sigma, \kappa, \beta) \ne 0.$$

**Proof.** Suppose for contradiction that $c_0 + \sigma\beta + \frac{1}{2}\kappa\beta^2 = 0$. Multiplying by $2\kappa$ gives $2\kappa c_0 + 2\kappa\sigma\beta + \kappa^2\beta^2 = 0$, so completing the square yields
$$(\kappa\beta + \sigma)^2 = \sigma^2 - 2\kappa c_0 = \operatorname{lsDisc}(c_0, \sigma, \kappa) < 0,$$
contradicting $(\kappa\beta + \sigma)^2 \ge 0$. $\square$

---

### 85. `DRiPPI.ls_quadratic_twin_roots`
**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Intuition:** On the lit side ($\Delta > 0$, $\kappa \ne 0$), the reduced fold parabola splits into two distinct exact real roots $\beta_\pm = (-\sigma \pm \sqrt{\Delta})/\kappa$ centered symmetrically about the fold vertex $-\sigma/\kappa$.

**Statement.** Let $\kappa \ne 0$ and $\Delta := \operatorname{lsDisc}(c_0, \sigma, \kappa) > 0$. Setting $\beta_+ := (-\sigma + \sqrt{\Delta})/\kappa$ and $\beta_- := (-\sigma - \sqrt{\Delta})/\kappa$, we have:
1. $\operatorname{lsQuad}(c_0, \sigma, \kappa, \beta_+) = 0$ and $\operatorname{lsQuad}(c_0, \sigma, \kappa, \beta_-) = 0$;
2. $\beta_+ \ne \beta_-$;
3. $(\beta_+ + \beta_-) / 2 = -\sigma / \kappa$;
4. $\beta_+ - \beta_- = 2\sqrt{\Delta} / \kappa$.

**Proof.** Since $\Delta > 0$, $(\sqrt{\Delta})^2 = \sigma^2 - 2\kappa c_0$ and $\sqrt{\Delta} > 0$. Substituting $\beta_\pm$ into $c_0 + \sigma\beta + \frac{1}{2}\kappa\beta^2$ and clearing $\kappa \ne 0$ gives
$$c_0 + \frac{-\sigma^2 \pm \sigma\sqrt{\Delta}}{\kappa} + \frac{\sigma^2 \mp 2\sigma\sqrt{\Delta} + (\sigma^2 - 2\kappa c_0)}{2\kappa} = 0.$$
Direct algebra gives $(\beta_+ + \beta_-)/2 = -\sigma/\kappa$ and $\beta_+ - \beta_- = 2\sqrt{\Delta}/\kappa$. Since $\sqrt{\Delta} > 0$ and $\kappa \ne 0$, $\beta_+ - \beta_- \ne 0$, so $\beta_+ \ne \beta_-$. $\square$

---

### 86. `DRiPPI.ls_fold_vertex_double_root`
**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Intuition:** Directly on the fold ($\Delta = 0$, $\kappa \ne 0$), $\beta_f = -\sigma/\kappa$ is the unique real root of the reduced quadratic and satisfies $q'(\beta_f) = 0$.

**Statement.** Let $\kappa \ne 0$ and $\operatorname{lsDisc}(c_0, \sigma, \kappa) = 0$. Then:
1. For all $\beta \in \mathbb{R}$, $\operatorname{lsQuad}(c_0, \sigma, \kappa, \beta) = 0 \iff \beta = -\sigma/\kappa$;
2. $\operatorname{lsQuad}(c_0, \sigma, \kappa)$ has derivative $0$ at $-\sigma/\kappa$ (`HasDerivAt`).

**Proof.**
1. If $q(\beta) = 0$, multiplying by $2\kappa$ and using $\sigma^2 - 2\kappa c_0 = 0$ yields $(\kappa\beta + \sigma)^2 = 0$, hence $\kappa\beta + \sigma = 0$, i.e., $\beta = -\sigma/\kappa$. Conversely, substituting $\beta = -\sigma/\kappa$ into $c_0 + \sigma\beta + \frac{1}{2}\kappa\beta^2$ gives $c_0 - \sigma^2/(2\kappa) = (2\kappa c_0 - \sigma^2)/(2\kappa) = 0$.
2. Differentiating $x \mapsto c_0 + \sigma x + \frac{1}{2}\kappa x^2$ at $x = -\sigma/\kappa$ gives $0 + \sigma + \frac{1}{2}\kappa \cdot 2(-\sigma/\kappa) = \sigma - \sigma = 0$. $\square$

---

### 87. `DRiPPI.fp32_optimal_step_amgm_bound`
**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Intuition:** Balancing $O(\varepsilon^2)$ central finite-difference truncation error against $O(\varepsilon_{\text{mach}} / \varepsilon^2)$ floating-point cancellation error via AM-GM yields a universal lower bound $2\sqrt{A B \varepsilon_{\text{mach}}}$.

**Statement.** *(Conditional finite-difference error model)* For all $A, B, \varepsilon_{\text{mach}}, \varepsilon > 0$,
$$2\sqrt{A B \varepsilon_{\text{mach}}} \le A\varepsilon^2 + \frac{B\varepsilon_{\text{mach}}}{\varepsilon^2}.$$

**Proof.** Expanding the nonnegative square $\left(\sqrt{A\varepsilon^2} - \sqrt{B\varepsilon_{\text{mach}}/\varepsilon^2}\right)^2 \ge 0$ yields
$$A\varepsilon^2 + \frac{B\varepsilon_{\text{mach}}}{\varepsilon^2} - 2\sqrt{A\varepsilon^2 \cdot \frac{B\varepsilon_{\text{mach}}}{\varepsilon^2}} = A\varepsilon^2 + \frac{B\varepsilon_{\text{mach}}}{\varepsilon^2} - 2\sqrt{A B \varepsilon_{\text{mach}}} \ge 0. \qquad \square$$

---

### 88. `DRiPPI.fp32_optimal_step_attained`
**Source:** [LyapunovSchmidt.lean](DRiPPIProofs/LyapunovSchmidt.lean)  
**Intuition:** The exact step size $\varepsilon^* = (B\varepsilon_{\text{mach}} / A)^{1/4}$ attains the AM-GM error floor identically.

**Statement.** *(Conditional finite-difference error model)* For all $A, B, \varepsilon_{\text{mach}} > 0$, setting $\varepsilon^* := (B\varepsilon_{\text{mach}} / A)^{1/4}$,
$$A(\varepsilon^*)^2 + \frac{B\varepsilon_{\text{mach}}}{(\varepsilon^*)^2} = 2\sqrt{A B \varepsilon_{\text{mach}}}.$$

**Proof.** Since $B\varepsilon_{\text{mach}}/A > 0$, we have $(\varepsilon^*)^2 = \sqrt{B\varepsilon_{\text{mach}}/A}$. Then
$$A(\varepsilon^*)^2 = \sqrt{A^2}\sqrt{\frac{B\varepsilon_{\text{mach}}}{A}} = \sqrt{A B \varepsilon_{\text{mach}}}, \qquad \frac{B\varepsilon_{\text{mach}}}{(\varepsilon^*)^2} = \frac{B\varepsilon_{\text{mach}}}{\sqrt{B\varepsilon_{\text{mach}}/A}} = \sqrt{A B \varepsilon_{\text{mach}}}.$$
Summing the two equal terms gives $2\sqrt{A B \varepsilon_{\text{mach}}}$. $\square$

---

## III.2 `DRiPPIFast` (4)

**Source:** [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean)  
**Paper Connection:** Section 5.2 (*Tier 3: `DRiPPI-Fast`*).  
**Overview:** This module formalizes the algebraic warm-start Newton contraction recurrences and tile-sizing bound underlying `DRiPPI-Fast`. Conditional on the local $C^2$ quadratic remainder hypothesis $r_{k+1} \le \frac{1}{2}\kappa(r_k / \sigma_2)^2$, a first-order Taylor predictor across tile span $\Delta$ leaves residual $r_0 \le \frac{1}{2}\mathcal{F}^2\Delta$, collapsing to $\frac{1}{8}\mathcal{F}^6\Delta$ after one Newton step and $\frac{1}{128}\mathcal{F}^{14}\Delta$ after two steps; meanwhile, AM-GM yields the optimal tile width balancing amortized discovery against curvature fallback cost.

---

### 89. `DRiPPI.taylor_predictor_folding_number_bound`
**Source:** [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean)  
**Intuition:** Rewriting the second-order Taylor remainder $\frac{1}{2}\kappa(\Delta/\sigma_2)^2$ in terms of the tile-scale Caustic Folding Number $\mathcal{F} = \sqrt{\kappa\Delta}/\sigma_2$ yields $r_0 \le \frac{1}{2}\mathcal{F}^2\Delta$.

**Statement.** *(Conditional local $C^2$ residual bound)* Let $\kappa \ge 0$, $\Delta > 0$, $\sigma_2 > 0$, and $r_0 \le \frac{1}{2}\kappa(\Delta/\sigma_2)^2$. Setting $\mathcal{F} := \sqrt{\kappa\Delta}/\sigma_2$,
$$r_0 \le \frac{1}{2}\mathcal{F}^2\Delta.$$

**Proof.** Because $\kappa\Delta \ge 0$, $\mathcal{F}^2 = \kappa\Delta / \sigma_2^2$, whence $\frac{1}{2}\mathcal{F}^2\Delta = \frac{1}{2}\kappa(\Delta/\sigma_2)^2 \ge r_0$. $\square$

---

### 90. `DRiPPI.quadratic_newton_one_step_accuracy`
**Source:** [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean)  
**Intuition:** One quadratic Newton step starting from the Taylor predictor contracts the spatial residual from $\frac{1}{2}\mathcal{F}^2\Delta$ to $\frac{1}{8}\mathcal{F}^6\Delta$.

**Statement.** *(Conditional local $C^2$ Newton recurrence)* Let $\kappa \ge 0$, $\Delta > 0$, $\sigma_2 > 0$, and $\mathcal{F} := \sqrt{\kappa\Delta}/\sigma_2$. If $0 \le r_0 \le \frac{1}{2}\mathcal{F}^2\Delta$ and $r_1 \le \frac{1}{2}\kappa(r_0/\sigma_2)^2$, then
$$r_1 \le \frac{1}{8}\mathcal{F}^6\Delta.$$

**Proof.** Squaring $0 \le r_0 \le \frac{1}{2}\mathcal{F}^2\Delta$ gives $r_0^2 \le \frac{1}{4}\mathcal{F}^4\Delta^2$. Multiplying by the nonnegative factor $\frac{\kappa}{2\sigma_2^2}$ and using $\mathcal{F}^2 = \kappa\Delta/\sigma_2^2$ gives
$$r_1 \le \frac{\kappa}{2\sigma_2^2}\cdot\frac{1}{4}\mathcal{F}^4\Delta^2 = \frac{1}{8}\left(\frac{\kappa\Delta}{\sigma_2^2}\right)\mathcal{F}^4\Delta = \frac{1}{8}\mathcal{F}^6\Delta. \qquad \square$$

---

### 91. `DRiPPI.quadratic_newton_two_step_accuracy`
**Source:** [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean)  
**Intuition:** A second quadratic Newton step contracts the spatial residual to $\frac{1}{128}\mathcal{F}^{14}\Delta$, explaining why smooth tiles ($\mathcal{F}_{\text{tile}} \ll 1$) converge to FP32 tolerance in 1–2 iterations.

**Statement.** *(Conditional local $C^2$ Newton recurrence)* Let $\kappa \ge 0$, $\Delta > 0$, $\sigma_2 > 0$, and $\mathcal{F} := \sqrt{\kappa\Delta}/\sigma_2$. If $0 \le r_1 \le \frac{1}{8}\mathcal{F}^6\Delta$ and $r_2 \le \frac{1}{2}\kappa(r_1/\sigma_2)^2$, then
$$r_2 \le \frac{1}{128}\mathcal{F}^{14}\Delta.$$

**Proof.** Since $\mathcal{F}^6 = (\mathcal{F}^3)^2 \ge 0$, squaring $0 \le r_1 \le \frac{1}{8}\mathcal{F}^6\Delta$ yields $r_1^2 \le \frac{1}{64}\mathcal{F}^{12}\Delta^2$. Multiplying by $\frac{\kappa}{2\sigma_2^2} \ge 0$ and substituting $\mathcal{F}^2 = \kappa\Delta/\sigma_2^2$ yields
$$r_2 \le \frac{\kappa}{2\sigma_2^2}\cdot\frac{1}{64}\mathcal{F}^{12}\Delta^2 = \frac{1}{128}\left(\frac{\kappa\Delta}{\sigma_2^2}\right)\mathcal{F}^{12}\Delta = \frac{1}{128}\mathcal{F}^{14}\Delta. \qquad \square$$

---

### 92. `DRiPPI.optimal_tile_size_amgm`
**Source:** [DRiPPIFast.lean](DRiPPIProofs/DRiPPIFast.lean)  
**Intuition:** Balancing per-pixel amortized tile discovery cost $C_{\text{disc}}/T^2$ against quadratic curvature fallback cost $C_{\text{fail}} T^2$ via AM-GM yields a lower bound $2\sqrt{C_{\text{disc}} C_{\text{fail}}}$, attained at $T^* = (C_{\text{disc}}/C_{\text{fail}})^{1/4}$.

**Statement.** *(Conditional algebraic tile-cost model)* For all $C_{\text{disc}}, C_{\text{fail}}, T > 0$,
$$2\sqrt{C_{\text{disc}} C_{\text{fail}}} \le \frac{C_{\text{disc}}}{T^2} + C_{\text{fail}} T^2.$$

**Proof.** Expanding the nonnegative square $\left(\sqrt{C_{\text{disc}}/T^2} - \sqrt{C_{\text{fail}} T^2}\right)^2 \ge 0$ gives
$$\frac{C_{\text{disc}}}{T^2} + C_{\text{fail}} T^2 - 2\sqrt{\frac{C_{\text{disc}}}{T^2}\cdot C_{\text{fail}} T^2} = \frac{C_{\text{disc}}}{T^2} + C_{\text{fail}} T^2 - 2\sqrt{C_{\text{disc}} C_{\text{fail}}} \ge 0. \qquad \square$$

---

## III.3 `DRiPPIInstant` (2)

**Source:** [DRiPPIInstant.lean](DRiPPIProofs/DRiPPIInstant.lean)  
**Paper Connection:** Section 5.2 (*Negative Ablation: `DRiPPI-Instant`*) and Section 7.5 (*Negative Ablation: `DRiPPI-Instant` vs. `DRiPPI-UltraFast`*).  
**Overview:** This module verifies via `HasDerivAt` and the Fundamental Theorem of Calculus (`intervalIntegral.integral_eq_sub_of_hasDerivAt`) that the closed-form rotated-pixel slab quadrature formula used in the zero-ray negative ablation `DRiPPI-Instant` is mathematically exact for a straight linearized $A_2$ cross-section $(A + B s)s^{-1/2}$ on $[s_{\text{lo}}, s_{\text{hi}}]$. That exactness confirms that the empirical failure of `DRiPPI-Instant` in Section 7.5 stems from real 3D geometry ($A_3$ cusps, crossing folds, and non-fold silhouettes) rather than an algebraic integration bug.

---

### 93. `DRiPPI.instant_fold_antiderivative_exact`
**Source:** [DRiPPIInstant.lean](DRiPPIProofs/DRiPPIInstant.lean)  
**Intuition:** The closed-form antiderivative $F(s) = 2 A s^{1/2} + \frac{2}{3} B s^{3/2}$ differentiates identically to $(A + B s) s^{-1/2}$ for every $s > 0$.

**Statement.** Define $\operatorname{instantFoldAntideriv}(A, B, s) := 2 A s^{1/2} + \frac{2}{3} B s^{3/2}$. For all $A, B \in \mathbb{R}$ and $s > 0$,
$$\frac{\mathrm{d}}{\mathrm{d}s}\bigl(\operatorname{instantFoldAntideriv}(A, B, s)\bigr) = (A + B s) s^{-1/2}$$
in the sense of `HasDerivAt`.

**Proof.** Since $s > 0$ ($s \ne 0$), differentiating $x^{1/2}$ and $x^{3/2}$ via `Real.hasDerivAt_rpow_const` and forming the linear combination with coefficients $2A$ and $\frac{2}{3}B$ gives
$$2A\left(\frac{1}{2} s^{-1/2}\right) + \frac{2}{3}B\left(\frac{3}{2} s^{1/2}\right) = A s^{-1/2} + B s^{1/2} = (A + B s) s^{-1/2},$$
using $s^{1/2} = s^{1 + (-1/2)} = s \cdot s^{-1/2}$. $\square$

---

### 94. `DRiPPI.instant_slab_intervalIntegral_exact`
**Source:** [DRiPPIInstant.lean](DRiPPIProofs/DRiPPIInstant.lean)  
**Intuition:** By the Fundamental Theorem of Calculus, integrating $(A + B s) s^{-1/2}$ over any rotated-pixel slab $[s_{\text{lo}}, s_{\text{hi}}] \subset (0, \infty)$ equals $F(s_{\text{hi}}) - F(s_{\text{lo}})$ identically.

**Statement.** For all $A, B \in \mathbb{R}$ and $0 < s_{\text{lo}} \le s_{\text{hi}}$,
$$\int_{s_{\text{lo}}}^{s_{\text{hi}}} (A + B s) s^{-1/2}\,\mathrm{d}s = \operatorname{instantFoldAntideriv}(A, B, s_{\text{hi}}) - \operatorname{instantFoldAntideriv}(A, B, s_{\text{lo}}).$$

**Proof.** For every $s \in [s_{\text{lo}}, s_{\text{hi}}]$, $s \ge s_{\text{lo}} > 0$, so `DRiPPI.instant_fold_antiderivative_exact` supplies `HasDerivAt` at every point of $[s_{\text{lo}}, s_{\text{hi}}]$. Moreover, $s \mapsto (A + B s) s^{-1/2}$ is continuous on $[s_{\text{lo}}, s_{\text{hi}}]$ and hence `IntervalIntegrable`. Applying the Fundamental Theorem of Calculus (`intervalIntegral.integral_eq_sub_of_hasDerivAt`) yields the exact closed-form difference. $\square$

---

## III.4 `BeyondDRiPPI` (8)

**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Paper Connection:** Section 4.2, **Theorem 3 Part 2** (*Veach Balance-Heuristic optimality*, $\beta = 1$), plus supplementary analysis of power-2 ($\beta = 2$) MIS, control variates, and stratified ANOVA variance reduction.  
**Overview:** This module proves Veach's Balance-Heuristic optimality theorem (`veach_balance_heuristic_optimal`) showing why DRiPPI adopts $\beta = 1$ Balance MIS rather than $\beta = 2$ Power MIS or domain partitioning; it also formalizes cleared-denominator $\beta = 2$ MIS unbiasedness and its AM-GM pointwise caps, unbiasedness and $(1 - \rho^2)$ variance reduction for control-variate DRiPPI, and the discrete stratified ANOVA law-of-total-variance identity proving stratified sampling never exceeds i.i.d. variance.

---

### 95. `DRiPPI.sds_power2_mis_pointwise_cancel`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Cleared-denominator Power-Heuristic ($\beta = 2$) MIS also cancels the denominator identically to preserve unbiasedness and remove $1/J_\Phi$ division.

**Statement.** Let $N_1, N_2, \Phi_L, J_e, J_\Phi, p_1 \in \mathbb{R}$ satisfy $J_e \ne 0$ and $D_2 := (N_1 p_1 J_e)^2 + (N_2 J_\Phi)^2 \ne 0$. Then
$$N_1 \frac{N_1 p_1 J_e \Phi_L}{D_2}\, p_1 + N_2 \frac{N_2 J_\Phi \Phi_L}{D_2}\, \frac{J_\Phi}{J_e} = \frac{\Phi_L}{J_e}.$$

**Proof.** Combining over the common denominator $J_e D_2$ gives
$$\frac{\Phi_L}{J_e D_2}\Bigl((N_1 p_1 J_e)^2 + (N_2 J_\Phi)^2\Bigr) = \frac{\Phi_L}{J_e D_2}\cdot D_2 = \frac{\Phi_L}{J_e}. \qquad \square$$

---

### 96. `DRiPPI.sds_power2_backward_amgm_bound`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Under $\beta = 2$ Power MIS, AM-GM caps the backward sample contribution at half the Balance MIS ceiling, $\Phi_L / (2 N_1 p_1 J_e)$, for every $J_\Phi \ge 0$.

**Statement.** For all $N_1 > 0$, $N_2 \ge 0$, $\Phi_L \ge 0$, $J_e > 0$, $J_\Phi \ge 0$, and $p_1 > 0$,
$$\frac{N_2 J_\Phi \Phi_L}{(N_1 p_1 J_e)^2 + (N_2 J_\Phi)^2} \le \frac{\Phi_L}{2 N_1 p_1 J_e}.$$

**Proof.** Set $a := N_1 p_1 J_e > 0$ and $b := N_2 J_\Phi \ge 0$, so $a^2 + b^2 > 0$. From $(a - b)^2 \ge 0$, we have $2ab \le a^2 + b^2$. Multiplying by $\Phi_L \ge 0$ gives $b\Phi_L(2a) \le \Phi_L(a^2 + b^2)$, and dividing by $2a(a^2 + b^2) > 0$ yields $b\Phi_L / (a^2 + b^2) \le \Phi_L / (2a)$. $\square$

---

### 97. `DRiPPI.sds_power2_forward_amgm_bound`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Symmetrically, under $\beta = 2$ Power MIS, AM-GM caps any forward contribution in a low-$p_1$ region by $\Phi_L / (2 N_2 J_\Phi)$.

**Statement.** For all $N_1 \ge 0$, $N_2 > 0$, $\Phi_L \ge 0$, $J_e \ge 0$, $J_\Phi > 0$, and $p_1 \ge 0$,
$$\frac{N_1 p_1 J_e \Phi_L}{(N_1 p_1 J_e)^2 + (N_2 J_\Phi)^2} \le \frac{\Phi_L}{2 N_2 J_\Phi}.$$

**Proof.** Set $a := N_1 p_1 J_e \ge 0$ and $b := N_2 J_\Phi > 0$, so $a^2 + b^2 > 0$. Using $2ab \le a^2 + b^2$ and $\Phi_L \ge 0$ gives $a\Phi_L(2b) \le \Phi_L(a^2 + b^2)$; dividing by $2b(a^2 + b^2) > 0$ yields $a\Phi_L / (a^2 + b^2) \le \Phi_L / (2b)$. $\square$

---

### 98. `DRiPPI.cv_drippi_unbiased`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Adding and subtracting any analytically integrable control variate $\beta Y$ preserves exact expectation $\mathbb{E}[X]$ for every scalar weight $\beta \in \mathbb{R}$.

**Statement.** Let $(\Omega, \mu)$ be a probability space, $\beta \in \mathbb{R}$, and $X, Y : \Omega \to \mathbb{R}$ be $\mu$-integrable. Then
$$\int_\Omega \left(\beta \int_\Omega Y(\omega')\,\mathrm{d}\mu(\omega') + \bigl(X(\omega) - \beta Y(\omega)\bigr)\right) \mathrm{d}\mu(\omega) = \int_\Omega X(\omega)\,\mathrm{d}\mu(\omega).$$

**Proof.** By linearity of the Bochner integral (`integral_add`, `integral_sub`, `integral_const_mul`) and $\mu(\Omega) = 1$ (`probReal_univ`), the left-hand side expands to
$$\beta \mathbb{E}[Y] \cdot 1 + \mathbb{E}[X] - \beta \mathbb{E}[Y] = \mathbb{E}[X]. \qquad \square$$

---

### 99. `DRiPPI.cv_drippi_variance_reduction`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Substituting the optimal control-variate coefficient $\beta^* = c_{XY} / v_Y$ reduces variance quadratically by $c_{XY}^2 / v_Y = \rho^2 v_X$.

**Statement.** *(Conditional algebraic variance formula)* For all $v_X, v_Y, c_{XY} \in \mathbb{R}$ with $v_Y > 0$, setting $\beta^* := c_{XY} / v_Y$,
$$v_X - 2\beta^* c_{XY} + (\beta^*)^2 v_Y = v_X - \frac{c_{XY}^2}{v_Y}.$$

**Proof.** Substituting $\beta^* = c_{XY} / v_Y$ gives $v_X - 2\frac{c_{XY}^2}{v_Y} + \frac{c_{XY}^2}{v_Y} = v_X - \frac{c_{XY}^2}{v_Y}$. $\square$

---

### 100. `DRiPPI.stratified_anova_variance_identity`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** By the discrete law of total variance, i.i.d. variance splits identically into within-stratum variance plus between-stratum mean variance.

**Statement.** Let $K \in \mathbb{N}$ and $p, \mu_k, \sigma_k^2 : \operatorname{Fin} K \to \mathbb{R}$ satisfy $\sum_{k=1}^K p_k = 1$. Setting $\mu := \sum_{k=1}^K p_k \mu_k$,
$$\left(\sum_{k=1}^K p_k(\sigma_k^2 + \mu_k^2)\right) - \mu^2 = \left(\sum_{k=1}^K p_k \sigma_k^2\right) + \sum_{k=1}^K p_k (\mu_k - \mu)^2.$$

**Proof.** Expanding the between-stratum sum using $\sum_k p_k \mu_k = \mu$ and $\sum_k p_k = 1$ gives
$$\sum_{k=1}^K p_k (\mu_k - \mu)^2 = \sum_{k=1}^K p_k \mu_k^2 - 2\mu\sum_{k=1}^K p_k \mu_k + \mu^2\sum_{k=1}^K p_k = \left(\sum_{k=1}^K p_k \mu_k^2\right) - \mu^2.$$
Adding $\sum_k p_k \sigma_k^2$ to both sides yields the identity. $\square$

---

### 101. `DRiPPI.stratified_le_iid`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Dropping the nonnegative between-stratum variance proves stratified sampling never has greater variance than i.i.d. sampling.

**Statement.** Let $K \in \mathbb{N}$ and $p, \mu_k, \sigma_k^2 : \operatorname{Fin} K \to \mathbb{R}$ satisfy $p_k \ge 0$ for all $k$ and $\sum_{k=1}^K p_k = 1$. With $\mu := \sum_{k=1}^K p_k \mu_k$,
$$\sum_{k=1}^K p_k \sigma_k^2 \le \left(\sum_{k=1}^K p_k(\sigma_k^2 + \mu_k^2)\right) - \mu^2.$$

**Proof.** Rewrite the right-hand side via `DRiPPI.stratified_anova_variance_identity`. Since $p_k \ge 0$ and $(\mu_k - \mu)^2 \ge 0$ for every $k$, the between-stratum sum $\sum_k p_k (\mu_k - \mu)^2 \ge 0$, yielding the inequality. $\square$

---

### 102. `DRiPPI.veach_balance_heuristic_optimal`
**Source:** [BeyondDRiPPI.lean](DRiPPIProofs/BeyondDRiPPI.lean)  
**Intuition:** Among all two-strategy MIS partitions $w_1 + w_2 = 1$, Balance MIS ($\beta = 1$) uniquely minimizes the pointwise second-moment factor $w_1^2/a + w_2^2/b$ (Theorem 3 Part 2 of the paper).

**Statement.** For all $a > 0$, $b > 0$, and $w_1, w_2 \in \mathbb{R}$ with $w_1 + w_2 = 1$,
$$\frac{1}{a + b} \le \frac{w_1^2}{a} + \frac{w_2^2}{b}.$$

**Proof.** Using $w_1 + w_2 = 1$, expand the difference over the positive denominator $ab(a + b)$:
$$\left(\frac{w_1^2}{a} + \frac{w_2^2}{b}\right) - \frac{1}{a + b} = \frac{b(a+b)w_1^2 + a(a+b)w_2^2 - ab(w_1 + w_2)^2}{ab(a+b)} = \frac{(b w_1 - a w_2)^2}{ab(a+b)} \ge 0.$$
Equality holds if and only if $b w_1 = a w_2$, i.e., $w_1 = \frac{a}{a + b}$ and $w_2 = \frac{b}{a + b}$ (Veach's Balance Heuristic). $\square$

---

## III.5 `OptimalConfiguration` (6)

**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Paper Connection:** Supplementary design bounds (Appendix C, Table 5) informing grid shape, sublinear $N_2^*$ scaling, box tightness $\rho$, and multi-fold budget splits.  
**Overview:** This module establishes six algebraic optimization theorems built around a calculus-free convexity tangent inequality for $t \mapsto t^{-p}$ proved directly from weighted AM-GM. Conditional on the respective stratum-variance models, these theorems determine the optimal 2D grid aspect ratio ($m_1^* : m_2^* = L_y : L_x$, square when isotropic), global optimality of marginal-variance matching for arbitrary power-law rates, sublinear defensive backward scaling $N_2^* \propto (N_1^*)^{5/6}$ under $p = 3/2$ vs. $q = 2$, superlinear $\rho^{3/2}$ variance sensitivity to box inflation $\rho$, and the optimal $n_k^* \propto A_k^{2/5}$ budget split across $K$ overlapping crossing folds.

---

### 103. `DRiPPI.rpow_neg_tangent_ineq`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** Every negative real power $t \mapsto t^{-p}$ ($p > 0$) lies globally above its first-order tangent line at any $t_0 > 0$, proved directly from weighted AM-GM without calculus.

**Statement.** For all $p > 0$, $t > 0$, and $t_0 > 0$,
$$t_0^{-p} - p\, t_0^{-p - 1}(t - t_0) \le t^{-p}.$$

**Proof.** Set weights $w_1 := \frac{1}{p + 1} > 0$, $w_2 := \frac{p}{p + 1} > 0$ ($w_1 + w_2 = 1$), and values $a := (t_0/t)^p > 0$, $b := t/t_0 > 0$. Notice
$$a^{w_1} b^{w_2} = \left(\frac{t_0}{t}\right)^{\frac{p}{p+1}} \left(\frac{t}{t_0}\right)^{\frac{p}{p+1}} = 1.$$
By 2-term weighted AM-GM (`Real.geom_mean_le_arith_mean2_weighted`),
$$1 \le \frac{1}{p + 1}\left(\frac{t_0}{t}\right)^p + \frac{p}{p + 1}\frac{t}{t_0}.$$
Multiplying both sides by $(p + 1) t_0^{-p} > 0$ gives
$$t_0^{-p} + p\, t_0^{-p - 1} t_0 \le t^{-p} + p\, t_0^{-p - 1} t,$$
which rearranges directly to $t_0^{-p} - p\, t_0^{-p - 1}(t - t_0) \le t^{-p}$. $\square$

---

### 104. `DRiPPI.optimal_grid_aspect_ratio_amgm`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** For a 2D stratified grid $m_1 \times m_2 = N_1$ crossing a boundary with axis projections $(L_x, L_y)$, AM-GM proves boundary variance is minimized when $L_x m_1 = L_y m_2$ (a square grid when $L_x = L_y$).

**Statement.** *(Conditional algebraic stratum-variance model)* For all $L_x, L_y, m_1, m_2, N_1 > 0$ with $m_1 m_2 = N_1$,
$$2\sqrt{L_x L_y}\, N_1^{-3/2} \le \frac{L_x m_1 + L_y m_2}{N_1^2}.$$

**Proof.** Expanding $\bigl(\sqrt{L_x m_1} - \sqrt{L_y m_2}\bigr)^2 \ge 0$ and substituting $m_1 m_2 = N_1$ gives $2\sqrt{L_x L_y N_1} \le L_x m_1 + L_y m_2$. Dividing both sides by $N_1^2 > 0$ and noting $\sqrt{N_1} / N_1^2 = N_1^{1/2 - 2} = N_1^{-3/2}$ yields the bound. $\square$

---

### 105. `DRiPPI.optimal_power_law_allocation`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** Balancing the marginal variance derivatives of two power-law strategies ($p A (N_1^*)^{-p-1} = q B (N_2^*)^{-q-1}$) certifies a global minimum over every positive budget split $N_1 + N_2 = N$.

**Statement.** *(Conditional algebraic allocation model)* Let $A, B, p, q, N_1^*, N_2^*, N_1, N_2 > 0$ and $N \in \mathbb{R}$ satisfy $N_1^* + N_2^* = N$, $N_1 + N_2 = N$, and
$$p A (N_1^*)^{-p - 1} = q B (N_2^*)^{-q - 1}.$$
Then
$$A (N_1^*)^{-p} + B (N_2^*)^{-q} \le A N_1^{-p} + B N_2^{-q}.$$

**Proof.** Apply `DRiPPI.rpow_neg_tangent_ineq` to both $t \mapsto t^{-p}$ at $N_1^*$ and $t \mapsto t^{-q}$ at $N_2^*$, scale by $A > 0$ and $B > 0$, and add:
$$A(N_1^*)^{-p} + B(N_2^*)^{-q} - \Bigl[p A (N_1^*)^{-p-1}(N_1 - N_1^*) + q B (N_2^*)^{-q-1}(N_2 - N_2^*)\Bigr] \le A N_1^{-p} + B N_2^{-q}.$$
Since $N_2 - N_2^* = -(N_1 - N_1^*)$ and $p A (N_1^*)^{-p-1} = q B (N_2^*)^{-q-1}$, the bracketed linear term vanishes identically. $\square$

---

### 106. `DRiPPI.optimal_drippi_sublinear_backward_ratio`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** Specializing marginal-variance balance to DRiPPI's $O(N_1^{-3/2})$ unfolded fold variance and $O(N_2^{-2})$ smooth exterior backward variance yields strictly sublinear optimal backward count $N_2^* \propto (N_1^*)^{5/6}$.

**Statement.** *(Conditional algebraic allocation model)* For all $A, B, N_1^* > 0$, setting $N_2^* := \left(\frac{4B}{3A}\right)^{1/3} (N_1^*)^{5/6}$,
$$\frac{3}{2} A (N_1^*)^{-3/2 - 1} = 2 B (N_2^*)^{-2 - 1}.$$

**Proof.** Cubing the inverse of $N_2^*$ gives
$$(N_2^*)^{-3} = \left(\frac{4B}{3A}\right)^{-1} (N_1^*)^{-5/2} = \frac{3A}{4B}(N_1^*)^{-5/2}.$$
Multiplying by $2B$ yields $2B(N_2^*)^{-3} = \frac{3}{2} A (N_1^*)^{-5/2} = \frac{3}{2} A (N_1^*)^{-3/2 - 1}$. Combined with Theorem 105, $(N_1^*, N_2^*)$ is globally optimal. $\square$

---

### 107. `DRiPPI.tight_box_variance_scales_as_rho_3_2`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** Under 2D stratification, inflating the pre-image box area by $\rho = A_{\text{box}} / A_{\text{true}}$ multiplies boundary variance superlinearly by $\rho^{3/2}$ (RMSE by $\rho^{3/4}$), quantifying why tight sheared enclosures matter.

**Statement.** *(Conditional algebraic stratum-variance model)* Let $\rho > 0$, $A_{\text{true}} > 0$, $m > 0$, and $\ell, B \in \mathbb{R}$. Setting $N_1 := m^2$, $A_{\text{box}} := \rho A_{\text{true}}$, $h_{\text{cell}} := \sqrt{A_{\text{box}}}/m$, and $K_{\text{bnd}} := \ell / h_{\text{cell}}$,
$$K_{\text{bnd}} \left(\frac{A_{\text{box}}}{N_1}\right)^2 \frac{B^2}{4} = \frac{\rho^{3/2}\,\ell\, A_{\text{true}}^{3/2}\, B^2}{4 N_1^{3/2}}.$$

**Proof.** Substituting $K_{\text{bnd}} = \ell m / \sqrt{A_{\text{box}}}$ gives
$$K_{\text{bnd}} \left(\frac{A_{\text{box}}}{N_1}\right)^2 \frac{B^2}{4} = \frac{\ell (A_{\text{box}}^2 / \sqrt{A_{\text{box}}}) B^2}{4 (N_1^2 / m)}.$$
Using $A_{\text{box}}^2 / \sqrt{A_{\text{box}}} = A_{\text{box}}^{3/2} = \rho^{3/2} A_{\text{true}}^{3/2}$ and $N_1^2 / m = m^3 = N_1^{3/2}$ produces the exact identity. $\square$

---

### 108. `DRiPPI.optimal_multifold_2d_strat_allocation`
**Source:** [OptimalConfiguration.lean](DRiPPIProofs/OptimalConfiguration.lean)  
**Intuition:** Across $K$ overlapping crossing-fold boxes with 2D-stratified variance $\sum_k A_k n_k^{-3/2}$ and fixed budget $\sum_k n_k = N_1$, allocating $n_k^* \propto A_k^{2/5}$ achieves the global minimum.

**Statement.** *(Conditional algebraic allocation model)* Let $K \in \mathbb{N}$, $A, n : \operatorname{Fin} K \to \mathbb{R}$, and $N_1 > 0$ satisfy $A_k > 0$ and $n_k > 0$ for all $k$, $\sum_{k=1}^K n_k = N_1$, and $S := \sum_{j=1}^K A_j^{2/5} > 0$. Setting $n_k^* := N_1 A_k^{2/5} / S$,
$$\sum_{k=1}^K A_k (n_k^*)^{-3/2} \le \sum_{k=1}^K A_k n_k^{-3/2}.$$

**Proof.** Define the common Lagrange multiplier $\lambda := \frac{3}{2} (S / N_1)^{5/2}$. For each $k$, since $n_k^* > 0$, applying `DRiPPI.rpow_neg_tangent_ineq` with $p = 3/2$ and multiplying by $A_k > 0$ yields
$$A_k (n_k^*)^{-3/2} - A_k \cdot \frac{3}{2} (n_k^*)^{-5/2} (n_k - n_k^*) \le A_k n_k^{-3/2}.$$
Substituting $n_k^* = N_1 A_k^{2/5} / S$ shows that the marginal coefficient is independent of $k$:
$$\frac{3}{2} A_k (n_k^*)^{-5/2} = \frac{3}{2} A_k \cdot A_k^{-1} \left(\frac{S}{N_1}\right)^{5/2} = \lambda.$$
Summing over $k = 1, \dots, K$ and noting $\sum_k n_k^* = N_1 S / S = N_1 = \sum_k n_k$ cancels $\sum_k \lambda (n_k - n_k^*) = 0$, leaving $\sum_k A_k (n_k^*)^{-3/2} \le \sum_k A_k n_k^{-3/2}$. $\square$
