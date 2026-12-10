# DRiPPI Caustics: Finite-Variance Unbiased SDS Rendering via Parabolic Pre-Image Unfolding

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25039043.svg)](https://doi.org/10.5281/zenodo.25039043)

**Author:** Daniel Turchiano (`turchiad@gmail.com`)  
**DOI:** [`10.5281/zenodo.25039043`](https://doi.org/10.5281/zenodo.25039043)  
**Paper:** [PDF (`paper/drippi_caustics.pdf`)](paper/drippi_caustics.pdf) · [LaTeX (`paper/drippi_caustics.tex`)](paper/drippi_caustics.tex) · [BibTeX (`paper/references.bib`)](paper/references.bib)  
**Machine-Checked Proofs:** [16 Standalone Module Proof PDFs (`proofs/pdfs/`)](proofs/pdfs/README.md) · [Proof Companion (`proofs/PROOFS_COMPANION.md`)](proofs/PROOFS_COMPANION.md) · [Lean 4 Suite (`proofs/DRiPPIProofs/`)](proofs/DRiPPIProofs/)  
**Core GPU Kernel:** [`src/shaders/drippi_core.hlsli`](src/shaders/drippi_core.hlsli) (114 lines / 91 LOC, register-resident HLSL)

![DRiPPI Caustics Teaser](paper/figures/readme_teaser.png)

---

## Overview

**DRiPPI Caustics** (*Double-Root Informed Parabolic Pre-Image Caustics*) is a camera-driven, register-resident GPU integrator for **specular-diffuse-specular (SDS) caustics**—caustics viewed *through* curved refractive or reflective interfaces, where forward light tracing (`BDPT t=1`) hits a pinhole camera with probability zero, progressive photon mapping (SPPM/VCM) smooths sharp caustic cliffs at $\Omega(N^{-1/6})$, and unbiased backward manifold solvers (SMS, Specular Polynomials, Bernstein Bounds) retain strictly infinite $L^1 \setminus L^2$ variance along $A_2$ folds and $A_3$ cusps.

Instead of importance-sampling in pixel space—which we prove retains $+\infty$ variance under any approximate curved fold boundary (Theorem 1)—DRiPPI lifts fold-straddling pixels onto the smooth phase-space sheet inside a compact **15-float parabolic light-direction pre-image** $W_\omega$:

1. **Double-root fold snap:** A 1D Lyapunov–Schmidt Newton solve locates the coalescing double-root vertex $(\mathbf{u}_f, \boldsymbol{\omega}_f)$ where $J_\Phi = 0$, orienting a local orthonormal frame with area-preserving parabolic shear ($\det = 1$) and exact solid-angle Jacobian $\mathrm{d}\boldsymbol{\omega}/\mathrm{d}\mathbf{a} = \|\mathbf{r}\|^{-3}$ (Theorem 3).
2. **Cleared-$J_e$ Balance-Heuristic MIS:** Combining unfolded pre-image sampling with defensive backward root-finding cancels the fold singularity $J_\Phi = 0$ identically and eliminates the eye-side Jacobian $J_e$ from the MIS weights—with **zero screen-space splat buffers and zero atomics**.
3. **Minimax-rate theory & Lean 4 formalization:** **108 theorems and supporting lemmas** across **16 Lean 4 + Mathlib modules** (`0 sorry`, standard axioms only) formalize the pixel-space obstruction, conditional area-light variance split, finite-variance MIS, and non-adaptive ($\Omega(N^{-3/4})$) vs. adaptive ($\Omega(N^{-3/2})$) boundary-estimation floors, paired with 16 human-readable standalone proof PDFs.

---

## Four Operating Tiers (RTX 4090, $768\times 768$, Vulkan 1.3)

All GPU numbers below are taken directly from [`experiments/results/benchmark_summary.json`](experiments/results/benchmark_summary.json) (6-run counterbalanced ABBA/BAAB medians, `0` NaN/Inf, `0` SPPM hash overflows) and [`experiments/results/unbiased_ztest_32seeds.json`](experiments/results/unbiased_ztest_32seeds.json).

| Tier | Mode | Sunlit Pool (1-b. SDS) | Golden Ring ($A_2$+$A_3$ SDS) | Refr. Crystal (2-b. SDS) |
|---|---|---|---|---|
| **`DRiPPI-UltraFast`** | Real-time low-bias (auto-fallback on $C^0$) | **2.68 ms** · RMSE `0.1827` · 36.73 dB | **3.66 ms** · RMSE `0.0226` · 40.46 dB | **11.68 ms** · RMSE `0.2264` · 34.38 dB |
| **`DRiPPI-Fast`** | Real-time unbiased ($8\times 8$ tile amortization) | **5.81 ms** · RMSE `0.1855` · 36.33 dB | **7.30 ms** · RMSE `0.0227` · 40.25 dB | **35.78 ms** · RMSE `0.2229` · 34.30 dB |
| **`DRiPPI-General`** | Single-pass unbiased ($R=1$, $\Theta(N^{-3/4})$) | **14.75 ms** · RMSE **`0.1185`** · 38.39 dB | **20.42 ms** · RMSE `0.0150` · 44.80 dB | **119.78 ms** · RMSE `0.1367` · 36.33 dB |
| **`DRiPPI-Adaptive`** | Two-pass unbiased ($R=2$, $\Theta(N^{-9/8})$) | **15.63 ms** · RMSE `0.1315` · 38.39 dB | **20.79 ms** · RMSE **`0.0104`** · 45.01 dB | **120.89 ms** · RMSE **`0.1024`** · 36.52 dB |
| `SpecPoly*` (proxy) | Shared $8\times 8$ tile multi-start Newton ($P_b=1$) | 14.21 ms · RMSE `0.1684` · 38.58 dB | 28.80 ms · RMSE `0.0473` · 45.78 dB | 140.47 ms · RMSE `0.2601` · 35.72 dB |
| `SMS` | Specular Manifold Sampling (Zeltner et al. 2020) | 13.94 ms · RMSE `0.2222` · 38.78 dB | 31.27 ms · RMSE `0.1112` · 31.04 dB | 203.22 ms · RMSE `0.7056` · 28.88 dB |
| `SPPM (r_0^*)` | Oracle-tuned initial radius $r_0^*$ per scene | 12.47 ms · RMSE `0.1005` · 30.98 dB | 28.57 ms · RMSE `0.0092` · 34.02 dB | 182.67 ms · RMSE `0.0355` · 38.52 dB |

- **32-seed equal-time convergence ([Table 3](paper/tables.tex)):** On *Golden Ring*, all four DRiPPI tiers satisfy $|z| < 1$ and `DRiPPI-Adaptive` achieves `0.00214` 32-seed average RMSE (`15.0×` lower than `SpecPoly*`, `3.5×` lower than oracle-tuned `SPPM (r_0^*)`). On *Sunlit Pool*, `DRiPPI-General` reaches `0.03062` (`26.0×` lower than `SpecPoly*`, `2.8×` lower than `SPPM (r_0^*)`), whereas SPPM's gather-kernel blur plateaus at `2.7×–3.5×` higher pixelwise RMSE.
- **FP64 20-budget rate verification ([`experiments/results/fp64_rate_verification.json`](experiments/results/fp64_rate_verification.json)):** Empirical log-log slopes across 20 budget levels ($df = 18$, 512 trials/point) match theory tightly: 1D-LHS `-0.506 ± 0.010` ($R^2 = 0.9984$), `DRiPPI-General` ($R=1$) `-0.742 ± 0.011` ($R^2 = 0.9990$), and `DRiPPI-Adaptive` ($R=2$) `-1.080 ± 0.022` ($R^2 = 0.9982$).

### Honest Scope & Negative Results

- **Wide direct-view SD (`pool_sd`):** Forward Global Light Tracing (`14.08 ms`, RMSE `0.0925`) remains optimal when no eye-side specular interface blocks forward connections; `DRiPPI-Adaptive` (`16.44 ms`, RMSE `0.0980`, `39.37 dB`) trails LT by 6% while beating `SpecPoly*` (`3.0×`), `SMS` (`2.7×`), and `SPPM (r_0^*)` (`2.0×`).
- **Single-pass vs. converged SPPM & coarse $C^0$ meshes (`crystal_c0`):** On single-pass equal-time snapshots, oracle-tuned `SPPM (r_0^*)` achieves lower single-shot linear HDR RMSE (and excels on coarse 36-facet $C^0$ meshes at `0.0133` RMSE and `0.00%` flux error, whereas continuous Newton solvers lose `-2.14%` to `-3.78%` flux across $C^0$ creases). As samples accumulate across seeds, SPPM's spatial bias plateaus while DRiPPI converges cleanly and delivers `+4.3` to `+11.0 dB` higher sRGB PSNR on crisp caustics.
- **Negative 0-ray ablation (`DRiPPI-Instant`):** Replacing Pass-3 unfolded rays in `DRiPPI-UltraFast` with analytical fold-slab quadrature saves only `11.9%–25.9%` time on smooth scenes while degrading HDR RMSE `1.92×–8.22×` and collapsing flux `-23.24%` on $C^0$ geometry, confirming `DRiPPI-UltraFast` as the real-time Pareto knee.

---

## Reproducibility Guide

### 1. Verify the 108 Machine-Checked Lean 4 Theorems & Lemmas
```bash
cd proofs
lake build
```
Checks all 16 modules under [`proofs/DRiPPIProofs/`](proofs/DRiPPIProofs/) against Lean `v4.36.0` + Mathlib with `0` errors, `0` `sorry`, and standard axioms only. To read the mathematical proofs without installing Lean, open any of the 16 standalone module PDFs in [`proofs/pdfs/`](proofs/pdfs/README.md) (rebuildable via `python proofs/build_proof_pdfs.py`).

### 2. Run Stage-1 FP64 Mathematical & Minimax-Rate Oracle
```bash
python tests/oracle/drippi_oracle.py
python tests/oracle/ablate_adaptive_drippi.py
```

### 3. Build & Run Stage-2 Headless Vulkan 1.3 Renderer & Benchmarks
Requires Windows with MSVC (C++20), LunarG Vulkan SDK (`dxc`, Vulkan 1.3+ headers), and a `VK_KHR_ray_query`-capable GPU:
```powershell
.\build.ps1
python experiments/run_benchmarks.py
python tests/gpu_sanity/verify_gpu_unbiasedness.py
```

### 4. Regenerate Figures, Tables, and Compile the Paper
```bash
python paper/make_paper_assets.py
cd paper
tectonic -X compile drippi_caustics.tex
```
*(Running `paper/make_paper_assets.py` regenerates all vector diagrams and `paper/tables.tex` directly from the tracked JSON logs in `experiments/results/`, and automatically re-exports raw render crops when `.pfm` renders from Step 3 are present.)*

---

## Repository Layout

```text
DRiPPI-Final/
├── CITATION.cff                 # Machine-readable citation metadata
├── LICENSE / LICENSE-PAPER      # MIT (code) and CC BY 4.0 (paper, proofs, figures, data)
├── build.ps1                    # C++20 + DXC SPIR-V build script (Vulkan 1.3)
├── tools/vsenv.ps1              # MSVC x64 environment helper
├── paper/
│   ├── drippi_caustics.pdf      # Final 20-page compiled paper
│   ├── drippi_caustics.tex      # LaTeX source (acmart sigconf)
│   ├── tables.tex               # Programmatically generated booktabs tables
│   ├── references.bib           # Verified 48-entry BibTeX bibliography
│   ├── make_paper_assets.py     # True 1:1 print-scale vector diagram & table generator
│   └── figures/                 # Vector PDFs + raw PNG tiles + README teaser
├── proofs/
│   ├── DRiPPIProofs/            # 16 Lean 4 + Mathlib modules (108 declarations)
│   ├── pdfs/                    # 16 standalone human-readable module proof PDFs (56 pp.)
│   ├── PROOFS_COMPANION.md      # Full natural-language & mathematical proof companion
│   └── build_proof_pdfs.py      # Reproducible XeTeX/Tectonic PDF builder
├── src/                         # Standalone headless Vulkan 1.3 renderer & HLSL shaders
│   └── shaders/drippi_core.hlsli# 114-line (91 LOC) register-resident core kernel
├── tests/
│   ├── oracle/                  # Stage-1 FP64 derivative, Jacobian & minimax-rate suite
│   └── gpu_sanity/              # Independent-mask 32-seed GPU unbiasedness z-test
└── experiments/                 # Automated benchmark harness & logged RTX 4090 JSON results
```

---

## Author Contribution & AI Assistance Disclosure

The author is an independent researcher without institutional affiliation in computer graphics who initiated the project direction, posed the research questions, guided algorithmic design and verification checks, and assumes full scientific responsibility for auditing and releasing all artifacts. Formulation of the mathematical mechanisms, derivation and Lean 4 formalization of the theorems, implementation of the Vulkan/HLSL shaders and benchmark suite, independent verification audits, and manuscript drafting were carried out extensively using large-language-model coding and theorem-proving agents under the author's direction.

## License

- **Code (`src/`, `tests/`, `experiments/`, `build.ps1`, `proofs/DRiPPIProofs/`):** [MIT License](LICENSE)
- **Paper, proof PDFs, figures, and benchmark datasets:** [CC BY 4.0](LICENSE-PAPER)
