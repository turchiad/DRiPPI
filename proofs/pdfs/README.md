# DRiPPI Caustics — Standalone Module Proof PDFs

Individual, publication-grade supplementary proof PDFs — one standalone PDF per Lean 4 module — generated directly from [PROOFS_COMPANION.md](../PROOFS_COMPANION.md) in exact Appendix C (Table 5) order.

All **108 theorems and supporting lemmas** across all 16 modules are machine-checked in Lean 4 (`v4.36.0`) + Mathlib (`v4.36.0`) with zero `sorry` and zero custom axioms.

| # | PDF | Group | Lean 4 Source | Declarations | Pages |
| :---: | :--- | :---: | :--- | :---: | :---: |
| 01 | [01_PixelSpaceObstruction.pdf](01_PixelSpaceObstruction.pdf) | **I** | [`PixelSpaceObstruction.lean`](../DRiPPIProofs/PixelSpaceObstruction.lean) | 9 | 4 |
| 02 | [02_AreaLightAndGlossy.pdf](02_AreaLightAndGlossy.pdf) | **I** | [`AreaLightAndGlossy.lean`](../DRiPPIProofs/AreaLightAndGlossy.lean) | 5 | 3 |
| 03 | [03_SDSTransportAndHierarchy.pdf](03_SDSTransportAndHierarchy.pdf) | **I** | [`SDSTransportAndHierarchy.lean`](../DRiPPIProofs/SDSTransportAndHierarchy.lean) | 7 | 3 |
| 04 | [04_FiniteVariance.pdf](04_FiniteVariance.pdf) | **I** | [`FiniteVariance.lean`](../DRiPPIProofs/FiniteVariance.lean) | 5 | 3 |
| 05 | [05_ParabolicJacobian.pdf](05_ParabolicJacobian.pdf) | **II** | [`ParabolicJacobian.lean`](../DRiPPIProofs/ParabolicJacobian.lean) | 7 | 3 |
| 06 | [06_MIS.pdf](06_MIS.pdf) | **II** | [`MIS.lean`](../DRiPPIProofs/MIS.lean) | 7 | 4 |
| 07 | [07_MultiFold.pdf](07_MultiFold.pdf) | **II** | [`MultiFold.lean`](../DRiPPIProofs/MultiFold.lean) | 7 | 4 |
| 08 | [08_VarianceBounds.pdf](08_VarianceBounds.pdf) | **II** | [`VarianceBounds.lean`](../DRiPPIProofs/VarianceBounds.lean) | 16 | 7 |
| 09 | [09_SymplecticAtlas.pdf](09_SymplecticAtlas.pdf) | **II** | [`SymplecticAtlas.lean`](../DRiPPIProofs/SymplecticAtlas.lean) | 8 | 4 |
| 10 | [10_MinimaxOptimal.pdf](10_MinimaxOptimal.pdf) | **II** | [`MinimaxOptimal.lean`](../DRiPPIProofs/MinimaxOptimal.lean) | 5 | 3 |
| 11 | [11_AdaptiveAndComplexity.pdf](11_AdaptiveAndComplexity.pdf) | **II** | [`AdaptiveAndComplexity.lean`](../DRiPPIProofs/AdaptiveAndComplexity.lean) | 7 | 4 |
| 12 | [12_LyapunovSchmidt.pdf](12_LyapunovSchmidt.pdf) | **III** | [`LyapunovSchmidt.lean`](../DRiPPIProofs/LyapunovSchmidt.lean) | 5 | 3 |
| 13 | [13_DRiPPIFast.pdf](13_DRiPPIFast.pdf) | **III** | [`DRiPPIFast.lean`](../DRiPPIProofs/DRiPPIFast.lean) | 4 | 2 |
| 14 | [14_DRiPPIInstant.pdf](14_DRiPPIInstant.pdf) | **III** | [`DRiPPIInstant.lean`](../DRiPPIProofs/DRiPPIInstant.lean) | 2 | 2 |
| 15 | [15_BeyondDRiPPI.pdf](15_BeyondDRiPPI.pdf) | **III** | [`BeyondDRiPPI.lean`](../DRiPPIProofs/BeyondDRiPPI.lean) | 8 | 3 |
| 16 | [16_OptimalConfiguration.pdf](16_OptimalConfiguration.pdf) | **III** | [`OptimalConfiguration.lean`](../DRiPPIProofs/OptimalConfiguration.lean) | 6 | 4 |
| **Total** | **16 standalone PDFs** | **I–III** | [`DRiPPIProofs.lean`](../DRiPPIProofs.lean) | **108** | **56** |

## Rebuilding

```bash
python proofs/build_proof_pdfs.py
```

Requires `tectonic` (XeTeX) on `PATH` or in `~/.local/bin/`.
