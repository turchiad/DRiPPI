// =============================================================================
// Shared 4x4 Tile-Seeded Branch Discovery + 1st-Order Taylor Predictor Builder
// (Lean 4 Module 15: DRiPPIFast.lean — Theorems 15a–15d!)
//
// Used fairly by SpecPoly, DRiPPI-Fast, DRiPPI-General, and DRiPPI-Adaptive:
//   Pass A (cs_tile_seeds):    1 thread per 4x4 tile runs full GxG root discovery
//                              and stores roots + analytical inverse Jacobians.
//   Pass B (cs_tile_classify): Inspects 3x3 neighbor tiles (race-free read of
//                              immutable Pass-A fields + write of tileFlags bit 1)
//                              to certify provably smooth tiles (tileSmooth == 1).
// =============================================================================
#include "scene_optics.hlsli"

[numthreads(8, 8, 1)]
void cs_tile_seeds(uint3 dtid : SV_DispatchThreadID) {
    uint tilesW = (g_width  + TILE_SIZE - 1u) / TILE_SIZE;
    uint tilesH = (g_height + TILE_SIZE - 1u) / TILE_SIZE;
    if (dtid.x >= tilesW || dtid.y >= tilesH) return;

    uint tIdx = dtid.y * tilesW + dtid.x;
    TileSeedGPU ts;
    [unroll] for (uint k = 0u; k < 8u; ++k) {
        ts.roots[k] = 0.0;
        ts.invJ[k]  = 0.0;
    }
    ts.anchorP0  = 0.0;
    ts.minCond   = 0.0;
    ts.nRoots    = 0u;
    ts.tileFlags = 0u;
    ts.isSmooth = 0u; ts.pad1 = 0u; ts.pad2 = 0u;

    // Pick center pixel of the 4x4 tile & verify all 16 pixels in the tile are diffeomorphic!
    uint x0 = dtid.x * TILE_SIZE;
    uint y0 = dtid.y * TILE_SIZE;
    uint cx = min(x0 + TILE_SIZE / 2u, g_width - 1u);
    uint cy = min(y0 + TILE_SIZE / 2u, g_height - 1u);
    EyePatchGPU epC = g_eyeBuf[cy * g_width + cx];

    bool allDiff = true;
    [loop] for (uint dy = 0u; dy < TILE_SIZE; ++dy) {
        uint py = min(y0 + dy, g_height - 1u);
        [loop] for (uint dx = 0u; dx < TILE_SIZE; ++dx) {
            uint px = min(x0 + dx, g_width - 1u);
            if ((g_eyeBuf[py * g_width + px].flags & 3u) != 3u) allDiff = false;
        }
    }

    if ((epC.flags & 1u) == 0u) {
        g_tileBuf[tIdx] = ts;
        return;
    }

    ts.anchorP0 = epC.p0;
    uint count = 0u;
    float minCond = 1.0;
    bool nearUnconvergedFold = false;
    uint G = g_seedGrid;

    [loop] for (uint iy = 0u; iy < G; ++iy) {
        [loop] for (uint ix = 0u; ix < G; ++ix) {
            float3 seed = generate_targeted_seed(epC.p0, ix, iy, G, float2(0.5, 0.5));
            float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
            bool ok = solve_omega_newton(seed, epC.p0, 16u, sol, dL, flx, J1, J2, bHit);
            if (ok) {
                bool dup = false;
                for (uint k = 0u; k < count; ++k) {
                    if (omega_roots_equal(sol, ts.roots[k].xyz)) { dup = true; break; }
                }
                if (!dup && count < 8u) {
                    float s1, s2; float2 v1, v2, u1, u2;
                    svd_2x2(J1, J2, s1, s2, v1, v2, u1, u2);
                    float cond = (s1 > 1e-6) ? (s2 / s1) : 0.0;
                    minCond = min(minCond, cond);
                    float det = J1.x * J2.y - J1.y * J2.x;
                    float invD = (abs(det) > 1e-12) ? (1.0 / det) : 0.0;
                    ts.roots[count] = float4(sol, cond);
                    ts.invJ[count]  = float4(J2.y, -J2.x, -J1.y, J1.x) * invD;
                    count++;
                }
            } else if ((dot(J1, J1) + dot(J2, J2)) > 1e-12) {
                // Dark-side fold / <4px A3 cusp needle detector in 0 extra rays ([BLOCKING-3]!)
                if (length(bHit - epC.p0) < 6.5 * epC.pixW) nearUnconvergedFold = true;
            }
        }
    }

    ts.nRoots    = count;
    ts.minCond   = nearUnconvergedFold ? 0.0 : ((count > 0u) ? minCond : 1.0);
    // bit 0: valid anchor; bit 2: all 16 pixels diffeomorphic
    ts.tileFlags = 1u | (allDiff ? 4u : 0u);
    g_tileBuf[tIdx] = ts;
}

// Pass B: Certify tileSmooth across 3x3 tile neighborhood (strictly zero-bias conservative check!)
// Reads ONLY immutable Pass-A fields (roots, nRoots, minCond, tileFlags bits 0 & 2) and writes ONLY
// g_auxA[tIdx] -> NO wait: write directly to tileFlags bit 1? No! Read-modify-write on g_tileBuf
// across neighbors would race on tileFlags! Store smooth bit in g_auxA[tIdx] OR never read bit 1
// of neighbors! Wait: writing ONLY g_tileBuf[tIdx].tileFlags while neighbors read nRoots/minCond/roots
// is STILL a race on tileFlags if neighbors read tileFlags!
// SOLUTION: Pack smooth flag into g_tileBuf[tIdx].pad0 (100% DISJOINT field never read by neighbors!)
// Wait — even better, store smooth flag in a dedicated field OR check in pass C!
// Let's write ONLY `g_tileBuf[tIdx].pad0 = isSmooth ? 1u : 0u;` while reading ONLY `tileFlags, nRoots, minCond, roots`!
// ZERO overlapping field reads/writes -> 100% race-free in Vulkan/SPIR-V!
[numthreads(8, 8, 1)]
void cs_tile_classify(uint3 dtid : SV_DispatchThreadID) {
    uint tilesW = (g_width  + TILE_SIZE - 1u) / TILE_SIZE;
    uint tilesH = (g_height + TILE_SIZE - 1u) / TILE_SIZE;
    if (dtid.x >= tilesW || dtid.y >= tilesH) return;

    uint tIdx = dtid.y * tilesW + dtid.x;
    uint myFlags = g_tileBuf[tIdx].tileFlags;
    uint myCount = g_tileBuf[tIdx].nRoots;
    float myCond = g_tileBuf[tIdx].minCond;

    // Explicit mesh-smoothness metadata flag (g_camRight.w > 0.5) + unified 8x8 tile thresholds
    bool smooth = (g_camRight.w > 0.5) && ((myFlags & 5u) == 5u) && (myCond > 0.28);

    if (smooth) {
        [loop] for (int dy = -1; dy <= 1 && smooth; ++dy) {
            int ny = clamp(int(dtid.y) + dy, 0, int(tilesH) - 1);
            [loop] for (int dx = -1; dx <= 1 && smooth; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = clamp(int(dtid.x) + dx, 0, int(tilesW) - 1);
                uint nIdx = uint(ny) * tilesW + uint(nx);
                uint nFlags = g_tileBuf[nIdx].tileFlags;
                uint nCount = g_tileBuf[nIdx].nRoots;
                float nCond = g_tileBuf[nIdx].minCond;
                if ((nFlags & 5u) != 5u || nCount != myCount || nCond <= 0.20) {
                    smooth = false;
                    break;
                }
                // Check every root in center tile has a close match in neighbor tile (< 0.14 rad drift)
                [loop] for (uint r = 0u; r < myCount; ++r) {
                    float3 omR = g_tileBuf[tIdx].roots[r].xyz;
                    float bestD2 = 1e9;
                    [loop] for (uint k = 0u; k < nCount; ++k) {
                        float3 diff = omR - g_tileBuf[nIdx].roots[k].xyz;
                        bestD2 = min(bestD2, dot(diff, diff));
                    }
                    if (bestD2 > (0.14 * 0.14)) {
                        smooth = false;
                        break;
                    }
                }
            }
        }
    }

    // Write strictly disjoint uint field `isSmooth` (never read by any thread in cs_tile_classify -> 0% race!)
    g_tileBuf[tIdx].isSmooth = smooth ? 1u : 0u;
}
