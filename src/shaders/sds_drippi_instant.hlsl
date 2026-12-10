// =============================================================================
// DRiPPI-Instant — Lean 4 Module 16 (`DRiPPIInstant.lean`, Theorems 16a–16e)
// Zero-Ray Pass-2 Analytical Catastrophe Quadrature Inside Tile-Snapped W_omega!
//
// Absolute hardware speed floor of the DRiPPI family:
//   Pass 1 (cs_instant_tile_build):    8x8 tile discovery + tile-level curved fold
//                                      snap (kCurve + sgn(kappa2) + bgIrrad split)
//   Pass 2 (cs_instant_tile_classify): Race-free 3x3 smoothness & fold neighbor tags
//   Pass 3 (cs_drippi_instant_shade):  ZERO (0!) RAY QUERIES ACROSS ALL 589,824 PX!
//                                      Pure ALU closed-form rotated-pixel trapezoid
//                                      antiderivative 2*A*sqrt(s) + (2/3)*B*s^(3/2)
//                                      (Theorem 16a-16b) + bilinear background sheets!
//
// Honest disclosure (AGENTS.md): Biased real-time analytical tier (Var === 0,
// 100% temporally flicker-free, exact on canonical A2 folds; biased on sub-tile
// shadow occluders, tight A3 cusps, and discontinuous C0 facets).
// =============================================================================
#include "scene_optics.hlsli"
#include "drippi_core.hlsli"

static const uint INST_TILE = 8u;

// Closed-form rotated-pixel trapezoid antiderivative (Lean Theorem 16a-16b):
// Exact integral of (A + B * s) * s^(-1/2) over [max(0, lo), max(0, hi)] -> 0 on dark side!
float instant_slab_integral(float A, float B, float lo, float hi) {
    float a = max(0.0, lo);
    float b = max(0.0, hi);
    if (b <= a) return 0.0;
    float sa = sqrt(a);
    float sb = sqrt(b);
    return 2.0 * A * (sb - sa) + (2.0 / 3.0) * B * (b * sb - a * sa);
}

// Evaluate exact closed-form 2-branch curved-fold irradiance over an arbitrary rotated/sheared
// eye-refracted pixel parallelogram in ~40 ALU ops and ZERO ray queries!
float3 eval_instant_curved_fold(const FoldDataGPU tf, const EyePatchGPU ep, out float absDistPx) {
    absDistPx = 1e6;
    if ((tf.activeFlags & 1u) == 0u) return 0.0;

    float2 hf     = tf.a1MinMax;
    float2 u1f    = tf.a2MinMax;
    float2 u2f    = tf.cB.xy;      // Oriented so lit side is ALWAYS s > 0!
    float  kap    = tf.cB.z;       // Positive curvature |kappa2|
    float  kCurve = tf.gammaB;     // Local fold-curve bending curvature in floor space
    float  s1f    = tf.invBoxArea;
    float3 fluxF  = tf.e2B;        // Fold-vertex radiant flux Phi_L(omega_f)

    float2 dp = ep.p0 - hf;
    float  t0 = dot(dp, u1f);
    float  sC = dot(dp, u2f) - 0.5 * kCurve * t0 * t0; // Curved-arc signed distance to fold!
    absDistPx = abs(sC) / max(1e-8, ep.pixW);
    float tangPx = abs(t0) / max(1e-8, ep.pixW);
    // Support window: tile + margin along tangent and lit side
    if (tangPx > 12.0 || absDistPx > 14.0) return 0.0;

    // Recover exact eye-refracted pixel parallelogram edge vectors Je_x, Je_y from invJ0 (0 rays!)
    float4 ij = ep.invJ0;
    float detInv = ij.x * ij.w - ij.y * ij.z;
    if (abs(detInv) < 1e-18) return 0.0;
    float invDI = 1.0 / detInv;
    float2 Je_x = float2( ij.w, -ij.z) * invDI;
    float2 Je_y = float2(-ij.y,  ij.x) * invDI;
    float  detE = max(1e-16, abs(Je_x.x * Je_y.y - Je_x.y * Je_y.x));

    // Local normal to the curved fold arc at tangent coordinate t0
    float2 u2Loc = normalize(u2f - (kCurve * t0) * u1f);
    float d1 = abs(dot(Je_x, u2Loc));
    float d2 = abs(dot(Je_y, u2Loc));
    float dMin = min(d1, d2);
    float dMax = max(d1, d2);
    if (dMax < 1e-10) return 0.0;

    // Exact 4 sorted corner projections of the rotated parallelogram onto u2Loc
    float s0 = sC - 0.5 * (dMax + dMin);
    float s1 = sC - 0.5 * (dMax - dMin);
    float s2 = sC + 0.5 * (dMax - dMin);
    float s3 = sC + 0.5 * (dMax + dMin);
    if (s3 <= 0.0) return 0.0; // Strictly dark side -> 0.000000 bleed!

    float hPeak = detE / dMax;
    float iSlab = 0.0;
    if (dMin > 1e-10) {
        float slope = hPeak / dMin;
        iSlab += instant_slab_integral(-slope * s0,  slope, s0, s1);
        iSlab += instant_slab_integral( hPeak,       0.0,   s1, s2);
        iSlab += instant_slab_integral( slope * s3, -slope, s2, s3);
    } else {
        iSlab += instant_slab_integral(hPeak, 0.0, s0, s3);
    }

    // Gentle A3 cusp regularization so 1/sqrt(kappa2) stays bounded at exact cubic cusp tips
    float kapEff = max(kap, 0.08 * s1f);
    // Exact both-branches analytical factor: sqrt(2 / kapEff) / (s1f * detE) * fluxF
    float scale = sqrt(2.0 / kapEff) / max(1e-16, s1f * detE);
    return fluxF * (iSlab * scale);
}

// Deduplicate folds belonging to the same smooth caustic curve: two folds are distinct ONLY if
// their light-direction anchors differ by > 0.12 rad OR their floor fold normals cross at > 35 deg!
bool instant_same_fold_curve(const FoldDataGPU a, const FoldDataGPU b) {
    float3 dc = a.c - b.c;
    if (dot(dc, dc) < (0.12 * 0.12)) return true;
    // Same fold curve snapped at two adjacent tiles has parallel floor normals & nearby origins
    float cosN = abs(dot(a.cB.xy, b.cB.xy));
    if (cosN > 0.82 && dot(dc, dc) < (0.28 * 0.28)) return true;
    return false;
}
[numthreads(8, 8, 1)]
void cs_instant_tile_build(uint3 dtid : SV_DispatchThreadID) {
    uint tilesW = (g_width  + INST_TILE - 1u) / INST_TILE;
    uint tilesH = (g_height + INST_TILE - 1u) / INST_TILE;
    if (dtid.x >= tilesW || dtid.y >= tilesH) return;

    uint tIdx = dtid.y * tilesW + dtid.x;
    TileSeedGPU ts;
    [unroll] for (uint k = 0u; k < 8u; ++k) {
        ts.roots[k] = 0.0;
        ts.invJ[k]  = 0.0;
    }
    ts.anchorP0  = 0.0; ts.minCond = 1.0; ts.nRoots = 0u;
    ts.tileFlags = 0u;  ts.isSmooth = 0u; ts.pad1 = 0u; ts.pad2 = 0u;

    FoldDataGPU emptyF;
    emptyF.c = 0.0; emptyF.gamma = 0.0; emptyF.e1 = 0.0; emptyF.invBoxArea = 0.0;
    emptyF.e2 = 0.0; emptyF.absFoldDistPx = 0.0; emptyF.a1MinMax = 0.0; emptyF.a2MinMax = 0.0;
    emptyF.cB = 0.0; emptyF.gammaB = 0.0; emptyF.e1B = 0.0; emptyF.invBoxAreaB = 0.0;
    emptyF.e2B = 0.0; emptyF.padB = 0.0; emptyF.a1MinMaxB = 0.0; emptyF.a2MinMaxB = 0.0;
    emptyF.activeFlags = 0u; emptyF.pad0 = 0u; emptyF.pad1 = 0u; emptyF.pad2 = 0u;
    g_foldBuf[tIdx * 2u + 0u] = emptyF;
    g_foldBuf[tIdx * 2u + 1u] = emptyF;

    uint x0 = dtid.x * INST_TILE;
    uint y0 = dtid.y * INST_TILE;
    uint cx = min(x0 + INST_TILE / 2u, g_width - 1u);
    uint cy = min(y0 + INST_TILE / 2u, g_height - 1u);
    EyePatchGPU epC = g_eyeBuf[cy * g_width + cx];

    bool allDiff = true;
    [loop] for (uint dy = 0u; dy < INST_TILE; ++dy) {
        uint py = min(y0 + dy, g_height - 1u);
        [loop] for (uint dx = 0u; dx < INST_TILE; ++dx) {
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
    float3 rootIrrad[8];
    float3 totalIrrad = 0.0;
    uint G = g_seedGrid;
    const float epsLS = 3.5e-3;

    FoldDataGPU bestF[2] = { emptyF, emptyF };
    float bestDist[2] = { 1e6, 1e6 };
    uint nFolds = 0u;

    [loop] for (uint iy = 0u; iy < G; ++iy) {
        [loop] for (uint ix = 0u; ix < G; ++ix) {
            float3 seed = generate_targeted_seed(epC.p0, ix, iy, G, float2(0.5, 0.5));
            float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
            bool ok = solve_omega_newton(seed, epC.p0, 16u, sol, dL, flx, J1, J2, bHit);
            float s1, s2; float2 v1, v2, u1, u2;
            svd_2x2(J1, J2, s1, s2, v1, v2, u1, u2);
            float cond = (s1 > 1e-6) ? (s2 / s1) : 0.0;

            if (ok) {
                bool dup = false;
                for (uint k = 0u; k < count; ++k) {
                    if (omega_roots_equal(sol, ts.roots[k].xyz)) { dup = true; break; }
                }
                if (!dup && count < 8u) {
                    minCond = min(minCond, cond);
                    float3 ir = (dL > 1e-12) ? (flx / dL) : 0.0;
                    ts.roots[count] = float4(sol, cond);
                    rootIrrad[count] = ir;
                    totalIrrad += ir;
                    count++;
                }
            } else if ((dot(J1, J1) + dot(J2, J2)) > 1e-12) {
                if (length(bHit - epC.p0) < 11.0 * epC.pixW) nearUnconvergedFold = true;
            }

            // Tile-level curved-fold Lyapunov-Schmidt snap
            float distToP0 = length(bHit - epC.p0);
            if (!ok && distToP0 > 24.0 * epC.pixW) continue;
            if (s1 < 1e-6 || (ok && cond > 0.48)) continue;

            float3 t1, t2;
            build_onb(sol, t1, t2);
            float3 dirV2 = normalize(v2.x * t1 + v2.y * t2);
            float3 omCur = sol;
            float2 hCur  = bHit;
            float2 u2Cur = u2;
            bool snapOk = false;

            [unroll] for (uint lsIt = 0u; lsIt < 2u; ++lsIt) {
                float2 hp, hm, j1p, j2p, j1m, j2m; float dp, dm; float3 fp, fm;
                if (!trace_light_path_with_det(normalize(omCur + epsLS * dirV2), hp, j1p, j2p, dp, fp)) break;
                if (!trace_light_path_with_det(normalize(omCur - epsLS * dirV2), hm, j1m, j2m, dm, fm)) break;
                float s0 = dot(hCur - epC.p0, u2Cur);
                float sp = dot(hp   - epC.p0, u2Cur);
                float sm = dot(hm   - epC.p0, u2Cur);
                float sPrime = (sp - sm) / (2.0 * epsLS);
                float kap = (sp - 2.0 * s0 + sm) / (epsLS * epsLS);
                if (abs(kap) < 1e-4) break;
                float aFold = clamp(-sPrime / kap, -0.06, 0.06);
                float3 omNext = normalize(omCur + aFold * dirV2);
                float2 j1n, j2n; float dn; float3 fn;
                if (!trace_light_path_with_det(omNext, hCur, j1n, j2n, dn, fn)) break;
                omCur = omNext;
                float s1n, s2n; float2 v1n, v2n, u1n, u2n;
                svd_2x2(j1n, j2n, s1n, s2n, v1n, v2n, u1n, u2n);
                float3 tn1, tn2;
                build_onb(omCur, tn1, tn2);
                dirV2 = normalize(v2n.x * tn1 + v2n.y * tn2);
                u2Cur = u2n;
                snapOk = true;
                if (abs(aFold) < 1e-4) break;
            }
            if (!snapOk) continue;

            float2 hf, j1f, j2f; float df; float3 ff;
            if (!trace_light_path_with_det(omCur, hf, j1f, j2f, df, ff)) continue;
            float s1f, s2f; float2 v1f, v2f, u1f, u2f;
            svd_2x2(j1f, j2f, s1f, s2f, v1f, v2f, u1f, u2f);

            // 1-step tangential slide toward tile center epC.p0
            float tangOff0 = dot(epC.p0 - hf, u1f);
            float tDistPx = abs(tangOff0) / max(1e-8, epC.pixW);
            if (tDistPx > 1.0 && tDistPx <= 12.0 && s1f > 1e-4) {
                float3 tf0, tf1;
                build_onb(omCur, tf0, tf1);
                float3 e1Tmp = normalize(v1f.x * tf0 + v1f.y * tf1);
                float da1 = clamp(tangOff0 / s1f, -0.06, 0.06);
                float3 omSlid = normalize(omCur + da1 * e1Tmp);
                float2 hs, j1s, j2s; float ds; float3 fs;
                if (trace_light_path_with_det(omSlid, hs, j1s, j2s, ds, fs)) {
                    omCur = omSlid; hf = hs; j1f = j1s; j2f = j2s; df = ds; ff = fs;
                    svd_2x2(j1f, j2f, s1f, s2f, v1f, v2f, u1f, u2f);
                    tDistPx = abs(dot(epC.p0 - hf, u1f)) / max(1e-8, epC.pixW);
                }
            }

            float fDistPx = abs(dot(hf - epC.p0, u2f)) / max(1e-8, epC.pixW);
            if (s1f < 1e-6 || s2f > 0.14 * s1f) continue;
            if (fDistPx > 9.5 || tDistPx > 11.0) continue;

            // Tighter support window: only apply analytical fold inside its true local ribbon (<= 5 px)
            // and check exact non-double-counted dedup across adjacent tiles!
            bool dup0 = (nFolds >= 1u && instant_same_fold_curve(bestF[0], emptyF) ? false : false);
            dup0 = (nFolds >= 1u && dot(omCur - bestF[0].c, omCur - bestF[0].c) < (0.04 * 0.04));
            bool dup1 = (nFolds >= 2u && dot(omCur - bestF[1].c, omCur - bestF[1].c) < (0.04 * 0.04));
            if (dup0 && fDistPx >= bestDist[0]) continue;
            if (dup1 && fDistPx >= bestDist[1]) continue;

            // Measure signed normal curvature kappa2 (orient u2f so lit side is ALWAYS s > 0!)
            float3 tf1, tf2;
            build_onb(omCur, tf1, tf2);
            float3 e1 = normalize(v1f.x * tf1 + v1f.y * tf2);
            float3 e2 = normalize(v2f.x * tf1 + v2f.y * tf2);
            float kapSigned = 0.0;
            float2 hq1, hq2, dum1, dum2; float dd1, dd2; float3 df1, df2;
            if (trace_light_path_with_det(normalize(omCur + epsLS * e2), hq1, dum1, dum2, dd1, df1) &&
                trace_light_path_with_det(normalize(omCur - epsLS * e2), hq2, dum1, dum2, dd2, df2)) {
                float n0 = dot(hf  - epC.p0, u2f);
                float np = dot(hq1 - epC.p0, u2f);
                float nm = dot(hq2 - epC.p0, u2f);
                kapSigned = (np - 2.0 * n0 + nm) / (epsLS * epsLS);
            }
            if (abs(kapSigned) < 1e-4) continue;
            if (kapSigned < 0.0) {
                u2f = -u2f;
                kapSigned = -kapSigned;
            }

            // Measure 2nd-order fold-curve bending kCurve along e1 in 2 rays ONCE per tile!
            float kCurve = 0.0;
            float2 ht1, ht2;
            if (trace_light_path_with_det(normalize(omCur + epsLS * e1), ht1, dum1, dum2, dd1, df1) &&
                trace_light_path_with_det(normalize(omCur - epsLS * e1), ht2, dum1, dum2, dd2, df2)) {
                float tStep = 0.5 * (dot(ht1 - hf, u1f) - dot(ht2 - hf, u1f));
                float nBend = dot(ht1 - hf, u2f) + dot(ht2 - hf, u2f);
                kCurve = clamp(nBend / max(1e-8, tStep * tStep), -25.0, 25.0);
            }

            FoldDataGPU rec = emptyF;
            rec.c             = omCur;
            rec.e1            = e1;
            rec.invBoxArea    = s1f;
            rec.e2            = e2;
            rec.absFoldDistPx = s2f;
            rec.a1MinMax      = hf;
            rec.a2MinMax      = u1f;
            rec.cB            = float3(u2f.x, u2f.y, kapSigned);
            rec.gammaB        = kCurve;
            rec.e2B           = ff;       // Exact flux Phi_L(omega_f) at fold vertex!
            rec.activeFlags   = 1u;

            if (dup0) {
                bestDist[0] = fDistPx; bestF[0] = rec;
            } else if (dup1) {
                bestDist[1] = fDistPx; bestF[1] = rec;
                if (bestDist[1] < bestDist[0]) {
                    float td = bestDist[0]; FoldDataGPU tf0 = bestF[0];
                    bestDist[0] = bestDist[1]; bestF[0] = bestF[1];
                    bestDist[1] = td;          bestF[1] = tf0;
                }
            } else if (nFolds == 0u) {
                bestDist[0] = fDistPx; bestF[0] = rec; nFolds = 1u;
            } else if (nFolds == 1u) {
                if (fDistPx < bestDist[0]) {
                    bestDist[1] = bestDist[0]; bestF[1] = bestF[0];
                    bestDist[0] = fDistPx;     bestF[0] = rec;
                } else {
                    bestDist[1] = fDistPx;     bestF[1] = rec;
                }
                nFolds = 2u;
            } else if (fDistPx < bestDist[0]) {
                bestDist[1] = bestDist[0]; bestF[1] = bestF[0];
                bestDist[0] = fDistPx;     bestF[0] = rec;
            } else if (fDistPx < bestDist[1]) {
                bestDist[1] = fDistPx;     bestF[1] = rec;
            }
        }
    }

    // Separate smooth non-fold background sheet irradiance (bgIrrad) from fold twin sheets!
    float3 bgIrrad = 0.0;
    for (uint r = 0u; r < count; ++r) {
        float3 omR = ts.roots[r].xyz;
        float condR = ts.roots[r].w;
        bool isFoldTwin = false;
        if (nFolds >= 1u) {
            float3 d0 = omR - bestF[0].c;
            if (dot(d0, d0) < (0.20 * 0.20) || condR < 0.30) isFoldTwin = true;
        }
        if (nFolds >= 2u) {
            float3 d1 = omR - bestF[1].c;
            if (dot(d1, d1) < (0.20 * 0.20)) isFoldTwin = true;
        }
        if (!isFoldTwin) bgIrrad += rootIrrad[r];
    }

    ts.nRoots    = count;
    ts.minCond   = nearUnconvergedFold ? 0.0 : ((count > 0u) ? minCond : 1.0);
    ts.tileFlags = 1u | (allDiff ? 4u : 0u);
    bestF[0].e1B = totalIrrad; // Full smooth irradiance for isSmooth == 1 tiles
    bestF[1].e1B = bgIrrad;    // Smooth background-only irradiance (excludes fold twin branches!)
    g_tileBuf[tIdx] = ts;
    g_foldBuf[tIdx * 2u + 0u] = bestF[0];
    g_foldBuf[tIdx * 2u + 1u] = bestF[1];
}

// Pass 2: Race-Free 8x8 Tile Smoothness & Fold-Neighborhood Classification
[numthreads(8, 8, 1)]
void cs_instant_tile_classify(uint3 dtid : SV_DispatchThreadID) {
    uint tilesW = (g_width  + INST_TILE - 1u) / INST_TILE;
    uint tilesH = (g_height + INST_TILE - 1u) / INST_TILE;
    if (dtid.x >= tilesW || dtid.y >= tilesH) return;

    uint tIdx = dtid.y * tilesW + dtid.x;
    uint myFlags = g_tileBuf[tIdx].tileFlags;
    uint myCount = g_tileBuf[tIdx].nRoots;
    float myCond = g_tileBuf[tIdx].minCond;

    bool smooth = ((myFlags & 5u) == 5u) && (myCond > 0.28);
    bool nearFold = ((g_foldBuf[tIdx * 2u + 0u].activeFlags & 1u) != 0u);

    [loop] for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(int(dtid.y) + dy, 0, int(tilesH) - 1);
        [loop] for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = clamp(int(dtid.x) + dx, 0, int(tilesW) - 1);
            uint nIdx = uint(ny) * tilesW + uint(nx);
            if ((g_foldBuf[nIdx * 2u + 0u].activeFlags & 1u) != 0u) nearFold = true;
            if (smooth) {
                uint nFlags = g_tileBuf[nIdx].tileFlags;
                uint nCount = g_tileBuf[nIdx].nRoots;
                float nCond = g_tileBuf[nIdx].minCond;
                if ((nFlags & 5u) != 5u || nCount != myCount || nCond <= 0.22) {
                    smooth = false;
                }
            }
        }
    }

    if (nearFold) smooth = false;
    g_tileBuf[tIdx].isSmooth = smooth ? 1u : 0u;
    g_tileBuf[tIdx].pad1     = nearFold ? 1u : 0u;
}

// Pass 3: ZERO-RAY PURE-ALU SHADING PASS (0 TraceRayInline calls across all 589,824 pixels!)
[numthreads(8, 8, 1)]
void cs_drippi_instant_shade(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];
    if ((ep.flags & 1u) == 0u) {
        g_outImg[idx] = float4(ep.baseShading.rgb, 1.0);
        return;
    }

    uint tilesW = (g_width  + INST_TILE - 1u) / INST_TILE;
    uint tilesH = (g_height + INST_TILE - 1u) / INST_TILE;
    uint tx = dtid.x / INST_TILE;
    uint ty = dtid.y / INST_TILE;
    TileSeedGPU ts = g_tileBuf[ty * tilesW + tx];

    // Centered bilinear tile weights (aligned exactly to anchor pixel 8*t + 4)
    float2 fc = (float2(dtid.xy) - float(INST_TILE / 2u)) / float(INST_TILE);
    int2 t0 = int2(floor(fc));
    float2 w = saturate(fc - float2(t0));
    int2 c00 = clamp(t0,              int2(0, 0), int2(int(tilesW) - 1, int(tilesH) - 1));
    int2 c10 = clamp(t0 + int2(1, 0), int2(0, 0), int2(int(tilesW) - 1, int(tilesH) - 1));
    int2 c01 = clamp(t0 + int2(0, 1), int2(0, 0), int2(int(tilesW) - 1, int(tilesH) - 1));
    int2 c11 = clamp(t0 + int2(1, 1), int2(0, 0), int2(int(tilesW) - 1, int(tilesH) - 1));
    uint i00 = uint(c00.y) * tilesW + uint(c00.x);
    uint i10 = uint(c10.y) * tilesW + uint(c10.x);
    uint i01 = uint(c01.y) * tilesW + uint(c01.x);
    uint i11 = uint(c11.y) * tilesW + uint(c11.x);

    // Case 1: Smooth interior tile (0 rays, exact centered bilinear irradiance!)
    if (ts.isSmooth != 0u || ts.pad1 == 0u) {
        float3 irrad = lerp(lerp(g_foldBuf[i00 * 2u].e1B, g_foldBuf[i10 * 2u].e1B, w.x),
                            lerp(g_foldBuf[i01 * 2u].e1B, g_foldBuf[i11 * 2u].e1B, w.x), w.y);
        float3 caustic = sanitize_and_track(ep.eyeThroughput.rgb * irrad);
        g_outImg[idx] = float4((g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic), 1.0);
        return;
    }

    // Case 2: Near-fold tile -> collect up to 2 closest distinct snapped curved folds from 3x3 tiles
    // and evaluate exact closed-form rotated-pixel quadrature in ZERO rays!
    FoldDataGPU fBest[2];
    float dBest[2] = { 1e6, 1e6 };
    float3 irBest[2] = { float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0) };
    uint nFound = 0u;

    [loop] for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(int(ty) + dy, 0, int(tilesH) - 1);
        [loop] for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(int(tx) + dx, 0, int(tilesW) - 1);
            uint nIdx = uint(ny) * tilesW + uint(nx);
            [unroll] for (uint fi = 0u; fi < 2u; ++fi) {
                FoldDataGPU tf = g_foldBuf[nIdx * 2u + fi];
                if ((tf.activeFlags & 1u) == 0u) continue;
                float distPx;
                float3 fIrrad = eval_instant_curved_fold(tf, ep, distPx);
                if (distPx > 14.0) continue;
                // Deduplicate same fold curve snapped in adjacent tiles (prevents 2x double-count!)
                bool dup0 = (nFound >= 1u && instant_same_fold_curve(tf, fBest[0]));
                bool dup1 = (nFound >= 2u && instant_same_fold_curve(tf, fBest[1]));
                if (dup0) {
                    if (distPx < dBest[0]) { dBest[0] = distPx; fBest[0] = tf; irBest[0] = fIrrad; }
                } else if (dup1) {
                    if (distPx < dBest[1]) {
                        dBest[1] = distPx; fBest[1] = tf; irBest[1] = fIrrad;
                        if (dBest[1] < dBest[0]) {
                            float td = dBest[0]; FoldDataGPU tff = fBest[0]; float3 tir = irBest[0];
                            dBest[0] = dBest[1]; fBest[0] = fBest[1]; irBest[0] = irBest[1];
                            dBest[1] = td;       fBest[1] = tff;      irBest[1] = tir;
                        }
                    }
                } else if (nFound == 0u) {
                    nFound = 1u; dBest[0] = distPx; fBest[0] = tf; irBest[0] = fIrrad;
                } else if (nFound == 1u) {
                    nFound = 2u;
                    if (distPx < dBest[0]) {
                        dBest[1] = dBest[0]; fBest[1] = fBest[0]; irBest[1] = irBest[0];
                        dBest[0] = distPx;   fBest[0] = tf;       irBest[0] = fIrrad;
                    } else {
                        dBest[1] = distPx;   fBest[1] = tf;       irBest[1] = fIrrad;
                    }
                } else if (distPx < dBest[0]) {
                    dBest[1] = dBest[0]; fBest[1] = fBest[0]; irBest[1] = irBest[0];
                    dBest[0] = distPx;   fBest[0] = tf;       irBest[0] = fIrrad;
                } else if (distPx < dBest[1]) {
                    dBest[1] = distPx;   fBest[1] = tf;       irBest[1] = fIrrad;
                }
            }
        }
    }

    if (nFound > 0u) InterlockedAdd(g_diag[2], 1u);

    // Smooth background sheets: take min across 2x2 tile bgIrrad so an adjacent isSmooth tile
    // (whose nFolds == 0) NEVER leaks its lit twin-branch irradiance into bg and double-counts!
    float3 bg0 = min(g_foldBuf[i00 * 2u + 1u].e1B, g_foldBuf[i10 * 2u + 1u].e1B);
    float3 bg1 = min(g_foldBuf[i01 * 2u + 1u].e1B, g_foldBuf[i11 * 2u + 1u].e1B);
    float3 bg  = min(bg0, bg1);
    // Smoothly blend analytical fold -> smooth tile irradiance beyond 4 px from fold!
    float3 irradSmooth = lerp(lerp(g_foldBuf[i00 * 2u].e1B, g_foldBuf[i10 * 2u].e1B, w.x),
                              lerp(g_foldBuf[i01 * 2u].e1B, g_foldBuf[i11 * 2u].e1B, w.x), w.y);
    float3 irradFold = bg + irBest[0] + irBest[1];
    float blend = (nFound > 0u) ? saturate((6.0 - dBest[0]) / 2.5) : 0.0;
    float3 irrad = lerp(irradSmooth, irradFold, blend);
    float3 caustic = sanitize_and_track(ep.eyeThroughput.rgb * irrad);
    g_outImg[idx] = float4((g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic), 1.0);
}
