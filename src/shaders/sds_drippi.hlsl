// =============================================================================
// DRiPPI Caustics — 3-Pass GPU Integrator
// Supports ALL THREE strictly unbiased variants:
//   - DRiPPI-Fast     (mode == 7): 4x4 tile-seeded Taylor warm-start (Module 15)
//                                  + tight-budget R=1 pre-image box on folds
//   - DRiPPI-General  (mode == 0): 15-float 2D-Stratified R=1 -> Theta(N^-3/4)
//   - DRiPPI-Adaptive (mode == 1): 2-Pass uint2 Bitmask R=2  -> Theta(N^-9/8)
//
//   Pass 1 (cs_drippi_fold):   Skips tileSmooth tiles in 0 rays ([M2]);
//                              on near-fold tiles runs Corank-1 LS fold snap
//                              with centered a1 ([B5.1]), post-snap kappa2 ([B5.3]),
//                              and exact chord-distance dedup ([B5.4]).
//   Pass 2 (cs_drippi_dilate): 100% race-free ping-pong g_foldBuf -> g_foldBufOut ([B3]),
//                              inherits closer/distinct neighbor folds ([B5.5],[M3]).
//   Pass 3 (cs_drippi_shade):  Exact sub-pixel albedo/eThru parity ([B4]),
//                              exact 100%-coverage stratified_pixel_uv ([B2]),
//                              drippi_atlas_blend ([M1]), exact K=2 mixture MIS.
// =============================================================================
#include "scene_optics.hlsli"
#include "drippi_core.hlsli"

void make_universal_box15(float3 omF, float3 e1, float3 e2, float gamma,
                          float sig1, float sig2, float kappa2, float pixW,
                          float a1Center, out DrippiBox15 b, out bool isCusp) {
    isCusp = (kappa2 < 0.10 * sig1);
    // Tight box scaling (Lean Theorem 13e: variance scales as rho^(3/2)!):
    // 1.35 px half-width covers >1.9x pixel diagonal with ~3x smaller box area than 2.35 px!
    float padScale = isCusp ? 1.85 : 1.35;
    float hw1 = clamp((padScale * pixW) / max(1e-4, sig1), 1e-4, 0.10);
    float hw2 = clamp(drippi_universal_halfwidth(sig2, kappa2, padScale * pixW), 1e-4, 0.10);
    float a1c = clamp(a1Center, -0.08, 0.08);
    b.c          = omF;
    b.e1         = e1;
    b.e2         = e2;
    b.gamma      = gamma;
    b.a1MinMax   = float2(a1c - hw1, a1c + hw1);
    b.a2MinMax   = float2(-hw2, hw2);
    b.invBoxArea = 1.0 / max(1e-12, (2.0 * hw1) * (2.0 * hw2));
}

bool fold_boxes_near(const DrippiBox15 existing, float3 omCand) {
    float3 d = omCand - existing.c;
    return (dot(d, d) < (0.015 * 0.015)) || (drippi_pdf_box15(existing, omCand) > 0.0);
}

// Pass 1: Detect up to 2 crossing folds via Corank-1 Lyapunov-Schmidt & build analytical DrippiBox15
[numthreads(8, 8, 1)]
void cs_drippi_fold(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];

    FoldDataGPU fd;
    fd.c = 0.0; fd.gamma = 0.0; fd.e1 = 0.0; fd.invBoxArea = 0.0;
    fd.e2 = 0.0; fd.absFoldDistPx = 1e6; fd.a1MinMax = 0.0; fd.a2MinMax = 0.0;
    fd.cB = 0.0; fd.gammaB = 0.0; fd.e1B = 0.0; fd.invBoxAreaB = 0.0;
    fd.e2B = 0.0; fd.padB = 0.0; fd.a1MinMaxB = 0.0; fd.a2MinMaxB = 0.0;
    fd.activeFlags = 0u; fd.pad0 = 0u; fd.pad1 = 0u; fd.pad2 = 0u;

    if ((ep.flags & 3u) != 3u) {
        g_foldBuf[idx] = fd;
        return;
    }

    // Fast tile-smooth early exit (0 rays on smooth interior tiles when mesh is smooth)
    if (g_camRight.w > 0.5) {
        uint tilesW = (g_width + TILE_SIZE - 1u) / TILE_SIZE;
        TileSeedGPU ts = g_tileBuf[(dtid.y / TILE_SIZE) * tilesW + (dtid.x / TILE_SIZE)];
        if (ts.isSmooth != 0u) {
            fd.pad0 = ts.nRoots;
            g_foldBuf[idx] = fd;
            return;
        }
    }

    // Near-fold tile: discover up to 2 distinct nearby folds + exact center root count (16 iters + backtracking [M3])
    float bestD[2] = { 1e6, 1e6 };
    DrippiBox15 bestBox[2];
    bool bestCusp[2] = { false, false };
    uint nFolds = 0u;
    float3 uniqueRoots[8];
    uint nCenterRoots = 0u;

    // Near-fold tile: run exact full GxG targeted seeds ([BLOCKING-2]: zero twin-root merging!)
    uint G = g_seedGrid;
    uint totalSeeds = G * G;
    const float epsLS = 3.5e-3;

    [loop] for (uint sIdx = 0u; sIdx < totalSeeds; ++sIdx) {
        float3 seed = generate_targeted_seed(ep.p0, sIdx % G, sIdx / G, G, float2(0.5, 0.5));
        float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
        bool ok = solve_omega_newton(seed, ep.p0, 16u, sol, dL, flx, J1, J2, bHit);
        if (ok) {
            bool dupR = false;
            for (uint r = 0u; r < nCenterRoots; ++r) {
                if (omega_roots_equal(sol, uniqueRoots[r])) { dupR = true; break; }
            }
            if (!dupR && nCenterRoots < 8u) uniqueRoots[nCenterRoots++] = sol;
        }
        float distToP0 = length(bHit - ep.p0);
        if (!ok && distToP0 > 12.0 * ep.pixW) continue;

        float sig1, sig2; float2 v1, v2, u1, u2;
        svd_2x2(J1, J2, sig1, sig2, v1, v2, u1, u2);
        if (sig1 < 1e-6) continue;

        // Dimensionless condition pre-screen (catch all high-curvature folds on pool_sds!)
        float condRatio = sig2 / sig1;
        if (ok && condRatio > 0.50) continue;

            float3 t1, t2;
            build_onb(sol, t1, t2);
            float3 dirV2 = normalize(v2.x * t1 + v2.y * t2);

            // 2-step 1D Lyapunov-Schmidt quadratic fold snap along dirV2
            float3 omCur = sol;
            float2 hCur  = bHit;
            float2 u2Cur = u2;
            float kappaPre = 1e6;
            bool snapOk  = false;
            [unroll] for (uint lsIt = 0u; lsIt < 2u; ++lsIt) {
                float2 hp, hm, j1p, j2p, j1m, j2m; float dp, dm; float3 fp, fm;
                if (!trace_light_path_with_det(normalize(omCur + epsLS * dirV2), hp, j1p, j2p, dp, fp)) break;
                if (!trace_light_path_with_det(normalize(omCur - epsLS * dirV2), hm, j1m, j2m, dm, fm)) break;
                float s0 = dot(hCur - ep.p0, u2Cur);
                float sp = dot(hp   - ep.p0, u2Cur);
                float sm = dot(hm   - ep.p0, u2Cur);
                float sPrime = (sp - sm) / (2.0 * epsLS);
                float kap = (sp - 2.0 * s0 + sm) / (epsLS * epsLS);
                if (abs(kap) < 1e-4) break;
                kappaPre = min(kappaPre, abs(kap));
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

            // Optional 1-step tangential slide along e1 so omCur sits squarely over ep.p0 ([B5.1])
            float tangOff = dot(ep.p0 - hf, u1f);
            float tangDistPx = abs(tangOff) / max(1e-8, ep.pixW);
            if (tangDistPx > 0.5 && tangDistPx <= 5.0 && s1f > 1e-4) {
                float3 tf0, tf1;
                build_onb(omCur, tf0, tf1);
                float3 e1Tmp = normalize(v1f.x * tf0 + v1f.y * tf1);
                float da1 = clamp(tangOff / s1f, -0.05, 0.05);
                float3 omSlid = normalize(omCur + da1 * e1Tmp);
                float2 hs, j1s, j2s; float ds; float3 fs;
                if (trace_light_path_with_det(omSlid, hs, j1s, j2s, ds, fs)) {
                    omCur = omSlid; hf = hs; j1f = j1s; j2f = j2s; df = ds; ff = fs;
                    svd_2x2(j1f, j2f, s1f, s2f, v1f, v2f, u1f, u2f);
                    tangOff = dot(ep.p0 - hf, u1f);
                    tangDistPx = abs(tangOff) / max(1e-8, ep.pixW);
                }
            }

            float foldDistPx = abs(dot(hf - ep.p0, u2f)) / max(1e-8, ep.pixW);
            // Require genuine fold singularity at snapped omCur (eliminates smooth-disk over-activation on ring_sds!)
            if (s1f < 1e-6 || s2f > 0.14 * s1f) continue;
            if (foldDistPx > 2.2 || tangDistPx > 4.5) continue;

            // Exact chord-distance / coverage fold dedup ([B5.4]!)
            bool dup0 = (nFolds >= 1u && fold_boxes_near(bestBox[0], omCur));
            bool dup1 = (nFolds >= 2u && fold_boxes_near(bestBox[1], omCur));
            if (dup0 && foldDistPx >= bestD[0]) continue;
            if (dup1 && foldDistPx >= bestD[1]) continue;

            // Re-evaluate post-snap kappa2 & parabolic shear gamma at FINAL omCur ([B5.3])
            float3 tf1, tf2;
            build_onb(omCur, tf1, tf2);
            float3 e1 = normalize(v1f.x * tf1 + v1f.y * tf2);
            float3 e2 = normalize(v2f.x * tf1 + v2f.y * tf2);
            float gamma = 0.0;
            float kappaSafe = kappaPre;
            float2 hq1, hq2, dum1, dum2; float dd1, dd2; float3 df1, df2;
            if (trace_light_path_with_det(normalize(omCur + epsLS * e2), hq1, dum1, dum2, dd1, df1) &&
                trace_light_path_with_det(normalize(omCur - epsLS * e2), hq2, dum1, dum2, dd2, df2)) {
                float t0 = dot(hf  - ep.p0, u1f);
                float tp = dot(hq1 - ep.p0, u1f);
                float tm = dot(hq2 - ep.p0, u1f);
                float d2t = (tp - 2.0 * t0 + tm) / (epsLS * epsLS);
                gamma = clamp(-0.5 * d2t / max(1e-4, s1f), -10.0, 10.0);

                float n0 = dot(hf  - ep.p0, u2f);
                float np = dot(hq1 - ep.p0, u2f);
                float nm = dot(hq2 - ep.p0, u2f);
                float kapPost = abs((np - 2.0 * n0 + nm) / (epsLS * epsLS));
                if (kapPost > 1e-4) kappaSafe = min(kappaSafe, kapPost);
            }
            if (kappaSafe > 1e5) kappaSafe = 1.0;

            float a1Center = tangOff / max(1e-4, s1f);
            DrippiBox15 bx; bool cuspF;
            make_universal_box15(omCur, e1, e2, gamma, s1f, s2f, kappaSafe, ep.pixW, a1Center, bx, cuspF);

            if (dup0) {
                bestD[0] = foldDistPx; bestBox[0] = bx; bestCusp[0] = cuspF;
            } else if (dup1) {
                bestD[1] = foldDistPx; bestBox[1] = bx; bestCusp[1] = cuspF;
                // Keep closest fold in slot 0 ([Minor-4])
                if (bestD[1] < bestD[0]) {
                    float td = bestD[0]; DrippiBox15 tb = bestBox[0]; bool tc = bestCusp[0];
                    bestD[0] = bestD[1]; bestBox[0] = bestBox[1]; bestCusp[0] = bestCusp[1];
                    bestD[1] = td;       bestBox[1] = tb;         bestCusp[1] = tc;
                }
            } else if (nFolds == 0u) {
                bestD[0] = foldDistPx; bestBox[0] = bx; bestCusp[0] = cuspF; nFolds = 1u;
            } else if (nFolds == 1u) {
                if (foldDistPx < bestD[0]) {
                    bestD[1] = bestD[0]; bestBox[1] = bestBox[0]; bestCusp[1] = bestCusp[0];
                    bestD[0] = foldDistPx; bestBox[0] = bx; bestCusp[0] = cuspF;
                } else {
                    bestD[1] = foldDistPx; bestBox[1] = bx; bestCusp[1] = cuspF;
                }
                nFolds = 2u;
            } else if (foldDistPx < bestD[0]) {
                bestD[1] = bestD[0]; bestBox[1] = bestBox[0]; bestCusp[1] = bestCusp[0];
                bestD[0] = foldDistPx; bestBox[0] = bx; bestCusp[0] = cuspF;
            } else if (foldDistPx < bestD[1]) {
                bestD[1] = foldDistPx; bestBox[1] = bx; bestCusp[1] = cuspF;
            }
    }

    fd.pad0 = nCenterRoots;
    if (nFolds == 0u) {
        g_foldBuf[idx] = fd;
        return;
    }

    fd.c             = bestBox[0].c;
    fd.gamma         = bestBox[0].gamma;
    fd.e1            = bestBox[0].e1;
    fd.invBoxArea    = bestBox[0].invBoxArea;
    fd.e2            = bestBox[0].e2;
    fd.absFoldDistPx = bestD[0];
    fd.a1MinMax      = bestBox[0].a1MinMax;
    fd.a2MinMax      = bestBox[0].a2MinMax;
    uint flags       = (bestD[0] <= 0.85 ? 1u : 0u) | (bestCusp[0] ? 4u : 0u);

    if (nFolds >= 2u && bestD[1] <= 1.50) {
        fd.cB          = bestBox[1].c;
        fd.gammaB      = bestBox[1].gamma;
        fd.e1B         = bestBox[1].e1;
        fd.invBoxAreaB = bestBox[1].invBoxArea;
        fd.e2B         = bestBox[1].e2;
        fd.a1MinMaxB   = bestBox[1].a1MinMax;
        fd.a2MinMaxB   = bestBox[1].a2MinMax;
        flags         |= 8u;
    }
    fd.activeFlags = flags;
    g_foldBuf[idx] = fd;
}

// Symmetric center-preserving interval expansion ([MAJOR-1] fix!)
float2 expand_interval(float2 mm, float s) {
    float c = 0.5 * (mm.x + mm.y);
    float h = 0.5 * (mm.y - mm.x) * s;
    return float2(c - h, c + h);
}

// Pass 2: 100% Race-Free Ping-Pong Dilation (`g_foldBuf` -> `g_foldBufOut`, [B3], [B5.5], [M3], [MAJOR-1])
[numthreads(8, 8, 1)]
void cs_drippi_dilate(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    FoldDataGPU fd = g_foldBuf[idx];
    // Do not activate or count invalid/non-diffeomorphic pixels ([Minor-3])
    if ((g_eyeBuf[idx].flags & 3u) != 3u) {
        g_foldBufOut[idx] = fd;
        return;
    }
    uint active = (fd.activeFlags & 1u);
    uint myRoots = fd.pad0;

    bool rootJump = false;
    bool hasNeighborFold = false;
    float bestNbrDist = 1e6;
    uint bestNbrIdx = idx;

    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = clamp(int(dtid.x) + dx, 0, int(g_width) - 1);
            int ny = clamp(int(dtid.y) + dy, 0, int(g_height) - 1);
            uint nIdx = uint(ny) * g_width + uint(nx);
            FoldDataGPU nfd = g_foldBuf[nIdx];
            if (nfd.pad0 != myRoots) rootJump = true;
            if ((nfd.activeFlags & 1u) != 0u && nfd.invBoxArea > 0.0) {
                hasNeighborFold = true;
                if (nfd.absFoldDistPx < bestNbrDist) {
                    bestNbrDist = nfd.absFoldDistPx;
                    bestNbrIdx = nIdx;
                }
            }
        }
    }

    // Tight dilation ([M3]): activate on raw fold, genuine rootJump with nearby fold box, or <= 1.15 px
    if (active == 0u && hasNeighborFold && (rootJump || fd.absFoldDistPx <= 1.15)) {
        active = 1u;
    }

    // Complete neighbor fold inheritance ([B5.5]): inherit missing box OR closer/distinct crossing fold!
    if (active != 0u && bestNbrIdx != idx) {
        FoldDataGPU nfd = g_foldBuf[bestNbrIdx];
        if (fd.invBoxArea <= 0.0) {
            fd.c             = nfd.c;
            fd.gamma         = nfd.gamma;
            fd.e1            = nfd.e1;
            fd.e2            = nfd.e2;
            fd.a1MinMax      = expand_interval(nfd.a1MinMax, 1.45);
            fd.a2MinMax      = expand_interval(nfd.a2MinMax, 1.45);
            fd.invBoxArea    = nfd.invBoxArea / (1.45 * 1.45);
            fd.absFoldDistPx = min(fd.absFoldDistPx, bestNbrDist + 0.5);
            if ((nfd.activeFlags & 8u) != 0u && nfd.invBoxAreaB > 0.0) {
                fd.cB = nfd.cB; fd.gammaB = nfd.gammaB; fd.e1B = nfd.e1B; fd.e2B = nfd.e2B;
                fd.a1MinMaxB = expand_interval(nfd.a1MinMaxB, 1.45);
                fd.a2MinMaxB = expand_interval(nfd.a2MinMaxB, 1.45);
                fd.invBoxAreaB = nfd.invBoxAreaB / (1.45 * 1.45);
                fd.activeFlags |= 8u;
            }
        } else {
            float3 dAB = nfd.c - fd.c;
            bool distinctFold = dot(dAB, dAB) > (0.015 * 0.015);
            if (distinctFold && ((fd.activeFlags & 8u) == 0u)) {
                fd.cB          = nfd.c;
                fd.gammaB      = nfd.gamma;
                fd.e1B         = nfd.e1;
                fd.e2B         = nfd.e2;
                fd.a1MinMaxB   = expand_interval(nfd.a1MinMax, 1.45);
                fd.a2MinMaxB   = expand_interval(nfd.a2MinMax, 1.45);
                fd.invBoxAreaB = nfd.invBoxArea / (1.45 * 1.45);
                fd.activeFlags |= 8u;
            } else if (!distinctFold && bestNbrDist + 0.5 < fd.absFoldDistPx) {
                fd.c             = nfd.c;
                fd.gamma         = nfd.gamma;
                fd.e1            = nfd.e1;
                fd.e2            = nfd.e2;
                fd.a1MinMax      = expand_interval(nfd.a1MinMax, 1.45);
                fd.a2MinMax      = expand_interval(nfd.a2MinMax, 1.45);
                fd.invBoxArea    = nfd.invBoxArea / (1.45 * 1.45);
                fd.absFoldDistPx = bestNbrDist + 0.5;
            }
        }
    }

    if (active != 0u && fd.invBoxArea > 0.0) {
        fd.activeFlags |= 2u;
        InterlockedAdd(g_diag[2], 1u);
    }
    g_foldBufOut[idx] = fd;
}

// Helper for DRiPPI-Adaptive (R=2): build independent coarse hitMask -> bndMask ([Minor-1]: removed dead intMask!)
void build_adaptive_bnd_mask(const DrippiBox15 box, const DrippiEyePatch eyeP, uint M,
                             inout uint rng, out uint2 bndMask) {
    uint2 hitMask = uint2(0u, 0u);
    [loop] for (uint gy = 0u; gy < M; ++gy) {
        [loop] for (uint gx = 0u; gx < M; ++gx) {
            float u = (float(gx) + rand01(rng)) / float(M);
            float v = (float(gy) + rand01(rng)) / float(M);
            float3 om; float pBox;
            drippi_sample_box15(box, u, v, om, pBox);
            float2 hXZ, j1, j2; float dL; float3 flx;
            if (!trace_light_path_with_det(om, hXZ, j1, j2, dL, flx)) continue;
            float2 pxHit; float dE; float3 eThru;
            if (drippi_invert_eye_sds(eyeP, hXZ, pxHit, dE, eThru)) {
                drippi_mask8_set(hitMask, gy * M + gx);
            }
        }
    }

    bndMask = uint2(0u, 0u);
    [loop] for (uint cy = 0u; cy < M; ++cy) {
        [loop] for (uint cx = 0u; cx < M; ++cx) {
            bool anyH = false;
            bool allH = true;
            bool onBorder = (cx == 0u || cy == 0u || cx + 1u == M || cy + 1u == M);
            [unroll] for (int dy = -1; dy <= 1; ++dy) {
                [unroll] for (int dx = -1; dx <= 1; ++dx) {
                    int nx = int(cx) + dx;
                    int ny = int(cy) + dy;
                    if (nx < 0 || ny < 0 || nx >= int(M) || ny >= int(M)) continue;
                    bool h = drippi_mask8_get(hitMask, uint(ny) * M + uint(nx));
                    if (h) anyH = true;
                    else   allH = false;
                }
            }
            if (anyH && (!allH || onBorder)) {
                drippi_mask8_set(bndMask, cy * M + cx);
            }
        }
    }
}

// Exact adaptive forward density sum M^2 * N_eff(c(omega)) * p_box(omega) for a box
// Guaranteed floor N_eff(c) >= 1 EVERYWHERE in W_omega -> ZERO 1/detLight fireflies even if pilot misses!
float eval_adaptive_box_fwd_density(const DrippiBox15 box, uint2 bndMask,
                                    uint M, uint kSub, float3 om) {
    float2 uv;
    float pBox = drippi_pdf_box15_uv(box, om, uv);
    if (pBox <= 0.0) return 0.0;
    uint gx = min(M - 1u, (uint)floor(uv.x * float(M)));
    uint gy = min(M - 1u, (uint)floor(uv.y * float(M)));
    uint cIdx = gy * M + gx;
    float nEff = drippi_mask8_get(bndMask, cIdx) ? float(kSub * kSub) : 1.0;
    return float(M * M) * nEff * pBox;
}

// Pass 3: Main DRiPPI Shading Pass (DRiPPI-Fast, DRiPPI-General R=1, DRiPPI-Adaptive R=2!)
[numthreads(8, 8, 1)]
void cs_drippi_shade(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];
    if ((ep.flags & 1u) == 0u) {
        g_outImg[idx] = float4(ep.baseShading.rgb, 1.0);
        return;
    }

    FoldDataGPU fd = g_foldBufOut[idx];
    uint rng = pcg_hash(idx ^ (g_seed * 1664525u + 1013904223u));
    float2 pixBase = float2(dtid.x, dtid.y);

    bool useDrippi = ((fd.activeFlags & 2u) != 0u) && ((ep.flags & 2u) != 0u) && (fd.invBoxArea > 0.0);

    // Smooth interior pixels: exact 100%-coverage stratified_pixel_uv ([B2]) + tile Taylor warm-start ([M2])!
    if (!useDrippi) {
        uint N = max(1u, g_spp);
        float3 acc = 0.0;
        [loop] for (uint s = 0u; s < N; ++s) {
            float2 px = pixBase + stratified_pixel_uv_seeded(s, N, idx ^ g_seed, rng);
            float2 x0; float3 eThru, sSp;
            if (!scene_eye_ray_to_receiver_nodiff(px, x0, eThru, sSp)) continue;
            float3 roots[8]; float dets[8]; float3 fluxes[8];
            uint nRoots = find_roots_tile_assisted(dtid.xy, x0, roots, dets, fluxes);
            float3 thru = eThru * (eval_floor_albedo(x0) / PI);
            for (uint r = 0u; r < nRoots; ++r) {
                if (dets[r] > 1e-12) acc += thru * (fluxes[r] / dets[r]);
            }
        }
        float3 caustic = sanitize_and_track(acc / float(N));
        g_outImg[idx] = float4((g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic), 1.0);
        return;
    }

    // Active Fold Pixel: Unpack 15-float DrippiBox15 (+ optional crossing 2nd box!)
    DrippiBox15 boxA;
    boxA.c = fd.c; boxA.e1 = fd.e1; boxA.e2 = fd.e2; boxA.gamma = fd.gamma;
    boxA.a1MinMax = fd.a1MinMax; boxA.a2MinMax = fd.a2MinMax; boxA.invBoxArea = fd.invBoxArea;

    bool hasBoxB = ((fd.activeFlags & 8u) != 0u) && (fd.invBoxAreaB > 0.0);
    DrippiBox15 boxB;
    boxB.c = fd.cB; boxB.e1 = fd.e1B; boxB.e2 = fd.e2B; boxB.gamma = fd.gammaB;
    boxB.a1MinMax = fd.a1MinMaxB; boxB.a2MinMax = fd.a2MinMaxB; boxB.invBoxArea = fd.invBoxAreaB;

    DrippiEyePatch eyeP;
    eyeP.p0 = ep.p0; eyeP.bMin = ep.bMin; eyeP.bMax = ep.bMax;
    eyeP.invJ0 = ep.invJ0; eyeP.pixBase = pixBase; eyeP.pixW = ep.pixW;
    eyeP.diffeomorphic = ((ep.flags & 2u) != 0u);

    // Outer halo safeguard: preserve adequate nBack on smooth overlapping background sheets ([M3])
    float atlasW = drippi_atlas_blend(fd.absFoldDistPx);
    uint nBack = max(1u, g_nBack);
    if (atlasW < 0.25 && g_spp > nBack) {
        nBack = max(nBack, (g_spp + 1u) / 2u);
    }

    float3 fwdAcc = 0.0;
    float3 bwdAcc = 0.0;

    if (g_mode == 1u) {
        // =========================================================================
        // DRiPPI-Adaptive (R = 2, uint2 64-bit Coarse Boundary Mask -> Theta(N^-9/8))
        // Strictly unbiased: Pass 1 ONLY builds bndMask; Pass 2 draws fresh independent
        // stratified rays with exact cell-wise Balance-Heuristic MIS!
        // =========================================================================
        uint M = (g_nFwd <= 80u) ? 4u : 8u;
        uint kSub = (M == 4u)
            ? clamp((uint)round(sqrt(float(max(16u, g_nFwd)) / 8.0)), 2u, 4u)
            : clamp((uint)round(sqrt(float(max(64u, g_nFwd)) / 24.0)), 2u, 4u);

        uint2 bndA;
        build_adaptive_bnd_mask(boxA, eyeP, M, rng, bndA);
        uint2 bndB = uint2(0u, 0u);
        if (hasBoxB) build_adaptive_bnd_mask(boxB, eyeP, M, rng, bndB);

        // Pass 2 (Box A): fresh independent stratified rays in boundary (kSub x kSub) & base (1x1) cells
        [loop] for (uint cy = 0u; cy < M; ++cy) {
            [loop] for (uint cx = 0u; cx < M; ++cx) {
                uint cIdx = cy * M + cx;
                uint kC = drippi_mask8_get(bndA, cIdx) ? kSub : 1u;
                [loop] for (uint sy = 0u; sy < kC; ++sy) {
                    [loop] for (uint sx = 0u; sx < kC; ++sx) {
                        float u = (float(cx) + (float(sx) + rand01(rng)) / float(kC)) / float(M);
                        float v = (float(cy) + (float(sy) + rand01(rng)) / float(kC)) / float(M);
                        float3 om; float pBox;
                        drippi_sample_box15(boxA, u, v, om, pBox);
                        float2 hXZ, j1, j2; float dL; float3 flx;
                        if (!trace_light_path_with_det(om, hXZ, j1, j2, dL, flx)) continue;
                        float2 pxHit; float dE; float3 eThru;
                        if (!drippi_invert_eye_sds(eyeP, hXZ, pxHit, dE, eThru)) continue;
                        float fwdDens = float(M * M * kC * kC) * pBox
                                      + (hasBoxB ? eval_adaptive_box_fwd_density(boxB, bndB, M, kSub, om) : 0.0);
                        float3 thru = eThru * (eval_floor_albedo(hXZ) / PI);
                        fwdAcc += thru * drippi_sds_mis_contrib(flx, dL, dE, fwdDens, float(nBack));
                    }
                }
            }
        }
        // Pass 2 (Optional Box B)
        if (hasBoxB) {
            [loop] for (uint cy = 0u; cy < M; ++cy) {
                [loop] for (uint cx = 0u; cx < M; ++cx) {
                    uint cIdx = cy * M + cx;
                    uint kC = drippi_mask8_get(bndB, cIdx) ? kSub : 1u;
                    [loop] for (uint sy = 0u; sy < kC; ++sy) {
                        [loop] for (uint sx = 0u; sx < kC; ++sx) {
                            float u = (float(cx) + (float(sx) + rand01(rng)) / float(kC)) / float(M);
                            float v = (float(cy) + (float(sy) + rand01(rng)) / float(kC)) / float(M);
                            float3 om; float pBox;
                            drippi_sample_box15(boxB, u, v, om, pBox);
                            float2 hXZ, j1, j2; float dL; float3 flx;
                            if (!trace_light_path_with_det(om, hXZ, j1, j2, dL, flx)) continue;
                            float2 pxHit; float dE; float3 eThru;
                            if (!drippi_invert_eye_sds(eyeP, hXZ, pxHit, dE, eThru)) continue;
                            float fwdDens = eval_adaptive_box_fwd_density(boxA, bndA, M, kSub, om)
                                          + float(M * M * kC * kC) * pBox;
                            float3 thru = eThru * (eval_floor_albedo(hXZ) / PI);
                            fwdAcc += thru * drippi_sds_mis_contrib(flx, dL, dE, fwdDens, float(nBack));
                        }
                    }
                }
            }
        }

        // Defensive Backward MIS Pass (100% pixel coverage [B2] -> 0.000% clipping bias!)
        [loop] for (uint s = 0u; s < nBack; ++s) {
            float2 px = pixBase + stratified_pixel_uv_seeded(s, nBack, idx ^ g_seed, rng);
            float2 x0, jx, jy; float dE, sd, eLen; float3 eThru, sSp; bool hitS;
            if (!scene_eye_ray_to_receiver_full(px, x0, dE, sd, jx, jy, eLen, eThru, sSp, hitS)) continue;
            float3 roots[8]; float dets[8]; float3 fluxes[8];
            uint nRoots = find_roots_tile_assisted(dtid.xy, x0, roots, dets, fluxes);
            float3 thru = eThru * (eval_floor_albedo(x0) / PI);
            for (uint r = 0u; r < nRoots; ++r) {
                float fwdDens = eval_adaptive_box_fwd_density(boxA, bndA, M, kSub, roots[r])
                              + (hasBoxB ? eval_adaptive_box_fwd_density(boxB, bndB, M, kSub, roots[r]) : 0.0);
                bwdAcc += thru * drippi_sds_mis_contrib(fluxes[r], dets[r], dE, fwdDens, float(nBack));
            }
        }
    } else {
        // =========================================================================
        // DRiPPI-General (mode == 0) & DRiPPI-Fast (mode == 7):
        // 15-Float 2D-Stratified mFwd x mFwd R=1 -> Theta(N^-3/4) + K=2 Mixture MIS
        // Keep full mFwd >= mBase on every active fold pixel (never shrink to 2x2=4 rays!)
        // =========================================================================
        uint mFwd = max(2u, (uint)round(sqrt(float(max(4u, g_nFwd)))));
        float nFwdPerBox = float(mFwd * mFwd);

        // Box A
        [loop] for (uint gy = 0u; gy < mFwd; ++gy) {
            [loop] for (uint gx = 0u; gx < mFwd; ++gx) {
                float u = (float(gx) + rand01(rng)) / float(mFwd);
                float v = (float(gy) + rand01(rng)) / float(mFwd);
                float3 om; float pA;
                drippi_sample_box15(boxA, u, v, om, pA);
                float2 hXZ, j1, j2; float dL; float3 flx;
                if (!trace_light_path_with_det(om, hXZ, j1, j2, dL, flx)) continue;
                float2 pxHit; float dE; float3 eThru;
                if (!drippi_invert_eye_sds(eyeP, hXZ, pxHit, dE, eThru)) continue;
                float fwdDens = nFwdPerBox * (pA + (hasBoxB ? drippi_pdf_box15(boxB, om) : 0.0));
                float3 thru = eThru * (eval_floor_albedo(hXZ) / PI);
                fwdAcc += thru * drippi_sds_mis_contrib(flx, dL, dE, fwdDens, float(nBack));
            }
        }
        // Optional Box B (exact K=2 mixture MIS, Theorem 4b!)
        if (hasBoxB) {
            [loop] for (uint gy = 0u; gy < mFwd; ++gy) {
                [loop] for (uint gx = 0u; gx < mFwd; ++gx) {
                    float u = (float(gx) + rand01(rng)) / float(mFwd);
                    float v = (float(gy) + rand01(rng)) / float(mFwd);
                    float3 om; float pB;
                    drippi_sample_box15(boxB, u, v, om, pB);
                    float2 hXZ, j1, j2; float dL; float3 flx;
                    if (!trace_light_path_with_det(om, hXZ, j1, j2, dL, flx)) continue;
                    float2 pxHit; float dE; float3 eThru;
                    if (!drippi_invert_eye_sds(eyeP, hXZ, pxHit, dE, eThru)) continue;
                    float fwdDens = nFwdPerBox * (drippi_pdf_box15(boxA, om) + pB);
                    float3 thru = eThru * (eval_floor_albedo(hXZ) / PI);
                    fwdAcc += thru * drippi_sds_mis_contrib(flx, dL, dE, fwdDens, float(nBack));
                }
            }
        }

        // Defensive Backward MIS Pass (exact 100%-coverage stratified_pixel_uv [B2]!)
        [loop] for (uint s = 0u; s < nBack; ++s) {
            float2 px = pixBase + stratified_pixel_uv_seeded(s, nBack, idx ^ g_seed, rng);
            float2 x0, jx, jy; float dE, sd, eLen; float3 eThru, sSp; bool hitS;
            if (!scene_eye_ray_to_receiver_full(px, x0, dE, sd, jx, jy, eLen, eThru, sSp, hitS)) continue;
            float3 roots[8]; float dets[8]; float3 fluxes[8];
            uint nRoots = find_roots_tile_assisted(dtid.xy, x0, roots, dets, fluxes);
            float3 thru = eThru * (eval_floor_albedo(x0) / PI);
            for (uint r = 0u; r < nRoots; ++r) {
                float pA = drippi_pdf_box15(boxA, roots[r]);
                float fwdDens = nFwdPerBox * (pA + (hasBoxB ? drippi_pdf_box15(boxB, roots[r]) : 0.0));
                bwdAcc += thru * drippi_sds_mis_contrib(fluxes[r], dets[r], dE, fwdDens, float(nBack));
            }
        }
    }

    float3 caustic = sanitize_and_track(fwdAcc + bwdAcc);
    float3 finalCol = (g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic);
    g_outImg[idx] = float4(finalCol, 1.0);
}
