// =============================================================================
// Double-Entry Offline Forward SDS Ground-Truth Reference (ZERO |det J_Phi|^-1!)
//
// Implementation Notes:
//   - [B7] Resolved per-iteration into FP32 g_outImg via cs_lt_resolve (ZERO uint32 overflow!)
//   - [B9] Multi-branch eye-side inverse collects ALL distinct converged screen pixels
//          on multi-valued eye-fold pockets + backtracking + logs unconverged misses in g_diag[6]!
// =============================================================================
#include "scene_optics.hlsli"

float3 sample_cone_ref(uint tid, uint side, inout uint rng, out float omegaSolid) {
    float cosMax = g_lightCone.w;
    omegaSolid = 2.0 * PI * (1.0 - cosMax);
    uint gx = tid % side;
    uint gy = (tid / side) % side;
    float u = (float(gx) + rand01(rng)) / float(side);
    float v = (float(gy) + rand01(rng)) / float(side);
    float z = lerp(cosMax, 1.0, u);
    float sinT = sqrt(max(0.0, 1.0 - z * z));
    float phi = 2.0 * PI * v;
    float3 t1, t2;
    build_onb(g_lightCone.xyz, t1, t2);
    return normalize(z * g_lightCone.xyz + sinT * (cos(phi) * t1 + sin(phi) * t2));
}

// Multi-root SDS eye-side inverse Psi_eye^{-1}(hitXZ): returns ALL distinct screen pixels (up to 4)
// mapping to hitXZ (handles multi-valued eye-side fold pockets cleanly [B9]!)
uint find_all_eye_pixels_for_floor(float2 hitXZ, out float2 pxSols[4], out float detEyes[4], out float3 eThrus[4]) {
    uint found = 0u;

    if (g_isSDS == 0u) {
        float3 toP = float3(hitXZ.x, 0.0, hitXZ.y) - g_camPosFov.xyz;
        float zCam = dot(toP, g_camFwd.xyz);
        if (zCam <= 1e-4) return 0u;
        float tanH = g_camPosFov.w;
        float asp  = g_camFwd.w;
        float ndcX = dot(toP, g_camRight.xyz) / (zCam * asp * tanH);
        float ndcY = dot(toP, g_camUp.xyz)    / (zCam * tanH);
        if (abs(ndcX) >= 1.0 || abs(ndcY) >= 1.0) return 0u;
        float2 pxSol = float2((ndcX * 0.5 + 0.5) * float(g_width), (0.5 - ndcY * 0.5) * float(g_height));
        float2 x0, jx, jy; float dE, sd, el; float3 eTh, sSp; bool hs;
        if (scene_eye_ray_to_receiver_full(pxSol, x0, dE, sd, jx, jy, el, eTh, sSp, hs) && dE > 1e-16) {
            pxSols[0] = pxSol; detEyes[0] = dE; eThrus[0] = eTh;
            return 1u;
        }
        return 0u;
    }

    // Coarse 16x16 screen lookup keeping top-4 closest distinct seeds (handles multi-valued eye waves [B9]!)
    float bestD2[4] = { 1e20, 1e20, 1e20, 1e20 };
    float2 bestPx[4] = { float2(0.0, 0.0), float2(0.0, 0.0), float2(0.0, 0.0), float2(0.0, 0.0) };
    [loop] for (uint sy = 0u; sy < 16u; ++sy) {
        uint py = (uint)((float(sy) + 0.5) * float(g_height) / 16.0);
        [loop] for (uint sx = 0u; sx < 16u; ++sx) {
            uint pxi = (uint)((float(sx) + 0.5) * float(g_width) / 16.0);
            EyePatchGPU ep = g_eyeBuf[py * g_width + pxi];
            if ((ep.flags & 1u) != 0u) {
                float2 d = ep.p0 - hitXZ;
                float d2 = dot(d, d);
                if (d2 < bestD2[3]) {
                    float2 cand = float2(pxi, py) + 0.5;
                    // Insert into sorted top-4
                    int pos = 3;
                    while (pos > 0 && d2 < bestD2[pos - 1]) {
                        bestD2[pos] = bestD2[pos - 1];
                        bestPx[pos] = bestPx[pos - 1];
                        pos--;
                    }
                    bestD2[pos] = d2;
                    bestPx[pos] = cand;
                }
            }
        }
    }
    if (bestD2[0] > 1e10) return 0u;

    const float tol = 5.0e-5;
    // Try up to 4 seeds when water waves are wavy (pool_sds), or 2 seeds on smooth mirror (ring/crystal)
    uint nSeeds = (g_sceneId == 0u) ? 4u : 2u;
    [loop] for (uint attempt = 0u; attempt < nSeeds; ++attempt) {
        if (bestD2[attempt] > 1e10) break;
        float2 px = bestPx[attempt];
        float2 x0, jx, jy; float dE, sd, el; float3 et, sSp; bool hs;
        if (!scene_eye_ray_to_receiver_full(px, x0, dE, sd, jx, jy, el, et, sSp, hs)) continue;
        float2 err = x0 - hitXZ;
        float err2 = dot(err, err);

        [loop] for (uint it = 0u; it < 20u; ++it) {
            if (err2 <= tol * tol) break;
            if (abs(sd) < 1e-14) break;
            float invSD = 1.0 / sd;
            float2 step = float2(jy.y * err.x - jy.x * err.y, -jx.y * err.x + jx.x * err.y) * invSD;
            float sl = length(step);
            float maxStep = max(12.0, 0.06 * float(g_width));
            if (sl > maxStep) step *= (maxStep / sl);

            // 4-step halving backtracking ([B9])
            bool accepted = false;
            float alpha = 1.0;
            [loop] for (uint bt = 0u; bt < 4u; ++bt) {
                float2 cPx = clamp(px - alpha * step, float2(-2.0, -2.0), float2(float(g_width) + 2.0, float(g_height) + 2.0));
                float2 cx0, cjx, cjy; float cdE, csd, cel; float3 cet, csSp; bool chs;
                if (scene_eye_ray_to_receiver_full(cPx, cx0, cdE, csd, cjx, cjy, cel, cet, csSp, chs)) {
                    float2 cErr = cx0 - hitXZ;
                    float cErr2 = dot(cErr, cErr);
                    if (cErr2 <= 4.0 * err2 || bt == 3u) {
                        px = cPx; x0 = cx0; dE = cdE; sd = csd; jx = cjx; jy = cjy; et = cet;
                        err = cErr; err2 = cErr2;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        // Check convergence after loop so all 20 iterations are used ([Minor-5]!)
        if (err2 <= tol * tol && px.x >= 0.0 && px.x < float(g_width) && px.y >= 0.0 && px.y < float(g_height) && dE > 1e-16) {
            bool dup = false;
            for (uint k = 0u; k < found; ++k) {
                float2 dp = px - pxSols[k];
                if (dot(dp, dp) < (0.75 * 0.75)) { dup = true; break; }
            }
            if (!dup && found < 4u) {
                pxSols[found]  = px;
                detEyes[found] = dE;
                eThrus[found]  = et;
                found++;
            }
        }
        // Early exit on guaranteed single-valued mirror scenes once 1 root is found
        if (found > 0u && g_sceneId != 0u) break;
    }
    return found;
}

[numthreads(256, 1, 1)]
void cs_fwd_quad_ref(uint3 dtid : SV_DispatchThreadID) {
    uint nPhotons = (uint)(g_sppmParams.w + 0.5);
    uint side = max(1u, (uint)floor(sqrt(float(nPhotons))));
    uint nUsed = side * side;
    uint tid = dtid.x;
    if (tid >= nUsed) return;

    uint iter = (uint)(g_sppmParams.z + 0.5);
    uint rng = pcg_hash(tid ^ ((g_seed + iter * 104729u) * 1664525u + 1013904223u));
    float omegaSolid;
    float3 om = sample_cone_ref(tid, side, rng, omegaSolid);

    float2 hitXZ; float3 flx;
    if (!trace_light_path_nodiff(om, hitXZ, flx)) return;

    float2 pxSols[4]; float detEyes[4]; float3 eThrus[4];
    uint nFound = find_all_eye_pixels_for_floor(hitXZ, pxSols, detEyes, eThrus);
    if (nFound == 0u) {
        // Only count as unconverged miss if hitXZ lies well inside the visible camera frustum
        float fGate = (g_sceneId == 0u || g_sceneId == 4u) ? 0.50 : 0.80;
        if (abs(hitXZ.x) < fGate * g_floorBounds.y && abs(hitXZ.y) < fGate * g_floorBounds.w) {
            InterlockedAdd(g_diag[6], 1u);
        }
        return;
    }

    float3 power = flx * (omegaSolid / float(nUsed));
    float3 floorAlb = eval_floor_albedo(hitXZ) / PI;
    for (uint k = 0u; k < nFound; ++k) {
        int ix = clamp(int(floor(pxSols[k].x)), 0, int(g_width) - 1);
        int iy = clamp(int(floor(pxSols[k].y)), 0, int(g_height) - 1);
        float3 thru = eThrus[k] * floorAlb;
        float3 contrib = sanitize_and_track(thru * (power / detEyes[k]));
        atomic_add_rgb(uint(iy) * g_width + uint(ix), contrib);
    }
}
