// =============================================================================
// Baseline: Specular Manifold Sampling (SMS, Zeltner et al. SIGGRAPH 2020)
// Unbiased stochastic single-seed Newton (16 iters + backtracking)
// + geometric Bernoulli 1/P_basin trials (cap=128, truncations logged in g_diag[4])
// + 2D-stratified/R2 sub-pixel sampling and chord-distance root deduplication.
// =============================================================================
#include "scene_optics.hlsli"

float3 sample_random_seed_omega(float2 x0, inout uint rng) {
    float u = rand01(rng), v = rand01(rng);
    if (g_sceneId == 0u || g_sceneId == 4u) {
        float3 directWater = lerp(g_lightPos.xyz, float3(x0.x, 0.0, x0.y),
                                  (g_lightPos.y - 1.60) / max(0.1, g_lightPos.y));
        float3 pt = directWater + float3((u - 0.5) * 1.50, 0.0, (v - 0.5) * 1.50);
        return normalize(pt - g_lightPos.xyz);
    }
    return generate_seed_omega(0u, 0u, 1u, float2(u, v));
}

[numthreads(8, 8, 1)]
void cs_sms(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];
    if ((ep.flags & 1u) == 0u) {
        g_outImg[idx] = float4(ep.baseShading.rgb, 1.0);
        return;
    }

    uint rng = pcg_hash(idx ^ (g_seed * 1664525u + 1013904223u));
    float2 pixBase = float2(dtid.x, dtid.y);
    uint N = max(1u, g_spp);
    float3 acc = 0.0;

    [loop] for (uint s = 0u; s < N; ++s) {
        float2 px = pixBase + stratified_pixel_uv_seeded(s, N, idx ^ g_seed, rng);
        float2 x0; float3 eThru, sSp;
        if (!scene_eye_ray_to_receiver_nodiff(px, x0, eThru, sSp)) continue;

        // 1. Primary stochastic seed solve (16 iters + backtracking matching SpecPoly*)
        float3 seed0 = sample_random_seed_omega(x0, rng);
        float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
        if (!solve_omega_newton(seed0, x0, 16u, sol, dL, flx, J1, J2, bHit)) continue;
        if (dL <= 1e-12) continue;

        // 2. Geometric Bernoulli estimator for 1 / P_basin (cap=128, truncations logged in g_diag[4])
        const uint SMS_CAP = 128u;
        uint kTrials = 1u;
        bool matched = false;
        [loop] for (uint t = 1u; t < SMS_CAP; ++t) {
            float3 seedT = sample_random_seed_omega(x0, rng);
            float3 solT; float dLT; float3 flxT; float2 j1t, j2t, bht;
            if (solve_omega_newton(seedT, x0, 16u, solT, dLT, flxT, j1t, j2t, bht)) {
                if (omega_roots_equal(solT, sol)) { matched = true; break; }
            }
            kTrials++;
        }
        if (!matched) InterlockedAdd(g_diag[4], 1u);

        float3 thru = eThru * (eval_floor_albedo(x0) / PI);
        acc += thru * (flx / dL) * float(kTrials);
    }

    float3 caustic = sanitize_and_track(acc / float(N));
    float3 finalCol = (g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic);
    g_outImg[idx] = float4(finalCol, 1.0);
}
