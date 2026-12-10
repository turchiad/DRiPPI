// Baseline: Deterministic Multi-Root Backward Proxy (SpecPoly* variance regime)
// Uses 2D-stratified/R2 sub-pixel sampling with 8x8 tile-assisted Taylor warm-start
// and deterministic GxG multi-start backtracking Newton fallback.
#include "scene_optics.hlsli"

[numthreads(8, 8, 1)]
void cs_specpoly(uint3 dtid : SV_DispatchThreadID) {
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

        float3 roots[8]; float dets[8]; float3 fluxes[8];
        uint nRoots = find_roots_tile_assisted(dtid.xy, x0, roots, dets, fluxes);
        float3 thru = eThru * (eval_floor_albedo(x0) / PI);
        for (uint r = 0u; r < nRoots; ++r) {
            if (dets[r] > 1e-12) {
                acc += thru * (fluxes[r] / dets[r]);
            }
        }
    }

    float3 caustic = sanitize_and_track(acc / float(N));
    float3 finalCol = (g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic);
    g_outImg[idx] = float4(finalCol, 1.0);
}
