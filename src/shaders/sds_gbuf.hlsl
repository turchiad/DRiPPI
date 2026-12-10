// =============================================================================
// Pass 0: Primary Eye-Side G-Buffer & Per-Pixel DrippiEyePatch Builder
// Traces pixel center + 4 pixel corners via VK_KHR_ray_query through S_eye
// to build exact DrippiEyePatch (with 4-corner signed-Jacobian diffeomorphism
// guard from Theorem 12b!) + beautiful base direct/Fresnel/ambient shading.
// =============================================================================
#include "scene_optics.hlsli"

[numthreads(8, 8, 1)]
void cs_eye_gbuf(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    float2 pixBase = float2(dtid.x, dtid.y);
    float2 pxC = pixBase + 0.5;

    EyePatchGPU ep;
    ep.p0 = 0.0; ep.bMin = 0.0; ep.bMax = 0.0;
    ep.invJ0 = 0.0; ep.detEyeCenter = 0.0; ep.pixW = 0.0;
    ep.flags = 0u; ep.eyePathLen = 0.0;
    ep.baseShading = (g_causticOnly != 0u) ? float4(0.0, 0.0, 0.0, 0.0) : float4(g_envSky.rgb * 0.25, 0.0);
    ep.eyeThroughput = 0.0;

    float2 xC, Je_x, Je_y;
    float detE, sDetC, eLen;
    float3 eThru, skySpec;
    bool hitSpec;
    bool okC = scene_eye_ray_to_receiver_full(pxC, xC, detE, sDetC, Je_x, Je_y, eLen, eThru, skySpec, hitSpec);
    if (!okC) {
        if (g_causticOnly == 0u) {
            // Check if camera ray hit the light-side object directly (e.g. seeing the gold ring or crystal itself!)
            float3 orig, d, dd1, dd2;
            generate_camera_ray(pxC, orig, d, dd1, dd2);
            TriHit hObj = trace_tlas(orig, d, 1e-4, 20.0, MASK_LIGHT_SPEC | MASK_RECEIVER);
            if (hObj.hit) {
                MaterialGPU mat = g_mats[hObj.matId];
                float3 n = (dot(d, hObj.nrm) < 0.0) ? hObj.nrm : -hObj.nrm;
                float3 lDir = normalize(g_lightPos.xyz - hObj.pos);
                float ndl = saturate(dot(n, lDir));
                float3 col = (mat.sigmaType.w < 0.5)
                    ? eval_floor_albedo(hObj.pos.xz) * (0.14 + 0.35 * ndl)
                    : mat.albedoIor.rgb * (0.20 + 0.80 * pow(saturate(dot(reflect(d, n), lDir)), 24.0));
                ep.baseShading = float4(col, 0.0);
            }
        }
        g_eyeBuf[idx] = ep;
        return;
    }

    // 4-Corner Signed-Jacobian Diffeomorphism Guard (Theorem 12b: sign change => eye-side fold!)
    float2 bMin = xC, bMax = xC;
    bool diffOk = true;
    float sRef = (sDetC >= 0.0) ? 1.0 : -1.0;
    const float2 offsets[4] = { float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0) };
    [unroll] for (uint c = 0u; c < 4u; ++c) {
        float2 xc, jx, jy; float de, sd, el; float3 et, ss; bool hs;
        if (!scene_eye_ray_to_receiver_full(pixBase + offsets[c], xc, de, sd, jx, jy, el, et, ss, hs)) {
            diffOk = false;
        } else {
            if (sd * sRef <= 0.0) diffOk = false; // Eye-side caustic fold straddles pixel!
            bMin = min(bMin, xc);
            bMax = max(bMax, xc);
        }
    }
    if (!diffOk) InterlockedAdd(g_diag[5], 1u);

    float2 span = bMax - bMin;
    float pixW = max(max(span.x, span.y), sqrt(max(1e-12, detE)));
    float pad = 0.65 * pixW;

    // Invert 2x2 center eye Jacobian [Je_x, Je_y]
    float invSD = (abs(sDetC) > 1e-16) ? (1.0 / sDetC) : 0.0;
    float4 invJ0 = float4(Je_y.y, -Je_y.x, -Je_x.y, Je_x.x) * invSD;

    // Base shading (subtle ambient + Fresnel sky/sun glint on water; caustic added by integrators!)
    float3 albedo = eval_floor_albedo(xC);
    float3 ambient = albedo * ((g_sceneId == 0u || g_sceneId == 4u)
        ? float3(0.11, 0.17, 0.21)   // Rich underwater ambient fill
        : float3(0.055, 0.055, 0.06));
    float3 baseCol = (g_causticOnly != 0u) ? float3(0.0, 0.0, 0.0) : (skySpec + eThru * ambient);

    ep.p0            = xC;
    ep.bMin          = bMin - pad;
    ep.bMax          = bMax + pad;
    ep.invJ0         = invJ0;
    ep.detEyeCenter  = detE;
    ep.pixW          = pixW;
    ep.flags         = 1u | (diffOk ? 2u : 0u) | (hitSpec ? 4u : 0u);
    ep.eyePathLen    = eLen;
    ep.baseShading   = float4(baseCol, 0.0);
    ep.eyeThroughput = float4(eThru * (albedo / PI), 0.0);
    g_eyeBuf[idx] = ep;
}

// Lightweight 1-ray primary G-buffer for methods that do not need DRiPPI's 4-corner EyePatch (SMS, SPPM, LT)
[numthreads(8, 8, 1)]
void cs_eye_gbuf_simple(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    float2 pxC = float2(dtid.x, dtid.y) + 0.5;

    EyePatchGPU ep;
    ep.p0 = 0.0; ep.bMin = 0.0; ep.bMax = 0.0;
    ep.invJ0 = 0.0; ep.detEyeCenter = 0.0; ep.pixW = 0.0;
    ep.flags = 0u; ep.eyePathLen = 0.0;
    ep.baseShading = (g_causticOnly != 0u) ? float4(0.0, 0.0, 0.0, 0.0) : float4(g_envSky.rgb * 0.25, 0.0);
    ep.eyeThroughput = 0.0;

    float2 xC; float3 eThru, skySpec;
    if (!scene_eye_ray_to_receiver_nodiff(pxC, xC, eThru, skySpec)) {
        if (g_causticOnly == 0u) {
            float3 orig, d, dd1, dd2;
            generate_camera_ray(pxC, orig, d, dd1, dd2);
            TriHit hObj = trace_tlas(orig, d, 1e-4, 20.0, MASK_LIGHT_SPEC | MASK_RECEIVER);
            if (hObj.hit) {
                MaterialGPU mat = g_mats[hObj.matId];
                float3 n = (dot(d, hObj.nrm) < 0.0) ? hObj.nrm : -hObj.nrm;
                float3 lDir = normalize(g_lightPos.xyz - hObj.pos);
                float ndl = saturate(dot(n, lDir));
                float3 col = (mat.sigmaType.w < 0.5)
                    ? eval_floor_albedo(hObj.pos.xz) * (0.14 + 0.35 * ndl)
                    : mat.albedoIor.rgb * (0.20 + 0.80 * pow(saturate(dot(reflect(d, n), lDir)), 24.0));
                ep.baseShading = float4(col, 0.0);
            }
        }
        g_eyeBuf[idx] = ep;
        return;
    }

    float3 albedo = eval_floor_albedo(xC);
    float3 ambient = albedo * ((g_sceneId == 0u || g_sceneId == 4u)
        ? float3(0.11, 0.17, 0.21)
        : float3(0.055, 0.055, 0.06));
    float3 baseCol = (g_causticOnly != 0u) ? float3(0.0, 0.0, 0.0) : (skySpec + eThru * ambient);
    ep.p0            = xC;
    ep.flags         = 1u;
    ep.baseShading   = float4(baseCol, 0.0);
    ep.eyeThroughput = float4(eThru * (albedo / PI), 0.0);
    g_eyeBuf[idx] = ep;
}
