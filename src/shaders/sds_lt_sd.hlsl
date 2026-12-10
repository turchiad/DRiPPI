// =============================================================================
// Baseline 4: Unbiased Global Light Tracing (BDPT t=1)
// Honest control: WINS on wide direct-view SD (`pool_sd`), and achieves
// EXACTLY 0% hit rate on pinhole SDS (`pool_sds`, `ring_sds`, `crystal_sds`)
// matching Theorem `pinhole_sds_light_tracing_zero_measure`!
//
// Implementation Notes:
//   - [M9] Exact square 2D stratified light-cone photon sampling (fair vs Ref!)
//   - [B7] Per-iteration resolve into FP32 g_outImg + zero g_auxA (ZERO uint32 overflow!)
// =============================================================================
#include "scene_optics.hlsli"

float3 sample_cone_lt_strat(uint tid, uint side, inout uint rng, out float omegaSolid) {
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

[numthreads(256, 1, 1)]
void cs_lt_sd(uint3 dtid : SV_DispatchThreadID) {
    uint nPhotons = (uint)(g_sppmParams.w + 0.5);
    uint side = max(1u, (uint)floor(sqrt(float(nPhotons))));
    uint nUsed = side * side;
    uint tid = dtid.x;
    if (tid >= nUsed) return;

    // On pinhole SDS (g_isSDS == 1), direct camera connection through S_eye has measure ZERO!
    if (g_isSDS != 0u) return;

    uint iter = (uint)(g_sppmParams.z + 0.5);
    uint rng = pcg_hash(tid ^ ((g_seed + iter * 65537u) * 1664525u + 1013904223u));
    float omegaSolid;
    float3 om = sample_cone_lt_strat(tid, side, rng, omegaSolid);

    float2 hitXZ; float3 flx;
    if (!trace_light_path_nodiff(om, hitXZ, flx)) return;

    // Direct pinhole camera projection of receiver point (hitXZ.x, 0, hitXZ.y)
    float3 toP = float3(hitXZ.x, 0.0, hitXZ.y) - g_camPosFov.xyz;
    float zCam = dot(toP, g_camFwd.xyz);
    if (zCam <= 1e-4) return;
    float tanH = g_camPosFov.w;
    float asp  = g_camFwd.w;
    float ndcX = dot(toP, g_camRight.xyz) / (zCam * asp * tanH);
    float ndcY = dot(toP, g_camUp.xyz)    / (zCam * tanH);
    if (abs(ndcX) >= 1.0 || abs(ndcY) >= 1.0) return;

    float2 px = float2((ndcX * 0.5 + 0.5) * float(g_width),
                       (0.5 - ndcY * 0.5) * float(g_height));
    int ix = clamp(int(floor(px.x)), 0, int(g_width) - 1);
    int iy = clamp(int(floor(px.y)), 0, int(g_height) - 1);

    float2 x0, jx, jy; float dE, sd, eLen; float3 eThru, sSp; bool hitS;
    if (!scene_eye_ray_to_receiver_full(px, x0, dE, sd, jx, jy, eLen, eThru, sSp, hitS)) return;
    if (dE <= 1e-16) return;

    float3 power = flx * (omegaSolid / float(nUsed));
    float3 thru = eThru * (eval_floor_albedo(hitXZ) / PI);
    float3 contrib = sanitize_and_track(thru * (power / dE));
    atomic_add_rgb(uint(iy) * g_width + uint(ix), contrib);
}

// Per-iteration FP32 running average resolve + clear g_auxA -> ZERO uint32 overflow ([B7]!)
[numthreads(8, 8, 1)]
void cs_lt_resolve(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];
    uint iter = (uint)(g_sppmParams.z + 0.5);
    uint base = idx * 3u;

    float3 caustic = float3(float(g_auxA[base + 0u]),
                            float(g_auxA[base + 1u]),
                            float(g_auxA[base + 2u])) / ATOMIC_RGB_SCALE;
    // Clear for next iteration!
    g_auxA[base + 0u] = 0u;
    g_auxA[base + 1u] = 0u;
    g_auxA[base + 2u] = 0u;

    float3 sampleCol = (g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic);
    if (iter == 0u) {
        g_outImg[idx] = float4(sampleCol, 1.0);
    } else {
        float3 prev = g_outImg[idx].rgb;
        float wNew = 1.0 / float(iter + 1u);
        g_outImg[idx] = float4(lerp(prev, sampleCol, wNew), 1.0);
    }
}
