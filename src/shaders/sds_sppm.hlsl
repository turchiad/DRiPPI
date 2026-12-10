// Baseline: World-Space Stochastic Progressive Photon Mapping (SPPM)
// 2D-stratified tight-cone photon emission, lock-free spatial hash grid (1-based
// uint linked lists), progressive radius contraction, and Epanechnikov gather.
#include "scene_optics.hlsli"

uint sppm_hash_cell(int2 c) {
    uint h = (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u);
    return h & (g_hashSize - 1u);
}

float3 sample_light_cone_strat(uint tid, uint side, inout uint rng, out float omegaSolid) {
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
void cs_sppm_clear(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx <= g_hashSize) {
        g_auxA[idx] = 0u;
    }
}

[numthreads(256, 1, 1)]
void cs_sppm_splat(uint3 dtid : SV_DispatchThreadID) {
    uint nPhotons = (uint)(g_sppmParams.w + 0.5);
    uint side = max(1u, (uint)floor(sqrt(float(nPhotons))));
    uint nUsed = side * side;
    uint tid = dtid.x;
    if (tid >= nUsed) return;

    uint iter = (uint)(g_sppmParams.z + 0.5);
    uint rng = pcg_hash(tid ^ ((g_seed + iter * 9973u) * 1664525u + 1013904223u));
    float omegaSolid;
    float3 om = sample_light_cone_strat(tid, side, rng, omegaSolid);

    float2 hitXZ; float3 flx;
    if (!trace_light_path_nodiff(om, hitXZ, flx)) return;

    float radius = g_sppmParams.x;
    int2 cell = int2(floor(hitXZ / max(1e-5, radius)));
    uint hIdx = sppm_hash_cell(cell);

    uint pIdx = tid;
    uint oldHead;
    InterlockedExchange(g_auxA[hIdx], pIdx + 1u, oldHead);
    g_auxA[g_hashSize + 1u + pIdx] = oldHead;

    float3 power = flx * (omegaSolid / float(nUsed));
    g_auxB[pIdx * 2u + 0u] = float4(hitXZ.x, hitXZ.y, 0.0, 0.0);
    g_auxB[pIdx * 2u + 1u] = float4(power, 0.0);
}

[numthreads(8, 8, 1)]
void cs_sppm_gather(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint idx = dtid.y * g_width + dtid.x;
    EyePatchGPU ep = g_eyeBuf[idx];
    uint iter = (uint)(g_sppmParams.z + 0.5);

    if ((ep.flags & 1u) == 0u) {
        if (iter == 0u) g_outImg[idx] = float4(ep.baseShading.rgb, 1.0);
        return;
    }

    uint rng = pcg_hash(idx ^ ((g_seed + iter * 7919u) * 1664525u + 1013904223u));
    float2 px = float2(dtid.x, dtid.y) + float2(rand01(rng), rand01(rng));
    float2 x0; float3 eThru, sSp;
    float3 caustic = 0.0;
    if (scene_eye_ray_to_receiver_nodiff(px, x0, eThru, sSp)) {
        float3 thru = eThru * (eval_floor_albedo(x0) / PI);
        float radius = g_sppmParams.x;
        float r2 = radius * radius;
        int2 baseCell = int2(floor(x0 / max(1e-5, radius)));
        float3 fluxSum = 0.0;

        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                uint hIdx = sppm_hash_cell(baseCell + int2(dx, dy));
                uint node = g_auxA[hIdx];
                uint guard = 0u;
                [loop] while (node != 0u && guard < 65536u) {
                    uint pIdx = node - 1u;
                    float4 p0 = g_auxB[pIdx * 2u + 0u];
                    float2 dpos = p0.xy - x0;
                    float dist2 = dot(dpos, dpos);
                    if (dist2 <= r2) {
                        // Epanechnikov kernel 2 * (1 - d^2 / r^2) / (PI * r^2)
                        float w = 2.0 * (1.0 - dist2 / r2);
                        fluxSum += w * g_auxB[pIdx * 2u + 1u].rgb;
                    }
                    node = g_auxA[g_hashSize + 1u + pIdx];
                    guard++;
                }
                if (node != 0u) InterlockedAdd(g_diag[7], 1u);
            }
        }
        float3 irrad = fluxSum / (PI * r2);
        caustic = sanitize_and_track(thru * irrad);
    }

    float3 sampleCol = (g_causticOnly != 0u) ? caustic : (ep.baseShading.rgb + caustic);

    if (iter == 0u) {
        g_outImg[idx] = float4(sampleCol, 1.0);
    } else {
        float3 prev = g_outImg[idx].rgb;
        float wNew = 1.0 / float(iter + 1u);
        g_outImg[idx] = float4(lerp(prev, sampleCol, wNew), 1.0);
    }
}
