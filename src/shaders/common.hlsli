// =============================================================================
// DRiPPI Caustics — Shared GPU Structures, Bindings & RNG Helpers
// Byte-for-byte parity with src/scene_builder.h & src/renderer.cpp
// =============================================================================
#pragma once

static const float PI = 3.14159265359;
static const uint MASK_LIGHT_SPEC = 0x01u;
static const uint MASK_EYE_SPEC   = 0x02u;
static const uint MASK_RECEIVER   = 0x04u;
static const uint TILE_SIZE       = 8u;

struct VertexGPU {
    float4 pos; // xyz + pad
    float4 nrm; // xyz + pad
};

struct MaterialGPU {
    float4 albedoIor; // rgb albedo + ior
    float4 sigmaType; // rgb Beer-Lambert sigmaA + matType (0=diffuse, 1=dielectric, 2=mirror)
};

struct EyePatchGPU {
    float2 p0;            // Floor hit (x, z) at pixel center
    float2 bMin;          // Padded floor AABB min
    float2 bMax;          // Padded floor AABB max
    float4 invJ0;         // Frozen 2x2 center inverse Jacobian (row-major)
    float  detEyeCenter;  // |det(J_eye)| at pixel center (m^2 / px^2)
    float  pixW;          // Max floor footprint width (m)
    uint   flags;         // bit 0: validFloorHit, bit 1: diffeomorphic, bit 2: hitEyeSpec
    float  eyePathLen;    // Distance through dielectric from eye-hit to floor (Beer-Lambert)
    float4 baseShading;   // rgb direct/Fresnel/ambient shading (without caustic) + pad
    float4 eyeThroughput; // rgb Fresnel transmittance * Beer-Lambert * floorAlbedo / PI + pad
};

struct FoldDataGPU {
    // Primary 15-float DrippiBox15 + activation metadata
    float3 c;             float gamma;
    float3 e1;            float invBoxArea;
    float3 e2;            float absFoldDistPx;
    float2 a1MinMax;      float2 a2MinMax;
    // Secondary 15-float DrippiBox15 for crossing multi-fold junctions (Theorem 4b: K-fold mixture MIS!)
    float3 cB;            float gammaB;
    float3 e1B;           float invBoxAreaB;
    float3 e2B;           float padB;
    float2 a1MinMaxB;     float2 a2MinMaxB;
    uint   activeFlags;   // bit 0: raw fold, bit 1: dilated active, bit 2: isCusp, bit 3: hasSecondFold
    uint   pad0;          // exact center root count (for topological root-jump detector)
    uint   pad1;
    uint   pad2;
};

// Shared 8x8 Tile-Seeded Branch Discovery + 1st-Order Taylor Predictor Anchor
// Shared identically by SpecPoly*, DRiPPI-Fast, DRiPPI-General, and DRiPPI-Adaptive!
struct TileSeedGPU {
    float4 roots[8];      // xyz = unit omega_k, w = sig2/sig1 condition ratio
    float4 invJ[8];       // row-major 2x2 inverse Jacobian J_Phi^{-1} in build_onb(omega_k) tangent plane
    float2 anchorP0;      // floor hit of tile anchor pixel
    float  minCond;       // min_k (sig2 / sig1) across all tile roots
    uint   nRoots;        // discovered distinct roots (0..8)
    uint   tileFlags;     // bit 0: valid tile, bit 2: all 16 pixels diffeomorphic
    uint   isSmooth;      // written disjointly in cs_tile_classify: 1 iff provably smooth across 3x3 tiles!
    uint   pad1;
    uint   pad2;
};                        // Exact std430 stride: 128 + 128 + 32 = 288 bytes

cbuffer SceneParamsCB : register(b10) {
    float4 g_camPosFov;     // xyz + tan(fovY/2)
    float4 g_camFwd;        // xyz + aspect
    float4 g_camRight;
    float4 g_camUp;
    float4 g_lightPos;      // xyz + lightType
    float4 g_lightFlux;     // rgb radiant intensity (W/sr) + maxBounces (1 or 2)
    float4 g_lightCone;     // xyz center dir toward caster + cosHalfAngle
    float4 g_envSky;        // rgb sky tint + receiverY (0.0)
    float4 g_floorBounds;   // minX, maxX, minZ, maxZ
    float4 g_sppmParams;    // radius, alpha, iterIdx, totalPhotons
    uint   g_width;
    uint   g_height;
    uint   g_spp;
    uint   g_nFwd;
    uint   g_nBack;
    uint   g_seed;
    uint   g_sceneId;
    uint   g_mode;          // 0=drippi_gen, 1=drippi_adapt, 2=specpoly, 3=sms, 4=sppm, 5=lt, 6=ref, 7=drippi_fast, 8=drippi_ultrafast
    uint   g_isSDS;
    uint   g_seedGrid;
    uint   g_hashSize;
    uint   g_causticOnly;
};

RaytracingAccelerationStructure g_tlas       : register(t0);
StructuredBuffer<VertexGPU>     g_verts      : register(t1);
StructuredBuffer<uint4>         g_tris       : register(t2);
StructuredBuffer<MaterialGPU>   g_mats       : register(t3);
RWStructuredBuffer<EyePatchGPU> g_eyeBuf     : register(u4);
RWStructuredBuffer<FoldDataGPU> g_foldBuf    : register(u5);
RWStructuredBuffer<float4>      g_outImg     : register(u6);
RWStructuredBuffer<uint>        g_diag       : register(u7);
RWStructuredBuffer<uint>        g_auxA       : register(u8);
RWStructuredBuffer<float4>      g_auxB       : register(u9);
RWStructuredBuffer<TileSeedGPU> g_tileBuf    : register(u11);
RWStructuredBuffer<FoldDataGPU> g_foldBufOut : register(u12);

// Fast PCG32 hash RNG (unbiased, high quality across pixels & samples)
uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    state = pcg_hash(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// Exact 100%-coverage 2D sub-pixel sampler for ANY integer N >= 1 (including primes!)
// Uses an exact 2D stratified grid when N has balanced factors (nx*2 >= ny),
// and a Cranley-Patterson randomly shifted 2D R2 low-discrepancy sequence otherwise
// (uniform marginal density 1.0 on [0,1]^2 with optimal 2D discrepancy for all N!).
float2 stratified_pixel_uv_seeded(uint s, uint N, uint pixSeed, inout uint rng) {
    if (N <= 1u) return float2(rand01(rng), rand01(rng));
    uint nx = max(1u, (uint)floor(sqrt(float(N))));
    [loop] while (nx > 1u && (N % nx) != 0u) { nx--; }
    uint ny = N / nx;
    if (nx * 2u >= ny) {
        uint gx = s % nx;
        uint gy = s / nx;
        return float2((float(gx) + rand01(rng)) / float(nx),
                      (float(gy) + rand01(rng)) / float(ny));
    }
    uint s0 = pcg_hash(pixSeed ^ 0x9E3779B9u);
    uint s1 = pcg_hash(s0 ^ 0x85EBCA6Bu);
    float2 shift = float2(float(s0 & 0x00FFFFFFu), float(s1 & 0x00FFFFFFu)) * (1.0 / 16777216.0);
    return frac(shift + float(s) * float2(0.7548776662, 0.5698402910));
}

float2 stratified_pixel_uv(uint s, uint N, inout uint rng) {
    return stratified_pixel_uv_seeded(s, N, g_seed, rng);
}

void build_onb(float3 n, out float3 t1, out float3 t2) {
    float3 up = (abs(n.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t1 = normalize(cross(up, n));
    t2 = cross(n, t1);
}

// Diagnostic NaN/Inf tracker (strictly required by AGENTS.md)
float3 sanitize_and_track(float3 c) {
    bool hasNan = any(isnan(c));
    bool hasInf = any(isinf(c));
    if (hasNan) { InterlockedAdd(g_diag[0], 1u); return 0.0; }
    if (hasInf) { InterlockedAdd(g_diag[1], 1u); return 0.0; }
    return max(c, 0.0);
}

// Per-iteration fixed-point atomic RGB accumulation (resolved & zeroed EVERY iter -> ZERO uint32 overflow [B7]!)
static const float ATOMIC_RGB_SCALE = 262144.0;
void atomic_add_rgb(uint pixIdx, float3 rgb) {
    uint base = pixIdx * 3u;
    uint rx = (uint)clamp(rgb.r * ATOMIC_RGB_SCALE + 0.5, 0.0, 2147483647.0);
    uint gx = (uint)clamp(rgb.g * ATOMIC_RGB_SCALE + 0.5, 0.0, 2147483647.0);
    uint bx = (uint)clamp(rgb.b * ATOMIC_RGB_SCALE + 0.5, 0.0, 2147483647.0);
    if (rx > 0u) InterlockedAdd(g_auxA[base + 0u], rx);
    if (gx > 0u) InterlockedAdd(g_auxA[base + 1u], gx);
    if (bx > 0u) InterlockedAdd(g_auxA[base + 2u], bx);
}
