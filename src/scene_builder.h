#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Float3 { float x, y, z; };
struct Float4 { float x, y, z, w; };
struct Uint4  { uint32_t x, y, z, w; };

struct VertexGPU {
    Float4 pos; // xyz + pad
    Float4 nrm; // xyz + pad
};

struct MaterialGPU {
    Float4 albedoIor;  // rgb albedo + ior
    Float4 sigmaType;  // rgb Beer-Lambert sigmaA + matType (0=diffuse, 1=dielectric, 2=mirror)
};

// Shared ConstantBuffer (Binding 10) — exact match to HLSL SceneParams!
struct SceneParamsGPU {
    Float4 camPosFov;      // xyz + tan(fovY/2)
    Float4 camFwd;         // xyz + aspect
    Float4 camRight;       // xyz + pad
    Float4 camUp;          // xyz + pad
    Float4 lightPos;       // xyz + lightType (0=point)
    Float4 lightFlux;      // rgb radiant intensity (W/sr) + maxBounces (1 or 2)
    Float4 lightCone;      // xyz center dir toward caster + cosHalfAngle (for forward refs/SPPM/LT)
    Float4 envSky;         // rgb sky tint + receiverY (0.0)
    Float4 floorBounds;    // minX, maxX, minZ, maxZ
    Float4 sppmParams;     // radius, alpha, iterIdx, totalPhotons
    uint32_t width;
    uint32_t height;
    uint32_t spp;          // total samples/pixel (or backward SPP)
    uint32_t nFwd;         // forward DRiPPI samples (m1*m1)
    uint32_t nBack;        // defensive backward MIS samples
    uint32_t seed;
    uint32_t sceneId;      // 0=pool_sds, 1=ring_sds, 2=crystal_sds, 3=crystal_c0, 4=pool_sd
    uint32_t mode;         // 0=drippi_gen, 1=drippi_adapt, 2=specpoly, 3=sms, 4=sppm, 5=lt, 6=ref
    uint32_t isSDS;        // 1=SDS (has eye-side specular), 0=direct SD
    uint32_t seedGrid;     // deterministic multi-seed count per axis for SpecPoly/DRiPPI
    uint32_t hashSize;     // SPPM spatial hash table size
    uint32_t causticOnly;  // 0=full shaded beauty, 1=caustic-only linear diagnostic
};

struct MeshChunk {
    std::string           name;
    uint32_t              vertOffset = 0;
    uint32_t              vertCount  = 0;
    uint32_t              triOffset  = 0;
    uint32_t              triCount   = 0;
    uint32_t              mask       = 0xFFu; // 0x01=lightSpec, 0x02=eyeSpec, 0x04=receiver
};

struct SceneData {
    std::string               name;
    std::vector<VertexGPU>    verts;
    std::vector<Uint4>        tris;     // (i0, i1, i2, matId) — indices are GLOBAL into verts!
    std::vector<uint32_t>     localIdx; // per-chunk local triangle indices for BLAS build
    std::vector<MaterialGPU>  mats;
    std::vector<MeshChunk>    chunks;
    SceneParamsGPU            params{};
};

SceneData buildScene(const std::string& sceneName, uint32_t width, uint32_t height);
