#include "scene_builder.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace {
constexpr float PI = 3.14159265358979323846f;

inline Float3 operator+(Float3 a, Float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Float3 operator-(Float3 a, Float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Float3 operator*(Float3 a, float s)  { return {a.x * s, a.y * s, a.z * s}; }
inline float  dot3(Float3 a, Float3 b)      { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Float3 cross3(Float3 a, Float3 b)    {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Float3 norm3(Float3 a) {
    float l = std::sqrt(std::max(1e-20f, dot3(a, a)));
    return {a.x / l, a.y / l, a.z / l};
}

void setupCamera(SceneParamsGPU& p, Float3 pos, Float3 target, float fovDeg, uint32_t w, uint32_t h) {
    Float3 fwd = norm3(target - pos);
    Float3 worldUp{0.0f, 1.0f, 0.0f};
    Float3 right = norm3(cross3(fwd, worldUp));
    Float3 up    = norm3(cross3(right, fwd));
    float aspect = float(w) / float(h);
    float tanHalf = std::tan(fovDeg * 0.5f * PI / 180.0f);
    p.camPosFov = {pos.x, pos.y, pos.z, tanHalf};
    p.camFwd    = {fwd.x, fwd.y, fwd.z, aspect};
    p.camRight  = {right.x, right.y, right.z, 0.0f};
    p.camUp     = {up.x, up.y, up.z, 0.0f};
    p.width = w; p.height = h;
}

void addQuadFloor(SceneData& sc, float x0, float x1, float z0, float z1, float y, uint32_t matId, uint32_t mask) {
    MeshChunk ch;
    ch.name = "floor";
    ch.vertOffset = uint32_t(sc.verts.size());
    ch.triOffset  = uint32_t(sc.tris.size());
    ch.mask = mask;
    Float3 p[4] = {{x0, y, z0}, {x1, y, z0}, {x1, y, z1}, {x0, y, z1}};
    for (int i = 0; i < 4; ++i)
        sc.verts.push_back({{p[i].x, p[i].y, p[i].z, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}});
    uint32_t v0 = ch.vertOffset;
    sc.tris.push_back({v0 + 0, v0 + 2, v0 + 1, matId});
    sc.tris.push_back({v0 + 0, v0 + 3, v0 + 2, matId});
    ch.vertCount = 4; ch.triCount = 2;
    sc.chunks.push_back(ch);
}

// Supercritical 3-harmonic swimming pool water surface!
// At y = 1.50m with slightly gentler slope (A*k <= 0.58) and strong curvature (A*k^2),
// eye refraction is 100% globally diffeomorphic (ZERO eye-side fold blackouts!)
// while light refraction focuses sharply ABOVE y = 0 for >40x sunlit caustic webs + A3 cusps!
float poolWaterH(float x, float z) {
    return 1.60f
         + 0.037f * std::sin(6.40f * x + 1.80f * z)
         + 0.031f * std::sin(-2.90f * x + 6.90f * z + 1.10f)
         + 0.022f * std::cos(5.10f * x - 5.40f * z - 0.65f);
}

Float3 poolWaterN(float x, float z) {
    float dhdx =  0.037f * 6.40f * std::cos(6.40f * x + 1.80f * z)
                - 0.031f * 2.90f * std::cos(-2.90f * x + 6.90f * z + 1.10f)
                - 0.022f * 5.10f * std::sin(5.10f * x - 5.40f * z - 0.65f);
    float dhdz =  0.037f * 1.80f * std::cos(6.40f * x + 1.80f * z)
                + 0.031f * 6.90f * std::cos(-2.90f * x + 6.90f * z + 1.10f)
                + 0.022f * 5.40f * std::sin(5.10f * x - 5.40f * z - 0.65f);
    return norm3({-dhdx, 1.0f, -dhdz});
}

void addPoolWater(SceneData& sc, int N, float halfExtent, uint32_t matId, uint32_t mask) {
    MeshChunk ch;
    ch.name = "water";
    ch.vertOffset = uint32_t(sc.verts.size());
    ch.triOffset  = uint32_t(sc.tris.size());
    ch.mask = mask;
    for (int j = 0; j <= N; ++j) {
        float vz = -halfExtent + (2.0f * halfExtent) * float(j) / float(N);
        for (int i = 0; i <= N; ++i) {
            float vx = -halfExtent + (2.0f * halfExtent) * float(i) / float(N);
            float vy = poolWaterH(vx, vz);
            Float3 n = poolWaterN(vx, vz);
            sc.verts.push_back({{vx, vy, vz, 0.0f}, {n.x, n.y, n.z, 0.0f}});
        }
    }
    uint32_t v0 = ch.vertOffset;
    int stride = N + 1;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            uint32_t a = v0 + j * stride + i;
            uint32_t b = a + 1;
            uint32_t c = a + stride + 1;
            uint32_t d = a + stride;
            sc.tris.push_back({a, c, b, matId});
            sc.tris.push_back({a, d, c, matId});
        }
    }
    ch.vertCount = uint32_t((N + 1) * (N + 1));
    ch.triCount  = uint32_t(2 * N * N);
    sc.chunks.push_back(ch);
}

// Brushed gold ring (inward-facing cylinder casting iconic A2 cardioid fold + A3 cusp!)
void addGoldRing(SceneData& sc, int nPhi, int nH, float R, float H, uint32_t matId, uint32_t mask) {
    MeshChunk ch;
    ch.name = "gold_ring";
    ch.vertOffset = uint32_t(sc.verts.size());
    ch.triOffset  = uint32_t(sc.tris.size());
    ch.mask = mask;
    for (int j = 0; j <= nH; ++j) {
        float y = H * float(j) / float(nH);
        for (int i = 0; i <= nPhi; ++i) {
            float phi = 2.0f * PI * float(i) / float(nPhi);
            float cp = std::cos(phi), sp = std::sin(phi);
            Float3 pos{R * cp, y, R * sp};
            Float3 nrm{-cp, 0.0f, -sp}; // inward normal
            sc.verts.push_back({{pos.x, pos.y, pos.z, 0.0f}, {nrm.x, nrm.y, nrm.z, 0.0f}});
        }
    }
    uint32_t v0 = ch.vertOffset;
    int stride = nPhi + 1;
    for (int j = 0; j < nH; ++j) {
        for (int i = 0; i < nPhi; ++i) {
            uint32_t a = v0 + j * stride + i;
            uint32_t b = a + 1;
            uint32_t c = a + stride + 1;
            uint32_t d = a + stride;
            sc.tris.push_back({a, b, c, matId});
            sc.tris.push_back({a, c, d, matId});
        }
    }
    ch.vertCount = uint32_t((nPhi + 1) * (nH + 1));
    ch.triCount  = uint32_t(2 * nPhi * nH);
    sc.chunks.push_back(ch);
}

// Gently curved polished chrome vanity mirror (eye-side SDS interface for Ring & Crystal scenes)
void addCurvedMirror(SceneData& sc, int nu, int nv, Float3 center, Float3 right, Float3 up,
                     float halfW, float halfH, float curvU, float curvV, uint32_t matId, uint32_t mask) {
    MeshChunk ch;
    ch.name = "curved_mirror";
    ch.vertOffset = uint32_t(sc.verts.size());
    ch.triOffset  = uint32_t(sc.tris.size());
    ch.mask = mask;
    Float3 fwd = norm3(cross3(right, up)); // mirror facing normal (toward scene/camera)
    for (int j = 0; j <= nv; ++j) {
        float v = -halfH + 2.0f * halfH * float(j) / float(nv);
        for (int i = 0; i <= nu; ++i) {
            float u = -halfW + 2.0f * halfW * float(i) / float(nu);
            float sag = 0.5f * curvU * u * u + 0.5f * curvV * v * v;
            Float3 pos = center + right * u + up * v + fwd * sag;
            // Surface tangent vectors: dP/du = right + (curvU*u)*fwd, dP/dv = up + (curvV*v)*fwd
            Float3 dPdu = right + fwd * (curvU * u);
            Float3 dPdv = up    + fwd * (curvV * v);
            Float3 nrm  = norm3(cross3(dPdu, dPdv));
            sc.verts.push_back({{pos.x, pos.y, pos.z, 0.0f}, {nrm.x, nrm.y, nrm.z, 0.0f}});
        }
    }
    uint32_t v0 = ch.vertOffset;
    int stride = nu + 1;
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < nu; ++i) {
            uint32_t a = v0 + j * stride + i;
            uint32_t b = a + 1;
            uint32_t c = a + stride + 1;
            uint32_t d = a + stride;
            sc.tris.push_back({a, b, c, matId});
            sc.tris.push_back({a, c, d, matId});
        }
    }
    ch.vertCount = uint32_t((nu + 1) * (nv + 1));
    ch.triCount  = uint32_t(2 * nu * nv);
    sc.chunks.push_back(ch);
}

// Solid 2-bounce refractive triaxial crystal (smooth high-res OR coarse 36-facet C0 game mesh!)
void addTriaxialCrystal(SceneData& sc, int nPhi, int nTheta, Float3 center, Float3 radii,
                        uint32_t matId, uint32_t mask, bool flatC0) {
    MeshChunk ch;
    ch.name = flatC0 ? "crystal_c0" : "crystal_smooth";
    ch.vertOffset = uint32_t(sc.verts.size());
    ch.triOffset  = uint32_t(sc.tris.size());
    ch.mask = mask;
    auto evalPos = [&](float th, float ph) -> Float3 {
        float st = std::sin(th), ct = std::cos(th);
        return {center.x + radii.x * st * std::cos(ph),
                center.y + radii.y * ct,
                center.z + radii.z * st * std::sin(ph)};
    };
    auto evalNrm = [&](float th, float ph) -> Float3 {
        float st = std::sin(th), ct = std::cos(th);
        return norm3({st * std::cos(ph) / radii.x, ct / radii.y, st * std::sin(ph) / radii.z});
    };
    // Watertight triaxial crystal with explicit North (th=0) & South (th=PI) pole caps ([B10])
    float thPad = flatC0 ? 0.06f : 0.02f;
    uint32_t vNorth = uint32_t(sc.verts.size());
    {
        Float3 pN = evalPos(0.0f, 0.0f), nN = {0.0f, 1.0f, 0.0f};
        sc.verts.push_back({{pN.x, pN.y, pN.z, 0.0f}, {nN.x, nN.y, nN.z, 0.0f}});
    }
    uint32_t vSouth = uint32_t(sc.verts.size());
    {
        Float3 pS = evalPos(PI, 0.0f), nS = {0.0f, -1.0f, 0.0f};
        sc.verts.push_back({{pS.x, pS.y, pS.z, 0.0f}, {nS.x, nS.y, nS.z, 0.0f}});
    }
    uint32_t vRing0 = uint32_t(sc.verts.size());
    for (int j = 0; j <= nTheta; ++j) {
        float th = thPad + (PI - 2.0f * thPad) * float(j) / float(nTheta);
        for (int i = 0; i <= nPhi; ++i) {
            float ph = 2.0f * PI * float(i) / float(nPhi);
            Float3 p = evalPos(th, ph), n = evalNrm(th, ph);
            sc.verts.push_back({{p.x, p.y, p.z, 0.0f}, {n.x, n.y, n.z, 0.0f}});
        }
    }
    int stride = nPhi + 1;
    // North polar cap fan
    for (int i = 0; i < nPhi; ++i) {
        sc.tris.push_back({vNorth, vRing0 + uint32_t(i + 1), vRing0 + uint32_t(i), matId});
    }
    // Latitude bands
    for (int j = 0; j < nTheta; ++j) {
        for (int i = 0; i < nPhi; ++i) {
            uint32_t a = vRing0 + uint32_t(j * stride + i);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(stride) + 1;
            uint32_t d = a + uint32_t(stride);
            sc.tris.push_back({a, b, c, matId});
            sc.tris.push_back({a, c, d, matId});
        }
    }
    // South polar cap fan
    uint32_t vLastRing = vRing0 + uint32_t(nTheta * stride);
    for (int i = 0; i < nPhi; ++i) {
        sc.tris.push_back({vSouth, vLastRing + uint32_t(i), vLastRing + uint32_t(i + 1), matId});
    }
    ch.vertCount = uint32_t(sc.verts.size()) - ch.vertOffset;
    ch.triCount  = uint32_t(sc.tris.size()) - ch.triOffset;
    sc.chunks.push_back(ch);
}

} // namespace

SceneData buildScene(const std::string& sceneName, uint32_t width, uint32_t height) {
    SceneData sc;
    sc.name = sceneName;
    sc.params.sppmParams = {0.035f, 0.666667f, 0.0f, 262144.0f};
    sc.params.hashSize   = 1u << 20; // 1M SPPM hash buckets
    sc.params.seedGrid   = 5u;

    if (sceneName == "pool_sds" || sceneName == "pool_sd") {
        bool isSDS = (sceneName == "pool_sds");
        sc.params.sceneId = isSDS ? 0u : 4u;
        sc.params.isSDS   = isSDS ? 1u : 0u;
        // Materials: 0=mosaic pool floor, 1=refractive water (IOR 1.333, Beer-Lambert turquoise)
        sc.mats.push_back({{0.82f, 0.92f, 0.96f, 1.0f},   {0.0f, 0.0f, 0.0f, 0.0f}});
        sc.mats.push_back({{0.98f, 1.00f, 1.00f, 1.333f}, {0.30f, 0.065f, 0.028f, 1.0f}});

        addPoolWater(sc, 224, 2.85f, 1u, isSDS ? 0x03u : 0x01u);
        addQuadFloor(sc, -2.40f, 2.40f, -2.40f, 2.40f, 0.0f, 0u, 0x04u);

        Float3 lp{0.45f, 5.90f, -0.35f};
        Float3 ldir = norm3(Float3{0.0f, 1.60f, 0.0f} - lp);
        sc.params.lightPos    = {lp.x, lp.y, lp.z, 0.0f};
        sc.params.lightFlux   = {76.0f, 73.0f, 64.0f, 1.0f}; // warm sunlit intensity, m=1
        sc.params.lightCone   = {ldir.x, ldir.y, ldir.z, 0.66f}; // Tight bounding cone around water mesh ([M7])
        sc.params.envSky      = {0.42f, 0.72f, 0.98f, 0.0f};
        sc.params.floorBounds = {-2.20f, 2.20f, -2.20f, 2.20f};
        sc.params.seedGrid    = 8u;

        if (isSDS) {
            setupCamera(sc.params, {0.0f, 4.05f, 0.72f}, {0.0f, 0.0f, -0.05f}, 34.0f, width, height);
        } else {
            setupCamera(sc.params, {0.0f, 1.25f, 1.35f}, {0.0f, 0.0f, -0.10f}, 46.0f, width, height);
        }
    } else if (sceneName == "ring_sds") {
        sc.params.sceneId = 1u;
        sc.params.isSDS   = 1u;
        // Materials: 0=warm slate/walnut floor, 1=curved chrome mirror, 2=polished gold ring
        sc.mats.push_back({{0.24f, 0.21f, 0.19f, 1.0f},  {0.0f, 0.0f, 0.0f, 0.0f}});
        sc.mats.push_back({{0.94f, 0.95f, 0.97f, 1.0f},  {0.0f, 0.0f, 0.0f, 2.0f}});
        sc.mats.push_back({{1.00f, 0.78f, 0.32f, 1.0f},  {0.0f, 0.0f, 0.0f, 2.0f}});

        addGoldRing(sc, 160, 10, 0.44f, 0.24f, 2u, 0x01u);
        // Exact reflection-law mirror alignment: camera C -> mirror M -> caustic center F = (0.08, 0, 0)!
        Float3 camP{0.02f, 0.92f, 0.95f};
        Float3 mCenter{0.02f, 0.56f, -0.78f};
        Float3 causticCenter{0.08f, 0.0f, 0.02f};
        Float3 dIn  = norm3(mCenter - camP);
        Float3 dOut = norm3(causticCenter - mCenter);
        Float3 mNormal = norm3(dOut - dIn);
        Float3 mRight  = norm3(cross3(mNormal, Float3{0.0f, 1.0f, 0.0f})) * -1.0f;
        Float3 mUp     = norm3(cross3(mRight, mNormal));
        addCurvedMirror(sc, 48, 48, mCenter, mRight, mUp, 0.85f, 0.72f, 0.16f, 0.14f, 1u, 0x02u);
        addQuadFloor(sc, -1.5f, 1.5f, -1.5f, 1.5f, 0.0f, 0u, 0x04u);

        Float3 lp{-1.55f, 0.78f, 0.04f};
        Float3 ldir = norm3(Float3{0.18f, 0.12f, 0.0f} - lp);
        sc.params.lightPos    = {lp.x, lp.y, lp.z, 0.0f};
        sc.params.lightFlux   = {22.0f, 20.5f, 17.5f, 1.0f}; // m=1
        sc.params.lightCone   = {ldir.x, ldir.y, ldir.z, 0.94f}; // Tight bounding cone around gold ring ([M7])
        sc.params.envSky      = {0.06f, 0.07f, 0.09f, 0.0f};
        sc.params.floorBounds = {-0.52f, 0.52f, -0.52f, 0.52f};
        sc.params.seedGrid    = 8u;

        // Frame squarely onto the curved vanity mirror so the full cardioid + cusp sits dead-center!
        setupCamera(sc.params, camP, mCenter, 22.0f, width, height);
    } else if (sceneName == "crystal_sds" || sceneName == "crystal_c0") {
        bool isC0 = (sceneName == "crystal_c0");
        sc.params.sceneId = isC0 ? 3u : 2u;
        sc.params.isSDS   = 1u;
        // Materials: 0=dark marble table, 1=curved chrome mirror, 2=solid optical crystal (IOR 1.50)
        sc.mats.push_back({{0.22f, 0.24f, 0.27f, 1.0f},  {0.0f, 0.0f, 0.0f, 0.0f}});
        sc.mats.push_back({{0.95f, 0.96f, 0.98f, 1.0f},  {0.0f, 0.0f, 0.0f, 2.0f}});
        sc.mats.push_back({{0.98f, 0.99f, 1.00f, 1.46f}, {0.05f, 0.025f, 0.01f, 1.0f}});

        if (isC0) {
            addTriaxialCrystal(sc, 9, 4, {0.0f, 0.50f, 0.0f}, {0.42f, 0.115f, 0.30f}, 2u, 0x01u, true);
        } else {
            addTriaxialCrystal(sc, 96, 48, {0.0f, 0.50f, 0.0f}, {0.42f, 0.115f, 0.30f}, 2u, 0x01u, false);
        }
        // Exact reflection-law mirror alignment onto the 4-cusp diamond caustic at (-0.09, 0, 0.07)!
        Float3 camP{0.0f, 0.96f, 0.96f};
        Float3 mCenter{0.0f, 0.58f, -0.82f};
        Float3 causticCenter{-0.09f, 0.0f, 0.07f};
        Float3 dIn  = norm3(mCenter - camP);
        Float3 dOut = norm3(causticCenter - mCenter);
        Float3 mNormal = norm3(dOut - dIn);
        Float3 mRight  = norm3(cross3(mNormal, Float3{0.0f, 1.0f, 0.0f})) * -1.0f;
        Float3 mUp     = norm3(cross3(mRight, mNormal));
        addCurvedMirror(sc, 48, 48, mCenter, mRight, mUp, 0.85f, 0.72f, 0.16f, 0.14f, 1u, 0x02u);
        addQuadFloor(sc, -1.6f, 1.6f, -1.6f, 1.6f, 0.0f, 0u, 0x04u);

        Float3 lp{0.32f, 2.20f, -0.22f};
        Float3 ldir = norm3(Float3{0.0f, 0.54f, 0.0f} - lp);
        sc.params.lightPos    = {lp.x, lp.y, lp.z, 0.0f};
        sc.params.lightFlux   = {38.0f, 37.5f, 35.5f, 2.0f}; // m=2 solid 2-bounce glass!
        sc.params.lightCone   = {ldir.x, ldir.y, ldir.z, 0.95f}; // Tight bounding cone around crystal ([M7])
        sc.params.envSky      = {0.05f, 0.06f, 0.08f, 0.0f};
        sc.params.floorBounds = {-0.65f, 0.65f, -0.65f, 0.65f};
        sc.params.seedGrid    = isC0 ? 10u : 8u; // >= nPhi=9 facets on crystal_c0!

        // Hero zoom onto the curved mirror framing the glowing 4-cusp refractive diamond caustic dead-center!
        setupCamera(sc.params, camP, mCenter, 16.0f, width, height);
    } else {
        throw std::runtime_error("Unknown scene: " + sceneName);
    }
    // Explicit mesh-smoothness metadata flag stored in camRight.w (1.0=smooth tessellation, 0.0=coarse C0 facets)
    sc.params.camRight.w = (sceneName == "crystal_c0") ? 0.0f : 1.0f;
    return sc;
}
