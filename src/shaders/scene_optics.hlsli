// =============================================================================
// DRiPPI Caustics — Exact Triangle Ray-Query Optics, Analytical Igehy Ray
// Differentials, Procedural Shaders & UV-Free Light-Direction Manifold Solver
// =============================================================================
#pragma once
#include "common.hlsli"

// Exact unpolarized dielectric Fresnel ([Minor-6])
float fresnel_dielectric(float cosI, float etaI, float etaT) {
    float c = clamp(abs(cosI), 0.0, 1.0);
    float sinT2 = (etaI / etaT) * (etaI / etaT) * (1.0 - c * c);
    if (sinT2 >= 1.0) return 1.0; // Total Internal Reflection (TIR)
    float cosT = sqrt(max(0.0, 1.0 - sinT2));
    float rs = (etaI * c - etaT * cosT) / max(1e-8, etaI * c + etaT * cosT);
    float rp = (etaT * c - etaI * cosT) / max(1e-8, etaT * c + etaI * cosT);
    return 0.5 * (rs * rs + rp * rp);
}

// Visually rich procedural receiver albedo (mosaic pool tiles / warm travertine / dark marble)
float3 eval_floor_albedo(float2 xz) {
    if (g_sceneId == 0u || g_sceneId == 4u) {
        // Sunlit Mediterranean turquoise ceramic mosaic pool tiles!
        float pitch = 0.22;
        float2 uv = xz / pitch;
        float2 cell = floor(uv);
        float2 f = frac(uv);
        float grout = (f.x < 0.055 || f.x > 0.945 || f.y < 0.055 || f.y > 0.945) ? 1.0 : 0.0;
        uint h = pcg_hash((uint(int(cell.x) + 1024) * 73856093u) ^ (uint(int(cell.y) + 1024) * 19349663u));
        float v = float(h & 255u) / 255.0;
        float3 tileA = float3(0.36, 0.72, 0.84);
        float3 tileB = float3(0.54, 0.84, 0.91);
        float3 tileC = float3(0.24, 0.59, 0.75);
        float3 tileCol = (v < 0.45) ? lerp(tileA, tileB, v / 0.45) : lerp(tileA, tileC, (v - 0.45) / 0.55);
        float3 groutCol = float3(0.86, 0.91, 0.93);
        return lerp(tileCol, groutCol, grout);
    } else if (g_sceneId == 1u) {
        // Warm travertine / brushed walnut gallery floor for Golden Cardioid Ring
        float2 uv = xz / 0.28;
        float2 cell = floor(uv);
        float2 f = frac(uv);
        float seam = (f.x < 0.025 || f.x > 0.975 || f.y < 0.025 || f.y > 0.975) ? 1.0 : 0.0;
        float chk = fmod(abs(cell.x + cell.y), 2.0);
        float3 c0 = float3(0.26, 0.22, 0.19);
        float3 c1 = float3(0.31, 0.27, 0.23);
        return lerp(lerp(c0, c1, chk), float3(0.14, 0.12, 0.10), seam);
    } else {
        // Sleek dark slate/marble tabletop for 2-Bounce Refractive Crystal
        float2 uv = xz / 0.30;
        float2 f = frac(uv);
        float seam = (f.x < 0.02 || f.x > 0.98 || f.y < 0.02 || f.y > 0.98) ? 1.0 : 0.0;
        float vein = 0.5 + 0.5 * sin(xz.x * 9.0 + 1.8 * sin(xz.y * 7.0));
        float3 slate = lerp(float3(0.16, 0.18, 0.22), float3(0.24, 0.27, 0.31), vein * 0.45);
        return lerp(slate, float3(0.09, 0.10, 0.12), seam);
    }
}

// Ray-triangle hit info + exact analytical barycentric normal derivatives
struct TriHit {
    bool   hit;
    float  t;
    float3 pos;
    float3 nrm;       // Smooth Phong unit normal
    float3 nrmGeo;    // Triangle geometric normal (unnormalized e1 x e2)
    float3 e1, e2;    // Triangle edges (v1 - v0, v2 - v0)
    float3 dn_db1;    // d(n_raw)/db1
    float3 dn_db2;    // d(n_raw)/db2
    float  invNLen;   // 1 / ||n_raw||
    uint   matId;
};

TriHit trace_tlas(float3 orig, float3 dir, float tMin, float tMax, uint mask) {
    TriHit outH;
    outH.hit = false; outH.t = tMax;
    outH.pos = 0.0; outH.nrm = float3(0, 1, 0); outH.nrmGeo = float3(0, 1, 0);
    outH.e1 = 0.0; outH.e2 = 0.0; outH.dn_db1 = 0.0; outH.dn_db2 = 0.0;
    outH.invNLen = 1.0; outH.matId = 0u;

    RayDesc ray;
    ray.Origin    = orig;
    ray.Direction = dir;
    ray.TMin      = tMin;
    ray.TMax      = tMax;

    RayQuery<RAY_FLAG_NONE> rq;
    rq.TraceRayInline(g_tlas, RAY_FLAG_NONE, mask, ray);
    rq.Proceed();
    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return outH;

    uint triIdx = rq.CommittedInstanceID() + rq.CommittedPrimitiveIndex();
    uint4 tri = g_tris[triIdx];
    VertexGPU v0 = g_verts[tri.x];
    VertexGPU v1 = g_verts[tri.y];
    VertexGPU v2 = g_verts[tri.z];
    float2 bary = rq.CommittedTriangleBarycentrics();
    float b0 = 1.0 - bary.x - bary.y;

    outH.hit     = true;
    outH.t       = rq.CommittedRayT();
    outH.pos     = orig + outH.t * dir;
    outH.e1      = v1.pos.xyz - v0.pos.xyz;
    outH.e2      = v2.pos.xyz - v0.pos.xyz;
    outH.nrmGeo  = cross(outH.e1, outH.e2);
    float3 nRaw  = b0 * v0.nrm.xyz + bary.x * v1.nrm.xyz + bary.y * v2.nrm.xyz;
    float nLen   = max(1e-12, length(nRaw));
    outH.invNLen = 1.0 / nLen;
    outH.nrm     = nRaw * outH.invNLen;
    outH.dn_db1  = v1.nrm.xyz - v0.nrm.xyz;
    outH.dn_db2  = v2.nrm.xyz - v0.nrm.xyz;
    outH.matId   = tri.w;
    return outH;
}

// Propagate Igehy ray differentials (dx, dd) onto hit triangle and compute exact normal differential dn
void diff_transfer_triangle(const TriHit h, float3 d, inout float3 dx, float3 dd, out float3 dn) {
    float3 ng = h.nrmGeo;
    float denom = dot(d, ng);
    float invDen = (abs(denom) > 1e-12) ? (1.0 / denom) : 0.0;
    float dt = -dot(dx + h.t * dd, ng) * invDen;
    dx = dx + h.t * dd + dt * d;

    float ng2 = max(1e-20, dot(ng, ng));
    float db1 = dot(cross(dx, h.e2), ng) / ng2;
    float db2 = dot(cross(h.e1, dx), ng) / ng2;
    float3 dnRaw = db1 * h.dn_db1 + db2 * h.dn_db2;
    dn = (dnRaw - dot(h.nrm, dnRaw) * h.nrm) * h.invNLen;
}

// Propagate ray & differentials through reflection or dielectric refraction (exact per-axis dn1, dn2)
bool diff_scatter_pair(float3 nFace, float3 dn1, float3 dn2, float matType, float ior, bool entering,
                       inout float3 d, inout float3 dd1, inout float3 dd2, out float3 atten) {
    atten = 1.0;
    if (matType > 1.5) {
        // Metallic mirror reflection: d' = d - 2(d.n)n
        float dn0 = dot(d, nFace);
        float d1n = dot(dd1, nFace) + dot(d, dn1);
        float d2n = dot(dd2, nFace) + dot(d, dn2);
        d   = normalize(d - 2.0 * dn0 * nFace);
        dd1 = dd1 - 2.0 * (d1n * nFace + dn0 * dn1);
        dd2 = dd2 - 2.0 * (d2n * nFace + dn0 * dn2);
        return true;
    }
    // Dielectric refraction (Snell's law + exact Igehy differential)
    float etaI = entering ? 1.0 : ior;
    float etaT = entering ? ior : 1.0;
    float eta  = etaI / etaT;
    float cosI = -dot(d, nFace);
    if (cosI <= 1e-5) return false;
    float sinT2 = eta * eta * (1.0 - cosI * cosI);
    if (sinT2 >= 0.9999) return false; // TIR
    float cosT = sqrt(1.0 - sinT2);
    float F = fresnel_dielectric(cosI, etaI, etaT);
    atten = (1.0 - F);

    float mu = eta * cosI - cosT;
    float dmu_dcosI = eta - (eta * eta * cosI) / max(1e-6, cosT);
    float dcosI1 = -(dot(dd1, nFace) + dot(d, dn1));
    float dcosI2 = -(dot(dd2, nFace) + dot(d, dn2));
    d   = normalize(eta * d + mu * nFace);
    dd1 = eta * dd1 + (dmu_dcosI * dcosI1) * nFace + mu * dn1;
    dd2 = eta * dd2 + (dmu_dcosI * dcosI2) * nFace + mu * dn2;
    return true;
}

// =============================================================================
// EXACT LIGHT-SIDE CAUSTIC PATH + ANALYTICAL 2x2 JACOBIAN (ZERO EXTRA RAYS!)
// =============================================================================
bool trace_light_path_with_det(float3 omega, out float2 hitXZ, out float2 J1, out float2 J2,
                               out float detLight, out float3 fluxRGB) {
    hitXZ = 0.0; J1 = 0.0; J2 = 0.0; detLight = 0.0; fluxRGB = 0.0;
    float3 t1, t2;
    build_onb(omega, t1, t2);
    float3 orig = g_lightPos.xyz;
    float3 d    = omega;
    float3 dx1 = 0.0, dx2 = 0.0;
    float3 dd1 = t1,  dd2 = t2;
    float3 thru = g_lightFlux.rgb;
    uint maxBounces = (uint)(g_lightFlux.w + 0.5);

    [loop] for (uint b = 0u; b < maxBounces; ++b) {
        TriHit h = trace_tlas(orig, d, 1e-4, 20.0, MASK_LIGHT_SPEC);
        if (!h.hit) return false;

        MaterialGPU mat = g_mats[h.matId];
        float3 nFace = h.nrm;
        float3 dn1, dn2;
        diff_transfer_triangle(h, d, dx1, dd1, dn1);
        diff_transfer_triangle(h, d, dx2, dd2, dn2);

        bool entering = (dot(d, nFace) < 0.0);
        if (!entering) {
            if (mat.sigmaType.w > 1.5) return false;
            nFace = -nFace; dn1 = -dn1; dn2 = -dn2;
        }
        if (b == 1u && mat.sigmaType.w > 0.5 && mat.sigmaType.w < 1.5) {
            thru *= exp(-mat.sigmaType.rgb * h.t);
        }

        float3 atten;
        if (!diff_scatter_pair(nFace, dn1, dn2, mat.sigmaType.w, mat.albedoIor.w, entering, d, dd1, dd2, atten))
            return false;
        orig = h.pos + nFace * ((mat.sigmaType.w > 1.5) ? 1e-4 : -1e-4);
        thru *= atten * ((mat.sigmaType.w > 1.5) ? mat.albedoIor.rgb : float3(1.0, 1.0, 1.0));
    }

    // Transfer final specular ray to horizontal receiver plane y = 0 (must travel downward!)
    if (d.y >= -1e-5) return false;
    float tf = -orig.y / d.y;
    if (tf <= 1e-4 || tf > 20.0) return false;
    float3 xFloor = orig + tf * d;
    if (xFloor.x < g_floorBounds.x || xFloor.x > g_floorBounds.y ||
        xFloor.z < g_floorBounds.z || xFloor.z > g_floorBounds.w) return false;

    // Pool water Beer-Lambert absorption from water surface down to floor (sceneId 0 or 4)
    if (g_sceneId == 0u || g_sceneId == 4u) {
        thru *= exp(-g_mats[1].sigmaType.rgb * tf);
    }

    float dt1 = -(dx1.y + tf * dd1.y) / d.y;
    float dt2 = -(dx2.y + tf * dd2.y) / d.y;
    float3 xf1 = dx1 + tf * dd1 + dt1 * d;
    float3 xf2 = dx2 + tf * dd2 + dt2 * d;

    hitXZ    = xFloor.xz;
    J1       = xf1.xz;
    J2       = xf2.xz;
    detLight = abs(J1.x * J2.y - J1.y * J2.x);
    fluxRGB  = thru;
    return true;
}

// Lightweight differential-free light-path tracer for forward integrators (SPPM, Global LT, Ref)
bool trace_light_path_nodiff(float3 omega, out float2 hitXZ, out float3 fluxRGB) {
    hitXZ = 0.0; fluxRGB = 0.0;
    float3 orig = g_lightPos.xyz;
    float3 d    = omega;
    float3 thru = g_lightFlux.rgb;
    uint maxBounces = (uint)(g_lightFlux.w + 0.5);

    [loop] for (uint b = 0u; b < maxBounces; ++b) {
        TriHit h = trace_tlas(orig, d, 1e-4, 20.0, MASK_LIGHT_SPEC);
        if (!h.hit) return false;
        MaterialGPU mat = g_mats[h.matId];
        float3 nFace = h.nrm;
        bool entering = (dot(d, nFace) < 0.0);
        if (!entering) {
            if (mat.sigmaType.w > 1.5) return false;
            nFace = -nFace;
        }
        if (b == 1u && mat.sigmaType.w > 0.5 && mat.sigmaType.w < 1.5) {
            thru *= exp(-mat.sigmaType.rgb * h.t);
        }
        if (mat.sigmaType.w > 1.5) {
            d = normalize(d - 2.0 * dot(d, nFace) * nFace);
            orig = h.pos + nFace * 1e-4;
            thru *= mat.albedoIor.rgb;
        } else {
            float ior = mat.albedoIor.w;
            float n1 = entering ? 1.0 : ior;
            float n2 = entering ? ior : 1.0;
            float eta = n1 / n2;
            float cosI = -dot(d, nFace);
            if (cosI <= 1e-5) return false;
            float F = fresnel_dielectric(cosI, n1, n2);
            float sinT2 = eta * eta * (1.0 - cosI * cosI);
            if (sinT2 >= 0.9999) return false;
            float cosT = sqrt(1.0 - sinT2);
            d = normalize(eta * d + (eta * cosI - cosT) * nFace);
            orig = h.pos - nFace * 1e-4;
            thru *= (1.0 - F);
        }
    }

    if (d.y >= -1e-5) return false;
    float tf = -orig.y / d.y;
    if (tf <= 1e-4 || tf > 20.0) return false;
    float3 xFloor = orig + tf * d;
    if (xFloor.x < g_floorBounds.x || xFloor.x > g_floorBounds.y ||
        xFloor.z < g_floorBounds.z || xFloor.z > g_floorBounds.w) return false;
    if (g_sceneId == 0u || g_sceneId == 4u) {
        thru *= exp(-g_mats[1].sigmaType.rgb * tf);
    }
    hitXZ   = xFloor.xz;
    fluxRGB = thru;
    return true;
}

// =============================================================================
// EXACT EYE-SIDE RAY TO RECEIVER (Shared by G-Buffer & DRiPPI Psi_eye^{-1}!)
// =============================================================================
void generate_camera_ray(float2 px, out float3 orig, out float3 dir, out float3 ddPx, out float3 ddPy) {
    float2 ndc = float2((px.x / float(g_width)) * 2.0 - 1.0,
                        1.0 - (px.y / float(g_height)) * 2.0);
    float tanH = g_camPosFov.w;
    float asp  = g_camFwd.w;
    float3 rVec = g_camFwd.xyz + ndc.x * (asp * tanH) * g_camRight.xyz + ndc.y * tanH * g_camUp.xyz;
    float rLen = length(rVec);
    float invL = 1.0 / rLen;
    dir = rVec * invL;
    float3 dr_dpx = (2.0 * asp * tanH / float(g_width))  * g_camRight.xyz;
    float3 dr_dpy = (-2.0 * tanH / float(g_height))      * g_camUp.xyz;
    ddPx = (dr_dpx - dot(dir, dr_dpx) * dir) * invL;
    ddPy = (dr_dpy - dot(dir, dr_dpy) * dir) * invL;
    orig = g_camPosFov.xyz;
}

bool scene_eye_ray_to_receiver_full(float2 px, out float2 x0, out float detEye, out float signedDetEye,
                                    out float2 Je_x, out float2 Je_y, out float eyeLen,
                                    out float3 eyeThru, out float3 skySpec, out bool hitEyeSpec) {
    x0 = 0.0; detEye = 0.0; signedDetEye = 0.0; Je_x = 0.0; Je_y = 0.0;
    eyeLen = 0.0; eyeThru = 1.0; skySpec = 0.0; hitEyeSpec = false;

    float3 orig, d, dd1, dd2;
    generate_camera_ray(px, orig, d, dd1, dd2);
    float3 dx1 = 0.0, dx2 = 0.0;

    if (g_isSDS != 0u) {
        TriHit h = trace_tlas(orig, d, 1e-4, 20.0, MASK_EYE_SPEC);
        if (!h.hit) return false;
        hitEyeSpec = true;
        MaterialGPU mat = g_mats[h.matId];
        float3 nFace = h.nrm;
        float3 dn1, dn2;
        diff_transfer_triangle(h, d, dx1, dd1, dn1);
        diff_transfer_triangle(h, d, dx2, dd2, dn2);
        bool entering = (dot(d, nFace) < 0.0);
        if (!entering) { nFace = -nFace; dn1 = -dn1; dn2 = -dn2; }

        if (mat.sigmaType.w > 1.5) {
            // Mirror reflection (curved chrome vanity mirror)
            float dn0 = dot(d, nFace);
            float d1n = dot(dd1, nFace) + dot(d, dn1);
            float d2n = dot(dd2, nFace) + dot(d, dn2);
            d   = normalize(d - 2.0 * dn0 * nFace);
            dd1 = dd1 - 2.0 * (d1n * nFace + dn0 * dn1);
            dd2 = dd2 - 2.0 * (d2n * nFace + dn0 * dn2);
            orig = h.pos + nFace * 1e-4;
            eyeThru = mat.albedoIor.rgb;
        } else {
            // Dielectric refraction (swimming pool water surface!) + Fresnel sky/sun glint!
            float ior = mat.albedoIor.w;
            float cosI = -dot(d, nFace);
            if (cosI <= 1e-5) return false;
            float F = fresnel_dielectric(cosI, 1.0, ior);
            // Subtle crisp Fresnel sky + sun specular reflection on water waves!
            float3 rSky = reflect(d, nFace);
            float3 lDir = normalize(g_lightPos.xyz - h.pos);
            float skyGrad = saturate(rSky.y * 0.8 + 0.2);
            float3 skyCol = lerp(float3(0.75, 0.88, 0.98), g_envSky.rgb, skyGrad);
            float sunGlint = pow(saturate(dot(rSky, lDir)), 280.0) * 10.0;
            skySpec = F * (skyCol * 0.75 + float3(1.0, 0.96, 0.86) * sunGlint);

            float eta = 1.0 / ior;
            float sinT2 = eta * eta * (1.0 - cosI * cosI);
            if (sinT2 >= 0.9999) return false;
            float cosT = sqrt(1.0 - sinT2);
            float mu = eta * cosI - cosT;
            float dmu = eta - (eta * eta * cosI) / max(1e-6, cosT);
            float dc1 = -(dot(dd1, nFace) + dot(d, dn1));
            float dc2 = -(dot(dd2, nFace) + dot(d, dn2));
            d   = normalize(eta * d + mu * nFace);
            dd1 = eta * dd1 + (dmu * dc1) * nFace + mu * dn1;
            dd2 = eta * dd2 + (dmu * dc2) * nFace + mu * dn2;
            orig = h.pos - nFace * 1e-4;
            eyeThru = (1.0 - F);
        }
    }

    if (d.y >= -1e-5) return false;
    float tf = -orig.y / d.y;
    if (tf <= 1e-4 || tf > 20.0) return false;
    float3 xFloor = orig + tf * d;
    if (xFloor.x < g_floorBounds.x || xFloor.x > g_floorBounds.y ||
        xFloor.z < g_floorBounds.z || xFloor.z > g_floorBounds.w) return false;

    eyeLen = tf;
    if (g_sceneId == 0u || g_sceneId == 4u) {
        eyeThru *= exp(-g_mats[1].sigmaType.rgb * tf);
    }

    float dt1 = -(dx1.y + tf * dd1.y) / d.y;
    float dt2 = -(dx2.y + tf * dd2.y) / d.y;
    float3 xf1 = dx1 + tf * dd1 + dt1 * d;
    float3 xf2 = dx2 + tf * dd2 + dt2 * d;

    x0           = xFloor.xz;
    Je_x         = xf1.xz;
    Je_y         = xf2.xz;
    signedDetEye = Je_x.x * Je_y.y - Je_x.y * Je_y.x;
    detEye       = abs(signedDetEye);
    return (detEye > 1e-16);
}

// Adapter matching drippi_core.hlsli signature!
bool scene_eye_ray_to_receiver(float2 px, out float2 x0, out float detEye) {
    float sDet, eLen; float2 jx, jy; float3 eTh, sSp; bool hitS;
    return scene_eye_ray_to_receiver_full(px, x0, detEye, sDet, jx, jy, eLen, eTh, sSp, hitS);
}

// Lightweight differential-free eye-ray tracer for SPPM, SpecPoly*, SMS, and 1-ray primary G-buffer
bool scene_eye_ray_to_receiver_nodiff(float2 px, out float2 x0, out float3 eyeThru, out float3 skySpec) {
    x0 = 0.0; eyeThru = 1.0; skySpec = 0.0;
    float2 ndc = float2((px.x / float(g_width)) * 2.0 - 1.0,
                        1.0 - (px.y / float(g_height)) * 2.0);
    float tanH = g_camPosFov.w;
    float asp  = g_camFwd.w;
    float3 orig = g_camPosFov.xyz;
    float3 d = normalize(g_camFwd.xyz + ndc.x * (asp * tanH) * g_camRight.xyz + ndc.y * tanH * g_camUp.xyz);

    if (g_isSDS != 0u) {
        TriHit h = trace_tlas(orig, d, 1e-4, 20.0, MASK_EYE_SPEC);
        if (!h.hit) return false;
        MaterialGPU mat = g_mats[h.matId];
        float3 nFace = (dot(d, h.nrm) < 0.0) ? h.nrm : -h.nrm;
        if (mat.sigmaType.w > 1.5) {
            d = normalize(d - 2.0 * dot(d, nFace) * nFace);
            orig = h.pos + nFace * 1e-4;
            eyeThru = mat.albedoIor.rgb;
        } else {
            float ior = mat.albedoIor.w;
            float cosI = -dot(d, nFace);
            if (cosI <= 1e-5) return false;
            float F = fresnel_dielectric(cosI, 1.0, ior);
            float3 rSky = reflect(d, nFace);
            float3 lDir = normalize(g_lightPos.xyz - h.pos);
            float skyGrad = saturate(rSky.y * 0.8 + 0.2);
            float3 skyCol = lerp(float3(0.75, 0.88, 0.98), g_envSky.rgb, skyGrad);
            float sunGlint = pow(saturate(dot(rSky, lDir)), 280.0) * 10.0;
            skySpec = F * (skyCol * 0.75 + float3(1.0, 0.96, 0.86) * sunGlint);

            float eta = 1.0 / ior;
            float sinT2 = eta * eta * (1.0 - cosI * cosI);
            if (sinT2 >= 0.9999) return false;
            float cosT = sqrt(1.0 - sinT2);
            d = normalize(eta * d + (eta * cosI - cosT) * nFace);
            orig = h.pos - nFace * 1e-4;
            eyeThru = (1.0 - F);
        }
    }

    if (d.y >= -1e-5) return false;
    float tf = -orig.y / d.y;
    if (tf <= 1e-4 || tf > 20.0) return false;
    float3 xFloor = orig + tf * d;
    if (xFloor.x < g_floorBounds.x || xFloor.x > g_floorBounds.y ||
        xFloor.z < g_floorBounds.z || xFloor.z > g_floorBounds.w) return false;
    if (g_sceneId == 0u || g_sceneId == 4u) {
        eyeThru *= exp(-g_mats[1].sigmaType.rgb * tf);
    }
    x0 = xFloor.xz;
    return true;
}

// =============================================================================
// UV-FREE LIGHT-DIRECTION NEWTON + 2x2 SVD + LYAPUNOV-SCHMIDT MULTI-ROOT SOLVER
// =============================================================================

// Closed-form 2x2 SVD of J = [J1, J2]: returns (sigma1 >= sigma2, v1, v2, u1, u2)
void svd_2x2(float2 J1, float2 J2, out float sigma1, out float sigma2,
             out float2 v1, out float2 v2, out float2 u1, out float2 u2) {
    // Symmetric matrix A = J^T J = [[a, b], [b, c]]
    float a = dot(J1, J1);
    float b = dot(J1, J2);
    float c = dot(J2, J2);
    float tr = 0.5 * (a + c);
    float df = 0.5 * (a - c);
    float r  = sqrt(df * df + b * b);
    float lam1 = max(0.0, tr + r);
    float lam2 = max(0.0, tr - r);
    sigma1 = sqrt(lam1);
    sigma2 = sqrt(lam2);
    float phi = 0.5 * atan2(2.0 * b, a - c);
    v1 = float2(cos(phi), sin(phi));
    v2 = float2(-v1.y, v1.x);
    float2 Jv1 = v1.x * J1 + v1.y * J2;
    u1 = (length(Jv1) > 1e-10) ? normalize(Jv1) : float2(1.0, 0.0);
    u2 = float2(-u1.y, u1.x);
}

// Generate deterministic seed light direction (i, j) in gridN x gridN covering the caustic caster
float3 generate_seed_omega(uint ix, uint iy, uint gridN, float2 jitter) {
    float u = (float(ix) + jitter.x) / float(gridN);
    float v = (float(iy) + jitter.y) / float(gridN);
    if (g_sceneId == 0u || g_sceneId == 4u) {
        // Pool water: cover the visible water patch x, z in [-1.85, 1.85] at y = 1.60 ([Minor #1])
        float3 target = float3(lerp(-1.85, 1.85, u), 1.60, lerp(-1.85, 1.85, v));
        return normalize(target - g_lightPos.xyz);
    } else if (g_sceneId == 1u) {
        // Gold ring: cover illuminated concave arc phi in [-0.64*PI, +0.64*PI], y in [0.005, 0.235] ([Minor #7])
        float phi = lerp(-0.64 * PI, 0.64 * PI, u);
        float y   = lerp(0.005, 0.235, v);
        float3 target = float3(0.44 * cos(phi), y, 0.44 * sin(phi));
        return normalize(target - g_lightPos.xyz);
    } else {
        // Solid triaxial crystal: cluster above bounce-2 TIR cliff cosT in [0.28, 0.995] ([B1] fix!)
        // Quadratic bias toward [0.28, 0.52] gives extra resolution on the vertical diamond cusp ribbon!
        float phi = 2.0 * PI * u;
        float cosT = lerp(0.28, 0.995, v * (0.45 + 0.55 * v));
        float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        float3 target = float3(0.42 * sinT * cos(phi), 0.50 + 0.115 * cosT, 0.30 * sinT * sin(phi));
        return normalize(target - g_lightPos.xyz);
    }
}

// Damped Newton / LM manifold root solver with residual-decrease backtracking & FP32 polishing
bool solve_omega_newton(float3 omegaInit, float2 xTarget, uint maxIter,
                        out float3 omegaSol, out float detLight, out float3 fluxRGB,
                        out float2 bestJ1, out float2 bestJ2, out float2 bestHit) {
    omegaSol = omegaInit; detLight = 0.0; fluxRGB = 0.0;
    bestJ1 = 0.0; bestJ2 = 0.0; bestHit = 0.0;
    float3 omega = omegaInit;
    const float tol  = 2.0e-6;  // Tight FP32 spatial stop (rejects dark-side phantom stops)
    const float tol2 = tol * tol;

    float2 hitXZ, J1, J2; float dL; float3 flx;
    if (!trace_light_path_with_det(omega, hitXZ, J1, J2, dL, flx)) return false;
    bestJ1 = J1; bestJ2 = J2; bestHit = hitXZ;
    float2 err = hitXZ - xTarget;
    float err2 = dot(err, err);
    float minErr2 = err2;
    float3 bestOm = omega;
    bool converged = (err2 <= tol2);
    uint polishLeft = converged ? 2u : 0u;

    [loop] for (uint it = 0u; it < maxIter; ++it) {
        float3 t1, t2;
        build_onb(omega, t1, t2);
        float det = J1.x * J2.y - J1.y * J2.x;
        float2 step;
        if (abs(det) > 1e-7) {
            float invD = 1.0 / det;
            step = float2(J2.y * err.x - J2.x * err.y, -J1.y * err.x + J1.x * err.y) * invD;
        } else {
            // Damped LM fallback near fold singularity
            float a = dot(J1, J1) + 1e-4;
            float b = dot(J1, J2);
            float c = dot(J2, J2) + 1e-4;
            float2 g = float2(dot(J1, err), dot(J2, err));
            float ld = max(1e-9, a * c - b * b);
            step = float2(c * g.x - b * g.y, -b * g.x + a * g.y) / ld;
        }
        float sl = length(step);
        if (converged && sl < 5.0e-5) break;
        if (sl > 0.085) step *= (0.085 / sl);

        // Residual-guarded backtracking: accept full step in 1 ray when non-diverging; halve on blowup/miss
        bool accepted = false;
        float alpha = 1.0;
        [loop] for (uint bt = 0u; bt < 4u; ++bt) {
            float3 candOm = normalize(omega - (alpha * step.x) * t1 - (alpha * step.y) * t2);
            float2 cHit, cJ1, cJ2; float cDL; float3 cFlx;
            if (trace_light_path_with_det(candOm, cHit, cJ1, cJ2, cDL, cFlx)) {
                float2 cErr = cHit - xTarget;
                float cErr2 = dot(cErr, cErr);
                if (cErr2 < err2 || (!converged && cErr2 <= 1.25 * err2)) {
                    omega = candOm; hitXZ = cHit; J1 = cJ1; J2 = cJ2; dL = cDL; flx = cFlx;
                    err = cErr; err2 = cErr2;
                    if (err2 < minErr2) {
                        minErr2 = err2;
                        bestOm = omega; bestJ1 = J1; bestJ2 = J2; bestHit = hitXZ;
                    }
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) break;

        if (converged) {
            if (polishLeft <= 1u) break;
            polishLeft--;
        } else if (err2 <= tol2) {
            converged = true;
            // Smooth roots (|det| > 1e-3) are already << 2e-4 rad at err <= 2e-6; polish only near-fold roots!
            if (abs(dL) > 1e-3) break;
            polishLeft = 2u;
        }
    }

    if (err2 <= tol2 && dL >= 1e-9) {
        omegaSol = omega; detLight = dL; fluxRGB = flx;
        bestJ1 = J1; bestJ2 = J2; bestHit = hitXZ;
        return true;
    }
    omegaSol = bestOm;
    return false;
}

// Local seed generator around a floor point x0 (fast targeted multi-seed for SpecPoly & DRiPPI)
float3 generate_targeted_seed(float2 x0, uint ix, uint iy, uint gridN, float2 jitter) {
    if (g_sceneId == 0u || g_sceneId == 4u) {
        // Water surface lies above x0 at y = 1.60; search local neighborhood +-0.75m around direct line!
        float3 directWater = lerp(g_lightPos.xyz, float3(x0.x, 0.0, x0.y),
                                  (g_lightPos.y - 1.60) / max(0.1, g_lightPos.y));
        float u = (float(ix) + jitter.x) / float(gridN) - 0.5;
        float v = (float(iy) + jitter.y) / float(gridN) - 0.5;
        float3 pt = directWater + float3(u * 1.50, 0.0, v * 1.50);
        return normalize(pt - g_lightPos.xyz);
    }
    return generate_seed_omega(ix, iy, gridN, jitter);
}

// Chord-distance root deduplication (||a - b|| < 2e-4 rad, ZERO FP32 dot cancellation [B13]!)
bool omega_roots_equal(float3 a, float3 b) {
    float3 d = a - b;
    return dot(d, d) < (2e-4 * 2e-4);
}

// Multi-root solver (exact deterministic multi-seed grid + backtracking Newton)
uint find_all_roots_omega(float2 xTarget, out float3 roots[8], out float dets[8], out float3 fluxes[8]) {
    uint count = 0u;
    uint G = g_seedGrid;
    [loop] for (uint iy = 0u; iy < G; ++iy) {
        [loop] for (uint ix = 0u; ix < G; ++ix) {
            float3 seed = generate_targeted_seed(xTarget, ix, iy, G, float2(0.5, 0.5));
            float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
            if (solve_omega_newton(seed, xTarget, 16u, sol, dL, flx, J1, J2, bHit)) {
                bool dup = false;
                for (uint k = 0u; k < count; ++k) {
                    if (omega_roots_equal(sol, roots[k])) { dup = true; break; }
                }
                if (!dup && count < 8u) {
                    roots[count]  = sol;
                    dets[count]   = dL;
                    fluxes[count] = flx;
                    count++;
                }
            }
        }
    }
    return count;
}

// Tile-Seeded 1st-Order Taylor Warm-Start Solver (Module 15: DRiPPIFast.lean, [M2]!)
// Shared fairly by SpecPoly, DRiPPI-General, and DRiPPI-Adaptive:
//   - On provably smooth tiles (isSmooth == 1): 1st-order Taylor predictor + 6-iter Newton (1-2 iters!)
//   - On non-smooth tiles (isSmooth == 0) OR if any warm-started branch fails/merges/nears a fold:
//     UNCONDITIONALLY falls back to exact full find_all_roots_omega (100% zero bias [BLOCKING-1/2]!)
uint find_roots_tile_assisted(uint2 pixCoord, float2 xTarget,
                              out float3 roots[8], out float dets[8], out float3 fluxes[8]) {
    if (g_camRight.w > 0.5) {
        uint tilesW = (g_width + TILE_SIZE - 1u) / TILE_SIZE;
        uint tx = pixCoord.x / TILE_SIZE;
        uint ty = pixCoord.y / TILE_SIZE;
        TileSeedGPU ts = g_tileBuf[ty * tilesW + tx];

        if (ts.isSmooth != 0u) {
            uint nExpected = ts.nRoots;
            if (nExpected == 0u) return 0u;
            float2 dx = xTarget - ts.anchorP0;
            uint count = 0u;
            bool allOk = true;
            [loop] for (uint r = 0u; r < nExpected; ++r) {
                float3 om0 = ts.roots[r].xyz;
                float4 iJ  = ts.invJ[r];
                float2 dOm = float2(dot(iJ.xy, dx), dot(iJ.zw, dx));
                float dl = length(dOm);
                if (dl > 0.10) dOm *= (0.10 / dl);
                float3 t1, t2;
                build_onb(om0, t1, t2);
                float3 omPred = normalize(om0 + dOm.x * t1 + dOm.y * t2);

                float3 sol; float dL; float3 flx; float2 J1, J2, bHit;
                if (!solve_omega_newton(omPred, xTarget, 6u, sol, dL, flx, J1, J2, bHit)) {
                    allOk = false;
                    break;
                }
                bool dup = false;
                for (uint k = 0u; k < count; ++k) {
                    if (omega_roots_equal(sol, roots[k])) { dup = true; break; }
                }
                if (dup) { allOk = false; break; }
                float s1, s2; float2 v1, v2, u1, u2;
                svd_2x2(J1, J2, s1, s2, v1, v2, u1, u2);
                if (s1 > 1e-6 && (s2 / s1) < 0.06) { allOk = false; break; }

                roots[count]  = sol;
                dets[count]   = dL;
                fluxes[count] = flx;
                count++;
            }
            if (allOk && count == nExpected) return count;
        }
    }

    return find_all_roots_omega(xTarget, roots, dets, fluxes);
}
