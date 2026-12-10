// DRiPPI Caustics: Core Register-Resident HLSL Kernel
// Double-Root Informed Parabolic Pre-Image sampling, analytical SDS eye
// inversion, cleared-Je Balance-Heuristic MIS, and 64-bit adaptive masks.
#pragma once

struct DrippiBox15 {
    float3 c, e1, e2;   // Orthonormal direction frame (d_f, e1, e2)
    float  gamma;       // Parabolic fold shear curvature
    float2 a1MinMax;    // Tangential pre-image bounds [a1_min, a1_max]
    float2 a2MinMax;    // Fold-normal pre-image bounds [a2_min, a2_max]
    float  invBoxArea;  // Reciprocal 2D box area
};

struct DrippiEyePatch {
    float2 p0, bMin, bMax; // Receiver center and padded pixel AABB
    float4 invJ0;          // Row-major 2x2 inverse eye Jacobian at p0
    float2 pixBase;        // Integer pixel origin (ix, iy)
    float  pixW;           // Maximum receiver footprint width (m)
    bool   diffeomorphic;  // True iff all 4 pixel corners share det(J_eye) sign
};

// Map (u, v) in [0, 1]^2 to unit light direction omega and solid-angle PDF p1(omega).
void drippi_sample_box15(const DrippiBox15 b, float u, float v,
                         out float3 omega, out float pdf) {
    float a1 = lerp(b.a1MinMax.x, b.a1MinMax.y, u);
    float a2 = lerp(b.a2MinMax.x, b.a2MinMax.y, v);
    float3 raw = b.c + a2 * b.e2 + (a1 + b.gamma * a2 * a2) * b.e1;
    float r2 = dot(raw, raw);
    float invR = rsqrt(r2);
    omega = raw * invR;
    // Solid-angle Jacobian d(omega)/d(a1, a2) = ||raw||^-3 => p1 = invBoxArea * ||raw||^3.
    float r = r2 * invR;
    pdf = b.invBoxArea * (r * r2);
}

// Analytical inverse: unit omega -> normalized box coords (u, v) and solid-angle PDF.
// Uses ||omega / cosC||^3 = cosC^-3 to avoid square roots.
float drippi_pdf_box15_uv(const DrippiBox15 b, float3 omega, out float2 uv) {
    uv = 0.0;
    float cosC = dot(omega, b.c);
    if (cosC <= 1e-4) return 0.0;
    float invCos = 1.0 / cosC;
    float3 dq = omega * invCos - b.c;
    float a2 = dot(dq, b.e2);
    if (a2 < b.a2MinMax.x || a2 > b.a2MinMax.y) return 0.0;
    float a1 = dot(dq, b.e1) - b.gamma * a2 * a2;
    if (a1 < b.a1MinMax.x || a1 > b.a1MinMax.y) return 0.0;
    uv = float2((a1 - b.a1MinMax.x) / max(1e-12, b.a1MinMax.y - b.a1MinMax.x),
                (a2 - b.a2MinMax.x) / max(1e-12, b.a2MinMax.y - b.a2MinMax.x));
    return b.invBoxArea * (invCos * invCos * invCos);
}

float drippi_pdf_box15(const DrippiBox15 b, float3 omega) {
    float2 uv;
    return drippi_pdf_box15_uv(b, omega, uv);
}

// Non-singular affine-to-parabolic pre-image half-width solving sigma2*r + 0.5*kappa2*r^2 = delta.
float drippi_universal_halfwidth(float sigma2, float kappa2, float delta) {
    float s = max(0.0, sigma2);
    float k = max(1e-8, abs(kappa2));
    return (2.0 * delta) / (s + sqrt(s * s + 2.0 * k * delta));
}

// Cubic smoothstep fold-proximity halo weight over |s0| / pixW in [0.50, 0.85].
float drippi_atlas_blend(float absFoldDistPx) {
    float t = saturate((0.85 - absFoldDistPx) / (0.85 - 0.50));
    return t * t * (3.0 - 2.0 * t);
}

// Local eye-side inverse Psi_eye^{-1}(x0) via damped analytical Igehy 2x2 Newton.
bool drippi_invert_eye_sds(const DrippiEyePatch ep, float2 x0,
                           out float2 pxHit, out float detEye, out float3 eThru) {
    pxHit = 0.0; detEye = 0.0; eThru = 0.0;
    if (!ep.diffeomorphic || any(x0 < ep.bMin) || any(x0 > ep.bMax)) return false;
    float2 dp = x0 - ep.p0;
    float2 px = ep.pixBase + 0.5 + float2(dot(ep.invJ0.xy, dp), dot(ep.invJ0.zw, dp));
    const float tol = max(2e-3 * ep.pixW, 5e-6);

    [loop] for (uint it = 0u; it < 6u; ++it) {
        float2 pc, jx, jy; float dE, sDet, eLen; float3 et, sSp; bool hitS;
        if (!scene_eye_ray_to_receiver_full(px, pc, dE, sDet, jx, jy, eLen, et, sSp, hitS)) return false;
        float2 err = pc - x0;
        if (dot(err, err) <= tol * tol) {
            bool inside = all(px >= ep.pixBase) && all(px <= ep.pixBase + 1.0);
            pxHit = px; detEye = dE; eThru = et;
            return inside && (dE > 1e-16);
        }
        if (abs(sDet) < 1e-16) return false;
        float invSD = 1.0 / sDet;
        float2 corr = float2(jy.y * err.x - jy.x * err.y, -jx.y * err.x + jx.x * err.y) * invSD;
        float cl = length(corr);
        if (cl > 0.75) corr *= 0.75 / cl;
        px -= corr;
        if (any(abs(px - (ep.pixBase + 0.5)) > 3.0)) return false;
    }
    return false;
}

// Cleared-Je Balance-Heuristic MIS contribution: Phi_L / (fwdDensitySum * detEye + nBack * detLight).
float3 drippi_sds_mis_contrib(float3 fluxRGB, float detLight, float detEye,
                              float fwdDensitySum, float nBack) {
    float denom = fwdDensitySum * detEye + nBack * detLight;
    return (denom > 1e-24) ? (fluxRGB / denom) : 0.0;
}

// 64-bit coarse boundary mask helpers for two-pass adaptive refinement (M in {4, 8}).
bool drippi_mask8_get(uint2 mask, uint idx) {
    return ((idx < 32u ? mask.x : mask.y) & (1u << (idx & 31u))) != 0u;
}
void drippi_mask8_set(inout uint2 mask, uint idx) {
    if (idx < 32u) mask.x |= (1u << idx);
    else           mask.y |= (1u << (idx - 32u));
}
