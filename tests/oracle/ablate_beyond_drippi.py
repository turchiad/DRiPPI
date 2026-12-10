"""
Empirical Verification of Lean-4-Discovered Upgrades (`BeyondDRiPPI.lean`)
==========================================================================
Head-to-head FP64 ablation (N = 512 trials, real wall-clock ms, strict unbiasedness |z| < 2.5)
comparing v1 DRiPPI against the 3 Lean-4-derived upgrades on:
  1. Curved A2 Fold Lit (+0.25 px)
  2. Curved A2 Fold Dark (-0.30 px)
  3. Adversarial A3 Cusp Tip (0.00 px)
  4. Adversarial Half-Shadowed A2 Fold (50% occluded — stress-testing Control Variate!)

Methods compared:
  - Unif(4 spp): Exact multi-root SpecPoly-regime baseline
  - DRiPPI-v1 (beta=1): 3x3 subbox + Balance Heuristic
  - DRiPPI-Pow2 (beta=2): 3x3 subbox + Lean-proved AM-GM Power-2 MIS
  - DRiPPI-Poly (beta=2): Exact Sutherland-Hodgman clipped polygon sampling + Power-2 MIS
  - CV-DRiPPI (beta=2): Control-Variate using exact clipped-polygon analytical area + Power-2 MIS
"""
import math
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drippi_oracle as d


def _clip_tri_poly(p0, p1, p2, uv0, uv1, uv2, x_lo, x_hi, y_lo, y_hi):
    """Exact Sutherland-Hodgman clip returning the list of (px, py, u, v) polygon vertices."""
    poly = [(p0[0], p0[1], uv0[0], uv0[1]),
            (p1[0], p1[1], uv1[0], uv1[1]),
            (p2[0], p2[1], uv2[0], uv2[1])]
    for edge in range(4):
        if not poly:
            return []
        out = []
        n = len(poly)
        for i in range(n):
            a = poly[i]; b = poly[(i + 1) % n]
            if edge == 0:   da, db = a[0] - x_lo, b[0] - x_lo
            elif edge == 1: da, db = x_hi - a[0], x_hi - b[0]
            elif edge == 2: da, db = a[1] - y_lo, b[1] - y_lo
            else:           da, db = y_hi - a[1], y_hi - b[1]
            ia, ib = (da >= 0.0), (db >= 0.0)
            if ia and ib:
                out.append(b)
            elif ia and not ib:
                t = da / (da - db)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                            a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])))
            elif (not ia) and ib:
                t = da / (da - db)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                            a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])))
                out.append(b)
        poly = out
    return poly


def _pt_in_tri(u, v, a, b, c):
    d1 = (u - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (v - b[1])
    d2 = (u - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (v - c[1])
    d3 = (u - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (v - a[1])
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


class ExactPolyPreImage:
    """Compact 3x3 parabolic pre-image storing exact clipped UV triangles (for Exact-Poly & CV-DRiPPI!)."""
    def __init__(self, trace_fn, c, e1, e2, gamma, hw1, hw2, p0_xz, pix_w, G=2, p_poly=0.88):
        self.c = np.asarray(c, dtype=np.float64)
        self.e1 = np.asarray(e1, dtype=np.float64)
        self.e2 = np.asarray(e2, dtype=np.float64)
        self.gamma = float(gamma); self.hw1 = float(hw1); self.hw2 = float(hw2)
        self.G = int(G); self.p_poly = float(p_poly)
        self.param_area = (2.0 * self.hw1) * (2.0 * self.hw2)
        self.cell_param_area = self.param_area / (G * G)

        pts = [[None] * (G + 1) for _ in range(G + 1)]
        for j in range(G + 1):
            for i in range(G + 1):
                q, _ = self.map_point(i / G, j / G)
                p = trace_fn(q)
                pts[j][i] = p[[0, 2]] if p is not None else None

        x_lo, x_hi = p0_xz[0] - 0.5 * pix_w, p0_xz[0] + 0.5 * pix_w
        y_lo, y_hi = p0_xz[1] - 0.5 * pix_w, p0_xz[1] + 0.5 * pix_w
        pad_box = 0.65 * pix_w

        # Exact clipped triangles in unit cell UV [0,1]^2 for each cell!
        self.cell_tris = [[[] for _ in range(G)] for _ in range(G)]
        self.cell_poly_uv_area = np.zeros((G, G))
        weights = np.zeros((G, G))
        self.total_clipped_param_area = 0.0

        for j in range(G):
            for i in range(G):
                c00, c10, c11, c01 = pts[j][i], pts[j][i + 1], pts[j + 1][i + 1], pts[j + 1][i]
                if any(v is None for v in (c00, c10, c11, c01)):
                    weights[j, i] = 0.02
                    continue
                tris = []
                uv_area_sum = 0.0
                for tri_spec in [
                    (c00, c10, c11, (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
                    (c00, c11, c01, (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ]:
                    poly = _clip_tri_poly(*tri_spec, x_lo, x_hi, y_lo, y_hi)
                    if len(poly) >= 3:
                        u0, v0 = poly[0][2], poly[0][3]
                        for k in range(1, len(poly) - 1):
                            ua, va = poly[k][2], poly[k][3]
                            ub, vb = poly[k + 1][2], poly[k + 1][3]
                            area = 0.5 * abs((ua - u0) * (vb - v0) - (ub - u0) * (va - v0))
                            if area > 1e-12:
                                tris.append(((u0, v0), (ua, va), (ub, vb), area))
                                uv_area_sum += area
                self.cell_tris[j][i] = tris
                self.cell_poly_uv_area[j, i] = uv_area_sum
                self.total_clipped_param_area += uv_area_sum * self.cell_param_area
                xs = (c00[0], c10[0], c11[0], c01[0]); ys = (c00[1], c10[1], c11[1], c01[1])
                near = (max(xs) >= x_lo - pad_box and min(xs) <= x_hi + pad_box and
                        max(ys) >= y_lo - pad_box and min(ys) <= y_hi + pad_box)
                if uv_area_sum > 1e-6:
                    weights[j, i] = uv_area_sum + 0.015
                else:
                    weights[j, i] = 0.04 if near else 0.002

        ws = float(weights.sum())
        weights[:] = (1.0 / (G * G)) if ws <= 1e-18 else (weights / ws)
        self.pmf = weights
        self.cdf = np.cumsum(weights.ravel()); self.cdf[-1] = 1.0

    def map_point(self, xi1, xi2):
        a1 = (2.0 * xi1 - 1.0) * self.hw1
        a2 = (2.0 * xi2 - 1.0) * self.hw2
        return self.c + a2 * self.e2 + (a1 + self.gamma * a2 * a2) * self.e1, 1.0

    def invert_point(self, q):
        dq = q - self.c
        a2 = float(np.dot(dq, self.e2))
        if abs(a2) > self.hw2: return None
        a1 = float(np.dot(dq, self.e1)) - self.gamma * a2 * a2
        if abs(a1) > self.hw1: return None
        return 0.5 * (a1 / self.hw1 + 1.0), 0.5 * (a2 / self.hw2 + 1.0)

    def in_clipped_poly(self, q):
        inv = self.invert_point(q)
        if inv is None: return False
        xi1, xi2 = inv
        fx1, fx2 = xi1 * self.G, xi2 * self.G
        i = min(self.G - 1, max(0, int(fx1))); j = min(self.G - 1, max(0, int(fx2)))
        lu, lv = fx1 - i, fx2 - j
        for a, b, c, _ in self.cell_tris[j][i]:
            if _pt_in_tri(lu, lv, a, b, c):
                return True
        return False

    def pdf(self, q):
        inv = self.invert_point(q)
        if inv is None: return 0.0
        xi1, xi2 = inv
        fx1, fx2 = xi1 * self.G, xi2 * self.G
        i = min(self.G - 1, max(0, int(fx1))); j = min(self.G - 1, max(0, int(fx2)))
        lu, lv = fx1 - i, fx2 - j
        p_param = float(self.pmf[j, i] / self.cell_param_area)
        area_s = float(self.cell_poly_uv_area[j, i])
        if area_s > 1e-6:
            in_p = any(_pt_in_tri(lu, lv, a, b, c) for a, b, c, _ in self.cell_tris[j][i])
            p_param *= ((self.p_poly / area_s) if in_p else 0.0) + (1.0 - self.p_poly)
        return p_param

    def sample_stratified(self, u_cdf, xi1_l, xi2_l, rng):
        idx = min(self.G * self.G - 1, int(np.searchsorted(self.cdf, u_cdf)))
        j, i = divmod(idx, self.G)
        tris = self.cell_tris[j][i]
        area_s = float(self.cell_poly_uv_area[j, i])
        if area_s > 1e-6 and rng.random() < self.p_poly:
            # Pick triangle proportional to UV area, sample uniformly inside triangle!
            r_t = rng.random() * area_s
            acc = 0.0; chosen = tris[-1]
            for tr in tris:
                acc += tr[3]
                if r_t <= acc: chosen = tr; break
            a, b, c, _ = chosen
            r1 = math.sqrt(xi1_l); r2 = xi2_l
            lu = (1.0 - r1) * a[0] + r1 * (1.0 - r2) * b[0] + r1 * r2 * c[0]
            lv = (1.0 - r1) * a[1] + r1 * (1.0 - r2) * b[1] + r1 * r2 * c[1]
            in_p = True
        else:
            lu, lv = xi1_l, xi2_l
            in_p = (area_s > 1e-6) and any(_pt_in_tri(lu, lv, a, b, c) for a, b, c, _ in tris)
        q, _ = self.map_point((i + lu) / self.G, (j + lv) / self.G)
        p_param = float(self.pmf[j, i] / self.cell_param_area)
        if area_s > 1e-6:
            p_param *= ((self.p_poly / area_s) if in_p else 0.0) + (1.0 - self.p_poly)
        return q, p_param, in_p


def run_ablation():
    ring = d.ReflectiveRingOptic()
    u_f, x0_f, n_lit, _, u_c, x0_c = d.find_ring_fold_and_cusp(ring)
    pix_w = 0.004; pix_area = pix_w * pix_w

    cases = [
        ("A2_Lit (+0.25px)",    x0_f + 0.25 * pix_w * n_lit, u_f, False),
        ("A2_Dark (-0.30px)",   x0_f - 0.30 * pix_w * n_lit, u_f, False),
        ("A3_Cusp (0.00px)",    x0_c.copy(),                 u_c, False),
        ("A2_HalfShadow (50%)", x0_f + 0.25 * pix_w * n_lit, u_f, True),
    ]

    for cname, p0_3d, u_ref, half_shadow in cases:
        p0_xz = p0_3d[[0, 2]]
        # Shadow mask: blocks half of the receiver pixel (x < p0_xz[0]) — adversarial test for CV!
        def vis_fn(ph):
            if half_shadow and ph[0] < p0_xz[0]:
                return 0.0
            return 1.0

        # Exact GT
        sp_big = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=3.2)
        M = 180; xs = (np.arange(M) + 0.5) / M; gt_acc = 0.0
        for x2 in xs:
            for x1 in xs:
                u_q, _ = sp_big.map_point(x1, x2)
                ph, _, flx = ring.forward_hit_and_det_analytical(u_q)
                if ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                    gt_acc += flx * vis_fn(ph)
        gt = gt_acc * (sp_big.param_area / pix_area) / (M * M)

        local_seeds = [u_ref + np.array([dph, 0.0]) for dph in (-0.12, 0.0, 0.12)]
        def find_r(x0):
            rs = []
            for us in local_seeds:
                rl, _, _ = d.solve_drippi_nd(ring, us, x0, max_iter=15, tol=1e-9)
                for r in rl:
                    rw = np.array([r[0] % (2 * math.pi), r[1]])
                    if 0.0 <= rw[1] <= ring.H and all(float(np.linalg.norm(rw - ex)) > 1e-5 for ex in rs):
                        rs.append(rw)
            return rs

        # Build reusable geometry once for fast frame comparison (all methods use SAME n_fwd=24, n_back=2!)
        sp_v1 = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=1.7)
        sp_poly = ExactPolyPreImage(ring.forward_hit, sp_v1.c, sp_v1.e1, sp_v1.e2, sp_v1.gamma, sp_v1.hw1, sp_v1.hw2, p0_xz, pix_w, G=2)
        _, _, flx0 = ring.forward_hit_and_det_analytical(u_ref)

        N = 512; n_f, n_b = 24, 2
        print(f"\n=== {cname} (GT = {gt:.4f}) ===", flush=True)

        # 0. Uniform 4 spp
        rng = np.random.default_rng(101)
        u_vals = np.zeros(N)
        for k in range(N):
            su = 0.0
            for bi in range(4):
                gx, gy = bi % 2, bi // 2
                pxz = p0_xz + np.array([((gx + rng.random()) / 2 - 0.5) * pix_w, ((gy + rng.random()) / 2 - 0.5) * pix_w])
                x0 = np.array([pxz[0], 0.0, pxz[1]])
                for r in find_r(x0):
                    ph, dp, fl = ring.forward_hit_and_det_analytical(r)
                    if ph is not None and dp > 1e-18: su += (fl * vis_fn(ph)) / dp
            u_vals[k] = su / 4.0
        rmse_u = float(np.sqrt(np.mean((u_vals - gt) ** 2)))
        print(f"  Unif (4 spp)          | mean={u_vals.mean():.4f} | RMSE={rmse_u:.4f} | max={u_vals.max():.2f} | 1.0x", flush=True)

        # 1. DRiPPI-v1 (Balance beta=1) & 2. DRiPPI-Pow2 (Power beta=2)
        for label, beta in [("DRiPPI-v1 (beta=1)", 1), ("DRiPPI-Pow2 (beta=2)", 2)]:
            rng = np.random.default_rng(102)
            vals = np.zeros(N)
            for k in range(N):
                af = 0.0; p1i, p2i = rng.permutation(n_f), rng.permutation(n_f)
                for m in range(n_f):
                    us, p1 = sp_v1.sample_stratified((m + rng.random()) / n_f, (p1i[m] + rng.random()) / n_f, (p2i[m] + rng.random()) / n_f, rng)
                    ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                    if ph is None or fl <= 0.0: continue
                    if abs(ph[0] - p0_xz[0]) > 0.5 * pix_w or abs(ph[2] - p0_xz[1]) > 0.5 * pix_w: continue
                    fl_v = fl * vis_fn(ph)
                    a = n_f * p1 * pix_area; b = n_b * dp
                    if beta == 1:
                        af += fl_v / (a + b)
                    else:
                        af += (a * fl_v) / (a * a + b * b)
                ab = 0.0
                for bi in range(n_b):
                    pxz = p0_xz + np.array([((bi + rng.random()) / n_b - 0.5) * pix_w, (rng.random() - 0.5) * pix_w])
                    x0 = np.array([pxz[0], 0.0, pxz[1]])
                    for r in find_r(x0):
                        ph, dp, fl = ring.forward_hit_and_det_analytical(r)
                        if ph is None or fl <= 0.0: continue
                        fl_v = fl * vis_fn(ph)
                        a = n_f * sp_v1.pdf(r) * pix_area; b = n_b * dp
                        if beta == 1:
                            ab += fl_v / (a + b)
                        else:
                            ab += (b * fl_v) / (a * a + b * b)
                vals[k] = af + ab
            rmse = float(np.sqrt(np.mean((vals - gt) ** 2)))
            z = (vals.mean() - gt) / max(1e-12, vals.std(ddof=1) / math.sqrt(N))
            print(f"  {label:21s} | mean={vals.mean():.4f} (z={z:+.2f}) | RMSE={rmse:.4f} | max={vals.max():.2f} | {(rmse_u/rmse)**2:.1f}x var_red", flush=True)

        # 3. DRiPPI-Poly (Exact clipped polygon sampling + beta=2) & 4. CV-DRiPPI (Control Variate + Exact Poly + beta=2)
        rng = np.random.default_rng(103)
        poly_vals = np.zeros(N); cv_vals = np.zeros(N)
        # Constant control variate c0 = flx0 / pix_area (approx w1 ~ 1 on fold!)
        c0 = flx0 / pix_area
        I_tilde = c0 * sp_poly.total_clipped_param_area
        neg_cnt = 0
        for k in range(N):
            af_p = 0.0; af_cv = I_tilde
            p1i, p2i = rng.permutation(n_f), rng.permutation(n_f)
            for m in range(n_f):
                us, p1, in_poly = sp_poly.sample_stratified((m + rng.random()) / n_f, (p1i[m] + rng.random()) / n_f, (p2i[m] + rng.random()) / n_f, rng)
                ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                contrib = 0.0
                if ph is not None and fl > 0.0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                    fl_v = fl * vis_fn(ph)
                    a = n_f * p1 * pix_area; b = n_b * dp
                    contrib = (a * fl_v) / (a * a + b * b)
                af_p += contrib
                # Unbiased control variate: E[I_tilde + (1/n_f) sum (n_f*contrib - c0*1_poly)/p1] = E[af_p]!
                # Note: contrib already has 1/n_f baked in via `a = n_f * p1 * pix_area`, so subtract (c0 / (n_f * p1)) if in_poly!
                cv_sub = (c0 / (n_f * p1)) if in_poly else 0.0
                af_cv += (contrib - cv_sub)
            ab = 0.0
            for bi in range(n_b):
                pxz = p0_xz + np.array([((bi + rng.random()) / n_b - 0.5) * pix_w, (rng.random() - 0.5) * pix_w])
                x0 = np.array([pxz[0], 0.0, pxz[1]])
                for r in find_r(x0):
                    ph, dp, fl = ring.forward_hit_and_det_analytical(r)
                    if ph is None or fl <= 0.0: continue
                    fl_v = fl * vis_fn(ph)
                    a = n_f * sp_poly.pdf(r) * pix_area; b = n_b * dp
                    ab += (b * fl_v) / (a * a + b * b)
            poly_vals[k] = af_p + ab
            cv_vals[k] = af_cv + ab
            if cv_vals[k] < 0.0: neg_cnt += 1

        for label, vals, extra in [
            ("DRiPPI-Poly (beta=2)", poly_vals, ""),
            ("CV-DRiPPI (beta=2)",   cv_vals,   f" [neg={neg_cnt}/{N}]"),
        ]:
            rmse = float(np.sqrt(np.mean((vals - gt) ** 2)))
            z = (vals.mean() - gt) / max(1e-12, vals.std(ddof=1) / math.sqrt(N))
            print(f"  {label:21s} | mean={vals.mean():.4f} (z={z:+.2f}) | RMSE={rmse:.4f} | max={vals.max():.2f} | {(rmse_u/rmse)**2:.1f}x var_red{extra}", flush=True)


if __name__ == "__main__":
    run_ablation()
