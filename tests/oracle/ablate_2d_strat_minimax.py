"""
Testing True 2D-Stratified Manifold Sampling (`O(N^-3/4)` Theory!) vs. DRiPPI-v1 (`O(N^-1/2)`)
==============================================================================================
Tests whether replacing 1D Latin-Hypercube (`permutation`) with TRUE 2D Area Stratification
(m x m jittered 2D grid inside each cell of W_omega, ZERO extra rays, ZERO extra registers!)
breaks the O(N^-1/2) Monte Carlo barrier toward the information-theoretic O(N^-3/4) minimax floor!
"""
import math
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drippi_oracle as d


def sample_2d_strat_cell(sp, cell_j, cell_i, gx, gy, m_sub, rng):
    """True 2D stratified sample inside cell (cell_j, cell_i)'s sub-box or full cell."""
    sb = sp.subboxes[cell_j][cell_i]
    xi1 = (gx + rng.random()) / m_sub
    xi2 = (gy + rng.random()) / m_sub
    if sb is not None and rng.random() < sp.p_sub:
        lu = sb[0] + xi1 * (sb[1] - sb[0])
        lv = sb[2] + xi2 * (sb[3] - sb[2])
    else:
        lu, lv = xi1, xi2
    q, _ = sp.map_point((cell_i + lu) / sp.G, (cell_j + lv) / sp.G)
    return q, sp.pdf(q)


def sample_2d_strat_pure_grid(sp, gx, gy, M_grid, rng):
    """True 2D stratified jittered grid across the ENTIRE parabolic window W_omega (uniform p1 = 1/area,
    100% pure 2D area stratification — ZERO subbox random coin-flip noise!)."""
    xi1 = (gx + rng.random()) / M_grid
    xi2 = (gy + rng.random()) / M_grid
    q, _ = sp.map_point(xi1, xi2)
    return q, 1.0 / sp.param_area


def run_strat_test():
    ring = d.ReflectiveRingOptic()
    u_f, x0_f, n_lit, _, u_c, x0_c = d.find_ring_fold_and_cusp(ring)
    pix_w = 0.004; pix_area = pix_w * pix_w

    for cname, p0_3d, u_ref in [
        ("A2_Lit (+0.25px)",  x0_f + 0.25 * pix_w * n_lit, u_f),
        ("A2_Dark (-0.30px)", x0_f - 0.30 * pix_w * n_lit, u_f),
        ("A3_Cusp (0.00px)",  x0_c.copy(),                 u_c),
    ]:
        p0_xz = p0_3d[[0, 2]]
        sp_big = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=3.2)
        Mgt = 200; xs = (np.arange(Mgt) + 0.5) / Mgt; gt_acc = 0.0
        for x2 in xs:
            for x1 in xs:
                u_q, _ = sp_big.map_point(x1, x2)
                ph, _, flx = ring.forward_hit_and_det_analytical(u_q)
                if ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                    gt_acc += flx
        gt = gt_acc * (sp_big.param_area / pix_area) / (Mgt * Mgt)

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

        sp = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=1.7)
        # Tight bounding box around the 4 cells' active subboxes (deterministic, zero random coin flip!)
        u_lo, u_hi, v_lo, v_hi = 1.0, 0.0, 1.0, 0.0
        for j in range(2):
            for i in range(2):
                sb = sp.subboxes[j][i]
                if sb is not None:
                    u_lo = min(u_lo, (i + sb[0]) / 2.0); u_hi = max(u_hi, (i + sb[1]) / 2.0)
                    v_lo = min(v_lo, (j + sb[2]) / 2.0); v_hi = max(v_hi, (j + sb[3]) / 2.0)
        if u_hi <= u_lo or v_hi <= v_lo:
            u_lo, u_hi, v_lo, v_hi = 0.0, 1.0, 0.0, 1.0
        tight_area = (u_hi - u_lo) * (v_hi - v_lo) * sp.param_area
        def pdf_tight(q):
            inv = sp.invert_point(q)
            if inv is None: return 0.0
            xi1, xi2, _ = inv
            if u_lo <= xi1 <= u_hi and v_lo <= xi2 <= v_hi:
                return 1.0 / tight_area
            return 0.0

        print(f"\n=== {cname} (GT = {gt:.4f} | tight box frac = {tight_area/sp.param_area:.2f}) ===", flush=True)
        # Compare across N_fwd = 16 (4x4), 64 (8x8), 256 (16x16) with 2D-stratified N_back = 1, 4, 16!
        configs = [(4, 1), (8, 2), (16, 4)]  # M_fwd x M_fwd forward, M_back x M_back backward
        N_trials = 256
        rmses_v1, rmses_2d_full, rmses_2d_tight = [], [], []
        for Mf, Mb in configs:
            n_f = Mf * Mf; n_b = Mb * Mb
            rng = np.random.default_rng(800 + Mf)
            arr_v1 = np.zeros(N_trials); arr_full = np.zeros(N_trials); arr_tight = np.zeros(N_trials)
            for t in range(N_trials):
                # 1. DRiPPI-v1 (Latin-Hypercube + random p_sub coin flip)
                af = 0.0; p1i, p2i = rng.permutation(n_f), rng.permutation(n_f)
                for m in range(n_f):
                    us, p1 = sp.sample_stratified((m + rng.random()) / n_f, (p1i[m] + rng.random()) / n_f, (p2i[m] + rng.random()) / n_f, rng)
                    ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                    if ph is not None and fl > 0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                        af += fl / (n_f * p1 * pix_area + n_b * dp)
                ab = 0.0
                for gy in range(Mb):
                    for gx in range(Mb):
                        pxz = p0_xz + np.array([((gx + rng.random()) / Mb - 0.5) * pix_w, ((gy + rng.random()) / Mb - 0.5) * pix_w])
                        for r in find_r(np.array([pxz[0], 0.0, pxz[1]])):
                            _, dp, fl = ring.forward_hit_and_det_analytical(r)
                            if fl > 0: ab += fl / (n_f * sp.pdf(r) * pix_area + n_b * dp)
                arr_v1[t] = af + ab

                # 2. 2D-Stratified FULL W_omega (Mf x Mf deterministic 2D jittered grid, ZERO coin flips!)
                af = 0.0; p1_full = 1.0 / sp.param_area
                for gy in range(Mf):
                    for gx in range(Mf):
                        us, _ = sp.map_point((gx + rng.random()) / Mf, (gy + rng.random()) / Mf)
                        ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                        if ph is not None and fl > 0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                            af += fl / (n_f * p1_full * pix_area + n_b * dp)
                ab = 0.0
                for gy in range(Mb):
                    for gx in range(Mb):
                        pxz = p0_xz + np.array([((gx + rng.random()) / Mb - 0.5) * pix_w, ((gy + rng.random()) / Mb - 0.5) * pix_w])
                        for r in find_r(np.array([pxz[0], 0.0, pxz[1]])):
                            _, dp, fl = ring.forward_hit_and_det_analytical(r)
                            p1r = p1_full if sp.invert_point(r) is not None else 0.0
                            if fl > 0: ab += fl / (n_f * p1r * pix_area + n_b * dp)
                arr_full[t] = af + ab

                # 3. 2D-Stratified TIGHT Clipped Box (Mf x Mf deterministic 2D jittered grid inside clipped AABB, ZERO coin flips!)
                af = 0.0; p1_t = 1.0 / tight_area
                for gy in range(Mf):
                    for gx in range(Mf):
                        xi1 = u_lo + ((gx + rng.random()) / Mf) * (u_hi - u_lo)
                        xi2 = v_lo + ((gy + rng.random()) / Mf) * (v_hi - v_lo)
                        us, _ = sp.map_point(xi1, xi2)
                        ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                        if ph is not None and fl > 0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                            af += fl / (n_f * p1_t * pix_area + n_b * dp)
                ab = 0.0
                for gy in range(Mb):
                    for gx in range(Mb):
                        pxz = p0_xz + np.array([((gx + rng.random()) / Mb - 0.5) * pix_w, ((gy + rng.random()) / Mb - 0.5) * pix_w])
                        for r in find_r(np.array([pxz[0], 0.0, pxz[1]])):
                            _, dp, fl = ring.forward_hit_and_det_analytical(r)
                            if fl > 0: ab += fl / (n_f * pdf_tight(r) * pix_area + n_b * dp)
                arr_tight[t] = af + ab

            r1 = float(np.sqrt(np.mean((arr_v1 - gt) ** 2)))
            r2 = float(np.sqrt(np.mean((arr_full - gt) ** 2)))
            r3 = float(np.sqrt(np.mean((arr_tight - gt) ** 2)))
            z3 = (arr_tight.mean() - gt) / (arr_tight.std(ddof=1) / math.sqrt(N_trials))
            rmses_v1.append(r1); rmses_2d_full.append(r2); rmses_2d_tight.append(r3)
            print(f"  N_f={n_f:3d}, N_b={n_b:2d} | v1(LH+subbox) RMSE={r1:.4f} | 2D-Full RMSE={r2:.4f} ({(r1/r2)**2:4.1f}x) | 2D-TightBox RMSE={r3:.4f} (z={z3:+.2f}, {(r1/r3)**2:4.1f}x vs v1!)", flush=True)

        ns = np.log(np.array([16.0, 64.0, 256.0]))
        s1 = float(np.polyfit(ns, np.log(rmses_v1), 1)[0])
        s2 = float(np.polyfit(ns, np.log(rmses_2d_full), 1)[0])
        s3 = float(np.polyfit(ns, np.log(rmses_2d_tight), 1)[0])
        print(f"  --> LOG-LOG RMSE SLOPES: v1={s1:+.3f} (O(N^-0.50)) | 2D-Full={s2:+.3f} | 2D-TightBox={s3:+.3f} (Theory: -0.750!!)", flush=True)


if __name__ == "__main__":
    run_strat_test()
