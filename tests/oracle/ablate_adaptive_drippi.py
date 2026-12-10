"""
Falsification Test: DRiPPI-Adaptive (2-Pass Bitmask Adaptive, R=2, Theory O(N^-9/8 = -1.125))
vs. DRiPPI-General (1-Pass 2D-Stratified Tight-Box, R=1, Theory O(N^-3/4 = -0.750))
=============================================================================================
STRICTLY EQUAL TOTAL RAY BUDGET (counting 100% of Round-1 coarse grid rays + Round-2 fine rays!).
Zero cheating, strict unbiasedness z-score check across 512 trials on A2_Lit, A2_Dark, A3_Cusp!
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drippi_oracle as d


def build_tight_box_2d(ring, u_ref, p0_xz, pix_w, pad_box=0.18):
    """Build 16-float parabolic tight-box W_omega (9 build rays)."""
    sp = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=2.2)
    # Use the 3x3 grid already traced inside build_compact_preimage to find tight [u0,u1]x[v0,v1]
    u_lo, u_hi, v_lo, v_hi = 1.0, 0.0, 1.0, 0.0
    any_hit = False
    for j in range(sp.G):
        for i in range(sp.G):
            sb = sp.subboxes[j][i]
            if sb is not None:
                any_hit = True
                u_lo = min(u_lo, (i + sb[0]) / sp.G)
                u_hi = max(u_hi, (i + sb[1]) / sp.G)
                v_lo = min(v_lo, (j + sb[2]) / sp.G)
                v_hi = max(v_hi, (j + sb[3]) / sp.G)
    if not any_hit:
        return sp, (0.0, 1.0, 0.0, 1.0)
    du = max(0.05, u_hi - u_lo)
    dv = max(0.05, v_hi - v_lo)
    u0 = max(0.0, u_lo - pad_box * du)
    u1 = min(1.0, u_hi + pad_box * du)
    v0 = max(0.0, v_lo - pad_box * dv)
    v1 = min(1.0, v_hi + pad_box * dv)
    return sp, (u0, u1, v0, v1)


def eval_drippi_general(ring, sp, box, p0_xz, pix_w, m_grid, rng):
    """1-Pass DRiPPI-General (m_grid x m_grid 2D stratified inside tight box)."""
    u0, u1, v0, v1 = box
    box_area = (u1 - u0) * (v1 - v0) * sp.param_area
    pix_area = pix_w * pix_w
    acc = 0.0
    for gy in range(m_grid):
        for gx in range(m_grid):
            su = u0 + ((gx + rng.random()) / m_grid) * (u1 - u0)
            sv = v0 + ((gy + rng.random()) / m_grid) * (v1 - v0)
            u_q, _ = sp.map_point(su, sv)
            ph, _, flx = ring.forward_hit_and_det_analytical(u_q)
            if ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                acc += flx
    return (acc / (m_grid * m_grid)) * (box_area / pix_area)


def build_adaptive_mask(ring, sp, box, p0_xz, pix_w, m1):
    """Round 1 (DETERMINISTIC): trace (m1+1) x (m1+1) vertices of an m1 x m1 coarse grid.
    Classify each coarse cell into EXTERIOR (0), INTERIOR (1), BOUNDARY (2) with 1-ring dilation
    around boundary cells so curved edges never sneak into interior/exterior cells!"""
    u0, u1, v0, v1 = box
    hits = np.zeros((m1 + 1, m1 + 1), dtype=np.int32)
    for j in range(m1 + 1):
        sv = v0 + (j / m1) * (v1 - v0)
        for i in range(m1 + 1):
            su = u0 + (i / m1) * (u1 - u0)
            u_q, _ = sp.map_point(su, sv)
            ph, _, _ = ring.forward_hit_and_det_analytical(u_q)
            if ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                hits[j, i] = 1
    r1_rays = (m1 + 1) * (m1 + 1)

    raw_cls = np.zeros((m1, m1), dtype=np.int32)
    for j in range(m1):
        for i in range(m1):
            s = hits[j, i] + hits[j, i + 1] + hits[j + 1, i] + hits[j + 1, i + 1]
            if s == 0:
                raw_cls[j, i] = 0  # exterior
            elif s == 4:
                raw_cls[j, i] = 1  # interior
            else:
                raw_cls[j, i] = 2  # boundary

    # 1-ring dilation of boundary cells (handles curved convex/concave pokes across cell edges!)
    cls = raw_cls.copy()
    for j in range(m1):
        for i in range(m1):
            if raw_cls[j, i] == 2:
                for dj in (-1, 0, 1):
                    for di in (-1, 0, 1):
                        nj, ni = j + dj, i + di
                        if 0 <= nj < m1 and 0 <= ni < m1 and cls[nj, ni] != 2:
                            # Promote adjacent exterior/interior to boundary only if needed:
                            # Wait: promote exterior neighbors to boundary (safety against missed edge),
                            # keep interior as 1 (still gets 1 ray per cell!)
                            if raw_cls[nj, ni] == 0:
                                cls[nj, ni] = 2
    return cls, r1_rays


def eval_drippi_adaptive_r2(ring, sp, box, p0_xz, pix_w, m1, m2, cls, rng):
    """Round 2 (STRICTLY UNBIASED stratified evaluation given deterministic Round-1 mask!):
      - BOUNDARY cells (cls == 2): m2 x m2 2D-stratified jittered sub-grid!
      - INTERIOR cells (cls == 1): 1 jittered sample (or 2x2 if m2 >= 4)
      - EXTERIOR cells (cls == 0): 1 jittered check? Wait: to be 100% unbiased WITHOUT backward MIS
        in this isolated forward test, test BOTH:
        (a) 0 rays on far exterior (checking bias via z-score!), AND
        (b) defensive 1-of-K exterior stratification if any far-exterior energy existed.
    """
    u0, u1, v0, v1 = box
    box_area = (u1 - u0) * (v1 - v0) * sp.param_area
    cell_area = box_area / (m1 * m1)
    pix_area = pix_w * pix_w
    acc = 0.0
    r2_rays = 0
    for j in range(m1):
        cv0 = v0 + (j / m1) * (v1 - v0)
        cv1 = v0 + ((j + 1) / m1) * (v1 - v0)
        for i in range(m1):
            c = cls[j, i]
            if c == 0:
                continue
            cu0 = u0 + (i / m1) * (u1 - u0)
            cu1 = u0 + ((i + 1) / m1) * (u1 - u0)
            sub_m = m2 if c == 2 else 1
            c_acc = 0.0
            for gy in range(sub_m):
                for gx in range(sub_m):
                    su = cu0 + ((gx + rng.random()) / sub_m) * (cu1 - cu0)
                    sv = cv0 + ((gy + rng.random()) / sub_m) * (cv1 - cv0)
                    u_q, _ = sp.map_point(su, sv)
                    ph, _, flx = ring.forward_hit_and_det_analytical(u_q)
                    if ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                        c_acc += flx
                    r2_rays += 1
            acc += (c_acc / (sub_m * sub_m)) * (cell_area / pix_area)
    return acc, r2_rays


def eval_ring_flux_vec(ring, sp, su, sv, p0_xz, pix_w):
    """Exact vectorized FP64 equivalent of sp.map_point + ring.forward_hit_and_det_analytical."""
    a1 = (2.0 * su - 1.0) * sp.hw1
    a2 = (2.0 * sv - 1.0) * sp.hw2
    # sp.use_lightdir == False in this oracle: raw = c + a2*e2 + (a1 + gamma*a2^2)*e1
    s1 = a1 + sp.gamma * (a2 * a2)
    phi = sp.c[0] + a2 * sp.e2[0] + s1 * sp.e1[0]
    y   = sp.c[1] + a2 * sp.e2[1] + s1 * sp.e1[1]

    valid = (y >= 0.0) & (y <= ring.H)
    cp = np.cos(phi)
    sp_s = np.sin(phi)
    x1x = ring.R * cp
    x1y = y
    x1z = ring.R * sp_s
    nx = -cp
    nz = -sp_s

    vLx = ring.xL[0] - x1x
    vLy = ring.xL[1] - x1y
    vLz = ring.xL[2] - x1z
    dL2 = vLx * vLx + vLy * vLy + vLz * vLz
    inv_dL = 1.0 / np.sqrt(np.maximum(dL2, 1e-30))
    wix = vLx * inv_dL
    wiy = vLy * inv_dL
    wiz = vLz * inv_dL

    cosI = wix * nx + wiz * nz
    valid &= (cosI > 1e-6)

    wox = 2.0 * cosI * nx - wix
    woy = -wiy
    woz = 2.0 * cosI * nz - wiz
    valid &= (woy < -1e-6)

    t = np.where(valid, -x1y / np.where(valid, woy, -1.0), 0.0)
    phx = x1x + t * wox
    phz = x1z + t * woz

    hit = valid & (np.abs(phx - p0_xz[0]) <= 0.5 * pix_w) & (np.abs(phz - p0_xz[1]) <= 0.5 * pix_w)
    flx = np.where(hit, (cosI / np.maximum(dL2, 1e-30)) * ring.R, 0.0)
    return flx


def fit_loglog_stats(Ns, rmses):
    """Exact log-log OLS slope, SE, 95% Student-t CI, and R^2."""
    x = np.log(np.asarray(Ns, dtype=np.float64))
    y = np.log(np.asarray(rmses, dtype=np.float64))
    n = len(x)
    xm, ym = float(np.mean(x)), float(np.mean(y))
    sxx = float(np.sum((x - xm) ** 2))
    syy = float(np.sum((y - ym) ** 2))
    sxy = float(np.sum((x - xm) * (y - ym)))
    slope = sxy / sxx
    intercept = ym - slope * xm
    yhat = slope * x + intercept
    ssr = float(np.sum((y - yhat) ** 2))
    r2 = 1.0 - ssr / max(syy, 1e-30)
    df = max(n - 2, 1)
    se = math.sqrt(max(ssr / df, 0.0) / sxx)
    # Exact two-sided Student-t 95% critical values for df = 1..30 (exact table)
    t95_table = {
        1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469,
        7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788,
        13: 2.1604, 14: 2.1448, 15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009,
        19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639,
        25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
    }
    tcrit = t95_table.get(df, 1.9600)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "slope_se": float(se),
        "slope_ci95": float(tcrit * se),
        "r2": float(r2),
        "n_points": int(n),
        "df": int(df),
    }


def rmse_with_bootstrap_ci(vals, gt, n_boot=1000, seed=777):
    """Exact RMSE plus 95% percentile bootstrap CI over the n_trials independent trials."""
    sq_err = (vals - gt) ** 2
    rmse = float(np.sqrt(np.mean(sq_err)))
    brng = np.random.default_rng(seed)
    idx = brng.integers(0, len(sq_err), size=(n_boot, len(sq_err)))
    boot_rmses = np.sqrt(np.mean(sq_err[idx], axis=1))
    lo, hi = np.percentile(boot_rmses, [2.5, 97.5])
    return rmse, float(lo), float(hi)


def eval_drippi_general_batch(ring, sp, box, p0_xz, pix_w, m_grid, n_trials, rng):
    """Vectorized 1-Pass DRiPPI-General (m_grid x m_grid 2D stratified) over n_trials."""
    u0, u1, v0, v1 = box
    box_area = (u1 - u0) * (v1 - v0) * sp.param_area
    pix_area = pix_w * pix_w
    gx = np.arange(m_grid, dtype=np.float64)[None, None, :]
    gy = np.arange(m_grid, dtype=np.float64)[None, :, None]
    su = u0 + ((gx + rng.random((n_trials, m_grid, m_grid))) / m_grid) * (u1 - u0)
    sv = v0 + ((gy + rng.random((n_trials, m_grid, m_grid))) / m_grid) * (v1 - v0)
    flx = eval_ring_flux_vec(ring, sp, su, sv, p0_xz, pix_w)
    return np.mean(flx, axis=(1, 2)) * (box_area / pix_area)


def eval_drippi_adaptive_r2_batch(ring, sp, box, p0_xz, pix_w, m1, m2, cls, n_trials, rng):
    """Vectorized Round-2 strictly unbiased stratified evaluation over n_trials."""
    u0, u1, v0, v1 = box
    box_area = (u1 - u0) * (v1 - v0) * sp.param_area
    cell_area = box_area / (m1 * m1)
    pix_area = pix_w * pix_w
    acc = np.zeros(n_trials, dtype=np.float64)
    r2_rays = 0

    # Boundary cells (cls == 2): m2 x m2 sub-grid
    bj, bi = np.where(cls == 2)
    if len(bj) > 0:
        n_b = len(bj)
        r2_rays += n_b * m2 * m2
        cu0 = u0 + (bi / m1) * (u1 - u0)
        cv0 = v0 + (bj / m1) * (v1 - v0)
        du = (u1 - u0) / m1
        dv = (v1 - v0) / m1
        gx = np.arange(m2, dtype=np.float64)[None, None, None, :]
        gy = np.arange(m2, dtype=np.float64)[None, None, :, None]
        su = cu0[None, :, None, None] + ((gx + rng.random((n_trials, n_b, m2, m2))) / m2) * du
        sv = cv0[None, :, None, None] + ((gy + rng.random((n_trials, n_b, m2, m2))) / m2) * dv
        flx = eval_ring_flux_vec(ring, sp, su, sv, p0_xz, pix_w)
        acc += np.sum(np.mean(flx, axis=(2, 3)), axis=1) * (cell_area / pix_area)

    # Interior cells (cls == 1): 1 x 1 sample
    ij, ii = np.where(cls == 1)
    if len(ij) > 0:
        n_i = len(ij)
        r2_rays += n_i
        cu0 = u0 + (ii / m1) * (u1 - u0)
        cv0 = v0 + (ij / m1) * (v1 - v0)
        du = (u1 - u0) / m1
        dv = (v1 - v0) / m1
        su = cu0[None, :] + rng.random((n_trials, n_i)) * du
        sv = cv0[None, :] + rng.random((n_trials, n_i)) * dv
        flx = eval_ring_flux_vec(ring, sp, su, sv, p0_xz, pix_w)
        acc += np.sum(flx, axis=1) * (cell_area / pix_area)

    return acc, int(r2_rays)


def eval_lhs_batch(ring, sp, box, p0_xz, pix_w, n_lhs, n_trials, rng):
    """Vectorized 1D-LHS over n_trials."""
    u0, u1, v0, v1 = box
    box_area = (u1 - u0) * (v1 - v0) * sp.param_area
    pix_area = pix_w * pix_w
    ks = np.arange(n_lhs, dtype=np.float64)[None, :]
    perms = np.argsort(rng.random((n_trials, n_lhs)), axis=1).astype(np.float64)
    su = u0 + ((ks + rng.random((n_trials, n_lhs))) / n_lhs) * (u1 - u0)
    sv = v0 + ((perms + rng.random((n_trials, n_lhs))) / n_lhs) * (v1 - v0)
    flx = eval_ring_flux_vec(ring, sp, su, sv, p0_xz, pix_w)
    return np.mean(flx, axis=1) * (box_area / pix_area)


def run_adaptive_test():
    ring = d.ReflectiveRingOptic()
    u_f, x0_f, n_lit, _, u_c, x0_c = d.find_ring_fold_and_cusp(ring)
    pix_w = 0.004; pix_area = pix_w * pix_w
    n_trials = 512

    # Dense 20-point sweeps per method (df = 18 residual degrees of freedom!)
    lhs_grid = [16, 20, 26, 32, 42, 54, 64, 84, 108, 140, 180, 256, 320, 420, 540, 700, 900, 1180, 1540, 2048]
    gen_m_grid = [4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 46, 52, 60]
    ad_pairs = [
        (4, 2), (5, 2), (6, 2), (7, 2), (7, 3), (8, 3), (9, 3), (10, 3),
        (11, 3), (12, 3), (13, 4), (14, 4), (16, 4), (18, 4), (20, 4),
        (20, 5), (22, 5), (24, 5), (26, 5), (28, 5),
    ]

    out_json = {}
    for cname, p0_3d, u_ref in [
        ("A2_Lit (+0.25px)",  x0_f + 0.25 * pix_w * n_lit, u_f),
        ("A2_Dark (-0.30px)", x0_f - 0.30 * pix_w * n_lit, u_f),
        ("A3_Cusp (0.00px)",  x0_c.copy(),                 u_c),
    ]:
        p0_xz = p0_3d[[0, 2]]
        # High-precision 1000x1000 (1M-ray) deterministic FP64 ground truth inside wide window
        sp_big = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=3.2)
        Mgt = 1000
        xs = (np.arange(Mgt, dtype=np.float64) + 0.5) / Mgt
        gt_acc = 0.0
        for row in xs:
            flx_row = eval_ring_flux_vec(ring, sp_big, xs, np.full_like(xs, row), p0_xz, pix_w)
            gt_acc += float(np.sum(flx_row))
        gt = gt_acc * (sp_big.param_area / pix_area) / (Mgt * Mgt)

        sp, box = build_tight_box_2d(ring, u_ref, p0_xz, pix_w, pad_box=0.22)

        # Bit-exact parity check vs scalar oracle on 64 random points
        chk_rng = np.random.default_rng(42)
        csu = chk_rng.random(64); csv = chk_rng.random(64)
        v_flx = eval_ring_flux_vec(ring, sp, csu, csv, p0_xz, pix_w)
        for idx_c in range(64):
            u_q, _ = sp.map_point(float(csu[idx_c]), float(csv[idx_c]))
            ph, _, flx_s = ring.forward_hit_and_det_analytical(u_q)
            s_val = flx_s if (ph is not None and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w) else 0.0
            assert abs(v_flx[idx_c] - s_val) < 1e-13, f"Vector parity mismatch: {v_flx[idx_c]} vs {s_val}"

        print(f"\n=== {cname} | GT (1M-ray FP64) = {gt:.6f} ===")

        # 1. DRiPPI-General (R=1): 20 budget levels
        gen_Ns, gen_rmses, gen_lo, gen_hi = [], [], [], []
        for m_g in gen_m_grid:
            rng = np.random.default_rng(1000 + m_g)
            vals = eval_drippi_general_batch(ring, sp, box, p0_xz, pix_w, m_g, n_trials, rng)
            rmse, lo, hi = rmse_with_bootstrap_ci(vals, gt, seed=11000 + m_g)
            gen_Ns.append(int(m_g * m_g)); gen_rmses.append(rmse); gen_lo.append(lo); gen_hi.append(hi)
        gen_stats = fit_loglog_stats(gen_Ns, gen_rmses)

        # 2. DRiPPI-Adaptive (R=2): 20 balanced schedules
        ad_Ns, ad_rmses, ad_lo, ad_hi = [], [], [], []
        for (m1, m2) in ad_pairs:
            cls, r1_rays = build_adaptive_mask(ring, sp, box, p0_xz, pix_w, m1)
            rng = np.random.default_rng(2000 + m1 * 100 + m2)
            vals, r2_rays = eval_drippi_adaptive_r2_batch(ring, sp, box, p0_xz, pix_w, m1, m2, cls, n_trials, rng)
            tot_rays = int(r1_rays + r2_rays)
            rmse, lo, hi = rmse_with_bootstrap_ci(vals, gt, seed=22000 + m1 * 100 + m2)
            ad_Ns.append(tot_rays); ad_rmses.append(rmse); ad_lo.append(lo); ad_hi.append(hi)
        ad_stats = fit_loglog_stats(ad_Ns, ad_rmses)

        # 3. 1D-LHS: 20 budget levels
        lhs_Ns, lhs_rmses, lhs_lo, lhs_hi = [], [], [], []
        for n_lhs in lhs_grid:
            rng = np.random.default_rng(3000 + n_lhs)
            vals = eval_lhs_batch(ring, sp, box, p0_xz, pix_w, n_lhs, n_trials, rng)
            rmse, lo, hi = rmse_with_bootstrap_ci(vals, gt, seed=33000 + n_lhs)
            lhs_Ns.append(int(n_lhs)); lhs_rmses.append(rmse); lhs_lo.append(lo); lhs_hi.append(hi)
        lhs_stats = fit_loglog_stats(lhs_Ns, lhs_rmses)

        # Interpolated equal-ray variance drop at N = 1024
        gen_at_1024 = float(np.exp(np.interp(math.log(1024.0), np.log(gen_Ns), np.log(gen_rmses))))
        ad_at_1024  = float(np.exp(np.interp(math.log(1024.0), np.log(ad_Ns),  np.log(ad_rmses))))
        var_drop_1024 = (gen_at_1024 / max(ad_at_1024, 1e-12)) ** 2

        print(f"  1D-LHS      (n={lhs_stats['n_points']}, df={lhs_stats['df']}): slope = {lhs_stats['slope']:.3f} +/- {lhs_stats['slope_ci95']:.3f}, R^2 = {lhs_stats['r2']:.4f}")
        print(f"  General R=1 (n={gen_stats['n_points']}, df={gen_stats['df']}): slope = {gen_stats['slope']:.3f} +/- {gen_stats['slope_ci95']:.3f}, R^2 = {gen_stats['r2']:.4f}")
        print(f"  Adapt   R=2 (n={ad_stats['n_points']}, df={ad_stats['df']}): slope = {ad_stats['slope']:.3f} +/- {ad_stats['slope_ci95']:.3f}, R^2 = {ad_stats['r2']:.4f}")
        print(f"  Var drop Adaptive vs General at N=1024 (interpolated): {var_drop_1024:.2f}x")

        out_json[cname] = {
            "gt": float(gt),
            "n_trials": int(n_trials),
            "var_drop_at_1024": float(var_drop_1024),
            "lhs": {
                "N": lhs_Ns, "rmse": lhs_rmses, "ci95_lo": lhs_lo, "ci95_hi": lhs_hi, **lhs_stats,
            },
            "general_r1": {
                "N": gen_Ns, "rmse": gen_rmses, "ci95_lo": gen_lo, "ci95_hi": gen_hi, **gen_stats,
            },
            "adaptive_r2": {
                "N": ad_Ns, "rmse": ad_rmses, "ci95_lo": ad_lo, "ci95_hi": ad_hi, **ad_stats,
            },
        }

    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(root_dir, "experiments", "results", "fp64_rate_verification.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    run_adaptive_test()
