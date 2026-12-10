"""
TESTING THE BIG DISCOVERY: Domain-Partitioned DRiPPI (`w1 = 1_{W_omega}`, ZERO `detLight` on Forward Rays!)
& Domain-Partitioned Biquadratic Control-Variate DRiPPI (`DP-Q2-CV`)!
===========================================================================================================
Compare head-to-head (N=512, n_fwd=24, n_back=2, EXACT SAME 9 build rays!) on:
  1. A2_Lit (+0.25 px)
  2. A2_Dark (-0.30 px)
  3. A3_Cusp (0.00 px)
  4. A2_HalfShadow (50% occluded — using 9-build-ray visibility -> 100% independent of 24 fwd rays -> UNBIASED!)
  5. ADVERSARIAL Clipped-Fold (pad=0.65 intentionally too small so fold leaks outside W_omega -> stress-test DP vs MIS!)
"""
import math
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drippi_oracle as d
from ablate_q2_drippi import BiquadraticQ2PreImage, _lagrange3


def run_dp_test():
    ring = d.ReflectiveRingOptic()
    u_f, x0_f, n_lit, _, u_c, x0_c = d.find_ring_fold_and_cusp(ring)
    pix_w = 0.004; pix_area = pix_w * pix_w

    cases = [
        ("A2_Lit (+0.25px)",         x0_f + 0.25 * pix_w * n_lit, u_f, False, 1.7),
        ("A2_Dark (-0.30px)",        x0_f - 0.30 * pix_w * n_lit, u_f, False, 1.7),
        ("A3_Cusp (0.00px)",         x0_c.copy(),                 u_c, False, 1.7),
        ("A2_HalfShadow (50%)",      x0_f + 0.25 * pix_w * n_lit, u_f, True,  1.7),
        ("ADVERSARIAL_Clipped(0.6)", x0_f + 0.25 * pix_w * n_lit, u_f, False, 0.6),
    ]

    for cname, p0_3d, u_ref, half_shadow, pad_val in cases:
        p0_xz = p0_3d[[0, 2]]
        def vis_fn(ph): return 0.0 if (half_shadow and ph[0] < p0_xz[0]) else 1.0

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

        sp_v1 = d.build_compact_preimage(ring.forward_hit, u_ref, p0_xz, pix_w, G=2, use_lightdir=False, pad=pad_val)
        sp_q2 = BiquadraticQ2PreImage(ring.forward_hit, sp_v1.c, sp_v1.e1, sp_v1.e2, sp_v1.gamma, sp_v1.hw1, sp_v1.hw2, p0_xz, pix_w, M_alu=16, p_def=0.10)

        # Build-ray-only visibility + flux on the 9 grid nodes (100% independent of forward samples -> ZERO bias!)
        vis_grid = np.zeros((3, 3))
        flx_grid = np.zeros((3, 3))
        for j in range(3):
            for i in range(3):
                q, _ = sp_q2.map_point(i / 2.0, j / 2.0)
                ph, _, fl = ring.forward_hit_and_det_analytical(q)
                if ph is not None:
                    vis_grid[j, i] = vis_fn(ph)
                    flx_grid[j, i] = fl
        # Bilinear/constant visibility-weighted Q2 surrogate on the M x M ALU grid!
        ts = (np.arange(sp_q2.M) + 0.5) / sp_q2.M
        L1 = np.array([_lagrange3(t) for t in ts])
        tmp_f = np.einsum('ja,ab->jb', L1, flx_grid)
        flx_alu = np.einsum('ib,jb->ji', L1, tmp_f)
        # Use conservative bilinear interpolation for visibility (stays in [0, 1]!)
        vis_alu = np.zeros((sp_q2.M, sp_q2.M))
        for j in range(sp_q2.M):
            v = ts[j] * 2.0; j0 = min(1, int(v)); fv = v - j0
            for i in range(sp_q2.M):
                u = ts[i] * 2.0; i0 = min(1, int(u)); fu = u - i0
                vis_alu[j, i] = ((1-fu)*(1-fv)*vis_grid[j0, i0] + fu*(1-fv)*vis_grid[j0, i0+1] +
                                 (1-fu)*fv*vis_grid[j0+1, i0] + fu*fv*vis_grid[j0+1, i0+1])
        surr_alu = np.where(sp_q2.in_exact, (flx_alu * vis_alu) / pix_area, 0.0)
        I_tilde = float(np.sum(surr_alu)) * sp_q2.cell_param_area

        N = 512; n_f, n_b = 24, 2
        print(f"\n=== {cname} (GT = {gt:.4f} | Q2-Vis Surrogate I_tilde = {I_tilde:.4f}) ===", flush=True)

        # 1. DRiPPI-v1 (Balance-Heuristic MIS, beta=1)
        rng = np.random.default_rng(301); v_mis = np.zeros(N)
        for k in range(N):
            af = 0.0; p1i, p2i = rng.permutation(n_f), rng.permutation(n_f)
            for m in range(n_f):
                us, p1 = sp_v1.sample_stratified((m + rng.random()) / n_f, (p1i[m] + rng.random()) / n_f, (p2i[m] + rng.random()) / n_f, rng)
                ph, dp, fl = ring.forward_hit_and_det_analytical(us)
                if ph is not None and fl > 0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                    af += (fl * vis_fn(ph)) / (n_f * p1 * pix_area + n_b * dp)
            ab = 0.0
            for bi in range(n_b):
                pxz = p0_xz + np.array([((bi + rng.random()) / n_b - 0.5) * pix_w, (rng.random() - 0.5) * pix_w])
                x0 = np.array([pxz[0], 0.0, pxz[1]])
                for r in find_r(x0):
                    ph, dp, fl = ring.forward_hit_and_det_analytical(r)
                    if ph is not None and fl > 0:
                        ab += (fl * vis_fn(ph)) / (n_f * sp_v1.pdf(r) * pix_area + n_b * dp)
            v_mis[k] = af + ab
        rmse_v1 = float(np.sqrt(np.mean((v_mis - gt) ** 2)))
        z_v1 = (v_mis.mean() - gt) / (v_mis.std(ddof=1) / math.sqrt(N))
        print(f"  DRiPPI-v1 (MIS beta=1)   | mean={v_mis.mean():.4f} (z={z_v1:+.2f}) | RMSE={rmse_v1:.4f} | max={v_mis.max():.2f} |   1.0x vs v1", flush=True)

        # 2. DP-Q2-IS (Domain-Partitioned: w1=1 in W, w2=1 outside W — ZERO detLight on forward rays!)
        # 3. DP-Q2-CV (Domain-Partitioned + Exact ALU Q2 Control Variate — ZERO detLight on forward rays!)
        rng = np.random.default_rng(302); v_dp = np.zeros(N); v_dpcv = np.zeros(N); neg_cnt = 0
        for k in range(N):
            af_dp = 0.0; af_cv = I_tilde
            p1i, p2i = rng.permutation(n_f), rng.permutation(n_f)
            for m in range(n_f):
                idx = min(sp_q2.M * sp_q2.M - 1, int(np.searchsorted(sp_q2.cdf, (m + rng.random()) / n_f)))
                jj, ii = divmod(idx, sp_q2.M)
                us, _ = sp_q2.map_point((ii + (p1i[m] + rng.random()) / n_f) / sp_q2.M,
                                        (jj + (p2i[m] + rng.random()) / n_f) / sp_q2.M)
                p1 = float(sp_q2.pmf[jj, ii] / sp_q2.cell_param_area)
                # Notice: ZERO detLight (dp) needed on forward rays!!
                ph, _, fl = ring.forward_hit_and_det_analytical(us)
                f_true = 0.0
                if ph is not None and fl > 0 and abs(ph[0] - p0_xz[0]) <= 0.5 * pix_w and abs(ph[2] - p0_xz[1]) <= 0.5 * pix_w:
                    f_true = (fl * vis_fn(ph)) / pix_area
                af_dp += f_true / (n_f * p1)
                af_cv += (f_true - float(surr_alu[jj, ii])) / (n_f * p1)
            ab = 0.0
            for bi in range(n_b):
                pxz = p0_xz + np.array([((bi + rng.random()) / n_b - 0.5) * pix_w, (rng.random() - 0.5) * pix_w])
                x0 = np.array([pxz[0], 0.0, pxz[1]])
                for r in find_r(x0):
                    if sp_q2.invert_point(r) is not None:
                        continue  # Strictly inside W_omega -> w2 = 0! (Zero division by detLight on fold!)
                    ph, dp, fl = ring.forward_hit_and_det_analytical(r)
                    if ph is not None and fl > 0 and dp > 1e-18:
                        ab += (fl * vis_fn(ph)) / (n_b * dp)
            v_dp[k] = af_dp + ab
            v_dpcv[k] = af_cv + ab
            if v_dpcv[k] < 0.0: neg_cnt += 1

        for lbl, arr, ex in [
            ("DP-Q2-IS (0 fwd detL!)", v_dp,   ""),
            ("DP-Q2-CV (0 fwd detL!)", v_dpcv, f" [neg={neg_cnt}/{N}]"),
        ]:
            rm = float(np.sqrt(np.mean((arr - gt) ** 2)))
            z = (arr.mean() - gt) / (arr.std(ddof=1) / math.sqrt(N))
            print(f"  {lbl:24s} | mean={arr.mean():.4f} (z={z:+.2f}) | RMSE={rm:.4f} | max={arr.max():.2f} | {(rmse_v1/rm)**2:5.1f}x vs v1!{ex}", flush=True)


if __name__ == "__main__":
    run_dp_test()
