"""
DRiPPI Caustics — Stage-2 Headless Vulkan 1.3 (VK_KHR_ray_query) Automated Benchmark Suite
==========================================================================================
Runs fair, counterbalanced (ABBA/BAAB) RTX 4090 benchmarks across all 5 scenes
(`pool_sds`, `ring_sds`, `crystal_sds`, `crystal_c0`, `pool_sd`) after the 3-critic
kernel evaluation audit:
  1. High-precision Double-Entry Forward SDS Ground-Truth References (4096 iters on
     pool scenes = 4.29B rays; 2048 iters on ring/crystal = 2.15B rays) with measured
     independent-seed split-half reference noise floor.
  2. Per-scene equal-time SPPM initial-radius `r0` optimization sweep (no 192-iter cap,
     2-step secant calibration to target total GPU ms) so SPPM is benchmarked at its
     genuinely optimal bias-variance operating point on every scene.
  3. Counterbalanced 6-run ABBA/BAAB medians + 95% CIs reporting TOTAL GPU time
     (`totalMs = gbufMs + methodMs`, with 1-ray primary G-buffer for SMS/SPPM/LT and
     5-ray EyePatch G-buffer for DRiPPI/SpecPoly*) across ALL methods including
     `DRiPPI-Instant` in the same session.
  4. Equal-GPU-Time Convergence Scaling Curves on `pool_sds` and `ring_sds` (including
     1-SPP 8x8-tiled SpecPoly* and optimal-r0 SPPM).
"""
import json
import math
import os
import subprocess
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE  = os.path.join(ROOT, "build", "out", "drippi_bench.exe")
SPV  = os.path.join(ROOT, "build", "spv")
OUT  = os.path.join(ROOT, "experiments", "results")
IMG  = os.path.join(OUT, "renders")
FIG  = os.path.join(ROOT, "figures")
os.makedirs(IMG, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def query_gpu_telemetry():
    try:
        res = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,driver_version,clocks.gr,temperature.gpu,power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        util = float(parts[5])
        return {
            "gpu_name": parts[0],
            "driver": parts[1],
            "clock_mhz": float(parts[2]),
            "temp_c": float(parts[3]),
            "power_w": float(parts[4]),
            "util_pct": util,
            "mem_mib": float(parts[6]),
            "contended_warning": util > 20.0,
        }
    except Exception as e:
        return {"error": str(e), "contended_warning": False}


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), dtype=np.float32).reshape(h, w, 3)[::-1].copy()


def tonemap_aces_srgb(img, exposure=1.0):
    x = np.maximum(img * exposure, 0.0)
    y = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    s = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-12), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def run_render(scene, method, width, height, out_prefix, extra_args, seed=42, exposure=1.0):
    cmd = [
        EXE, "--scene", scene, "--method", method,
        "--width", str(width), "--height", str(height),
        "--spv", SPV, "--out", out_prefix,
        "--seed", str(seed), "--exposure", str(exposure),
        "--causticOnly", "0",
    ] + [str(a) for a in extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    with open(out_prefix + ".json", "r") as f:
        meta = json.load(f)
    if "totalMs" not in meta:
        meta["totalMs"] = meta["gbufMs"] + meta["methodMs"]
    return meta, proc.stdout.strip()


def compute_metrics(img, ref, exposure, fold_mask):
    diff = img - ref
    hdr_rmse = float(np.sqrt(np.mean(diff * diff)))
    fold_rmse = float(np.sqrt(np.mean((diff[fold_mask]) ** 2)))
    lum_im  = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    lum_ref = 0.2126 * ref[:, :, 0] + 0.7152 * ref[:, :, 1] + 0.0722 * ref[:, :, 2]
    rel_mse = float(np.mean(((lum_im - lum_ref) ** 2) / ((lum_ref ** 2) + 1e-2)))
    im_s  = tonemap_aces_srgb(img, exposure).astype(np.float32)
    ref_s = tonemap_aces_srgb(ref, exposure).astype(np.float32)
    mse_s = float(np.mean((im_s - ref_s) ** 2))
    psnr  = float(10.0 * math.log10((255.0 * 255.0) / max(mse_s, 1e-12)))
    fold_mse_s = float(np.mean((im_s[fold_mask] - ref_s[fold_mask]) ** 2))
    fold_psnr  = float(10.0 * math.log10((255.0 * 255.0) / max(fold_mse_s, 1e-12)))
    flux_err_pct = 100.0 * (float(lum_im.mean()) - float(lum_ref.mean())) / max(float(lum_ref.mean()), 1e-12)
    return {
        "hdr_rmse": hdr_rmse,
        "fold_hdr_rmse": fold_rmse,
        "rel_mse": rel_mse,
        "srgb_psnr_db": psnr,
        "fold_srgb_psnr_db": fold_psnr,
        "flux_err_pct": flux_err_pct,
        "max_lum": float(lum_im.max()),
        "p999_lum": float(np.percentile(lum_im, 99.9)),
        "mean_lum": float(lum_im.mean()),
    }


def median_ci95(vals):
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    med = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci = 1.96 * std / math.sqrt(max(1, len(arr)))
    return med, ci


def calibrate_iters_secant(sc_name, method, W, H, probe_pfx, target_ms, base_args,
                           init_iters=32, min_it=8, max_it=4096, exp=1.0):
    """2-step multiplicative calibration matching totalMs to target_ms within ~5% (handles nonlinear shrinking r_k!)."""
    it = init_iters
    for _ in range(3):
        meta, _ = run_render(sc_name, method, W, H, probe_pfx,
                             ["--iters", it] + base_args, seed=101, exposure=exp)
        t_cur = max(meta["totalMs"], 0.1)
        ratio = target_ms / t_cur
        if 0.94 <= ratio <= 1.06:
            return it, t_cur
        it_next = max(min_it, min(max_it, int(round(it * ratio))))
        if it_next == it:
            return it, t_cur
        it = it_next
    meta, _ = run_render(sc_name, method, W, H, probe_pfx,
                         ["--iters", it] + base_args, seed=101, exposure=exp)
    return it, meta["totalMs"]


def calibrate_spp_secant(sc_name, method, W, H, probe_pfx, target_ms,
                         init_spp=4, min_spp=2, max_spp=128, exp=1.0):
    spp = init_spp
    for _ in range(2):
        meta, _ = run_render(sc_name, method, W, H, probe_pfx,
                             ["--spp", spp], seed=101, exposure=exp)
        t_cur = max(meta["totalMs"], 0.1)
        spp_next = max(min_spp, min(max_spp, int(round(spp * target_ms / t_cur))))
        if spp_next == spp:
            break
        spp = spp_next
    return spp


def optimize_sppm_r0(sc_name, W, H, probe_pfx, target_ms, ref_img, exp, fold_mask):
    """Per-scene equal-time SPPM r0 sweep to find the genuinely optimal bias-variance radius!"""
    r0_candidates = [0.002, 0.003, 0.004, 0.006, 0.008, 0.011, 0.015, 0.020]
    sweep_log = []
    best_r0 = 0.008
    best_it = 64
    best_rmse = 1e9
    for r0 in r0_candidates:
        it, t_ms = calibrate_iters_secant(
            sc_name, "sppm", W, H, probe_pfx, target_ms,
            ["--photons", 262144, "--radius", r0], init_iters=32, min_it=8, max_it=4096, exp=exp
        )
        meta, _ = run_render(sc_name, "sppm", W, H, probe_pfx,
                             ["--iters", it, "--photons", 262144, "--radius", r0], seed=202, exposure=exp)
        img = read_pfm(probe_pfx + ".pfm")
        met = compute_metrics(img, ref_img, exp, fold_mask)
        sweep_log.append({
            "r0": r0, "iters": it, "total_ms": meta["totalMs"],
            "hdr_rmse": met["hdr_rmse"], "srgb_psnr_db": met["srgb_psnr_db"],
            "max_lum": met["max_lum"], "overflows": meta["sppmOverflows"],
        })
        print(f"    [SPPM r0 sweep] r0={r0:.3f}m | iters={it:4d} | {meta['totalMs']:6.2f} ms | RMSE={met['hdr_rmse']:.4f} | PSNR={met['srgb_psnr_db']:.2f} dB | maxL={met['max_lum']:.2f}", flush=True)
        if met["hdr_rmse"] < best_rmse and meta["sppmOverflows"] == 0:
            best_rmse = met["hdr_rmse"]
            best_r0 = r0
            best_it = it
    print(f"  => Optimal SPPM on {sc_name}: r0={best_r0:.3f}m, iters={best_it} (probe RMSE={best_rmse:.4f})", flush=True)
    return best_r0, best_it, sweep_log


def main():
    t0 = time.time()
    W, H = 768, 768
    tel_before = query_gpu_telemetry()
    print(f"GPU Telemetry (before): {tel_before}", flush=True)

    # Warm GPU clocks once before any measurement
    run_render("pool_sds", "drippi_fast", W, H, os.path.join(IMG, "_warmup"),
               ["--spp", 1, "--nfwd", 16, "--nback", 1], seed=1, exposure=1.0)

    # (scene_name, exposure, ref_iters)
    scenes_cfg = [
        ("pool_sds",    1.0, 4096),
        ("ring_sds",    3.0, 2048),
        ("crystal_sds", 1.2, 2048),
        ("crystal_c0",  1.2, 2048),
        ("pool_sd",     1.0, 4096),
    ]

    summary = {
        "resolution": [W, H],
        "timing_metric": "totalMs = gbufMs + methodMs",
        "telemetry_before": tel_before,
        "scenes": {},
        "convergence_curves": {},
    }
    instant_summary = {}
    tuned_sppm_r0 = {}

    for sc_name, exp, ref_iters in scenes_cfg:
        print(f"\n==================== SCENE: {sc_name} ({W}x{H}) ====================", flush=True)
        # 1. High-precision Double-Entry Forward Ground-Truth Reference
        ref_pfx = os.path.join(IMG, f"{sc_name}_ref")
        ref_meta, ref_log = run_render(sc_name, "ref", W, H, ref_pfx,
                                       ["--iters", ref_iters, "--photons", 1048576, "--warmup", 0],
                                       seed=9999, exposure=exp)
        print(f"  REF ({ref_iters} iters = {ref_iters * 1048576 / 1e9:.2f}B rays): {ref_log}", flush=True)
        ref_img = read_pfm(ref_pfx + ".pfm")
        lum_ref = 0.2126 * ref_img[:, :, 0] + 0.7152 * ref_img[:, :, 1] + 0.0722 * ref_img[:, :, 2]

        # Independent-seed split-half reference (same iter count on hero scenes, 1024 on others)
        # Used BOTH to build a zero-Winner's-Curse fold mask AND to measure the exact reference MC noise floor!
        indep_iters = ref_iters if sc_name in ("pool_sds", "ring_sds") else 1024
        indep_pfx = os.path.join(IMG, f"{sc_name}_ref_indep")
        run_render(sc_name, "ref", W, H, indep_pfx,
                   ["--iters", indep_iters, "--photons", 1048576, "--warmup", 0],
                   seed=8888, exposure=exp)
        indep_img = read_pfm(indep_pfx + ".pfm")
        lum_ind = 0.2126 * indep_img[:, :, 0] + 0.7152 * indep_img[:, :, 1] + 0.0722 * indep_img[:, :, 2]
        pos_l = lum_ind[lum_ind > 0.02]
        fold_thresh = float(np.percentile(pos_l, 90.0)) if len(pos_l) > 100 else float(np.percentile(lum_ind, 95.0))
        fold_mask = lum_ind >= fold_thresh

        # Exact single-reference noise floor from independent pair (divide pair diff by sqrt(1 + ref/indep))
        pair_met = compute_metrics(ref_img, indep_img, exp, fold_mask)
        scale_nf = math.sqrt(1.0 + float(ref_iters) / float(indep_iters))
        ref_noise_rmse = pair_met["hdr_rmse"] / scale_nf
        print(f"  REF noise floor (indep seed=8888, {indep_iters} iters): single-ref RMSE~{ref_noise_rmse:.5f}, pair PSNR={pair_met['srgb_psnr_db']:.2f} dB", flush=True)

        # 2. Measure DRiPPI-General target TOTAL GPU ms (gbufMs + methodMs)
        probe_pfx = os.path.join(IMG, f"{sc_name}_probe")
        dr_probe, _ = run_render(sc_name, "drippi_gen", W, H, probe_pfx,
                                 ["--spp", 4, "--nfwd", 25, "--nback", 2], seed=101, exposure=exp)
        target_ms = dr_probe["totalMs"]
        print(f"  Target equal-time budget (DRiPPI-General totalMs): {target_ms:.2f} ms (gbuf={dr_probe['gbufMs']:.3f} + method={dr_probe['methodMs']:.2f})", flush=True)

        # 3. Calibrate SpecPoly*, SMS, optimal-r0 SPPM (and LT on pool scenes) to target_ms fairly!
        sp_eq_spp = calibrate_spp_secant(sc_name, "specpoly", W, H, probe_pfx, target_ms,
                                         init_spp=4, min_spp=2, max_spp=64, exp=exp)
        sms_eq_spp = calibrate_spp_secant(sc_name, "sms", W, H, probe_pfx, target_ms,
                                          init_spp=8, min_spp=4, max_spp=128, exp=exp)
        sppm_r0, sppm_eq_iters, r0_sweep = optimize_sppm_r0(
            sc_name, W, H, probe_pfx, target_ms, ref_img, exp, fold_mask
        )
        tuned_sppm_r0[sc_name] = sppm_r0

        methods_spec = [
            ("drippi_instant",   ["--spp", 1, "--nfwd", 16, "--nback", 1]),
            ("drippi_ultrafast", ["--spp", 1, "--nfwd", 16, "--nback", 1]),
            ("drippi_fast",      ["--spp", 1, "--nfwd", 16, "--nback", 1]),
            ("drippi_gen",       ["--spp", 4, "--nfwd", 25, "--nback", 2]),
            ("drippi_adapt",     ["--spp", 4, "--nfwd", 64, "--nback", 2]),
            ("specpoly",         ["--spp", sp_eq_spp]),
            ("sms",              ["--spp", sms_eq_spp]),
            ("sppm",             ["--iters", sppm_eq_iters, "--photons", 262144, "--radius", sppm_r0]),
        ]
        if sc_name in ("pool_sds", "pool_sd"):
            lt_iters, _ = calibrate_iters_secant(
                sc_name, "lt", W, H, probe_pfx, target_ms,
                ["--photons", 1048576], init_iters=32, min_it=16, max_it=4096, exp=exp
            )
            methods_spec.append(("lt", ["--iters", lt_iters, "--photons", 1048576]))

        # 4. Counterbalanced ABBA/BAAB 6-run timing + independent-seed quality evaluation!
        n_runs = 6
        order = list(range(len(methods_spec)))
        times_tot = {m: [] for m, _ in methods_spec}
        times_gbuf = {m: [] for m, _ in methods_spec}
        times_meth = {m: [] for m, _ in methods_spec}
        metrics_by_m = {m: [] for m, _ in methods_spec}
        last_meta = {}

        for r in range(n_runs):
            seq = order if (r % 2 == 0) else list(reversed(order))
            for idx_m in seq:
                m_name, m_args = methods_spec[idx_m]
                pfx = os.path.join(IMG, f"{sc_name}_{m_name}")
                meta, _ = run_render(sc_name, m_name, W, H, pfx, m_args, seed=500 + r * 37, exposure=exp)
                times_tot[m_name].append(meta["totalMs"])
                times_gbuf[m_name].append(meta["gbufMs"])
                times_meth[m_name].append(meta["methodMs"])
                img = read_pfm(pfx + ".pfm")
                metrics_by_m[m_name].append(compute_metrics(img, ref_img, exp, fold_mask))
                last_meta[m_name] = meta

        sc_out = {
            "exposure": exp,
            "ref_mean_lum": float(lum_ref.mean()),
            "ref_max_lum": float(lum_ref.max()),
            "ref_ms": ref_meta["totalMs"],
            "ref_iters": ref_iters,
            "ref_noise_floor_rmse": ref_noise_rmse,
            "ref_pair_psnr_db": pair_met["srgb_psnr_db"],
            "sppm_optimal_r0": sppm_r0,
            "sppm_r0_sweep": r0_sweep,
            "fold_mask_px": int(fold_mask.sum()),
            "eye_fold_fallbacks": last_meta["drippi_gen"]["eyeFoldFallbacks"],
            "methods": {},
        }
        print(f"  {'Method':<16} | {'Total ms (95% CI)':>18} | {'Gbuf':>5} | {'HDR_RMSE':>8} | {'FoldRMSE':>8} | {'PSNR dB':>8} | {'FluxErr%':>8} | {'MaxL':>7}", flush=True)
        for m_name, m_args in methods_spec:
            med_ms, ci_ms = median_ci95(times_tot[m_name])
            med_gb, _     = median_ci95(times_gbuf[m_name])
            med_mt, _     = median_ci95(times_meth[m_name])
            ms_list = metrics_by_m[m_name]
            agg = {}
            for k in ms_list[0].keys():
                med_k, ci_k = median_ci95([d[k] for d in ms_list])
                agg[k] = med_k
                agg[k + "_ci95"] = ci_k
            agg["gpu_ms_median"] = med_ms
            agg["gpu_ms_ci95"] = ci_ms
            agg["gbuf_ms_median"] = med_gb
            agg["method_ms_median"] = med_mt
            agg["args"] = [str(a) for a in m_args]
            agg["nan_count"] = last_meta[m_name]["nanCount"]
            agg["inf_count"] = last_meta[m_name]["infCount"]
            agg["active_fold_px"] = last_meta[m_name]["activeFoldPx"]
            agg["sms_truncations"] = last_meta[m_name]["smsTruncations"]
            agg["sppm_overflows"] = last_meta[m_name]["sppmOverflows"]
            sc_out["methods"][m_name] = agg
            if m_name == "drippi_instant":
                instant_summary[sc_name] = agg
            print(f"  {m_name:<16} | {med_ms:7.2f} +/- {ci_ms:5.2f} ms | {med_gb:5.2f} | {agg['hdr_rmse']:8.4f} | {agg['fold_hdr_rmse']:8.4f} | {agg['srgb_psnr_db']:8.2f} | {agg['flux_err_pct']:+7.2f}% | {agg['max_lum']:7.1f}", flush=True)

        summary["scenes"][sc_name] = sc_out

    # 5. Equal-GPU-Time Convergence Scaling Sweep on Hero SDS Scenes (`pool_sds` & `ring_sds`)!
    print("\n==================== EQUAL-TIME CONVERGENCE SCALING SWEEP ====================", flush=True)
    for sc_name, exp in [("pool_sds", 1.0), ("ring_sds", 3.0)]:
        sppm_r0 = tuned_sppm_r0[sc_name]
        ref_img = read_pfm(os.path.join(IMG, f"{sc_name}_ref.pfm"))
        indep_img = read_pfm(os.path.join(IMG, f"{sc_name}_ref_indep.pfm"))
        lum_ind = 0.2126 * indep_img[:, :, 0] + 0.7152 * indep_img[:, :, 1] + 0.0722 * indep_img[:, :, 2]
        pos_l = lum_ind[lum_ind > 0.02]
        fold_mask = lum_ind >= float(np.percentile(pos_l, 90.0))

        curve = {
            "drippi_ultrafast": [],
            "drippi_fast": [],
            "drippi_gen": [],
            "drippi_adapt": [],
            "specpoly": [],
            "sppm": [],
            "sms": [],
        }

        for (spp_u, nf, nb) in [(1, 9, 1), (1, 16, 1), (2, 25, 2)]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_uf_{spp_u}_{nf}")
            meta, _ = run_render(sc_name, "drippi_ultrafast", W, H, pfx,
                                 ["--spp", spp_u, "--nfwd", nf, "--nback", nb], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_u},nfwd={nf}"
            curve["drippi_ultrafast"].append(met)

        for (spp_f, nf, nb) in [(1, 9, 1), (1, 16, 1), (2, 25, 2)]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_fast_{spp_f}_{nf}")
            meta, _ = run_render(sc_name, "drippi_fast", W, H, pfx,
                                 ["--spp", spp_f, "--nfwd", nf, "--nback", nb], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_f},nfwd={nf}"
            curve["drippi_fast"].append(met)

        for (spp_d, nf, nb) in [(2, 16, 1), (4, 25, 2), (9, 49, 2), (16, 81, 4), (36, 144, 4)]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_dr_{spp_d}")
            meta, _ = run_render(sc_name, "drippi_gen", W, H, pfx,
                                 ["--spp", spp_d, "--nfwd", nf, "--nback", nb], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_d},nfwd={nf}"
            curve["drippi_gen"].append(met)

        for (spp_a, nf, nb) in [(2, 48, 1), (4, 64, 2), (9, 96, 2), (16, 160, 4), (36, 256, 4)]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_ad_{spp_a}")
            meta, _ = run_render(sc_name, "drippi_adapt", W, H, pfx,
                                 ["--spp", spp_a, "--nfwd", nf, "--nback", nb], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_a},nfwd={nf}"
            curve["drippi_adapt"].append(met)

        # SpecPoly* sweep starting at 1 SPP (fair 8x8 tile warm-start right next to DRiPPI-Fast!)
        for spp_s in [1, 2, 4, 9, 16, 36]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_sp_{spp_s}")
            meta, _ = run_render(sc_name, "specpoly", W, H, pfx, ["--spp", spp_s], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_s}"
            curve["specpoly"].append(met)

        # SPPM progressive sweep at its genuinely optimal r0, spanning interactive -> 4x Adaptive time!
        for it_p in [8, 32, 96, 256, 768]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_sppm_{it_p}")
            meta, _ = run_render(sc_name, "sppm", W, H, pfx,
                                 ["--iters", it_p, "--photons", 262144, "--radius", sppm_r0], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"iters={it_p},r0={sppm_r0}"
            curve["sppm"].append(met)

        for spp_m in [4, 16, 48, 128]:
            pfx = os.path.join(IMG, f"{sc_name}_conv_sms_{spp_m}")
            meta, _ = run_render(sc_name, "sms", W, H, pfx, ["--spp", spp_m], seed=777, exposure=exp)
            met = compute_metrics(read_pfm(pfx + ".pfm"), ref_img, exp, fold_mask)
            met["gpu_ms"] = meta["totalMs"]; met["label"] = f"spp={spp_m}"
            curve["sms"].append(met)

        summary["convergence_curves"][sc_name] = curve
        print(f"  Convergence sweep complete for {sc_name} (SPPM optimal r0={sppm_r0:.3f}m):", flush=True)
        for m in ("drippi_ultrafast", "drippi_fast", "drippi_gen", "drippi_adapt", "specpoly", "sppm", "sms"):
            pts = ", ".join(f"{p['gpu_ms']:.1f}ms:{p['hdr_rmse']:.4f}" for p in curve[m])
            print(f"    {m:<16}: {pts}", flush=True)

    summary["telemetry_after"] = query_gpu_telemetry()
    summary["elapsed_sec"] = round(time.time() - t0, 2)

    out_json = os.path.join(OUT, "benchmark_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUT, "instant_summary.json"), "w") as f:
        json.dump(instant_summary, f, indent=2)
    print(f"\nSaved complete raw benchmark JSON to {out_json} in {summary['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
