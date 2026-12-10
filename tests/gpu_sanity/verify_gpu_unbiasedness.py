"""
DRiPPI Caustics — 32-Seed Real GPU Statistical Unbiasedness Z-Test (Equal-Time Matched)
=======================================================================================
Runs N = 32 independent random seeds on the RTX 4090 Vulkan 1.3 renderer (`768x768`)
for every method (`drippi_ultrafast`, `drippi_fast`, `drippi_gen`, `drippi_adapt`,
`specpoly`, `sms`, `sppm`) using each method's EXACT Table 2 equal-time configuration
(including optimal SPPM `r0` and equal-time `iters`) against the ultra-converged
forward SDS ground-truth reference, with an independent-seed fold mask (`seed=8888`)
to eliminate Winner's-Curse selection bias.
"""
import json
import math
import os
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE  = os.path.join(ROOT, "build", "out", "drippi_bench.exe")
SPV  = os.path.join(ROOT, "build", "spv")
RES  = os.path.join(ROOT, "experiments", "results")
RND  = os.path.join(RES, "renders")
TMP  = os.path.join(RES, "unbiased_ztest")
os.makedirs(TMP, exist_ok=True)


def read_pfm(p):
    with open(p, "rb") as f:
        assert f.readline().strip() == b"PF"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), dtype=np.float32).reshape(h, w, 3)[::-1].copy()


def main():
    W, H = 768, 768
    N_SEEDS = 32
    summary = json.loads(open(os.path.join(RES, "benchmark_summary.json")).read())
    method_order = [
        "drippi_ultrafast",
        "drippi_fast",
        "drippi_gen",
        "drippi_adapt",
        "specpoly",
        "sms",
        "sppm",
    ]

    report = {"n_seeds": N_SEEDS, "resolution": [W, H], "scenes": {}}
    for sc in ["pool_sds", "ring_sds"]:
        ref = read_pfm(os.path.join(RND, f"{sc}_ref.pfm"))
        rl = 0.2126 * ref[:, :, 0] + 0.7152 * ref[:, :, 1] + 0.0722 * ref[:, :, 2]

        # Reuse the converged independent-seed reference (seed=8888) built by run_benchmarks.py!
        mref = read_pfm(os.path.join(RND, f"{sc}_ref_indep.pfm"))
        ml = 0.2126 * mref[:, :, 0] + 0.7152 * mref[:, :, 1] + 0.0722 * mref[:, :, 2]
        pos_m = ml[ml > 0.02]
        fold_mask = ml >= float(np.percentile(pos_m, 90.0))

        ref_all  = float(rl.mean())
        ref_fold = float(rl[fold_mask].mean())

        print(f"\n=== 32-SEED GPU UNBIASEDNESS Z-TEST (EQUAL-TIME MATCHED): {sc} (ref_all={ref_all:.6f}, ref_fold={ref_fold:.6f}) ===", flush=True)
        print(f"  {'Method':<16} | {'All Bias%':>9} | {'All z':>7} | {'Fold Bias%':>10} | {'Fold z':>7} | {'32-Seed Avg RMSE':>16} | {'Args'}", flush=True)
        sc_res = {}
        for m in method_order:
            extra = summary["scenes"][sc]["methods"][m]["args"]
            all_means = []
            fold_means = []
            sum_img = np.zeros_like(ref, dtype=np.float64)
            pfx = os.path.join(TMP, f"{sc}_{m}")
            for k in range(N_SEEDS):
                seed = 10001 + k * 7919
                subprocess.run([EXE, "--scene", sc, "--method", m, "--width", str(W), "--height", str(H),
                                "--spv", SPV, "--out", pfx, "--seed", str(seed), "--warmup", "0"] + extra,
                               check=True, stdout=subprocess.DEVNULL)
                im = read_pfm(pfx + ".pfm")
                il = 0.2126 * im[:, :, 0] + 0.7152 * im[:, :, 1] + 0.0722 * im[:, :, 2]
                all_means.append(float(il.mean()))
                fold_means.append(float(il[fold_mask].mean()))
                sum_img += im

            avg_img = (sum_img / float(N_SEEDS)).astype(np.float32)
            avg_rmse = float(np.sqrt(np.mean((avg_img - ref) ** 2)))

            am = np.asarray(all_means, dtype=np.float64)
            fm = np.asarray(fold_means, dtype=np.float64)
            se_all  = float(np.std(am, ddof=1) / math.sqrt(N_SEEDS))
            se_fold = float(np.std(fm, ddof=1) / math.sqrt(N_SEEDS))
            bias_all_pct  = 100.0 * (float(am.mean()) - ref_all)  / max(ref_all, 1e-12)
            bias_fold_pct = 100.0 * (float(fm.mean()) - ref_fold) / max(ref_fold, 1e-12)
            z_all  = (float(am.mean()) - ref_all)  / max(se_all, 1e-12)
            z_fold = (float(fm.mean()) - ref_fold) / max(se_fold, 1e-12)

            sc_res[m] = {
                "all_bias_pct": bias_all_pct,
                "all_z": z_all,
                "fold_bias_pct": bias_fold_pct,
                "fold_z": z_fold,
                "avg32_hdr_rmse": avg_rmse,
                "se_all": se_all,
                "se_fold": se_fold,
                "args": extra,
            }
            print(f"  {m:<16} | {bias_all_pct:+8.3f}% | {z_all:+7.2f} | {bias_fold_pct:+9.3f}% | {z_fold:+7.2f} | {avg_rmse:16.5f} | {' '.join(extra)}", flush=True)
        report["scenes"][sc] = sc_res

    out_j = os.path.join(RES, "unbiased_ztest_32seeds.json")
    with open(out_j, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_j}", flush=True)


if __name__ == "__main__":
    main()
