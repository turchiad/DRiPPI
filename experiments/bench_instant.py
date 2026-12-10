"""Benchmark & Visualize DRiPPI-Instant (0-Ray Pass-3 Pure-ALU Analytical Catastrophe Quadrature)
against the exact same ultra-converged References in experiments/results/renders/."""
import json, math, os, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE  = os.path.join(ROOT, "build", "out", "drippi_bench.exe")
SPV  = os.path.join(ROOT, "build", "spv")
RND  = os.path.join(ROOT, "experiments", "results", "renders")
SUM  = os.path.join(ROOT, "experiments", "results", "benchmark_summary.json")
OUT  = os.path.join(ROOT, "figures", "fig_drippi_instant_showcase.png")

def read_pfm(p):
    with open(p, "rb") as f:
        f.readline(); w, h = map(int, f.readline().split()); f.readline()
        return np.frombuffer(f.read(), np.float32).reshape(h, w, 3)[::-1].copy()

def tm(img, exp):
    x = np.maximum(img * exp, 0.0)
    y = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    s = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-12), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)

def median_ci95(vals):
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    med = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return med, 1.96 * std / math.sqrt(max(1, len(arr)))

summary = json.load(open(SUM))
W, H = 768, 768

# Warm GPU clocks once
subprocess.run([EXE, "--scene", "pool_sds", "--method", "drippi_instant", "--width", str(W), "--height", str(H),
                "--spv", SPV, "--out", os.path.join(RND, "_warm_inst")], check=True, stdout=subprocess.DEVNULL)

results = {}
print(f"{'Scene':<12} | {'DRiPPI-Instant ms':>18} | {'FPS':>7} | {'HDR_RMSE':>8} | {'FoldRMSE':>8} | {'PSNR dB':>8} | {'FluxErr%':>8} | {'MaxL':>6} | {'vs SpecPoly':>12} | {'vs SPPM':>10}")
for sc in ["pool_sds", "ring_sds", "crystal_sds", "crystal_c0", "pool_sd"]:
    sc_d = summary["scenes"][sc]
    exp  = sc_d["exposure"]
    ref  = read_pfm(os.path.join(RND, f"{sc}_ref.pfm"))
    lum_ref = 0.2126 * ref[:, :, 0] + 0.7152 * ref[:, :, 1] + 0.0722 * ref[:, :, 2]
    pos_l = lum_ref[lum_ref > 0.02]
    fold_mask = lum_ref >= float(np.percentile(pos_l, 90.0))

    pfx = os.path.join(RND, f"{sc}_drippi_instant")
    times = []
    for r in range(6):
        subprocess.run([EXE, "--scene", sc, "--method", "drippi_instant", "--width", str(W), "--height", str(H),
                        "--spv", SPV, "--out", pfx, "--seed", str(500 + r * 37), "--exposure", str(exp)],
                       check=True, stdout=subprocess.DEVNULL)
        meta = json.load(open(pfx + ".json"))
        times.append(meta["methodMs"])

    med_ms, ci_ms = median_ci95(times)
    im = read_pfm(pfx + ".pfm")
    diff = im - ref
    hdr_rmse  = float(np.sqrt(np.mean(diff * diff)))
    fold_rmse = float(np.sqrt(np.mean((diff[fold_mask]) ** 2)))
    lum_im = 0.2126 * im[:, :, 0] + 0.7152 * im[:, :, 1] + 0.0722 * im[:, :, 2]
    im_s  = tm(im, exp).astype(np.float32)
    ref_s = tm(ref, exp).astype(np.float32)
    psnr  = float(10.0 * math.log10((255.0 * 255.0) / max(float(np.mean((im_s - ref_s) ** 2)), 1e-12)))
    ferr  = 100.0 * (float(lum_im.mean()) - float(lum_ref.mean())) / max(float(lum_ref.mean()), 1e-12)
    sp_ms = sc_d["methods"]["specpoly"]["gpu_ms_median"]
    pm_ms = sc_d["methods"]["sppm"]["gpu_ms_median"]

    results[sc] = {
        "gpu_ms_median": med_ms, "gpu_ms_ci95": ci_ms, "hdr_rmse": hdr_rmse,
        "fold_hdr_rmse": fold_rmse, "srgb_psnr_db": psnr, "flux_err_pct": ferr,
        "max_lum": float(lum_im.max()), "nan_count": meta["nanCount"], "inf_count": meta["infCount"],
        "active_fold_px": meta["activeFoldPx"],
    }
    print(f"{sc:<12} | {med_ms:7.3f} +/- {ci_ms:5.3f} ms | {1000.0/med_ms:6.0f} | {hdr_rmse:8.4f} | {fold_rmse:8.4f} | {psnr:8.2f} | {ferr:+7.2f}% | {lum_im.max():6.1f} | {sp_ms/med_ms:9.1f}x | {pm_ms/med_ms:8.1f}x")

with open(os.path.join(ROOT, "experiments", "results", "instant_summary.json"), "w") as f:
    json.dump(results, f, indent=2)

def get_font(sz):
    for p in [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

# Generate high-res 4-column visual showcase: Reference | DRiPPI-Instant | DRiPPI-Instant 1:1 Crop | DRiPPI-UltraFast 1:1 Crop
f_h = get_font(17)
f_s = get_font(13)
rows = [
    ("pool_sds",    1.0, (260, 420, 180), "Sunlit Mosaic SDS Pool"),
    ("ring_sds",    3.0, (380, 290, 180), "Curved-Mirror Golden Ring SDS"),
    ("crystal_sds", 1.2, (284, 284, 200), "2-Bounce Solid Refractive Crystal SDS"),
]
tw, gap, hdr = 384, 12, 34
CW = gap + 4 * (tw + gap)
CH = 40 + 3 * (tw + hdr + gap) + gap
canvas = Image.new("RGB", (CW, CH), (16, 18, 22))
draw = ImageDraw.Draw(canvas)
draw.text((gap, 10),
          "Negative Ablation: DRiPPI-Instant (0-Ray Pass-3 Quadrature) vs. Reference and DRiPPI-UltraFast (RTX 4090, 768x768)",
          fill=(235, 240, 245), font=f_h)

for r, (sc, exp, (cx, cy, csz), title) in enumerate(rows):
    y0 = 40 + r * (tw + hdr + gap)
    ref  = read_pfm(os.path.join(RND, f"{sc}_ref.pfm"))
    inst = read_pfm(os.path.join(RND, f"{sc}_drippi_instant.pfm"))
    uf   = read_pfm(os.path.join(RND, f"{sc}_drippi_ultrafast.pfm"))
    sc_d = summary["scenes"][sc]
    im_m = results[sc]
    uf_m = sc_d["methods"]["drippi_ultrafast"]
    ratio = im_m["hdr_rmse"] / uf_m["hdr_rmse"]

    p_ref  = Image.fromarray(tm(ref, exp)).resize((tw, tw), Image.Resampling.LANCZOS)
    p_inst = Image.fromarray(tm(inst, exp)).resize((tw, tw), Image.Resampling.LANCZOS)
    p_icrp = Image.fromarray(tm(inst[cy:cy+csz, cx:cx+csz], exp)).resize((tw, tw), Image.Resampling.NEAREST)
    p_ucrp = Image.fromarray(tm(uf[cy:cy+csz, cx:cx+csz], exp)).resize((tw, tw), Image.Resampling.NEAREST)

    sx = tw / 768.0
    ImageDraw.Draw(p_inst).rectangle([int(cx*sx), int(cy*sx), int((cx+csz)*sx), int((cy+csz)*sx)],
                                     outline=(255, 190, 90), width=2)
    panels = [
        (f"{title} — Reference", p_ref, (230, 235, 240),
         f"Ground Truth (maxL={sc_d['ref_max_lum']:.1f})"),
        (f"DRiPPI-Instant ({im_m['gpu_ms_median']:.2f} ms, 0 Pass-3 Rays)", p_inst, (255, 185, 110),
         f"RMSE {im_m['hdr_rmse']:.4f} ({ratio:.1f}x worse) | {im_m['srgb_psnr_db']:.1f} dB"),
        ("DRiPPI-Instant — 1:1 Crop (Failure Modes)", p_icrp, (255, 185, 110),
         f"Flux {im_m['flux_err_pct']:+.2f}% | Cusp/seam/stairstep artifacts"),
        (f"DRiPPI-UltraFast ({uf_m['gpu_ms_median']:.2f} ms) — 1:1 Crop", p_ucrp, (130, 245, 175),
         f"RMSE {uf_m['hdr_rmse']:.4f} | {uf_m['srgb_psnr_db']:.1f} dB | Flux {uf_m['flux_err_pct']:+.2f}%"),
    ]
    for c, (lbl, pil, col, sub) in enumerate(panels):
        x0 = gap + c * (tw + gap)
        draw.text((x0 + 2, y0 + 2), lbl, fill=col, font=f_s)
        canvas.paste(pil, (x0, y0 + hdr - 10))
        draw.rectangle([x0, y0 + hdr - 10 + tw - 22, x0 + tw, y0 + hdr - 10 + tw], fill=(12, 14, 18))
        draw.text((x0 + 6, y0 + hdr - 10 + tw - 19), sub, fill=col, font=f_s)

canvas.save(OUT)
print("Saved", OUT)
