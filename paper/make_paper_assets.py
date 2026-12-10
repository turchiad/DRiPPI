r"""
DRiPPI Caustics — True 1:1 Print-Scale Vector Diagrams,
Raw Render Tiles, and Unified Booktabs LaTeX Tables
=======================================================
Strict 1:1 physical print scale (NEVER uses `bbox_inches="tight"`, so 1.00 pt
in Python prints at exactly 1.00 pt inside ACM `sigconf` 9 pt typography):
  - Single-column width: 3.33 in (`\columnwidth`)
  - Double-column width: 7.00 in (`\textwidth`)
  - Typography: 7.8–8.0 pt bold panel titles, 7.2–7.5 pt Sentence-case axis
    labels, 6.6–7.0 pt callouts/legends, 6.4–6.8 pt ticks (all sans-serif).
  - Lineweights: 0.55–0.60 pt spines, 0.35 pt grid/rays, 1.05–1.25 pt primary
    curves, 3.2–4.0 pt markers (2.0 pt sub-samples in Fig. 7c).
"""
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT  = Path(__file__).resolve().parent.parent
RES   = ROOT / "experiments" / "results"
RND   = RES / "renders"
PAPER = ROOT / "paper"
FIG   = PAPER / "figures"
TILES = FIG / "tiles"
FIG.mkdir(parents=True, exist_ok=True)
TILES.mkdir(parents=True, exist_ok=True)

# True 1:1 printed SIGGRAPH typography & hairline drafting defaults
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.58,
    "axes.edgecolor": "#334155",
    "text.color": "#111827",
    "axes.labelcolor": "#111827",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.minor.width": 0.40,
    "ytick.minor.width": 0.40,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito and neutral drafting palette
C_BLACK   = "#111827"
C_DARK    = "#334155"
C_MID     = "#64748b"
C_LIGHT   = "#cbd5e1"
C_SHADOW  = "#dde4ee"   # Distinct cool slate for 0-root shadow regions
C_LIT     = "#fff2cc"   # Warm ivory-gold for lit caustic regions
C_BLUE    = "#0072B2"   # Okabe-Ito Blue
C_VERM    = "#D55E00"   # Okabe-Ito Vermilion
C_TEAL    = "#009E73"   # Okabe-Ito Bluish Green
C_ORANGE  = "#E69F00"   # Okabe-Ito Orange
C_PURPLE  = "#CC79A7"   # Okabe-Ito Reddish Purple


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.readline().strip()
        assert hdr == b"PF", f"Bad PFM header in {path}"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), dtype=np.float32).reshape(h, w, 3)[::-1].copy()


def tonemap(img: np.ndarray, exp: float = 1.0) -> np.ndarray:
    x = np.maximum(img * exp, 0.0)
    y = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    s = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-12), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def inferno_error_map(img: np.ndarray, ref: np.ndarray, vmax: float = 1.2) -> np.ndarray:
    err = np.sqrt(np.mean((img - ref) ** 2, axis=2))
    t = np.clip(err / max(vmax, 1e-6), 0.0, 1.0)
    rgba = matplotlib.colormaps["inferno"](t)
    return (rgba[:, :, :3] * 255.0 + 0.5).astype(np.uint8)


def save_png(arr: np.ndarray, path: Path, size=None, resample=Image.Resampling.LANCZOS):
    im = Image.fromarray(arr)
    if size is not None:
        im = im.resize(size, resample)
    im.save(path)


def export_raw_tiles(summary: dict):
    """Export clean borderless raw PNG renders, 1:1 crops, and inferno error maps."""
    if not (RND / "pool_sds_ref.pfm").exists():
        print("Skipping raw .pfm tile export (run experiments/run_benchmarks.py first); keeping tracked PNG tiles.")
        return
    crops = {
        "pool_sds":    (260, 420, 180),
        "ring_sds":    (380, 290, 180),
        "crystal_sds": (284, 284, 200),
    }

    # 1. Both Teaser full-context heroes (Sunlit Pool + Golden Ring) with crisp inset frames
    for sc, out_name in [("pool_sds", "teaser_pool_hero.png"), ("ring_sds", "teaser_ring_hero.png")]:
        exp_s = summary["scenes"][sc]["exposure"]
        im_dra = read_pfm(RND / f"{sc}_drippi_adapt.pfm")
        hero = Image.fromarray(tonemap(im_dra, exp_s)).resize((480, 480), Image.Resampling.LANCZOS)
        cx, cy, csz = crops[sc]
        sx = 480.0 / 768.0
        d = ImageDraw.Draw(hero)
        d.rectangle([int(cx * sx), int(cy * sx), int((cx + csz) * sx), int((cy + csz) * sx)],
                    outline=(255, 255, 255), width=3)
        d.rectangle([int(cx * sx), int(cy * sx), int((cx + csz) * sx), int((cy + csz) * sx)],
                    outline=(20, 20, 20), width=1)
        hero.save(TILES / out_name)

    # 2. Teaser 1:1 crops + square inferno linear HDR error maps
    for sc in ("pool_sds", "ring_sds"):
        exp = summary["scenes"][sc]["exposure"]
        cx, cy, csz = crops[sc]
        ref = read_pfm(RND / f"{sc}_ref.pfm")
        ref_c = ref[cy:cy + csz, cx:cx + csz]
        save_png(tonemap(ref_c, exp), TILES / f"teaser_{sc}_ref_crop.png", (240, 240), Image.Resampling.NEAREST)
        for m in ("drippi_adapt", "drippi_fast", "specpoly", "sppm"):
            im = read_pfm(RND / f"{sc}_{m}.pfm")
            im_c = im[cy:cy + csz, cx:cx + csz]
            save_png(tonemap(im_c, exp), TILES / f"teaser_{sc}_{m}_crop.png", (240, 240), Image.Resampling.NEAREST)
            if sc == "pool_sds":
                em = inferno_error_map(im_c, ref_c, vmax=1.2)
                save_png(em, TILES / f"teaser_pool_{m}_err.png", (240, 240), Image.Resampling.NEAREST)

    make_fig_err_colorbar()

    # 3. Full gallery raw renders (5 scenes x 7 methods)
    gallery_scenes = ["pool_sds", "ring_sds", "crystal_sds", "crystal_c0", "pool_sd"]
    gallery_methods = ["ref", "drippi_ultrafast", "drippi_fast", "drippi_gen", "drippi_adapt", "specpoly", "sppm"]
    for sc in gallery_scenes:
        exp = summary["scenes"][sc]["exposure"]
        for m in gallery_methods:
            im = read_pfm(RND / f"{sc}_{m}.pfm")
            save_png(tonemap(im, exp), TILES / f"gal_{sc}_{m}.png", (320, 320), Image.Resampling.LANCZOS)

    # 4. UltraFast & Instant showcase raw tiles + 1:1 crops
    for sc in ("pool_sds", "ring_sds", "crystal_sds"):
        exp = summary["scenes"][sc]["exposure"]
        cx, cy, csz = crops[sc]
        sx = 320.0 / 768.0
        for m in ("ref", "drippi_ultrafast", "drippi_instant", "sppm"):
            im = read_pfm(RND / f"{sc}_{m}.pfm")
            full = Image.fromarray(tonemap(im, exp)).resize((320, 320), Image.Resampling.LANCZOS)
            if m in ("drippi_ultrafast", "drippi_instant"):
                dr = ImageDraw.Draw(full)
                dr.rectangle([int(cx * sx), int(cy * sx), int((cx + csz) * sx), int((cy + csz) * sx)],
                             outline=(255, 255, 255), width=2)
            full.save(TILES / f"ab_{sc}_{m}_full.png")
            crop = im[cy:cy + csz, cx:cx + csz]
            save_png(tonemap(crop, exp), TILES / f"ab_{sc}_{m}_crop.png", (280, 280), Image.Resampling.NEAREST)

    print(f"Exported clean raw PNG tiles to {TILES}")


def make_fig_err_colorbar():
    """True 1:1 print-scale horizontal HDR error colorbar for Row 3 spanning Cols 1-2."""
    fig = plt.figure(figsize=(2.05, 0.50))
    ax = fig.add_axes([0.05, 0.56, 0.88, 0.25])
    sm = ScalarMappable(norm=Normalize(0.0, 1.2), cmap=matplotlib.colormaps["inferno"])
    cb = fig.colorbar(sm, cax=ax, orientation="horizontal", ticks=[0.0, 0.4, 0.8, 1.2])
    cb.ax.set_xticklabels(["0", "0.4", "0.8", r"$\geq 1.2$"])
    cb.ax.tick_params(labelsize=6.1, length=2.0, pad=1.5, width=0.5)
    cb.set_label("Linear HDR RGB RMS error", fontsize=6.3, labelpad=2.5)
    cb.outline.set_linewidth(0.5)
    fig.savefig(FIG / "fig_err_colorbar.pdf")
    plt.close(fig)
    print(f"Saved {FIG / 'fig_err_colorbar.pdf'}")


def make_fig_sheet_intuition():
    """
    Fig. 2 (Intro, exact 1:1 single-column 3.33 x 1.94 in, flush column margins):
    Lifting floor hits x with light direction omega onto smooth Lagrangian manifold L.
    """
    fig = plt.figure(figsize=(3.33, 2.24))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])

    elev = math.radians(21.0)
    azim = math.radians(-54.0)
    vx = math.cos(elev) * math.cos(azim)
    vy = math.cos(elev) * math.sin(azim)
    vz = math.sin(elev)
    V_cam = np.array([vx, vy, vz])
    R_cam = np.array([-math.sin(azim), math.cos(azim), 0.0])
    U_cam = np.cross(V_cam, R_cam)

    def proj(x, y, z):
        sx = x * R_cam[0] + y * R_cam[1] + z * R_cam[2]
        sy = x * U_cam[0] + y * U_cam[1] + z * U_cam[2]
        return sx, sy

    z_tbl = -1.24
    z_amp = 0.50
    y_amp = 0.66

    # 1. Flat receiver floor plane: Shadow (0 roots) in cool slate, Lit caustic (2 roots) in warm gold!
    uf = np.linspace(-0.88, 0.88, 160)
    yf = 0.16 * (uf ** 2)

    # Full floor base in distinct cool shadow slate (#dde4ee)
    tx_c = np.array([-1.08,  1.08, 1.08, -1.08])
    ty_c = np.array([-0.44, -0.44, 1.04,  1.04])
    tsx, tsy = proj(tx_c, ty_c, np.full(4, z_tbl))
    ax.fill(tsx, tsy, facecolor=C_SHADOW, edgecolor=C_MID, linewidth=0.58, zorder=1)

    # Smooth warm lit caustic gradient on the 2-root side (intensifying warmly right at the crease!)
    n_bands = 24
    for bi in range(n_bands):
        t0 = (bi / n_bands) ** 1.45
        t1 = ((bi + 1) / n_bands) ** 1.45
        y0_b = yf + 0.72 * t0
        y1_b = yf + 0.72 * t1
        bx = np.concatenate([uf, uf[::-1]])
        by = np.concatenate([y0_b, y1_b[::-1]])
        bsx, bsy = proj(bx, by, np.full_like(bx, z_tbl))
        # Bright warm amber-gold near fold -> soft warm ivory away from fold
        w = math.sqrt(0.5 * (t0 + t1))
        r_c = 1.00
        g_c = 0.82 + 0.15 * w
        b_c = 0.56 + 0.34 * w
        ax.fill(bsx, bsy, facecolor=(r_c, g_c, b_c), edgecolor="none", zorder=2)

    # Projected caustic fold crease on the floor (1.25 pt crisp vermilion)
    cf_x, cf_y = proj(uf, yf, np.full_like(uf, z_tbl))
    ax.plot(cf_x, cf_y, color=C_VERM, lw=1.25, solid_capstyle="round", zorder=4)

    # 2. Exact visible front leaf of smooth Lagrangian manifold L (v in [v_sil(u), +1])
    def v_sil_exact(u_val):
        return (z_amp * vy - 0.32 * z_amp * u_val * vx) / (2.0 * y_amp * vz)

    nu, nv = 80, 56
    u_arr = np.linspace(-0.88, 0.88, nu)
    t_arr = np.linspace(0.0, 1.0, nv)
    U_g = np.zeros((nv, nu))
    V_g = np.zeros((nv, nu))
    for j, u0 in enumerate(u_arr):
        vs0 = max(-1.0, v_sil_exact(u0))
        U_g[:, j] = u0
        V_g[:, j] = vs0 + t_arr * (1.0 - vs0)

    X_g = U_g
    Y_g = y_amp * (V_g ** 2) + 0.16 * (U_g ** 2)
    Z_g = z_amp * V_g
    SX_g, SY_g = proj(X_g, Y_g, Z_g)

    # Harsh studio directional lighting for unmistakable 3D curvature
    Nx = 0.32 * z_amp * U_g
    Ny = np.full_like(U_g, -z_amp)
    Nz = 2.0 * y_amp * V_g
    Nlen = np.sqrt(Nx**2 + Ny**2 + Nz**2) + 1e-12
    Nx, Ny, Nz = Nx / Nlen, Ny / Nlen, Nz / Nlen
    L_key = np.array([0.18, -0.35, 0.92]); L_key /= np.linalg.norm(L_key)
    H_vec = L_key + V_cam; H_vec /= np.linalg.norm(H_vec)
    ndotl = np.clip(Nx * L_key[0] + Ny * L_key[1] + Nz * L_key[2], 0.0, 1.0)
    ndoth = np.clip(Nx * H_vec[0] + Ny * H_vec[1] + Nz * H_vec[2], 0.0, 1.0)
    lum = np.clip(0.18 + 0.70 * (ndotl ** 1.45) + 0.16 * (ndoth ** 14.0), 0.16, 0.98)
    rgb = np.stack([lum * 0.95, lum * 0.97, np.clip(lum * 1.01, 0.0, 1.0)], axis=-1)
    rgb_c = 0.25 * (rgb[:-1, :-1] + rgb[1:, :-1] + rgb[:-1, 1:] + rgb[1:, 1:])
    ax.pcolormesh(SX_g, SY_g, rgb_c, shading="flat", edgecolors="none", rasterized=True, zorder=6)

    # Delicate iso-omega ruling lines on front leaf (0.30 pt)
    for v_r in (0.35, 0.68):
        rx, ry = proj(u_arr, y_amp * v_r**2 + 0.16 * u_arr**2, np.full_like(u_arr, z_amp * v_r))
        ax.plot(rx, ry, color=C_DARK, lw=0.28, alpha=0.35, zorder=7)

    # Front-sheet polygon for exact hidden-line occlusion testing
    poly_sx = np.concatenate([SX_g[0, :], SX_g[:, -1], SX_g[-1, ::-1], SX_g[::-1, 0]])
    poly_sy = np.concatenate([SY_g[0, :], SY_g[:, -1], SY_g[-1, ::-1], SY_g[::-1, 0]])
    front_path = MplPath(np.column_stack([poly_sx, poly_sy]))

    # Vertical dashed projection lines from fold crease on L down to caustic crease on floor
    for u_drop in (-0.72, -0.36, 0.0, 0.36, 0.72):
        y_d = 0.16 * (u_drop ** 2)
        z_pts = np.linspace(z_tbl, 0.0, 80)
        dx, dy = proj(np.full_like(z_pts, u_drop), np.full_like(z_pts, y_d), z_pts)
        vis = ~front_path.contains_points(np.column_stack([dx, dy]))
        if np.any(vis):
            ax.plot(dx[vis], dy[vis], color=C_VERM, lw=0.55, ls=(0, (3.0, 2.2)), alpha=0.80, zorder=5)

    # Crisp fine outlines of opaque front leaf (0.78 pt)
    ax.plot(SX_g[0, :],  SY_g[0, :],  color=C_BLACK, lw=0.78, zorder=8)
    ax.plot(SX_g[-1, :], SY_g[-1, :], color=C_BLACK, lw=0.75, zorder=8)
    ax.plot(SX_g[:, 0],  SY_g[:, 0],  color=C_BLACK, lw=0.75, zorder=8)
    ax.plot(SX_g[:, -1], SY_g[:, -1], color=C_BLACK, lw=0.75, zorder=8)

    # Fold crease on manifold L (v = 0, 1.25 pt vermilion)
    rf_x, rf_y = proj(uf, yf, np.zeros_like(uf))
    ax.plot(rf_x, rf_y, color=C_VERM, lw=1.25, solid_capstyle="round", zorder=9)

    # Occluded back-leaf silhouette: lightweight dotted ONLY, NO FILL!
    v_bot_l = np.linspace(-1.0, max(-1.0, v_sil_exact(-0.88)), 60)
    bl_x, bl_y = proj(np.full_like(v_bot_l, -0.88), y_amp * v_bot_l**2 + 0.16 * 0.88**2, z_amp * v_bot_l)
    v_bot_r = np.linspace(-1.0, max(-1.0, v_sil_exact(+0.88)), 60)
    br_x, br_y = proj(np.full_like(v_bot_r, +0.88), y_amp * v_bot_r**2 + 0.16 * 0.88**2, z_amp * v_bot_r)
    u_back = np.linspace(-0.88, 0.88, 120)
    bk_x, bk_y = proj(u_back, y_amp + 0.16 * u_back**2, np.full_like(u_back, -z_amp))

    for xs, ys in [(bl_x, bl_y), (br_x, br_y), (bk_x, bk_y)]:
        occ = front_path.contains_points(np.column_stack([xs, ys]))
        i = 0
        while i < len(xs) - 1:
            is_occ = occ[i]
            j = i + 1
            while j < len(xs) and occ[j] == is_occ:
                j += 1
            ax.plot(xs[i:min(j + 1, len(xs))], ys[i:min(j + 1, len(xs))],
                    color="#94a3b8" if is_occ else C_MID,
                    lw=0.55, ls=(0, (2.0, 2.0)), alpha=0.82, zorder=7 if is_occ else 5)
            i = j

    # 3. Crisp isometric hairline coordinate triad cleanly spaced outward to left margin
    ox, oy = -1.84, -0.92
    ax.annotate("", xy=(ox, oy + 0.46), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=6))
    ax.annotate("", xy=(ox + 0.28, oy - 0.09), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=6))
    ax.text(ox + 0.04, oy + 0.51, r"Light dir. $\boldsymbol{\omega}$", fontsize=6.2, color=C_DARK, ha="center", va="bottom")
    ax.text(ox + 0.14, oy - 0.17, r"Floor $\mathbf{x}$", fontsize=6.1, color=C_DARK, ha="center", va="top")

    # Downward projection arrow pi cleanly spaced in the open gutter left of the drop lines
    ax.annotate("", xy=(-1.04, -0.56), xytext=(-1.04, -0.14),
                arrowprops=dict(arrowstyle="-|>", lw=0.65, color=C_MID, mutation_scale=6.5))
    ax.text(-1.10, -0.35, r"$\pi$", fontsize=7.0, style="italic", color=C_DARK, ha="right", va="center")

    # 4. Generously spaced true 1:1 print-scale annotations flush to column edges
    ax.text(0.02, 1.00, r"Smooth manifold $\mathcal{L}$", fontsize=7.0, fontweight="bold",
            color=C_BLACK, ha="center", va="bottom")

    te_x, te_y = proj(-0.86, 0.16 * 0.86**2, 0.0)
    ax.annotate("Fold crease\n" + r"($J_\Phi = 0$)", xy=(te_x - 0.04, te_y + 0.01), xytext=(-1.42, 0.36),
                fontsize=6.6, fontweight="bold", color=C_VERM, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.65, color=C_VERM, mutation_scale=6.5))

    dk_x, dk_y = proj(-0.56, -0.22, z_tbl)
    ax.annotate("Shadow", xy=(dk_x, dk_y), xytext=(-1.12, -1.56),
                fontsize=6.6, color=C_DARK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=6))

    lit_x, lit_y = proj(0.56, 0.16 * 0.56**2 + 0.34, z_tbl)
    ax.annotate("Lit caustic", xy=(lit_x, lit_y), xytext=(1.54, -1.32),
                fontsize=6.6, color=C_DARK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=6))

    fc_x, fc_y = proj(0.02, 0.0, z_tbl)
    ax.annotate("Caustic fold", xy=(fc_x, fc_y - 0.02), xytext=(0.06, -1.66),
                fontsize=6.6, fontweight="bold", color=C_VERM, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.60, color=C_VERM, mutation_scale=6))

    ax.set_xlim(-2.06, 1.92)
    ax.set_ylim(-1.78, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")

    out = FIG / "fig_sheet_intuition.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_snell_and_divergence():
    """
    Exact 1:1 print-scale single-column figures (3.33 in wide, bbox_inches=None):
      - fig_snell.pdf         (Clean full-aperture curved refractive slope where
                               every part of the visible curve receives rays from L,
                               forming a natural dense caustic envelope, crisp 4 pt
                               shaded floor strip, and clear V-shaped twin rays -> x0)
      - fig_a2_divergence.pdf (Clean E(s) asymptote with upward arrow -> +infty,
                               no misleading top dot, Pixel P caliper, delta width)
    """
    # === FIGURE 3: fig_snell.pdf (3.33 x 2.04 in, matched height with Fig. 4!) ===
    fig = plt.figure(figsize=(3.33, 2.04))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])

    # Physically exact 2-surface Snell's law through a suspended plano-convex glass lens (n = 1.50):
    # Left rays reach true Total Internal Reflection (TIR) at x_f = +0.500, matching the rightmost
    # lens ray at x_f = +0.513, so EVERY point of the yellow lit caustic [-0.041, +0.500] receives
    # exactly two visibly crossing refracted rays, while x < -0.041 receives strictly zero rays!
    L_x, L_y = -0.44, 2.78
    y_top = 2.16
    xc, yc, R, n_glass = 0.00, 2.26, 0.90, 1.50
    y_floor = 0.0

    dx_max = math.sqrt(R * R - (y_top - yc) ** 2)
    x_lens_L, x_lens_R = xc - dx_max, xc + dx_max

    def trace_lens(xs_top):
        hits, valid_x = [], []
        for xt in xs_top:
            # 1. Air -> Glass at flat top (normal = (0, 1))
            ix, iy = xt - L_x, y_top - L_y
            il = math.hypot(ix, iy)
            ix, iy = ix / il, iy / il
            ci1 = -iy
            eta1 = 1.0 / n_glass
            k1 = 1.0 - eta1 * eta1 * (1.0 - ci1 * ci1)
            if k1 <= 0.0:
                continue
            t1x = eta1 * ix
            t1y = eta1 * iy + (eta1 * ci1 - math.sqrt(k1))
            # Intersect with circular bottom arc (x - xc)^2 + (y - yc)^2 = R^2
            ox, oy = xt - xc, y_top - yc
            B = 2.0 * (ox * t1x + oy * t1y)
            C = ox * ox + oy * oy - R * R
            disc = B * B - 4.0 * C
            if disc <= 0.0:
                continue
            s_hit = (-B + math.sqrt(disc)) / 2.0
            if s_hit <= 0.0:
                continue
            xb, yb = xt + s_hit * t1x, y_top + s_hit * t1y
            if yb >= y_top:
                continue
            # 2. Glass -> Air at convex bottom (inward normal toward circle center)
            nx, ny = (xc - xb) / R, (yc - yb) / R
            ci2 = -(t1x * nx + t1y * ny)
            if ci2 <= 0.01:
                continue
            eta2 = n_glass
            k2 = 1.0 - eta2 * eta2 * (1.0 - ci2 * ci2)
            if k2 <= 0.0:
                continue  # Physical Total Internal Reflection (TIR)
            t2x = eta2 * t1x + (eta2 * ci2 - math.sqrt(k2)) * nx
            t2y = eta2 * t1y + (eta2 * ci2 - math.sqrt(k2)) * ny
            if t2y >= -0.05:
                continue
            xf = xb + ((y_floor - yb) / t2y) * t2x
            hits.append((xt, xb, yb, xf))
            valid_x.append(xf)
        return hits, np.array(valid_x)

    xs_dense = np.linspace(x_lens_L + 0.001, x_lens_R - 0.001, 6000)
    dense_hits, dense_xf = trace_lens(xs_dense)
    idx_min = int(np.argmin(dense_xf))
    xf_fold = dense_xf[idx_min]
    xt_fold, xb_fold, yb_fold, _ = dense_hits[idx_min]
    xf_lit_max = min(dense_xf[0], dense_xf[-1])

    # Sample rays cleanly across BOTH branches so the crossing 2-ray envelope is unmistakable
    xf_targets_L = np.linspace(xf_fold + 0.012, xf_lit_max, 9)
    xf_targets_R = np.linspace(xf_fold + 0.020, xf_lit_max, 10)
    left_idx = [int(np.argmin(np.abs(dense_xf[:idx_min] - xv))) for xv in xf_targets_L]
    right_idx = [idx_min + int(np.argmin(np.abs(dense_xf[idx_min:] - xv))) for xv in xf_targets_R]
    rays = [dense_hits[i] for i in (left_idx + right_idx)]

    # Plano-convex glass lens geometry (flat top y=y_top, circular convex bottom)
    xs_arc = np.linspace(x_lens_L, x_lens_R, 300)
    ys_arc = yc - np.sqrt(np.maximum(0.0, R * R - (xs_arc - xc) ** 2))
    ax.fill_between(xs_arc, ys_arc, y_top, color="#dbeafe", alpha=0.72, zorder=1)
    ax.plot(xs_arc, ys_arc, color=C_BLACK, lw=0.95, zorder=4)
    ax.plot([x_lens_L, x_lens_R], [y_top, y_top], color=C_BLACK, lw=0.95, zorder=4)

    # Pixel P subtle vertical translucent highlight straddling the fold
    pw = 0.24
    p_l, p_r = xf_fold - 0.42 * pw, xf_fold + 0.58 * pw
    ax.add_patch(patches.Rectangle((p_l, -0.05), pw, 0.42, facecolor="#e2e8f0",
                                   edgecolor="none", alpha=0.58, zorder=1))

    # Floor strip: slate shadow on left (0 rays), warm gold strictly on exact 2-ray lit caustic,
    # and muted slate outside the right caustic boundary (0 rays beyond +0.51)
    fh = 0.068
    x_min_f, x_max_f = -0.96, 0.96
    ax.add_patch(patches.Rectangle((x_min_f, -fh), xf_fold - x_min_f, fh,
                                   facecolor="#cbd5e1", edgecolor="none", zorder=4))
    ax.add_patch(patches.Rectangle((xf_fold, -fh), xf_lit_max - xf_fold, fh,
                                   facecolor="#fde68a", edgecolor="none", zorder=4))
    ax.add_patch(patches.Rectangle((xf_lit_max, -fh), x_max_f - xf_lit_max, fh,
                                   facecolor="#cbd5e1", edgecolor="none", zorder=4))
    ax.plot([x_min_f, x_max_f], [0.0, 0.0], color=C_DARK, lw=0.55, zorder=5)
    ax.plot([x_min_f, x_max_f], [-fh, -fh], color=C_DARK, lw=0.45, zorder=5)

    # Point light source L
    ax.scatter([L_x], [L_y], s=14, color=C_BLACK, zorder=7)
    for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        ax.plot([L_x + 0.042 * math.cos(ang), L_x + 0.080 * math.cos(ang)],
                [L_y + 0.042 * math.sin(ang), L_y + 0.080 * math.sin(ang)],
                color=C_BLACK, lw=0.45, zorder=6)
    ax.text(L_x + 0.12, L_y, r"Point light $L$", fontsize=6.9, fontweight="bold",
            va="center", ha="left")

    # Crossing hairline rays through both lens surfaces
    for xt, xb, yb, xf in rays:
        if xf > xf_lit_max + 0.015:
            continue
        ax.plot([L_x, xt], [L_y, y_top], color="#cbd5e1", lw=0.34, zorder=1)
        ax.plot([xt, xb], [y_top, yb], color="#94a3b8", lw=0.34, alpha=0.65, zorder=2)
        ax.plot([xb, xf], [yb, y_floor], color="#94a3b8", lw=0.40, alpha=0.72, zorder=2)

    # Critical fold ray (vermilion 1.10 pt)
    ax.plot([L_x, xt_fold], [L_y, y_top], color=C_VERM, lw=0.72, ls="--", zorder=5)
    ax.plot([xt_fold, xb_fold], [y_top, yb_fold], color=C_VERM, lw=0.85, zorder=5)
    ax.plot([xb_fold, xf_fold], [yb_fold, y_floor], color=C_VERM, lw=1.10, zorder=6)
    ax.scatter([xf_fold], [y_floor], s=13, color=C_VERM, edgecolors="white", lw=0.45, zorder=8)

    # Twin converging blue rays landing on a clearly separated floor point x0 inside lit zone
    x_target = xf_fold + 0.28 * (xf_lit_max - xf_fold)
    i1 = int(np.argmin(np.abs(dense_xf[:idx_min] - x_target)))
    i2 = idx_min + int(np.argmin(np.abs(dense_xf[idx_min:] - x_target)))
    for ir in (i1, i2):
        xt, xb, yb, xf = dense_hits[ir]
        ax.plot([xt, xb], [y_top, yb], color=C_BLUE, lw=0.75, alpha=0.80, zorder=6)
        ax.plot([xb, xf], [yb, y_floor], color=C_BLUE, lw=0.95, zorder=7)
    ax.scatter([x_target], [y_floor], s=13, color=C_BLUE, edgecolors="white", lw=0.45, zorder=8)

    # Clean Pixel P caliper bracket beneath the floor strip
    by = -0.15
    ax.plot([p_l, p_l, p_r, p_r], [by + 0.04, by, by, by + 0.04], color=C_BLACK, lw=0.60, zorder=6)
    ax.text(0.5 * (p_l + p_r), by - 0.05, r"Pixel $P$", fontsize=6.7, fontweight="bold",
            ha="center", va="top", color=C_BLACK)

    # Clean, true 1:1 scale labels strictly in open whitespace
    ax.annotate(r"Refractive lens $S_{\mathrm{light}}$",
                xy=(0.42, y_top + 0.03), xytext=(0.56, 2.62),
                fontsize=6.6, ha="center", color=C_BLACK,
                arrowprops=dict(arrowstyle="-|>", lw=0.55, color=C_DARK, mutation_scale=6))
    ax.text(0.02, 1.80, r"Glass ($n=1.5$)", fontsize=6.0, style="italic", color=C_DARK, ha="center", zorder=6)

    ax.annotate("Caustic fold\n" + r"($J_\Phi = 0$)",
                xy=(xf_fold - 0.010, 0.002), xytext=(-0.66, 0.72),
                fontsize=6.5, ha="center", color=C_VERM, fontweight="bold", zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=0.65, color=C_VERM, mutation_scale=6, shrinkB=3.4))

    ax.annotate("Shadow\n(0 rays)",
                xy=(-0.38, -0.035), xytext=(-0.64, -0.37),
                fontsize=6.4, ha="center", va="center", color=C_DARK, zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=5.8, shrinkB=1.5))

    ax.annotate(r"$\mathbf{x}_0$ (2 rays)",
                xy=(x_target + 0.008, -0.002), xytext=(0.48, -0.37),
                fontsize=6.5, ha="center", va="center", color=C_BLUE, fontweight="bold", zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=0.62, color=C_BLUE, mutation_scale=6, shrinkB=3.4))

    ax.annotate("Lit caustic\n(2 rays)",
                xy=(0.44, -0.002), xytext=(0.71, 0.31),
                fontsize=6.4, ha="center", va="center", color=C_DARK, zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_DARK, mutation_scale=5.8, shrinkA=1.5, shrinkB=1.5))

    ax.set_xlim(-0.98, 1.00)
    ax.set_ylim(-0.56, 2.95)
    ax.axis("off")

    out1 = FIG / "fig_snell.pdf"
    fig.savefig(out1)
    plt.close(fig)
    print(f"Saved {out1}")

    # === FIGURE 4: fig_a2_divergence.pdf — Exact computed irradiance E(s) of Fig. 3's glass lens! ===
    fig = plt.figure(figsize=(3.33, 2.04))
    ax = fig.add_axes([0.135, 0.215, 0.850, 0.755])

    # Compute exact physical 2D irradiance E(s) = sum_{branches} |dtheta / dx_f| directly from dense_hits
    dense_xt = np.array([h[0] for h in dense_hits], dtype=float)
    dense_theta = np.arctan2(dense_xt - L_x, L_y - y_top)
    dxf_dth = np.gradient(dense_xf, dense_theta)

    s_max_lens = float(xf_lit_max - xf_fold)  # Exact finite lit-caustic width of Fig. 3's glass lens
    s_grid = np.linspace(0.0035, s_max_lens - 0.001, 400)

    # Left branch (decreasing xf -> reverse to increasing s) and right branch (increasing s)
    s_L = (dense_xf[:idx_min] - xf_fold)[::-1]
    e_L = (1.0 / np.maximum(np.abs(dxf_dth[:idx_min]), 1e-9))[::-1]
    s_R = dense_xf[idx_min + 1:] - xf_fold
    e_R = 1.0 / np.maximum(np.abs(dxf_dth[idx_min + 1:]), 1e-9)

    E_raw = np.interp(s_grid, s_L, e_L) + np.interp(s_grid, s_R, e_R)
    # Normalize cleanly so E(s) matches the canonical 1/2 s^{-1/2} scale near the fold (y-axis 0..4.8)
    scale_E = (0.5 / math.sqrt(0.06)) / float(np.interp(0.06, s_grid, E_raw))
    E_lens = E_raw * scale_E

    # Clip only above plot ceiling y=4.72 for clean asymptote arrow rendering
    m_vis = E_lens <= 4.70
    s_vis = s_grid[m_vis]
    E_vis = E_lens[m_vis]

    s_left_min = -0.22
    s_right_max = s_max_lens + 0.24

    # Shadow left (s < 0), exact lens caustic band (0 < s <= s_max_lens), and shadow right (s > s_max_lens)
    ax.plot([s_left_min, 0.0], [0.0, 0.0], color=C_BLACK, lw=1.20, zorder=4)
    ax.plot(s_vis, E_vis, color=C_VERM, lw=1.25, label=r"$E_{\mathrm{lens}}(s) \sim c\,s^{-1/2} \notin L^2$", zorder=5)
    # Finite right rim/TIR cutoff drop back to 0 matching Fig. 3!
    ax.plot([s_max_lens, s_max_lens], [0.0, float(E_vis[-1])], color=C_VERM, lw=0.80, ls=":", zorder=4)
    ax.plot([s_max_lens, s_right_max], [0.0, 0.0], color=C_BLACK, lw=1.20, zorder=4)
    ax.plot([0.0, 0.0], [0.0, 4.78], color=C_VERM, lw=0.70, ls="--", zorder=3)

    # Clean vertical asymptote arrowhead at s -> 0+
    ax.annotate("", xy=(float(s_vis[0]), 4.76), xytext=(float(s_vis[0]) + 0.004, 4.15),
                arrowprops=dict(arrowstyle="-|>", lw=1.05, color=C_VERM, mutation_scale=7.5), zorder=6)
    ax.text(0.028, 4.55, r"$\to +\infty$", fontsize=6.2, color=C_VERM, va="center")

    # Pixel P using the EXACT same width pw = 0.24 and offset as Figure 3!
    p_s_l, p_s_r = -0.42 * pw, 0.58 * pw
    s_shift = 0.072
    m_strip = (s_vis <= s_shift)
    ax.fill_between(s_vis[m_strip], 0.0, E_vis[m_strip], color=C_VERM, alpha=0.16,
                    label=r"Uncovered strip ($\tilde{g} \neq g$)", zorder=2)
    ax.plot([s_shift, s_shift], [0.0, 2.35], color=C_BLUE, lw=0.80, ls=":", zorder=4)

    ax.axvspan(p_s_l, p_s_r, ymin=0.0, ymax=0.88, color="#e2e8f0", alpha=0.45, zorder=0)
    ax.annotate("", xy=(p_s_l, 4.92), xytext=(p_s_r, 4.92),
                arrowprops=dict(arrowstyle="<->", lw=0.55, color=C_DARK, mutation_scale=6))
    ax.text(0.5 * (p_s_l + p_s_r), 5.04, r"Pixel $P$", fontsize=6.6, ha="center", va="bottom",
            color=C_DARK, fontweight="bold")

    # Clean horizontal delta dimension arrow across uncovered strip
    ax.annotate("", xy=(0.0, 0.55), xytext=(s_shift, 0.55),
                arrowprops=dict(arrowstyle="<->", lw=0.55, color=C_VERM, mutation_scale=5.2))
    ax.text(0.5 * s_shift, 0.68, r"$\delta$", fontsize=6.4, color=C_VERM, ha="center", va="bottom")

    # Clean labels matching Figure 3's exact finite geometry
    ax.text(-0.115, 0.34, "Shadow", fontsize=6.2, ha="center", va="bottom", color=C_DARK)
    ax.text(0.32, 0.16, "Lit caustic", fontsize=6.2, ha="center", va="bottom", color=C_DARK)
    ax.text(s_max_lens + 0.125, 0.34, "Shadow", fontsize=6.0, ha="center", va="bottom", color=C_DARK)
    ax.annotate("Rim/TIR\ncutoff", xy=(s_max_lens, float(E_vis[-1]) + 0.06), xytext=(s_max_lens + 0.11, 1.38),
                fontsize=5.8, color=C_DARK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.52, color=C_DARK, mutation_scale=5.2))

    ax.annotate(r"Estimated fold $\tilde{g}$", xy=(s_shift + 0.005, 1.55), xytext=(0.20, 1.65),
                fontsize=6.4, color=C_BLUE, va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_BLUE, mutation_scale=5.8))

    ax.annotate(r"$E \in L^1$: finite energy" "\n" r"$E^2 \propto s^{-1} \notin L^1$: $\mathrm{Var}=+\infty$",
                xy=(0.024, 2.55), xytext=(0.20, 2.85), fontsize=6.3, color=C_BLACK,
                arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_VERM, mutation_scale=5.8))

    ax.set_xlim(s_left_min, s_right_max)
    ax.set_ylim(-0.18, 5.42)
    ax.set_xlabel(r"Signed fold-normal distance $s = x - x_{\mathrm{fold}}$", fontsize=7.0)
    ax.set_ylabel(r"Irradiance $E(s)$", fontsize=7.2)
    ax.set_xticks([0.0, s_max_lens])
    ax.set_xticklabels([r"$0$ (fold $g$)", r"$s_{\max}$"])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=6.2, handlelength=1.5)

    out2 = FIG / "fig_a2_divergence.pdf"
    fig.savefig(out2)
    plt.close(fig)
    print(f"Saved {out2}")


def make_fig_unfolding():
    """
    Fig. 5 (Section 4.2, exact 1:1 full-width 7.00 x 2.86 in, bbox_inches=None):
    Exact physically consistent mapping Phi(u1, u2) -> (x1, x2) using a SMOOTH
    NON-CONSTANT radiance numerator Phi_L(x1, x2) = 0.28 + 0.14*x1 + 0.12*x2 (J_e = 1):
      - Panel (a): Folded integrand Phi_L(x) / J_Phi(x) ramps from calm sky-steel blue
        through warm amber to glowing vermilion-crimson along the fold gamma (1/J_Phi -> +infty),
        while Shadow (0 roots) is cool slate gray (#e4e9f0), NOT white!
      - Panel (b): Unfolded integrand Phi_L(Phi(u1, u2)) / J_e shaded on the EXACT SAME
        colormap — visually smooth, gently varying (NOT constant!), and bounded everywhere
        including directly at the double root d_f!
      - Explicit horizontal shear dimension arrow measuring gamma * a2^2!
    """
    fig = plt.figure(figsize=(7.00, 2.74))
    # Strictly equal-width, flush-to-margin panels spanning 0.008..0.985 of \textwidth!
    ax1 = fig.add_axes([0.072, 0.280, 0.376, 0.620])
    ax2 = fig.add_axes([0.608, 0.280, 0.376, 0.620])
    cax = fig.add_axes([0.072, 0.088, 0.912, 0.042])

    # Luminous, intuitive sequential colormap: calm steel-blue (bounded) -> warm amber -> blazing crimson (singularity!)
    cmap_int = LinearSegmentedColormap.from_list(
        "blue_amber_crimson",
        ["#dbeafe", "#93c5fd", "#4a90c2", "#f6c975", "#e67e22", "#c0392b", "#7f1d1d"]
    )
    vmin_c, vmax_c = 0.0, 1.35

    kappa2 = 1.65
    gamma_true = 1.35
    c_bend = 0.24
    px_min, px_max = -0.10, 0.10
    py_min, py_max = -0.04, 0.16

    def phi_L(x1, x2):
        # Smooth, non-constant physical radiance factor (Fresnel + albedo + absorption)
        return 0.26 + 0.22 * x1 + 0.26 * x2

    # --- Panel (a): Folded Receiver Space (x1, x2) ---
    x1_g = np.linspace(-0.34, 0.34, 420)
    x2_g = np.linspace(-0.15, 0.34, 420)
    X1, X2 = np.meshgrid(x1_g, x2_g)
    s_dist = X2 - c_bend * (X1 ** 2)
    # Exact Jacobian J_Phi = kappa2 * |u2| = sqrt(2 * kappa2 * s)
    J_phi = np.sqrt(np.maximum(2.0 * kappa2 * s_dist, 1.8e-3))
    folded_val = np.where(s_dist > 1e-4, np.clip(phi_L(X1, X2) / J_phi, vmin_c, vmax_c), np.nan)

    ax1.set_facecolor(C_SHADOW)
    ax1.imshow(folded_val, origin="lower", extent=[-0.34, 0.34, -0.15, 0.34],
               cmap=cmap_int, aspect="auto", zorder=1, vmin=vmin_c, vmax=vmax_c)

    # Fold curve gamma (1.15 pt vermilion-white contrast)
    ax1.plot(x1_g, c_bend * (x1_g ** 2), color="white", lw=1.65, zorder=3)
    ax1.plot(x1_g, c_bend * (x1_g ** 2), color=C_VERM, lw=1.05, zorder=4)

    # Pixel P outline (crisp 1.0 pt black with thin white halo)
    ax1.add_patch(patches.Rectangle((px_min, py_min), px_max - px_min, py_max - py_min,
                                    lw=1.55, ec="white", fc="none", zorder=5))
    ax1.add_patch(patches.Rectangle((px_min, py_min), px_max - px_min, py_max - py_min,
                                    lw=0.90, ec=C_BLACK, fc="none", zorder=6))

    x0_1, x0_2 = 0.025, 0.115
    s_x0 = x0_2 - c_bend * (x0_1 ** 2)
    u2_root = math.sqrt(2.0 * s_x0 / kappa2)
    u1_root = x0_1 + gamma_true * (u2_root ** 2)

    ax1.scatter([0.0], [0.0], color=C_VERM, edgecolors="white", lw=0.55, s=18, zorder=8)
    ax1.scatter([x0_1], [x0_2], color=C_BLACK, edgecolors="white", lw=0.65, s=20, zorder=8)

    # Clean high-contrast charcoal labels (ZERO green-on-blue clash!)
    ax1.text(-0.315, -0.088, "Shadow", fontsize=6.5, color=C_DARK, va="center")
    ax1.text(-0.315, 0.270, "Lit caustic\n" + r"$1/J_\Phi \propto s^{-1/2} \to \infty$",
             fontsize=6.4, color=C_BLACK,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.86))

    ax1.annotate(r"Fold hit $\mathbf{h}_f$", xy=(-0.006, -0.012), xytext=(-0.04, -0.118),
                 fontsize=6.5, color=C_VERM, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.60, color=C_VERM, mutation_scale=6))
    ax1.annotate(r"Pixel $P$", xy=(px_max + 0.005, py_min + 0.02), xytext=(0.185, -0.105),
                 fontsize=6.6, color=C_BLACK, fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_BLACK, mutation_scale=6))
    ax1.annotate(r"Point $\mathbf{x}_0$", xy=(x0_1 + 0.010, x0_2 + 0.008), xytext=(0.165, 0.255),
                 fontsize=6.5, color=C_BLACK, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="-|>", lw=0.62, color=C_BLACK, mutation_scale=6))

    ax1.set_xlim(-0.34, 0.34)
    ax1.set_ylim(-0.15, 0.34)
    ax1.set_xlabel(r"Receiver tangent $x_1$ (along $\mathbf{u}_1$)", fontsize=7.2)
    ax1.set_ylabel(r"Receiver normal $x_2$ (along $\mathbf{u}_2$)", fontsize=7.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title(r"(a) Folded receiver space: singular $\Phi_L / J_\Phi$", pad=5, fontsize=7.8, fontweight="bold")

    # --- Panel (b): Unfolded Direction Space (a1, a2) with EXACT non-constant Phi_L / J_e ---
    u1_grid = np.linspace(-0.46, 0.72, 540)
    u2_grid = np.linspace(-0.74, 0.72, 540)
    U1, U2 = np.meshgrid(u1_grid, u2_grid)
    X1_f = U1 - gamma_true * (U2 ** 2)
    X2_f = 0.5 * kappa2 * (U2 ** 2) + c_bend * (X1_f ** 2)
    in_P = (X1_f >= px_min) & (X1_f <= px_max) & (X2_f >= py_min) & (X2_f <= py_max)

    # Exact physical unfolded integrand Phi_L(Phi(u1, u2)) / J_e (smoothly varying, bounded!)
    unfolded_val = np.where(in_P, phi_L(X1_f, X2_f), np.nan)
    ax2.set_facecolor("#ffffff")
    ax2.imshow(unfolded_val, origin="lower", extent=[-0.46, 0.72, -0.74, 0.72],
               cmap=cmap_int, aspect="auto", zorder=1, vmin=vmin_c, vmax=vmax_c)
    ax2.contour(U1, U2, in_P.astype(float), levels=[0.5], colors=[C_BLUE], linewidths=0.90, zorder=3)

    # Axis-aligned bounding box (wastes area)
    u1_hits = U1[in_P]; u2_hits = U2[in_P]
    aabb = patches.Rectangle((u1_hits.min(), u2_hits.min()),
                             u1_hits.max() - u1_hits.min(),
                             u2_hits.max() - u2_hits.min(),
                             lw=0.72, ls="--", edgecolor=C_MID, facecolor="none", zorder=4,
                             label="Axis-aligned box (wastes area)")
    ax2.add_patch(aabb)

    # DRiPPI sheared parabolic box W_omega (Eq. 4, det = 1)
    a1_min, a1_max = -0.115, 0.115
    a2_min, a2_max = -0.47, 0.47
    t_a2 = np.linspace(a2_min, a2_max, 120)
    left_u1  = a1_min + gamma_true * (t_a2 ** 2)
    right_u1 = a1_max + gamma_true * (t_a2 ** 2)
    poly_u1 = np.concatenate([left_u1, right_u1[::-1], [left_u1[0]]])
    poly_u2 = np.concatenate([t_a2, t_a2[::-1], [t_a2[0]]])
    ax2.plot(poly_u1, poly_u2, color=C_BLACK, lw=1.10, zorder=5,
             label=r"Sheared $W_\omega$ (Eq. 4, $\det=1$)")

    # Subtle internal grid of W_omega
    for frac in (0.25, 0.5, 0.75):
        a1_c = a1_min + frac * (a1_max - a1_min)
        ax2.plot(a1_c + gamma_true * (t_a2 ** 2), t_a2, color=C_BLACK, lw=0.28, alpha=0.28, zorder=2)
    for frac in (0.25, 0.5, 0.75):
        a2_c = a2_min + frac * (a2_max - a2_min)
        xs_c = np.linspace(a1_min, a1_max, 10) + gamma_true * (a2_c ** 2)
        ax2.plot(xs_c, np.full_like(xs_c, a2_c), color=C_BLACK, lw=0.28, alpha=0.28, zorder=2)

    # Explicit hairline dimension arrow showing exact parabolic shear gamma * a2^2!
    a2_ref = -0.47
    shear_dx = gamma_true * (a2_ref ** 2)
    ax2.plot([0.0, 0.0], [a2_ref - 0.09, 0.0], color=C_MID, lw=0.45, ls=":", zorder=2)
    ax2.annotate("", xy=(shear_dx, a2_ref - 0.08), xytext=(0.0, a2_ref - 0.08),
                 arrowprops=dict(arrowstyle="<->", lw=0.60, color=C_BLACK, mutation_scale=6))
    ax2.text(0.5 * shear_dx, a2_ref - 0.125, r"Shear $\gamma a_2^2$", fontsize=6.4,
             color=C_BLACK, ha="center", va="top")

    # Fold vertex d_f and two pre-image directions mapping to x0 (crisp charcoal, no green clash!)
    ax2.scatter([0.0], [0.0], color=C_VERM, edgecolors="white", lw=0.55, s=18, zorder=8)
    ax2.scatter([u1_root, u1_root], [u2_root, -u2_root], color=C_BLACK,
                edgecolors="white", lw=0.65, s=20, zorder=8)

    ax2.annotate("Fold vertex\n" + r"$\mathbf{d}_f$ (bounded)",
                 xy=(-0.018, -0.005), xytext=(-0.44, -0.18),
                 fontsize=6.3, color=C_VERM, fontweight="bold", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.60, color=C_VERM, mutation_scale=6),
                 zorder=9)

    ax2.annotate(r"$\boldsymbol{\omega}_1, \boldsymbol{\omega}_2 \mapsto \mathbf{x}_0$",
                 xy=(u1_root + 0.015, u2_root), xytext=(0.27, 0.10),
                 fontsize=6.5, color=C_BLACK, fontweight="bold", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.60, color=C_BLACK, mutation_scale=6),
                 zorder=9)
    ax2.annotate("", xy=(u1_root + 0.015, -u2_root), xytext=(0.37, 0.04),
                 arrowprops=dict(arrowstyle="-|>", lw=0.60, color=C_BLACK, mutation_scale=6),
                 zorder=9)

    ax2.set_xlim(-0.46, 0.76)
    ax2.set_ylim(-0.75, 0.80)
    ax2.set_xlabel(r"Tangent direction $\delta\omega_1 = a_1 + \gamma a_2^2$ (along $\mathbf{e}_1$)", fontsize=7.2)
    ax2.set_ylabel(r"Collapsing offset $a_2$ (along $\mathbf{e}_2$)", fontsize=7.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.3, handlelength=1.7)
    ax2.set_title(r"(b) Unfolded direction space: smooth $\Phi_L / J_e$", pad=5, fontsize=7.8, fontweight="bold")

    # Clean centered unfolding arrow in symmetric open gutter between ax1 (0.448) and ax2 y-label (~0.545)
    fig.text(0.494, 0.635, r"$\Phi^{-1}$", fontsize=8.2, fontweight="bold", ha="center", va="center", color=C_BLACK)
    fig.text(0.494, 0.575, r"$\longrightarrow$", fontsize=11.0, ha="center", va="center", color=C_BLACK)
    fig.text(0.494, 0.515, "unfold", fontsize=6.4, style="italic", ha="center", va="center", color=C_DARK)

    # Shared colorbar aligned flush from ax1 left spine to ax2 right spine (end labels inward-aligned!)
    sm = ScalarMappable(norm=Normalize(vmin_c, vmax_c), cmap=cmap_int)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.34, 1.35])
    cb.ax.set_xticklabels([r"$0$", r"Smooth & bounded ($\Phi_L / J_e$ in $W_\omega$)", r"$\to +\infty$ ($\Phi_L / J_\Phi$ at fold $g$)"])
    cb.ax.tick_params(labelsize=6.4, length=2.2, pad=1.8, width=0.5)
    lbls = cb.ax.get_xticklabels()
    lbls[0].set_ha("left")
    lbls[-1].set_ha("right")
    cb.outline.set_linewidth(0.5)

    out = FIG / "fig_unfolding.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_folding_number():
    """Fig. 6 (exact 1:1 single-column 3.33 x 1.62 in, flush column margins)."""
    fig = plt.figure(figsize=(3.33, 1.62))
    ax1 = fig.add_axes([0.072, 0.255, 0.408, 0.525])
    ax2 = fig.add_axes([0.576, 0.255, 0.408, 0.525])

    # Left: Low F << 1 (affine) — crisp midline + unambiguous HALF-height r* arrow!
    u1 = np.linspace(-0.24, 0.24, 300)
    u2 = np.linspace(0.76, 1.24, 300)
    U1, U2 = np.meshgrid(u1, u2)
    in_low = (np.abs(U1) <= 0.06) & (np.abs(U2 - 1.00) <= 0.085)
    ax1.axhline(1.0, color=C_TEAL, lw=0.60, ls=":", zorder=3)
    ax1.axvline(0.0, color=C_LIGHT, lw=0.45, ls=":", zorder=0)
    ax1.contourf(U1, U2, in_low.astype(float), levels=[0.5, 1.5], colors=[C_TEAL], alpha=0.26, zorder=1)
    ax1.contour(U1, U2, in_low.astype(float), levels=[0.5], colors=[C_TEAL], linewidths=0.95, zorder=2)
    ax1.add_patch(patches.Rectangle((-0.065, 1.00 - 0.09), 0.13, 0.18,
                                    lw=0.68, ls="--", ec=C_DARK, fc="none", zorder=4))
    ax1.annotate("", xy=(0.095, 1.09), xytext=(0.095, 1.00),
                 arrowprops=dict(arrowstyle="<->", lw=0.58, color=C_BLACK, mutation_scale=5.2))
    ax1.text(0.112, 1.045, r"$r^* \!\approx\! \frac{\Delta}{\sigma_2}$", fontsize=6.4, va="center")
    ax1.set_xlim(-0.20, 0.28)
    ax1.set_ylim(0.80, 1.20)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(0.55)
    ax1.set_xlabel(r"$a_1$", fontsize=6.9, labelpad=3)
    ax1.set_ylabel(r"$a_2$", fontsize=6.9, labelpad=3)
    ax1.set_title(r"$\mathcal{F} \ll 1$ (smooth)" "\n" r"Affine, $O(N^{-1})$", fontsize=7.2, fontweight="bold", pad=4)

    # Right: High F >= 1 (parabolic fold)
    u1b = np.linspace(-0.30, 0.26, 300)
    u2b = np.linspace(-0.62, 0.62, 300)
    U1b, U2b = np.meshgrid(u1b, u2b)
    in_hi = (np.abs(U1b - 0.45 * U2b**2) <= 0.055) & (0.5 * U2b**2 <= 0.12)
    ax2.axhline(0.0, color=C_VERM, lw=0.55, ls=":", zorder=0)
    ax2.axvline(0.0, color=C_LIGHT, lw=0.45, ls=":", zorder=0)
    ax2.contourf(U1b, U2b, in_hi.astype(float), levels=[0.5, 1.5], colors=[C_VERM], alpha=0.25, zorder=1)
    ax2.contour(U1b, U2b, in_hi.astype(float), levels=[0.5], colors=[C_VERM], linewidths=0.95, zorder=2)

    r_par = math.sqrt(2.0 * 0.12)
    t2 = np.linspace(-r_par, r_par, 100)
    px = np.concatenate([-0.062 + 0.45 * t2**2, (0.062 + 0.45 * t2**2)[::-1], [-0.062 + 0.45 * t2[0]**2]])
    py = np.concatenate([t2, t2[::-1], [t2[0]]])
    ax2.plot(px, py, color=C_DARK, lw=0.68, ls="--", zorder=3)

    ax2.annotate("", xy=(-0.09, r_par), xytext=(-0.09, 0.0),
                 arrowprops=dict(arrowstyle="<->", lw=0.58, color=C_BLACK, mutation_scale=5.5))
    ax2.text(-0.115, 0.245, r"$r^* \!\approx\! \sqrt{\frac{2\Delta}{\kappa_2}}$",
             fontsize=6.1, ha="right", va="center")
    ax2.set_xlim(-0.42, 0.24)
    ax2.set_ylim(-0.60, 0.60)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(0.55)
    ax2.set_xlabel(r"$a_1 + \gamma a_2^2$", fontsize=6.9, labelpad=3)
    ax2.set_ylabel(r"$a_2$", fontsize=6.9, labelpad=3)
    ax2.set_title(r"$\mathcal{F} \gtrsim 1$ (fold)" "\n" r"Parabolic, unfold", fontsize=7.2, fontweight="bold", pad=4)

    fig.text(0.50, 0.03, r"Dashed: enclosing box $W_\omega$ with universal half-width $r^*$ (Eq. 11)",
             fontsize=6.2, color=C_DARK, ha="center")

    out = FIG / "fig_folding_number.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_kernel_pipeline():
    """
    Fig. 7 (exact 1:1 full-width 7.00 x 2.26 in, flush margins & exact square panels):
      - Square panels (b) & (c) sized to exact physical square aspect (0.226 * 7.00 = 1.582 in
        vs 0.700 * 2.26 = 1.582 in) so matplotlib introduces zero hidden horizontal shrink gaps!
    """
    fig = plt.figure(figsize=(7.00, 2.34))
    ax1 = fig.add_axes([0.046, 0.210, 0.295, 0.685])
    ax2 = fig.add_axes([0.428, 0.210, 0.230, 0.685])
    ax3 = fig.add_axes([0.754, 0.210, 0.230, 0.685])

    # --- Panel (a): Pass 1 Double-Root Fold Snap ---
    a2 = np.linspace(-0.55, 0.62, 250)
    a_fold = 0.05
    s_curve = -0.18 + 1.6 * (a2 - a_fold) ** 2
    ax1.plot(a2, s_curve, color=C_BLACK, lw=1.15)
    ax1.axhline(0.0, color=C_MID, lw=0.60, ls="--")
    ax1.text(-0.51, -0.14, r"$\mathbf{p}_0$ ($s=0$)", fontsize=6.2, color=C_DARK)
    ax1.annotate("", xy=(-0.40, -0.01), xytext=(-0.40, -0.09),
                 arrowprops=dict(arrowstyle="-|>", lw=0.55, color=C_DARK, mutation_scale=5.5))

    r_off = math.sqrt(0.18 / 1.6)
    r_l, r_r = a_fold - r_off, a_fold + r_off
    ax1.scatter([r_l, r_r], [0.0, 0.0], s=14, color=C_BLUE, edgecolors="white", lw=0.4, zorder=6)
    ax1.annotate("Two lit rays", xy=(r_l, 0.025), xytext=(-0.12, 0.35),
                 fontsize=6.3, color=C_BLUE, ha="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_BLUE, mutation_scale=5.5))
    ax1.annotate("", xy=(r_r - 0.01, 0.03), xytext=(0.04, 0.32),
                 arrowprops=dict(arrowstyle="-|>", lw=0.58, color=C_BLUE, mutation_scale=5.5))

    a_init = 0.36
    s_init = -0.18 + 1.6 * (a_init - a_fold) ** 2
    eps = 0.11
    s_lo = -0.18 + 1.6 * (a_init - eps - a_fold) ** 2
    s_hi = -0.18 + 1.6 * (a_init + eps - a_fold) ** 2
    ax1.scatter([a_init], [s_init], s=14, color=C_DARK, marker="s", zorder=6)
    ax1.scatter([a_init - eps, a_init + eps], [s_lo, s_hi],
                s=11, facecolors="white", edgecolors=C_DARK, lw=0.75, zorder=6)
    ax1.text(0.46, -0.115, r"$\pm\varepsilon_{\mathrm{LS}}$", fontsize=6.2, color=C_DARK, ha="center", va="center")
    ax1.annotate("", xy=(a_init - eps, s_lo), xytext=(0.38, -0.115),
                 arrowprops=dict(arrowstyle="-|>", lw=0.55, color=C_DARK, mutation_scale=5.2, shrinkB=3.5))
    ax1.annotate("", xy=(a_init + eps, s_hi), xytext=(0.46, -0.075),
                 arrowprops=dict(arrowstyle="-|>", lw=0.55, color=C_DARK, mutation_scale=5.2, shrinkB=3.5))

    ax1.scatter([a_fold], [-0.18], s=18, color=C_VERM, edgecolors="white", lw=0.4, zorder=7)
    ax1.annotate("", xy=(a_fold + 0.025, -0.17), xytext=(a_init - 0.02, s_init - 0.02),
                 arrowprops=dict(arrowstyle="-|>", lw=0.90, color=C_VERM,
                                 connectionstyle="arc3,rad=0.28", mutation_scale=6.5))
    ax1.text(a_fold + 0.02, -0.36, r"Fold vertex $\mathbf{d}_f$" "\n" r"($a_{\mathrm{fold}} = -s'/\kappa$)",
             fontsize=6.2, color=C_VERM, fontweight="bold")

    ax1.set_xlim(-0.56, 0.64)
    ax1.set_ylim(-0.42, 0.48)
    ax1.set_xlabel(r"Collapsing direction $\mathbf{v}_2$ ($a_2$)", fontsize=7.0)
    ax1.set_ylabel(r"Signed offset $s(a_2)$", fontsize=7.0)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.set_title(r"(a) Pass 1: 1D double-root snap", fontsize=7.6, fontweight="bold", pad=5)

    def in_pixel_uv(u, v):
        du = (u - 0.50) / 0.30
        dv = (v - 0.50) / 0.34
        bend = 0.22 * (dv ** 2) - 0.05
        return ((du - bend) ** 2 + dv ** 2) <= 1.0

    uu = np.linspace(0, 1, 240)
    vv = np.linspace(0, 1, 240)
    UU, VV = np.meshgrid(uu, vv)
    SIL = in_pixel_uv(UU, VV).astype(float)
    rng = np.random.default_rng(17)

    # --- Panel (b): DRiPPI-General (R=1, 4x4 stratified) ---
    ax2.contourf(UU, VV, SIL, levels=[0.5, 1.5], colors=["#d6e8f5"], zorder=1)
    ax2.contour(UU, VV, SIL, levels=[0.5], colors=[C_BLUE], linewidths=0.95, zorder=3)
    for k in range(5):
        ax2.axhline(k / 4.0, color="#cbd5e1", lw=0.45, zorder=2)
        ax2.axvline(k / 4.0, color="#cbd5e1", lw=0.45, zorder=2)
    for gx in range(4):
        for gy in range(4):
            sub_u = np.linspace(gx / 4, (gx + 1) / 4, 15)
            sub_v = np.linspace(gy / 4, (gy + 1) / 4, 15)
            SU, SV = np.meshgrid(sub_u, sub_v)
            vals = in_pixel_uv(SU, SV)
            if vals.any() and not vals.all():
                # Unmistakable warm yellow matching caption!
                ax2.add_patch(patches.Rectangle((gx / 4, gy / 4), 0.25, 0.25,
                                                fc="#fff0b3", ec="none", alpha=0.82, zorder=0))
            su = (gx + 0.22 + 0.56 * rng.random()) / 4.0
            sv = (gy + 0.22 + 0.56 * rng.random()) / 4.0
            if in_pixel_uv(su, sv):
                ax2.scatter([su], [sv], s=11, color=C_BLACK, zorder=5)
            else:
                ax2.scatter([su], [sv], s=11, facecolors="white", edgecolors=C_DARK, lw=0.70, zorder=5)

    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_aspect("equal")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_xlabel(r"Box coord $u \in [0, 1]$", fontsize=7.0)
    ax2.set_ylabel(r"Box coord $v \in [0, 1]$", fontsize=7.0)
    ax2.set_title(r"(b) General ($R=1$): $\Theta(N^{-3/4})$", fontsize=7.6, fontweight="bold", pad=5)
    fig.text(0.546, 0.040, r"$\bullet$ hit   $\circ$ miss   (yellow: boundary strata)",
             fontsize=6.2, color=C_DARK, ha="center")

    # --- Panel (c): DRiPPI-Adaptive (R=2, M=8 64-bit uint2 mask) ---
    M = 8
    ax3.contourf(UU, VV, SIL, levels=[0.5, 1.5], colors=["#d6e8f5"], zorder=1)
    ax3.contour(UU, VV, SIL, levels=[0.5], colors=[C_BLUE], linewidths=0.95, zorder=4)
    for k in range(M + 1):
        ax3.axhline(k / M, color="#cbd5e1", lw=0.35, zorder=2)
        ax3.axvline(k / M, color="#cbd5e1", lw=0.35, zorder=2)

    hit_grid = np.zeros((M, M), dtype=bool)
    for gx in range(M):
        for gy in range(M):
            hit_grid[gx, gy] = bool(in_pixel_uv((gx + 0.5) / M, (gy + 0.5) / M))

    bnd_grid = np.zeros((M, M), dtype=bool)
    for gx in range(M):
        for gy in range(M):
            has_h, has_m = False, False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < M and 0 <= ny < M:
                        if hit_grid[nx, ny]: has_h = True
                        else: has_m = True
                    else:
                        has_m = True
            bnd_grid[gx, gy] = has_h and has_m

    for gx in range(M):
        for gy in range(M):
            if bnd_grid[gx, gy]:
                # Unmistakable coral-rose ring matching caption!
                ax3.add_patch(patches.Rectangle((gx / M, gy / M), 1.0 / M, 1.0 / M,
                                                fc="#fadbd8", ec="#e57373", lw=0.45, alpha=0.80, zorder=2))
                for sx in range(2):
                    for sy in range(2):
                        ru = (gx + (sx + 0.25 + 0.5 * rng.random()) / 2.0) / M
                        rv = (gy + (sy + 0.25 + 0.5 * rng.random()) / 2.0) / M
                        if in_pixel_uv(ru, rv):
                            ax3.scatter([ru], [rv], s=4.2, color=C_VERM, zorder=6)
                        else:
                            ax3.scatter([ru], [rv], s=4.2, facecolors="white", edgecolors=C_VERM, lw=0.55, zorder=6)
            else:
                ru = (gx + 0.30 + 0.40 * rng.random()) / M
                rv = (gy + 0.30 + 0.40 * rng.random()) / M
                ax3.scatter([ru], [rv], s=6.5, marker="x", color="#64748b", lw=0.55, zorder=5)

    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.set_aspect("equal")
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_xlabel(r"Box coord $u \in [0, 1]$", fontsize=7.0)
    ax3.set_title(r"(c) Adaptive ($M=8$): $\Theta(N^{-9/8})$", fontsize=7.6, fontweight="bold", pad=5)
    fig.text(0.874, 0.040, r"Red ring: $k_{\mathrm{sub}}^2$ ($\bullet$/$\circ$);  $\times$: $1\times 1$ floor",
             fontsize=6.2, color=C_DARK, ha="center")

    out = FIG / "fig_kernel_pipeline.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_convergence_split(summary: dict):
    """
    Exact 1:1 print-scale convergence figures (flush margins, clean typography):
      - fig_convergence_gpu.pdf  (7.00 x 2.38 in: single crisp borderless top legend,
                                  "(lower is better)" on axes, zero chart junk)
      - fig_convergence_fp64.pdf (3.33 x 2.02 in: flush column margins, compact borderless legend)
    """
    # === FIGURE 9: Spacious 2-panel GPU Equal-Time Pareto (7.00 x 2.38 in) ===
    # Softened connecting trajectories (zorder=3) with crisp white-haloed markers layered above (zorder=5..6)
    fig = plt.figure(figsize=(7.00, 2.38))
    ax1 = fig.add_axes([0.078, 0.195, 0.402, 0.615])
    ax2 = fig.add_axes([0.583, 0.195, 0.402, 0.615])

    styles = [
        # (key, color, marker, ls, line_lw, line_alpha, ms, z_mk, label)
        ("drippi_ultrafast", C_ORANGE, "D", "-",  0.88, 0.80, 4.1, 6, "DRiPPI-UltraFast"),
        ("drippi_fast",      C_TEAL,   "^", "-",  0.88, 0.80, 4.4, 6, "DRiPPI-Fast"),
        ("drippi_gen",       C_BLACK,  "s", "-",  0.88, 0.80, 3.8, 6, "DRiPPI-General"),
        ("drippi_adapt",     C_BLUE,   "o", "-",  0.98, 0.88, 4.2, 7, "DRiPPI-Adaptive"),
        ("specpoly",         C_VERM,   "X", "--", 0.72, 0.58, 4.4, 5, r"SpecPoly$^*$"),
        ("sms",              C_PURPLE, "v", ":",  0.75, 0.58, 4.1, 5, "SMS"),
        ("sppm",             C_MID,    "P", "-.", 0.82, 0.72, 4.2, 5, r"SPPM ($r_0^*$)"),
    ]

    handles, labels = [], []
    for ax, sc, title, xlim, ylim in [
        (ax1, "pool_sds", "(a) Sunlit Pool SDS (RTX 4090)", (0.50, 150.0), (0.028, 7.5)),
        (ax2, "ring_sds", "(b) Golden Ring SDS (RTX 4090)", (0.65, 220.0), (0.0028, 1.80)),
    ]:
        for key, col, mk, ls, lw, la, ms, zmk, lbl in styles:
            pts = summary["convergence_curves"][sc][key]
            xs = [p["gpu_ms"] for p in pts]
            ys = [p["hdr_rmse"] for p in pts]
            # Subtle trajectory line underneath
            ax.loglog(xs, ys, color=col, linestyle=ls, linewidth=lw, alpha=la, zorder=3)
            # Prominent crisp markers on top so lines never obscure data points
            ax.loglog(xs, ys, color=col, marker=mk, linestyle="none", markersize=ms,
                      markeredgecolor="white", markeredgewidth=0.70, zorder=zmk)
            if sc == "pool_sds":
                # Clean legend proxy showing both softened line and crisp marker
                h, = ax.plot([], [], color=col, marker=mk, linestyle=ls, linewidth=lw,
                             markersize=ms, markeredgecolor="white", markeredgewidth=0.55, label=lbl)
                handles.append(h)
                labels.append(lbl)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator([1.0, 10.0, 100.0]))
        ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100"]))
        ax.grid(True, which="major", color="#e2e8f0", lw=0.40, zorder=0)
        ax.grid(True, which="minor", color="#f1f5f9", lw=0.25, zorder=0)
        ax.set_xlabel("Measured GPU time (ms, lower is better)", fontsize=7.0)
        ax.set_ylabel("Linear HDR RMSE (lower is better)", fontsize=7.0)
        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Single compact borderless horizontal legend centered cleanly above panel titles (zero overlap!)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.995),
               ncol=7, frameon=False, fontsize=6.0, columnspacing=0.95,
               handlelength=1.55, handletextpad=0.35)

    out_gpu = FIG / "fig_convergence_gpu.pdf"
    fig.savefig(out_gpu)
    plt.close(fig)
    print(f"Saved {out_gpu}")

    # === FIGURE 10: Full-Width 3-Panel Shared-Y FP64 Scatterplot + Thin Dotted Theory ===
    fp64_all = json.loads((RES / "fp64_rate_verification.json").read_text())
    fp_lit = fp64_all["A2_Lit (+0.25px)"]
    fp_drk = fp64_all["A2_Dark (-0.30px)"]

    fig = plt.figure(figsize=(7.00, 1.94))
    w_p = 0.278
    gap_p = 0.032
    x0_p = 0.078
    axes = [
        fig.add_axes([x0_p + idx * (w_p + gap_p), 0.220, w_p, 0.570])
        for idx in range(3)
    ]

    panels = [
        ("lhs",         C_ORANGE, "^", -0.500, r"(a) 1D-LHS (theory $N^{-1/2}$)"),
        ("general_r1",  C_BLACK,  "s", -0.750, r"(b) General $R=1$ (theory $N^{-3/4}$)"),
        ("adaptive_r2", C_BLUE,   "o", -1.125, r"(c) Adaptive $R=2$ (theory $N^{-9/8}$)"),
    ]

    for idx, (ax, (key, col, mk, th_slope, title)) in enumerate(zip(axes, panels)):
        for series, is_lit in ((fp_lit[key], True), (fp_drk[key], False)):
            Ns = np.asarray(series["N"], dtype=float)
            ys = np.asarray(series["rmse"], dtype=float)
            lo = np.asarray(series["ci95_lo"], dtype=float)
            hi = np.asarray(series["ci95_hi"], dtype=float)
            # Thin dotted theoretical power-law slope line anchored at geometric mean
            log_c = float(np.mean(np.log(ys) - th_slope * np.log(Ns)))
            n_line = np.geomspace(15.0, 4800.0, 80)
            y_th = np.exp(log_c + th_slope * np.log(n_line))
            ax.loglog(n_line, y_th, color=col, ls=":", lw=0.85,
                      alpha=0.85 if is_lit else 0.65, zorder=3)
            # Subtle 95% bootstrap CI error bars + crisp scatter points
            ax.errorbar(Ns, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=col,
                        elinewidth=0.50, alpha=0.50, capsize=0, zorder=4)
            if is_lit:
                ax.loglog(Ns, ys, color=col, marker=mk, ls="none", ms=3.3,
                          markeredgecolor="white", markeredgewidth=0.45, zorder=6)
            else:
                ax.loglog(Ns, ys, color=col, marker=mk, ls="none", ms=3.1,
                          markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.65, zorder=5)

        # Clean in-panel statistical readout (bottom-left open whitespace)
        def _st(d_c):
            sl = f"{d_c['slope']:.2f}".replace("-", "\u2212")
            return f"{sl}\u00b1{d_c['slope_ci95']:.2f} ($R^2$={d_c['r2']:.3f})"

        ax.text(0.04, 0.07,
                f"Lit:  {_st(fp_lit[key])}\nDark: {_st(fp_drk[key])}",
                transform=ax.transAxes, fontsize=5.45, color=C_BLACK,
                va="bottom", ha="left", linespacing=1.28,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e2e8f0", lw=0.45, alpha=0.92),
                zorder=8)

        ax.set_xlim(13, 5600)
        ax.set_ylim(0.0030, 3.0)
        ax.xaxis.set_major_locator(FixedLocator([100.0, 1000.0]))
        ax.grid(True, which="major", color="#e2e8f0", lw=0.38, zorder=0)
        ax.grid(True, which="minor", color="#f1f5f9", lw=0.22, zorder=0)
        ax.set_title(title, fontsize=7.0, fontweight="bold", pad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Fold RMSE (FP64, 512 trials)", fontsize=6.9)
        else:
            ax.set_yticklabels([])

    fig.text(0.515, 0.035, r"Rays per fold pixel ($N$, 20 budgets per curve)",
             fontsize=7.0, ha="center", va="bottom", color=C_BLACK)

    # Universal borderless top legend
    leg_h = [
        Line2D([0], [0], color=C_DARK, marker="o", ls="none", ms=3.6,
               markeredgecolor="white", markeredgewidth=0.45, label=r"Lit fold ($+0.25$ px)"),
        Line2D([0], [0], color=C_DARK, marker="o", ls="none", ms=3.4,
               markerfacecolor="white", markeredgecolor=C_DARK, markeredgewidth=0.70,
               label=r"Dark fold ($-0.30$ px)"),
        Line2D([0], [0], color=C_DARK, ls=":", lw=0.95, label="Exact theoretical power-law slope"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.515, 0.995),
               ncol=3, frameon=False, fontsize=6.0, columnspacing=1.4,
               handlelength=1.8, handletextpad=0.4)

    out_fp64 = FIG / "fig_convergence_fp64.pdf"
    fig.savefig(out_fp64)
    plt.close(fig)
    print(f"Saved {out_fp64}")


def write_tables(summary: dict):
    r"""Generate unified full-width `\footnotesize` booktabs LaTeX tables directly from JSON."""
    ztest = json.loads((RES / "unbiased_ztest_32seeds.json").read_text())
    inst = json.loads((RES / "instant_summary.json").read_text())

    scenes = [
        ("pool_sds",    r"Sunlit Pool (1-b.\ SDS)"),
        ("ring_sds",    r"Golden Ring ($A_2$+$A_3$ SDS)"),
        ("crystal_sds", r"Refr.\ Crystal (2-b.\ SDS)"),
        ("crystal_c0",  r"36-Facet $C^0$ Crystal"),
        ("pool_sd",     r"Direct Pool (Wide SD)"),
    ]
    methods = [
        ("drippi_ultrafast", r"\textbf{\textsf{DRiPPI-UltraFast}}"),
        ("drippi_fast",      r"\textbf{\textsf{DRiPPI-Fast}}"),
        ("drippi_gen",       r"\textbf{\textsf{DRiPPI-General}}"),
        ("drippi_adapt",     r"\textbf{\textsf{DRiPPI-Adaptive}}"),
        ("specpoly",         r"\SpecPoly{}"),
        ("sms",              r"SMS"),
        ("sppm",             r"SPPM ($r_0^*$)"),
        ("lt",               r"Global LT"),
    ]

    t1_rows = []
    for si, (sc, slbl) in enumerate(scenes):
        if si > 0:
            t1_rows.append(r"\midrule")
        ms = summary["scenes"][sc]["methods"]
        best_rmse = min(ms[m]["hdr_rmse"] for m, _ in methods if m in ms)
        first = True
        for m, mlbl in methods:
            if m not in ms:
                continue
            d = ms[m]
            sc_c = slbl if first else ""
            first = False
            rmse_s = f"{d['hdr_rmse']:.4f}"
            if abs(d["hdr_rmse"] - best_rmse) < 1e-9:
                rmse_s = r"\textbf{" + rmse_s + "}"
            flux_v = 0.0 if abs(d["flux_err_pct"]) < 0.005 else d["flux_err_pct"]
            flux_s = "0.00" if flux_v == 0.0 else f"{flux_v:+.2f}"
            t1_rows.append(
                f"{sc_c} & {mlbl} & "
                f"${d['gpu_ms_median']:.2f} \\pm {d['gpu_ms_ci95']:.2f}$ & "
                f"{rmse_s} & {d['fold_hdr_rmse']:.4f} & "
                f"{d['srgb_psnr_db']:.2f} & "
                f"${flux_s}\\%$ & {d['max_lum']:.1f} \\\\"
            )

    t1 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Head-to-head RTX~4090 Vulkan~1.3 benchmark across five $768\times 768$ scenes (6-run ABBA/BAAB medians $\pm$ 95\% CI of total GPU time including primary G-buffer; 0~NaN/Inf, 0~SPPM hash overflows). Bold marks lowest linear HDR RMSE per scene; \SpecPoly{} is our shared $8\times 8$ tile-assisted multi-start Newton proxy reproducing the $P_b=1$ variance regime of~\cite{fan2024specular,fan2025bernstein}, and SPPM ($r_0^*$) uses per-scene oracle-tuned initial radius $r_0^*$ (DRiPPI uses fixed defaults).}",
        r"\label{tab:main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Scene & Method & GPU Time (ms) & HDR RMSE & Fold RMSE & sRGB PSNR (dB) & Flux Err & Max $L$ \\",
        r"\midrule",
        *t1_rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ])

    t2_rows = []
    for si, (sc, slbl) in enumerate([("pool_sds", r"Sunlit Pool (1-b.\ SDS)"), ("ring_sds", r"Golden Ring ($A_2$+$A_3$ SDS)")]):
        if si > 0:
            t2_rows.append(r"\midrule")
        sd = ztest["scenes"][sc]
        first = True
        for m, mlbl in methods:
            if m not in sd:
                continue
            d = sd[m]
            sc_c = slbl if first else ""
            first = False
            t2_rows.append(
                f"{sc_c} & {mlbl} & "
                f"${d['all_bias_pct']:+.3f}\\%$ & ${d['all_z']:+.2f}$ & "
                f"${d['fold_bias_pct']:+.3f}\\%$ & ${d['fold_z']:+.2f}$ & "
                f"{d['avg32_hdr_rmse']:.5f} \\\\"
            )

    t2 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Equal-time matched 32-seed GPU unbiasedness $z$-test ($768\times 768$, RTX~4090, independent-seed fold mask). On Golden Ring all four DRiPPI tiers satisfy $|z|<1$, and \textsf{DRiPPI-Adaptive} cuts 32-seed average RMSE by $15\times$ vs.\ \SpecPoly{} and $3.5\times$ vs.\ SPPM ($r_0^*$); on Sunlit Pool \textsf{DRiPPI-General} cuts 32-seed RMSE by $26\times$ vs.\ \SpecPoly{} and $2.8\times$ vs.\ SPPM ($r_0^*$) (\textsf{Adaptive}: $24.8\times$ / $2.7\times$), whereas SPPM's gather-kernel blur plateaus at $2.7\times$--$3.5\times$ higher pixelwise RMSE.}",
        r"\label{tab:ztest}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}",
        r"\toprule",
        r"Scene & Method & Whole-Image Bias & Whole-Image $z$ & Top-10\% Fold Bias & Fold $z$ & 32-Seed Avg RMSE \\",
        r"\midrule",
        *t2_rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ])

    t3_rows = []
    for sc, slbl in [
        ("pool_sds",    r"Sunlit Pool (1-b.\ SDS)"),
        ("ring_sds",    r"Golden Ring ($A_2$+$A_3$ SDS)"),
        ("crystal_sds", r"Refr.\ Crystal (2-b.\ SDS)"),
        ("crystal_c0",  r"36-Facet $C^0$ Crystal"),
        ("pool_sd",     r"Direct Pool (Wide SD)"),
    ]:
        uf = summary["scenes"][sc]["methods"]["drippi_ultrafast"]
        ins = inst[sc]
        dt = 100.0 * (ins["gpu_ms_median"] - uf["gpu_ms_median"]) / uf["gpu_ms_median"]
        rat = ins["hdr_rmse"] / uf["hdr_rmse"]
        dpsnr = ins["srgb_psnr_db"] - uf["srgb_psnr_db"]
        t3_rows.append(
            f"{slbl} & {uf['gpu_ms_median']:.2f} & {ins['gpu_ms_median']:.2f} & "
            f"${dt:+.1f}\\%$ & {uf['hdr_rmse']:.4f} & {ins['hdr_rmse']:.4f} & "
            f"\\textbf{{{rat:.2f}$\\times$}} & ${ins['flux_err_pct']:+.2f}\\%$ & ${dpsnr:+.2f}$~dB \\\\"
        )

    t3 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Negative ablation (measured in the same counterbalanced ABBA/BAAB session): replacing Pass-3 unfolded rays in \textsf{DRiPPI-UltraFast} with 0-ray analytical slab quadrature (\textsf{DRiPPI-Instant}). Removing Pass-3 rays saves 11.9\%--25.9\% on smooth scenes while degrading HDR RMSE $1.92\times$--$8.22\times$ and collapsing flux by $-23.24\%$ on coarse $C^0$ geometry.}",
        r"\label{tab:instant}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"Scene & UltraFast (ms) & Instant (ms) & Time $\Delta t$ & UltraFast RMSE & Instant RMSE & RMSE Ratio & Instant Flux Err & PSNR $\Delta$ \\",
        r"\midrule",
        *t3_rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ])

    out = PAPER / "tables.tex"
    out.write_text("\n\n".join([
        "% Programmatically generated from experiments/results/*.json",
        r"\newcommand{\TableMain}{" + "\n" + t1 + "\n}",
        r"\newcommand{\TableZTest}{" + "\n" + t2 + "\n}",
        r"\newcommand{\TableInstant}{" + "\n" + t3 + "\n}",
    ]), encoding="utf-8")
    print(f"Wrote {out}")


def main():
    summary = json.loads((RES / "benchmark_summary.json").read_text())
    export_raw_tiles(summary)
    make_fig_sheet_intuition()
    make_fig_snell_and_divergence()
    make_fig_unfolding()
    make_fig_folding_number()
    make_fig_kernel_pipeline()
    make_fig_convergence_split(summary)
    write_tables(summary)
    print("All true 1:1 print-scale paper assets generated cleanly.")


if __name__ == "__main__":
    main()
