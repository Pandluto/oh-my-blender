"""Oh My Blender — Official Brand Asset Renderer (Native 4K 3840x2160 + Exact 4:3 2880x2160 & 1080p).

Strict baseline inheritance:
  1. Hero Backgrounds (16:9 + 4:3): inherits approved `concept_03_v6` / `v11_opening` geometry
     (-27.74 deg seam, exact 90.00 deg (0,0) perpendicular rail, #FAFAF8 warm paper + #F1F2F0
     cool micro-dot plane, hollow 2D/3D, official `>>>` Play-Tetrahedron mark, right `for Agent`),
     upgraded to `Oh My` (Inter 300) / `Blender` (Inter 800) + `Agent-driven 2D & 3D / framework for Blender.`.
  2. Dual-Ratio C2 Cover Templates (16:9 + 4:3): inherits approved C2 (`ep02_c01_v3b`) geometry
     (pure warm #FAFAF8 upper-right `for Agent` zone, hanging solid vermilion right-triangle +
     parallel graphite echo outline, non-crossing dashed axis, -27.74 / +62.26 deg L-cut,
     exact left-aligned 16:9 -> 4:3 crop), upgraded to `Oh My / Blender` + `OH MY BLENDER // 01`.
     Outputs:
       - Reusable blank transparent RGBA overlays (no title/episode digits; drop directly into NLE/PS)
       - Sample titled transparent RGBA overlays
       - Sample full composited 16:9 + 4:3 covers (4K & 1080p)
  3. Comparison Wall Template (4K 16:9) & Letterbox Labels (4K 16:9 RGBA):
     inherits `ep02_chen_v3_4k/compare_template_bg_4k.png` with `Oh My / Blender` branding.

Usage:
  python src/blender/bl.py out/oh_my_blender_brand/render_omb_brand_assets.py
"""
from __future__ import annotations

import math
import sys
import os
from pathlib import Path

ROOT = Path(os.environ.get("OMB_WORKSPACE_ROOT", ".")).resolve()
OUT_DIR = ROOT / "out" / "oh_my_blender_brand"
COVERS_V1_DIR = OUT_DIR
FEATURE_IMG = Path(os.environ["OMB_COVER_BACKDROP"]) if os.environ.get("OMB_COVER_BACKDROP") else None
MOTION_KIT = ROOT / "out" / "promo_reel" / "motion_kit"

for p_str in [str(MOTION_KIT), str(ROOT / "src" / "blender")]:
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import swiss_kit as sk  # noqa: E402, F401
import bpy  # noqa: E402
from blender2dkits import core, mask, shape, text  # noqa: E402
from pv_techniques import halftone2  # noqa: E402

# =============================================================================
# EDITABLE BRAND / TEMPLATE CONSTANTS
# =============================================================================
BRAND_LINE_1 = "Oh My "
BRAND_LINE_2 = "Blender "
SUBTITLE_L1 = "Agent-driven 2D & 3D "
SUBTITLE_L2 = "framework for Blender. "

SAMPLE_EP_TAG = "EP.01 "
SAMPLE_EP_NUM = "01 "
SAMPLE_TITLE_L1 = "让Agent读懂 "
SAMPLE_TITLE_L2 = "2D与3D动效 "
SAMPLE_FOOTER = "OH MY BLENDER // 01 "
BLANK_FOOTER = "OH MY BLENDER "

# =============================================================================
# SHARED GEOMETRY & PALETTE (100% LOCKED TO APPROVED BASELINES)
# =============================================================================
K = 2.0  # Exact native 4K (3840x2160) vector scale over 1080p
W, H = 3840, 2160

PAPER_WARM = "#FAFAF8"
PAPER_COOL = "#F1F2F0"
INK = "#111213"
INK_FRAME = "#27272A"
SLATE_LIGHT = "#94A3B8"
SLATE_MID = "#334155"
MUTED_SUB = "#64748B"
SEAM_LINE = "#1E2024"
VERMILION = "#FF4D1A"

INTER = "Inter Variable"
OPLUS = "'OPlusSans 3.0'"
BARLOW = "Barlow Black"
MONO_SB = "IBM Plex Mono SemiBold"

FONT_MAP = {
    INTER: ("Inter-VariableFont_opsz,wght.ttf", None),
    OPLUS: ("OPlusSans3-bold.ttf", "'OPlusSans 3.0'"),
    BARLOW: ("Barlow Black", None),
    MONO_SB: ("IBM Plex Mono SemiBold", None),
}

SLOPE_DN = -142.0 / 270.0   # -27.7417 deg
M_PERP_POS = +270.0 / 142.0 # +62.2583 deg
TRI_WH_RATIO = (1.0 / M_PERP_POS) + (1.0 / abs(SLOPE_DN))  # 2.4273344

# C2 Cover anchor geometry (4K = 2x of 1080p)
VX, VY = 490.0 * K, 240.0 * K
X_TOP_SPINE = VX + VY / abs(SLOPE_DN)
X_BOT_RAIL = VX + (H - VY) / M_PERP_POS
X_TOP_EXT = VX - VY / M_PERP_POS


def _rounded_rect_d(x: float, y: float, w: float, h: float, r: float) -> str:
    r = min(r, w * 0.5, h * 0.5)
    k = r * 0.55228475
    x0, y0, x1, y1 = x, y, x + w, y + h
    return (
        f"M {x0 + r:.3f} {y0:.3f} "
        f"L {x1 - r:.3f} {y0:.3f} "
        f"C {x1 - r + k:.3f} {y0:.3f} {x1:.3f} {y0 + r - k:.3f} {x1:.3f} {y0 + r:.3f} "
        f"L {x1:.3f} {y1 - r:.3f} "
        f"C {x1:.3f} {y1 - r + k:.3f} {x1 - r + k:.3f} {y1:.3f} {x1 - r:.3f} {y1:.3f} "
        f"L {x0 + r:.3f} {y1:.3f} "
        f"C {x0 + r - k:.3f} {y1:.3f} {x0:.3f} {y1 - r + k:.3f} {x0:.3f} {y1 - r:.3f} "
        f"L {x0:.3f} {y0 + r:.3f} "
        f"C {x0:.3f} {y0 + r - k:.3f} {x0 + r - k:.3f} {y0:.3f} {x0 + r:.3f} {y0:.3f} Z"
    )


def _tri_d(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> str:
    return f"M {p0[0]:.3f} {p0[1]:.3f} L {p1[0]:.3f} {p1[1]:.3f} L {p2[0]:.3f} {p2[1]:.3f} Z"


def _add_text(
    name: str, content: str, font: str, size_px: int, x: float, y: float,
    color: str = INK, weight: int | None = None, tracking_em: float = 0.0,
    stroke=None, anchor: str = "baseline-left", z: float = 4.5, opacity: float = 1.0,
):
    f_file, f_fam = FONT_MAP[font]
    return text.text_layer(
        name, content, font=f_file, family=f_fam, weight=weight,
        size_px=size_px, x=x, y=y, color=color,
        tracking=tracking_em * size_px, stroke=stroke,
        anchor=anchor, z=z, opacity=opacity,
    )


def _new_scene(name: str):
    sc = core.new_scene(name, 1, 1, width=W, height=H, fps=60, reset=True)
    ct = OUT_DIR / "_cache" / f"text_{name}"
    cs = OUT_DIR / "_cache" / f"shape_{name}"
    ct.mkdir(parents=True, exist_ok=True)
    cs.mkdir(parents=True, exist_ok=True)
    text.set_raster_dir(ct)
    shape.set_cache_dir(cs)
    return sc


def _render_still(sc, out_path: Path, transparent: bool = True) -> None:
    text.refresh_all(sc)
    core.finalize(sc)
    sc.render.dither_intensity = 0.0
    sc.render.film_transparent = transparent
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.frame_set(1)
    sc.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[rendered 4K] {out_path.name}", flush=True)


def add_official_logo_mark(
    prefix: str, cx: float, cy: float, scale: float, z_base: float = 4.0, bg_ko: str = PAPER_WARM
) -> dict:
    ox = cx - 259.0 * scale
    oy = cy - 256.0 * scale
    objs = {}

    def pt(x: float, y: float) -> tuple[float, float]:
        return (ox + x * scale, oy + y * scale)

    p0, p1, p2 = pt(124, 114), pt(394, 256), pt(208, 256)
    objs["facet"] = shape.path_layer(
        f"{prefix}_facet",
        f"M {p0[0]:.2f} {p0[1]:.2f} L {p1[0]:.2f} {p1[1]:.2f} L {p2[0]:.2f} {p2[1]:.2f} Z",
        fill="#141416", stroke=None, z=z_base, opacity=0.025,
    )

    chev_xs = (178.0, 211.0, 244.0)
    chev_cols = (SLATE_LIGHT, SLATE_MID, INK)
    sw_main, sw_ko = max(2.2, 31.0 * scale), max(3.0, 39.0 * scale)
    for idx, (bx, col) in enumerate(zip(chev_xs, chev_cols)):
        a, b, c = pt(bx, 204), pt(bx + 52.0, 256), pt(bx, 308)
        d_ch = f"M {a[0]:.2f} {a[1]:.2f} L {b[0]:.2f} {b[1]:.2f} L {c[0]:.2f} {c[1]:.2f}"
        z_c = z_base + 0.05 + idx * 0.06
        if idx > 0:
            shape.path_layer(
                f"{prefix}_chev{idx}_ko", d_ch,
                fill=None, stroke=bg_ko, stroke_width=sw_ko,
                linecap="round", linejoin="round", z=z_c, opacity=1.0,
            )
        shape.path_layer(
            f"{prefix}_chev{idx}", d_ch,
            fill=None, stroke=col, stroke_width=sw_main,
            linecap="round", linejoin="round", z=z_c + 0.02, opacity=1.0,
        )

    t0, t1, t2 = pt(124, 114), pt(394, 256), pt(124, 398)
    shape.path_layer(
        f"{prefix}_frame",
        f"M {t0[0]:.2f} {t0[1]:.2f} L {t1[0]:.2f} {t1[1]:.2f} L {t2[0]:.2f} {t2[1]:.2f} Z",
        fill=None, stroke=INK_FRAME, stroke_width=max(2.0, 4.2 * scale),
        linecap="round", linejoin="round", z=z_base + 0.25, opacity=0.90,
    )

    apex = pt(208, 256)
    for ei, (ea, eb) in enumerate([(t0, apex), (t2, apex), (apex, t1)]):
        shape.path_layer(
            f"{prefix}_edge{ei}",
            f"M {ea[0]:.2f} {ea[1]:.2f} L {eb[0]:.2f} {eb[1]:.2f}",
            fill=None, stroke=INK_FRAME, stroke_width=max(1.4, 2.6 * scale),
            linecap="round", linejoin="round", z=z_base + 0.28, opacity=0.28,
        )

    pcx, pcy = pt(296, 335)
    ko_w, ko_h, ko_r = 80.0 * scale, 36.0 * scale, 18.0 * scale
    in_w, in_h, in_r = 72.0 * scale, 28.0 * scale, 14.0 * scale
    objs["pill_ko"] = shape.path_layer(
        f"{prefix}_pill_ko",
        _rounded_rect_d(pcx - ko_w * 0.5, pcy - ko_h * 0.5, ko_w, ko_h, ko_r),
        fill=bg_ko, stroke=None, z=z_base + 0.34, opacity=1.0,
    )
    objs["pill"] = shape.path_layer(
        f"{prefix}_pill",
        _rounded_rect_d(pcx - in_w * 0.5, pcy - in_h * 0.5, in_w, in_h, in_r),
        fill=VERMILION, stroke=None, z=z_base + 0.36, opacity=1.0,
    )
    objs["pill_center"] = (pcx, pcy, ko_w, ko_h, ko_r)
    return objs


def axis_pt_at_y(y: float) -> tuple[float, float]:
    return (X_TOP_EXT + y / M_PERP_POS, y)


def add_dashed_segment(
    prefix: str, p0: tuple[float, float], p1: tuple[float, float],
    dash_px: float, gap_px: float, width: float, color: str, z: float, opacity: float,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    total = math.hypot(dx, dy)
    if total < 1e-3:
        return
    ux, uy = dx / total, dy / total
    s = 0.0
    idx = 0
    while s < total - 1e-3:
        s_end = min(total, s + dash_px)
        a = (p0[0] + ux * s, p0[1] + uy * s)
        b = (p0[0] + ux * s_end, p0[1] + uy * s_end)
        core.line_layer(f"{prefix}_d{idx:02d}", a, b, width, color, z=z, opacity=opacity)
        s += dash_px + gap_px
        idx += 1


def add_c2_corner_anchor(prefix: str, x0: float, y0: float, h_in: float, h_out: float, z_base: float = 4.2) -> None:
    def _d(h: float) -> str:
        p0 = (x0, y0)
        p1 = (x0 + h / M_PERP_POS, y0 + h)
        p2 = (x0 + h * TRI_WH_RATIO, y0)
        return _tri_d(p0, p1, p2)

    shape.path_layer(f"{prefix}_echo", _d(h_out), fill=None, stroke=SEAM_LINE, stroke_width=1.2 * K, linejoin="miter", z=z_base, opacity=0.34)
    shape.path_layer(f"{prefix}_solid", _d(h_in), fill=VERMILION, stroke=None, z=z_base + 0.05, opacity=0.96)


# =============================================================================
# 1. NATIVE 4K HERO BACKGROUND (16:9 + exact 4:3 crop x=[960, 3840])
#    Strict inheritance of approved `concept_03_v6` / `v11_opening` hero hold
# =============================================================================
def render_hero_background_4k() -> None:
    sc = _new_scene("omb_hero_bg_4k")

    msc = 1.00 * K
    mcx, mcy = 1245.0 * K, 540.0 * K
    ox = mcx - 259.0 * msc
    oy = mcy - 256.0 * msc
    p_tr = (ox + 394.0 * msc, oy + 256.0 * msc)

    def edge_y(x: float) -> float:
        return p_tr[1] + (x - p_tr[0]) * SLOPE_DN

    x_bot_hit = p_tr[0] + (H - p_tr[1]) / SLOPE_DN
    lower_poly = [(x_bot_hit, float(H)), (float(W), edge_y(float(W))), (float(W), float(H))]
    paper_poly = [(0.0, 0.0), (float(W), 0.0), (float(W), edge_y(float(W))), (x_bot_hit, float(H)), (0.0, float(H))]

    # Exact 90.00 deg perpendicular structural line from (0, 0) stopping flush at main seam
    b_seam = p_tr[1] - SLOPE_DN * p_tr[0]
    foot_x = b_seam / (M_PERP_POS - SLOPE_DN)
    foot_y = M_PERP_POS * foot_x
    perp_len = math.hypot(foot_x, foot_y)
    ux_p, uy_p = foot_x / perp_len, foot_y / perp_len
    seam_w = 1.5 * K
    p_start = (-4.0 * K * ux_p, -4.0 * K * uy_p)
    p_end = (foot_x - (seam_w * 0.5) * ux_p, foot_y - (seam_w * 0.5) * uy_p)

    # Upper Warm Paper + top-left halftone
    core.color_layer("bg_paper", (0, 0, W, H), PAPER_WARM, z=0.0)
    halftone2.dot_screen_layer(
        "omb_ht_paper", (0, 0, int(680 * K), int(580 * K)),
        pitch=8.0 * K, angle=45.0,
        tone_gradient=((0, 0), (640 * K, 520 * K)),
        law=dict(r0=0.0, gain=1.35, exp=1.75, threshold=0.08),
        color="#B8C0CC", z=0.5, opacity=0.16,
    )

    # Lower Gallery Cool-White Plane (#F1F2F0) + 22px*K architectural micro-dot matrix
    lower_plane = core.color_layer("omb_lower_plane", (0, 0, W, H), PAPER_COOL, z=1.5)
    mask.add_mask(lower_plane, "polygon", points=lower_poly)

    dot_grid = halftone2.dot_screen_layer(
        "omb_lower_dots", (0, 0, W, H),
        pitch=22.0 * K, angle=0.0, radius=1.15 * K,
        color=SEAM_LINE, z=1.60, opacity=0.10,
    )
    mask.add_mask(dot_grid, "polygon", points=lower_poly)
    core.line_layer("omb_echo_hair", (x_bot_hit + 42.0 * K, H), (W, edge_y(W) + 22.0 * K), 1.0 * K, SEAM_LINE, z=1.75, opacity=0.08)

    # Upper-right hollow '2D'
    p2d_x, p2d_y = 1580.0 * K, 212.0 * K
    t2d_f = _add_text("omb_2d_fill", "2D ", BARLOW, int(236 * K), p2d_x, p2d_y, color=SEAM_LINE, tracking_em=-0.03, anchor="ink-center", z=2.05, opacity=0.025)
    t2d_w = _add_text("omb_2d_wire", "2D ", BARLOW, int(236 * K), p2d_x, p2d_y, color="transparent", stroke=(2.5 * K, SEAM_LINE), tracking_em=-0.03, anchor="ink-center", z=2.10, opacity=0.32)
    mask.add_mask(t2d_f, "polygon", points=paper_poly)
    mask.add_mask(t2d_w, "polygon", points=paper_poly)

    # Lower-left split hollow '3D'
    p3d_x, p3d_y = 820.0 * K, 868.0 * K
    t3d_uf = _add_text("omb_3d_uf", "3D ", BARLOW, int(236 * K), p3d_x, p3d_y, color=SEAM_LINE, tracking_em=-0.03, anchor="ink-center", z=2.05, opacity=0.025)
    t3d_uw = _add_text("omb_3d_uw", "3D ", BARLOW, int(236 * K), p3d_x, p3d_y, color="transparent", stroke=(2.5 * K, SEAM_LINE), tracking_em=-0.03, anchor="ink-center", z=2.10, opacity=0.32)
    mask.add_mask(t3d_uf, "polygon", points=paper_poly)
    mask.add_mask(t3d_uw, "polygon", points=paper_poly)

    t3d_lf = _add_text("omb_3d_lf", "3D ", BARLOW, int(236 * K), p3d_x, p3d_y, color=INK, tracking_em=-0.03, anchor="ink-center", z=2.15, opacity=0.04)
    t3d_lw = _add_text("omb_3d_lw", "3D ", BARLOW, int(236 * K), p3d_x, p3d_y, color="transparent", stroke=(2.6 * K, INK), tracking_em=-0.03, anchor="ink-center", z=2.20, opacity=0.68)
    mask.add_mask(t3d_lf, "polygon", points=lower_poly)
    mask.add_mask(t3d_lw, "polygon", points=lower_poly)

    # Structural hairlines
    perp_hair = core.line_layer("omb_perp_hair", p_start, p_end, seam_w, SEAM_LINE, cap="butt", z=2.58, opacity=0.34)
    mask.add_mask(perp_hair, "polygon", points=paper_poly)
    core.line_layer("omb_seam_hair", (x_bot_hit, float(H)), (float(W), edge_y(float(W))), seam_w, SEAM_LINE, z=2.60, opacity=0.34)

    # Official Play-Tetrahedron Mark with dual-plane pill knockout
    m_objs = add_official_logo_mark("omb_hero", mcx, mcy, msc, z_base=3.0, bg_ko=PAPER_WARM)
    mask.add_mask(m_objs["pill_ko"], "polygon", points=paper_poly)
    pcx, pcy, ko_w, ko_h, ko_r = m_objs["pill_center"]
    ko_lo = shape.path_layer(
        "omb_hero_pill_ko_lower",
        _rounded_rect_d(pcx - ko_w * 0.5, pcy - ko_h * 0.5, ko_w, ko_h, ko_r),
        fill=PAPER_COOL, stroke=None, z=3.345,
    )
    mask.add_mask(ko_lo, "polygon", points=lower_poly)

    # Left Wordmark: `Oh My` (Light 300) / `Blender` (ExtraBold 800)
    lx = 605.0 * K
    dy = 65.5 * K
    shape.path_layer("omb_accent_dash", _rounded_rect_d(lx, (326.0 + 65.5) * K, 36.0 * K, 5.0 * K, 2.5 * K), fill=VERMILION, stroke=None, z=4.0)
    _add_text("omb_wm_1", BRAND_LINE_1, INTER, int(88 * K), lx - 3.0 * K, 424.0 * K + dy, color=INK, weight=300, tracking_em=-0.026, anchor="baseline-left", z=4.0)
    _add_text("omb_wm_2", BRAND_LINE_2, INTER, int(88 * K), lx - 3.0 * K, 514.0 * K + dy, color=INK, weight=800, tracking_em=-0.036, anchor="baseline-left", z=4.0)
    core.line_layer("omb_rule", (lx, 552.0 * K + dy), (lx + 112.0 * K, 552.0 * K + dy), 1.5 * K, INK, z=4.0, opacity=0.22)
    _add_text("omb_desc_1", SUBTITLE_L1, INTER, int(19 * K), lx, 594.0 * K + dy, color=MUTED_SUB, weight=400, tracking_em=0.005, anchor="baseline-left", z=4.0)
    _add_text("omb_desc_2", SUBTITLE_L2, INTER, int(19 * K), lx, 623.0 * K + dy, color=MUTED_SUB, weight=400, tracking_em=0.005, anchor="baseline-left", z=4.0)

    # Right `for Agent` (exact right-aligned lockup at x=1795*K)
    ag_rx = 1795.0 * K
    ag_base_y = 554.5 * K
    t_for = _add_text("omb_for", "for ", INTER, int(54 * K), 0.0, ag_base_y, color=INK, weight=300, tracking_em=-0.022, anchor="baseline-left", z=4.0)
    t_ag = _add_text("omb_agent", "Agent ", INTER, int(54 * K), 0.0, ag_base_y, color=INK, weight=800, tracking_em=-0.034, anchor="baseline-left", z=4.0)
    text.refresh_all(sc)
    b_for = text.ink_bounds(t_for)
    b_ag = text.ink_bounds(t_ag)
    w_for = b_for[2] - b_for[0]
    w_ag = b_ag[2] - b_ag[0]
    gap = 15.0 * K
    x_for_target = ag_rx - (w_for + gap + w_ag)
    x_ag_target = x_for_target + w_for + gap
    core.key_offset(t_for, x_for_target - b_for[0], 0.0, 1)
    core.key_offset(t_ag, x_ag_target - b_ag[0], 0.0, 1)
    ag_top = min(b_for[1], b_ag[1])
    shape.path_layer("omb_agent_dash", _rounded_rect_d(ag_rx - 32.0 * K, ag_top - 26.0 * K, 32.0 * K, 4.5 * K, 2.25 * K), fill=VERMILION, stroke=None, z=4.0)

    _render_still(sc, OUT_DIR / "omb_bg_16x9_4k.png", transparent=False)


# =============================================================================
# 2. NATIVE 4K C2 COVER OVERLAYS & SAMPLE COVERS (16:9 + exact left 4:3 crop)
#    Strict inheritance of approved C2 (`ep02_c01_v3b`)
# =============================================================================
def render_c2_cover_4k(
    out_path: Path,
    scene_name: str,
    include_backdrop: bool,
    include_sample_title: bool,
) -> None:
    sc = _new_scene(scene_name)

    if include_backdrop and FEATURE_IMG and FEATURE_IMG.is_file():
        bleed_path = COVERS_V1_DIR / "_feature_bleed.png"
        use_bleed = bleed_path.is_file()
        src_path = bleed_path if use_bleed else FEATURE_IMG
        img_tmp = bpy.data.images.load(str(src_path), check_existing=True)
        iw, ih = int(img_tmp.size[0]), int(img_tmp.size[1])
        sc_ratio = float(H) / ih
        pad_shift = 640.0 * sc_ratio if use_bleed else 0.0
        core.color_layer("bg_fallback", (0, 0, W, H), PAPER_WARM, z=-1.0)
        core.image_layer("feature_artwork", str(src_path), rect=(485.0 * K - pad_shift, 0.0, iw * sc_ratio, float(H)), z=0.0, opacity=1.0, interpolation="Cubic")

    white_poly = [
        (-20.0 * K, -20.0 * K),
        (X_TOP_SPINE + 12.0 * K, -20.0 * K),
        (X_TOP_SPINE, 0.0),
        (VX, VY),
        (X_BOT_RAIL, float(H)),
        (X_BOT_RAIL + 12.0 * K, H + 20.0 * K),
        (-20.0 * K, H + 20.0 * K),
    ]
    card = core.color_layer("c01_card_warm", (-20 * K, -20 * K, 1020 * K, H + 40 * K), PAPER_WARM, z=1.0)
    mask.add_mask(card, "polygon", points=white_poly)

    ht_top = halftone2.dot_screen_layer(
        "c01_ht_top", (0, 0, int(520 * K), int(420 * K)),
        pitch=8.0 * K, angle=45.0,
        tone_gradient=((0, 0), (480 * K, 380 * K)),
        law=dict(r0=0.0, gain=1.25, exp=1.75, threshold=0.08),
        color="#B8C0CC", z=1.15, opacity=0.14,
    )
    mask.add_mask(ht_top, "polygon", points=white_poly)

    # Lower-right cool micro-dot triangle
    x_cool_bot = 395.0 * K
    b_cool = H - SLOPE_DN * x_cool_bot
    b_rail = VY - M_PERP_POS * VX
    ix_cool = (b_cool - b_rail) / (M_PERP_POS - SLOPE_DN)
    iy_cool = M_PERP_POS * ix_cool + b_rail
    cool_poly = [(x_cool_bot, float(H)), (ix_cool, iy_cool), (X_BOT_RAIL, float(H))]
    cool_deck = core.color_layer("c01_cool_deck", (int(375 * K), int(iy_cool) - 40, int(600 * K), H - int(iy_cool) + 80), PAPER_COOL, z=1.30)
    mask.add_mask(cool_deck, "polygon", points=cool_poly)
    dot_grid = halftone2.dot_screen_layer(
        "c01_cool_dots", (int(374 * K), int(iy_cool) - 44, int(594 * K), H - int(iy_cool) + 88),
        pitch=22.0 * K, angle=0.0, radius=1.15 * K, color=SEAM_LINE, z=1.40, opacity=0.11,
    )
    mask.add_mask(dot_grid, "polygon", points=cool_poly)
    core.line_layer("c01_cool_seam", (x_cool_bot, float(H)), (ix_cool, iy_cool), 1.5 * K, SEAM_LINE, z=1.60, opacity=0.28)
    if include_sample_title:
        _add_text("c01_hollow_num", SAMPLE_EP_NUM, BARLOW, int(185 * K), 705.0 * K, 948.0 * K, color="transparent", stroke=(2.2 * K, SEAM_LINE), tracking_em=-0.03, anchor="ink-center", z=1.70, opacity=0.20)

    # Primary L-Cut seam, vermilion arms, 22px collinear stub
    core.line_layer("c01_seam_upper", (X_TOP_SPINE, 0.0), (VX, VY), 1.5 * K, SEAM_LINE, z=2.50, opacity=0.38)
    core.line_layer("c01_seam_lower", (VX, VY), (X_BOT_RAIL, float(H)), 1.5 * K, SEAM_LINE, z=2.50, opacity=0.38)
    u_up = ((X_TOP_SPINE - VX) / math.hypot(X_TOP_SPINE - VX, -VY), -VY / math.hypot(X_TOP_SPINE - VX, -VY))
    u_dn = ((X_BOT_RAIL - VX) / math.hypot(X_BOT_RAIL - VX, H - VY), (H - VY) / math.hypot(X_BOT_RAIL - VX, H - VY))
    core.line_layer("c01_ver_upper", (VX, VY), (VX + 165.0 * K * u_up[0], VY + 165.0 * K * u_up[1]), 3.5 * K, VERMILION, z=2.60, opacity=0.92)
    core.line_layer("c01_ver_lower", (VX, VY), (VX + 125.0 * K * u_dn[0], VY + 125.0 * K * u_dn[1]), 3.5 * K, VERMILION, z=2.60, opacity=0.92)

    len_ext = math.hypot(X_TOP_EXT - VX, -VY)
    u_ul = ((X_TOP_EXT - VX) / len_ext, -VY / len_ext)
    p_stub = (VX + 22.0 * K * u_ul[0], VY + 22.0 * K * u_ul[1])
    core.line_layer("c01_ext_stub", (VX, VY), p_stub, 1.5 * K, SEAM_LINE, z=2.52, opacity=0.38)

    # Approved C2 (`v3b`) Hanging solid vermilion right-triangle + parallel graphite echo outline + dashed axis
    p_dash_bot = axis_pt_at_y(122.0 * K)
    hi_in, hi_out = 26.0 * K, 44.0 * K
    q_in_0, q_in_1, q_in_2 = (X_TOP_EXT, 0.0), axis_pt_at_y(hi_in), (X_TOP_EXT + hi_in * TRI_WH_RATIO, 0.0)
    q_out_0, q_out_1, q_out_2 = (X_TOP_EXT, 0.0), axis_pt_at_y(hi_out), (X_TOP_EXT + hi_out * TRI_WH_RATIO, 0.0)
    shape.path_layer("c01_v3b_echo", _tri_d(q_out_0, q_out_1, q_out_2), fill=None, stroke=SEAM_LINE, stroke_width=1.4 * K, linecap="butt", linejoin="miter", z=2.62, opacity=0.36)
    shape.path_layer("c01_v3b_solid", _tri_d(q_in_0, q_in_1, q_in_2), fill=VERMILION, stroke=None, z=2.70, opacity=0.96)
    add_dashed_segment("c01_v3b_dash_bot", p_dash_bot, axis_pt_at_y(46.0 * K), dash_px=10.0 * K, gap_px=7.0 * K, width=1.5 * K, color=SEAM_LINE, z=2.52, opacity=0.44)

    # Top-left accent & episode tag
    shape.path_layer("c01_rec", _rounded_rect_d(66.0 * K, 62.0 * K, 44.0 * K, 6.0 * K, 3.0 * K), fill=VERMILION, stroke=None, z=4.2)
    if include_sample_title:
        _add_text("c01_ep_tag", SAMPLE_EP_TAG, MONO_SB, int(22 * K), 128.0 * K, 72.0 * K, color=MUTED_SUB, tracking_em=0.08, anchor="baseline-left", z=4.2)

    # Brand lockup: Official `>>>` mark + `Oh My` (Light 300) / `Blender` (ExtraBold 800) + `for Agent`
    add_official_logo_mark("c01_logo", cx=150.0 * K, cy=188.0 * K, scale=0.58 * K, z_base=4.0)
    _add_text("c01_brand_1", BRAND_LINE_1, INTER, int(46 * K), 256.0 * K, 170.0 * K, color=INK, weight=300, tracking_em=-0.026, anchor="baseline-left", z=4.5)
    _add_text("c01_brand_2", BRAND_LINE_2, INTER, int(46 * K), 256.0 * K, 222.0 * K, color=INK, weight=800, tracking_em=-0.036, anchor="baseline-left", z=4.5)

    t_for = _add_text("c01_tag_l", "for ", INTER, int(26 * K), 482.0 * K, 168.0 * K, color=MUTED_SUB, weight=300, tracking_em=-0.025, anchor="baseline-left", z=4.5)
    t_ag = _add_text("c01_tag_r", "Agent ", INTER, int(26 * K), 482.0 * K, 168.0 * K, color=INK, weight=800, tracking_em=-0.030, anchor="baseline-left", z=4.5)
    text.refresh_all(sc)
    b_for, b_ag = text.ink_bounds(t_for), text.ink_bounds(t_ag)
    core.key_offset(t_for, 482.0 * K - b_for[0], 0.0, 1)
    core.key_offset(t_ag, (482.0 * K + (b_for[2] - b_for[0]) + 8.0 * K) - b_ag[0], 0.0, 1)

    if include_sample_title:
        _add_text("c01_title_l1", SAMPLE_TITLE_L1, OPLUS, int(86 * K), 64.0 * K, 462.0 * K, color=INK, weight=700, tracking_em=-0.02, anchor="baseline-left", z=4.6)
        _add_text("c01_title_l2", SAMPLE_TITLE_L2, OPLUS, int(86 * K), 64.0 * K, 574.0 * K, color=INK, weight=700, tracking_em=-0.02, anchor="baseline-left", z=4.6)

    core.line_layer("c01_rule", (66.0 * K, 628.0 * K), (220.0 * K, 628.0 * K), 1.5 * K, SEAM_LINE, z=4.4, opacity=0.26)
    _add_text("c01_sub1", SUBTITLE_L1, INTER, int(21 * K), 66.0 * K, 672.0 * K, color=MUTED_SUB, weight=400, tracking_em=0.0, anchor="baseline-left", z=4.4)
    _add_text("c01_sub2", SUBTITLE_L2, INTER, int(21 * K), 66.0 * K, 704.0 * K, color=MUTED_SUB, weight=400, tracking_em=0.0, anchor="baseline-left", z=4.4)

    shape.path_layer("c01_foot_bar", _rounded_rect_d(66.0 * K, 994.0 * K, 30.0 * K, 4.5 * K, 2.25 * K), fill=VERMILION, stroke=None, z=4.5)
    foot_txt = SAMPLE_FOOTER if include_sample_title else BLANK_FOOTER
    _add_text("c01_foot_txt", foot_txt, MONO_SB, int(18 * K), 110.0 * K, 1002.0 * K, color=MUTED_SUB, tracking_em=0.08, anchor="baseline-left", z=4.5)

    _render_still(sc, out_path, transparent=not include_backdrop)


# =============================================================================
# 3. NATIVE 4K COMPARISON WALL TEMPLATE & LETTERBOX LABELS
# =============================================================================
def render_compare_template_4k() -> None:
    sc = _new_scene("omb_compare_bg_4k")
    core.color_layer("cmp_wall", (0, 0, W, H), PAPER_WARM, z=0.0)

    lb_tri = [(0.0, 1020.0 * K), (407.0 * K, (1020.0 + 407.0 * SLOPE_DN) * K), (407.0 * K, float(H)), (0.0, float(H))]
    lb_cool = core.color_layer("cmp_lb_cool", (0, int(780 * K), int(420 * K), int(320 * K)), PAPER_COOL, z=0.20)
    mask.add_mask(lb_cool, "polygon", points=lb_tri)
    lb_dots = halftone2.dot_screen_layer("cmp_lb_dots", (0, int(792 * K), int(418 * K), int(288 * K)), pitch=22.0 * K, angle=0.0, radius=1.15 * K, color=SEAM_LINE, z=0.30, opacity=0.10)
    mask.add_mask(lb_dots, "polygon", points=lb_tri)
    core.line_layer("cmp_lb_seam", lb_tri[0], lb_tri[1], 1.4 * K, SEAM_LINE, z=0.40, opacity=0.24)

    rt_tri = [(1513.0 * K, 0.0), (float(W), 0.0), (float(W), 120.0 * K), (1513.0 * K, 120.0 * K + (W - 1513.0 * K) * abs(SLOPE_DN))]
    rt_cool = core.color_layer("cmp_rt_cool", (int(1500 * K), 0, int(440 * K), int(360 * K)), PAPER_COOL, z=0.20)
    mask.add_mask(rt_cool, "polygon", points=rt_tri)
    rt_dots = halftone2.dot_screen_layer("cmp_rt_dots", (int(1518 * K), 0, int(402 * K), int(352 * K)), pitch=22.0 * K, angle=0.0, radius=1.15 * K, color=SEAM_LINE, z=0.30, opacity=0.10)
    mask.add_mask(rt_dots, "polygon", points=rt_tri)
    core.line_layer("cmp_rt_seam", rt_tri[3], rt_tri[2], 1.4 * K, SEAM_LINE, z=0.40, opacity=0.24)

    wx, ww = 407.0 * K, 1106.0 * K
    wy_top, wh_each, wy_bot = 22.0 * K, 510.0 * K, 548.0 * K
    core.color_layer("cmp_slot_top", (wx, wy_top, ww, wh_each), "#111214", z=1.0)
    core.color_layer("cmp_slot_bot", (wx, wy_bot, ww, wh_each), "#111214", z=1.0)
    d_top = f"M {wx:.1f} {wy_top:.1f} L {wx+ww:.1f} {wy_top:.1f} L {wx+ww:.1f} {wy_top+wh_each:.1f} L {wx:.1f} {wy_top+wh_each:.1f} Z"
    d_bot = f"M {wx:.1f} {wy_bot:.1f} L {wx+ww:.1f} {wy_bot:.1f} L {wx+ww:.1f} {wy_bot+wh_each:.1f} L {wx:.1f} {wy_bot+wh_each:.1f} Z"
    shape.path_layer("cmp_border_top", d_top, fill=None, stroke=SEAM_LINE, stroke_width=1.6 * K, linejoin="miter", z=3.8, opacity=0.42)
    shape.path_layer("cmp_border_bot", d_bot, fill=None, stroke=SEAM_LINE, stroke_width=1.6 * K, linejoin="miter", z=3.8, opacity=0.42)
    core.line_layer("cmp_seam_mid", (wx, 540.0 * K), (wx + ww, 540.0 * K), 1.0 * K, SEAM_LINE, z=3.8, opacity=0.24)
    add_c2_corner_anchor("cmp_c2", wx, wy_top, h_in=17.0 * K, h_out=29.0 * K, z_base=4.2)

    y_top_c, y_bot_c = 277.0 * K, 803.0 * K
    lx = 52.0 * K
    shape.path_layer("cmp_rec_1", _rounded_rect_d(lx, y_top_c - 64.0 * K, 32.0 * K, 4.5 * K, 2.25 * K), fill=VERMILION, stroke=None, z=4.2)
    _add_text("cmp_k1", "01 // ORIGINAL ", MONO_SB, int(19 * K), lx, y_top_c - 28.0 * K, color=MUTED_SUB, tracking_em=0.06, anchor="baseline-left", z=4.4)
    _add_text("cmp_t1", "原片实拍 ", OPLUS, int(44 * K), lx, y_top_c + 24.0 * K, color=INK, weight=700, tracking_em=-0.015, anchor="baseline-left", z=4.5)
    _add_text("cmp_s1", "SOURCE FOOTAGE ", INTER, int(16 * K), lx, y_top_c + 56.0 * K, color=MUTED_SUB, weight=400, tracking_em=0.06, anchor="baseline-left", z=4.4)
    core.line_layer("cmp_arr1_line", (278.0 * K, y_top_c), (390.0 * K, y_top_c), 2.5 * K, VERMILION, z=4.5, opacity=0.94)
    shape.path_layer("cmp_arr1_tip", f"M {382.0*K:.1f} {y_top_c-6.5*K:.1f} L {392.0*K:.1f} {y_top_c:.1f} L {382.0*K:.1f} {y_top_c+6.5*K:.1f} Z", fill=VERMILION, stroke=None, z=4.6)

    core.line_layer("cmp_mid_rule", (lx, 540.0 * K), (378.0 * K, 540.0 * K), 1.2 * K, SEAM_LINE, z=3.5, opacity=0.18)

    shape.path_layer("cmp_rec_2", _rounded_rect_d(lx, y_bot_c - 72.0 * K, 32.0 * K, 4.5 * K, 2.25 * K), fill=VERMILION, stroke=None, z=4.2)
    _add_text("cmp_k2", "02 // RECREATION ", MONO_SB, int(19 * K), lx, y_bot_c - 36.0 * K, color=VERMILION, tracking_em=0.06, anchor="baseline-left", z=4.4)
    _add_text("cmp_t2a", BRAND_LINE_1, INTER, int(38 * K), lx, y_bot_c + 12.0 * K, color=INK, weight=300, tracking_em=-0.026, anchor="baseline-left", z=4.5)
    _add_text("cmp_t2b", BRAND_LINE_2, INTER, int(38 * K), lx, y_bot_c + 54.0 * K, color=INK, weight=800, tracking_em=-0.036, anchor="baseline-left", z=4.5)
    _add_text("cmp_s2", "2D & 3D 驱动创作 ", OPLUS, int(21 * K), lx, y_bot_c + 92.0 * K, color=SLATE_MID, weight=700, tracking_em=0.02, anchor="baseline-left", z=4.4)
    core.line_layer("cmp_arr2_line", (278.0 * K, y_bot_c), (390.0 * K, y_bot_c), 2.5 * K, VERMILION, z=4.5, opacity=0.94)
    shape.path_layer("cmp_arr2_tip", f"M {382.0*K:.1f} {y_bot_c-6.5*K:.1f} L {392.0*K:.1f} {y_bot_c:.1f} L {382.0*K:.1f} {y_bot_c+6.5*K:.1f} Z", fill=VERMILION, stroke=None, z=4.6)

    rx = 1564.0 * K
    shape.path_layer("cmp_r_rec", _rounded_rect_d(rx, 58.0 * K, 34.0 * K, 5.0 * K, 2.5 * K), fill=VERMILION, stroke=None, z=4.2)
    _add_text("cmp_r_ep", "OMB ", MONO_SB, int(20 * K), rx + 48.0 * K, 67.0 * K, color=MUTED_SUB, tracking_em=0.08, anchor="baseline-left", z=4.2)
    add_official_logo_mark("cmp_r_logo", cx=1636.0 * K, cy=164.0 * K, scale=0.46 * K, z_base=4.0, bg_ko=PAPER_COOL)

    core.line_layer("cmp_r_rule", (rx, 944.0 * K), (1864.0 * K, 944.0 * K), 1.4 * K, SEAM_LINE, z=4.2, opacity=0.26)
    for tx in (rx, rx + 60.0 * K, rx + 120.0 * K, rx + 180.0 * K, rx + 240.0 * K, 1864.0 * K):
        core.line_layer(f"cmp_tick_{int(tx)}", (tx, 938.0 * K), (tx, 944.0 * K), 1.2 * K, SEAM_LINE, z=4.2, opacity=0.28)
    _add_text("cmp_r_name", "OH MY BLENDER ", INTER, int(23 * K), rx, 986.0 * K, color=INK, weight=800, tracking_em=-0.02, anchor="baseline-left", z=4.4)
    _add_text("cmp_r_fps", "60FPS  //  FRAME-SYNC ", MONO_SB, int(16 * K), rx, 1018.0 * K, color=MUTED_SUB, tracking_em=0.06, anchor="baseline-left", z=4.4)
    shape.path_layer("cmp_r_foot", _rounded_rect_d(rx, 1038.0 * K, 28.0 * K, 4.0 * K, 2.0 * K), fill=VERMILION, stroke=None, z=4.4)

    _render_still(sc, OUT_DIR / "omb_compare_bg_16x9_4k.png", transparent=False)


def render_labels_4k() -> None:
    for fname, accent_col, text_str in [
        ("omb_label_01_orig_4k.png", "#94A3B8", "01  //  ORIGINAL PV "),
        ("omb_label_02_omb_4k.png", VERMILION, "02  //  OH MY BLENDER "),
    ]:
        sc = _new_scene(fname.replace(".png", ""))
        shape.path_layer("tick", _rounded_rect_d(52.0 * K, 46.5 * K, 22.0 * K, 3.0 * K, 1.5 * K), fill=accent_col, stroke=None, z=2.0, opacity=0.92)
        _add_text("lbl", text_str, MONO_SB, int(16 * K), 86.0 * K, 54.0 * K, color="#E2E8F0", tracking_em=0.16, anchor="baseline-left", z=2.5, opacity=0.86)
        _render_still(sc, OUT_DIR / fname, transparent=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    only_sample = "--only-sample" in sys.argv
    if not only_sample:
        render_hero_background_4k()
        render_c2_cover_4k(OUT_DIR / "omb_cover_c2_blank_overlay_16x9_4k.png", "omb_c2_blank_ov", include_backdrop=False, include_sample_title=False)
    render_c2_cover_4k(OUT_DIR / "omb_cover_c2_overlay_16x9_4k.png", "omb_c2_titled_ov", include_backdrop=False, include_sample_title=True)
    if FEATURE_IMG and FEATURE_IMG.is_file():
        render_c2_cover_4k(OUT_DIR / "omb_cover_c2_sample_16x9_4k.png", "omb_c2_sample", include_backdrop=True, include_sample_title=True)
    if not only_sample:
        render_compare_template_4k()
        render_labels_4k()
    print("[DONE] All Oh My Blender native 4K Blender brand assets rendered!", flush=True)


if __name__ == "__main__":
    main()
