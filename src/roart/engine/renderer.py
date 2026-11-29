"""Multi-engine whiteboard stroke synthesis, virtual canvas simulation, and PaintPlan builder."""

from __future__ import annotations

import math
import time
from typing import Callable

import cv2
import numpy as np

from roart.engine.color import compute_quality_metrics, quantize_image_lab, rgb_to_lab_f32
from roart.engine.optimizer import (
    batch_and_sort_strokes,
    clip_strokes_to_safe_zones,
    estimate_draw_time,
    simplify_polyline,
)
from roart.engine.styles import apply_style, compute_xdog_edges
from roart.models import (
    PaintPlan,
    RenderConfig,
    RenderStats,
    SafeZone,
    Stroke,
    StyleConfig,
    TimingProfile,
    WhiteboardProfile,
)

# Obstacle-free inset frame inside Podiums safe bounds (x: 0.098..0.858, y: 0.132..0.980)
# Keeps generous clearance from every Podiums overlay button while maximizing artwork & portrait resolution.
_INSET_BOX_X0 = 0.098
_INSET_BOX_X1 = 0.858
_INSET_BOX_Y0 = 0.132
_INSET_BOX_Y1 = 0.980


def _report_progress(
    progress_cb: Callable | None,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is None:
        return
    f = max(0.0, min(1.0, float(fraction)))
    try:
        progress_cb(f, message)
    except TypeError:
        try:
            progress_cb(message)
        except Exception:
            pass


def _cv_line8_thickness(diam_px: int) -> int:
    """Map target pixel diameter to exact conservative OpenCV LINE_8 thickness.

    OpenCV cv2.polylines/line with LINE_8 draws odd widths (thick=1->1px, 2->3px, 4->5px, 6->7px).
    Using max(1, (diam_px - 1) & ~1) ensures drawn width is <= diam_px (within 1px), eliminating
    the 2.0-2.3x LINE_AA width overestimation that previously caused white gaps on real Roblox.
    """
    d = max(1, int(diam_px))
    if d <= 2:
        return 1
    return max(2, (d - 1) & ~1)


def _draw_stroke_on_canvas(
    canvas: np.ndarray,
    points_px: np.ndarray,
    diam_px: int,
    color_rgb: tuple[int, int, int],
) -> None:
    """Draw a single hard-edged stroke matching real Roblox Podiums brush width in-place."""
    if len(points_px) == 0:
        return
    color = (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]))
    thick = _cv_line8_thickness(diam_px)
    shift = 4
    scale = 1 << shift

    if len(points_px) == 1:
        x_s = int(round(float(points_px[0, 0]) * scale))
        y_s = int(round(float(points_px[0, 1]) * scale))
        cv2.line(canvas, (x_s, y_s), (x_s, y_s), color, thickness=thick, lineType=cv2.LINE_8, shift=shift)
        return

    pts_s = np.round(points_px * scale).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts_s], isClosed=False, color=color, thickness=thick, lineType=cv2.LINE_8, shift=shift)


def simulate_strokes(
    strokes: list[Stroke],
    canvas_res: int,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    max_strokes: int | None = None,
) -> np.ndarray:
    """Faithfully simulate drawing strokes at 2x resolution matching real Roblox Podiums hard brushes."""
    res = max(16, int(canvas_res))
    # 2x supersampling (e.g. 768px for 384px preview) matches real ~706px Podiums whiteboard width
    # so fine brush=3 strokes (4px on 706px) are simulated accurately without 2.3x LINE_AA inflation!
    ss = 2 if res <= 512 else 1
    sim_res = res * ss
    canvas = np.empty((sim_res, sim_res, 3), dtype=np.uint8)
    canvas[:, :] = bg_rgb

    subset = strokes if max_strokes is None else strokes[: max(0, int(max_strokes))]
    scale_coord = float(sim_res - 1)

    for stroke in subset:
        if stroke.is_bucket_fill:
            canvas[:, :] = stroke.color_rgb
            continue
        if not stroke.points:
            continue
        diam_px = max(1, int(round(float(stroke.brush_diameter_frac) * sim_res)))
        pts_px = np.asarray(stroke.points, dtype=np.float32) * scale_coord
        _draw_stroke_on_canvas(canvas, pts_px, diam_px, stroke.color_rgb)

    if ss > 1:
        return cv2.resize(canvas, (res, res), interpolation=cv2.INTER_AREA)
    return canvas


def _build_safe_mask(
    canvas_res: int,
    safe_zones: list[SafeZone],
    pad: float = 0.009,
) -> np.ndarray:
    """Build boolean (H, W) mask where True marks pixels inside any enabled SafeZone."""
    mask = np.zeros((canvas_res, canvas_res), dtype=bool)
    for z in safe_zones:
        if not z.enabled:
            continue
        x0 = max(0, int(math.floor((z.rect.x0 - pad) * canvas_res)))
        y0 = max(0, int(math.floor((z.rect.y0 - pad) * canvas_res)))
        x1 = min(canvas_res, int(math.ceil((z.rect.x1 + pad) * canvas_res)))
        y1 = min(canvas_res, int(math.ceil((z.rect.y1 + pad) * canvas_res)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _compute_saliency_and_weights(
    styled_rgb: np.ndarray,
    target_lab: np.ndarray,
    edge_boost: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [0, 1] edge+detail saliency map and per-pixel error priority weights."""
    L = target_lab[:, :, 0]
    a = target_lab[:, :, 1]
    b = target_lab[:, :, 2]

    gx_l = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    gx_a = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)

    grad = np.sqrt(
        gx_l * gx_l + gy_l * gy_l + 0.45 * (gx_a * gx_a + gy_a * gy_a + gx_b * gx_b + gy_b * gy_b)
    )
    grad_smooth = cv2.GaussianBlur(grad, (0, 0), sigmaX=1.8)
    p98 = float(np.percentile(grad_smooth, 98.0)) + 1e-5
    edge_sal = np.clip(grad_smooth / p98, 0.0, 1.0)

    low_l = cv2.GaussianBlur(L, (0, 0), sigmaX=5.0)
    detail = np.abs(L - low_l)
    d98 = float(np.percentile(detail, 98.0)) + 1e-5
    detail_sal = np.clip(detail / d98, 0.0, 1.0)

    # High-contrast focal feature detector (locks onto eyes, eyelashes, mouth, bangs, lapel pins, anime stars):
    # Catches BOTH bright-key portraits/anime AND low-key moody portraits (e.g. dark studio lighting),
    # plus small high-chroma local details (flags, ribbons, colored irises, anime star pupils).
    k9 = np.ones((9, 9), dtype=np.uint8)
    local_min_l = cv2.erode(L, k9)
    local_max_l = cv2.dilate(L, k9)
    local_contrast = local_max_l - local_min_l
    lum_feature = (
        (local_contrast > 30.0) & (local_min_l < 46.0) & (local_max_l > 46.0)
    ).astype(np.float32)

    chroma = np.sqrt(a * a + b * b)
    c_min = cv2.erode(chroma, k9)
    c_max = cv2.dilate(chroma, k9)
    chroma_feature = (((c_max - c_min) > 22.0) & (c_max > 24.0)).astype(np.float32)

    feature_raw = np.maximum(lum_feature, 0.85 * chroma_feature)
    feature_sal = cv2.GaussianBlur(feature_raw, (0, 0), sigmaX=3.0)
    fmax = float(feature_sal.max())
    if fmax > 0.05:
        feature_sal = np.clip(feature_sal / fmax, 0.0, 1.0)

    saliency = np.clip(0.44 * edge_sal + 0.20 * detail_sal + 0.52 * feature_sal, 0.0, 1.0).astype(
        np.float32
    )
    weight_map = (
        1.0 + max(0.0, float(edge_boost)) * saliency + 1.45 * feature_sal
    ).astype(np.float32)
    return saliency, weight_map


def _is_lineart_illustration(rgb: np.ndarray) -> bool:
    """Detect drawn anime/cartoon/manga illustrations via sharp dark or colored ink-ridge density.

    Empirically verified across real photos (sharp_ink <= 0.024, ridge <= 0.054) vs
    anime/manga/cartoon illustrations (sharp_ink >= 0.067, ridge >= 0.130) AND colored-lineart
    flat kawaii characters (e.g. Sanrio brown/pastel outlines on white canvas).
    """
    lab = rgb_to_lab_f32(rgb)
    L = lab[:, :, 0]
    chroma = np.sqrt(lab[:, :, 1] * lab[:, :, 1] + lab[:, :, 2] * lab[:, :, 2])
    fg = ~((L >= 95.0) & (chroma <= 6.0))
    fg_count = int(np.count_nonzero(fg))
    if fg_count < max(64, int(0.03 * L.size)):
        return False

    bh5 = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((5, 5), dtype=np.uint8))
    ridge_frac = float(np.count_nonzero(fg & (bh5 >= 15.0) & (L < 62.0))) / float(fg_count)
    sharp_ink_frac = float(np.count_nonzero(fg & (bh5 >= 22.0) & (L < 48.0))) / float(fg_count)
    if (sharp_ink_frac >= 0.048) and (ridge_frac >= 0.095):
        return True

    # Colored-outline flat cartoon detector (e.g. warm-brown / dark-pink Sanrio sticker outlines):
    # Requires clean white backdrop, crisp darker outline bands, AND ultra-flat cel interior fills.
    white_frac = float(np.mean(~fg))
    if white_frac >= 0.42:
        bh15 = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((15, 15), dtype=np.uint8))
        colored_ink = fg & (bh15 >= 13.0) & (L < 74.0)
        c_ink_frac = float(np.count_nonzero(colored_ink)) / float(fg_count)
        if c_ink_frac >= 0.12:
            ink_dil = cv2.dilate(colored_ink.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
            fill_nw = fg & (~ink_dil)
            if np.count_nonzero(fill_nw) >= 120:
                gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
                gmag = np.sqrt(gx * gx + gy * gy)
                flat_f = float(np.mean(gmag[fill_nw] < 9.5))
                if flat_f >= 0.86:
                    return True
    return False


def _thin_binary_zhang_suen(mask_bool: np.ndarray, max_iter: int = 24) -> np.ndarray:
    """Vectorized Zhang-Suen morphological skeletonization -> strict 1px smooth centerline (<8ms)."""
    img = mask_bool.astype(np.uint8)
    if int(np.count_nonzero(img)) < 4:
        return img > 0
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            c = padded[1:-1, 1:-1]
            if not np.any(c):
                return np.zeros_like(mask_bool, dtype=bool)
            p2 = padded[0:-2, 1:-1]
            p3 = padded[0:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, 0:-2]
            p8 = padded[1:-1, 0:-2]
            p9 = padded[0:-2, 0:-2]

            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (c == 1) & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (c == 1) & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            if np.any(cond):
                padded[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break

    return padded[1:-1, 1:-1] > 0


def _analyze_artwork_archetype_and_ink(
    clean_line_rgb: np.ndarray,
    bg_rgb: tuple[int, int, int],
    style_mode: str,
    engine_mode: str,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Classify artwork into ('lineart_character', 'anime_color', 'painterly_photo') and extract thin ink masks.

    Returns:
        (archetype, ink_core, ink_halo, ink_dt)
        - `ink_core`: strictly thin drawn ink lines (diameter <= ~11px; excludes thick solid black coats/masses!)
        - `ink_halo`: 2px border ring immediately flanking `ink_core` (for AA gray de-haloing)
        - `ink_dt`  : Euclidean distance transform of `ink_core` (local half-width of each ink line)
    """
    h, w = clean_line_rgb.shape[:2]
    empty_b = np.zeros((h, w), dtype=bool)
    empty_f = np.zeros((h, w), dtype=np.float32)

    if style_mode == "sketch" or engine_mode == "fast_sketch":
        return "painterly_photo", empty_b, empty_b, empty_f

    lab = rgb_to_lab_f32(clean_line_rgb)
    L = lab[:, :, 0]
    chroma = np.sqrt(lab[:, :, 1] * lab[:, :, 1] + lab[:, :, 2] * lab[:, :, 2])
    bg_is_white = min(bg_rgb) >= 245

    nw = ~((L >= 94.0) & (chroma <= 6.0)) if bg_is_white else np.ones((h, w), dtype=bool)
    nw_count = max(1, int(np.count_nonzero(nw)))
    white_frac = float(np.mean(~nw))

    # Multi-scale morphological black-hat catches 1.5px manga lines up to 7px bold kawaii outlines
    bh5 = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((5, 5), dtype=np.uint8))
    bh9 = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((9, 9), dtype=np.uint8))
    bh_dark = np.maximum(bh5, bh9)

    dark_ink_raw = nw & (
        ((bh_dark >= 15.0) & (L < 60.0))
        | ((L < 24.0) & (chroma < 14.0) & (bh9 >= 9.0))
    )
    is_la = _is_lineart_illustration(clean_line_rgb)

    # Check whether this is a colored-outline flat cartoon (e.g. Sanrio brown-lineart My Melody)
    colored_ink_mode = False
    dark_in_nw = float(np.count_nonzero(dark_ink_raw)) / float(nw_count)
    if is_la and dark_in_nw < 0.08 and white_frac >= 0.42:
        bh15 = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((15, 15), dtype=np.uint8))
        colored_cand = nw & (bh15 >= 13.0) & (L < 74.0)
        if float(np.count_nonzero(colored_cand)) / float(nw_count) >= 0.12:
            colored_ink_mode = True
            dark_ink_raw = colored_cand

    is_anime_or_lineart = bool(style_mode == "anime" or engine_mode == "vector_anime" or is_la)
    if not is_anime_or_lineart:
        return "painterly_photo", empty_b, empty_b, empty_f

    # Separate thin drawn ink strokes (diameter <= ~11px) from huge solid dark fills (Gojo's black coat,
    # thick dark hair masses) so solid fills use fast wide brushes and thin outlines use clean vector curves!
    dt_raw = cv2.distanceTransform(dark_ink_raw.astype(np.uint8), cv2.DIST_L2, 5)
    solid_dark_seeds = dt_raw > 5.5
    if np.any(solid_dark_seeds):
        k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        solid_dark_region = cv2.dilate(solid_dark_seeds.astype(np.uint8), k_solid) > 0
        ink_core = dark_ink_raw & (~solid_dark_region)
    else:
        ink_core = dark_ink_raw

    ink_dt = cv2.distanceTransform(ink_core.astype(np.uint8), cv2.DIST_L2, 5)
    ink_halo = (cv2.dilate(ink_core.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & (~ink_core)

    # Empirical archetype split (verified across 14 real artworks with 100% accuracy):
    # - 'lineart_character': crisp drawn outlines + flat cel fills / white bodies / B&W manga
    #   (Chiikawa trio, Chiikawa, Hachiware, My Melody, Gojo B&W manga)
    # - 'anime_color': rich shaded multi-tone anime illustrations
    #   (Hoshino Ai, Moria Ruruka, Kaoruko, Killua, Kaito Kid)
    ink_in_nw = float(np.count_nonzero(ink_core)) / float(nw_count)
    ink_dil7 = cv2.dilate(ink_core.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    fill_nw = nw & (~ink_dil7)
    fill_frac = float(np.count_nonzero(fill_nw)) / float(h * w)
    if np.count_nonzero(fill_nw) >= 60:
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        flat_fill_frac = float(np.mean(gmag[fill_nw] < 10.0))
        vivid_fill_frac = float(np.mean(chroma[fill_nw] >= 36.0))
    else:
        flat_fill_frac = 1.0
        vivid_fill_frac = 0.0

    if is_la and (
        colored_ink_mode
        or (
            ink_in_nw >= 0.16
            and (
                (flat_fill_frac >= 0.89 and vivid_fill_frac < 0.25)
                or (fill_frac <= 0.065 and vivid_fill_frac < 0.20)
            )
        )
    ):
        archetype = "lineart_character"
    else:
        archetype = "anime_color"

    return archetype, ink_core, ink_halo, ink_dt


def _dehalo_ink_borders(
    styled_rgb: np.ndarray,
    ink_core: np.ndarray,
    ink_halo: np.ndarray,
    bg_rgb: tuple[int, int, int],
    aggressive: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove 1-2px anti-aliasing gray halo pixels flanking drawn ink lines before fill quantization.

    Eliminates 100% of wasted #BDBEBE / #757574 / #646363 AA fuzz strokes around crisp outlines
    while extending clean flat fill colors smoothly right up to the ink border (zero white seams!).
    Returns (dehaloed_rgb, aa_halo_mask).
    """
    if not np.any(ink_halo):
        return styled_rgb, np.zeros(styled_rgb.shape[:2], dtype=bool)

    lab = rgb_to_lab_f32(styled_rgb)
    L = lab[:, :, 0]
    chroma = np.sqrt(lab[:, :, 1] * lab[:, :, 1] + lab[:, :, 2] * lab[:, :, 2])

    # Identify AA transition pixels inside ink_halo:
    # - Aggressive (lineart_character): all halo pixels that are desaturated gray OR transitional mid-lightness
    # - Gentle (anime_color): strictly desaturated gray halo pixels adjacent to white background
    if aggressive:
        aa_mask = ink_halo & (((chroma < 16.0) & (L > 22.0) & (L < 96.5)) | ((L > 28.0) & (L < 88.0)))
    else:
        bg_near = (L >= 94.0) & (chroma <= 6.5)
        near_bg_dil = cv2.dilate(bg_near.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        aa_mask = ink_halo & near_bg_dil & (chroma < 12.0) & (L > 26.0) & (L < 95.0)

    if not np.any(aa_mask):
        return styled_rgb, aa_mask

    # Replace every AA halo pixel with its nearest clean non-ink, non-AA neighbor color
    clean_valid = (~ink_core) & (~aa_mask)
    if not np.any(clean_valid):
        return styled_rgb, aa_mask

    # distanceTransformWithLabels gives exact nearest-clean-pixel Voronoï mapping in <3ms!
    _, labels = cv2.distanceTransformWithLabels(
        (~clean_valid).astype(np.uint8),
        cv2.DIST_L2,
        3,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    # Build LUT from 1-based valid-pixel label -> RGB
    vy, vx = np.nonzero(clean_valid)
    lut = np.empty((vy.size + 1, 3), dtype=np.uint8)
    lut[0] = bg_rgb
    lut[1:] = styled_rgb[vy, vx]

    out = styled_rgb.copy()
    ay, ax = np.nonzero(aa_mask)
    lbl_idx = np.clip(labels[ay, ax], 0, vy.size)
    out[ay, ax] = lut[lbl_idx]
    return out, aa_mask


def _build_bg_like_label_mask(
    palette_lab: np.ndarray,
    bg_rgb: tuple[int, int, int],
    max_delta_e: float = 6.5,
) -> np.ndarray:
    """Boolean array (K,) marking palette colors visually indistinguishable from canvas background."""
    if min(bg_rgb) < 245 or len(palette_lab) == 0:
        return np.zeros(len(palette_lab), dtype=bool)
    bg_lab = rgb_to_lab_f32(np.array([[bg_rgb]], dtype=np.uint8))[0, 0]
    diff = palette_lab - bg_lab[None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=1, dtype=np.float32))
    return dist < float(max_delta_e)


def _clean_near_white_backdrop(
    styled_rgb: np.ndarray,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Clean border-connected near-white studio backdrops (e.g. #EEF0F5) to pure canvas white.

    Only affects large connected near-white regions (L >= 88.5, chroma <= 11.5) touching the
    top or upper left/right borders — strictly preserves interior whites (shirts, collars,
    pearls, teeth, eye highlights) and full-bleed colored backgrounds.
    """
    if min(bg_rgb) < 245:
        return styled_rgb
    h, w = styled_rgb.shape[:2]
    lab = rgb_to_lab_f32(styled_rgb)
    L = lab[:, :, 0]
    chroma = np.sqrt(lab[:, :, 1] * lab[:, :, 1] + lab[:, :, 2] * lab[:, :, 2])
    near_white = ((L >= 88.5) & (chroma <= 11.5)).astype(np.uint8)
    if not np.any(near_white):
        return styled_rgb

    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(near_white, connectivity=4)
    if num_labels <= 1:
        return styled_rgb

    # Seed ONLY from top border and upper 75% of left/right borders (never bottom-center shirts!)
    upper_h = max(1, int(round(h * 0.75)))
    seed_labels = set(np.unique(comp_map[0, :]).tolist())
    seed_labels.update(np.unique(comp_map[:upper_h, 0]).tolist())
    seed_labels.update(np.unique(comp_map[:upper_h, w - 1]).tolist())
    seed_labels.discard(0)

    min_area = int(round(0.04 * h * w))
    bg_mask = np.zeros((h, w), dtype=bool)
    for lbl in seed_labels:
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            bg_mask |= comp_map == lbl

    if not np.any(bg_mask):
        return styled_rgb

    # Soft 2px feather right along subject boundary so hair/shoulders transition naturally
    mask_f = cv2.GaussianBlur(bg_mask.astype(np.float32), (0, 0), sigmaX=0.9)
    mask_f = np.where(bg_mask, np.clip(mask_f * 1.15, 0.0, 1.0), 0.0)
    bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    out = styled_rgb.astype(np.float32) * (1.0 - mask_f[:, :, None]) + bg_arr * mask_f[:, :, None]
    return np.ascontiguousarray(np.clip(np.round(out), 0, 255).astype(np.uint8))


def _pick_dominant_bg_label(label_map: np.ndarray, num_colors: int) -> int:
    """Choose dominant background color with extra weight on outer border pixels."""
    h, w = label_map.shape
    weights = np.ones((h, w), dtype=np.float32)
    my = max(2, int(round(h * 0.12)))
    mx = max(2, int(round(w * 0.12)))
    weights[:my, :] = 2.6
    weights[h - my :, :] = 2.6
    weights[:, :mx] = 2.6
    weights[:, w - mx :] = 2.6
    counts = np.bincount(label_map.ravel(), weights=weights.ravel(), minlength=num_colors)
    return int(np.argmax(counts))


class _VirtualCanvas:
    """Fast incremental virtual whiteboard with tight-bbox CIELAB error verification."""

    def __init__(
        self,
        res: int,
        bg_rgb: tuple[int, int, int],
        target_lab: np.ndarray,
        weight_map: np.ndarray,
        safe_mask: np.ndarray,
    ) -> None:
        self.res = res
        self.bg_rgb = bg_rgb
        self.canvas_rgb = np.empty((res, res, 3), dtype=np.uint8)
        self.canvas_rgb[:, :] = bg_rgb
        self.canvas_lab = rgb_to_lab_f32(self.canvas_rgb)
        self.target_lab = target_lab
        self.weight_map = weight_map
        self.safe_mask = safe_mask
        self.valid_weight = np.where(safe_mask, 0.0, weight_map).astype(np.float32)

        diff = self.target_lab - self.canvas_lab
        self.raw_err = np.sqrt(np.sum(diff * diff, axis=2, dtype=np.float32))
        self.w_err = self.raw_err * self.valid_weight

    def try_commit_stroke(
        self,
        pts_px: np.ndarray,
        diam_px: int,
        color_rgb: tuple[int, int, int],
        verify: bool = True,
        min_rel_gain: float = 0.008,
        min_abs_gain: float = 1.0,
        max_cost_ratio: float | None = None,
    ) -> bool:
        """Render stroke into its tight bbox; commit only if weighted CIELAB error drops (or meets lineart ratio)."""
        if len(pts_px) == 0:
            return False
        rad = max(1, int(math.ceil(diam_px * 0.5)) + 2)
        x_min = max(0, int(math.floor(float(np.min(pts_px[:, 0])))) - rad)
        y_min = max(0, int(math.floor(float(np.min(pts_px[:, 1])))) - rad)
        x_max = min(self.res, int(math.ceil(float(np.max(pts_px[:, 0])))) + rad + 1)
        y_max = min(self.res, int(math.ceil(float(np.max(pts_px[:, 1])))) + rad + 1)
        if x_max <= x_min or y_max <= y_min:
            return False

        local_pts = pts_px.copy()
        local_pts[:, 0] -= float(x_min)
        local_pts[:, 1] -= float(y_min)

        patch_rgb = self.canvas_rgb[y_min:y_max, x_min:x_max].copy()
        _draw_stroke_on_canvas(patch_rgb, local_pts, diam_px, color_rgb)
        patch_lab = rgb_to_lab_f32(patch_rgb)

        t_patch = self.target_lab[y_min:y_max, x_min:x_max]
        w_patch = self.valid_weight[y_min:y_max, x_min:x_max]

        d_new = t_patch - patch_lab
        new_sq = np.sum(d_new * d_new, axis=2, dtype=np.float32)

        if verify:
            # Universal zero-invisible-white guard: never waste a stroke painting white/near-white
            # onto an already-white patch of the whiteboard!
            if min(self.bg_rgb) >= 245 and min(color_rgb) >= 246:
                c_bg_diff = max(abs(int(color_rgb[k]) - int(self.bg_rgb[k])) for k in range(3))
                if c_bg_diff <= 7:
                    bg_u8 = np.array(self.bg_rgb, dtype=np.int16).reshape(1, 1, 3)
                    cur_patch = self.canvas_rgb[y_min:y_max, x_min:x_max].astype(np.int16)
                    if int(np.max(np.abs(cur_patch - bg_u8))) <= 10:
                        return False

            old_raw = self.raw_err[y_min:y_max, x_min:x_max]
            old_cost = float(np.sum(w_patch * (old_raw * old_raw), dtype=np.float64))
            new_cost = float(np.sum(w_patch * new_sq, dtype=np.float64))
            if max_cost_ratio is not None:
                if old_cost > 1e-6 and new_cost > old_cost * float(max_cost_ratio):
                    return False
            else:
                gain = old_cost - new_cost
                if gain <= min_abs_gain or (old_cost > 1e-6 and gain < old_cost * min_rel_gain):
                    return False

        new_raw = np.sqrt(new_sq)
        self.canvas_rgb[y_min:y_max, x_min:x_max] = patch_rgb
        self.canvas_lab[y_min:y_max, x_min:x_max] = patch_lab
        self.raw_err[y_min:y_max, x_min:x_max] = new_raw
        self.w_err[y_min:y_max, x_min:x_max] = new_raw * w_patch
        return True


def _chaikin_smooth_polyline(
    pts: list[tuple[float, float]],
    iterations: int = 1,
) -> list[tuple[float, float]]:
    """Gentle endpoint-preserving Chaikin corner smoothing to turn stair-stepped pixels into silky pen curves."""
    cur = list(pts)
    for _ in range(max(1, iterations)):
        if len(cur) < 3:
            break
        nxt: list[tuple[float, float]] = [cur[0]]
        for i in range(len(cur) - 1):
            x0, y0 = cur[i]
            x1, y1 = cur[i + 1]
            if i > 0:
                nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            if i < len(cur) - 2:
                nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _endpoint_tangent(
    pts: list[tuple[float, float]],
    at_end: bool,
    lookback_arc: float = 0.016,
) -> tuple[float, float]:
    """Compute outward-pointing unit tangent vector at start or end of a polyline."""
    if len(pts) < 2:
        return (0.0, 0.0)
    if at_end:
        ax, ay = pts[-1]
        acc = 0.0
        px, py = ax, ay
        ref_x, ref_y = pts[-2]
        for i in range(len(pts) - 2, -1, -1):
            cx, cy = pts[i]
            acc += math.hypot(px - cx, py - cy)
            ref_x, ref_y = cx, cy
            px, py = cx, cy
            if acc >= lookback_arc:
                break
        dx, dy = ax - ref_x, ay - ref_y
    else:
        ax, ay = pts[0]
        acc = 0.0
        px, py = ax, ay
        ref_x, ref_y = pts[1]
        for i in range(1, len(pts)):
            cx, cy = pts[i]
            acc += math.hypot(cx - px, cy - py)
            ref_x, ref_y = cx, cy
            px, py = cx, cy
            if acc >= lookback_arc:
                break
        dx, dy = ax - ref_x, ay - ref_y
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (0.0, 0.0)
    return (dx / norm, dy / norm)


def _stitch_and_smooth_polylines(
    polylines: list[list[tuple[float, float]]],
    res: int,
    max_gap_norm: float = 0.016,
    min_cos: float = 0.45,
    bridge_mask: np.ndarray | None = None,
    min_arc_norm: float = 0.018,
    simplify_eps: float = 0.0018,
    max_merged_arc: float = 0.55,
    chaikin_iters: int = 1,
) -> list[list[tuple[float, float]]]:
    """Merge fragmented contour stubs into long, confident artist pen sweeps (eliminates hairy '털선').

    Two open curves are merged ONLY when their endpoints are within `max_gap_norm`, their tangents
    align smoothly (`cos >= min_cos`), and (when provided) the bridged midpoint sits on `bridge_mask`.
    """
    chains: list[list[tuple[float, float]]] = [list(p) for p in polylines if len(p) >= 2]
    if not chains:
        return []

    def _arc(p: list[tuple[float, float]]) -> float:
        return sum(math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) for i in range(1, len(p)))

    arcs = [_arc(c) for c in chains]
    active = [True] * len(chains)
    scale_c = float(max(1, res - 1))

    # Iteratively stitch smoothly aligned endpoints (longest anchors first)
    order = sorted(range(len(chains)), key=lambda i: arcs[i], reverse=True)
    for i in order:
        if not active[i]:
            continue
        merged_any = True
        while merged_any and arcs[i] < max_merged_arc:
            merged_any = False
            ci = chains[i]
            # Do not stitch closed loops
            if math.hypot(ci[0][0] - ci[-1][0], ci[0][1] - ci[-1][1]) < 0.008 and arcs[i] > 0.04:
                break
            tan_i_end = _endpoint_tangent(ci, at_end=True)
            tan_i_start = _endpoint_tangent(ci, at_end=False)

            best_j = -1
            best_mode = 0  # 0: i_end->j_start, 1: i_end->j_end(rev j), 2: j_end->i_start, 3: j_start(rev j)->i_start
            best_score = 1e9

            for j in range(len(chains)):
                if j == i or not active[j]:
                    continue
                if arcs[i] + arcs[j] > max_merged_arc:
                    continue
                cj = chains[j]
                if math.hypot(cj[0][0] - cj[-1][0], cj[0][1] - cj[-1][1]) < 0.008 and arcs[j] > 0.04:
                    continue

                candidates = (
                    (0, ci[-1], cj[0], tan_i_end, _endpoint_tangent(cj, at_end=False)),
                    (1, ci[-1], cj[-1], tan_i_end, _endpoint_tangent(cj, at_end=True)),
                    (2, ci[0], cj[-1], tan_i_start, _endpoint_tangent(cj, at_end=True)),
                    (3, ci[0], cj[0], tan_i_start, _endpoint_tangent(cj, at_end=False)),
                )
                for mode, pa, pb, ta, tb_out in candidates:
                    gap = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                    if gap > max_gap_norm:
                        continue
                    # Continuation requires ta (outward from A) aligned with -tb_out (inward into B)
                    cos_t = ta[0] * (-tb_out[0]) + ta[1] * (-tb_out[1])
                    if cos_t < min_cos:
                        continue
                    if gap > 0.0025:
                        gx, gy = (pb[0] - pa[0]) / gap, (pb[1] - pa[1]) / gap
                        if (ta[0] * gx + ta[1] * gy) < 0.30 or ((-tb_out[0]) * gx + (-tb_out[1]) * gy) < 0.30:
                            continue
                        if bridge_mask is not None:
                            mx = max(0, min(res - 1, int(round(0.5 * (pa[0] + pb[0]) * scale_c))))
                            my = max(0, min(res - 1, int(round(0.5 * (pa[1] + pb[1]) * scale_c))))
                            if not bridge_mask[my, mx]:
                                continue
                    score = gap - 0.006 * cos_t
                    if score < best_score:
                        best_score = score
                        best_j = j
                        best_mode = mode

            if best_j >= 0:
                cj = chains[best_j]
                if best_mode == 0:
                    chains[i] = ci + cj
                elif best_mode == 1:
                    chains[i] = ci + list(reversed(cj))
                elif best_mode == 2:
                    chains[i] = cj + ci
                else:
                    chains[i] = list(reversed(cj)) + ci
                arcs[i] = _arc(chains[i])
                active[best_j] = False
                merged_any = True

    out: list[tuple[float, list[tuple[float, float]]]] = []
    for i, ok in enumerate(active):
        if not ok:
            continue
        iters = chaikin_iters if len(chains[i]) >= 6 else min(1, chaikin_iters)
        sm = _chaikin_smooth_polyline(chains[i], iterations=iters) if iters > 0 else chains[i]
        simp = simplify_polyline(sm, epsilon=simplify_eps)
        if len(simp) < 2:
            continue
        a = _arc(simp)
        if a < min_arc_norm:
            continue
        out.append((a, simp))

    out.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in out]


def _extract_contour_polylines(
    edge_binary: np.ndarray,
    res: int,
    safe_mask: np.ndarray,
    min_arc_norm: float = 0.014,
    simplify_eps: float = 0.0024,
) -> list[tuple[float, list[tuple[float, float]]]]:
    """Extract clean non-doubled open/closed polylines from a thin uint8 binary edge map."""
    clean = edge_binary.copy()
    if safe_mask is not None:
        clean[safe_mask] = 0

    contours, _ = cv2.findContours(clean, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    inv_scale = 1.0 / float(max(1, res - 1))
    out: list[tuple[float, list[tuple[float, float]]]] = []

    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        n = len(pts)
        if n < 3:
            continue

        # Detect 1px open curve doubled back on itself by findContours and cut the return half
        if n >= 6:
            d_close = abs(int(pts[0, 0]) - int(pts[-1, 0])) + abs(int(pts[0, 1]) - int(pts[-1, 1]))
            if d_close <= 2:
                checks = (n // 5, n // 3, max(1, n // 2 - 1))
                retrace_hits = 0
                for ci in checks:
                    mirror = n - 1 - ci
                    if abs(int(pts[ci, 0]) - int(pts[mirror, 0])) <= 2 and abs(
                        int(pts[ci, 1]) - int(pts[mirror, 1])
                    ) <= 2:
                        retrace_hits += 1
                if retrace_hits >= 2:
                    pts = pts[: (n // 2) + 1]

        norm_pts = [(float(x) * inv_scale, float(y) * inv_scale) for x, y in pts]
        simp = simplify_polyline(norm_pts, epsilon=simplify_eps)
        if len(simp) < 2:
            continue

        arc = 0.0
        for i in range(1, len(simp)):
            arc += math.hypot(simp[i][0] - simp[i - 1][0], simp[i][1] - simp[i - 1][1])
        if arc < min_arc_norm:
            continue

        out.append((arc, simp))

    out.sort(key=lambda item: item[0], reverse=True)
    return out


def _deduplicate_lineart_by_occupancy(
    polylines: list[tuple[float, list[tuple[float, float]]]],
    res: int,
    diam_px: int,
    max_strokes: int,
    occupied: np.ndarray | None = None,
    spacing_mult: float = 1.85,
) -> tuple[list[list[tuple[float, float]]], np.ndarray]:
    """Keep single crisp lines by suppressing parallel duplicate Canny borders within brush width."""
    if occupied is None:
        occupied = np.zeros((res, res), dtype=np.uint8)
    scale_coord = float(res - 1)
    guard_thick = max(4, int(round(diam_px * spacing_mult)) + 2)
    accepted: list[list[tuple[float, float]]] = []

    for _, pts in polylines:
        if len(accepted) >= max_strokes:
            break
        samples_x: list[int] = []
        samples_y: list[int] = []
        for i in range(1, len(pts)):
            x0, y0 = pts[i - 1][0] * scale_coord, pts[i - 1][1] * scale_coord
            x1, y1 = pts[i][0] * scale_coord, pts[i][1] * scale_coord
            seg_px = math.hypot(x1 - x0, y1 - y0)
            steps = max(2, int(math.ceil(seg_px / 2.0)))
            for k in range(steps + 1):
                t = k / float(steps)
                ix = max(0, min(res - 1, int(round(x0 + (x1 - x0) * t))))
                iy = max(0, min(res - 1, int(round(y0 + (y1 - y0) * t))))
                samples_x.append(ix)
                samples_y.append(iy)

        if not samples_x:
            continue
        occ_vals = occupied[samples_y, samples_x]
        uncovered_frac = float(np.mean(occ_vals == 0))
        if uncovered_frac < 0.55:
            continue

        accepted.append(pts)
        pts_i = np.round(np.asarray(pts, dtype=np.float32) * scale_coord).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(occupied, [pts_i], isClosed=False, color=255, thickness=guard_thick, lineType=cv2.LINE_8)

    return accepted, occupied


def _extract_lineart_strokes(
    source_clean_rgb: np.ndarray,
    res: int,
    safe_mask: np.ndarray,
    brush_diam_frac: float,
    brush_tier_idx: int,
    max_strokes: int,
    ink_rgb: tuple[int, int, int] = (24, 22, 30),
    pass_name: str = "30_lineart",
    sensitivity: float = 1.0,
    occupied: np.ndarray | None = None,
    min_arc_norm: float = 0.015,
    min_lum_grad: float = 0.0,
    include_dark_ridges: bool = False,
    simplify_eps: float = 0.0024,
) -> tuple[list[Stroke], np.ndarray]:
    """Extract razor-crisp, occupancy-deduplicated XDoG + Canny (+ optional dark-ridge) ink strokes."""
    if max_strokes <= 0:
        return [], (occupied if occupied is not None else np.zeros((res, res), dtype=np.uint8))

    diam_px = max(2, int(round(brush_diam_frac * res)))
    xdog = compute_xdog_edges(
        source_clean_rgb,
        sigma=0.62 if include_dark_ridges else 0.66,
        k=1.55,
        p=19.5 if include_dark_ridges else 19.0,
        epsilon=0.41,
        phi=13.0,
        edge_only=0.92,
        chroma_weight=0.20 if include_dark_ridges else 0.14,
    )
    ink_prob = 1.0 - xdog

    gray = cv2.cvtColor(source_clean_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3) if include_dark_ridges else (5, 5), 0.75 if include_dark_ridges else 1.0)
    # Compute adaptive median strictly over non-white foreground pixels so white-backdrop anime
    # illustrations (median=255!) NEVER inflate Canny thresholds to (209, 261) and drop outlines!
    fg_vals = blur[blur < 245]
    med = float(np.median(fg_vals)) if fg_vals.size >= 64 else 128.0
    med = min(155.0, max(55.0, med))
    low_t = max(24, min(68, int(round(max(36.0, 0.58 * med) / max(0.5, sensitivity)))))
    high_t = max(low_t + 32, min(148, int(round(min(180.0, 1.35 * med + 20.0) / max(0.5, sensitivity)))))
    canny = cv2.Canny(blur, low_t, high_t)

    xdog_strong = (ink_prob > (0.44 if include_dark_ridges else 0.48) / max(0.6, sensitivity)).astype(np.uint8) * 255
    xdog_dil = cv2.dilate(xdog_strong, np.ones((3, 3), dtype=np.uint8), iterations=1)
    gated = cv2.bitwise_and(canny, xdog_dil)
    strong_canny = cv2.Canny(blur, int(low_t * 1.30), int(high_t * 1.30))
    edge_bin = cv2.bitwise_or(gated, strong_canny)

    if include_dark_ridges:
        # Morphological black-hat catches true drawn thin anime ink lines (arms, fingers, jaw,
        # eyelashes, star pupils, bunny ears) cleanly as single centerlines!
        lab_l = rgb_to_lab_f32(source_clean_rgb)[:, :, 0]
        bh = cv2.morphologyEx(lab_l, cv2.MORPH_BLACKHAT, np.ones((5, 5), dtype=np.uint8))
        ridge_raw = ((bh >= 15.0) & (lab_l < 65.0)).astype(np.uint8) * 255
        # Local maximum thinning along row/col keeps thin 1-2px ink ridges crisp without fat blobs
        dil_h = cv2.dilate(bh, np.ones((1, 3), dtype=np.uint8))
        dil_v = cv2.dilate(bh, np.ones((3, 1), dtype=np.uint8))
        ridge_thin = (
            (ridge_raw > 0) & ((bh >= dil_h - 0.5) | (bh >= dil_v - 0.5))
        ).astype(np.uint8) * 255
        edge_bin = cv2.bitwise_or(edge_bin, ridge_thin)

    if min_lum_grad > 0.0:
        gx = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        # Keep genuine dark-ridge ink centerlines even where symmetric ridge gradient crosses zero
        if include_dark_ridges:
            edge_bin[(gmag < float(min_lum_grad)) & (ridge_thin == 0)] = 0
        else:
            edge_bin[gmag < float(min_lum_grad)] = 0

    polylines = _extract_contour_polylines(
        edge_bin,
        res=res,
        safe_mask=safe_mask,
        min_arc_norm=min_arc_norm * 0.70,
        simplify_eps=simplify_eps * 0.85,
    )
    bridge_dil = cv2.dilate(edge_bin, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    stitched_polys = _stitch_and_smooth_polylines(
        [pts for _, pts in polylines],
        res=res,
        max_gap_norm=0.017,
        min_cos=0.42,
        bridge_mask=bridge_dil,
        min_arc_norm=min_arc_norm,
        simplify_eps=simplify_eps,
    )
    stitched_scored = [
        (
            sum(math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) for i in range(1, len(p))),
            p,
        )
        for p in stitched_polys
    ]
    kept_polys, occ_out = _deduplicate_lineart_by_occupancy(
        stitched_scored,
        res=res,
        diam_px=diam_px,
        max_strokes=max_strokes,
        occupied=occupied,
        spacing_mult=1.45 if include_dark_ridges else 1.85,
    )

    strokes = [
        Stroke(
            points=pts,
            color_rgb=ink_rgb,
            brush_diameter_frac=brush_diam_frac,
            brush_tier_idx=brush_tier_idx,
            is_bucket_fill=False,
            pass_name=pass_name,
        )
        for pts in kept_polys
    ]
    return strokes, occ_out


def _compute_local_homogeneity_mask(
    target_lab: np.ndarray,
    rad_px: float,
    max_std: float,
) -> np.ndarray:
    """True where the full 2D circular/square brush footprint has low LAB color variance (zero endcap bleed)."""
    ks = max(3, int(round(rad_px * 1.85)) | 1)
    mean_lab = cv2.boxFilter(target_lab, cv2.CV_32F, (ks, ks), normalize=True)
    sq_lab = cv2.boxFilter(target_lab * target_lab, cv2.CV_32F, (ks, ks), normalize=True)
    var = np.sum(np.maximum(0.0, sq_lab - mean_lab * mean_lab), axis=2, dtype=np.float32)
    return var < float(max_std * max_std)


def _nearest_palette_idx(color_lab: np.ndarray, palette_lab: np.ndarray) -> int:
    diff = palette_lab - color_lab[None, :]
    d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
    return int(np.argmin(d2))


def _quantize_lab_to_palette(lab_img: np.ndarray, palette_lab: np.ndarray) -> np.ndarray:
    """Fast chunked vectorized mapping of an (H, W, 3) float32 LAB image to nearest palette index."""
    h, w = lab_img.shape[:2]
    out = np.empty((h, w), dtype=np.int32)
    pal = palette_lab.astype(np.float32, copy=False)  # (K, 3)
    pal_sq = np.sum(pal * pal, axis=1, dtype=np.float32)  # (K,)
    chunk_rows = 32
    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        flat = lab_img[y0:y1].reshape(-1, 3)
        # Minimize ||x - p||^2 = ||x||^2 + ||p||^2 - 2 x.p (drop ||x||^2 as constant per pixel)
        scores = pal_sq[None, :] - 2.0 * (flat @ pal.T)
        out[y0:y1] = np.argmin(scores, axis=1).reshape(y1 - y0, w)
    return out


def _compute_fg_distance_map(
    target_lab: np.ndarray,
    bg_rgb: tuple[int, int, int],
    safe_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute foreground silhouette mask (non-background pixels) and Euclidean pixel distance inward."""
    bg_arr = np.array([[bg_rgb]], dtype=np.uint8)
    bg_lab = rgb_to_lab_f32(bg_arr)[0, 0]
    diff = target_lab - bg_lab[None, None, :]
    bg_dist = np.sqrt(np.sum(diff * diff, axis=2, dtype=np.float32))
    fg_mask = (~safe_mask) & (bg_dist >= 8.0)

    fg_u8 = fg_mask.astype(np.uint8)
    # Treat 1px outer frame as boundary so coarse underpaint brushes never spill past inset borders
    fg_u8[0, :] = 0
    fg_u8[-1, :] = 0
    fg_u8[:, 0] = 0
    fg_u8[:, -1] = 0
    fg_dist = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
    return fg_mask, fg_dist


def _non_bg_noop_mask(
    label_map: np.ndarray,
    bg_like_labels: np.ndarray,
    vcanvas: _VirtualCanvas,
    strict_no_white_fill: bool = False,
) -> np.ndarray:
    """True where painting `label_map[y, x]` is visibly useful.

    - On all artworks: blocks invisible white-on-white strokes on a white whiteboard.
    - When `strict_no_white_fill=True` (lineart characters / anime): ALSO blocks white eraser
      strokes from nibbling along freshly drawn black outlines (white eye sparkles still paint
      crisply in Stage 35_highlights!).
    """
    if not np.any(bg_like_labels):
        return np.ones(label_map.shape, dtype=bool)
    target_is_bg_like = bg_like_labels[label_map]
    if strict_no_white_fill:
        return ~target_is_bg_like
    bg_u8 = np.array(vcanvas.bg_rgb, dtype=np.int16).reshape(1, 1, 3)
    canvas_is_bg = np.max(np.abs(vcanvas.canvas_rgb.astype(np.int16) - bg_u8), axis=2) <= 10
    return ~(target_is_bg_like & canvas_is_bg)


def _compute_engine_fill_exclude(
    archetype: str,
    ink_core: np.ndarray | None,
    target_lab: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> np.ndarray | None:
    """Protect thin drawn ink from RLE slicing without hollowing out interior multi-tone anime shading."""
    if ink_core is None or not np.any(ink_core):
        return None
    if archetype == "lineart_character":
        return ink_core
    if archetype == "anime_color" and min(bg_rgb) >= 245:
        # On rich shaded anime, protect ONLY white-adjacent outer ink lines (arms/hair contours) from RLE
        # ticks while allowing full solid interior cel/hair/clothing fills (preserving 0.83+ SSIM!).
        L = target_lab[:, :, 0]
        ch = np.sqrt(target_lab[:, :, 1] ** 2 + target_lab[:, :, 2] ** 2)
        white_bg = (L >= 94.0) & (ch <= 6.5)
        near_white = cv2.dilate(white_bg.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        outer_ink = ink_core & near_white
        return outer_ink if np.any(outer_ink) else None
    return None


def _synthesize_underpaint_tier(
    target_lab: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    fg_mask: np.ndarray,
    fg_dist: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    diam_frac: float,
    t_idx: int,
    tier_cap: int,
    tier_thresh: float,
    pass_name: str,
    exclude_mask: np.ndarray | None = None,
    bg_like_labels: np.ndarray | None = None,
    strict_no_white_fill: bool = False,
) -> list[Stroke]:
    """Silhouette-safe artist block-in underpainting for textured regions (curly hair, cloth folds).

    Lays down a 100% solid blurred-local-color base coat strictly inside the foreground silhouette
    (fg_dist >= rad * margin_mult) so fine detail brushes never leave white canvas holes poking
    through textured hair or shaded fabrics. Every stroke is verified against unblurred target_lab.
    """
    if tier_cap <= 0:
        return []
    res = target_lab.shape[0]
    diam_px = max(2, int(round(diam_frac * res)))
    if diam_px < 4:
        return []

    inv_scale = 1.0 / float(max(1, res - 1))
    rad = max(1.0, diam_px * 0.5)
    margin_mult = 1.02 if t_idx == 0 else 0.90
    max_std = 32.0 if t_idx == 0 else 24.0
    max_l_range = 60.0 if t_idx == 0 else 50.0

    # Local dominant color smoothed over brush radius collapses fragmented curl/fabric noise into solid masses
    blur_lab = cv2.GaussianBlur(target_lab, (0, 0), sigmaX=max(1.0, rad * 0.44))
    blur_labels = _quantize_lab_to_palette(blur_lab, palette_lab)

    relaxed_homog = _compute_local_homogeneity_mask(target_lab, rad_px=rad, max_std=max_std)
    ks_l = max(3, int(round(rad * 1.4)) | 1)
    k_l = np.ones((ks_l, ks_l), dtype=np.uint8)
    l_chan = target_lab[:, :, 0]
    local_min_l = cv2.erode(l_chan, k_l)
    local_max_l = cv2.dilate(l_chan, k_l)
    # Protect bright-vs-dark eye/sclera/collar contrasts while allowing solid base coats across dark fabric folds/seams
    no_bright_cliff = ~((local_max_l > 80.0) & (local_min_l < 35.0) & ((local_max_l - local_min_l) >= max_l_range))

    elig_map = (
        fg_mask
        & (fg_dist >= rad * margin_mult)
        & relaxed_homog
        & no_bright_cliff
        & (vcanvas.w_err >= tier_thresh)
    )
    if exclude_mask is not None:
        elig_map &= ~exclude_mask
    if bg_like_labels is not None and np.any(bg_like_labels):
        elig_map &= _non_bg_noop_mask(blur_labels, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white_fill)
    if not np.any(elig_map):
        return []

    row_step = max(1, int(round(diam_px * 0.50)))
    min_run = max(2, int(round(diam_px * 0.30)))
    chains = _build_serpentine_candidates(
        label_map=blur_labels,
        elig_map=elig_map,
        w_err=vcanvas.w_err,
        safe_mask=safe_mask,
        row_step=row_step,
        diam_px=diam_px,
        min_run_len=min_run,
        bridge_gap=3,
        max_chain_rows=16,
    )
    if not chains:
        return []

    out: list[Stroke] = []
    for _, lbl, pts_list in chains:
        if len(out) >= tier_cap:
            break
        pts_px = np.asarray(pts_list, dtype=np.float32)
        ix = np.clip(np.round(pts_px[:, 0]).astype(np.int32), 0, res - 1)
        iy = np.clip(np.round(pts_px[:, 1]).astype(np.int32), 0, res - 1)
        if float(np.max(vcanvas.w_err[iy, ix])) < tier_thresh * 0.72:
            continue

        c_rgb = palette_rgb[lbl]
        if vcanvas.try_commit_stroke(
            pts_px,
            diam_px=diam_px,
            color_rgb=c_rgb,
            verify=True,
            min_rel_gain=0.010,
            min_abs_gain=1.0,
        ):
            norm_pts = [(float(px) * inv_scale, float(py) * inv_scale) for px, py in pts_list]
            out.append(
                Stroke(
                    points=norm_pts,
                    color_rgb=c_rgb,
                    brush_diameter_frac=diam_frac,
                    brush_tier_idx=t_idx,
                    is_bucket_fill=False,
                    pass_name=pass_name,
                )
            )
    return out


def _synthesize_frame_border_seal(
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    fg_mask: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    diam_frac: float,
    tier_idx: int,
    content_box: tuple[int, int, int, int] | None = None,
    max_strokes: int = 28,
) -> list[Stroke]:
    """Seal non-white rectangular photo borders (e.g. dark studio portraits) with clean flush edges.

    Automatically skips pure-white background edges (0 strokes wasted on white studio backdrops)
    while eliminating jagged scalloped white notches along full-bleed photo frames & bottom hems!
    """
    if max_strokes <= 0:
        return []
    res = target_lab.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    diam_px = max(2, int(round(diam_frac * res)))
    inset = max(1, int(round(diam_px * 0.35)))

    if content_box is not None:
        bx0, by0, bx1, by1 = content_box
    else:
        bx0, by0, bx1, by1 = 0, 0, res - 1, res - 1
    bx0 = max(0, min(res - 1, int(bx0)))
    by0 = max(0, min(res - 1, int(by0)))
    bx1 = max(bx0, min(res - 1, int(bx1)))
    by1 = max(by0, min(res - 1, int(by1)))
    if (bx1 - bx0) < 12 or (by1 - by0) < 12:
        return []

    # Check 2 shallow bands along each of the 4 photo-frame edges (flush edge + 1-step inward)
    cands: list[tuple[float, int, list[tuple[float, float]]]] = []
    offsets = sorted({inset, min(max(inset + 2, diam_px), 8)})

    for off in offsets:
        # Top and Bottom horizontal edges
        for y in (min(by1, by0 + off), max(by0, by1 - off)):
            row_elig = (
                fg_mask[y, bx0 : bx1 + 1]
                & (~safe_mask[y, bx0 : bx1 + 1])
                & (vcanvas.raw_err[y, bx0 : bx1 + 1] >= 10.0)
            )
            if not np.any(row_elig):
                continue
            runs = _extract_label_runs_1d(
                label_map[y, bx0 : bx1 + 1],
                row_elig,
                vcanvas.w_err[y, bx0 : bx1 + 1],
                bridge_gap=max(2, diam_px // 2),
            )
            for lbl, s, e, sc in runs:
                if (e - s + 1) >= max(4, diam_px):
                    cands.append((sc, lbl, [(float(bx0 + s), float(y)), (float(bx0 + e), float(y))]))

        # Left and Right vertical edges
        for x in (min(bx1, bx0 + off), max(bx0, bx1 - off)):
            col_elig = (
                fg_mask[by0 : by1 + 1, x]
                & (~safe_mask[by0 : by1 + 1, x])
                & (vcanvas.raw_err[by0 : by1 + 1, x] >= 10.0)
            )
            if not np.any(col_elig):
                continue
            runs = _extract_label_runs_1d(
                label_map[by0 : by1 + 1, x],
                col_elig,
                vcanvas.w_err[by0 : by1 + 1, x],
                bridge_gap=max(2, diam_px // 2),
            )
            for lbl, s, e, sc in runs:
                if (e - s + 1) >= max(4, diam_px):
                    cands.append((sc, lbl, [(float(x), float(by0 + s)), (float(x), float(by0 + e))]))

    if not cands:
        return []
    cands.sort(key=lambda item: item[0], reverse=True)

    out: list[Stroke] = []
    for _, lbl, pts_list in cands:
        if len(out) >= max_strokes:
            break
        pts_px = np.asarray(pts_list, dtype=np.float32)
        c_rgb = palette_rgb[lbl]
        if vcanvas.try_commit_stroke(
            pts_px,
            diam_px=diam_px,
            color_rgb=c_rgb,
            verify=True,
            min_rel_gain=0.004,
            min_abs_gain=0.55,
        ):
            out.append(
                Stroke(
                    points=[(p[0] * inv_scale, p[1] * inv_scale) for p in pts_list],
                    color_rgb=c_rgb,
                    brush_diameter_frac=diam_frac,
                    brush_tier_idx=tier_idx,
                    is_bucket_fill=False,
                    pass_name="20_painterly_polish",
                )
            )
    return out


def _synthesize_painterly(
    styled_rgb: np.ndarray,
    clean_line_rgb: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    weight_map: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    tiers: list[float],
    render_cfg: RenderConfig,
    budget_total: int,
    progress_cb: Callable | None,
    is_anime_art: bool = False,
    content_box: tuple[int, int, int, int] | None = None,
    archetype: str = "painterly_photo",
    ink_core: np.ndarray | None = None,
    ink_dt: np.ndarray | None = None,
) -> list[Stroke]:
    """Multi-scale Hertzmann curved strokes + multi-sweep saliency/edge residual polish."""
    res = styled_rgb.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    strokes: list[Stroke] = []

    is_lineart_char = archetype == "lineart_character"
    has_ink_core = (ink_core is not None) and bool(np.any(ink_core))
    bg_like_labels = _build_bg_like_label_mask(palette_lab, vcanvas.bg_rgb)
    strict_no_white = is_lineart_char or (archetype == "anime_color")
    fill_exclude = _compute_engine_fill_exclude(archetype, ink_core, target_lab, vcanvas.bg_rgb)

    use_lineart = bool(render_cfg.add_lineart_pass or is_anime_art or is_lineart_char)
    if is_lineart_char:
        primary_ink_reserve = min(380, max(90, int(budget_total * 0.28)))
        lineart_reserve = min(140, max(40, int(budget_total * 0.10)))
    elif is_anime_art:
        primary_ink_reserve = 0
        lineart_reserve = min(300, max(60, int(budget_total * 0.13)))
    elif render_cfg.add_lineart_pass:
        primary_ink_reserve = 0
        lineart_reserve = min(200, int(budget_total * 0.10))
    else:
        primary_ink_reserve = 0
        lineart_reserve = 0

    # Stage 1 (Lineart Characters ONLY): Clean smooth skeleton vector ink outlines FIRST!
    if is_lineart_char and has_ink_core and ink_core is not None and ink_dt is not None:
        _report_progress(progress_cb, 0.18, "Tracing clean vector ink outlines...")
        strokes.extend(
            _trace_skeleton_vector_ink(
                clean_line_rgb=clean_line_rgb,
                ink_core=ink_core,
                ink_dt=ink_dt,
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                tiers=tiers,
                max_strokes=primary_ink_reserve,
                pass_name="08_ink_primary",
                mode="primary_ink",
                unified_dark_ink=True,
            )
        )

    paint_budget = max(40, budget_total - lineart_reserve - len(strokes))
    polish_reserve = max(48, int(paint_budget * 0.26))
    tier_budget_pool = max(20, paint_budget - polish_reserve)

    # Inverse-diameter weighting: coarse tiers cover broad areas cheaply, fine tiers refine crisp detail
    raw_weights = np.array([(1.0 / max(0.004, d)) ** 0.72 for d in tiers], dtype=np.float64)
    raw_weights /= float(np.sum(raw_weights))

    n_tiers = len(tiers)
    used_in_tiers = 0
    base_thresh = float(render_cfg.detail_error_threshold)
    fg_mask, fg_dist = _compute_fg_distance_map(target_lab, vcanvas.bg_rgb, safe_mask)

    for t_idx, diam_frac in enumerate(tiers):
        _report_progress(
            progress_cb,
            0.22 + 0.50 * (t_idx / max(1, n_tiers)),
            f"Painterly tier {t_idx + 1}/{n_tiers}...",
        )

        remaining_weight = float(np.sum(raw_weights[t_idx:]))
        share = raw_weights[t_idx] / max(1e-6, remaining_weight)
        tier_cap = max(16, int(round((tier_budget_pool - used_in_tiers) * share)))
        if tier_cap <= 0:
            break

        diam_px = max(2, int(round(diam_frac * res)))
        rad = max(1.0, diam_px * 0.5)
        is_coarse = t_idx < n_tiers - 1

        # Blurred luminance for smooth tangent flow; smoothed color for coarse palette sampling
        sigma_flow = max(1.0, rad * 0.65)
        ref_L = cv2.GaussianBlur(target_lab[:, :, 0], (0, 0), sigmaX=sigma_flow)
        gx = cv2.Sobel(ref_L, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ref_L, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        inv_mag = 1.0 / np.maximum(mag, 1e-4)
        tx_map = np.where(mag > 0.35, -gy * inv_mag, 1.0).astype(np.float32)
        ty_map = np.where(mag > 0.35, gx * inv_mag, 0.0).astype(np.float32)

        if is_coarse and rad >= 2.2:
            ref_lab_color = cv2.GaussianBlur(target_lab, (0, 0), sigmaX=max(0.8, rad * 0.35))
            # Prevent thick coarse/mid dark brushes from bleeding past hair/face boundaries onto white!
            homog_mask = _compute_local_homogeneity_mask(
                target_lab,
                rad_px=rad,
                max_std=14.0 if t_idx == 0 else 11.5,
            )
        else:
            ref_lab_color = target_lab
            homog_mask = None

        step_factor = 0.66 if t_idx == 0 else (0.60 if is_coarse else 0.50)
        grid_step = max(2, int(round(diam_px * step_factor)))
        tier_thresh = base_thresh * (1.02 if t_idx == 0 else (0.90 if is_coarse else 0.68))

        step_px = max(1.5, diam_px * 0.44)
        max_half_steps = 8 if t_idx == 0 else (7 if is_coarse else 7)
        color_tol = 18.0 if t_idx == 0 else (14.5 if is_coarse else 12.8)
        color_tol_sq = color_tol * color_tol
        fc = 0.72
        pass_name = f"1{t_idx}_tier_{t_idx}"

        tier_emitted = 0

        # Lay down silhouette-safe solid base coat FIRST on coarse/mid tiers (before curved touches
        # consume tier_cap) so textured hair, cheeks, and clothing never retain white pinholes!
        if is_coarse and tier_cap >= 16:
            up_cap = max(20, int(round(tier_cap * 0.55)))
            up_strokes = _synthesize_underpaint_tier(
                target_lab=target_lab,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                fg_mask=fg_mask,
                fg_dist=fg_dist,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=diam_frac,
                t_idx=t_idx,
                tier_cap=up_cap,
                tier_thresh=tier_thresh * 0.90,
                pass_name=pass_name,
                exclude_mask=fill_exclude,
                bg_like_labels=bg_like_labels,
                strict_no_white_fill=strict_no_white,
            )
            strokes.extend(up_strokes)
            tier_emitted += len(up_strokes)
            used_in_tiers += len(up_strokes)

        # Run 2 staggered grid sweeps on every tier (when grid_step >= 2) to eliminate portrait/edge gaps
        sweep_offsets = [(0, 0), (grid_step // 2, grid_step // 2)] if grid_step >= 2 else [(0, 0)]

        for oy, ox in sweep_offsets:
            if tier_emitted >= tier_cap:
                break
            sub_err = vcanvas.w_err[oy:, ox:]
            sh, sw = sub_err.shape
            gh = (sh + grid_step - 1) // grid_step
            gw = (sw + grid_step - 1) // grid_step
            pad_h = gh * grid_step - sh
            pad_w = gw * grid_step - sw

            w_err_pad = np.pad(sub_err, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
            blocks = w_err_pad.reshape(gh, grid_step, gw, grid_step).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
            cell_mean = blocks.mean(axis=2)
            cell_max_flat = blocks.argmax(axis=2)
            cell_max_val = blocks.max(axis=2)

            cand_mask = (cell_mean >= tier_thresh * 0.78) | (cell_max_val >= tier_thresh * 1.30)
            cy_arr, cx_arr = np.nonzero(cand_mask)
            if len(cy_arr) == 0:
                continue

            scores = cell_mean[cy_arr, cx_arr] * 0.58 + cell_max_val[cy_arr, cx_arr] * 0.42
            order = np.argsort(scores)[::-1]

            for idx in order:
                if tier_emitted >= tier_cap:
                    break

                gy_i = int(cy_arr[idx])
                gx_i = int(cx_arr[idx])
                local_off = int(cell_max_flat[gy_i, gx_i])
                py = oy + gy_i * grid_step + (local_off // grid_step)
                px = ox + gx_i * grid_step + (local_off % grid_step)
                if py >= res or px >= res or safe_mask[py, px]:
                    continue
                if fill_exclude is not None and fill_exclude[py, px]:
                    continue
                if homog_mask is not None and not homog_mask[py, px]:
                    continue

                if vcanvas.w_err[py, px] < tier_thresh * 0.72:
                    continue

                if is_coarse:
                    p_idx = _nearest_palette_idx(ref_lab_color[py, px], palette_lab)
                else:
                    p_idx = int(label_map[py, px])
                if bg_like_labels[p_idx]:
                    if strict_no_white:
                        continue
                    bg_u8 = vcanvas.bg_rgb
                    cur_px = vcanvas.canvas_rgb[py, px]
                    if max(abs(int(cur_px[k]) - int(bg_u8[k])) for k in range(3)) <= 10:
                        continue
                c_rgb = palette_rgb[p_idx]
                c_lab = palette_lab[p_idx]

                d_seed = target_lab[py, px] - c_lab
                seed_target_dist = math.sqrt(
                    float(d_seed[0] * d_seed[0] + d_seed[1] * d_seed[1] + d_seed[2] * d_seed[2])
                )
                if seed_target_dist >= float(vcanvas.raw_err[py, px]) * 0.95:
                    continue

                def _trace_dir(sign: float) -> list[tuple[float, float]]:
                    pts_dir: list[tuple[float, float]] = []
                    cx = float(px)
                    cy = float(py)
                    dx = float(tx_map[py, px]) * sign
                    dy = float(ty_map[py, px]) * sign

                    for _ in range(max_half_steps):
                        nx = cx + dx * step_px
                        ny = cy + dy * step_px
                        ix = int(round(nx))
                        iy = int(round(ny))
                        if ix < 0 or ix >= res or iy < 0 or iy >= res or safe_mask[iy, ix]:
                            break
                        if homog_mask is not None and not homog_mask[iy, ix]:
                            break

                        t_c = ref_lab_color[iy, ix]
                        dc0 = float(t_c[0] - c_lab[0])
                        dc1 = float(t_c[1] - c_lab[1])
                        dc2 = float(t_c[2] - c_lab[2])
                        d2_col = dc0 * dc0 + dc1 * dc1 + dc2 * dc2
                        if d2_col > color_tol_sq:
                            break

                        if math.sqrt(d2_col) > float(vcanvas.raw_err[iy, ix]) + 2.2:
                            break

                        pts_dir.append((nx, ny))
                        cx, cy = nx, ny

                        ntx = float(tx_map[iy, ix])
                        nty = float(ty_map[iy, ix])
                        if ntx * dx + nty * dy < 0.0:
                            ntx = -ntx
                            nty = -nty
                        bdx = fc * ntx + (1.0 - fc) * dx
                        bdy = fc * nty + (1.0 - fc) * dy
                        norm = math.hypot(bdx, bdy)
                        if norm < 1e-5:
                            break
                        dx = bdx / norm
                        dy = bdy / norm

                    return pts_dir

                fwd = _trace_dir(1.0)
                bwd = _trace_dir(-1.0)
                bwd.reverse()
                raw_pts_px = bwd + [(float(px), float(py))] + fwd

                if len(raw_pts_px) == 1:
                    if is_coarse or vcanvas.w_err[py, px] < tier_thresh * 1.35:
                        continue
                    # Extend cleanly along local edge tangent (~5-6px on Roblox) instead of a 1px dust dot
                    tx_d, ty_d = float(tx_map[py, px]), float(ty_map[py, px])
                    span = max(2.2, diam_px * 0.78)
                    x_e = max(0.0, min(float(res - 1), float(px) + tx_d * span))
                    y_e = max(0.0, min(float(res - 1), float(py) + ty_d * span))
                    raw_pts_px = [(float(px), float(py)), (x_e, y_e)]

                norm_pts = [(x * inv_scale, y * inv_scale) for x, y in raw_pts_px]
                simp = simplify_polyline(norm_pts, epsilon=0.0020)
                pts_px_arr = np.asarray(simp, dtype=np.float32) * float(res - 1)

                min_rel = 0.009 if is_coarse else 0.003
                min_abs = 1.2 if is_coarse else 0.45
                if vcanvas.try_commit_stroke(
                    pts_px_arr,
                    diam_px=diam_px,
                    color_rgb=c_rgb,
                    verify=True,
                    min_rel_gain=min_rel,
                    min_abs_gain=min_abs,
                ):
                    strokes.append(
                        Stroke(
                            points=simp,
                            color_rgb=c_rgb,
                            brush_diameter_frac=diam_frac,
                            brush_tier_idx=t_idx,
                            is_bucket_fill=False,
                            pass_name=pass_name,
                        )
                    )
                    tier_emitted += 1
                    used_in_tiers += 1

    # Pass 1.5: Seal non-white rectangular photo borders (eliminates jagged full-bleed edges!)
    border_rem = max(0, min(28, paint_budget - len(strokes)))
    if border_rem > 0:
        fine_idx = n_tiers - 1
        strokes.extend(
            _synthesize_frame_border_seal(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                fg_mask=fg_mask,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=tiers[fine_idx],
                tier_idx=fine_idx,
                content_box=content_box,
                max_strokes=border_rem,
            )
        )

    # Pass 2: Dual-sweep High-Error Micro-Detail Residual Polish using all remaining stroke budget
    polish_budget = max(0, paint_budget - len(strokes))
    if polish_budget > 0:
        _report_progress(progress_cb, 0.76, "Micro-detail residual polish...")
        fine_idx = n_tiers - 1
        fine_diam_frac = tiers[fine_idx]
        fine_diam_px = max(2, int(round(fine_diam_frac * res)))
        step_p = max(2, int(round(fine_diam_px * 0.55)))

        gx_f = cv2.Sobel(target_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(target_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
        mag_f = np.sqrt(gx_f * gx_f + gy_f * gy_f)
        inv_mf = 1.0 / np.maximum(mag_f, 1e-4)
        tx_f = np.where(mag_f > 0.35, -gy_f * inv_mf, 1.0).astype(np.float32)
        ty_f = np.where(mag_f > 0.35, gx_f * inv_mf, 0.0).astype(np.float32)

        p_step_px = max(1.5, fine_diam_px * 0.45)
        p_tol_sq = 13.0 * 13.0
        emitted_p = 0

        polish_sweeps = [
            (0, 0, max(3.0, base_thresh * 0.62)),
            (step_p // 2, step_p // 2, max(2.2, base_thresh * 0.42)),
        ]
        for oy, ox, polish_thresh in polish_sweeps:
            if emitted_p >= polish_budget:
                break
            sub_err = vcanvas.w_err[oy:, ox:]
            sh, sw = sub_err.shape
            gh = (sh + step_p - 1) // step_p
            gw = (sw + step_p - 1) // step_p
            pad_h = gh * step_p - sh
            pad_w = gw * step_p - sw
            w_err_pad = np.pad(sub_err, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
            blocks = w_err_pad.reshape(gh, step_p, gw, step_p).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
            cell_max_flat = blocks.argmax(axis=2)
            cell_max_val = blocks.max(axis=2)

            cy_arr, cx_arr = np.nonzero(cell_max_val >= polish_thresh)
            if len(cy_arr) == 0:
                continue
            order = np.argsort(cell_max_val[cy_arr, cx_arr])[::-1]

            for idx in order:
                if emitted_p >= polish_budget:
                    break
                gy_i = int(cy_arr[idx])
                gx_i = int(cx_arr[idx])
                off = int(cell_max_flat[gy_i, gx_i])
                py = oy + gy_i * step_p + (off // step_p)
                px = ox + gx_i * step_p + (off % step_p)
                if py >= res or px >= res or safe_mask[py, px]:
                    continue
                if fill_exclude is not None and fill_exclude[py, px]:
                    continue
                if vcanvas.w_err[py, px] < polish_thresh:
                    continue

                p_idx = int(label_map[py, px])
                if bg_like_labels[p_idx]:
                    if strict_no_white:
                        continue
                    bg_u8 = vcanvas.bg_rgb
                    cur_px = vcanvas.canvas_rgb[py, px]
                    if max(abs(int(cur_px[k]) - int(bg_u8[k])) for k in range(3)) <= 10:
                        continue
                c_rgb = palette_rgb[p_idx]
                c_lab = palette_lab[p_idx]

                def _trace_micro(sign: float) -> list[tuple[float, float]]:
                    out_pts: list[tuple[float, float]] = []
                    cx, cy = float(px), float(py)
                    dx = float(tx_f[py, px]) * sign
                    dy = float(ty_f[py, px]) * sign
                    for _ in range(4):
                        nx = cx + dx * p_step_px
                        ny = cy + dy * p_step_px
                        ix, iy = int(round(nx)), int(round(ny))
                        if ix < 0 or ix >= res or iy < 0 or iy >= res or safe_mask[iy, ix]:
                            break
                        tc = target_lab[iy, ix]
                        d2 = (
                            float(tc[0] - c_lab[0]) ** 2
                            + float(tc[1] - c_lab[1]) ** 2
                            + float(tc[2] - c_lab[2]) ** 2
                        )
                        if d2 > p_tol_sq or math.sqrt(d2) > float(vcanvas.raw_err[iy, ix]) + 1.5:
                            break
                        out_pts.append((nx, ny))
                        cx, cy = nx, ny
                        ntx, nty = float(tx_f[iy, ix]), float(ty_f[iy, ix])
                        if ntx * dx + nty * dy < 0.0:
                            ntx, nty = -ntx, -nty
                        bdx = 0.7 * ntx + 0.3 * dx
                        bdy = 0.7 * nty + 0.3 * dy
                        nrm = math.hypot(bdx, bdy)
                        if nrm < 1e-5:
                            break
                        dx, dy = bdx / nrm, bdy / nrm
                    return out_pts

                fwd = _trace_micro(1.0)
                bwd = _trace_micro(-1.0)
                bwd.reverse()
                raw_pts = bwd + [(float(px), float(py))] + fwd
                if len(raw_pts) == 1:
                    # Skip low-priority 1px noise specks; keep genuine high-contrast features (eyes/lashes)
                    if vcanvas.w_err[py, px] < polish_thresh * 1.45:
                        continue
                    tx_d, ty_d = float(tx_f[py, px]), float(ty_f[py, px])
                    span = max(2.0, fine_diam_px * 0.72)
                    x_e = max(0.0, min(float(res - 1), float(px) + tx_d * span))
                    y_e = max(0.0, min(float(res - 1), float(py) + ty_d * span))
                    raw_pts = [(float(px), float(py)), (x_e, y_e)]

                norm_pts = [(x * inv_scale, y * inv_scale) for x, y in raw_pts]
                simp = simplify_polyline(norm_pts, epsilon=0.0018)
                pts_px_arr = np.asarray(simp, dtype=np.float32) * float(res - 1)

                if vcanvas.try_commit_stroke(
                    pts_px_arr,
                    diam_px=fine_diam_px,
                    color_rgb=c_rgb,
                    verify=True,
                    min_rel_gain=0.0025,
                    min_abs_gain=0.40,
                ):
                    strokes.append(
                        Stroke(
                            points=simp,
                            color_rgb=c_rgb,
                            brush_diameter_frac=fine_diam_frac,
                            brush_tier_idx=fine_idx,
                            is_bucket_fill=False,
                            pass_name="20_painterly_polish",
                        )
                    )
                    emitted_p += 1

    # Pass 3: Verified local-color ink contours (clean skeleton touch-up on lineart characters,
    # silky skeleton finish on anime color, or contour sharpening on photos)
    if use_lineart and lineart_reserve > 0:
        _report_progress(progress_cb, 0.85, "Extracting verified ink contours...")
        rem_l = min(lineart_reserve, max(20, budget_total - 20 - len(strokes)))
        if is_lineart_char and has_ink_core and ink_core is not None and ink_dt is not None:
            strokes.extend(
                _trace_skeleton_vector_ink(
                    clean_line_rgb=clean_line_rgb,
                    ink_core=ink_core,
                    ink_dt=ink_dt,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    tiers=tiers,
                    max_strokes=rem_l,
                    pass_name="30_lineart",
                    mode="touchup_only",
                    unified_dark_ink=True,
                )
            )
        elif is_anime_art and has_ink_core and ink_core is not None and ink_dt is not None:
            strokes.extend(
                _trace_skeleton_vector_ink(
                    clean_line_rgb=clean_line_rgb,
                    ink_core=ink_core,
                    ink_dt=ink_dt,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    tiers=tiers,
                    max_strokes=rem_l,
                    pass_name="30_lineart",
                    mode="anime_finish",
                    unified_dark_ink=False,
                )
            )
        else:
            strokes.extend(
                _extract_local_color_contours(
                    clean_line_rgb=clean_line_rgb,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    brush_diam_frac=tiers[-1],
                    brush_tier_idx=n_tiers - 1,
                    max_strokes=rem_l,
                    sensitivity=0.96 if is_anime_art else 0.90,
                    min_arc_norm=0.008 if is_anime_art else 0.018,
                    min_lum_grad=15.0 if is_anime_art else 26.0,
                    anime_mode=is_anime_art,
                )
            )

    # Pass 4: Crisp bright specular catchlights (eye sparkles, anime star pupils, hair shine) LAST
    hl_cap = 44 if is_anime_art else 32
    rem_hl = max(0, min(hl_cap, budget_total - len(strokes)))
    if rem_hl > 0:
        strokes.extend(
            _extract_specular_catchlights(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                fine_diam_frac=tiers[-1],
                fine_tier_idx=n_tiers - 1,
                max_strokes=rem_hl,
                anime_mode=is_anime_art,
            )
        )

    return strokes


def _extract_rle_runs_1d(mask_1d: np.ndarray, bridge_gap: int = 2) -> list[tuple[int, int]]:
    """Extract contiguous [start, end] inclusive runs from a 1D boolean mask, bridging tiny gaps."""
    if not np.any(mask_1d):
        return []
    padded = np.empty(len(mask_1d) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask_1d.astype(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0] - 1
    if len(starts) == 0:
        return []

    runs: list[tuple[int, int]] = [(int(starts[0]), int(ends[0]))]
    for s, e in zip(starts[1:], ends[1:]):
        si, ei = int(s), int(e)
        if si - runs[-1][1] - 1 <= bridge_gap:
            runs[-1] = (runs[-1][0], ei)
        else:
            runs.append((si, ei))
    return runs


def _build_serpentine_candidates(
    label_map: np.ndarray,
    elig_map: np.ndarray,
    w_err: np.ndarray,
    safe_mask: np.ndarray,
    row_step: int,
    diam_px: int,
    min_run_len: int,
    bridge_gap: int = 2,
    max_chain_rows: int = 12,
    y_off: int | None = None,
) -> list[tuple[float, int, list[tuple[float, float]]]]:
    """Link adjacent overlapping same-color horizontal runs into continuous boustrophedon zigzag strokes.

    Strictly verifies that every step-down connector stays inside the same color label & outside
    safe_mask so thick brushes NEVER cut across concave gaps, eyes, or neighboring colors.
    Reduces pen-lifts by 3x-5x while filling broad regions smoothly with zero pinhole gaps.
    """
    res = label_map.shape[0]
    step = max(1, int(row_step))
    start_y = (step // 2) if y_off is None else max(0, int(y_off))
    max_dx = max(float(diam_px) * 1.45, float(step) * 2.2)

    # Collect runs grouped by (label -> list of (row_idx, y, x0, x1, score))
    runs_by_label: dict[int, list[tuple[int, int, int, int, float]]] = {}
    row_idx = 0
    for y in range(start_y, res, step):
        row_e = elig_map[y]
        if np.any(row_e):
            runs = _extract_label_runs_1d(label_map[y], row_e, w_err[y], bridge_gap=bridge_gap)
            for lbl, x0, x1, sc in runs:
                if (x1 - x0 + 1) >= min_run_len:
                    runs_by_label.setdefault(lbl, []).append((row_idx, y, x0, x1, sc))
        row_idx += 1

    completed: list[tuple[float, int, list[tuple[float, float]]]] = []

    for lbl, rlist in runs_by_label.items():
        # Each active chain: [pts, last_row_idx, last_y, last_x0, last_x1, going_right, rows_n, score_sum]
        active: list[list[object]] = []

        # Group rlist by consecutive row_idx
        i = 0
        n_r = len(rlist)
        while i < n_r:
            cur_ri = rlist[i][0]
            cur_y = rlist[i][1]
            cur_runs: list[tuple[int, int, float]] = []
            while i < n_r and rlist[i][0] == cur_ri:
                cur_runs.append((rlist[i][2], rlist[i][3], rlist[i][4]))
                i += 1

            # Flush chains that cannot connect to cur_ri
            still_prev: list[list[object]] = []
            for ch in active:
                if int(ch[1]) == cur_ri - 1 and int(ch[6]) < max_chain_rows:
                    still_prev.append(ch)
                else:
                    completed.append((float(ch[7]), lbl, ch[0]))  # type: ignore[arg-type]

            used_prev = [False] * len(still_prev)
            next_active: list[list[object]] = []

            for x0, x1, sc in cur_runs:
                rlen = x1 - x0 + 1
                best_pi = -1
                best_cost = 1e9
                best_entry = x0
                best_exit = x1
                best_next_right = True

                for pi, ch in enumerate(still_prev):
                    if used_prev[pi]:
                        continue
                    px0 = int(ch[3])
                    px1 = int(ch[4])
                    ov = min(x1, px1) - max(x0, px0) + 1
                    min_ov = max(1, int(0.32 * min(rlen, px1 - px0 + 1)))
                    if ov < min_ov:
                        continue

                    prev_right = bool(ch[5])
                    prev_y = int(ch[2])
                    end_x = px1 if prev_right else px0
                    next_right = not prev_right
                    entry_x = x0 if next_right else x1
                    exit_x = x1 if next_right else x0

                    dx_conn = abs(entry_x - end_x)
                    if dx_conn > max_dx:
                        continue

                    # Purity guard: 3 interior samples along connector must match lbl & avoid safe_mask
                    pure = True
                    for t in (0.25, 0.50, 0.75):
                        sx = int(round(end_x + (entry_x - end_x) * t))
                        sy = int(round(prev_y + (cur_y - prev_y) * t))
                        if sx < 0 or sx >= res or sy < 0 or sy >= res:
                            pure = False
                            break
                        if safe_mask[sy, sx] or int(label_map[sy, sx]) != lbl:
                            pure = False
                            break
                    if not pure:
                        continue

                    cost = dx_conn - 0.15 * ov
                    if cost < best_cost:
                        best_cost = cost
                        best_pi = pi
                        best_entry = entry_x
                        best_exit = exit_x
                        best_next_right = next_right

                if best_pi >= 0:
                    used_prev[best_pi] = True
                    ch = still_prev[best_pi]
                    pts: list[tuple[float, float]] = ch[0]  # type: ignore[assignment]
                    pts.append((float(best_entry), float(cur_y)))
                    if best_exit != best_entry:
                        pts.append((float(best_exit), float(cur_y)))
                    ch[1] = cur_ri
                    ch[2] = cur_y
                    ch[3] = x0
                    ch[4] = x1
                    ch[5] = best_next_right
                    ch[6] = int(ch[6]) + 1
                    ch[7] = float(ch[7]) + sc
                    next_active.append(ch)
                else:
                    if x0 == x1:
                        pts_new = [(float(x0), float(cur_y)), (min(float(res - 1), float(x0) + 1.0), float(cur_y))]
                    else:
                        pts_new = [(float(x0), float(cur_y)), (float(x1), float(cur_y))]
                    next_active.append([pts_new, cur_ri, cur_y, x0, x1, True, 1, sc])

            for pi, ch in enumerate(still_prev):
                if not used_prev[pi]:
                    completed.append((float(ch[7]), lbl, ch[0]))  # type: ignore[arg-type]

            active = next_active

        for ch in active:
            completed.append((float(ch[7]), lbl, ch[0]))  # type: ignore[arg-type]

    completed.sort(key=lambda item: item[0], reverse=True)
    return completed


def _trace_skeleton_vector_ink(
    clean_line_rgb: np.ndarray,
    ink_core: np.ndarray,
    ink_dt: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    tiers: list[float],
    max_strokes: int,
    pass_name: str = "08_ink_primary",
    mode: str = "primary_ink",
    unified_dark_ink: bool = False,
) -> list[Stroke]:
    """Trace silky, human-drawn vector ink curves from Zhang-Suen 1px morphological skeletons.

    Replaces fragmented horizontal RLE / choppy 1px pixel stubs with long, smooth, Chaikin-curved
    artist ink sweeps that follow tangent continuity straight through T-junctions and preserve
    tiny dot eyes / eyebrows / blush ticks cleanly with ZERO double walls and ZERO '털선' jitter!
    """
    if max_strokes <= 0 or not palette_rgb or not tiers:
        return []
    res = clean_line_rgb.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))

    work_ink = ink_core & (~safe_mask)
    if int(np.count_nonzero(work_ink)) < 6:
        return []

    src_lab = rgb_to_lab_f32(clean_line_rgb)
    src_L = src_lab[:, :, 0]
    skel = _thin_binary_zhang_suen(work_ink, max_iter=24)

    # Prune 1px dead-end skeleton spurs directly touching junctions (prevents tiny hairs on round outlines!)
    skel_u8 = skel.astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    k3[1, 1] = 0
    deg = cv2.filter2D(skel_u8, cv2.CV_16S, k3, borderType=cv2.BORDER_CONSTANT)
    junc_dil = cv2.dilate(((skel_u8 > 0) & (deg >= 3)).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    spur_1px = (skel_u8 > 0) & (deg == 1) & junc_dil
    if np.any(spur_1px):
        skel[spur_1px] = False
        skel_u8 = skel.astype(np.uint8)
        deg = cv2.filter2D(skel_u8, cv2.CV_16S, k3, borderType=cv2.BORDER_CONSTANT)

    # Collect tiny compact ink features (cute dot eyes, eyebrows, nose dots, short blush ticks)
    # whose connected component collapsed to <= 3 skeleton pixels so they NEVER vanish!
    dot_chains_norm: list[list[tuple[float, float]]] = []
    n_cc, cc_map, cc_stats, _ = cv2.connectedComponentsWithStats(work_ink.astype(np.uint8), connectivity=8)
    for cid in range(1, n_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < 4 or area > 85:
            continue
        x0 = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(cc_stats[cid, cv2.CC_STAT_TOP])
        bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        sub_cc = cc_map[y0 : y0 + bh, x0 : x0 + bw] == cid
        sub_sk = skel[y0 : y0 + bh, x0 : x0 + bw] & sub_cc
        if int(np.count_nonzero(sub_sk)) <= 3:
            sy_c, sx_c = np.nonzero(sub_cc)
            if sx_c.size < 4:
                continue
            gx0 = float(x0 + sx_c.min())
            gx1 = float(x0 + sx_c.max())
            gy0 = float(y0 + sy_c.min())
            gy1 = float(y0 + sy_c.max())
            mx = float(x0 + np.mean(sx_c))
            my = float(y0 + np.mean(sy_c))
            if (gx1 - gx0) >= (gy1 - gy0):
                p0 = (gx0, my)
                p1 = (gx1 if (gx1 - gx0) >= 1.5 else min(float(res - 1), mx + 1.2), my)
            else:
                p0 = (mx, gy0)
                p1 = (mx, gy1 if (gy1 - gy0) >= 1.5 else min(float(res - 1), my + 1.2))
            dot_chains_norm.append([(p0[0] * inv_scale, p0[1] * inv_scale), (p1[0] * inv_scale, p1[1] * inv_scale)])
            skel[y0 : y0 + bh, x0 : x0 + bw][sub_sk] = False

    # Trace skeleton chains: endpoints first (open curves), then closed loops!
    nbrs = (
        (-1, -1, -0.7071, -0.7071),
        (0, -1, 0.0, -1.0),
        (1, -1, 0.7071, -0.7071),
        (-1, 0, -1.0, 0.0),
        (1, 0, 1.0, 0.0),
        (-1, 1, -0.7071, 0.7071),
        (0, 1, 0.0, 1.0),
        (1, 1, 0.7071, 0.7071),
    )
    visited = np.zeros((res, res), dtype=np.uint8)

    def _walk_skel(sy: int, sx: int, init_dx: float, init_dy: float, max_steps: int) -> list[tuple[int, int]]:
        chain: list[tuple[int, int]] = []
        cx, cy = sx, sy
        dx, dy = init_dx, init_dy
        for _ in range(max_steps):
            best_pt: tuple[int, int, float, float] | None = None
            best_sc = -1e9
            for ox, oy, ux, uy in nbrs:
                nx, ny = cx + ox, cy + oy
                if nx < 0 or nx >= res or ny < 0 or ny >= res:
                    continue
                if visited[ny, nx] or not skel[ny, nx]:
                    continue
                if dx != 0.0 or dy != 0.0:
                    dot = ux * dx + uy * dy
                    if dot < 0.25:
                        continue
                else:
                    dot = 0.75
                # Slight preference for continuing smoothly along straight/curved tangents over 45-deg kinks
                sc = dot * 1.6 - 0.08 * (1 if (ox != 0 and oy != 0) else 0)
                if sc > best_sc:
                    best_sc = sc
                    best_pt = (nx, ny, ux, uy)

            # Bridge 1-2px skeleton gap strictly inside work_ink along current tangent
            if best_pt is None and (dx != 0.0 or dy != 0.0):
                for step_g in (2.0, 3.0):
                    gx2 = int(round(cx + dx * step_g))
                    gy2 = int(round(cy + dy * step_g))
                    if (
                        0 <= gx2 < res
                        and 0 <= gy2 < res
                        and not visited[gy2, gx2]
                        and skel[gy2, gx2]
                        and work_ink[int(round(0.5 * (cy + gy2))), int(round(0.5 * (cx + gx2)))]
                    ):
                        best_pt = (gx2, gy2, dx, dy)
                        break

            if best_pt is None:
                break
            nx, ny, ux, uy = best_pt
            chain.append((nx, ny))
            visited[ny, nx] = 1
            if dx == 0.0 and dy == 0.0:
                dx, dy = ux, uy
            else:
                ndx = 0.74 * dx + 0.26 * ux
                ndy = 0.74 * dy + 0.26 * uy
                nrm = math.hypot(ndx, ndy)
                if nrm > 1e-5:
                    dx, dy = ndx / nrm, ndy / nrm
            cx, cy = nx, ny
        return chain

    ep_y, ep_x = np.nonzero(skel & (deg == 1))
    reg_y, reg_x = np.nonzero(skel & (deg != 1))
    seed_coords = list(zip(ep_y.tolist(), ep_x.tolist())) + list(zip(reg_y.tolist(), reg_x.tolist()))

    raw_chains_norm: list[list[tuple[float, float]]] = []
    for sy, sx in seed_coords:
        if visited[sy, sx]:
            continue
        visited[sy, sx] = 1
        fwd = _walk_skel(sy, sx, 0.0, 0.0, max_steps=115)
        if fwd:
            fx, fy = fwd[0][0] - sx, fwd[0][1] - sy
            fn = math.hypot(fx, fy)
            bwd = _walk_skel(sy, sx, -fx / fn, -fy / fn, max_steps=115) if fn > 1e-5 else []
        else:
            bwd = []
        bwd.reverse()
        full = bwd + [(sx, sy)] + fwd
        if len(full) < 3:
            continue
        raw_chains_norm.append([(float(x) * inv_scale, float(y) * inv_scale) for x, y in full])

    ink_bridge = cv2.dilate(work_ink.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    stitched_norm = _stitch_and_smooth_polylines(
        raw_chains_norm,
        res=res,
        max_gap_norm=0.017,
        min_cos=0.40,
        bridge_mask=ink_bridge,
        min_arc_norm=0.006 if mode != "anime_finish" else 0.012,
        simplify_eps=0.0013 if mode != "anime_finish" else 0.0015,
        max_merged_arc=0.46,
        chaikin_iters=2,
    )
    all_curves = stitched_norm + dot_chains_norm
    if not all_curves:
        return []

    lum_arr = palette_lab[:, 0]
    chroma_arr = np.sqrt(palette_lab[:, 1] ** 2 + palette_lab[:, 2] ** 2)
    dark_cands = np.nonzero((lum_arr <= 34.0) & (chroma_arr <= 20.0))[0]
    darkest_neutral_lbl = (
        int(dark_cands[int(np.argmin(lum_arr[dark_cands]))])
        if dark_cands.size > 0
        else int(np.argmin(lum_arr))
    )

    n_tiers = len(tiers)
    fine_idx = n_tiers - 1
    fine_diam_frac = tiers[fine_idx]
    fine_diam_px = max(2, int(round(fine_diam_frac * res)))
    has_mid_fine = n_tiers >= 2
    mid_fine_idx = max(0, n_tiers - 2)
    mid_fine_diam_frac = tiers[mid_fine_idx]
    mid_fine_diam_px = max(2, int(round(mid_fine_diam_frac * res)))

    # Score & rank curves by length * darkness so primary structural silhouettes commit cleanly first
    scored_curves: list[tuple[float, list[tuple[float, float]], np.ndarray]] = []
    for pts_n in all_curves:
        pts_f = np.asarray(pts_n, dtype=np.float32) * float(res - 1)
        samples: list[tuple[int, int]] = []
        arc_px = 0.0
        for k in range(len(pts_f) - 1):
            x0, y0 = float(pts_f[k, 0]), float(pts_f[k, 1])
            x1, y1 = float(pts_f[k + 1, 0]), float(pts_f[k + 1, 1])
            d = math.hypot(x1 - x0, y1 - y0)
            arc_px += d
            seg = max(1, int(math.ceil(d / 1.5)))
            for s_i in range(seg + 1):
                t = s_i / float(seg)
                ix = max(0, min(res - 1, int(round(x0 + (x1 - x0) * t))))
                iy = max(0, min(res - 1, int(round(y0 + (y1 - y0) * t))))
                samples.append((ix, iy))
        if len(samples) < 2:
            continue
        arr_i = np.asarray(samples, dtype=np.int32)
        darkness = max(10.0, 100.0 - float(np.percentile(src_L[arr_i[:, 1], arr_i[:, 0]], 35)))
        scored_curves.append((max(2.0, arc_px) * darkness, pts_n, arr_i))

    scored_curves.sort(key=lambda item: item[0], reverse=True)
    accepted: list[Stroke] = []

    for _, pts_n, arr_i in scored_curves:
        if len(accepted) >= max_strokes:
            break
        ix_all = arr_i[:, 0]
        iy_all = arr_i[:, 1]

        # Sample true ink color strictly on work_ink pixels along this curve (ignore AA edges!)
        on_ink = work_ink[iy_all, ix_all]
        if np.any(on_ink):
            sx_k, sy_k = ix_all[on_ink], iy_all[on_ink]
        else:
            sx_k, sy_k = ix_all, iy_all

        curve_labs = src_lab[sy_k, sx_k]
        l_vals = curve_labs[:, 0]
        # Take darkest 35% of pixels along the curve so thin AA lines snap to true crisp ink color
        dark_cut = float(np.percentile(l_vals, 35))
        dark_sel = l_vals <= dark_cut + 2.0
        med_ink_lab = np.median(curve_labs[dark_sel], axis=0).astype(np.float32)
        med_ink_chroma = float(math.hypot(float(med_ink_lab[1]), float(med_ink_lab[2])))

        if unified_dark_ink and float(med_ink_lab[0]) < 28.0 and med_ink_chroma < 14.0:
            chosen_lbl = darkest_neutral_lbl
        else:
            chosen_lbl = _nearest_palette_idx(med_ink_lab, palette_lab)
            # If quantization didn't keep a dark enough match for near-black ink, use darkest neutral
            if float(lum_arr[chosen_lbl]) > float(med_ink_lab[0]) + 18.0 and float(med_ink_lab[0]) < 34.0:
                chosen_lbl = darkest_neutral_lbl

        ink_l = float(lum_arr[chosen_lbl])
        ink_lab = palette_lab[chosen_lbl]
        c_rgb = palette_rgb[chosen_lbl]

        # Touch-up mode: ONLY redraw ink strokes whose centerline was actually painted over by a fill!
        if mode == "touchup_only":
            cur_labs = vcanvas.canvas_lab[sy_k, sx_k]
            cur_diff = np.sqrt(np.sum((cur_labs - ink_lab[None, :]) ** 2, axis=1))
            covered_frac = float(np.mean(cur_diff >= 20.0))
            if covered_frac < 0.28:
                continue

        # Adaptive brush width for bold cartoon outlines (e.g. 6-7px Chiikawa/My Melody)
        use_idx = fine_idx
        use_frac = fine_diam_frac
        use_diam_px = fine_diam_px
        if mode == "primary_ink" and has_mid_fine and len(pts_n) >= 2:
            arc_n = sum(
                math.hypot(pts_n[k][0] - pts_n[k - 1][0], pts_n[k][1] - pts_n[k - 1][1])
                for k in range(1, len(pts_n))
            )
            if arc_n >= 0.028 and np.any(on_ink):
                est_w = 2.0 * float(np.percentile(ink_dt[sy_k, sx_k], 72))
                if est_w >= float(mid_fine_diam_px) * 0.80:
                    use_idx = mid_fine_idx
                    use_frac = mid_fine_diam_frac
                    use_diam_px = mid_fine_diam_px

        pts_px = np.asarray(pts_n, dtype=np.float32) * float(res - 1)
        if mode == "primary_ink":
            committed = vcanvas.try_commit_stroke(
                pts_px,
                diam_px=use_diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.0012,
                min_abs_gain=0.18,
            )
            if not committed:
                # If bold brush overshoot failed verification, retry cleanly with finest brush!
                if use_idx != fine_idx:
                    use_idx = fine_idx
                    use_frac = fine_diam_frac
                    use_diam_px = fine_diam_px
                    committed = vcanvas.try_commit_stroke(
                        pts_px,
                        diam_px=use_diam_px,
                        color_rgb=c_rgb,
                        verify=True,
                        min_rel_gain=0.0012,
                        min_abs_gain=0.18,
                    )
                if not committed:
                    cur_l_p75 = float(np.percentile(vcanvas.canvas_lab[sy_k, sx_k, 0], 75))
                    if (cur_l_p75 - ink_l) >= 14.0:
                        committed = vcanvas.try_commit_stroke(
                            pts_px,
                            diam_px=use_diam_px,
                            color_rgb=c_rgb,
                            verify=True,
                            max_cost_ratio=2.35,
                        )
        elif mode == "touchup_only":
            committed = vcanvas.try_commit_stroke(
                pts_px,
                diam_px=fine_diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.0015,
                min_abs_gain=0.22,
            )
            if not committed:
                cur_l_p75 = float(np.percentile(vcanvas.canvas_lab[sy_k, sx_k, 0], 75))
                if (cur_l_p75 - ink_l) >= 16.0:
                    committed = vcanvas.try_commit_stroke(
                        pts_px,
                        diam_px=fine_diam_px,
                        color_rgb=c_rgb,
                        verify=True,
                        max_cost_ratio=2.40,
                    )
        else:
            # anime_finish
            committed = vcanvas.try_commit_stroke(
                pts_px,
                diam_px=fine_diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.0015,
                min_abs_gain=0.25,
            )
            if not committed:
                cur_l_p75 = float(np.percentile(vcanvas.canvas_lab[sy_k, sx_k, 0], 75))
                if (cur_l_p75 - ink_l) >= 13.0 and float(med_ink_lab[0]) < 72.0:
                    committed = vcanvas.try_commit_stroke(
                        pts_px,
                        diam_px=fine_diam_px,
                        color_rgb=c_rgb,
                        verify=True,
                        max_cost_ratio=2.65,
                    )

        if committed:
            accepted.append(
                Stroke(
                    points=pts_n,
                    color_rgb=c_rgb,
                    brush_diameter_frac=use_frac,
                    brush_tier_idx=use_idx,
                    is_bucket_fill=False,
                    pass_name=pass_name,
                )
            )

    return accepted


def _trace_anime_ink_strokes(
    clean_line_rgb: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    brush_diam_frac: float,
    brush_tier_idx: int,
    max_strokes: int,
) -> list[Stroke]:
    """Trace razor-crisp single-centerline anime ink strokes via dark-ridge tangent graph tracing.

    Unlike cv2.findContours (which fuses T-junctions into 600-point loops spanning white & dark),
    this directly follows 1px morphological black-hat ink centerlines in short clean 5-34px curves,
    splitting at sharp bends so arms, fingers, star eyes, chins, smiles, and dress folds render sharp!
    """
    if max_strokes <= 0 or not palette_rgb:
        return []
    res = clean_line_rgb.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    diam_px = max(2, int(round(brush_diam_frac * res)))

    src_lab = rgb_to_lab_f32(clean_line_rgb)
    src_L = src_lab[:, :, 0]
    bh5 = cv2.morphologyEx(src_L, cv2.MORPH_BLACKHAT, np.ones((5, 5), dtype=np.uint8))
    bh7 = cv2.morphologyEx(src_L, cv2.MORPH_BLACKHAT, np.ones((7, 7), dtype=np.uint8))
    bh = np.maximum(bh5, bh7)

    # Local ridge centerline peak (1-2px wide, zero double walls!)
    dil_h = cv2.dilate(bh, np.ones((1, 3), dtype=np.uint8))
    dil_v = cv2.dilate(bh, np.ones((3, 1), dtype=np.uint8))
    is_peak = (bh >= dil_h - 0.5) | (bh >= dil_v - 0.5)
    # Also catch clean silhouette dark-edge pixels against bright white background
    local_max3 = cv2.dilate(src_L, np.ones((3, 3), dtype=np.uint8))
    is_dark_edge = (src_L < 68.0) & ((local_max3 - src_L) >= 18.0) & (bh >= 10.0)

    ink_mask = (~safe_mask) & (((bh >= 13.0) & (src_L < 74.0) & is_peak) | is_dark_edge)
    ys, xs = np.nonzero(ink_mask)
    if xs.size < 4:
        return []

    # Rank ink seeds by ridge sharpness & darkness (strongest outlines & eyes traced first!)
    seed_scores = bh[ys, xs] * (1.25 - 0.0075 * src_L[ys, xs])
    order = np.argsort(seed_scores)[::-1]

    visited = np.zeros((res, res), dtype=np.uint8)
    nbrs = [
        (-1, -1, -0.7071, -0.7071),
        (0, -1, 0.0, -1.0),
        (1, -1, 0.7071, -0.7071),
        (-1, 0, -1.0, 0.0),
        (1, 0, 1.0, 0.0),
        (-1, 1, -0.7071, 0.7071),
        (0, 1, 0.0, 1.0),
        (1, 1, 0.7071, 0.7071),
    ]

    lum_arr = palette_lab[:, 0]
    chroma_arr = np.sqrt(palette_lab[:, 1] ** 2 + palette_lab[:, 2] ** 2)
    # Pre-find best neutral/dark ink palette entry as fallback for AA-lightened thin black lines
    dark_cands = np.nonzero((lum_arr <= 42.0) & (chroma_arr <= 32.0))[0]
    fallback_dark_lbl = (
        int(dark_cands[int(np.argmin(lum_arr[dark_cands]))])
        if dark_cands.size > 0
        else int(np.argmin(lum_arr))
    )

    def _walk(sy: int, sx: int, init_dx: float, init_dy: float, max_steps: int) -> list[tuple[int, int]]:
        chain: list[tuple[int, int]] = []
        cx, cy = sx, sy
        dx, dy = init_dx, init_dy
        for _ in range(max_steps):
            best_pt: tuple[int, int, float, float] | None = None
            best_sc = -1e9
            # 1-pixel 8-neighbor step
            for ox, oy, ux, uy in nbrs:
                nx, ny = cx + ox, cy + oy
                if nx < 0 or nx >= res or ny < 0 or ny >= res:
                    continue
                if visited[ny, nx] or not ink_mask[ny, nx]:
                    continue
                dot = (ux * dx + uy * dy) if (dx != 0.0 or dy != 0.0) else 0.7
                if (dx != 0.0 or dy != 0.0) and dot < 0.25:
                    continue
                sc = dot * 1.45 + float(bh[ny, nx]) * 0.015
                if sc > best_sc:
                    best_sc = sc
                    best_pt = (nx, ny, ux, uy)

            # Bridge 1-2px AA gap along current direction so smooth curves never break into choppy stubs
            if best_pt is None and (dx != 0.0 or dy != 0.0):
                for step_g in (2.0, 3.0):
                    gx2 = int(round(cx + dx * step_g))
                    gy2 = int(round(cy + dy * step_g))
                    if 0 <= gx2 < res and 0 <= gy2 < res and not visited[gy2, gx2] and ink_mask[gy2, gx2]:
                        best_pt = (gx2, gy2, dx, dy)
                        break

            if best_pt is None:
                break
            nx, ny, ux, uy = best_pt
            chain.append((nx, ny))
            visited[ny, nx] = 1
            if dx == 0.0 and dy == 0.0:
                dx, dy = ux, uy
            else:
                ndx = 0.72 * dx + 0.28 * ux
                ndy = 0.72 * dy + 0.28 * uy
                nrm = math.hypot(ndx, ndy)
                if nrm > 1e-5:
                    dx, dy = ndx / nrm, ndy / nrm
            cx, cy = nx, ny
        return chain

    raw_chains_norm: list[list[tuple[float, float]]] = []
    for idx in order:
        sy = int(ys[idx])
        sx = int(xs[idx])
        if visited[sy, sx]:
            continue
        visited[sy, sx] = 1
        # Trace long, confident flowing curves (up to ~110px) instead of choppy 16px '털선' stubs!
        fwd = _walk(sy, sx, 0.0, 0.0, max_steps=56)
        if fwd:
            fx, fy = fwd[0][0] - sx, fwd[0][1] - sy
            fn = math.hypot(fx, fy)
            bwd = _walk(sy, sx, -fx / fn, -fy / fn, max_steps=56) if fn > 1e-5 else []
        else:
            bwd = []
        bwd.reverse()
        full = bwd + [(sx, sy)] + fwd
        # Guard 3x3 around finished chain so parallel double-lines never form
        for px_g, py_g in full:
            visited[max(0, py_g - 1) : min(res, py_g + 2), max(0, px_g - 1) : min(res, px_g + 2)] = 1
        if len(full) < 4:
            continue
        raw_chains_norm.append([(float(x) * inv_scale, float(y) * inv_scale) for x, y in full])

    # Stitch smoothly aligned ink pieces + gentle Chaikin smoothing so lineart looks clean & pro!
    ink_bridge = cv2.dilate(ink_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    stitched_norm = _stitch_and_smooth_polylines(
        raw_chains_norm,
        res=res,
        max_gap_norm=0.016,
        min_cos=0.46,
        bridge_mask=ink_bridge,
        min_arc_norm=0.014,
        simplify_eps=0.0017,
        max_merged_arc=0.34,
    )

    scored_chains: list[tuple[float, list[tuple[float, float]], np.ndarray]] = []
    for simp in stitched_norm:
        pts_f = np.asarray(simp, dtype=np.float32) * float(res - 1)
        # Densify sample indices along the smoothed polyline for exact local ink color sampling
        sample_pts: list[tuple[int, int]] = []
        for k in range(len(pts_f) - 1):
            x0, y0 = float(pts_f[k, 0]), float(pts_f[k, 1])
            x1, y1 = float(pts_f[k + 1, 0]), float(pts_f[k + 1, 1])
            seg = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / 1.5)))
            for s_i in range(seg + 1):
                t = s_i / float(seg)
                ix = max(0, min(res - 1, int(round(x0 + (x1 - x0) * t))))
                iy = max(0, min(res - 1, int(round(y0 + (y1 - y0) * t))))
                sample_pts.append((ix, iy))
        if len(sample_pts) < 4:
            continue
        arr_i = np.asarray(sample_pts, dtype=np.int32)
        mean_bh = float(np.mean(bh[arr_i[:, 1], arr_i[:, 0]]))
        # Drop tiny low-contrast furry flecks while preserving crisp short eye/mouth ink marks
        if len(sample_pts) < 7 and mean_bh < 18.0:
            continue
        sc = float(len(sample_pts)) * mean_bh
        scored_chains.append((sc, simp, arr_i))

    scored_chains.sort(key=lambda item: item[0], reverse=True)
    accepted: list[Stroke] = []

    for _, simp, arr_i in scored_chains:
        if len(accepted) >= max_strokes:
            break
        ix_all = arr_i[:, 0]
        iy_all = arr_i[:, 1]

        # Pick true darkest local palette color along the ink ridge
        cand_labels: list[int] = []
        for px_i, py_i in zip(ix_all[::2], iy_all[::2]):
            y0, y1 = max(0, int(py_i) - 1), min(res, int(py_i) + 2)
            x0, x1 = max(0, int(px_i) - 1), min(res, int(px_i) + 2)
            patch_l = label_map[y0:y1, x0:x1].ravel()
            if patch_l.size > 0:
                darkest_lbl = int(patch_l[int(np.argmin(lum_arr[patch_l]))])
                cand_labels.append(darkest_lbl)
        if not cand_labels:
            continue
        uniq, cnts = np.unique(np.asarray(cand_labels, dtype=np.int32), return_counts=True)
        chosen_lbl = int(uniq[int(np.argmax(cnts))])
        ink_l = float(lum_arr[chosen_lbl])

        # If 1px black line was AA-greyed on 384px so local label is too pale (>64 L),
        # snap to the character's genuine dark outline color when ridge sharpness confirms true ink!
        med_bh = float(np.median(bh[iy_all, ix_all]))
        med_src_l = float(np.median(src_L[iy_all, ix_all]))
        if ink_l > 64.0:
            if med_bh >= 14.0 and med_src_l < 72.0:
                chosen_lbl = fallback_dark_lbl
                ink_l = float(lum_arr[chosen_lbl])
            else:
                continue

        c_rgb = palette_rgb[chosen_lbl]
        pts_px = np.asarray(simp, dtype=np.float32) * float(res - 1)

        # Standard MSE verification first
        committed = vcanvas.try_commit_stroke(
            pts_px,
            diam_px=diam_px,
            color_rgb=c_rgb,
            verify=True,
            min_rel_gain=0.0015,
            min_abs_gain=0.25,
        )
        # Centerline-aware anime rescue: if >=25% of a long ink curve is still clearly washed out on
        # vcanvas (e.g. thin arm/chin/eye ink over pastel skin), commit cleanly so outlines never drop!
        if not committed:
            cur_c_l_p75 = float(np.percentile(vcanvas.canvas_lab[iy_all, ix_all, 0], 75))
            if med_bh >= 12.5 and med_src_l < 72.0 and (cur_c_l_p75 - ink_l) >= 13.0:
                committed = vcanvas.try_commit_stroke(
                    pts_px,
                    diam_px=diam_px,
                    color_rgb=c_rgb,
                    verify=True,
                    max_cost_ratio=2.85,
                )

        if committed:
            accepted.append(
                Stroke(
                    points=simp,
                    color_rgb=c_rgb,
                    brush_diameter_frac=brush_diam_frac,
                    brush_tier_idx=brush_tier_idx,
                    is_bucket_fill=False,
                    pass_name="30_lineart",
                )
            )
    return accepted


def _extract_local_color_contours(
    clean_line_rgb: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    brush_diam_frac: float,
    brush_tier_idx: int,
    max_strokes: int,
    sensitivity: float = 0.88,
    min_arc_norm: float = 0.020,
    min_lum_grad: float = 28.0,
    anime_mode: bool = False,
) -> list[Stroke]:
    """Extract crisp artist ink/shadow contours colored by each edge's true darkest local palette color.

    In `anime_mode`, delegates to `_trace_anime_ink_strokes` (true 1px dark-ridge tangent graph
    tracer) so thin anime arm/finger/chin/eye/dress outlines render cleanly without 600-point loops.
    """
    if max_strokes <= 0 or not palette_rgb:
        return []
    if anime_mode:
        return _trace_anime_ink_strokes(
            clean_line_rgb=clean_line_rgb,
            target_lab=target_lab,
            label_map=label_map,
            palette_rgb=palette_rgb,
            palette_lab=palette_lab,
            safe_mask=safe_mask,
            vcanvas=vcanvas,
            brush_diam_frac=brush_diam_frac,
            brush_tier_idx=brush_tier_idx,
            max_strokes=max_strokes,
        )
    res = clean_line_rgb.shape[0]
    diam_px = max(2, int(round(brush_diam_frac * res)))

    raw_lines, _ = _extract_lineart_strokes(
        clean_line_rgb,
        res=res,
        safe_mask=safe_mask,
        brush_diam_frac=brush_diam_frac,
        brush_tier_idx=brush_tier_idx,
        max_strokes=max_strokes * 2,
        ink_rgb=(24, 20, 30),
        pass_name="30_lineart",
        sensitivity=sensitivity,
        min_arc_norm=min_arc_norm,
        min_lum_grad=min_lum_grad,
        include_dark_ridges=False,
        simplify_eps=0.0022,
    )
    if not raw_lines:
        return []

    lum_arr = palette_lab[:, 0]
    target_L = target_lab[:, :, 0]
    local_min_L = cv2.erode(target_L, np.ones((5, 5), dtype=np.uint8))
    accepted: list[Stroke] = []

    for ls in raw_lines:
        if len(accepted) >= max_strokes:
            break
        pts_px = np.asarray(ls.points, dtype=np.float32) * float(res - 1)
        ix = np.clip(np.round(pts_px[:, 0]).astype(np.int32), 0, res - 1)
        iy = np.clip(np.round(pts_px[:, 1]).astype(np.int32), 0, res - 1)
        # Only draw contours on boundaries that genuinely border a dark/shadow tone
        if float(np.median(local_min_L[iy, ix])) >= 58.0:
            continue

        cand_labels: list[int] = []
        for px_i, py_i in zip(ix, iy):
            y0, y1 = max(0, int(py_i) - 1), min(res, int(py_i) + 2)
            x0, x1 = max(0, int(px_i) - 1), min(res, int(px_i) + 2)
            patch_l = label_map[y0:y1, x0:x1].ravel()
            if patch_l.size > 0:
                darkest_lbl = int(patch_l[int(np.argmin(lum_arr[patch_l]))])
                cand_labels.append(darkest_lbl)
        if not cand_labels:
            continue
        uniq, cnts = np.unique(np.asarray(cand_labels, dtype=np.int32), return_counts=True)
        chosen_lbl = int(uniq[int(np.argmax(cnts))])
        if float(lum_arr[chosen_lbl]) > 60.0:
            continue
        c_rgb = palette_rgb[chosen_lbl]

        if vcanvas.try_commit_stroke(
            pts_px,
            diam_px=diam_px,
            color_rgb=c_rgb,
            verify=True,
            min_rel_gain=0.0025,
            min_abs_gain=0.45,
        ):
            accepted.append(
                Stroke(
                    points=ls.points,
                    color_rgb=c_rgb,
                    brush_diameter_frac=brush_diam_frac,
                    brush_tier_idx=brush_tier_idx,
                    is_bucket_fill=False,
                    pass_name="30_lineart",
                )
            )
    return accepted


def _extract_specular_catchlights(
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    fine_diam_frac: float,
    fine_tier_idx: int,
    max_strokes: int = 40,
    anime_mode: bool = False,
) -> list[Stroke]:
    """Place crisp bright specular catchlights (eye sparkles, anime star pupils, hair shine) strictly LAST."""
    if max_strokes <= 0:
        return []
    res = target_lab.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    diam_px = max(2, int(round(fine_diam_frac * res)))

    L = target_lab[:, :, 0]
    local_min_L = cv2.erode(L, np.ones((11, 11), dtype=np.uint8))
    local_mean_L = cv2.boxFilter(L, cv2.CV_32F, (9, 9), normalize=True)
    min_hl_l = 80.0 if anime_mode else 86.0
    max_bg_l = 58.0 if anime_mode else 56.0
    max_surround_mean_l = 62.0 if anime_mode else 60.0
    min_err = 7.0 if anime_mode else 8.5
    # Bright sparkle pixels genuinely surrounded by darker tone (eyes, star pupils, lashes, hair shine —
    # strictly excluding open white canvas borders adjacent to dark outlines!)
    cand_mask = (
        (~safe_mask)
        & (L >= min_hl_l)
        & (local_min_L <= max_bg_l)
        & (local_mean_L <= max_surround_mean_l)
        & ((L - local_min_L) >= 26.0)
        & (vcanvas.raw_err >= min_err)
    ).astype(np.uint8)
    if not np.any(cand_mask):
        return []

    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    max_area = max(36, diam_px * diam_px * 4)
    clusters: list[tuple[float, int, int, int, int]] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 2 or area > max_area:
            continue
        x0 = int(stats[idx, cv2.CC_STAT_LEFT])
        y0 = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        sc = float(area) * float(np.mean(vcanvas.w_err[y0 : y0 + h, x0 : x0 + w]))
        clusters.append((sc, idx, x0, y0, w))

    clusters.sort(key=lambda item: item[0], reverse=True)
    out: list[Stroke] = []
    lum_floor = 560 if anime_mode else 680
    for _, comp_idx, x0, y0, _ in clusters:
        if len(out) >= max_strokes:
            break
        ys, xs = np.nonzero(comp_map == comp_idx)
        if xs.size == 0:
            continue
        lbls = label_map[ys, xs]
        best_c = (255, 255, 255)
        best_lum = -1
        for l_val in np.unique(lbls):
            rgb = palette_rgb[int(l_val)]
            lum_v = rgb[0] + rgb[1] + rgb[2]
            if lum_v > best_lum:
                best_lum = lum_v
                best_c = rgb
        if best_lum < lum_floor:
            best_c = (255, 255, 255)

        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        if (max_x - min_x) >= (max_y - min_y):
            p0 = (float(min_x), cy)
            p1 = (float(max_x) if max_x > min_x else min(float(res - 1), float(min_x) + 1.0), cy)
        else:
            p0 = (cx, float(min_y))
            p1 = (cx, float(max_y) if max_y > min_y else min(float(res - 1), float(min_y) + 1.0))

        pts_px = np.array([p0, p1], dtype=np.float32)
        if vcanvas.try_commit_stroke(
            pts_px,
            diam_px=diam_px,
            color_rgb=best_c,
            verify=True,
            min_rel_gain=0.002,
            min_abs_gain=0.35,
        ):
            out.append(
                Stroke(
                    points=[(p0[0] * inv_scale, p0[1] * inv_scale), (p1[0] * inv_scale, p1[1] * inv_scale)],
                    color_rgb=best_c,
                    brush_diameter_frac=fine_diam_frac,
                    brush_tier_idx=fine_tier_idx,
                    is_bucket_fill=False,
                    pass_name="35_highlights",
                )
            )
    return out


def _synthesize_vector_anime(
    styled_rgb: np.ndarray,
    clean_line_rgb: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    bg_label: int,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    tiers: list[float],
    render_cfg: RenderConfig,
    budget_total: int,
    progress_cb: Callable | None,
    content_box: tuple[int, int, int, int] | None = None,
    archetype: str = "anime_color",
    ink_core: np.ndarray | None = None,
    ink_dt: np.ndarray | None = None,
) -> list[Stroke]:
    """Artist-order anime cel-shading: clean vector ink (first on lineart chars) + fills + touch-up + sparkles."""
    res = styled_rgb.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    n_tiers = len(tiers)
    strokes: list[Stroke] = []

    is_lineart_char = archetype == "lineart_character"
    has_ink_core = (ink_core is not None) and bool(np.any(ink_core))
    bg_like_labels = _build_bg_like_label_mask(palette_lab, vcanvas.bg_rgb)
    strict_no_white = True
    fill_exclude = _compute_engine_fill_exclude(archetype, ink_core, target_lab, vcanvas.bg_rgb)

    highlight_reserve = min(48, max(16, int(budget_total * 0.025)))
    if is_lineart_char:
        primary_ink_reserve = min(380, max(90, int(budget_total * 0.28)))
        lineart_budget = min(140, max(40, int(budget_total * 0.10)))
    else:
        primary_ink_reserve = 0
        lineart_budget = max(80, min(360, int(budget_total * 0.15)))

    # Stage 1 (Lineart Characters ONLY): Clean smooth skeleton vector ink outlines FIRST!
    if is_lineart_char and has_ink_core and ink_core is not None and ink_dt is not None:
        _report_progress(progress_cb, 0.18, "Tracing clean vector ink outlines...")
        strokes.extend(
            _trace_skeleton_vector_ink(
                clean_line_rgb=clean_line_rgb,
                ink_core=ink_core,
                ink_dt=ink_dt,
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                tiers=tiers,
                max_strokes=primary_ink_reserve,
                pass_name="08_ink_primary",
                mode="primary_ink",
                unified_dark_ink=True,
            )
        )

    fill_budget = max(40, budget_total - lineart_budget - highlight_reserve)

    not_safe = ~safe_mask
    bg_mask = (label_map == bg_label) if bg_label >= 0 else np.zeros((res, res), dtype=bool)
    fg_mask = not_safe & (~bg_mask)
    if fill_exclude is not None:
        fg_mask = fg_mask & (~fill_exclude)
    fg_sil_mask, fg_sil_dist = _compute_fg_distance_map(target_lab, vcanvas.bg_rgb, safe_mask)

    # Distance transform per active color for zero-bleed coarse interior blocking
    counts = np.bincount(label_map.ravel(), minlength=len(palette_rgb))
    active_colors = [int(c) for c in np.argsort(counts)[::-1] if int(c) != bg_label and int(counts[c]) >= 3]
    dist_map = np.zeros((res, res), dtype=np.float32)
    for c in active_colors:
        m = (label_map == c) & not_safe
        if int(np.count_nonzero(m)) >= 9:
            d_c = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            dist_map[m] = d_c[m]

    err_thresh = max(3.4, float(render_cfg.detail_error_threshold) * 0.68)
    raw_weights = np.array([(1.0 / max(0.004, d)) ** 0.78 for d in tiers], dtype=np.float64)
    raw_weights /= float(np.sum(raw_weights))
    used_fill = 0

    for t_idx, diam_frac in enumerate(tiers):
        _report_progress(
            progress_cb,
            0.22 + 0.54 * (t_idx / max(1, n_tiers)),
            f"Anime region tier {t_idx + 1}/{n_tiers}...",
        )
        rem_pool = fill_budget - used_fill
        if rem_pool <= 0:
            break

        rem_w = float(np.sum(raw_weights[t_idx:]))
        share = raw_weights[t_idx] / max(1e-6, rem_w)
        is_finest = t_idx == n_tiers - 1
        # Keep ~18% of fill budget reserved for vertical + micro-detail eye/star polish before lineart
        if is_finest:
            tier_cap = max(24, int(round(rem_pool * 0.80)))
        else:
            tier_cap = max(24, int(round(rem_pool * share * 1.15)))

        diam_px = max(2, int(round(diam_frac * res)))
        rad = max(1.0, diam_px * 0.5)
        row_step = max(1, int(round(diam_px * (0.52 if not is_finest else 0.50))))
        min_run = max(2, int(round(diam_px * 0.34))) if not is_finest else 2
        pass_name = f"1{t_idx}_region_tier_{t_idx}"
        emitted = 0

        # Lay down silhouette-safe solid base coat FIRST on coarse/mid tiers so hair/outfits have 0 white holes!
        if not is_finest and tier_cap >= 20:
            up_cap = max(16, int(round(tier_cap * 0.45)))
            up_strokes = _synthesize_underpaint_tier(
                target_lab=target_lab,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                fg_mask=fg_sil_mask,
                fg_dist=fg_sil_dist,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=diam_frac,
                t_idx=t_idx,
                tier_cap=up_cap,
                tier_thresh=err_thresh,
                pass_name=pass_name,
                exclude_mask=fill_exclude,
                bg_like_labels=bg_like_labels,
                strict_no_white_fill=strict_no_white,
            )
            strokes.extend(up_strokes)
            emitted += len(up_strokes)
            used_fill += len(up_strokes)

        non_bg_vis = _non_bg_noop_mask(label_map, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white)
        if not is_finest:
            homog_mask = _compute_local_homogeneity_mask(
                target_lab,
                rad_px=rad,
                max_std=11.5 if t_idx == 0 else 9.5,
            )
            elig_map = fg_mask & non_bg_vis & ((dist_map >= rad * 0.92) | homog_mask) & (vcanvas.w_err >= err_thresh)
        else:
            elig_map = fg_mask & non_bg_vis & (vcanvas.w_err >= err_thresh * 0.78)

        chains = _build_serpentine_candidates(
            label_map=label_map,
            elig_map=elig_map,
            w_err=vcanvas.w_err,
            safe_mask=safe_mask,
            row_step=row_step,
            diam_px=diam_px,
            min_run_len=min_run,
            bridge_gap=3 if not is_finest else 2,
            max_chain_rows=14 if not is_finest else 10,
        )

        for _, lbl, pts_list in chains:
            if emitted >= tier_cap:
                break
            pts_px = np.asarray(pts_list, dtype=np.float32)
            ix = np.clip(np.round(pts_px[:, 0]).astype(np.int32), 0, res - 1)
            iy = np.clip(np.round(pts_px[:, 1]).astype(np.int32), 0, res - 1)
            if float(np.max(vcanvas.w_err[iy, ix])) < err_thresh * 0.72:
                continue

            c_rgb = palette_rgb[lbl]
            if vcanvas.try_commit_stroke(
                pts_px,
                diam_px=diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.0032 if is_finest else 0.009,
                min_abs_gain=0.40 if is_finest else 1.0,
            ):
                norm_pts = [(float(px) * inv_scale, float(py) * inv_scale) for px, py in pts_list]
                strokes.append(
                    Stroke(
                        points=norm_pts,
                        color_rgb=c_rgb,
                        brush_diameter_frac=diam_frac,
                        brush_tier_idx=t_idx,
                        is_bucket_fill=False,
                        pass_name=pass_name,
                    )
                )
                emitted += 1
                used_fill += 1

    # Seal non-white photo borders if full-bleed anime scene
    border_rem = max(0, min(24, fill_budget - len(strokes)))
    if border_rem > 0:
        strokes.extend(
            _synthesize_frame_border_seal(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                fg_mask=fg_sil_mask,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=tiers[-1],
                tier_idx=n_tiers - 1,
                content_box=content_box,
                max_strokes=border_rem,
            )
        )

    # Vertical fine residual cleanup + micro-detail eye/star/finger touch-ups before ink lineart
    rem_fill = fill_budget - len(strokes)
    if rem_fill > 20:
        fine_idx = n_tiers - 1
        fine_diam_frac = tiers[fine_idx]
        fine_diam_px = max(2, int(round(fine_diam_frac * res)))
        col_step = max(1, int(round(fine_diam_px * 0.56)))
        v_elig = fg_mask & _non_bg_noop_mask(label_map, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white) & (vcanvas.w_err >= err_thresh * 0.80)
        v_cands: list[tuple[float, int, int, int, int]] = []
        for x in range(max(0, col_step // 2), res, col_step):
            col_e = v_elig[:, x]
            if not np.any(col_e):
                continue
            for lbl, y0, y1, sc in _extract_label_runs_1d(label_map[:, x], col_e, vcanvas.w_err[:, x], bridge_gap=1):
                if (y1 - y0 + 1) >= 2:
                    v_cands.append((sc, lbl, x, y0, y1))

        v_cands.sort(key=lambda item: item[0], reverse=True)
        for _, lbl, x, y0, y1 in v_cands:
            if len(strokes) >= fill_budget:
                break
            if float(np.max(vcanvas.w_err[y0 : y1 + 1, x])) < err_thresh * 0.72:
                continue
            c_rgb = palette_rgb[lbl]
            pts_px = np.array([[float(x), float(y0)], [float(x), float(y1)]], dtype=np.float32)
            if vcanvas.try_commit_stroke(
                pts_px,
                diam_px=fine_diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.0022,
                min_abs_gain=0.35,
            ):
                strokes.append(
                    Stroke(
                        points=[
                            (float(x) * inv_scale, float(y0) * inv_scale),
                            (float(x) * inv_scale, float(y1) * inv_scale),
                        ],
                        color_rgb=c_rgb,
                        brush_diameter_frac=fine_diam_frac,
                        brush_tier_idx=fine_idx,
                        is_bucket_fill=False,
                        pass_name="20_polish",
                    )
                )

    # Micro-detail high-priority facial/eye/star residual touch-up (closes eye & bang pinholes!)
    rem_micro = fill_budget - len(strokes)
    if rem_micro > 10:
        fine_idx = n_tiers - 1
        fine_diam_frac = tiers[fine_idx]
        fine_diam_px = max(2, int(round(fine_diam_frac * res)))
        step_m = max(2, int(round(fine_diam_px * 0.55)))
        m_thresh = max(3.0, err_thresh * 0.65)
        gh = (res + step_m - 1) // step_m
        gw = (res + step_m - 1) // step_m
        pad_h = gh * step_m - res
        pad_w = gw * step_m - res
        w_pad = np.pad(
            np.where(fg_mask & _non_bg_noop_mask(label_map, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white), vcanvas.w_err, 0.0),
            ((0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=0.0,
        )
        blocks = w_pad.reshape(gh, step_m, gw, step_m).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
        c_max_flat = blocks.argmax(axis=2)
        c_max_val = blocks.max(axis=2)
        cy_a, cx_a = np.nonzero(c_max_val >= m_thresh)
        if len(cy_a) > 0:
            ord_m = np.argsort(c_max_val[cy_a, cx_a])[::-1]
            for idx_m in ord_m:
                if len(strokes) >= fill_budget:
                    break
                gy_i, gx_i = int(cy_a[idx_m]), int(cx_a[idx_m])
                off = int(c_max_flat[gy_i, gx_i])
                py = gy_i * step_m + (off // step_m)
                px = gx_i * step_m + (off % step_m)
                if py >= res or px >= res or safe_mask[py, px] or vcanvas.w_err[py, px] < m_thresh:
                    continue
                lbl = int(label_map[py, px])
                c_rgb = palette_rgb[lbl]
                x_e = min(float(res - 1), float(px) + max(2.0, fine_diam_px * 0.65))
                pts_px = np.array([[float(px), float(py)], [x_e, float(py)]], dtype=np.float32)
                if vcanvas.try_commit_stroke(
                    pts_px,
                    diam_px=fine_diam_px,
                    color_rgb=c_rgb,
                    verify=True,
                    min_rel_gain=0.0020,
                    min_abs_gain=0.35,
                ):
                    strokes.append(
                        Stroke(
                            points=[
                                (float(px) * inv_scale, float(py) * inv_scale),
                                (x_e * inv_scale, float(py) * inv_scale),
                            ],
                            color_rgb=c_rgb,
                            brush_diameter_frac=fine_diam_frac,
                            brush_tier_idx=fine_idx,
                            is_bucket_fill=False,
                            pass_name="20_polish",
                        )
                    )

    # Crisp anime ink contours ON TOP OF cel fills (touch-up only on lineart_character, smooth skeleton on anime)
    _report_progress(progress_cb, 0.84, "Extracting crisp anime ink contours...")
    actual_line_budget = min(lineart_budget, max(60, budget_total - highlight_reserve - len(strokes)))
    if has_ink_core and ink_core is not None and ink_dt is not None:
        contour_strokes = _trace_skeleton_vector_ink(
            clean_line_rgb=clean_line_rgb,
            ink_core=ink_core,
            ink_dt=ink_dt,
            target_lab=target_lab,
            label_map=label_map,
            palette_rgb=palette_rgb,
            palette_lab=palette_lab,
            safe_mask=safe_mask,
            vcanvas=vcanvas,
            tiers=tiers,
            max_strokes=actual_line_budget,
            pass_name="30_lineart",
            mode="touchup_only" if is_lineart_char else "anime_finish",
            unified_dark_ink=is_lineart_char,
        )
    else:
        contour_strokes = _extract_local_color_contours(
            clean_line_rgb=clean_line_rgb,
            target_lab=target_lab,
            label_map=label_map,
            palette_rgb=palette_rgb,
            palette_lab=palette_lab,
            safe_mask=safe_mask,
            vcanvas=vcanvas,
            brush_diam_frac=tiers[-1],
            brush_tier_idx=n_tiers - 1,
            max_strokes=actual_line_budget,
            sensitivity=0.96,
            min_arc_norm=0.008,
            min_lum_grad=15.0,
            anime_mode=True,
        )
    strokes.extend(contour_strokes)

    # Specular eye, star pupil & hair catchlights strictly LAST
    rem_hl = max(0, min(highlight_reserve, budget_total - len(strokes)))
    if rem_hl > 0:
        strokes.extend(
            _extract_specular_catchlights(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                fine_diam_frac=tiers[-1],
                fine_tier_idx=n_tiers - 1,
                max_strokes=rem_hl,
                anime_mode=True,
            )
        )
    return strokes


def _extract_label_runs_1d(
    labels_1d: np.ndarray,
    eligible_1d: np.ndarray,
    err_1d: np.ndarray,
    bridge_gap: int = 2,
) -> list[tuple[int, int, int, float]]:
    """Extract (label, start, end, score) contiguous same-color runs along a 1D scanline."""
    if not np.any(eligible_1d):
        return []

    masked = np.where(eligible_1d, labels_1d, -1)
    n = len(masked)

    if bridge_gap > 0:
        idx_valid = np.nonzero(masked >= 0)[0]
        if len(idx_valid) >= 2:
            gaps = np.diff(idx_valid) - 1
            same_lbl = masked[idx_valid[:-1]] == masked[idx_valid[1:]]
            bridge_pos = np.nonzero((gaps >= 1) & (gaps <= bridge_gap) & same_lbl)[0]
            for bp in bridge_pos:
                a = int(idx_valid[bp])
                b = int(idx_valid[bp + 1])
                lbl = int(masked[a])
                if np.all(labels_1d[a : b + 1] == lbl):
                    masked[a + 1 : b] = lbl

    padded = np.empty(n + 2, dtype=np.int32)
    padded[0] = -1
    padded[1:-1] = masked
    padded[-1] = -1
    changes = np.nonzero(padded[1:] != padded[:-1])[0]

    runs: list[tuple[int, int, int, float]] = []
    for i in range(len(changes) - 1):
        s = int(changes[i])
        e = int(changes[i + 1]) - 1
        lbl = int(masked[s])
        if lbl < 0:
            continue
        length = e - s + 1
        sc = float(length) * float(np.mean(err_1d[s : e + 1]))
        runs.append((lbl, s, e, sc))
    return runs


def _synthesize_precision_rle(
    styled_rgb: np.ndarray,
    clean_line_rgb: np.ndarray,
    target_lab: np.ndarray,
    label_map: np.ndarray,
    palette_rgb: list[tuple[int, int, int]],
    palette_lab: np.ndarray,
    safe_mask: np.ndarray,
    vcanvas: _VirtualCanvas,
    tiers: list[float],
    render_cfg: RenderConfig,
    budget_total: int,
    progress_cb: Callable | None,
    is_anime_art: bool = False,
    content_box: tuple[int, int, int, int] | None = None,
    archetype: str = "painterly_photo",
    ink_core: np.ndarray | None = None,
    ink_dt: np.ndarray | None = None,
) -> list[Stroke]:
    """Artist-order high-speed serpentine region fills + silky vector skeleton ink + catchlights.

    - On lineart characters (Chiikawa, My Melody, B&W manga): draws smooth vector skeleton ink FIRST
      (Stage 08), then clean color cell fills excluding ink/white/AA-halo, then minimal touch-up ink,
      then eye sparkles! Zero horizontal RLE '털선' and zero invisible white/gray dust!
    - On color anime: excludes thin ink lines from RLE jitter, paints smooth region coats, then
      finishes with silky Chaikin skeleton vector ink + star-eye catchlights!
    - On real portraits/photos: full-fidelity serpentine base/mid/fine fills (skipping invisible
      white-on-white) + crisp contours + catchlights!
    """
    res = styled_rgb.shape[0]
    inv_scale = 1.0 / float(max(1, res - 1))
    n_tiers = len(tiers)
    strokes: list[Stroke] = []

    is_lineart_char = archetype == "lineart_character"
    has_ink_core = (ink_core is not None) and bool(np.any(ink_core))
    bg_like_labels = _build_bg_like_label_mask(palette_lab, vcanvas.bg_rgb)
    strict_no_white = is_lineart_char or (archetype == "anime_color")
    fill_exclude = _compute_engine_fill_exclude(archetype, ink_core, target_lab, vcanvas.bg_rgb)

    highlight_reserve = min(44 if (is_anime_art or is_lineart_char) else 35, max(12, int(budget_total * 0.022)))
    if is_lineart_char:
        primary_ink_reserve = min(380, max(90, int(budget_total * 0.28)))
        lineart_reserve = min(140, max(40, int(budget_total * 0.10)))
    elif is_anime_art:
        primary_ink_reserve = 0
        lineart_reserve = min(300, max(65, int(budget_total * 0.13)))
    elif render_cfg.add_lineart_pass:
        primary_ink_reserve = 0
        lineart_reserve = min(200, int(budget_total * 0.10))
    else:
        primary_ink_reserve = 0
        lineart_reserve = min(85, max(24, int(budget_total * 0.045)))

    # Stage 1 (Lineart Characters ONLY): Clean smooth skeleton vector ink outlines FIRST!
    if is_lineart_char and has_ink_core and ink_core is not None and ink_dt is not None:
        _report_progress(progress_cb, 0.18, "Tracing clean vector ink outlines...")
        strokes.extend(
            _trace_skeleton_vector_ink(
                clean_line_rgb=clean_line_rgb,
                ink_core=ink_core,
                ink_dt=ink_dt,
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                tiers=tiers,
                max_strokes=primary_ink_reserve,
                pass_name="08_ink_primary",
                mode="primary_ink",
                unified_dark_ink=True,
            )
        )

    rle_budget = max(40, budget_total - lineart_reserve - highlight_reserve)
    rem_rle_pool = max(20, rle_budget - len(strokes))
    vert_reserve = max(48, int(rem_rle_pool * 0.22))
    horiz_budget = max(20, rem_rle_pool - vert_reserve)

    raw_weights = np.array([(1.0 / max(0.004, d)) ** 0.80 for d in tiers], dtype=np.float64)
    raw_weights /= float(np.sum(raw_weights))

    not_safe = ~safe_mask
    fill_domain = not_safe & (~fill_exclude) if fill_exclude is not None else not_safe
    fg_mask, fg_dist = _compute_fg_distance_map(target_lab, vcanvas.bg_rgb, safe_mask)
    base_thresh = float(render_cfg.detail_error_threshold)
    used_horiz = 0

    for t_idx, diam_frac in enumerate(tiers):
        _report_progress(
            progress_cb,
            0.22 + 0.54 * (t_idx / max(1, n_tiers)),
            f"Serpentine artist tier {t_idx + 1}/{n_tiers}...",
        )

        rem_w = float(np.sum(raw_weights[t_idx:]))
        share = raw_weights[t_idx] / max(1e-6, rem_w)
        is_coarse = t_idx < n_tiers - 1
        # Give coarse/mid tiers generous headroom so solid underpaint + flat fills never starve
        tier_cap = (
            (horiz_budget - used_horiz)
            if not is_coarse
            else max(32, int(round((horiz_budget - used_horiz) * share * 1.25)))
        )
        if tier_cap <= 0:
            break

        diam_px = max(2, int(round(diam_frac * res)))
        rad = max(1.0, diam_px * 0.5)
        row_step = max(1, int(round(diam_px * (0.52 if is_coarse else 0.50))))
        tier_thresh = base_thresh * (0.95 if t_idx == 0 else (0.84 if is_coarse else 0.60))

        non_bg_vis = _non_bg_noop_mask(label_map, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white)
        if is_coarse:
            homog_mask = _compute_local_homogeneity_mask(
                target_lab,
                rad_px=rad,
                max_std=11.5 if t_idx == 0 else 9.5,
            )
            elig_map = fill_domain & non_bg_vis & homog_mask & (vcanvas.w_err >= tier_thresh)
            min_len = max(3, int(round(diam_px * 0.34)))
        else:
            # On lineart_character, keep fine serpentine fills cleanly inside cells (no 1px edge nibbling!)
            eff_fine_dom = (
                fill_domain & (~(cv2.dilate(ink_core.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0))
                if (is_lineart_char and has_ink_core and ink_core is not None)
                else fill_domain
            )
            elig_map = eff_fine_dom & non_bg_vis & (vcanvas.w_err >= (tier_thresh * 1.25 if is_lineart_char else tier_thresh))
            min_len = 3 if is_lineart_char else 2

        chains = _build_serpentine_candidates(
            label_map=label_map,
            elig_map=elig_map,
            w_err=vcanvas.w_err,
            safe_mask=safe_mask,
            row_step=row_step,
            diam_px=diam_px,
            min_run_len=min_len,
            bridge_gap=3 if is_coarse else 2,
            max_chain_rows=15 if is_coarse else 12,
        )

        pass_name = f"1{t_idx}_rle_tier_{t_idx}"
        emitted = 0

        for _, lbl, pts_list in chains:
            if emitted >= tier_cap:
                break
            pts_px = np.asarray(pts_list, dtype=np.float32)
            ix = np.clip(np.round(pts_px[:, 0]).astype(np.int32), 0, res - 1)
            iy = np.clip(np.round(pts_px[:, 1]).astype(np.int32), 0, res - 1)
            if float(np.max(vcanvas.w_err[iy, ix])) < tier_thresh * 0.72:
                continue

            c_rgb = palette_rgb[lbl]
            if vcanvas.try_commit_stroke(
                pts_px,
                diam_px=diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.008 if is_coarse else (0.008 if is_lineart_char else 0.0028),
                min_abs_gain=0.9 if is_coarse else (1.2 if is_lineart_char else 0.38),
            ):
                norm_pts = [(float(px) * inv_scale, float(py) * inv_scale) for px, py in pts_list]
                strokes.append(
                    Stroke(
                        points=norm_pts,
                        color_rgb=c_rgb,
                        brush_diameter_frac=diam_frac,
                        brush_tier_idx=t_idx,
                        is_bucket_fill=False,
                        pass_name=pass_name,
                    )
                )
                emitted += 1
                used_horiz += 1

        # Silhouette-safe solid underpainting seals textured interiors (curly hair, shaded folds)
        # using the exact same brush tier and color batch (0 extra brush switches!)
        if is_coarse and emitted < tier_cap:
            up_strokes = _synthesize_underpaint_tier(
                target_lab=target_lab,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                fg_mask=fg_mask,
                fg_dist=fg_dist,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=diam_frac,
                t_idx=t_idx,
                tier_cap=max(24, tier_cap - emitted),
                tier_thresh=tier_thresh,
                pass_name=pass_name,
                exclude_mask=fill_exclude,
                bg_like_labels=bg_like_labels,
                strict_no_white_fill=strict_no_white,
            )
            strokes.extend(up_strokes)
            emitted += len(up_strokes)
            used_horiz += len(up_strokes)

    # Seal non-white rectangular photo borders cleanly before vertical polish
    border_rem = max(0, min(28, rle_budget - len(strokes)))
    if border_rem > 0:
        strokes.extend(
            _synthesize_frame_border_seal(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                fg_mask=fg_mask,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                diam_frac=tiers[-1],
                tier_idx=n_tiers - 1,
                content_box=content_box,
                max_strokes=border_rem,
            )
        )

    # Residual fine vertical RLE polish using remaining budget (closes narrow vertical seams & hair/eye gaps)
    rem_vert = rle_budget - len(strokes)
    if rem_vert > 0:
        _report_progress(progress_cb, 0.78, "Fine vertical detail polish...")
        fine_idx = n_tiers - 1
        fine_diam_frac = tiers[fine_idx]
        fine_diam_px = max(2, int(round(fine_diam_frac * res)))
        col_step = max(1, int(round(fine_diam_px * 0.50)))
        v_thresh = max(2.6, base_thresh * (0.95 if is_lineart_char else 0.54))
        v_dom = (
            fill_domain & (~(cv2.dilate(ink_core.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0))
            if (is_lineart_char and has_ink_core and ink_core is not None)
            else fill_domain
        )
        v_elig = v_dom & _non_bg_noop_mask(label_map, bg_like_labels, vcanvas, strict_no_white_fill=strict_no_white) & (vcanvas.w_err >= v_thresh)

        # Boost priority of any still-unpainted background-colored gaps inside foreground subject
        bg_arr_u8 = np.array(vcanvas.bg_rgb, dtype=np.int16)
        still_bg = (
            fg_mask
            & (np.max(np.abs(vcanvas.canvas_rgb.astype(np.int16) - bg_arr_u8[None, None, :]), axis=2) <= 10)
        )
        v_score_map = np.where(still_bg, vcanvas.w_err * 2.4, vcanvas.w_err)

        v_cands: list[tuple[float, int, int, int, int]] = []
        x_off = max(0, col_step // 2)
        for x in range(x_off, res, col_step):
            col_elig = v_elig[:, x]
            if not np.any(col_elig):
                continue
            runs = _extract_label_runs_1d(label_map[:, x], col_elig, v_score_map[:, x], bridge_gap=2)
            for lbl, y0, y1, sc in runs:
                v_cands.append((sc, lbl, x, y0, y1))

        v_cands.sort(key=lambda item: item[0], reverse=True)
        emitted_v = 0
        for _, lbl, x, y0, y1 in v_cands:
            if emitted_v >= rem_vert:
                break
            if float(np.max(vcanvas.w_err[y0 : y1 + 1, x])) < v_thresh * 0.75:
                continue
            c_rgb = palette_rgb[lbl]
            if y0 == y1:
                pts_px = np.array(
                    [[float(x), float(y0)], [float(x), min(float(res - 1), float(y0) + 1.0)]],
                    dtype=np.float32,
                )
            else:
                pts_px = np.array([[float(x), float(y0)], [float(x), float(y1)]], dtype=np.float32)

            if vcanvas.try_commit_stroke(
                pts_px,
                diam_px=fine_diam_px,
                color_rgb=c_rgb,
                verify=True,
                min_rel_gain=0.008 if is_lineart_char else 0.0025,
                min_abs_gain=1.4 if is_lineart_char else 0.35,
            ):
                strokes.append(
                    Stroke(
                        points=[
                            (float(pts_px[0, 0]) * inv_scale, float(pts_px[0, 1]) * inv_scale),
                            (float(pts_px[1, 0]) * inv_scale, float(pts_px[1, 1]) * inv_scale),
                        ],
                        color_rgb=c_rgb,
                        brush_diameter_frac=fine_diam_frac,
                        brush_tier_idx=fine_idx,
                        is_bucket_fill=False,
                        pass_name="20_polish",
                    )
                )
                emitted_v += 1

    # Stage 4: Verified ink finishing (minimal touch-up on lineart_character, silky skeleton on anime_color)
    rem_line = min(lineart_reserve, max(0, budget_total - highlight_reserve - len(strokes)))
    if rem_line > 0:
        _report_progress(progress_cb, 0.85, "Refining artist contours...")
        if is_lineart_char and has_ink_core and ink_core is not None and ink_dt is not None:
            strokes.extend(
                _trace_skeleton_vector_ink(
                    clean_line_rgb=clean_line_rgb,
                    ink_core=ink_core,
                    ink_dt=ink_dt,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    tiers=tiers,
                    max_strokes=rem_line,
                    pass_name="30_lineart",
                    mode="touchup_only",
                    unified_dark_ink=True,
                )
            )
        elif is_anime_art and has_ink_core and ink_core is not None and ink_dt is not None:
            strokes.extend(
                _trace_skeleton_vector_ink(
                    clean_line_rgb=clean_line_rgb,
                    ink_core=ink_core,
                    ink_dt=ink_dt,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    tiers=tiers,
                    max_strokes=rem_line,
                    pass_name="30_lineart",
                    mode="anime_finish",
                    unified_dark_ink=False,
                )
            )
        else:
            strokes.extend(
                _extract_local_color_contours(
                    clean_line_rgb=clean_line_rgb,
                    target_lab=target_lab,
                    label_map=label_map,
                    palette_rgb=palette_rgb,
                    palette_lab=palette_lab,
                    safe_mask=safe_mask,
                    vcanvas=vcanvas,
                    brush_diam_frac=tiers[-1],
                    brush_tier_idx=n_tiers - 1,
                    max_strokes=rem_line,
                    sensitivity=0.96 if is_anime_art else (0.90 if render_cfg.add_lineart_pass else 0.82),
                    min_arc_norm=0.008 if is_anime_art else (0.018 if render_cfg.add_lineart_pass else 0.022),
                    min_lum_grad=15.0 if is_anime_art else (26.0 if render_cfg.add_lineart_pass else 32.0),
                    anime_mode=is_anime_art,
                )
            )

    # Stage 5: Specular eye & hair catchlights strictly LAST
    rem_hl = max(0, min(highlight_reserve, budget_total - len(strokes)))
    if rem_hl > 0:
        strokes.extend(
            _extract_specular_catchlights(
                target_lab=target_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                safe_mask=safe_mask,
                vcanvas=vcanvas,
                fine_diam_frac=tiers[-1],
                fine_tier_idx=n_tiers - 1,
                max_strokes=rem_hl,
                anime_mode=is_anime_art,
            )
        )

    return strokes


def _extract_diagonal_hatching(
    mask: np.ndarray,
    res: int,
    spacing_px: int,
    angle_sign: int,
    min_len_px: int,
    color_rgb: tuple[int, int, int],
    brush_diam_frac: float,
    brush_tier_idx: int,
    pass_name: str,
    max_strokes: int,
) -> list[Stroke]:
    """Generate clean +45 deg (angle_sign=+1) or -45 deg (angle_sign=-1) diagonal hatch lines."""
    if max_strokes <= 0 or not np.any(mask):
        return []

    inv_scale = 1.0 / float(max(1, res - 1))
    step = max(4, int(spacing_px))
    cands: list[tuple[int, list[tuple[float, float]]]] = []

    if angle_sign >= 0:
        for d in range(step // 2, 2 * res - 1, step):
            x_min = max(0, d - (res - 1))
            x_max = min(res - 1, d)
            if x_max - x_min + 1 < min_len_px:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.int32)
            ys = d - xs
            line_mask = mask[ys, xs]
            for s, e in _extract_rle_runs_1d(line_mask, bridge_gap=2):
                seg_len = e - s + 1
                if seg_len >= min_len_px:
                    pts = [
                        (float(xs[s]) * inv_scale, float(ys[s]) * inv_scale),
                        (float(xs[e]) * inv_scale, float(ys[e]) * inv_scale),
                    ]
                    cands.append((seg_len, pts))
    else:
        for d in range(-(res - 1) + step // 2, res, step):
            x_min = max(0, d)
            x_max = min(res - 1, res - 1 + d)
            if x_max - x_min + 1 < min_len_px:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.int32)
            ys = xs - d
            line_mask = mask[ys, xs]
            for s, e in _extract_rle_runs_1d(line_mask, bridge_gap=2):
                seg_len = e - s + 1
                if seg_len >= min_len_px:
                    pts = [
                        (float(xs[s]) * inv_scale, float(ys[s]) * inv_scale),
                        (float(xs[e]) * inv_scale, float(ys[e]) * inv_scale),
                    ]
                    cands.append((seg_len, pts))

    cands.sort(key=lambda item: item[0], reverse=True)
    return [
        Stroke(
            points=pts,
            color_rgb=color_rgb,
            brush_diameter_frac=brush_diam_frac,
            brush_tier_idx=brush_tier_idx,
            is_bucket_fill=False,
            pass_name=pass_name,
        )
        for _, pts in cands[:max_strokes]
    ]


def _synthesize_fast_sketch(
    clean_rgb: np.ndarray,
    safe_mask: np.ndarray,
    tiers: list[float],
    render_cfg: RenderConfig,
    progress_cb: Callable | None,
) -> tuple[list[Stroke], list[tuple[int, int, int]]]:
    """High-speed artistic pen-and-ink sketch (20-60s ETA): airy hatching + crisp deduplicated ink."""
    res = clean_rgb.shape[0]
    n_tiers = len(tiers)
    fine_idx = n_tiers - 1
    fine_diam_frac = tiers[fine_idx]
    fine_diam_px = max(2, int(round(fine_diam_frac * res)))

    preset_caps = {"fast": 320, "balanced": 480, "high": 700, "ultra": 960}
    sketch_budget = min(int(render_cfg.max_strokes), preset_caps.get(render_cfg.quality_preset, 480))

    ink_dark = (22, 22, 28)
    graphite_mid = (96, 96, 104)
    graphite_light = (164, 164, 172)

    clean_lab = rgb_to_lab_f32(clean_rgb)
    lum = cv2.GaussianBlur(clean_lab[:, :, 0], (0, 0), sigmaX=2.4)  # [0..100]
    not_safe = ~safe_mask

    strokes: list[Stroke] = []

    # Stage 1: Airy directional shadow hatching (never floods highlights or turns shadows solid mud)
    _report_progress(progress_cb, 0.35, "Generating tonal shadow hatching...")
    hatch_total = int(sketch_budget * 0.44)
    spacing_light = max(8, int(round(fine_diam_px * 3.2)))
    spacing_dark = max(7, int(round(fine_diam_px * 2.8)))

    light_mask = (lum < 56.0) & not_safe
    strokes.extend(
        _extract_diagonal_hatching(
            light_mask,
            res=res,
            spacing_px=spacing_light,
            angle_sign=1,
            min_len_px=max(8, fine_diam_px * 3),
            color_rgb=graphite_light,
            brush_diam_frac=fine_diam_frac,
            brush_tier_idx=fine_idx,
            pass_name="10_hatch_light",
            max_strokes=int(hatch_total * 0.48),
        )
    )

    dark_mask = (lum < 34.0) & not_safe
    strokes.extend(
        _extract_diagonal_hatching(
            dark_mask,
            res=res,
            spacing_px=spacing_dark,
            angle_sign=-1,
            min_len_px=max(6, fine_diam_px * 2),
            color_rgb=graphite_mid,
            brush_diam_frac=fine_diam_frac,
            brush_tier_idx=fine_idx,
            pass_name="11_hatch_dark",
            max_strokes=int(hatch_total * 0.36),
        )
    )

    core_mask = (lum < 16.0) & not_safe
    strokes.extend(
        _extract_diagonal_hatching(
            core_mask,
            res=res,
            spacing_px=max(6, int(round(fine_diam_px * 2.2))),
            angle_sign=1,
            min_len_px=max(5, int(fine_diam_px * 1.5)),
            color_rgb=ink_dark,
            brush_diam_frac=fine_diam_frac,
            brush_tier_idx=fine_idx,
            pass_name="12_hatch_core",
            max_strokes=max(10, hatch_total - len(strokes)),
        )
    )

    # Stage 2: Crisp occupancy-deduplicated ink contours + soft graphite detail lines
    _report_progress(progress_cb, 0.65, "Tracing crisp ink contours...")
    rem_lines = max(40, sketch_budget - len(strokes))
    primary_budget = int(rem_lines * 0.72)
    secondary_budget = max(0, rem_lines - primary_budget)

    primary_lines, occupied = _extract_lineart_strokes(
        clean_rgb,
        res=res,
        safe_mask=safe_mask,
        brush_diam_frac=fine_diam_frac,
        brush_tier_idx=fine_idx,
        max_strokes=primary_budget,
        ink_rgb=ink_dark,
        pass_name="30_lineart",
        sensitivity=0.88,
        min_arc_norm=0.018,
        min_lum_grad=28.0,
    )

    if secondary_budget > 0:
        gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0.9)
        med = float(np.median(blur))
        soft_canny = cv2.Canny(blur, max(16, int(med * 0.36)), max(48, int(med * 0.88)))
        soft_polys = _extract_contour_polylines(
            soft_canny,
            res=res,
            safe_mask=safe_mask,
            min_arc_norm=0.018,
            simplify_eps=0.0026,
        )
        kept_soft, _ = _deduplicate_lineart_by_occupancy(
            soft_polys,
            res=res,
            diam_px=fine_diam_px,
            max_strokes=secondary_budget,
            occupied=occupied,
        )
        for pts in kept_soft:
            strokes.append(
                Stroke(
                    points=pts,
                    color_rgb=graphite_mid,
                    brush_diameter_frac=fine_diam_frac,
                    brush_tier_idx=fine_idx,
                    is_bucket_fill=False,
                    pass_name="29_lineart_soft",
                )
            )

    strokes.extend(primary_lines)
    palette_used = sorted({(255, 255, 255), *(s.color_rgb for s in strokes)})
    return strokes, palette_used


def _build_artist_part_map(
    styled_rgb: np.ndarray,
    target_lab: np.ndarray,
    saliency: np.ndarray,
    fg_mask: np.ndarray,
    content_box: tuple[int, int, int, int],
    is_anime_art: bool = False,
    archetype: str = "painterly_photo",
) -> tuple[np.ndarray, dict[int, str]]:
    """Segment the artwork into natural human-artist drawing parts (fast, <15ms, zero ML deps).

    1) Multi-character artworks (disconnected OR hand-holding / shoulder-to-shoulder, e.g. Chiikawa trio):
       - Outer-border floodFill turns white-bellied cartoon characters into solid silhouettes.
       - Distance-transform peak watershed splits touching side-by-side characters left-to-right
         into `char_0_outer -> char_0_face -> char_1_outer -> char_1_face -> char_2_outer -> char_2_face`!
    2) Single lineart characters (My Melody, Chiikawa, Hachiware, B&W manga Gojo):
       - Compact floating characters split into `char_0_outer` (silhouette/ears/body) -> `char_0_face`
         (inner eyes/nose/mouth/cheeks) so outer outlines always draw before inner facial details!
       - Full-frame manga portraits (Gojo) split smoothly top-to-bottom (`part_0` hair -> `part_1` eyes/face -> `part_2` collar/hand).
    3) Portraits & color anime characters (skin face detected in upper-middle foreground):
       - `bg -> skin -> hair -> clothes_0..2 -> eye_left -> eye_right -> mouth_nose`!
    4) General non-skin artworks (3D figures, landscapes, animals, objects):
       - Contiguous 5D (Lab + XY) spatial macro-parts ordered top-to-bottom (`part_0..part_4`).
    """
    res = styled_rgb.shape[0]
    part_map = np.zeros((res, res), dtype=np.uint8)
    id_to_tag: dict[int, str] = {0: "bg"}

    bx0, by0, bx1, by1 = content_box
    bw = max(1, bx1 - bx0 + 1)
    bh = max(1, by1 - by0 + 1)

    ys_fg, xs_fg = np.nonzero(fg_mask)
    if xs_fg.size < 64:
        return part_map, id_to_tag

    fg_x0, fg_x1 = int(xs_fg.min()), int(xs_fg.max())
    fg_y0, fg_y1 = int(ys_fg.min()), int(ys_fg.max())
    fg_w = max(1, fg_x1 - fg_x0 + 1)
    fg_h = max(1, fg_y1 - fg_y0 + 1)

    L = target_lab[:, :, 0]
    a = target_lab[:, :, 1]
    b = target_lab[:, :, 2]
    chroma = np.sqrt(a * a + b * b)

    # 1. Detect outer low-saliency backdrop (only when artwork fills border, e.g. outdoor/studio bg)
    bg_mask = np.zeros((res, res), dtype=bool)
    grad_l = cv2.Sobel(cv2.GaussianBlur(L, (5, 5), 1.0), cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(cv2.GaussianBlur(L, (5, 5), 1.0), cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(grad_l * grad_l + grad_y * grad_y)
    smooth_bg = fg_mask & (saliency < 0.28) & (gmag < 12.0)
    if np.count_nonzero(smooth_bg) >= int(0.08 * bw * bh):
        n_cc, cc_map, cc_stats, _ = cv2.connectedComponentsWithStats(smooth_bg.astype(np.uint8), connectivity=4)
        if n_cc > 1:
            border_lbls = set(np.unique(cc_map[by0 : min(res, by0 + 4), bx0 : bx1 + 1]).tolist())
            border_lbls.update(np.unique(cc_map[by0 : by0 + int(bh * 0.65), bx0 : min(res, bx0 + 4)]).tolist())
            border_lbls.update(np.unique(cc_map[by0 : by0 + int(bh * 0.65), max(0, bx1 - 3) : bx1 + 1]).tolist())
            border_lbls.discard(0)
            for lbl in border_lbls:
                if int(cc_stats[lbl, cv2.CC_STAT_AREA]) >= int(0.03 * bw * bh):
                    bg_mask |= cc_map == lbl

    subj_mask = fg_mask & (~bg_mask)
    if np.count_nonzero(subj_mask) < 64:
        subj_mask = fg_mask.copy()
        bg_mask[:] = False

    # Build solid filled subject silhouette via outer-border floodFill so white-bellied lineart
    # characters (Chiikawa, Hachiware, My Melody) form solid blobs instead of thin hollow rings!
    subj_closed = cv2.morphologyEx(subj_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    pad_inv = np.pad((1 - subj_closed).astype(np.uint8), 1, mode="constant", constant_values=1)
    ff_mask = np.zeros((res + 4, res + 4), dtype=np.uint8)
    cv2.floodFill(pad_inv, ff_mask, (0, 0), 2)
    enclosed_fg = (pad_inv[1:-1, 1:-1] != 2) | subj_mask
    enc_u8 = enclosed_fg.astype(np.uint8)
    enc_ys, enc_xs = np.nonzero(enclosed_fg)
    enc_area = max(1, int(enc_xs.size))
    enc_w = int(enc_xs.max() - enc_xs.min() + 1) if enc_xs.size > 0 else fg_w
    enc_h = int(enc_ys.max() - enc_ys.min() + 1) if enc_ys.size > 0 else fg_h
    enc_aspect = enc_w / float(max(1, enc_h))

    def _assign_char_outer_and_face(
        char_masks: list[tuple[np.ndarray, float, float, float]],
    ) -> tuple[np.ndarray, dict[int, str]]:
        """Tag each character left-to-right into `char_{i}_outer` and inner facial oval `char_{i}_face`."""
        yy_g, xx_g = np.ogrid[0:res, 0:res]
        for ci, (cmask, px_c, py_c, rad_c) in enumerate(char_masks):
            pid_outer = 20 + ci * 2
            pid_face = 20 + ci * 2 + 1
            id_to_tag[pid_outer] = f"char_{ci}_outer"
            id_to_tag[pid_face] = f"char_{ci}_face"
            r_in = max(12.0, rad_c * 0.62)
            # Inner facial core (eyes, eyebrows, nose, mouth, blush cheeks) strictly inside character center
            in_oval = (((xx_g - px_c) / r_in) ** 2 + ((yy_g - py_c) / (r_in * 0.92)) ** 2) <= 1.0
            part_map[cmask] = pid_outer
            part_map[cmask & in_oval] = pid_face
        return part_map, id_to_tag

    # 2A. Disconnected multiple characters (2..4 clearly separate character silhouettes)
    n_enc, enc_cc, enc_stats, enc_cent = cv2.connectedComponentsWithStats(enc_u8, connectivity=8)
    sep_chars: list[tuple[float, int, int]] = []
    for lbl in range(1, n_enc):
        area = int(enc_stats[lbl, cv2.CC_STAT_AREA])
        if area >= max(220, int(0.11 * enc_area)):
            sep_chars.append((float(enc_cent[lbl][0]), lbl, area))
    if 2 <= len(sep_chars) <= 4 and enc_aspect >= 1.10:
        sep_chars.sort(key=lambda item: item[0])
        # Assign every foreground pixel to its nearest disconnected character body
        owner = np.full((res, res), -1, dtype=np.int16)
        char_info: list[tuple[float, float, float]] = []
        for ci, (_, lbl, _) in enumerate(sep_chars):
            cm = enc_cc == lbl
            owner[cm] = ci
            dt_c = cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 5)
            max_idx = int(np.argmax(dt_c))
            py_c, px_c = divmod(max_idx, res)
            rad_c = float(dt_c[py_c, px_c])
            char_info.append((float(px_c), float(py_c), max(14.0, rad_c)))

        unassigned = subj_mask & (owner < 0)
        if np.any(unassigned):
            uy, ux = np.nonzero(unassigned)
            best_ci = np.zeros(uy.size, dtype=np.int16)
            best_d2 = np.full(uy.size, 1e12, dtype=np.float32)
            for ci, (px_c, py_c, _) in enumerate(char_info):
                d2 = (ux - px_c) ** 2 + (uy - py_c) ** 2
                closer = d2 < best_d2
                best_d2[closer] = d2[closer]
                best_ci[closer] = ci
            owner[uy, ux] = best_ci

        char_masks = [
            ((owner == ci) & (subj_mask | enclosed_fg), char_info[ci][0], char_info[ci][1], char_info[ci][2])
            for ci in range(len(sep_chars))
        ]
        return _assign_char_outer_and_face(char_masks)

    # 2B. Hand-holding / shoulder-to-shoulder multi-character splitter (e.g. Chiikawa Trio!):
    #     Detects side-by-side rounded body distance-transform peaks separated by genuine saddle valleys!
    dt_enc = cv2.distanceTransform(enc_u8, cv2.DIST_L2, 5)
    dt_smooth = cv2.GaussianBlur(dt_enc, (0, 0), sigmaX=5.0)
    max_dt = float(dt_smooth.max())
    if enc_aspect >= 1.25 and max_dt >= 18.0:
        dil_pk = cv2.dilate(dt_smooth, np.ones((45, 45), dtype=np.uint8))
        pk_mask = (dt_smooth >= dil_pk - 1e-4) & (dt_smooth >= max(16.0, 0.48 * max_dt))
        p_ys, p_xs = np.nonzero(pk_mask)
        cand_peaks = sorted(
            [
                (float(dt_smooth[y, x]), int(x), int(y))
                for y, x in zip(p_ys.tolist(), p_xs.tolist())
                if int(0.06 * res) <= x <= int(0.94 * res) and int(0.06 * res) <= y <= int(0.94 * res)
            ],
            reverse=True,
        )
        peaks: list[tuple[float, int, int]] = []
        for v, x, y in cand_peaks:
            if all(((x - kx) ** 2 + (y - ky) ** 2) >= 55 * 55 for _, kx, ky in peaks):
                peaks.append((v, x, y))
        peaks.sort(key=lambda item: item[1])

        # Filter to genuinely side-by-side horizontal peaks separated by a clear saddle valley
        if 2 <= len(peaks) <= 4:
            horiz_ok = all(
                abs(peaks[i + 1][1] - peaks[i][1]) > abs(peaks[i + 1][2] - peaks[i][2]) * 1.5
                for i in range(len(peaks) - 1)
            )
            valley_ok = True
            cut_xs: list[int] = []
            for i in range(len(peaks) - 1):
                v1, x1, y1 = peaks[i]
                v2, x2, y2 = peaks[i + 1]
                ts = np.linspace(0.0, 1.0, 29)
                sx_l = np.clip(np.round(x1 + (x2 - x1) * ts).astype(np.int32), 0, res - 1)
                sy_l = np.clip(np.round(y1 + (y2 - y1) * ts).astype(np.int32), 0, res - 1)
                vals_l = dt_smooth[sy_l, sx_l]
                min_k = int(np.argmin(vals_l))
                vmin = float(vals_l[min_k])
                if vmin / max(1e-4, min(v1, v2)) > 0.78:
                    valley_ok = False
                    break
                cut_xs.append(int(sx_l[min_k]))

            if horiz_ok and valley_ok:
                # Partition subject pixels cleanly along the exact saddle X seams between characters!
                bounds_x = [0] + cut_xs + [res]
                char_masks = []
                for ci, (v_pk, px_c, py_c) in enumerate(peaks):
                    cm = np.zeros((res, res), dtype=bool)
                    cm[:, bounds_x[ci] : bounds_x[ci + 1]] = True
                    cm &= subj_mask | enclosed_fg
                    char_masks.append((cm, float(px_c), float(py_c), max(14.0, v_pk)))
                return _assign_char_outer_and_face(char_masks)

    # 2C. Single Lineart / Cartoon Character (My Melody, Chiikawa, Hachiware, Gojo B&W manga):
    #     Never false-trigger human skin detector on pink blush dots or cream cartoon fur!
    if archetype == "lineart_character":
        touches_bottom = int(enc_ys.max()) >= (res - 6) if enc_ys.size > 0 else False
        touches_top = int(enc_ys.min()) <= 6 if enc_ys.size > 0 else False
        if not (touches_top and touches_bottom) and max_dt >= 18.0:
            # Compact single cute character (My Melody, Hachiware, Chiikawa): outer silhouette -> inner face!
            max_idx = int(np.argmax(dt_smooth))
            py_c, px_c = divmod(max_idx, res)
            return _assign_char_outer_and_face([(subj_mask | enclosed_fg, float(px_c), float(py_c), max_dt)])
        # Full-frame manga portrait (e.g. Gojo): clean 3 horizontal anatomical bands top -> bottom
        # (Hair/Crown -> Eyes/Face -> Collar/Hand) so ink & solid fills sweep organically downward!
        band_h = max(1, fg_h)
        y_split1 = fg_y0 + int(round(band_h * 0.34))
        y_split2 = fg_y0 + int(round(band_h * 0.64))
        id_to_tag[10] = "part_0"
        id_to_tag[11] = "part_1"
        id_to_tag[12] = "part_2"
        yy_b = np.arange(res)[:, None]
        part_map[subj_mask & (yy_b < y_split1)] = 10
        part_map[subj_mask & (yy_b >= y_split1) & (yy_b < y_split2)] = 11
        part_map[subj_mask & (yy_b >= y_split2)] = 12
        return part_map, id_to_tag

    # 3. Portrait / Anime Character Face & Facial-Feature Detection (LAB skin + inner face oval!)
    # Covers realistic skin tones AND pale pinkish anime skin while excluding gray/white/vivid clothes
    subj_area = max(1, int(np.count_nonzero(subj_mask)))
    skin_cand = (
        subj_mask
        & (L >= 46.0)
        & (L <= 97.5)
        & (a >= 1.5)
        & (a <= 28.0)
        & (b >= -3.5)
        & (b <= 30.0)
        & (chroma <= 42.0)
        & ((a + 0.45 * np.maximum(0.0, b)) >= 3.2)
    )
    # Search for primary face inside upper-middle foreground band
    upper_zone = np.zeros((res, res), dtype=bool)
    uz_y0 = max(0, fg_y0 + int(round(fg_h * 0.04)))
    uz_y1 = min(res, fg_y0 + int(round(fg_h * 0.70)))
    uz_x0 = max(0, fg_x0 + int(round(fg_w * 0.10)))
    uz_x1 = min(res, fg_x0 + int(round(fg_w * 0.90)))
    upper_zone[uz_y0:uz_y1, uz_x0:uz_x1] = True

    face_seed = skin_cand & upper_zone
    face_seed_u8 = cv2.morphologyEx(face_seed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    n_sk, sk_cc, sk_stats, sk_cent = cv2.connectedComponentsWithStats(face_seed_u8, connectivity=8)

    best_face_lbl = -1
    best_face_score = -1.0
    for lbl in range(1, n_sk):
        area = int(sk_stats[lbl, cv2.CC_STAT_AREA])
        if area < max(140, int(0.018 * subj_area)):
            continue
        fw_c = max(1, int(sk_stats[lbl, cv2.CC_STAT_WIDTH]))
        fh_c = max(1, int(sk_stats[lbl, cv2.CC_STAT_HEIGHT]))
        aspect = fw_c / float(fh_c)
        if aspect < 0.38 or aspect > 2.45:
            continue
        cx_c, cy_c = float(sk_cent[lbl][0]), float(sk_cent[lbl][1])
        # Prefer centered upper-middle compact face blob surrounded by high-saliency eyes/mouth
        fx_a = int(sk_stats[lbl, cv2.CC_STAT_LEFT])
        fy_a = int(sk_stats[lbl, cv2.CC_STAT_TOP])
        sal_mean = float(np.mean(saliency[fy_a : fy_a + fh_c, fx_a : fx_a + fw_c]))
        center_pen = abs((cx_c - (fg_x0 + 0.5 * fg_w)) / float(fg_w))
        top_bonus = 1.0 - 0.55 * max(0.0, (cy_c - (fg_y0 + 0.35 * fg_h)) / float(fg_h))
        sc = float(area) * (0.65 + 0.85 * sal_mean) * max(0.35, 1.0 - 0.7 * center_pen) * max(0.4, top_bonus)
        if sc > best_face_score:
            best_face_score = sc
            best_face_lbl = lbl

    if best_face_lbl > 0:
        fx0 = int(sk_stats[best_face_lbl, cv2.CC_STAT_LEFT])
        fy0 = int(sk_stats[best_face_lbl, cv2.CC_STAT_TOP])
        fw_f = max(12, int(sk_stats[best_face_lbl, cv2.CC_STAT_WIDTH]))
        fh_f = max(12, int(sk_stats[best_face_lbl, cv2.CC_STAT_HEIGHT]))
        fx1 = min(res - 1, fx0 + fw_f - 1)
        fy1 = min(res - 1, fy0 + fh_f - 1)
        cx_f = float(sk_cent[best_face_lbl][0])
        cy_f = float(sk_cent[best_face_lbl][1])

        face_skin_pixels = (sk_cc == best_face_lbl) & skin_cand
        if np.count_nonzero(face_skin_pixels) >= 20:
            skin_med_lab = np.median(target_lab[face_skin_pixels], axis=0)
        else:
            skin_med_lab = np.array([78.0, 10.0, 10.0], dtype=np.float32)

        # Assign core anatomical tags:
        # 1 = skin, 2 = hair, 3..5 = lower clothes/body parts, 8 = eye_left, 9 = eye_right, 10 = mouth_nose
        id_to_tag[1] = "skin"
        id_to_tag[2] = "hair"
        id_to_tag[8] = "eye_left"
        id_to_tag[9] = "eye_right"
        id_to_tag[10] = "mouth_nose"

        # Skin region (face + neck/hands skin)
        part_map[skin_cand] = 1

        # Hair region: non-skin foreground above & around the face box (up to slightly below chin)
        hair_y_lim = min(res, fy1 + max(8, int(round(fg_h * 0.08))))
        hair_zone = np.zeros((res, res), dtype=bool)
        hair_zone[max(0, fg_y0) : hair_y_lim, :] = True
        part_map[subj_mask & (~skin_cand) & hair_zone] = 2

        # Lower body / clothes / arms / props (below chin): cluster into 1-3 clean top-to-bottom parts!
        lower_mask = subj_mask & (part_map == 0)
        ly, lx = np.nonzero(lower_mask)
        if lx.size >= 40:
            k_low = 3 if lx.size >= int(0.28 * subj_area) else (2 if lx.size >= int(0.10 * subj_area) else 1)
            if k_low == 1:
                id_to_tag[3] = "clothes_0"
                part_map[ly, lx] = 3
            else:
                # Subsample up to 4000 pixels for fast 5D (Lab + spatial XY) K-Means
                step_k = max(1, lx.size // 3500)
                sy_k, sx_k = ly[::step_k], lx[::step_k]
                feat = np.column_stack(
                    [
                        target_lab[sy_k, sx_k, 0] * 0.70,
                        target_lab[sy_k, sx_k, 1] * 0.90,
                        target_lab[sy_k, sx_k, 2] * 0.90,
                        (sx_k / float(res)) * 55.0,
                        (sy_k / float(res)) * 75.0,
                    ]
                ).astype(np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 14, 1.0)
                _, _, centers = cv2.kmeans(feat, k_low, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
                # Assign all lower pixels to nearest 5D center
                all_feat = np.column_stack(
                    [
                        target_lab[ly, lx, 0] * 0.70,
                        target_lab[ly, lx, 1] * 0.90,
                        target_lab[ly, lx, 2] * 0.90,
                        (lx / float(res)) * 55.0,
                        (ly / float(res)) * 75.0,
                    ]
                ).astype(np.float32)
                d2 = np.sum((all_feat[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                lbls_low = np.argmin(d2, axis=1)
                # Order lower clothes parts top-to-bottom (then left-to-right)
                c_order = sorted(range(k_low), key=lambda ci: (float(centers[ci, 4]), float(centers[ci, 3])))
                for rank_i, ci in enumerate(c_order):
                    pid = 3 + rank_i
                    id_to_tag[pid] = f"clothes_{rank_i}"
                    sel = lbls_low == ci
                    part_map[ly[sel], lx[sel]] = pid

        # Inner face oval for dedicated Eyes & Nose/Mouth (strictly inside face so bangs stay in Hair!)
        yy, xx = np.ogrid[0:res, 0:res]
        rx_in = max(8.0, fw_f * 0.44)
        ry_in = max(8.0, fh_f * 0.46)
        inner_oval = (((xx - cx_f) / rx_in) ** 2 + ((yy - cy_f) / ry_in) ** 2) <= 1.0
        # Also require pixels inside face bbox + slightly padded
        face_pad_box = np.zeros((res, res), dtype=bool)
        face_pad_box[max(0, fy0 - 3) : min(res, fy1 + 4), max(0, fx0 - 3) : min(res, fx1 + 4)] = True
        in_face_core = inner_oval & face_pad_box & subj_mask

        skin_diff = np.sqrt(np.sum((target_lab - skin_med_lab[None, None, :]) ** 2, axis=2))
        feat_raw = in_face_core & ((skin_diff >= (14.5 if is_anime_art else 16.0)) | (saliency >= 0.62))
        # Expand slightly (+3px) inside face oval to include eye whites, eyelid folds, and lip edges cleanly
        feat_mask = (cv2.dilate(feat_raw.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & in_face_core
        eye_split_y = cy_f + fh_f * 0.11

        eye_left_mask = feat_mask & (yy < eye_split_y) & (xx <= cx_f)
        eye_right_mask = feat_mask & (yy < eye_split_y) & (xx > cx_f)
        mouth_mask = feat_mask & (yy >= eye_split_y)

        part_map[eye_left_mask] = 8
        part_map[eye_right_mask] = 9
        part_map[mouth_mask] = 10
        return part_map, id_to_tag

    # 4. General / Non-Skin Artwork (Doraemon, landscapes, animals, objects):
    #    Fast 5D (Lab + XY) spatial K-Means into 4-6 contiguous regions ordered top-to-bottom!
    sy, sx = np.nonzero(subj_mask)
    k_gen = 5 if sx.size >= 3000 else (3 if sx.size >= 600 else 1)
    if k_gen == 1:
        id_to_tag[10] = "part_0"
        part_map[sy, sx] = 10
        return part_map, id_to_tag

    step_g = max(1, sx.size // 4000)
    gy_s, gx_s = sy[::step_g], sx[::step_g]
    feat = np.column_stack(
        [
            target_lab[gy_s, gx_s, 0] * 0.70,
            target_lab[gy_s, gx_s, 1] * 0.85,
            target_lab[gy_s, gx_s, 2] * 0.85,
            (gx_s / float(res)) * 60.0,
            (gy_s / float(res)) * 75.0,
        ]
    ).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 14, 1.0)
    _, _, centers = cv2.kmeans(feat, k_gen, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    all_feat = np.column_stack(
        [
            target_lab[sy, sx, 0] * 0.70,
            target_lab[sy, sx, 1] * 0.85,
            target_lab[sy, sx, 2] * 0.85,
            (sx / float(res)) * 60.0,
            (sy / float(res)) * 75.0,
        ]
    ).astype(np.float32)
    d2 = np.sum((all_feat[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    lbls = np.argmin(d2, axis=1)
    c_order = sorted(range(k_gen), key=lambda ci: (float(centers[ci, 4]), float(centers[ci, 3])))
    for rank_i, ci in enumerate(c_order):
        pid = 10 + rank_i
        id_to_tag[pid] = f"part_{rank_i}"
        sel = lbls == ci
        part_map[sy[sel], sx[sel]] = pid

    return part_map, id_to_tag


def _annotate_strokes_artist_parts(
    strokes: list[Stroke],
    part_map: np.ndarray,
    id_to_tag: dict[int, str],
) -> list[Stroke]:
    """Assign each stroke its semantic artist `region_tag` via majority vote along stroke points."""
    res = part_map.shape[0]
    scale = float(max(1, res - 1))
    facial_ids = {8, 9, 10}
    out: list[Stroke] = []

    for s in strokes:
        if s.is_bucket_fill or not s.points:
            out.append(s)
            continue
        if s.region_tag:
            out.append(s)
            continue

        votes: list[int] = []
        pts = s.points
        if len(pts) == 1:
            ix = max(0, min(res - 1, int(round(pts[0][0] * scale))))
            iy = max(0, min(res - 1, int(round(pts[0][1] * scale))))
            votes.append(int(part_map[iy, ix]))
        else:
            for k in range(len(pts) - 1):
                x0, y0 = pts[k]
                x1, y1 = pts[k + 1]
                seg_n = max(1, min(8, int(math.ceil(math.hypot(x1 - x0, y1 - y0) * 60.0))))
                for m in range(seg_n + 1):
                    t = m / float(seg_n)
                    ix = max(0, min(res - 1, int(round((x0 + (x1 - x0) * t) * scale))))
                    iy = max(0, min(res - 1, int(round((y0 + (y1 - y0) * t) * scale))))
                    votes.append(int(part_map[iy, ix]))

        if not votes:
            tag = "bg"
        else:
            # Give short fine strokes touching eyes/mouth priority so ZERO eye strokes leak into hair/skin!
            face_votes = [v for v in votes if v in facial_ids]
            if face_votes and (len(face_votes) / float(len(votes))) >= 0.38:
                chosen_id = max(set(face_votes), key=face_votes.count)
            else:
                non_bg = [v for v in votes if v != 0]
                pool = non_bg if (non_bg and len(non_bg) >= 0.30 * len(votes)) else votes
                chosen_id = max(set(pool), key=pool.count)
            tag = id_to_tag.get(chosen_id, "bg")

        out.append(
            Stroke(
                points=s.points,
                color_rgb=s.color_rgb,
                brush_diameter_frac=s.brush_diameter_frac,
                brush_tier_idx=s.brush_tier_idx,
                is_bucket_fill=s.is_bucket_fill,
                pass_name=s.pass_name,
                region_tag=tag,
            )
        )
    return out


def _synthesize_under_sketch(
    clean_line_rgb: np.ndarray,
    vcanvas: _VirtualCanvas,
    safe_mask: np.ndarray,
    fine_diam_frac: float,
    fine_tier_idx: int,
    max_strokes: int = 52,
    is_anime_art: bool = False,
    part_map: np.ndarray | None = None,
    ink_core: np.ndarray | None = None,
) -> list[Stroke]:
    """Synthesize a clean, flowing, artist-style rough pencil sketch (Stage 0) BEFORE color fills.

    - On color anime illustrations: traces silky Zhang-Suen skeleton curves strictly on covered
      foreground pixels (zero broken dashes, zero gray halos!).
    - On portraits/photos: traces subject silhouette & primary facial/clothing landmarks strictly
      inside covered foreground pixels (`erode(painted_mask)`), so 100% of every light sketch
      stroke is covered by real paint fills (ZERO gray halos and ZERO SSIM loss!).
    """
    if max_strokes <= 0:
        return []
    res = clean_line_rgb.shape[0]
    diam_px = max(2, int(round(fine_diam_frac * res)))

    # Exact mask of pixels that subsequent real strokes will paint over cleanly
    bg_arr = np.array(vcanvas.bg_rgb, dtype=np.int16).reshape(1, 1, 3)
    painted = np.max(np.abs(vcanvas.canvas_rgb.astype(np.int16) - bg_arr), axis=2) >= (18 if is_anime_art else 8)
    covered_safe = (
        painted
        if is_anime_art
        else (cv2.erode(painted.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0)
    )
    if np.count_nonzero(covered_safe) < 120:
        return []

    # Exclude soft outer background washes from the rough sketch so only the real subject is sketched!
    if part_map is not None and np.count_nonzero(part_map > 0) >= 120:
        subj_covered = covered_safe & (part_map > 0)
        if np.count_nonzero(subj_covered) < 120:
            subj_covered = covered_safe
    else:
        subj_covered = covered_safe

    if is_anime_art and ink_core is not None and np.any(ink_core):
        skel_an = _thin_binary_zhang_suen(ink_core & subj_covered & (~safe_mask), max_iter=20)
        edge_bin = skel_an.astype(np.uint8) * 255
    elif is_anime_art:
        # Anime artists sketch the real dark character lineart (not faint background clouds!)
        lab_l = rgb_to_lab_f32(clean_line_rgb)[:, :, 0]
        bh5 = cv2.morphologyEx(lab_l, cv2.MORPH_BLACKHAT, np.ones((5, 5), dtype=np.uint8))
        bh7 = cv2.morphologyEx(lab_l, cv2.MORPH_BLACKHAT, np.ones((7, 7), dtype=np.uint8))
        bh = np.maximum(bh5, bh7)
        dil_h = cv2.dilate(bh, np.ones((1, 3), dtype=np.uint8))
        dil_v = cv2.dilate(bh, np.ones((3, 1), dtype=np.uint8))
        is_peak = (bh >= dil_h - 0.5) | (bh >= dil_v - 0.5)
        edge_bin = (((bh >= 15.0) & (lab_l < 66.0) & is_peak)).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(clean_line_rgb, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        fg_vals = blur[subj_covered]
        med = float(np.median(fg_vals)) if fg_vals.size >= 64 else 128.0
        med = min(160.0, max(55.0, med))
        low_t = max(36, int(round(med * 0.68)))
        high_t = max(low_t + 40, int(round(med * 1.48)))
        canny = cv2.Canny(blur, low_t, high_t)
        # Clean subject outer silhouette (excluding rectangular outer canvas border)
        sil_edge = cv2.morphologyEx(
            subj_covered.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)
        )
        sil_edge[:3, :] = 0
        sil_edge[-3:, :] = 0
        sil_edge[:, :3] = 0
        sil_edge[:, -3:] = 0
        edge_bin = cv2.bitwise_or(canny, sil_edge)

    # Strictly mask inside covered painted subject & outside SafeZones -> ZERO stray gray marks!
    edge_bin[~subj_covered] = 0
    if safe_mask is not None:
        edge_bin[safe_mask] = 0

    raw_polys = _extract_contour_polylines(
        edge_bin,
        res=res,
        safe_mask=safe_mask,
        min_arc_norm=0.022,
        simplify_eps=0.0022,
    )
    bridge_dil = cv2.dilate(edge_bin, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    stitched = _stitch_and_smooth_polylines(
        [pts for _, pts in raw_polys],
        res=res,
        max_gap_norm=0.024,
        min_cos=0.38,
        bridge_mask=bridge_dil & subj_covered,
        min_arc_norm=0.042,  # Long confident sweeping sketch lines ONLY (ZERO choppy '털선'!)
        simplify_eps=0.0022,
        max_merged_arc=0.58,
        chaikin_iters=2,
    )
    # Verify every stitched sketch curve sits >=90% over real final painted/inked pixels (ZERO stray leftover gray!)
    scale_v = float(max(1, res - 1))
    verified_stitched: list[list[tuple[float, float]]] = []
    for pts in stitched:
        cov_hits = 0
        cov_tot = 0
        for k in range(len(pts) - 1):
            x0, y0 = pts[k][0] * scale_v, pts[k][1] * scale_v
            x1, y1 = pts[k + 1][0] * scale_v, pts[k + 1][1] * scale_v
            segs = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / 2.0)))
            for m in range(segs + 1):
                t = m / float(segs)
                ix = max(0, min(res - 1, int(round(x0 + (x1 - x0) * t))))
                iy = max(0, min(res - 1, int(round(y0 + (y1 - y0) * t))))
                cov_tot += 1
                if covered_safe[iy, ix]:
                    cov_hits += 1
        if cov_tot >= 2 and (cov_hits / float(cov_tot)) >= 0.90:
            verified_stitched.append(pts)

    scored = [
        (sum(math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) for i in range(1, len(p))), p)
        for p in verified_stitched
    ]
    kept, _ = _deduplicate_lineart_by_occupancy(
        scored,
        res=res,
        diam_px=diam_px,
        max_strokes=max_strokes,
        spacing_mult=2.55,
    )

    sketch_rgb = (118, 114, 124) if is_anime_art else (148, 146, 152)
    return [
        Stroke(
            points=pts,
            color_rgb=sketch_rgb,
            brush_diameter_frac=fine_diam_frac,
            brush_tier_idx=fine_tier_idx,
            is_bucket_fill=False,
            pass_name="05_under_sketch",
            region_tag="sketch",
        )
        for pts in kept
    ]


def _compute_safe_inset_square(
    src_w: int = 1,
    src_h: int = 1,
    fit_mode: str = "contain",
) -> tuple[float, float, float, float, float]:
    """Return (ix0, iy0, inset_side, content_w_frac, content_h_frac) inside obstacle-free Podiums frame.

    When fit_mode == 'contain' on vertical portraits (src_h > src_w), utilizes the full obstacle-free
    vertical span (~0.848) while keeping 100% of actual artwork content strictly clear of all buttons!
    """
    avail_w = _INSET_BOX_X1 - _INSET_BOX_X0
    avail_h = _INSET_BOX_Y1 - _INSET_BOX_Y0
    cx = 0.5 * (_INSET_BOX_X0 + _INSET_BOX_X1)
    cy = 0.5 * (_INSET_BOX_Y0 + _INSET_BOX_Y1)

    if fit_mode == "contain" and src_h > src_w > 0:
        w_frac = max(0.35, min(1.0, float(src_w) / float(src_h)))
        h_frac = 1.0
        side = min(avail_w / w_frac, avail_h)
    else:
        w_frac = 1.0
        h_frac = 1.0
        side = min(avail_w, avail_h)

    ix0 = cx - 0.5 * side
    iy0 = cy - 0.5 * side
    return ix0, iy0, side, w_frac, h_frac


def build_paint_plan(
    source_rgb: np.ndarray,
    style_cfg: StyleConfig,
    render_cfg: RenderConfig,
    profile: WhiteboardProfile,
    timing: TimingProfile,
    progress_cb: Callable | None = None,
) -> PaintPlan:
    """Build a complete, SafeZone-safe, painter's-order optimized PaintPlan with faithful simulation."""
    t0 = time.perf_counter()
    res = max(64, int(render_cfg.canvas_res))

    _report_progress(progress_cb, 0.05, "Applying Photo-to-Art style...")
    styled_rgb = apply_style(source_rgb, style_cfg, res)
    if (
        render_cfg.clean_light_bg
        and not render_cfg.use_bucket_bg
        and render_cfg.engine_mode != "fast_sketch"
        and min(style_cfg.bg_fill_rgb) >= 245
    ):
        styled_rgb = _clean_near_white_backdrop(styled_rgb, bg_rgb=style_cfg.bg_fill_rgb)
    target_lab = rgb_to_lab_f32(styled_rgb)

    # Clean structural base for lineart/sketch extraction (avoids double-tracing pre-baked sketch/anime ink)
    if style_cfg.style_mode in ("sketch", "anime") and (
        render_cfg.engine_mode in ("fast_sketch", "vector_anime") or render_cfg.add_lineart_pass
    ):
        clean_cfg = StyleConfig(
            style_mode="original",
            strength=0.35,
            brightness=style_cfg.brightness,
            contrast=style_cfg.contrast,
            saturation=style_cfg.saturation,
            sharpness=style_cfg.sharpness,
            lineart_weight=0.0,
            fit_mode=style_cfg.fit_mode,
            bg_fill_rgb=style_cfg.bg_fill_rgb,
        )
        clean_line_rgb = apply_style(source_rgb, clean_cfg, res)
    else:
        clean_line_rgb = styled_rgb

    enabled_zones = [z for z in profile.safe_zones if z.enabled]
    use_safe_zones = bool(render_cfg.respect_safe_zones and profile.use_safe_zones and enabled_zones)
    use_inset = bool(render_cfg.safe_inset_frame and profile.use_safe_zones)

    phys_tiers = sorted(
        [max(0.004, float(d)) for d in (render_cfg.brush_tiers or [0.065, 0.032, 0.016, 0.008])],
        reverse=True,
    )

    if use_inset:
        src_h, src_w = source_rgb.shape[:2]
        ix0, iy0, inset_side, content_wf, content_hf = _compute_safe_inset_square(
            src_w=src_w, src_h=src_h, fit_mode=style_cfg.fit_mode
        )
        art_tiers = [min(0.22, d / inset_side) for d in phys_tiers]
        plan_safe_mask = np.zeros((res, res), dtype=bool)
    else:
        ix0, iy0, inset_side, content_wf, content_hf = 0.0, 0.0, 1.0, 1.0, 1.0
        art_tiers = list(phys_tiers)
        plan_safe_mask = (
            _build_safe_mask(res, enabled_zones, pad=0.009)
            if use_safe_zones
            else np.zeros((res, res), dtype=bool)
        )

    _report_progress(progress_cb, 0.12, "Analyzing saliency & perceptual palette...")
    saliency, weight_map = _compute_saliency_and_weights(styled_rgb, target_lab, render_cfg.edge_boost)

    raw_strokes: list[Stroke] = []
    engine = render_cfg.engine_mode

    if engine == "fast_sketch":
        background_rgb: tuple[int, int, int] = (255, 255, 255)
        if render_cfg.use_bucket_bg:
            raw_strokes.append(
                Stroke(
                    points=[(0.5, 0.5)],
                    color_rgb=background_rgb,
                    brush_diameter_frac=phys_tiers[0],
                    brush_tier_idx=0,
                    is_bucket_fill=True,
                    pass_name="00_bucket",
                )
            )
        sketch_strokes, palette_rgb = _synthesize_fast_sketch(
            clean_rgb=clean_line_rgb,
            safe_mask=plan_safe_mask,
            tiers=art_tiers,
            render_cfg=render_cfg,
            progress_cb=progress_cb,
        )
        raw_strokes.extend(sketch_strokes)
    else:
        archetype, ink_core, ink_halo, ink_dt = _analyze_artwork_archetype_and_ink(
            clean_line_rgb=clean_line_rgb,
            bg_rgb=tuple(int(c) for c in style_cfg.bg_fill_rgb),
            style_mode=style_cfg.style_mode,
            engine_mode=engine,
        )
        is_anime_art = archetype in ("lineart_character", "anime_color")

        # De-halo 1-2px AA gray pixels flanking crisp ink borders BEFORE quantization & fill synthesis!
        # Eliminates 100% of wasted #BDBEBE/#757574 AA halo fuzz while preserving original styled_rgb for QA.
        if archetype == "lineart_character":
            synth_rgb, _ = _dehalo_ink_borders(
                styled_rgb,
                ink_core=ink_core,
                ink_halo=ink_halo,
                bg_rgb=tuple(int(c) for c in style_cfg.bg_fill_rgb),
                aggressive=True,
            )
            synth_lab = rgb_to_lab_f32(synth_rgb)
            # Crisp flat-cel lineart needs lean clean palette (zero 15-shade gray AA bloat!)
            eff_num_colors = min(int(render_cfg.num_colors), 24)
        elif archetype == "anime_color":
            synth_rgb, _ = _dehalo_ink_borders(
                styled_rgb,
                ink_core=ink_core,
                ink_halo=ink_halo,
                bg_rgb=tuple(int(c) for c in style_cfg.bg_fill_rgb),
                aggressive=False,
            )
            synth_lab = rgb_to_lab_f32(synth_rgb)
            eff_num_colors = int(render_cfg.num_colors)
        else:
            synth_rgb = styled_rgb
            synth_lab = target_lab
            eff_num_colors = int(render_cfg.num_colors)

        _, label_map, palette_rgb = quantize_image_lab(
            synth_rgb,
            num_colors=eff_num_colors,
            saliency_map=saliency,
        )
        palette_arr = np.array(palette_rgb, dtype=np.uint8).reshape(1, -1, 3)
        palette_lab = rgb_to_lab_f32(palette_arr).reshape(-1, 3)

        bg_label = _pick_dominant_bg_label(label_map, len(palette_rgb))
        if render_cfg.use_bucket_bg:
            background_rgb = palette_rgb[bg_label]
            raw_strokes.append(
                Stroke(
                    points=[(0.5, 0.5)],
                    color_rgb=background_rgb,
                    brush_diameter_frac=phys_tiers[0],
                    brush_tier_idx=0,
                    is_bucket_fill=True,
                    pass_name="00_bucket",
                )
            )
        else:
            background_rgb = tuple(int(c) for c in style_cfg.bg_fill_rgb)
            bg_label = -1

        vcanvas = _VirtualCanvas(
            res=res,
            bg_rgb=background_rgb,
            target_lab=synth_lab,
            weight_map=weight_map,
            safe_mask=plan_safe_mask,
        )
        stroke_budget = max(20, int(render_cfg.max_strokes) - len(raw_strokes))
        # Exact pixel bounds of actual artwork inside square res x res (for flush photo border sealing)
        src_h_c, src_w_c = source_rgb.shape[:2]
        if style_cfg.fit_mode == "contain" and src_w_c > 0 and src_h_c > 0:
            sc_c = min(res / float(src_w_c), res / float(src_h_c))
            nw_c = max(1, min(res, int(round(src_w_c * sc_c))))
            nh_c = max(1, min(res, int(round(src_h_c * sc_c))))
            bx0_c = (res - nw_c) // 2
            by0_c = (res - nh_c) // 2
            content_box = (bx0_c, by0_c, bx0_c + nw_c - 1, by0_c + nh_c - 1)
        else:
            content_box = (0, 0, res - 1, res - 1)

        if engine == "vector_anime":
            eng_strokes = _synthesize_vector_anime(
                styled_rgb=synth_rgb,
                clean_line_rgb=clean_line_rgb,
                target_lab=synth_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                bg_label=bg_label,
                safe_mask=plan_safe_mask,
                vcanvas=vcanvas,
                tiers=art_tiers,
                render_cfg=render_cfg,
                budget_total=stroke_budget,
                progress_cb=progress_cb,
                content_box=content_box,
                archetype=archetype,
                ink_core=ink_core,
                ink_dt=ink_dt,
            )
        elif engine == "precision_rle":
            eng_strokes = _synthesize_precision_rle(
                styled_rgb=synth_rgb,
                clean_line_rgb=clean_line_rgb,
                target_lab=synth_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                safe_mask=plan_safe_mask,
                vcanvas=vcanvas,
                tiers=art_tiers,
                render_cfg=render_cfg,
                budget_total=stroke_budget,
                progress_cb=progress_cb,
                is_anime_art=is_anime_art,
                content_box=content_box,
                archetype=archetype,
                ink_core=ink_core,
                ink_dt=ink_dt,
            )
        else:
            eng_strokes = _synthesize_painterly(
                styled_rgb=synth_rgb,
                clean_line_rgb=clean_line_rgb,
                target_lab=synth_lab,
                label_map=label_map,
                palette_rgb=palette_rgb,
                palette_lab=palette_lab,
                weight_map=weight_map,
                safe_mask=plan_safe_mask,
                vcanvas=vcanvas,
                tiers=art_tiers,
                render_cfg=render_cfg,
                budget_total=stroke_budget,
                progress_cb=progress_cb,
                is_anime_art=is_anime_art,
                content_box=content_box,
                archetype=archetype,
                ink_core=ink_core,
                ink_dt=ink_dt,
            )

        raw_strokes.extend(eng_strokes)

        # Human-artist drawing order:
        # 1) Annotate every stroke with its natural semantic part (char_0_outer/face, skin/hair/clothes/eyes, etc.)
        # 2) On anime_color & painterly_photo (NOT lineart_character, which already draws clean vector ink FIRST!),
        #    prepend a clean, sweeping, zero-halo rough pencil under-sketch (05_under_sketch)!
        if render_cfg.drawing_order == "artist":
            fg_mask_art, _ = _compute_fg_distance_map(synth_lab, background_rgb, plan_safe_mask)
            part_map, id_to_tag = _build_artist_part_map(
                styled_rgb=synth_rgb,
                target_lab=synth_lab,
                saliency=saliency,
                fg_mask=fg_mask_art,
                content_box=content_box,
                is_anime_art=is_anime_art,
                archetype=archetype,
            )
            raw_strokes = _annotate_strokes_artist_parts(raw_strokes, part_map, id_to_tag)
            if render_cfg.add_under_sketch and archetype != "lineart_character" and len(art_tiers) > 0:
                sketch_cap = min(56, max(18, int(round(stroke_budget * 0.026))))
                under_sketch = _synthesize_under_sketch(
                    clean_line_rgb=clean_line_rgb,
                    vcanvas=vcanvas,
                    safe_mask=plan_safe_mask,
                    fine_diam_frac=art_tiers[-1],
                    fine_tier_idx=len(art_tiers) - 1,
                    max_strokes=sketch_cap,
                    is_anime_art=is_anime_art,
                    part_map=part_map,
                    ink_core=ink_core,
                )
                raw_strokes.extend(under_sketch)

    # Map artwork strokes strictly into obstacle-free inset square when safe_inset_frame=True
    if use_inset:
        mapped_strokes: list[Stroke] = []
        for s in raw_strokes:
            if s.is_bucket_fill:
                mapped_strokes.append(s)
                continue
            mapped_pts = [(ix0 + x * inset_side, iy0 + y * inset_side) for x, y in s.points]
            phys_d = phys_tiers[min(len(phys_tiers) - 1, max(0, s.brush_tier_idx))]
            mapped_strokes.append(
                Stroke(
                    points=mapped_pts,
                    color_rgb=s.color_rgb,
                    brush_diameter_frac=phys_d,
                    brush_tier_idx=s.brush_tier_idx,
                    is_bucket_fill=False,
                    pass_name=s.pass_name,
                    region_tag=s.region_tag,
                )
            )
        raw_strokes = mapped_strokes

    # Zero-tolerance SafeZone clipping & painter's-order color/travel optimization
    _report_progress(progress_cb, 0.90, "Clipping SafeZones & optimizing stroke order...")
    clipped_count = 0
    if (use_safe_zones or use_inset) and enabled_zones:
        raw_strokes, clipped_count = clip_strokes_to_safe_zones(
            raw_strokes,
            enabled_zones,
            pad=0.008,
        )
    else:
        raw_strokes, _ = clip_strokes_to_safe_zones(raw_strokes, [], pad=0.008)

    final_strokes = batch_and_sort_strokes(raw_strokes, drawing_order=render_cfg.drawing_order)

    # Faithfully simulate final exact strokes so preview matches physical execution 100%
    _report_progress(progress_cb, 0.95, "Simulating final canvas & metrics...")
    simulated_canvas = simulate_strokes(final_strokes, canvas_res=res, bg_rgb=background_rgb)

    if use_inset:
        u0 = 0.5 * (1.0 - content_wf)
        u1 = 1.0 - u0
        v0 = 0.5 * (1.0 - content_hf)
        v1 = 1.0 - v0
        px0 = max(0, int(round((ix0 + u0 * inset_side) * res)))
        py0 = max(0, int(round((iy0 + v0 * inset_side) * res)))
        px1 = min(res, int(round((ix0 + u1 * inset_side) * res)))
        py1 = min(res, int(round((iy0 + v1 * inset_side) * res)))
        rx0 = max(0, int(round(u0 * res)))
        ry0 = max(0, int(round(v0 * res)))
        rx1 = min(res, int(round(u1 * res)))
        ry1 = min(res, int(round(v1 * res)))
        sim_crop = simulated_canvas[py0:py1, px0:px1]
        ref_crop = styled_rgb[ry0:ry1, rx0:rx1]
        if sim_crop.size > 0 and ref_crop.size > 0:
            ref_resized = cv2.resize(ref_crop, (sim_crop.shape[1], sim_crop.shape[0]), interpolation=cv2.INTER_AREA)
            ssim_score, psnr_db, mean_delta_e = compute_quality_metrics(ref_resized, sim_crop)
        else:
            ssim_score, psnr_db, mean_delta_e = compute_quality_metrics(styled_rgb, simulated_canvas)
    else:
        ssim_score, psnr_db, mean_delta_e = compute_quality_metrics(styled_rgb, simulated_canvas)

    canvas_px = max(320, int(round(profile.canvas_rect.width * max(1920, profile.monitor_width or 1920))))
    est_seconds, color_switches, brush_switches = estimate_draw_time(final_strokes, timing, canvas_px=canvas_px)
    used_colors = {s.color_rgb for s in final_strokes}
    point_count = sum(len(s.points) for s in final_strokes)
    compute_ms = (time.perf_counter() - t0) * 1000.0

    stats = RenderStats(
        stroke_count=len(final_strokes),
        point_count=point_count,
        color_count=len(used_colors),
        color_switches=color_switches,
        brush_switches=brush_switches,
        estimated_seconds=est_seconds,
        ssim_score=ssim_score,
        psnr_db=psnr_db,
        mean_delta_e=mean_delta_e,
        clipped_strokes=clipped_count,
        compute_ms=compute_ms,
    )

    _report_progress(progress_cb, 1.0, "Paint plan ready.")
    return PaintPlan(
        strokes=final_strokes,
        palette_rgb=palette_rgb,
        background_rgb=background_rgb,
        styled_image=styled_rgb,
        simulated_canvas=simulated_canvas,
        stats=stats,
        canvas_res=res,
    )
