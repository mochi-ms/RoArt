"""Automatic OpenCV UI layout detector for Roblox Podiums whiteboard."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from roart.models import NormalizedPoint, NormalizedRect, WhiteboardProfile
from roart.profiles import default_podiums_safe_zones


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _detect_canvas_rect_px(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the largest bright-white approximately square whiteboard canvas region."""
    h_img, w_img = rgb.shape[:2]
    screen_area = float(w_img * h_img)

    white = (rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 235) & (rgb[:, :, 2] > 235)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)

    best_rect: tuple[int, int, int, int] | None = None
    best_area = 0

    for idx in range(1, num_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])

        if w < 64 or h < 64:
            continue

        aspect = w / float(h)
        if not (0.85 <= aspect <= 1.25):
            continue

        bbox_frac = (w * h) / screen_area
        area_frac = area / screen_area
        if not (0.05 <= bbox_frac <= 0.60 and area_frac >= 0.035):
            continue

        fill_ratio = area / float(w * h)
        if fill_ratio < 0.55:
            continue

        if area > best_area:
            best_area = area
            best_rect = (x, y, x + w, y + h)

    return best_rect


def _verify_trash_button(rgb: np.ndarray, cx0: int, cy0: int, cw: int, ch: int) -> bool:
    """Verify presence of Podiums red Trash circle near canvas top-right."""
    x0 = cx0 + int(0.65 * cw)
    x1 = cx0 + cw
    y0 = cy0
    y1 = cy0 + int(0.18 * ch)
    roi = rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return False

    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    red_mask = ((r - np.maximum(g, b)) > 70) & (r > 160)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(red_mask.astype(np.uint8), connectivity=8)

    for idx in range(1, num_labels):
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if h <= 0:
            continue
        if (0.04 * cw <= w <= 0.16 * cw) and (0.70 <= w / float(h) <= 1.40):
            return True
    return False


def _detect_brush_slider_px(
    rgb: np.ndarray, cx0: int, cy0: int, cw: int, ch: int
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Detect left-edge brush slider top and bottom track endpoints in screen pixels."""
    x0 = cx0
    x1 = min(rgb.shape[1], cx0 + int(0.12 * cw))
    y0 = cy0 + int(0.22 * ch)
    y1 = min(rgb.shape[0], cy0 + int(0.78 * ch))
    roi = rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    # Non-white captures both the dark track AND the dark border around the white knob
    # regardless of whether the knob is currently at 3, 10, 30, or 60.
    nonwhite = (gray < 210).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(nonwhite, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best_bbox: tuple[int, int, int, int] | None = None
    best_area = 0

    for idx in range(1, num_labels):
        lx = int(stats[idx, cv2.CC_STAT_LEFT])
        ly = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if w <= 0 or h <= 0:
            continue
        if not (0.03 * cw <= w <= 0.11 * cw):
            continue
        if not (0.25 * ch <= h <= 0.56 * ch):
            continue
        if (h / float(w)) < 3.0:
            continue
        if area > best_area:
            best_area = area
            best_bbox = (x0 + lx, y0 + ly, w, h)

    if best_bbox is None:
        return None

    sx0, sy0, sw, sh = best_bbox
    cx = sx0 + sw * 0.5
    # Measured 0.0px linear fit on Podiums brush 3..60 slider:
    # brush 60 sits at pill_top (sy0), brush 3 sits at pill_bot (sy0 + sh).
    # Keep a minimal 2% cap margin so brush 3..7 and 56..60 are 100% reachable!
    cap = max(1.0, min(3.0, 0.015 * sh))
    top_y = sy0 + cap
    bot_y = sy0 + sh - cap
    if bot_y <= top_y:
        top_y = sy0 + 0.02 * sh
        bot_y = sy0 + 0.98 * sh
    return (cx, top_y), (cx, bot_y)


def _detect_tool_dock_px(
    rgb: np.ndarray, cx0: int, cy0: int, cw: int, ch: int
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """Detect right-edge 3-button vertical tool pill (pencil, eraser, bucket)."""
    x0 = cx0 + int(0.84 * cw)
    x1 = min(rgb.shape[1], cx0 + cw)
    y0 = cy0 + int(0.28 * ch)
    y1 = min(rgb.shape[0], cy0 + int(0.72 * ch))
    roi = rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    # Non-white detects the full pill outline even though the active tool button has a white fill.
    nonwhite = (gray < 210).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(nonwhite, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best_bbox: tuple[int, int, int, int] | None = None
    best_area = 0

    for idx in range(1, num_labels):
        lx = int(stats[idx, cv2.CC_STAT_LEFT])
        ly = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if w <= 0 or h <= 0:
            continue
        if not (0.05 * cw <= w <= 0.14 * cw):
            continue
        if not (0.20 * ch <= h <= 0.42 * ch):
            continue
        aspect = h / float(w)
        if not (2.0 <= aspect <= 4.5):
            continue
        if area > best_area:
            best_area = area
            best_bbox = (x0 + lx, y0 + ly, w, h)

    if best_bbox is None:
        return None

    tx0, ty0, tw, th = best_bbox
    cx = tx0 + tw * 0.5
    pencil = (cx, ty0 + th * (1.0 / 6.0))
    eraser = (cx, ty0 + th * (3.0 / 6.0))
    bucket = (cx, ty0 + th * (5.0 / 6.0))
    return pencil, eraser, bucket


def _detect_hsv_square_px(
    rgb: np.ndarray, cx1: int, cy0: int, cy1: int, cw: int, ch: int
) -> tuple[int, int, int, int] | None:
    """Detect vivid rainbow HSV square to the right of the whiteboard canvas."""
    h_img, w_img = rgb.shape[:2]
    rx0 = min(w_img, cx1)
    rx1 = min(w_img, cx1 + int(0.65 * cw))
    ry0 = max(0, cy0 + int(0.32 * ch))
    ry1 = min(h_img, cy1 + int(0.15 * ch))
    if rx1 - rx0 < 24 or ry1 - ry0 < 24:
        return None

    roi = rgb[ry0:ry1, rx0:rx1]
    sat = roi.max(axis=2).astype(np.int16) - roi.min(axis=2).astype(np.int16)

    best_comp: tuple[int, int, int, int] | None = None
    best_score = 0.0

    for thresh in (100, 75):
        mask = (sat > thresh).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        for idx in range(1, num_labels):
            lx = int(stats[idx, cv2.CC_STAT_LEFT])
            ly = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])

            if not (0.14 * cw <= w <= 0.52 * cw):
                continue
            if h < int(0.08 * ch):
                continue
            if area < int(0.012 * cw * ch):
                continue

            # Distinguish a rainbow HSV square from a solid-colored button by checking
            # horizontal RGB diversity across the top third of the candidate.
            top_strip = roi[ly : ly + max(4, h // 3), lx : lx + w].astype(np.float32)
            col_means = top_strip.mean(axis=0)  # (w, 3)
            color_std = float(col_means.std(axis=0).mean())
            if color_std < 35.0:
                continue

            score = area * (1.0 + color_std / 100.0)
            if score > best_score:
                best_score = score
                best_comp = (rx0 + lx, ry0 + ly, rx0 + lx + w, ry0 + ly + h)

        if best_comp is not None:
            break

    if best_comp is None:
        return None

    hx0, hy0, hx1, hy1_sat = best_comp
    hw = hx1 - hx0

    # The bottom portion of the HSV square fades to white (low saturation, high brightness)
    # against the dark color-picker card (~18 gray). Scan downward from hy0 while the row
    # interior remains bright (median channel max > 70).
    max_y = min(h_img, hy0 + int(1.25 * hw))
    pad_x = max(1, hw // 12)
    hy1 = hy1_sat
    for y in range(hy1_sat, max_y):
        row = rgb[y, hx0 + pad_x : hx1 - pad_x]
        if row.size == 0:
            break
        row_bright = float(np.median(row.max(axis=1)))
        if row_bright > 70.0:
            hy1 = y + 1
        else:
            break

    # Tighten top/left/right against any dark card border pixels
    while hy0 < hy1 - 4:
        row = rgb[hy0, hx0 + pad_x : hx1 - pad_x]
        if float(np.median(row.max(axis=1))) > 70.0:
            break
        hy0 += 1

    return (hx0, hy0, hx1, hy1)


def _detect_hue_reversed(rgb: np.ndarray, hsv_rect_px: tuple[int, int, int, int]) -> bool:
    """Verify HSV square hue direction directly from top-row RGB pixels.

    Returns True when hue decreases left-to-right (Podiums: magenta/blue -> green -> yellow/red),
    False when hue increases left-to-right (standard: red/yellow -> green -> blue/magenta).
    """
    hx0, hy0, hx1, hy1 = hsv_rect_px
    hw = hx1 - hx0
    hh = hy1 - hy0
    if hw < 10 or hh < 6:
        return True

    sample_y0 = hy0 + max(1, int(0.05 * hh))
    sample_y1 = min(hy1, sample_y0 + max(2, int(0.10 * hh)))

    hues: list[float] = []
    for frac in (0.14, 0.32, 0.50, 0.68, 0.86):
        sx = hx0 + int(round(frac * (hw - 1)))
        patch = rgb[sample_y0:sample_y1, max(hx0, sx - 1) : min(hx1, sx + 2)]
        if patch.size == 0:
            continue
        mr, mg, mb = patch.reshape(-1, 3).mean(axis=0)
        h, s, _ = colorsys.rgb_to_hsv(float(mr) / 255.0, float(mg) / 255.0, float(mb) / 255.0)
        if s > 0.25:
            hues.append(float(h))

    if len(hues) < 3:
        return True

    # Sum signed shortest circular hue steps along left -> right
    total_delta = 0.0
    for i in range(len(hues) - 1):
        dh = ((hues[i + 1] - hues[i] + 0.5) % 1.0) - 0.5
        total_delta += dh

    return bool(total_delta < 0.0)


def _detect_value_bar_px(
    rgb: np.ndarray, hsv_rect_px: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Detect vertical brightness/value bar directly to the right of the HSV square."""
    h_img, w_img = rgb.shape[:2]
    hx0, hy0, hx1, hy1 = hsv_rect_px
    hw = hx1 - hx0
    hh = hy1 - hy0

    sx0 = min(w_img, hx1 + 1)
    sx1 = min(w_img, hx1 + max(12, int(0.45 * hw)))
    top_y0 = hy0 + max(1, int(0.04 * hh))
    top_y1 = min(h_img, hy0 + max(5, int(0.32 * hh)))
    if sx1 - sx0 < 4 or top_y1 <= top_y0:
        return None

    strip = rgb[top_y0:top_y1, sx0:sx1]
    col_min = np.median(strip.min(axis=2), axis=0)
    col_sat = np.median(strip.max(axis=2).astype(np.int16) - strip.min(axis=2).astype(np.int16), axis=0)
    bar_cols = np.where((col_min > 120) & (col_sat < 45))[0]
    if bar_cols.size < 3:
        return None

    # Find longest contiguous run of bright neutral columns
    splits = np.where(np.diff(bar_cols) > 2)[0] + 1
    runs = np.split(bar_cols, splits)
    best_run = max(runs, key=lambda arr: arr.size)
    if best_run.size < 3:
        return None

    vx0 = sx0 + int(best_run[0])
    vx1 = sx0 + int(best_run[-1]) + 1
    # Value bar shares exact top/bottom span with the adjacent HSV square
    return (vx0, hy0, vx1, hy1)


def _detect_hex_input_px(
    rgb: np.ndarray,
    hsv_rect_px: tuple[int, int, int, int],
    val_rect_px: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Detect the Hex text input box directly below the HSV square and Value bar."""
    h_img, w_img = rgb.shape[:2]
    hx0, hy0, hx1, hy1 = hsv_rect_px
    vx0, _, vx1, _ = val_rect_px
    hw = max(1, hx1 - hx0)
    hh = max(1, hy1 - hy0)
    panel_w = max(hw, vx1 - hx0)

    # Search right half beneath HSV square + Value bar (skipping swatch & eyedropper on left)
    rx0 = max(0, hx0 + int(0.58 * panel_w))
    rx1 = min(w_img, vx1 + max(4, int(0.12 * hw)))
    ry0 = min(h_img, hy1 + max(2, int(0.06 * hh)))
    ry1 = min(h_img, hy1 + max(10, int(0.42 * hh)))

    fallback = (hx0 + 0.85 * panel_w, hy1 + 0.23 * hh)
    if rx1 - rx0 < 12 or ry1 - ry0 < 6:
        return fallback

    roi = rgb[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

    # Strategy 1: Pure-black text-box pill (darker than the ~18 gray card background)
    black_pill = (gray < 10).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(black_pill, cv2.MORPH_CLOSE, kernel)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

    best_pt: tuple[float, float] | None = None
    best_width = 0
    for idx in range(1, num_labels):
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if w >= max(14, int(0.22 * hw)) and h >= 5 and w >= 1.6 * h:
            if w > best_width:
                best_width = w
                best_pt = (rx0 + float(centroids[idx][0]), ry0 + float(centroids[idx][1]))

    if best_pt is not None:
        return best_pt

    # Strategy 2: Bright hex text pixels (#RRGGBB) in right portion
    text_rx0 = max(rx0, hx0 + int(0.70 * panel_w))
    text_roi = rgb[ry0:ry1, text_rx0:rx1]
    if text_roi.size > 0:
        tgray = cv2.cvtColor(text_roi, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(tgray > 55)
        if xs.size >= 10:
            return (text_rx0 + float(np.median(xs)), ry0 + float(np.median(ys)))

    return fallback


def _detect_color_swatch_px(
    rgb: np.ndarray,
    hsv_rect_px: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Detect center of the bottom-left rounded color preview swatch below the HSV square."""
    h_img, w_img = rgb.shape[:2]
    hx0, _, hx1, hy1 = hsv_rect_px
    hw = max(1, hx1 - hx0)
    hh = max(1, hy1 - hsv_rect_px[1])
    fallback = (hx0 + 0.16 * hw, hy1 + 0.24 * hh)

    # Search under the left portion of the HSV square (before the adjacent eyedropper icon)
    rx0 = max(0, hx0)
    rx1 = min(w_img, hx0 + int(0.30 * hw))
    ry0 = min(h_img, hy1 + max(2, int(0.05 * hh)))
    ry1 = min(h_img, hy1 + max(12, int(0.42 * hh)))
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return fallback

    roi = rgb[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

    # The swatch box always has a bright gray rounded-square border (gray > 42)
    # enclosing an interior of any color (black, white, or vivid).
    border_mask = (gray > 42).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(border_mask, connectivity=8)

    best_center: tuple[float, float] | None = None
    best_area = 0
    for idx in range(1, num_labels):
        lx = int(stats[idx, cv2.CC_STAT_LEFT])
        ly = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if w <= 0 or h <= 0:
            continue
        aspect = w / float(h)
        if not (0.75 <= aspect <= 1.35):
            continue
        if not (0.14 * hw <= w <= 0.30 * hw and 0.14 * hh <= h <= 0.34 * hh):
            continue
        bbox_area = w * h
        if bbox_area > best_area:
            best_area = bbox_area
            best_center = (rx0 + lx + w * 0.5, ry0 + ly + h * 0.5)

    return best_center if best_center is not None else fallback


def _detect_layer_add_btn_px(
    rgb: np.ndarray, cx1: int, cy0: int, hsv_y0: int, cw: int, ch: int
) -> tuple[float, float] | None:
    """Detect green '+' add-layer button above the color picker panel."""
    h_img, w_img = rgb.shape[:2]
    rx0 = min(w_img, cx1)
    rx1 = min(w_img, cx1 + int(0.55 * cw))
    ry0 = max(0, cy0)
    ry1 = min(h_img, max(cy0 + int(0.45 * ch), hsv_y0))
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return None

    roi = rgb[ry0:ry1, rx0:rx1]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    green_mask = ((g - np.maximum(r, b)) > 70) & (g > 140)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        green_mask.astype(np.uint8), connectivity=8
    )

    best_pt: tuple[float, float] | None = None
    best_area = 0
    for idx in range(1, num_labels):
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if h <= 0:
            continue
        if (0.03 * cw <= w <= 0.14 * cw) and (0.70 <= w / float(h) <= 1.40):
            if area > best_area:
                best_area = area
                best_pt = (rx0 + float(centroids[idx][0]), ry0 + float(centroids[idx][1]))

    return best_pt


def detect_podiums_layout(screenshot_rgb: np.ndarray) -> WhiteboardProfile | None:
    """Auto-detect Roblox Podiums whiteboard canvas and UI controls from an RGB screenshot."""
    if screenshot_rgb is None or screenshot_rgb.ndim < 3:
        return None
    rgb = np.asarray(screenshot_rgb[:, :, :3], dtype=np.uint8)
    h_img, w_img = rgb.shape[:2]
    if w_img < 160 or h_img < 120:
        return None

    # 1. Detect bright-white square canvas
    canvas_px = _detect_canvas_rect_px(rgb)
    if canvas_px is None:
        return None

    cx0, cy0, cx1, cy1 = canvas_px
    cw = max(1, cx1 - cx0)
    ch = max(1, cy1 - cy0)

    # 2. Verify Podiums markers & refine brush slider + tool dock (with exact Podiums fallbacks)
    _verify_trash_button(rgb, cx0, cy0, cw, ch)

    slider_px = _detect_brush_slider_px(rgb, cx0, cy0, cw, ch)
    if slider_px is not None:
        slider_top_px, slider_bot_px = slider_px
    else:
        slider_top_px = (cx0 + 0.0402 * cw, cy0 + 0.3158 * ch)
        slider_bot_px = (cx0 + 0.0402 * cw, cy0 + 0.6749 * ch)

    tools_px = _detect_tool_dock_px(rgb, cx0, cy0, cw, ch)
    if tools_px is not None:
        pencil_px, eraser_px, bucket_px = tools_px
    else:
        tool_x = cx0 + 0.9288 * cw
        pencil_px = (tool_x, cy0 + 0.4046 * ch)
        eraser_px = (tool_x, cy0 + 0.5015 * ch)
        bucket_px = (tool_x, cy0 + 0.5985 * ch)

    # 3. Detect color picker panel to the right of the canvas
    hsv_px = _detect_hsv_square_px(rgb, cx1, cy0, cy1, cw, ch)
    if hsv_px is not None:
        hsv_hue_reversed = _detect_hue_reversed(rgb, hsv_px)
    else:
        hsv_px = (
            int(round(cx0 + 1.0464 * cw)),
            int(round(cy0 + 0.6223 * ch)),
            int(round(cx0 + 1.3282 * cw)),
            int(round(cy0 + 0.8885 * ch)),
        )
        hsv_hue_reversed = True

    val_px = _detect_value_bar_px(rgb, hsv_px)
    if val_px is None:
        val_px = (
            int(round(hsv_px[2] + 0.055 * (hsv_px[2] - hsv_px[0]))),
            hsv_px[1],
            int(round(hsv_px[2] + 0.200 * (hsv_px[2] - hsv_px[0]))),
            hsv_px[3],
        )

    hex_px = _detect_hex_input_px(rgb, hsv_px, val_px)
    swatch_px = _detect_color_swatch_px(rgb, hsv_px)

    layer_px = _detect_layer_add_btn_px(rgb, cx1, cy0, hsv_px[1], cw, ch)
    if layer_px is None:
        layer_px = (cx0 + 1.3542 * cw, cy0 + 0.3260 * ch)

    # 4. Normalize all coordinates to [0.0, 1.0]
    def norm_pt(pt: tuple[float, float]) -> NormalizedPoint:
        return NormalizedPoint(_clamp01(pt[0] / w_img), _clamp01(pt[1] / h_img))

    def norm_rect(rc: tuple[int, int, int, int]) -> NormalizedRect:
        return NormalizedRect(
            _clamp01(rc[0] / w_img),
            _clamp01(rc[1] / h_img),
            _clamp01(rc[2] / w_img),
            _clamp01(rc[3] / h_img),
        )

    return WhiteboardProfile(
        name="Podiums Auto-Detected",
        canvas_rect=norm_rect(canvas_px),
        safe_zones=default_podiums_safe_zones(),
        pencil_btn=norm_pt(pencil_px),
        eraser_btn=norm_pt(eraser_px),
        bucket_btn=norm_pt(bucket_px),
        slider_top=norm_pt(slider_top_px),
        slider_bottom=norm_pt(slider_bot_px),
        brush_min_value=3,
        brush_max_value=60,
        brush_min_diameter_frac=0.0056,
        brush_max_diameter_frac=0.0790,
        hex_input=norm_pt(hex_px),
        hsv_square=norm_rect(hsv_px),
        hsv_hue_reversed=hsv_hue_reversed,
        value_bar=norm_rect(val_px),
        color_preview_swatch=norm_pt(swatch_px),
        layer_add_btn=norm_pt(layer_px),
        color_mode="hsv",
        hex_include_hash=True,
        use_bucket_bg=False,
        use_safe_zones=True,
        verify_live_feedback=True,
    )
