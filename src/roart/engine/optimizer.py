"""SafeZone zero-tolerance clipping, RDP simplification, painter's-order batching, and ETA estimation."""

from __future__ import annotations

import colorsys
import math

import numpy as np

from roart.models import SafeZone, Stroke, TimingProfile

_CANVAS_MIN = 0.006
_CANVAS_MAX = 0.994
_MIN_SAFE_PAD = 0.008
_SUBDIV_STEP = 0.005


def _clamp_point(x: float, y: float) -> tuple[float, float]:
    return (
        _CANVAS_MIN if x < _CANVAS_MIN else (_CANVAS_MAX if x > _CANVAS_MAX else float(x)),
        _CANVAS_MIN if y < _CANVAS_MIN else (_CANVAS_MAX if y > _CANVAS_MAX else float(y)),
    )


def _point_in_any_zone(
    x: float,
    y: float,
    expanded_rects: list[tuple[float, float, float, float]],
) -> bool:
    for rx0, ry0, rx1, ry1 in expanded_rects:
        if rx0 <= x <= rx1 and ry0 <= y <= ry1:
            return True
    return False


def _segment_intersects_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> bool:
    """Exact Liang-Barsky segment vs axis-aligned rectangle intersection test."""
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0

    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _segment_hits_any_zone(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    expanded_rects: list[tuple[float, float, float, float]],
) -> bool:
    for rx0, ry0, rx1, ry1 in expanded_rects:
        if _segment_intersects_rect(x0, y0, x1, y1, rx0, ry0, rx1, ry1):
            return True
    return False


def _polyline_length(points: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        total += math.hypot(dx, dy)
    return total


def _pick_safest_bucket_point(
    candidate: tuple[float, float] | None,
    expanded_rects: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Pick an interior canvas point guaranteed far away from all enabled SafeZones."""
    # Extra generous buffer for bucket click
    bucket_rects = [
        (rx0 - 0.020, ry0 - 0.020, rx1 + 0.020, ry1 + 0.020)
        for rx0, ry0, rx1, ry1 in expanded_rects
    ]

    if candidate is not None:
        cx, cy = _clamp_point(candidate[0], candidate[1])
        if 0.08 <= cx <= 0.92 and 0.08 <= cy <= 0.92 and not _point_in_any_zone(cx, cy, bucket_rects):
            return (cx, cy)

    if not _point_in_any_zone(0.5, 0.5, bucket_rects):
        return (0.5, 0.5)

    # Search interior grid for the point with maximum clearance from all zones & borders
    best_pt = (0.5, 0.5)
    best_score = -1.0
    grid = np.linspace(0.14, 0.86, 19)
    for gx in grid:
        x = float(gx)
        for gy in grid:
            y = float(gy)
            if _point_in_any_zone(x, y, expanded_rects):
                continue
            border_dist = min(x, 1.0 - x, y, 1.0 - y)
            min_zone_dist = border_dist
            for rx0, ry0, rx1, ry1 in expanded_rects:
                dx = max(rx0 - x, 0.0, x - rx1)
                dy = max(ry0 - y, 0.0, y - ry1)
                d = math.hypot(dx, dy)
                if d < min_zone_dist:
                    min_zone_dist = d
            if min_zone_dist > best_score:
                best_score = min_zone_dist
                best_pt = (x, y)
    return best_pt


def simplify_polyline(
    points: list[tuple[float, float]],
    epsilon: float = 0.0025,
) -> list[tuple[float, float]]:
    """Iterative Ramer-Douglas-Peucker polyline simplification."""
    n = len(points)
    if n <= 2 or epsilon <= 0.0:
        return list(points)

    eps_sq = epsilon * epsilon
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1

    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue

        x0, y0 = points[start]
        x1, y1 = points[end]
        dx = x1 - x0
        dy = y1 - y0
        seg_len_sq = dx * dx + dy * dy

        max_dist_sq = -1.0
        max_idx = start

        if seg_len_sq <= 1e-16:
            for i in range(start + 1, end):
                px, py = points[i]
                d_sq = (px - x0) * (px - x0) + (py - y0) * (py - y0)
                if d_sq > max_dist_sq:
                    max_dist_sq = d_sq
                    max_idx = i
        else:
            inv_len_sq = 1.0 / seg_len_sq
            for i in range(start + 1, end):
                px, py = points[i]
                t = ((px - x0) * dx + (py - y0) * dy) * inv_len_sq
                if t < 0.0:
                    proj_x, proj_y = x0, y0
                elif t > 1.0:
                    proj_x, proj_y = x1, y1
                else:
                    proj_x = x0 + t * dx
                    proj_y = y0 + t * dy
                d_sq = (px - proj_x) * (px - proj_x) + (py - proj_y) * (py - proj_y)
                if d_sq > max_dist_sq:
                    max_dist_sq = d_sq
                    max_idx = i

        if max_dist_sq > eps_sq:
            keep[max_idx] = 1
            stack.append((start, max_idx))
            stack.append((max_idx, end))

    return [points[i] for i in range(n) if keep[i]]


def _subdivide_polyline(
    points: list[tuple[float, float]],
    step: float = _SUBDIV_STEP,
) -> list[tuple[float, float]]:
    """Finely subdivide polyline segments so no step exceeds `step` canvas units."""
    if not points:
        return []
    out: list[tuple[float, float]] = [_clamp_point(points[0][0], points[0][1])]
    for i in range(1, len(points)):
        x0, y0 = out[-1]
        x1, y1 = _clamp_point(points[i][0], points[i][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist <= 1e-7:
            continue
        if dist > step:
            n_segs = max(2, int(math.ceil(dist / step)))
            inv_n = 1.0 / float(n_segs)
            for k in range(1, n_segs + 1):
                t = k * inv_n
                out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
        else:
            out.append((x1, y1))
    return out


def _polyline_strictly_clear(
    points: list[tuple[float, float]],
    expanded_rects: list[tuple[float, float, float, float]],
) -> bool:
    """Verify every vertex AND every linear segment is strictly outside all expanded zones."""
    if not points:
        return False
    for px, py in points:
        if _point_in_any_zone(px, py, expanded_rects):
            return False
    for i in range(1, len(points)):
        if _segment_hits_any_zone(
            points[i - 1][0],
            points[i - 1][1],
            points[i][0],
            points[i][1],
            expanded_rects,
        ):
            return False
    return True


def clip_strokes_to_safe_zones(
    strokes: list[Stroke],
    safe_zones: list[SafeZone],
    pad: float = 0.008,
) -> tuple[list[Stroke], int]:
    """Strictly clip and split strokes so ZERO points or drag segments touch any enabled SafeZone.

    - Bucket fill strokes are never clipped or dropped; their click point is moved to the
      safest open interior canvas coordinate if needed.
    - Normal strokes are clamped to [0.006, 0.994], finely subdivided (~0.005 units) when near
      any enabled SafeZone (expanded by max(0.008, pad)), split at zone boundaries, analytically
      verified against segment-AABB intersections, and purged of degenerate 0-length fragments.
    """
    eff_pad = max(_MIN_SAFE_PAD, float(pad))
    expanded_rects: list[tuple[float, float, float, float]] = [
        (
            z.rect.x0 - eff_pad,
            z.rect.y0 - eff_pad,
            z.rect.x1 + eff_pad,
            z.rect.y1 + eff_pad,
        )
        for z in safe_zones
        if z.enabled
    ]

    result: list[Stroke] = []
    num_clipped = 0

    for stroke in strokes:
        if stroke.is_bucket_fill:
            cand = stroke.points[0] if stroke.points else None
            safe_pt = _pick_safest_bucket_point(cand, expanded_rects)
            result.append(
                Stroke(
                    points=[safe_pt],
                    color_rgb=stroke.color_rgb,
                    brush_diameter_frac=stroke.brush_diameter_frac,
                    brush_tier_idx=stroke.brush_tier_idx,
                    is_bucket_fill=True,
                    pass_name=stroke.pass_name,
                    region_tag=stroke.region_tag,
                )
            )
            continue

        if not stroke.points:
            continue

        clamped_pts = [_clamp_point(p[0], p[1]) for p in stroke.points]

        # Fast path when no SafeZones are enabled
        if not expanded_rects:
            result.append(
                Stroke(
                    points=clamped_pts,
                    color_rgb=stroke.color_rgb,
                    brush_diameter_frac=stroke.brush_diameter_frac,
                    brush_tier_idx=stroke.brush_tier_idx,
                    is_bucket_fill=False,
                    pass_name=stroke.pass_name,
                    region_tag=stroke.region_tag,
                )
            )
            continue

        # Fast AABB rejection: if stroke bbox doesn't overlap ANY expanded zone, keep untouched!
        xs = [p[0] for p in clamped_pts]
        ys = [p[1] for p in clamped_pts]
        s_x0, s_x1 = min(xs), max(xs)
        s_y0, s_y1 = min(ys), max(ys)

        may_intersect = False
        for rx0, ry0, rx1, ry1 in expanded_rects:
            if s_x1 >= rx0 and s_x0 <= rx1 and s_y1 >= ry0 and s_y0 <= ry1:
                may_intersect = True
                break

        if not may_intersect:
            result.append(
                Stroke(
                    points=clamped_pts,
                    color_rgb=stroke.color_rgb,
                    brush_diameter_frac=stroke.brush_diameter_frac,
                    brush_tier_idx=stroke.brush_tier_idx,
                    is_bucket_fill=False,
                    pass_name=stroke.pass_name,
                    region_tag=stroke.region_tag,
                )
            )
            continue

        # Single-point dot stroke inside bbox overlap
        if len(clamped_pts) == 1:
            px, py = clamped_pts[0]
            if _point_in_any_zone(px, py, expanded_rects):
                num_clipped += 1
            else:
                result.append(
                    Stroke(
                        points=clamped_pts,
                        color_rgb=stroke.color_rgb,
                        brush_diameter_frac=stroke.brush_diameter_frac,
                        brush_tier_idx=stroke.brush_tier_idx,
                        is_bucket_fill=False,
                        pass_name=stroke.pass_name,
                        region_tag=stroke.region_tag,
                    )
                )
            continue

        # Multi-point stroke overlapping a SafeZone AABB: finely subdivide and split cleanly
        dense_pts = _subdivide_polyline(clamped_pts, step=_SUBDIV_STEP)
        sub_runs: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []
        was_clipped = False

        for pt in dense_pts:
            if _point_in_any_zone(pt[0], pt[1], expanded_rects):
                was_clipped = True
                if current:
                    sub_runs.append(current)
                    current = []
            else:
                # Analytical guard: even if both endpoints are outside, ensure segment doesn't clip a corner
                if current and _segment_hits_any_zone(
                    current[-1][0],
                    current[-1][1],
                    pt[0],
                    pt[1],
                    expanded_rects,
                ):
                    was_clipped = True
                    sub_runs.append(current)
                    current = [pt]
                else:
                    current.append(pt)

        if current:
            sub_runs.append(current)

        if not was_clipped and len(sub_runs) == 1:
            # Verify original un-subdivided polyline is also strictly segment-clear
            if _polyline_strictly_clear(clamped_pts, expanded_rects):
                result.append(
                    Stroke(
                        points=clamped_pts,
                        color_rgb=stroke.color_rgb,
                        brush_diameter_frac=stroke.brush_diameter_frac,
                        brush_tier_idx=stroke.brush_tier_idx,
                        is_bucket_fill=False,
                        pass_name=stroke.pass_name,
                        region_tag=stroke.region_tag,
                    )
                )
                continue
            was_clipped = True

        if was_clipped:
            num_clipped += 1

        # Emit clean non-degenerate sub-strokes; simplify only if simplified chord stays 100% clear
        for run in sub_runs:
            if len(run) < 2:
                continue
            if _polyline_length(run) < 1.5e-3:
                continue
            simp = simplify_polyline(run, epsilon=0.0014)
            chosen = simp if (len(simp) >= 2 and _polyline_strictly_clear(simp, expanded_rects)) else run
            if len(chosen) >= 2 and _polyline_length(chosen) >= 1.5e-3:
                result.append(
                    Stroke(
                        points=chosen,
                        color_rgb=stroke.color_rgb,
                        brush_diameter_frac=stroke.brush_diameter_frac,
                        brush_tier_idx=stroke.brush_tier_idx,
                        is_bucket_fill=False,
                        pass_name=stroke.pass_name,
                        region_tag=stroke.region_tag,
                    )
                )

    return result, num_clipped


def _stage_rank_for_pass(pass_name: str, is_bucket: bool) -> int:
    if is_bucket:
        return 0
    low = pass_name.lower()
    if "bucket" in low:
        return 0
    if "under_sketch" in low or low.startswith("05_"):
        return 5
    if "ink_primary" in low or low.startswith("08_"):
        return 8
    if "highlight" in low or "catchlight" in low:
        return 95
    if "lineart_soft" in low:
        return 75
    if "lineart" in low or "outline" in low or "ink" in low or "contour" in low:
        return 85
    # Keep RLE/region/painterly fine detail & residual polish in the SAME stage (grouped by
    # brush_tier_idx) so we never switch through the entire 64-color palette twice for Brush 3!
    return 20


def _parse_char_tag(tag: str) -> tuple[int, str] | None:
    """Parse `char_{idx}_outer` / `char_{idx}_face` / `char_{idx}` -> (char_idx, sub_part)."""
    if not tag.startswith("char_"):
        return None
    parts = tag.split("_")
    if len(parts) < 2:
        return None
    try:
        idx = int(parts[1])
    except ValueError:
        return None
    sub = parts[2] if len(parts) >= 3 else "outer"
    return idx, sub


def _artist_part_rank(region_tag: str, stage: int, is_fine_tier: bool) -> tuple[int, str]:
    """Return natural human-artist painting order rank for a semantic anatomical/spatial part.

    Guarantees:
    - Primary Ink (stage 8): Character-by-character left-to-right (`char_0_outer -> char_0_face ->
                             char_1_outer -> char_1_face -> ...`) or top-to-bottom (`part_0 -> part_1 -> part_2`)!
    - Base/mid fills:        backdrop -> face/skin base -> hair mass -> clothes/body parts (OR `char_0 -> char_1 -> char_2`)
    - Fine details:          backdrop -> hair strands -> clothes/props -> soft face shading ->
                             Left Eye (complete!) -> Right Eye (complete!) -> Nose & Mouth (complete!)
                             (OR `char_0_outer -> char_0_face -> char_1_outer -> char_1_face`)
    - Lineart (stage 85):    char_0 -> char_1 -> ... OR hair/head -> face -> eyes -> mouth -> clothes -> bg
    - Highlights (stage 95): char_0 -> char_1 -> ... OR left eye -> right eye -> mouth -> hair -> rest
    """
    tag = (region_tag or "").strip().lower()
    if not tag:
        return (50, "")

    def _suffix_num(prefix: str, base: int) -> int:
        try:
            return base + int(tag[len(prefix) :])
        except ValueError:
            return base

    char_info = _parse_char_tag(tag)
    if char_info is not None:
        c_idx, sub = char_info
        sub_rank = 0 if sub == "outer" else 1
        if stage in (5, 8, 75, 85):
            # Finish each character's outer contour/ears/body -> inner eyes/mouth before moving right!
            return (10 + c_idx * 4 + sub_rank, f"char_{c_idx}_{sub}")
        if stage == 95:
            return (10 + c_idx, f"char_{c_idx}")
        # Stage 20 fills: color Character 0 -> Character 1 -> Character 2 cleanly in order!
        if is_fine_tier:
            return (10 + c_idx * 4 + sub_rank, f"char_{c_idx}_{sub}")
        return (10 + c_idx, f"char_{c_idx}")

    if stage in (5, 8):
        # Rough sketch / primary ink flows naturally top-to-bottom: silhouette/hair -> face -> eyes -> body
        if tag == "hair":
            return (1, tag)
        if tag == "skin":
            return (2, tag)
        if tag == "eye_left":
            return (3, tag)
        if tag == "eye_right":
            return (4, tag)
        if tag == "mouth_nose":
            return (5, tag)
        if tag.startswith("clothes_"):
            return (_suffix_num("clothes_", 10), tag)
        if tag.startswith("part_"):
            return (_suffix_num("part_", 10), tag)
        if tag == "bg":
            return (40, tag)
        return (25, tag)

    if stage in (75, 85):
        # Finishing lineart: head/hair -> face contour -> eyes -> mouth -> body/clothes -> bg
        if tag == "hair":
            return (1, tag)
        if tag == "skin":
            return (2, tag)
        if tag == "eye_left":
            return (3, tag)
        if tag == "eye_right":
            return (4, tag)
        if tag == "mouth_nose":
            return (5, tag)
        if tag.startswith("clothes_"):
            return (_suffix_num("clothes_", 10), tag)
        if tag.startswith("part_"):
            return (_suffix_num("part_", 10), tag)
        if tag == "bg":
            return (40, tag)
        return (25, tag)

    if stage == 95:
        # Specular catchlights & highlights: left eye -> right eye -> lips -> hair shine -> rest
        if tag == "eye_left":
            return (1, tag)
        if tag == "eye_right":
            return (2, tag)
        if tag == "mouth_nose":
            return (3, tag)
        if tag == "hair":
            return (4, tag)
        return (10, tag)

    # Main paint fill stages (stage == 20)
    if is_fine_tier:
        # Fine detail: bg -> hair strands -> clothes (upper/lower) -> face shading -> Left Eye -> Right Eye -> Mouth!
        if tag == "bg":
            return (0, "bg")
        if tag == "hair":
            return (1, "hair")
        if tag.startswith("clothes_"):
            idx_c = _suffix_num("clothes_", 0)
            return (5 + min(1, idx_c), f"clothes_{min(1, idx_c)}")
        if tag.startswith("part_"):
            return (_suffix_num("part_", 5), tag)
        if tag == "skin":
            return (60, "skin")
        if tag == "eye_left":
            return (80, "eye_left")
        if tag == "eye_right":
            return (81, "eye_right")
        if tag == "mouth_nose":
            return (82, "mouth_nose")
        return (40, tag)

    # Coarse & mid base coats: 4 clean broad artist passes (bg -> face/skin -> hair mass -> clothes/body)
    # Merging sub-clusters on coarse/mid avoids redundant color switches while keeping part separation 100% crisp!
    if tag == "bg":
        return (0, "bg")
    if tag in ("skin", "eye_left", "eye_right", "mouth_nose"):
        return (1, "skin")
    if tag == "hair":
        return (2, "hair")
    if tag.startswith("clothes_"):
        return (3, "clothes")
    if tag.startswith("part_"):
        # Group general artworks into upper half -> lower half on coarse/mid so switches stay lean
        idx_p = _suffix_num("part_", 0)
        band = 0 if idx_p <= 1 else 1
        return (2 + band, f"band_{band}")
    return (4, "body")


def _rgb_dist_perceptual(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """Fast redmean perceptual RGB distance (close to CIELAB Delta-E scaled ~2.8x)."""
    rmean = 0.5 * (a[0] + b[0])
    dr = a[0] - b[0]
    dg = a[1] - b[1]
    db = a[2] - b[2]
    return math.sqrt(
        (2.0 + rmean / 256.0) * dr * dr
        + 4.0 * dg * dg
        + (2.0 + (255.0 - rmean) / 256.0) * db * db
    )


def _consolidate_rare_near_colors(
    color_map: dict[tuple[int, int, int], list[Stroke]],
    max_perceptual_dist: float = 18.5,
) -> dict[tuple[int, int, int], list[Stroke]]:
    """Snap 1-3 tiny muted outlier strokes into an already-active near-identical color in the same tier.

    Protects vivid high-chroma accent colors (lapel pins, ribbons, star eyes, lips) with a strict
    tight merge threshold while eliminating 20-35% of redundant muted color switches!
    """
    if len(color_map) <= 6:
        return color_map

    rich_colors: list[tuple[int, int, int]] = []
    rare_colors: list[tuple[int, int, int]] = []
    for c, st_list in color_map.items():
        if len(st_list) >= 4:
            rich_colors.append(c)
        else:
            total_arc = sum(_polyline_length(s.points) for s in st_list)
            if total_arc <= 0.065:
                rare_colors.append(c)
            else:
                rich_colors.append(c)

    if not rich_colors or not rare_colors:
        return color_map

    merged: dict[tuple[int, int, int], list[Stroke]] = {c: list(color_map[c]) for c in rich_colors}
    for rc in rare_colors:
        _, sat, val = colorsys.rgb_to_hsv(rc[0] / 255.0, rc[1] / 255.0, rc[2] / 255.0)
        # Protect vivid small-area accent colors (pins, cyan ribbons, lips, anime stars) from merging away!
        eff_limit = (max_perceptual_dist * 0.42) if (sat > 0.34 and val > 0.22) else max_perceptual_dist
        best_target: tuple[int, int, int] | None = None
        best_d = eff_limit
        for tc in rich_colors:
            d = _rgb_dist_perceptual(rc, tc)
            if d < best_d:
                best_d = d
                best_target = tc
        if best_target is not None:
            for s in color_map[rc]:
                merged[best_target].append(
                    Stroke(
                        points=s.points,
                        color_rgb=best_target,
                        brush_diameter_frac=s.brush_diameter_frac,
                        brush_tier_idx=s.brush_tier_idx,
                        is_bucket_fill=s.is_bucket_fill,
                        pass_name=s.pass_name,
                        region_tag=s.region_tag,
                    )
                )
        else:
            merged[rc] = list(color_map[rc])
    return merged


def _hsv_step_cost(a_hsv: tuple[float, float, float], b_hsv: tuple[float, float, float]) -> float:
    """Weighted HSV transition cost prioritizing smooth Value (brightness) progression."""
    dh = abs(a_hsv[0] - b_hsv[0])
    if dh > 0.5:
        dh = 1.0 - dh
    ds = abs(a_hsv[1] - b_hsv[1])
    dv = abs(a_hsv[2] - b_hsv[2])
    avg_s = 0.5 * (a_hsv[1] + b_hsv[1])
    # Smooth Value transitions skip Value-bar drags in HSV mode AND shade naturally light -> dark!
    return 1.35 * dv + 0.42 * dh * avg_s + 0.30 * ds


def _orient_stroke_human(stroke: Stroke) -> Stroke:
    """Orient an open lineart/sketch stroke naturally top-to-bottom (or left-to-right if horizontal)."""
    pts = stroke.points
    if len(pts) < 2:
        return stroke
    dx = pts[-1][0] - pts[0][0]
    dy = pts[-1][1] - pts[0][1]
    should_reverse = False
    if abs(dy) >= abs(dx) * 0.65:
        # Mostly vertical/diagonal: pull pen downward (like a real human hand!)
        should_reverse = dy < -0.004
    else:
        # Mostly horizontal: pull pen left-to-right
        should_reverse = dx < -0.004
    if not should_reverse:
        return stroke
    return Stroke(
        points=list(reversed(pts)),
        color_rgb=stroke.color_rgb,
        brush_diameter_frac=stroke.brush_diameter_frac,
        brush_tier_idx=stroke.brush_tier_idx,
        is_bucket_fill=stroke.is_bucket_fill,
        pass_name=stroke.pass_name,
        region_tag=stroke.region_tag,
    )


def _order_strokes_nearest_neighbor(
    strokes: list[Stroke],
    start_cursor: tuple[float, float],
    artist_flow: bool = False,
    strict_human_dir: bool = False,
) -> tuple[list[Stroke], tuple[float, float]]:
    """Fast vectorized Nearest-Neighbor travel sorting with optional top-to-bottom artist flow."""
    n = len(strokes)
    if n == 0:
        return [], start_cursor
    if strict_human_dir:
        strokes = [_orient_stroke_human(s) for s in strokes]

    if n == 1:
        s = strokes[0]
        pts = s.points
        if not strict_human_dir and len(pts) >= 2:
            d_start = (pts[0][0] - start_cursor[0]) ** 2 + (pts[0][1] - start_cursor[1]) ** 2
            d_end = (pts[-1][0] - start_cursor[0]) ** 2 + (pts[-1][1] - start_cursor[1]) ** 2
            if d_end < d_start:
                rev = Stroke(
                    points=list(reversed(pts)),
                    color_rgb=s.color_rgb,
                    brush_diameter_frac=s.brush_diameter_frac,
                    brush_tier_idx=s.brush_tier_idx,
                    is_bucket_fill=s.is_bucket_fill,
                    pass_name=s.pass_name,
                    region_tag=s.region_tag,
                )
                return [rev], rev.points[-1]
        return [s], pts[-1]

    starts = np.empty((n, 2), dtype=np.float32)
    ends = np.empty((n, 2), dtype=np.float32)
    for i, s in enumerate(strokes):
        starts[i, 0] = s.points[0][0]
        starts[i, 1] = s.points[0][1]
        ends[i, 0] = s.points[-1][0]
        ends[i, 1] = s.points[-1][1]

    visited = np.zeros(n, dtype=bool)
    ordered: list[Stroke] = []
    if artist_flow:
        # Begin each new part cleanly near its top-leftmost stroke (crown of hair, top of face/collar)
        top_scores = starts[:, 1] * 1.4 + starts[:, 0] * 0.35
        first_idx = int(np.argmin(top_scores))
        visited[first_idx] = True
        first_s = strokes[first_idx]
        ordered.append(first_s)
        cx, cy = float(first_s.points[-1][0]), float(first_s.points[-1][1])
        remaining = n - 1
    else:
        cx, cy = float(start_cursor[0]), float(start_cursor[1])
        remaining = n

    inf = np.float32(1e9)
    up_weight = np.float32(0.18 if strict_human_dir else (0.10 if artist_flow else 0.0))

    for _ in range(remaining):
        ds = (starts[:, 0] - cx) ** 2 + (starts[:, 1] - cy) ** 2
        if up_weight > 0.0:
            # Gentle penalty for jumping back upward so the hand sweeps smoothly top -> bottom
            up_s = np.maximum(np.float32(0.0), cy - starts[:, 1])
            ds = ds + up_weight * up_s * up_s
        ds[visited] = inf

        if strict_human_dir:
            idx = int(np.argmin(ds))
            reverse = False
        else:
            de = (ends[:, 0] - cx) ** 2 + (ends[:, 1] - cy) ** 2
            if up_weight > 0.0:
                up_e = np.maximum(np.float32(0.0), cy - ends[:, 1])
                de = de + up_weight * up_e * up_e
            de[visited] = inf
            best_s_idx = int(np.argmin(ds))
            best_e_idx = int(np.argmin(de))
            if de[best_e_idx] < ds[best_s_idx]:
                idx = best_e_idx
                reverse = True
            else:
                idx = best_s_idx
                reverse = False

        visited[idx] = True
        s = strokes[idx]
        if reverse and len(s.points) >= 2:
            pts = list(reversed(s.points))
            ordered.append(
                Stroke(
                    points=pts,
                    color_rgb=s.color_rgb,
                    brush_diameter_frac=s.brush_diameter_frac,
                    brush_tier_idx=s.brush_tier_idx,
                    is_bucket_fill=s.is_bucket_fill,
                    pass_name=s.pass_name,
                    region_tag=s.region_tag,
                )
            )
            cx, cy = pts[-1][0], pts[-1][1]
        else:
            ordered.append(s)
            cx, cy = s.points[-1][0], s.points[-1][1]

    return ordered, (cx, cy)


def batch_and_sort_strokes(
    strokes: list[Stroke],
    drawing_order: str = "artist",
) -> list[Stroke]:
    """Batch strokes by natural artist parts (or global color in 'fast' mode) with painter's order.

    Artist order ('artist', default):
      Stage 0: Bucket fill
      Stage 5: Light top-to-bottom rough sketch contours (05_under_sketch)
      Stage 20: Brush-tier painter's layers (Coarse -> Mid -> Fine), strictly PART-BY-PART within
                each tier so hair NEVER jumps mid-way into eyes or clothes:
                - Coarse/Mid: Background -> Skin base -> Hair mass -> Clothes/Body
                - Fine:       Background -> Hair strands -> Clothes -> Face shading ->
                              Left Eye -> Right Eye -> Nose & Mouth!
      Stage 85: Clean stitched finishing ink/lineart (Head/Hair -> Face/Eyes -> Body)
      Stage 95: Specular eye catchlights & hair highlights LAST.
    """
    if not strokes:
        return []

    use_artist_parts = (drawing_order == "artist") and any(bool(s.region_tag) for s in strokes if not s.is_bucket_fill)

    # Identify finest brush tier inside stage 20 so fine detail separates Hair -> Clothes -> Skin -> Eyes -> Mouth
    stage20_tiers = {
        int(s.brush_tier_idx)
        for s in strokes
        if not s.is_bucket_fill and _stage_rank_for_pass(s.pass_name, False) == 20
    }
    finest_fill_tier = max(stage20_tiers) if stage20_tiers else 0

    buckets: list[Stroke] = []
    groups: dict[tuple[int, int, int, str], list[Stroke]] = {}
    first_seen: dict[tuple[int, int, int, str], int] = {}

    for idx, s in enumerate(strokes):
        if s.is_bucket_fill:
            buckets.append(s)
            continue
        stage = _stage_rank_for_pass(s.pass_name, False)
        tier_idx = int(s.brush_tier_idx)
        if use_artist_parts and stage != 5:
            is_fine = (stage == 20) and (tier_idx == finest_fill_tier) and (len(stage20_tiers) > 1 or s.brush_diameter_frac <= 0.012)
            p_rank, p_tag = _artist_part_rank(s.region_tag, stage, is_fine_tier=is_fine)
            key = (stage, tier_idx, p_rank, p_tag)
        else:
            key = (stage, tier_idx, 0, "")
        if key not in groups:
            groups[key] = []
            first_seen[key] = idx
        groups[key].append(s)

    def _group_sort_key(key: tuple[int, int, int, str]) -> tuple[int, int, int, str, float, int]:
        stage, tier_idx, p_rank, p_tag = key
        g_strokes = groups[key]
        avg_diam = sum(st.brush_diameter_frac for st in g_strokes) / max(1, len(g_strokes))
        # On primary ink (stage 8), finish each character completely (outer -> face) before moving to next char!
        if stage == 8:
            return (stage, p_rank, tier_idx, p_tag, -avg_diam, first_seen[key])
        return (stage, tier_idx, p_rank, p_tag, -avg_diam, first_seen[key])

    sorted_group_keys = sorted(groups.keys(), key=_group_sort_key)

    result: list[Stroke] = list(buckets)
    cursor: tuple[float, float] = (0.5, 0.5)
    last_color: tuple[int, int, int] | None = buckets[-1].color_rgb if buckets else None

    for key in sorted_group_keys:
        stage, _, _, _ = key
        g_strokes = groups[key]
        color_map: dict[tuple[int, int, int], list[Stroke]] = {}
        for s in g_strokes:
            color_map.setdefault(s.color_rgb, []).append(s)

        # Consolidate rare near-duplicate muted colors inside fill stages (protecting vivid accents)
        if stage == 20:
            merge_dist = 20.5 if use_artist_parts else 18.5
            color_map = _consolidate_rare_near_colors(color_map, max_perceptual_dist=merge_dist)

        remaining_colors = list(color_map.keys())
        hsv_cache: dict[tuple[int, int, int], tuple[float, float, float]] = {
            c: colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)
            for c in remaining_colors
        }

        ordered_colors: list[tuple[int, int, int]] = []
        # Reuse previous group's ending color first to eliminate a redundant color switch!
        if last_color is not None and last_color in color_map:
            ordered_colors.append(last_color)
            remaining_colors.remove(last_color)
            ref_hsv = hsv_cache[last_color]
        else:
            # Start artist-style from largest/mid-dark mass inside this part -> smooth HSV shading
            best_start = min(
                range(len(remaining_colors)),
                key=lambda i: (hsv_cache[remaining_colors[i]][2], -len(color_map[remaining_colors[i]])),
            )
            chosen = remaining_colors.pop(best_start)
            ordered_colors.append(chosen)
            ref_hsv = hsv_cache[chosen]

        while remaining_colors:
            best_i = 0
            best_cost = 1e18
            for i, c in enumerate(remaining_colors):
                cost = _hsv_step_cost(ref_hsv, hsv_cache[c])
                if cost < best_cost:
                    best_cost = cost
                    best_i = i
            chosen_c = remaining_colors.pop(best_i)
            ordered_colors.append(chosen_c)
            ref_hsv = hsv_cache[chosen_c]

        is_contour_stage = stage in (5, 8, 75, 85)
        for c in ordered_colors:
            ordered_batch, cursor = _order_strokes_nearest_neighbor(
                color_map[c],
                cursor,
                artist_flow=(drawing_order == "artist"),
                strict_human_dir=(drawing_order == "artist" and is_contour_stage),
            )
            result.extend(ordered_batch)
            last_color = c

    return result


def estimate_draw_time(
    strokes: list[Stroke],
    timing: TimingProfile,
    canvas_px: int = 600,
) -> tuple[float, int, int]:
    """Estimate execution duration and tool switches from a TimingProfile.

    Returns:
        (estimated_seconds, color_switches, brush_switches)
    """
    if not strokes:
        return 0.0, 0, 0

    total_ms = 0.0
    color_switches = 0
    brush_switches = 0

    prev_color: tuple[int, int, int] | None = None
    prev_brush: float | None = None
    prev_was_bucket: bool | None = None
    prev_region: str = ""
    use_human_pace = bool(getattr(timing, "human_pacing", False))

    step_px = max(1.0, float(timing.drag_step_px))
    frame_ms = 1000.0 / max(24, int(timing.target_fps))
    eff_down_ms = max(float(timing.down_dwell_ms), frame_ms)
    eff_after_up_ms = max(float(timing.after_up_ms), float(timing.min_safe_release_ms()))
    # Include real hover-wiggle settle + double-confirmed LeftUp overhead observed on live Roblox
    per_stroke_fixed = (
        max(float(timing.move_settle_ms), 26.0)
        + eff_down_ms
        + float(timing.end_dwell_ms)
        + eff_after_up_ms
    )
    # Real closed-loop Hex/HSV color switch includes double-click/paste/verify + canvas return glide
    eff_color_switch_ms = max(float(timing.color_change_ms) + 460.0, 520.0)
    eff_brush_switch_ms = max(float(timing.brush_change_ms) + 260.0, 360.0)
    prev_end_px: tuple[float, float] | None = None

    for stroke in strokes:
        left_canvas = False
        if stroke.color_rgb != prev_color:
            color_switches += 1
            total_ms += eff_color_switch_ms
            prev_color = stroke.color_rgb
            left_canvas = True

        if stroke.is_bucket_fill:
            total_ms += (
                eff_brush_switch_ms
                + float(timing.move_settle_ms)
                + eff_down_ms
                + eff_after_up_ms
            )
            prev_was_bucket = True
            prev_end_px = None
            continue

        if prev_was_bucket is True:
            total_ms += eff_brush_switch_ms
            prev_was_bucket = False
            left_canvas = True

        brush_key = round(float(stroke.brush_diameter_frac), 4)
        if brush_key != prev_brush:
            brush_switches += 1
            total_ms += eff_brush_switch_ms
            prev_brush = brush_key
            left_canvas = True

        total_ms += per_stroke_fixed

        pts = stroke.points
        if not left_canvas and prev_end_px is not None and pts:
            jump_px = math.hypot(
                pts[0][0] * canvas_px - prev_end_px[0],
                pts[0][1] * canvas_px - prev_end_px[1],
            )
            if jump_px > 60.0:
                total_ms += 28.0
            elif jump_px > 18.0:
                total_ms += 14.0

        if len(pts) <= 1:
            drag_ms = frame_ms + 15.0
        else:
            dist_px = 0.0
            for i in range(1, len(pts)):
                dx = (pts[i][0] - pts[i - 1][0]) * canvas_px
                dy = (pts[i][1] - pts[i - 1][1]) * canvas_px
                dist_px += math.hypot(dx, dy)
            steps = max(1, int(math.ceil(dist_px / step_px)))
            drag_ms = steps * float(timing.drag_step_ms)
            if dist_px < 5.0 or steps < 2:
                # Account for full-frame 4px anti-drop micro-tick on short dots
                drag_ms += frame_ms + 15.0
            else:
                drag_ms = max(drag_ms, 20.0)

        if pts:
            prev_end_px = (pts[-1][0] * canvas_px, pts[-1][1] * canvas_px)
        if use_human_pace:
            if stroke.region_tag and prev_region and stroke.region_tag != prev_region:
                total_ms += 360.0
            if stroke.region_tag in ("eye_left", "eye_right", "mouth_nose", "sketch"):
                total_ms += 22.0
            else:
                total_ms += 8.0
            if stroke.region_tag:
                prev_region = stroke.region_tag
        total_ms += drag_ms

    return total_ms / 1000.0, color_switches, brush_switches
