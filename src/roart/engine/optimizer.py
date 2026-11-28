"""SafeZone zero-tolerance clipping, RDP simplification, painter's-order batching, and ETA estimation."""

from __future__ import annotations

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
                    )
                )

    return result, num_clipped


def _stage_rank_for_pass(pass_name: str, is_bucket: bool) -> int:
    if is_bucket:
        return 0
    low = pass_name.lower()
    if "bucket" in low:
        return 0
    if "lineart" in low or "outline" in low or "ink" in low or "contour" in low:
        return 90
    if "polish" in low or "detail" in low or "residual" in low:
        return 50
    return 20


def _order_strokes_nearest_neighbor(
    strokes: list[Stroke],
    start_cursor: tuple[float, float],
) -> tuple[list[Stroke], tuple[float, float]]:
    """Fast vectorized Nearest-Neighbor travel sorting with bidirectional stroke reversal."""
    n = len(strokes)
    if n == 0:
        return [], start_cursor
    if n == 1:
        s = strokes[0]
        pts = s.points
        if len(pts) >= 2:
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
    cx, cy = float(start_cursor[0]), float(start_cursor[1])
    inf = np.float32(1e9)

    for _ in range(n):
        ds = (starts[:, 0] - cx) ** 2 + (starts[:, 1] - cy) ** 2
        de = (ends[:, 0] - cx) ** 2 + (ends[:, 1] - cy) ** 2
        ds[visited] = inf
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
                )
            )
            cx, cy = pts[-1][0], pts[-1][1]
        else:
            ordered.append(s)
            cx, cy = s.points[-1][0], s.points[-1][1]

    return ordered, (cx, cy)


def batch_and_sort_strokes(strokes: list[Stroke]) -> list[Stroke]:
    """Batch strokes by color and optimize travel while STRICTLY preserving painter's order.

    Order invariant:
      Bucket fill -> coarse brush tiers -> medium -> fine -> polish -> lineart pass last.
    Within each (pass_name, brush_tier_idx) group:
      - Groups strokes by color_rgb (minimizing color switches).
      - Starts with the previous group's ending color if present in this group.
      - Orders color batches by centroid Nearest-Neighbor, and orders strokes inside each
        color batch by bidirectional Nearest-Neighbor (reversing polylines when closer).
    """
    if not strokes:
        return []

    buckets: list[Stroke] = []
    groups: dict[tuple[str, int], list[Stroke]] = {}
    first_seen: dict[tuple[str, int], int] = {}

    for idx, s in enumerate(strokes):
        if s.is_bucket_fill:
            buckets.append(s)
            continue
        key = (s.pass_name, s.brush_tier_idx)
        if key not in groups:
            groups[key] = []
            first_seen[key] = idx
        groups[key].append(s)

    def _group_sort_key(key: tuple[str, int]) -> tuple[int, int, float, int]:
        pass_name, tier_idx = key
        stage = _stage_rank_for_pass(pass_name, False)
        g_strokes = groups[key]
        avg_diam = sum(st.brush_diameter_frac for st in g_strokes) / max(1, len(g_strokes))
        return (stage, tier_idx, -avg_diam, first_seen[key])

    sorted_group_keys = sorted(groups.keys(), key=_group_sort_key)

    result: list[Stroke] = list(buckets)
    cursor: tuple[float, float] = (0.5, 0.5)
    last_color: tuple[int, int, int] | None = buckets[-1].color_rgb if buckets else None

    for key in sorted_group_keys:
        g_strokes = groups[key]
        color_map: dict[tuple[int, int, int], list[Stroke]] = {}
        for s in g_strokes:
            color_map.setdefault(s.color_rgb, []).append(s)

        # Compute centroid per color batch for spatial batch ordering
        remaining_colors = list(color_map.keys())
        centroids: dict[tuple[int, int, int], tuple[float, float]] = {}
        for c, c_strokes in color_map.items():
            sx = sum(st.points[0][0] + st.points[-1][0] for st in c_strokes) / (2.0 * len(c_strokes))
            sy = sum(st.points[0][1] + st.points[-1][1] for st in c_strokes) / (2.0 * len(c_strokes))
            centroids[c] = (sx, sy)

        ordered_colors: list[tuple[int, int, int]] = []
        # Reuse previous group's color first to eliminate a redundant color switch
        if last_color is not None and last_color in color_map:
            ordered_colors.append(last_color)
            remaining_colors.remove(last_color)
            ref_x, ref_y = centroids[last_color]
        else:
            ref_x, ref_y = cursor

        while remaining_colors:
            best_i = 0
            best_d = 1e18
            for i, c in enumerate(remaining_colors):
                cx, cy = centroids[c]
                d = (cx - ref_x) ** 2 + (cy - ref_y) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            chosen_c = remaining_colors.pop(best_i)
            ordered_colors.append(chosen_c)
            ref_x, ref_y = centroids[chosen_c]

        for c in ordered_colors:
            ordered_batch, cursor = _order_strokes_nearest_neighbor(color_map[c], cursor)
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

    step_px = max(1.0, float(timing.drag_step_px))
    per_stroke_fixed = (
        float(timing.move_settle_ms)
        + float(timing.down_dwell_ms)
        + float(timing.end_dwell_ms)
        + float(timing.after_up_ms)
    )

    for stroke in strokes:
        if stroke.color_rgb != prev_color:
            color_switches += 1
            total_ms += float(timing.color_change_ms)
            prev_color = stroke.color_rgb

        if stroke.is_bucket_fill:
            total_ms += (
                float(timing.brush_change_ms)
                + float(timing.move_settle_ms)
                + float(timing.down_dwell_ms)
                + float(timing.after_up_ms)
            )
            prev_was_bucket = True
            continue

        if prev_was_bucket is True:
            total_ms += float(timing.brush_change_ms)
            prev_was_bucket = False

        brush_key = round(float(stroke.brush_diameter_frac), 4)
        if brush_key != prev_brush:
            brush_switches += 1
            total_ms += float(timing.brush_change_ms)
            prev_brush = brush_key

        total_ms += per_stroke_fixed

        pts = stroke.points
        if len(pts) <= 1:
            steps = 1
        else:
            dist_px = 0.0
            for i in range(1, len(pts)):
                dx = (pts[i][0] - pts[i - 1][0]) * canvas_px
                dy = (pts[i][1] - pts[i - 1][1]) * canvas_px
                dist_px += math.hypot(dx, dy)
            if dist_px < float(timing.min_drag_for_dot_px):
                steps = 1
            else:
                steps = max(1, int(math.ceil(dist_px / step_px)))

        total_ms += steps * float(timing.drag_step_ms)

    return total_ms / 1000.0, color_switches, brush_switches
