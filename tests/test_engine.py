"""Comprehensive engine & full End-to-End 60FPS whiteboard integration tests for RoArt."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from roart.automation import DrawingExecutor, RecordingMockBackend
from roart.engine import (
    apply_style,
    build_paint_plan,
    compute_quality_metrics,
    rgb_to_podiums_hsv_coords,
    simulate_strokes,
)
from roart.models import RenderConfig, StyleConfig, TIMING_PRESETS
from roart.profiles import default_generic_profile, default_podiums_profile
from tests.mock_whiteboard import MockRobloxPodiumsWhiteboard


def _make_rich_test_image(size: int = 384) -> np.ndarray:
    """Create a rich synthetic portrait+landscape test image (gradients, skin, eyes, high-contrast edges)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    img = np.zeros((size, size, 3), dtype=np.float32)
    # Sunset sky gradient
    img[:, :, 0] = 35 + 210 * np.clip(yy * 1.4, 0, 1)
    img[:, :, 1] = 40 + 135 * np.clip(yy * 1.1, 0, 1)
    img[:, :, 2] = 95 + 115 * (1.0 - yy)
    out = np.clip(img, 0, 255).astype(np.uint8)

    # Mountains
    pts1 = np.array([[0, int(size * 0.72)], [int(size * 0.32), int(size * 0.42)], [int(size * 0.65), int(size * 0.72)]])
    pts2 = np.array([[int(size * 0.35), int(size * 0.75)], [int(size * 0.72), int(size * 0.38)], [size, int(size * 0.75)]])
    cv2.fillPoly(out, [pts1], (58, 52, 92))
    cv2.fillPoly(out, [pts2], (42, 38, 72))

    # Stylized character portrait circle in center with vivid eyes & highlights
    cx, cy, r = int(size * 0.50), int(size * 0.56), int(size * 0.21)
    cv2.circle(out, (cx, cy - int(r * 0.08)), int(r * 1.12), (28, 32, 54), -1, cv2.LINE_AA)  # hair
    cv2.circle(out, (cx, cy), r, (244, 210, 188), -1, cv2.LINE_AA)  # face
    # Eyes + catchlights
    for dx in (-int(r * 0.36), int(r * 0.36)):
        cv2.circle(out, (cx + dx, cy - int(r * 0.05)), int(r * 0.14), (24, 28, 42), -1, cv2.LINE_AA)
        cv2.circle(out, (cx + dx, cy - int(r * 0.02)), int(r * 0.09), (59, 130, 246), -1, cv2.LINE_AA)
        cv2.circle(out, (cx + dx - 3, cy - int(r * 0.09)), max(2, int(r * 0.04)), (255, 255, 255), -1, cv2.LINE_AA)
    # Smile
    cv2.ellipse(out, (cx, cy + int(r * 0.28)), (int(r * 0.22), int(r * 0.12)), 0, 15, 165, (195, 76, 86), 3, cv2.LINE_AA)
    return out


@pytest.mark.parametrize("style_mode", ["original", "anime", "oil", "watercolor", "sketch"])
def test_all_photo_to_art_styles_produce_valid_rgb(style_mode: str) -> None:
    src = _make_rich_test_image(320)
    styled = apply_style(src, StyleConfig(style_mode=style_mode), target_size=256)  # type: ignore[arg-type]
    assert styled.shape == (256, 256, 3)
    assert styled.dtype == np.uint8
    assert styled.std() > 5.0


@pytest.mark.parametrize("engine_mode", ["painterly", "vector_anime", "precision_rle", "fast_sketch"])
def test_all_engines_respect_podiums_safe_zones_and_quality(engine_mode: str) -> None:
    src = _make_rich_test_image(384)
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    style_cfg = StyleConfig(style_mode="anime" if engine_mode == "vector_anime" else "original")
    render_cfg = RenderConfig.from_preset("fast", engine_mode=engine_mode)  # type: ignore[arg-type]

    plan = build_paint_plan(src, style_cfg, render_cfg, profile, timing)
    assert plan.stats.stroke_count > 10
    assert plan.stats.compute_ms < 5000.0
    assert plan.simulated_canvas.shape == (render_cfg.canvas_res, render_cfg.canvas_res, 3)

    # Verify ZERO stroke vertices touch any enabled Podiums SafeZone!
    enabled_zones = [z for z in profile.safe_zones if z.enabled]
    for s in plan.strokes:
        if s.is_bucket_fill:
            continue
        for x, y in s.points:
            assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
            for z in enabled_zones:
                assert not z.rect.contains(x, y, pad=0.0), (
                    f"Engine {engine_mode} produced point ({x:.4f},{y:.4f}) inside SafeZone {z.name}!"
                )


def test_safe_inset_frame_has_zero_clipping_and_high_fidelity() -> None:
    src = _make_rich_test_image(384)
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    render_cfg = RenderConfig.from_preset("balanced", engine_mode="painterly")
    render_cfg.safe_inset_frame = True

    # Default artist order: zero clipping, high fidelity, and reasonable ETA
    plan_artist = build_paint_plan(src, StyleConfig(), render_cfg, profile, timing)
    assert plan_artist.stats.clipped_strokes == 0
    assert plan_artist.stats.ssim_score >= 0.85
    assert plan_artist.stats.estimated_seconds < 480.0

    # Fast order: Painterly Brush 3 tier & polish are unified in Stage 20 so color switches stay lean
    render_cfg.drawing_order = "fast"
    plan_fast = build_paint_plan(src, StyleConfig(), render_cfg, profile, timing)
    assert plan_fast.stats.clipped_strokes == 0
    assert plan_fast.stats.ssim_score >= 0.85
    assert plan_fast.stats.color_switches <= 165


def test_podiums_reversed_hsv_mapping_accuracy() -> None:
    profile = default_podiums_profile()
    # Pure red (H=0) sits on right edge when hue is reversed (u = 1.0 - 0.0)
    hsv_pt, val_pt = rgb_to_podiums_hsv_coords((255, 0, 0), profile)
    assert hsv_pt.x > (profile.hsv_square.x0 + profile.hsv_square.x1) * 0.5
    # High brightness (V=1) sits near top of value_bar
    assert abs(val_pt.y - profile.value_bar.y0) < 0.01
    # Pure black (V=0) sits near bottom of value_bar
    _, val_black = rgb_to_podiums_hsv_coords((0, 0, 0), profile)
    assert abs(val_black.y - profile.value_bar.y1) < 0.01


def test_full_end_to_end_engine_to_60fps_podiums_simulator() -> None:
    """End-to-End proof: generate real multi-scale plan -> execute via DrawingExecutor -> replay on 60 FPS Roblox Podiums simulator."""
    src = _make_rich_test_image(320)
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    render_cfg = RenderConfig.from_preset("fast", engine_mode="precision_rle")
    render_cfg.safe_inset_frame = True

    plan = build_paint_plan(src, StyleConfig(style_mode="original"), render_cfg, profile, timing)

    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)
    executor = DrawingExecutor(backend=backend)
    res = executor.execute(plan, profile, timing, countdown_s=0.0)

    assert res.state == "finished"
    assert not backend.is_down

    sim = MockRobloxPodiumsWhiteboard(
        profile, screen_w=1920, screen_h=1080, canvas_res=render_cfg.canvas_res, fps=60.0
    )
    report = sim.replay(backend.events)

    assert report.stray_bridge_count == 0, f"Stray connecting lines detected: {report.stray_bridge_count}"
    assert report.trash_wipes == 0, "Canvas wiped by hitting Trash button!"
    assert report.button_violations == [], f"Button touches: {report.button_violations[:5]}"
    assert not report.final_mouse_down
    assert report.strokes_rendered > 100

    # Verify the actual 60 FPS replayed whiteboard canvas closely matches RoArt's simulated preview!
    ssim_replayed, psnr_replayed, _ = compute_quality_metrics(plan.simulated_canvas, report.canvas_rgb)
    assert ssim_replayed >= 0.85, f"Replayed whiteboard diverged from preview: SSIM={ssim_replayed:.3f}"
    assert psnr_replayed >= 20.0


def test_serpentine_artist_order_and_portrait_inset() -> None:
    """Verify continuous serpentine fills, strict artist-stage ordering, and zero-clip portrait inset."""
    src = _make_rich_test_image(360)[:, 30:330]  # 300x360 vertical portrait
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    rcfg = RenderConfig.from_preset("balanced", engine_mode="precision_rle")
    rcfg.safe_inset_frame = True

    plan = build_paint_plan(src, StyleConfig(fit_mode="contain"), rcfg, profile, timing)
    assert plan.stats.clipped_strokes == 0
    assert plan.stats.ssim_score >= 0.85
    # Verify multi-row serpentine zigzag strokes (>2 vertices) were synthesized
    assert any(len(s.points) >= 4 for s in plan.strokes), "Expected continuous serpentine fill strokes"
    # Verify any specular catchlights ('35_highlights') appear strictly after all fill strokes
    fill_indices = [i for i, s in enumerate(plan.strokes) if s.pass_name.startswith("1")]
    hl_indices = [i for i, s in enumerate(plan.strokes) if "highlight" in s.pass_name]
    if fill_indices and hl_indices:
        assert min(hl_indices) > max(fill_indices)


def test_exact_hard_edged_brush_width_and_solid_textured_hair_underpainting() -> None:
    """Verify _draw_stroke_on_canvas never inflates brush width and textured subjects have <1.5% white holes."""
    from roart.engine.renderer import _draw_stroke_on_canvas

    # 1. Verify exact non-inflated drawn width (diam_px=3 draws <= 3px, not 7px LINE_AA!)
    for d in (1, 3, 5, 7, 11):
        img = np.full((64, 64, 3), 255, dtype=np.uint8)
        pts = np.array([[10.0, 32.0], [54.0, 32.0]], dtype=np.float32)
        _draw_stroke_on_canvas(img, pts, diam_px=d, color_rgb=(0, 0, 0))
        drawn_w = int(np.sum(img[:, 32, 0] < 250))
        assert drawn_w <= d and drawn_w >= max(1, d - 1), f"diam_px={d} drew {drawn_w}px"

    # 2. Create synthetic curly-hair-on-white portrait (high local texture std ~ 22)
    rng = np.random.default_rng(42)
    src = np.full((320, 320, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:320, 0:320]
    hair_mask = ((xx - 160) ** 2 + (yy - 135) ** 2) <= 82**2
    # High-frequency curly brown noise (std ~ 24 in LAB)
    base = np.zeros((320, 320, 3), dtype=np.float32)
    base[:, :, 0] = 88.0 + 36.0 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + rng.normal(0, 14, (320, 320))
    base[:, :, 1] = 60.0 + 26.0 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + rng.normal(0, 10, (320, 320))
    base[:, :, 2] = 38.0 + 18.0 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + rng.normal(0, 8, (320, 320))
    src[hair_mask] = np.clip(base[hair_mask], 15, 165).astype(np.uint8)

    profile = default_podiums_profile()
    rcfg = RenderConfig.from_preset("balanced", engine_mode="precision_rle", min_brush_frac=profile.brush_min_diameter_frac)
    plan = build_paint_plan(src, StyleConfig(), rcfg, profile, TIMING_PRESETS["balanced"])

    # Replay strokes with exact hard-edged 706px Roblox widths
    res_real = 706
    replayed = np.full((res_real, res_real, 3), 255, dtype=np.uint8)
    for s in plan.strokes:
        if s.is_bucket_fill or not s.points:
            continue
        t = profile.slider_fraction_for_diameter(s.brush_diameter_frac)
        dpx = max(1, int(round((0.0056 + t * (0.112 - 0.0056)) * res_real)))
        cv_t = max(1, (dpx - 1) & ~1)
        pts = np.round(np.asarray(s.points, dtype=np.float32) * (res_real - 1)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(replayed, [pts], False, (int(s.color_rgb[0]), int(s.color_rgb[1]), int(s.color_rgb[2])), thickness=cv_t, lineType=cv2.LINE_8)

    # Check eroded interior of hair dome has < 1.5% pure-white holes!
    from roart.engine.renderer import _compute_safe_inset_square
    ix_f, iy_f, side_f, _, _ = _compute_safe_inset_square(320, 320, "contain")
    px0 = int(round(ix_f * res_real))
    py0 = int(round(iy_f * res_real))
    ps = int(round(side_f * res_real))
    box = replayed[py0 : py0 + ps, px0 : px0 + ps]
    ref_mask = cv2.resize(hair_mask.astype(np.uint8), (ps, ps), interpolation=cv2.INTER_NEAREST)
    inner_hair = cv2.erode(ref_mask, np.ones((15, 15), np.uint8)) > 0
    white_holes = (box.min(axis=2) > 245) & inner_hair
    hole_pct = 100.0 * float(white_holes.sum()) / float(max(1, inner_hair.sum()))
    assert hole_pct < 1.5, f"Textured curly hair still had {hole_pct:.2f}% white holes!"


def test_clean_near_white_backdrop_preserves_interior_shirts_and_landscapes() -> None:
    """Verify border-connected light studio backdrops snap to white without harming interior whites or landscapes."""
    from roart.engine.renderer import _clean_near_white_backdrop

    # 1. Studio portrait with off-white (#EEF0F5) backdrop, blue jacket, and bottom white blouse (#EFEFF2)
    portrait = np.full((200, 200, 3), (238, 240, 245), dtype=np.uint8)
    portrait[120:200, 20:180] = (90, 145, 215)  # blue jacket touching bottom
    portrait[140:200, 70:130] = (236, 234, 232)  # inner white blouse touching bottom border only
    portrait[40:125, 65:135] = (65, 50, 42)  # head/hair
    cleaned = _clean_near_white_backdrop(portrait)
    # Outer top-left studio backdrop cleaned to pure white
    assert tuple(int(c) for c in cleaned[10, 10]) == (255, 255, 255)
    # Interior blouse (enclosed on left/top/right by blue jacket) strictly preserved!
    assert tuple(int(c) for c in cleaned[170, 100]) == (236, 234, 232)

    # 2. Full-bleed colored landscape must be 100% untouched
    land = _make_rich_test_image(200)
    cleaned_land = _clean_near_white_backdrop(land)
    assert np.array_equal(land, cleaned_land)


def test_anime_illustration_auto_detect_and_crisp_ink_lineart() -> None:
    """Verify white-background anime illustrations are auto-detected and get crisp traced ink outlines."""
    from roart.engine.renderer import _is_lineart_illustration

    # Build a synthetic white-background anime character with thin 2px dark outlines, pastel arms & star eyes
    anime = np.full((384, 384, 3), 255, dtype=np.uint8)
    # Pastel skin arms + face + magenta dress + purple hair
    cv2.ellipse(anime, (192, 160), (54, 62), 0, 0, 360, (252, 232, 238), -1)
    cv2.ellipse(anime, (192, 160), (54, 62), 0, 0, 360, (28, 20, 32), 2)
    cv2.line(anime, (70, 210), (148, 250), (252, 224, 234), 20)
    cv2.line(anime, (70, 200), (148, 240), (30, 22, 34), 2)
    cv2.line(anime, (70, 220), (148, 260), (30, 22, 34), 2)
    cv2.line(anime, (314, 210), (236, 250), (252, 224, 234), 20)
    cv2.line(anime, (314, 200), (236, 240), (30, 22, 34), 2)
    cv2.line(anime, (314, 220), (236, 260), (30, 22, 34), 2)
    cv2.rectangle(anime, (132, 222), (252, 340), (242, 42, 136), -1)
    cv2.rectangle(anime, (132, 222), (252, 340), (28, 18, 30), 2)
    # Crisp dark eye outlines + pink iris + white star catchlights
    for ex in (168, 216):
        cv2.circle(anime, (ex, 155), 14, (205, 45, 130), -1)
        cv2.circle(anime, (ex, 155), 14, (22, 14, 26), 2)
        cv2.circle(anime, (ex, 155), 4, (255, 255, 255), -1)
    cv2.ellipse(anime, (192, 192), (14, 7), 0, 10, 170, (28, 18, 26), 2)

    assert _is_lineart_illustration(anime) is True
    # Smooth photographic gradient must NOT trigger anime illustration auto-detect
    smooth_photo = _make_rich_test_image(384)
    assert _is_lineart_illustration(smooth_photo) is False

    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    for emode in ("vector_anime", "painterly"):
        plan = build_paint_plan(
            anime,
            StyleConfig(style_mode="anime", fit_mode="contain"),
            RenderConfig(
                engine_mode=emode,
                quality_preset="balanced",
                max_strokes=1200,
                num_colors=32,
                brush_tiers=[0.0423, 0.0170, 0.0056],
            ),
            profile,
            timing,
        )
        line_strokes = [s for s in plan.strokes if s.pass_name == "30_lineart"]
        total_line_arc = sum(
            sum(
                ((s.points[i][0] - s.points[i - 1][0]) ** 2 + (s.points[i][1] - s.points[i - 1][1]) ** 2) ** 0.5
                for i in range(1, len(s.points))
            )
            for s in line_strokes
        )
        assert len(line_strokes) >= 5, f"Expected crisp stitched anime ink strokes in {emode}, got {len(line_strokes)}"
        assert total_line_arc >= 0.30, f"Expected substantial flowing lineart coverage in {emode}, got {total_line_arc:.2f}"
        assert (total_line_arc / float(len(line_strokes))) >= 0.035, (
            f"Expected stitched flowing lineart (not tiny choppy stubs) in {emode}"
        )
        assert plan.stats.ssim_score >= 0.72


def test_human_artist_order_sketch_part_separation_and_anti_hairy_lineart() -> None:
    """Verify rough sketch runs first, hair NEVER interleaves with eyes, and hairy line stubs stitch cleanly."""
    from roart.engine.renderer import _stitch_and_smooth_polylines

    # 1. Anti-hairy-line ('털선') proof: 3 aligned fragmented stubs merge into 1 smooth flowing stroke!
    stub_a = [(0.20, 0.20), (0.24, 0.24), (0.28, 0.28)]
    stub_b = [(0.288, 0.288), (0.33, 0.33), (0.37, 0.37)]
    stub_c = [(0.378, 0.378), (0.42, 0.42), (0.46, 0.46)]
    stitched = _stitch_and_smooth_polylines(
        [stub_a, stub_b, stub_c],
        res=384,
        max_gap_norm=0.018,
        min_cos=0.42,
        min_arc_norm=0.02,
        simplify_eps=0.002,
    )
    assert len(stitched) == 1, f"Expected 3 collinear stubs to stitch into 1 clean curve, got {len(stitched)}"

    # 2. Build a synthetic portrait (skin face + dark hair + blue jacket + two dark eyes + red lips)
    portrait = np.full((384, 384, 3), 255, dtype=np.uint8)
    # Dark brown hair mass on top & sides
    cv2.ellipse(portrait, (192, 130), (88, 92), 0, 0, 360, (36, 24, 20), -1)
    # Peach skin face + neck
    cv2.ellipse(portrait, (192, 152), (56, 66), 0, 0, 360, (238, 198, 178), -1)
    cv2.rectangle(portrait, (172, 208), (212, 242), (232, 190, 170), -1)
    # Dark hair bangs overlapping top forehead
    cv2.ellipse(portrait, (192, 96), (62, 26), 0, 0, 180, (36, 24, 20), -1)
    # Two dark eyes (exact same dark color as hair!) + bright catchlights + red lips
    for ex in (168, 216):
        cv2.circle(portrait, (ex, 146), 9, (36, 24, 20), -1)
        cv2.circle(portrait, (ex - 2, 144), 2, (250, 250, 250), -1)
    cv2.ellipse(portrait, (192, 186), (18, 7), 0, 0, 360, (205, 82, 92), -1)
    # Blue jacket torso
    cv2.rectangle(portrait, (98, 238), (286, 368), (58, 118, 202), -1)

    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    rcfg = RenderConfig.from_preset("balanced", engine_mode="precision_rle", min_brush_frac=profile.brush_min_diameter_frac)
    rcfg.drawing_order = "artist"
    rcfg.add_under_sketch = True

    plan = build_paint_plan(portrait, StyleConfig(fit_mode="contain"), rcfg, profile, timing)
    assert plan.stats.ssim_score >= 0.85

    # (a) Under-sketch must appear strictly BEFORE all fill strokes!
    sketch_idx = [i for i, s in enumerate(plan.strokes) if s.pass_name == "05_under_sketch"]
    fill_idx = [i for i, s in enumerate(plan.strokes) if s.pass_name.startswith("1")]
    assert len(sketch_idx) >= 3, "Expected light rough under-sketch strokes first"
    assert max(sketch_idx) < min(fill_idx), "Under-sketch must finish strictly before fill passes!"

    # (b) In Fine Detail (tier 2), Hair MUST complete strictly BEFORE Left Eye -> Right Eye -> Mouth!
    fine_hair = [i for i, s in enumerate(plan.strokes) if s.brush_tier_idx == 2 and s.pass_name.startswith(("1", "2")) and s.region_tag == "hair"]
    fine_el = [i for i, s in enumerate(plan.strokes) if s.brush_tier_idx == 2 and s.pass_name.startswith(("1", "2")) and s.region_tag == "eye_left"]
    fine_er = [i for i, s in enumerate(plan.strokes) if s.brush_tier_idx == 2 and s.pass_name.startswith(("1", "2")) and s.region_tag == "eye_right"]
    assert fine_hair and fine_el and fine_er, "Expected hair, left eye, and right eye fine strokes"
    assert max(fine_hair) < min(fine_el), "Hair fine detail must finish before Left Eye (never jump hair <-> eye)!"
    assert max(fine_el) < min(fine_er), "Left Eye must finish completely before moving to Right Eye!"


def test_lineart_character_skeleton_ink_first_zero_aa_dust_and_multi_char_order() -> None:
    """3 hand-holding cartoon characters must draw clean vector ink FIRST, Char 0->1->2, with 0 AA dust."""
    # Synthesize 3 cute hand-holding Chiikawa-like characters on crisp white canvas (drawn with LINE_AA
    # so realistic anti-aliased gray halo rings surround every black outline!).
    img = np.full((384, 576, 3), 255, dtype=np.uint8)
    centers = [(115, 225), (288, 225), (460, 225)]

    # Colored interior fills first (blue ribbon on Char 0, cream body on Char 2, pink cheeks on all 3)
    cv2.ellipse(img, (115, 138), (58, 28), 0, 0, 360, (115, 165, 195), -1, cv2.LINE_AA)
    cv2.ellipse(img, (460, 225), (86, 82), 0, 0, 360, (250, 240, 200), -1, cv2.LINE_AA)
    for cx, cy in centers:
        cv2.ellipse(img, (cx - 40, cy + 12), (16, 10), 0, 0, 360, (248, 186, 198), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx + 40, cy + 12), (16, 10), 0, 0, 360, (248, 186, 198), -1, cv2.LINE_AA)

    # Thick crisp black outlines + hand-holding bridges between Char 0-1 and Char 1-2
    for cx, cy in centers:
        cv2.ellipse(img, (cx, cy), (86, 82), 0, 0, 360, (10, 10, 10), 6, cv2.LINE_AA)
        # Cute eyes & smile
        cv2.circle(img, (cx - 24, cy - 8), 8, (10, 10, 10), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 24, cy - 8), 8, (10, 10, 10), -1, cv2.LINE_AA)
        cv2.circle(img, (cx - 26, cy - 10), 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 22, cy - 10), 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy + 14), (14, 9), 0, 0, 180, (10, 10, 10), 4, cv2.LINE_AA)
    # Ribbon outline on Char 0 & tall bunny ears on Char 2
    cv2.ellipse(img, (115, 138), (58, 28), 0, 0, 360, (10, 10, 10), 6, cv2.LINE_AA)
    cv2.ellipse(img, (442, 100), (14, 48), 0, 0, 360, (10, 10, 10), 6, cv2.LINE_AA)
    cv2.ellipse(img, (478, 100), (14, 48), 0, 0, 360, (10, 10, 10), 6, cv2.LINE_AA)
    # Hand-holding bridges connecting all 3 bodies
    cv2.line(img, (198, 240), (206, 240), (10, 10, 10), 6, cv2.LINE_AA)
    cv2.line(img, (370, 240), (378, 240), (10, 10, 10), 6, cv2.LINE_AA)

    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    rcfg = RenderConfig.from_preset("high", engine_mode="precision_rle", min_brush_frac=profile.brush_min_diameter_frac)
    rcfg.drawing_order = "artist"
    rcfg.add_under_sketch = True

    plan = build_paint_plan(img, StyleConfig(fit_mode="contain"), rcfg, profile, timing)
    assert plan.stats.ssim_score >= 0.90, f"Expected crisp SSIM >= 0.90, got {plan.stats.ssim_score:.4f}"

    # 1. Primary vector ink (08_ink_primary) must run FIRST before ANY color fill (and zero broken 05_under_sketch!)
    ink_idx = [i for i, s in enumerate(plan.strokes) if s.pass_name == "08_ink_primary"]
    fill_idx = [i for i, s in enumerate(plan.strokes) if s.pass_name.startswith(("1", "2"))]
    sketch_idx = [i for i, s in enumerate(plan.strokes) if s.pass_name == "05_under_sketch"]
    assert len(ink_idx) >= 12, f"Expected clean primary vector ink strokes, got {len(ink_idx)}"
    assert len(sketch_idx) == 0, "Lineart characters should draw clean primary ink directly without broken under-sketch!"
    assert fill_idx and max(ink_idx) < min(fill_idx), "Primary vector ink must finish before color fills!"

    # 2. Zero AA gray halo dust & zero invisible white fill bloat
    gray_aa = [
        s for s in plan.strokes
        if not s.is_bucket_fill
        and max(s.color_rgb) - min(s.color_rgb) <= 12
        and 75 <= (sum(s.color_rgb) / 3.0) <= 235
    ]
    white_fills = [s for s in plan.strokes if s.pass_name.startswith(("1", "2")) and min(s.color_rgb) >= 246]
    assert len(gray_aa) == 0, f"Expected 0 gray AA halo strokes, got {len(gray_aa)}"
    assert len(white_fills) == 0, f"Expected 0 invisible white fill strokes, got {len(white_fills)}"

    # 3. Multi-character hand-holding order: Char 0 completes before Char 1 completes before Char 2!
    c0_ink = [i for i in ink_idx if plan.strokes[i].region_tag.startswith("char_0")]
    c1_ink = [i for i in ink_idx if plan.strokes[i].region_tag.startswith("char_1")]
    c2_ink = [i for i in ink_idx if plan.strokes[i].region_tag.startswith("char_2")]
    assert c0_ink and c1_ink and c2_ink, "Expected all 3 hand-holding characters to be separated into char_0/1/2!"
    assert max(c0_ink) < min(c1_ink), "Char 0 ink must finish before Char 1!"
    assert max(c1_ink) < min(c2_ink), "Char 1 ink must finish before Char 2!"

    # 4. Smooth flowing outlines (NOT chopped 2-4px RLE micro-ticks!)
    ink_arcs_px = [
        sum(
            ((s.points[k][0] - s.points[k - 1][0]) ** 2 + (s.points[k][1] - s.points[k - 1][1]) ** 2) ** 0.5
            for k in range(1, len(s.points))
        )
        * 384.0
        for s in (plan.strokes[i] for i in ink_idx)
        if len(s.points) >= 2
    ]
    assert float(np.percentile(ink_arcs_px, 90)) >= 28.0, "Expected long flowing vector curves on outlines!"
