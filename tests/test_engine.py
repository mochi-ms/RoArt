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

    plan = build_paint_plan(src, StyleConfig(), render_cfg, profile, timing)
    assert plan.stats.clipped_strokes == 0
    assert plan.stats.ssim_score >= 0.80
    assert plan.stats.estimated_seconds < 300.0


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
