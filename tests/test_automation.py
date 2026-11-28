"""Automated tests for RoArt Win32 automation, 60FPS zero-stray-line invariant, SafeZones, and Podiums auto-detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from roart.automation import (
    DrawingExecutor,
    GlobalHotkeyMonitor,
    HighResTimer,
    RecordingMockBackend,
    detect_podiums_layout,
)
from roart.models import PaintPlan, RenderStats, Stroke, TIMING_PRESETS, TimingProfile
from roart.profiles import default_podiums_profile
from tests.mock_whiteboard import MockRobloxPodiumsWhiteboard


def _make_plan(strokes: list[Stroke]) -> PaintPlan:
    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    stats = RenderStats(
        stroke_count=len(strokes),
        point_count=sum(len(s.points) for s in strokes),
        color_count=len({s.color_rgb for s in strokes}),
        color_switches=len({s.color_rgb for s in strokes}),
        brush_switches=1,
        estimated_seconds=1.0,
        ssim_score=0.95,
        psnr_db=30.0,
        mean_delta_e=2.0,
    )
    return PaintPlan(
        strokes=strokes,
        palette_rgb=list({s.color_rgb for s in strokes}),
        background_rgb=(255, 255, 255),
        styled_image=blank,
        simulated_canvas=blank,
        stats=stats,
        canvas_res=64,
    )


def test_zero_stray_lines_and_zero_button_hits_on_60fps_mock_whiteboard() -> None:
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)
    executor = DrawingExecutor(backend=backend)

    # Deliberately include strokes that cross EVERY Podiums overlay button
    # (Undo/Redo, Red Trash, Brush Slider, Tool Dock) + normal strokes + bucket fill!
    strokes = [
        Stroke(points=[(0.05, 0.05)], color_rgb=(245, 248, 252), brush_diameter_frac=0.06, is_bucket_fill=True, pass_name="Bucket"),
        # Crosses Undo/Redo & Red Trash at top
        Stroke(points=[(0.02, 0.05), (0.50, 0.05), (0.95, 0.05)], color_rgb=(220, 40, 40), brush_diameter_frac=0.03, brush_tier_idx=0, pass_name="Coarse"),
        # Crosses Brush Slider on left and Tool Dock on right
        Stroke(points=[(0.02, 0.50), (0.50, 0.50), (0.95, 0.50)], color_rgb=(30, 120, 230), brush_diameter_frac=0.015, brush_tier_idx=1, pass_name="Mid"),
        # Rapid disconnected dots/dashes across safe interior
        Stroke(points=[(0.25, 0.25), (0.35, 0.25)], color_rgb=(20, 20, 20), brush_diameter_frac=0.008, brush_tier_idx=2, pass_name="Fine"),
        Stroke(points=[(0.72, 0.80)], color_rgb=(20, 20, 20), brush_diameter_frac=0.008, brush_tier_idx=2, pass_name="Fine"),
        Stroke(points=[(0.30, 0.78), (0.65, 0.22)], color_rgb=(180, 140, 40), brush_diameter_frac=0.008, brush_tier_idx=2, pass_name="Fine"),
    ]
    plan = _make_plan(strokes)

    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert not backend.is_down

    # Replay raw Win32 event log on our 60 FPS Roblox Podiums simulator!
    sim = MockRobloxPodiumsWhiteboard(profile, screen_w=1920, screen_h=1080, canvas_res=384, fps=60.0)
    report = sim.replay(backend.events)

    assert report.stray_bridge_count == 0, f"Detected stray bridge lines: {report.stray_bridge_count}"
    assert report.trash_wipes == 0, "Stroke accidentally hit Trash and wiped canvas!"
    assert report.button_violations == [], f"Touched overlay buttons: {report.button_violations}"
    assert report.bucket_fills == 1
    assert report.strokes_rendered >= 4
    assert not report.final_mouse_down


def test_hsv_color_mode_and_timing_diagnostic() -> None:
    profile = default_podiums_profile()
    profile.color_mode = "hsv"
    timing = TIMING_PRESETS["turbo"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)
    executor = DrawingExecutor(backend=backend)

    diag = executor.run_timing_diagnostic(profile, timing, countdown_s=0.0)
    assert diag.state == "finished"
    assert not backend.is_down

    sim = MockRobloxPodiumsWhiteboard(profile, screen_w=1920, screen_h=1080, canvas_res=384, fps=120.0)
    report = sim.replay(backend.events)
    assert report.stray_bridge_count == 0
    assert report.button_violations == []
    assert report.strokes_rendered == 5


def test_podiums_auto_detect_on_real_screenshot() -> None:
    sample = Path(
        r"C:\Users\zhd75\.gemini\antigravity\brain\54330de5-5388-409c-8f96-4c5e92bbacfe\.user_uploaded\media_1795873422397_3bcee559.png"
    )
    if not sample.exists():
        return
    arr = np.asarray(Image.open(sample).convert("RGB"), dtype=np.uint8)
    prof = detect_podiums_layout(arr)
    assert prof is not None
    assert abs(prof.canvas_rect.x0 - 0.2236) < 0.015
    assert abs(prof.canvas_rect.y0 - 0.2091) < 0.015
    assert abs(prof.canvas_rect.x1 - 0.5381) < 0.015
    assert abs(prof.canvas_rect.y1 - 0.7700) < 0.015
    assert prof.hsv_hue_reversed is True
    assert prof.brush_min_value == 3
    assert prof.brush_max_value == 60
    assert len(prof.safe_zones) == 4


def test_highres_timer_and_hotkeys_lifecycle() -> None:
    with HighResTimer():
        HighResTimer.precise_sleep_ms(3.0)
    mon = GlobalHotkeyMonitor(on_pause_toggle=lambda: None, on_stop=lambda: None)
    mon.start()
    mon.start()
    mon.stop()
    mon.stop()
