"""Automated tests for RoArt Win32 automation, 60FPS zero-stray-line invariant, closed-loop verification, SafeZones, and Podiums auto-detection."""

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
from roart.models import NormalizedRect, PaintPlan, RenderStats, Stroke, TIMING_PRESETS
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
        Stroke(points=[(0.05, 0.05)], color_rgb=(240, 244, 248), brush_diameter_frac=0.04, is_bucket_fill=True, pass_name="Bucket"),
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


def test_hsv_color_mode_and_multicolor_timing_diagnostic() -> None:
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


def test_closed_loop_brush_and_color_auto_retry() -> None:
    profile = default_podiums_profile()
    profile.color_mode = "hsv"
    profile.verify_live_feedback = True
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)

    # First read returns stuck-black swatch & wrong slider fill; second read returns exact match!
    swatch_calls = {"n": 0}
    slider_calls = {"n": 0}
    knob_calls = {"n": 0}

    def fake_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        if h <= 20:
            # Color swatch crop (10x10): stay stuck black across attempt 1's 2 polls, recover on attempt 2!
            swatch_calls["n"] += 1
            if swatch_calls["n"] <= 2:
                return np.full((h, w, 3), (3, 3, 3), dtype=np.uint8)  # stuck black -> triggers retry!
            return np.full((h, w, 3), (225, 55, 65), dtype=np.uint8)  # recovered red!
        if x0 > 900:
            # Right-side Value bar red-knob crop: put vivid red knob near top (y=12)
            knob_calls["n"] += 1
            crop = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)
            crop[10:18, max(0, w - 8) : w, :] = (235, 22, 22)
            return crop
        # Left-side vertical brush slider strip (pre-check + post-drag + post-retry)
        slider_calls["n"] += 1
        strip = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)
        fill_frac = 0.05 if slider_calls["n"] <= 2 else 0.50
        fill_rows = int(round(h * fill_frac))
        if fill_rows > 0:
            strip[h - fill_rows :, :, :] = 248
        return strip

    executor = DrawingExecutor(backend=backend, screen_sampler=fake_sampler)
    plan = _make_plan([
        Stroke(
            points=[(0.35, 0.45), (0.65, 0.45)],
            color_rgb=(225, 55, 65),
            brush_diameter_frac=0.0423,  # ~50% of 0.0056..0.0790
            brush_tier_idx=0,
        )
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert swatch_calls["n"] == 3  # 2 failed polls on attempt 1 + 1 passing poll on retry
    assert slider_calls["n"] == 3  # pre-check + post-drag + 1 auto-retry
    assert knob_calls["n"] == 2  # detected live red Value-bar knob on both attempts
    assert "브러시" in res.current_pass and "#E13741" in res.current_pass


def test_custom_draw_rect_keeps_all_strokes_inside_user_box() -> None:
    profile = default_podiums_profile()
    profile.draw_rect = NormalizedRect(0.30, 0.35, 0.46, 0.65)
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)
    executor = DrawingExecutor(backend=backend)

    plan = _make_plan([
        Stroke(points=[(0.0, 0.0), (1.0, 1.0)], color_rgb=(40, 120, 220), brush_diameter_frac=0.015)
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    sim = MockRobloxPodiumsWhiteboard(profile, screen_w=1920, screen_h=1080, canvas_res=384, fps=60.0)
    report = sim.replay(backend.events)
    assert report.stray_bridge_count == 0
    assert report.button_violations == []
    assert report.strokes_rendered == 1


def test_closed_loop_hex_paste_retry_and_hsv_fallback() -> None:
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = True
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)

    # First Hex paste is swallowed (swatch stays black); second retry succeeds cleanly!
    swatch_calls = {"n": 0}

    def fake_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        if h <= 20:
            # First Hex paste is swallowed across all 3 polls; retry with alt format succeeds!
            swatch_calls["n"] += 1
            if swatch_calls["n"] <= 3:
                return np.full((h, w, 3), (0, 0, 0), dtype=np.uint8)
            return np.full((h, w, 3), (221, 148, 14), dtype=np.uint8)
        # Brush slider already matches target
        strip = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)
        fill_rows = int(round(h * 0.50))
        strip[h - fill_rows :, :, :] = 248
        return strip

    executor = DrawingExecutor(backend=backend, screen_sampler=fake_sampler)
    plan = _make_plan([
        Stroke(
            points=[(0.35, 0.45), (0.65, 0.45)],
            color_rgb=(221, 148, 14),
            brush_diameter_frac=0.059,
            brush_tier_idx=0,
        )
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert swatch_calls["n"] == 4  # 3 failed polls on attempt 1 + 1 passing poll on retry
    assert backend.pasted_texts == ["#DD940E", "DD940E"]

    # Verify Attempt 1 performed a TRUE tight double-click (two left_down events with 0 move_to between them!)
    first_paste_idx = next(i for i, (_, et, _) in enumerate(backend.events) if et == "paste_text_and_enter")
    pre_paste_downs = [i for i in range(first_paste_idx) if backend.events[i][1] == "left_down"]
    assert len(pre_paste_downs) >= 2
    d1, d2 = pre_paste_downs[-2], pre_paste_downs[-1]
    between = [ev[1] for ev in backend.events[d1 + 1 : d2]]
    assert "move_to" not in between, f"Expected tight double-click with 0 move_to between clicks, got {between}"

    # Also verify pen-UP hover glide happens BEFORE left_down when returning from Hex box to canvas!
    paste_idx = max(i for i, (_, et, _) in enumerate(backend.events) if et == "paste_text_and_enter")
    first_canvas_down = next(
        i for i in range(paste_idx + 1, len(backend.events)) if backend.events[i][1] == "left_down"
    )
    pen_up_moves = [
        ev for ev in backend.events[paste_idx + 1 : first_canvas_down] if ev[1] == "move_to"
    ]
    assert len(pen_up_moves) >= 5, f"Expected smooth pen-UP hover glide + wiggle, got {len(pen_up_moves)} moves"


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
    assert prof.color_mode == "hsv"
    assert prof.brush_min_value == 3
    assert prof.brush_max_value == 60
    assert prof.verify_live_feedback is True
    assert len(prof.safe_zones) == 4


def test_highres_timer_and_hotkeys_lifecycle() -> None:
    with HighResTimer():
        HighResTimer.precise_sleep_ms(3.0)
    mon = GlobalHotkeyMonitor(on_pause_toggle=lambda: None, on_stop=lambda: None)
    mon.start()
    mon.start()
    mon.stop()
    mon.stop()


def test_short_dots_enforce_min_drag_and_hover_wiggle_anti_bridge() -> None:
    """Every short <=2px dot must get >=2 pen-UP hover moves and >=5px active drag to kill Podiums bridges."""
    profile = default_podiums_profile()
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=2560, height=1440, realtime=False)
    executor = DrawingExecutor(backend=backend)
    dots = [
        Stroke(
            points=[(0.40 + i * 0.015, 0.50), (0.40 + i * 0.015 + 0.001, 0.50)],
            color_rgb=(20, 20, 30),
            brush_diameter_frac=0.0065,
        )
        for i in range(5)
    ]
    res = executor.execute(_make_plan(dots), profile, timing, countdown_s=0.0)
    assert res.state == "finished"

    pos = (0, 0)
    in_down = False
    pre_up_moves = 0
    canvas_strokes: list[tuple[int, int, float]] = []
    cur_travel = 0.0
    cur_moves = 0
    cur_pre = 0
    for _, et, args in backend.events:
        if et == "move_to":
            if in_down:
                cur_travel += ((args[0] - pos[0]) ** 2 + (args[1] - pos[1]) ** 2) ** 0.5
                cur_moves += 1
            else:
                pre_up_moves += 1
            pos = args
        elif et == "left_down":
            in_down = True
            cur_travel = 0.0
            cur_moves = 0
            cur_pre = pre_up_moves
        elif et == "left_up" and in_down:
            in_down = False
            canvas_strokes.append((cur_pre, cur_moves, cur_travel))
            pre_up_moves = 0

    for pre_m, drag_m, travel in canvas_strokes[-5:]:
        assert pre_m >= 2, f"Expected >=2 pen-UP hover-wiggle moves before down, got {pre_m}"
        assert drag_m >= 2, f"Expected >=2 active drag moves, got {drag_m}"
        assert travel >= 5.0, f"Expected >=5px active drag travel to reset Podiums lastPos, got {travel:.1f}px"
