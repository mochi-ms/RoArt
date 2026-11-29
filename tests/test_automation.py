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
        if 950 <= x0 <= 1040 and y0 < 560:
            # Right Tool Dock pencil button crop (12x22): already active bright white!
            return np.full((h, w, 3), (246, 246, 246), dtype=np.uint8)
        if x0 > 1150:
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


def test_pencil_auto_activated_when_bucket_left_selected() -> None:
    """If user left Bucket/Eraser active on Podiums, executor must detect dark pencil icon and click it."""
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = True
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=2560, height=1440, realtime=False)
    px_btn, py_btn = profile.pencil_btn.to_pixels(2560, 1440, 0, 0)

    pencil_reads = {"n": 0}

    def fake_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if abs(cx - px_btn) <= 20 and abs(cy - py_btn) <= 20:
            pencil_reads["n"] += 1
            # First read: dark inactive (Bucket was left on!); after click: bright white active!
            val = 30 if pencil_reads["n"] == 1 else 248
            return np.full((h, w, 3), (val, val, val), dtype=np.uint8)
        if h <= 20:
            return np.full((h, w, 3), (45, 95, 210), dtype=np.uint8)
        strip = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)
        strip[int(h * 0.5) :, :, :] = 248
        return strip

    executor = DrawingExecutor(backend=backend, screen_sampler=fake_sampler)
    plan = _make_plan([
        Stroke(points=[(0.35, 0.45), (0.65, 0.45)], color_rgb=(45, 95, 210), brush_diameter_frac=0.0423)
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert pencil_reads["n"] >= 2

    # Confirm an actual click landed right on pencil_btn!
    pos = (0, 0)
    clicked_pencil = False
    for _, et, args in backend.events:
        if et == "move_to":
            pos = args
        elif et == "left_down" and abs(pos[0] - px_btn) <= 4 and abs(pos[1] - py_btn) <= 4:
            clicked_pencil = True
    assert clicked_pencil, "Expected executor to click pencil_btn when Bucket/Eraser was left active!"


def test_zero_canvas_crossing_and_zero_left_margin_smear_on_slider_and_hex() -> None:
    """Verify slider skips 7px left white margin, slider->Hex routes above canvas, and canvas->Hex exits to dark gap."""
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = False
    timing = TIMING_PRESETS["balanced"]
    scr_w, scr_h = 2560, 1440
    backend = RecordingMockBackend(width=scr_w, height=scr_h, realtime=False)
    executor = DrawingExecutor(backend=backend)

    strokes = [
        Stroke(points=[(0.30, 0.45), (0.50, 0.45)], color_rgb=(25, 10, 8), brush_diameter_frac=0.0423, brush_tier_idx=0),
        Stroke(points=[(0.40, 0.65), (0.65, 0.65)], color_rgb=(60, 25, 18), brush_diameter_frac=0.0423, brush_tier_idx=0),
        Stroke(points=[(0.45, 0.55), (0.55, 0.55)], color_rgb=(210, 160, 120), brush_diameter_frac=0.0170, brush_tier_idx=1),
        Stroke(points=[(0.48, 0.52), (0.52, 0.52)], color_rgb=(20, 20, 24), brush_diameter_frac=0.0056, brush_tier_idx=2),
    ]
    res = executor.execute(_make_plan(strokes), profile, timing, countdown_s=0.0)
    assert res.state == "finished"

    cx0, cy0, cx1, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, 0, 0)
    sl_x, _ = profile.slider_top.to_pixels(scr_w, scr_h, 0, 0)
    hx, hy = profile.hex_input.to_pixels(scr_w, scr_h, 0, 0)

    # 1) ZERO move_to events may EVER land in the narrow left white margin between cx0 and slider pill (sl_x - 16)!
    left_gap_hits = [
        args for _, et, args in backend.events
        if et == "move_to" and (cx0 <= args[0] <= sl_x - 16) and (cy0 <= args[1] <= cy1)
    ]
    assert left_gap_hits == [], f"Slider entry/exit stepped into 7px left white canvas margin: {left_gap_hits}"

    # 2) Before EVERY Hex click (left_down at hx, hy), the previous >=2 moves must be strictly outside canvas_rect!
    pos = (0, 0)
    recent_moves: list[tuple[int, int]] = []
    hex_clicks_checked = 0
    for _, et, args in backend.events:
        if et == "move_to":
            pos = args
            recent_moves.append(args)
        elif et == "left_down" and abs(pos[0] - hx) <= 4 and abs(pos[1] - hy) <= 4:
            hex_clicks_checked += 1
            # Inspect the last 4 moves before clicking Hex (gap exit + 1px gap confirm + jump + wiggle)
            assert len(recent_moves) >= 4
            for mx, my in recent_moves[-4:]:
                in_canvas = (cx0 <= mx <= cx1) and (cy0 <= my <= cy1)
                assert not in_canvas, f"Move {(mx, my)} landed inside whiteboard right before Hex click!"
    assert hex_clicks_checked >= 8  # 4 color switches x 2 double-click downs


def test_slider_fill_ratio_ignores_center_white_digit_at_brush_3() -> None:
    """White-outlined '3' digit at slider center must NOT read as Brush 8-9 or trigger false retries."""
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = True
    scr_w, scr_h = 2560, 1440
    backend = RecordingMockBackend(width=scr_w, height=scr_h, realtime=False)

    def digit_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        crop = np.full((h, w, 3), (15, 15, 15), dtype=np.uint8)
        # Paint a bright white-outlined "3" strictly in the center columns near bottom (~9% up)
        mid = w // 2
        digit_half = max(2, min(6, w // 4))
        crop[max(0, h - 30) : max(0, h - 8), max(0, mid - digit_half) : min(w, mid + digit_half + 1), :] = 245
        return crop

    executor = DrawingExecutor(backend=backend, screen_sampler=digit_sampler)
    ratio = executor._read_slider_fill_ratio(profile, 0, 0, scr_w, scr_h)
    assert ratio is not None
    assert ratio <= 0.01, f"Center '3' digit fooled slider fill reader into reading {ratio:.3f}!"


def test_slider_starts_in_black_track_and_varies_retry_coords_when_stuck() -> None:
    """Brush slider must start strictly above bar_top (black track) and vary (x, y) if stuck."""
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = True
    timing = TIMING_PRESETS["balanced"]
    scr_w, scr_h = 2560, 1440
    backend = RecordingMockBackend(width=scr_w, height=scr_h, realtime=False)

    cx0, cy0, _, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, 0, 0)
    top_x, top_y = profile.slider_top.to_pixels(scr_w, scr_h, 0, 0)
    bot_x, bot_y = profile.slider_bottom.to_pixels(scr_w, scr_h, 0, 0)
    sl_cx = int(round((top_x + bot_x) * 0.5))
    # Simulate Brush 12 (ratio = 0.16) -> Brush 3 (target_t = 0.0); Attempt 0 stays stuck, Retry 1 succeeds!
    bar_top_12 = int(round(bot_y + 0.16 * (top_y - bot_y)))

    slider_reads = {"n": 0}

    def stuck_once_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        if h <= 20:
            return np.full((h, w, 3), (30, 30, 35), dtype=np.uint8)
        if x0 > 1200:
            return np.full((h, w, 3), (245, 245, 245), dtype=np.uint8)
        slider_reads["n"] += 1
        strip = np.full((h, w, 3), (16, 16, 16), dtype=np.uint8)
        # Reads 1 (pre-check) and 2 (after Attempt 0): stuck at 0.16; Read 3 (after Retry 1): Brush 3!
        if slider_reads["n"] <= 2:
            fill_rows = int(round(h * 0.16))
            strip[h - fill_rows :, :, :] = 248
        return strip

    executor = DrawingExecutor(backend=backend, screen_sampler=stuck_once_sampler)
    plan = _make_plan([
        Stroke(points=[(0.40, 0.50), (0.55, 0.50)], color_rgb=(30, 30, 35), brush_diameter_frac=0.0056)
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert slider_reads["n"] == 3

    # Extract all left_down coordinates that landed on the brush slider
    pos = (0, 0)
    slider_downs: list[tuple[int, int]] = []
    for _, et, args in backend.events:
        if et == "move_to":
            pos = args
        elif et == "left_down" and abs(pos[0] - sl_cx) <= 12 and top_y - 10 <= pos[1] <= bot_y + 10:
            slider_downs.append(pos)

    assert len(slider_downs) == 2, f"Expected 2 slider attempts (initial + 1 stuck retry), got {slider_downs}"
    # Attempt 0 MUST start strictly above bar_top_12 inside the exposed black track (never on white FillBar!)
    assert slider_downs[0][1] <= bar_top_12 - 14, (
        f"Attempt 0 clicked too close to / inside white FillBar: down_y={slider_downs[0][1]}, bar_top={bar_top_12}"
    )
    # Retry 1 MUST NOT repeat the exact same (x, y) when slider didn't budge!
    assert slider_downs[1] != slider_downs[0], f"Retry repeated exact same stuck pixel {slider_downs[0]}!"
    assert slider_downs[1][1] <= bar_top_12 - 14

    # Still ZERO moves in the narrow 7px left white canvas margin!
    left_gap_hits = [
        args for _, et, args in backend.events
        if et == "move_to" and (cx0 <= args[0] <= sl_cx - 16) and (cy0 <= args[1] <= cy1)
    ]
    assert left_gap_hits == []


def test_hsv_pick_sets_square_before_value_bar_and_preserves_dark_hue() -> None:
    """HSV square MUST run BEFORE Value bar (Podiums resets V=1 on HSV click) and never lose dark Hue."""
    import colorsys

    profile = default_podiums_profile()
    profile.color_mode = "hsv"
    profile.verify_live_feedback = False
    timing = TIMING_PRESETS["balanced"]
    scr_w, scr_h = 2560, 1440
    backend = RecordingMockBackend(width=scr_w, height=scr_h, realtime=False)
    executor = DrawingExecutor(backend=backend)

    # Exact dark navy from Doraemon (#102F59) that previously snapped to #f9ffff white
    dark_navy = (16, 47, 89)
    res = executor.execute(
        _make_plan([Stroke(points=[(0.40, 0.50), (0.55, 0.50)], color_rgb=dark_navy, brush_diameter_frac=0.04)]),
        profile,
        timing,
        countdown_s=0.0,
    )
    assert res.state == "finished"

    hx0, hy0, hx1, hy1 = profile.hsv_square.to_pixel_rect(scr_w, scr_h, 0, 0)
    vx0, vy0, vx1, vy1 = profile.value_bar.to_pixel_rect(scr_w, scr_h, 0, 0)
    pos = (0, 0)
    first_hsv_idx: int | None = None
    first_val_idx: int | None = None
    for idx, (_, et, args) in enumerate(backend.events):
        if et == "move_to":
            pos = args
        elif et == "left_down":
            if hx0 <= pos[0] <= hx1 and hy0 <= pos[1] <= hy1 and first_hsv_idx is None:
                first_hsv_idx = idx
            if vx0 - 4 <= pos[0] <= vx1 + 4 and vy0 - 4 <= pos[1] <= vy1 + 4 and first_val_idx is None:
                first_val_idx = idx

    assert first_hsv_idx is not None and first_val_idx is not None
    assert first_hsv_idx < first_val_idx, "HSV square must be dragged BEFORE Value bar so V is not reset to 1.0!"

    # Verify _compensated_hsv_target_rgb NEVER collapses dark chromatic target into (0, 0, 0)
    comp = DrawingExecutor._compensated_hsv_target_rgb(dark_navy, (43, 143, 253))
    assert max(comp) >= 10, f"Compensated RGB collapsed to black {comp}, destroying Hue & Sat!"
    _, comp_s, _ = colorsys.rgb_to_hsv(comp[0] / 255.0, comp[1] / 255.0, comp[2] / 255.0)
    assert comp_s >= 0.40, f"Compensated saturation lost ({comp_s:.2f}) -> would drag HSV to white!"


def test_exact_brush_digit_verification_corrects_12_to_11() -> None:
    """When screen prints '12' for target Brush 11 (even if bar height is close), nudge until exact 11!"""
    from roart.automation.executor import _PODIUMS_DIGIT_RAW

    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = True
    timing = TIMING_PRESETS["balanced"]
    scr_w, scr_h = 2560, 1440
    backend = RecordingMockBackend(width=scr_w, height=scr_h, realtime=False)

    top_x, top_y = profile.slider_top.to_pixels(scr_w, scr_h, 0, 0)
    bot_x, bot_y = profile.slider_bottom.to_pixels(scr_w, scr_h, 0, 0)
    sl_cx = int(round((top_x + bot_x) * 0.5))
    track_h = bot_y - top_y

    def render_slider_with_digits(h: int, w: int, fill_frac: float, text: str) -> np.ndarray:
        crop = np.full((h, w, 3), (16, 16, 16), dtype=np.uint8)
        fill_rows = int(round(min(h, track_h) * fill_frac))
        if fill_rows > 0:
            crop[max(0, min(h, track_h) - fill_rows) :, :, :] = 250
        # Render exact Podiums 8x12 templates scaled cleanly inside bottom digit band
        gh = max(12, int(round(track_h * 0.056)))
        gw_wide = max(8, int(round(gh * 0.78)))
        gw_one = max(5, int(round(gh * 0.40)))
        gap = max(2, int(round(gh * 0.16)))
        widths = [gw_one if ch == "1" else gw_wide for ch in text]
        total_w = sum(widths) + gap * (len(text) - 1)
        cur_x = max(2, (w - total_w) // 2)
        y_top = max(2, min(h, track_h) - int(round(track_h * 0.088)))
        for ch, gw in zip(text, widths):
            arr = np.fromiter((int(c) for c in _PODIUMS_DIGIT_RAW[ch]), dtype=np.float32).reshape(12, 8)
            img = Image.fromarray(np.clip(255.0 - arr * (240.0 / 9.0), 10.0, 255.0).astype(np.uint8))
            patch = np.asarray(img.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.uint8)
            y1 = min(h - 2, y_top + gh)
            x1 = min(w - 2, cur_x + gw)
            crop[y_top:y1, cur_x:x1, :] = patch[: y1 - y_top, : x1 - cur_x, None]
            cur_x += gw + gap
        return crop

    # Target Brush 11: target_t = (11 - 3) / 57 = 0.14035 -> diameter_frac = 0.0056 + 0.14035*(0.079-0.0056)
    target_frac = profile.brush_min_diameter_frac + (8.0 / 57.0) * (
        profile.brush_max_diameter_frac - profile.brush_min_diameter_frac
    )
    reads = {"n": 0}

    def digit_feedback_sampler(bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        if h <= 20:
            return np.full((h, w, 3), (40, 40, 50), dtype=np.uint8)
        if x0 > 1200:
            return np.full((h, w, 3), (248, 248, 248), dtype=np.uint8)
        reads["n"] += 1
        if reads["n"] == 1:
            # Pre-check: starts at Brush 31
            return render_slider_with_digits(h, w, 0.49, "31")
        if reads["n"] == 2:
            # After Attempt 0: bar height is ~0.145 (close to 11!) BUT screen literally says "12"!
            return render_slider_with_digits(h, w, 0.145, "12")
        # After micro-nudge downward: screen now literally says "11"!
        return render_slider_with_digits(h, w, 0.140, "11")

    executor = DrawingExecutor(backend=backend, screen_sampler=digit_feedback_sampler)
    plan = _make_plan([
        Stroke(points=[(0.40, 0.50), (0.55, 0.50)], color_rgb=(40, 40, 50), brush_diameter_frac=target_frac)
    ])
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"
    assert reads["n"] == 3, f"Expected pre-check(31) + post-drag(12->rejected!) + post-nudge(11->exact!), got {reads['n']}"

    # Verify the second drag aimed LOWER (larger Y -> smaller brush) than the first drag!
    pos = (0, 0)
    in_slider = False
    drag_end_ys: list[int] = []
    for _, et, args in backend.events:
        if et == "move_to":
            pos = args
        elif et == "left_down" and abs(pos[0] - sl_cx) <= 12 and top_y - 10 <= pos[1] <= bot_y + 10:
            in_slider = True
        elif et == "left_up" and in_slider:
            drag_end_ys.append(pos[1])
            in_slider = False

    assert len(drag_end_ys) == 2
    assert drag_end_ys[1] > drag_end_ys[0], f"Expected downward nudge from 12->11, got {drag_end_ys}"
    assert executor._slider_y_bias_px > 0, "Expected positive learned Y bias after correcting 12 -> 11"


def test_short_dots_and_vertical_ticks_have_zero_horizontal_whiskers() -> None:
    """Short vertical ticks stay strictly vertical and round dots stay <=2px radius (zero horizontal '털선'!)."""
    profile = default_podiums_profile()
    profile.color_mode = "hex"
    profile.verify_live_feedback = False
    timing = TIMING_PRESETS["balanced"]
    backend = RecordingMockBackend(width=1920, height=1080, realtime=False)
    executor = DrawingExecutor(backend=backend)

    # Stroke 0: Pure single-point round dot (e.g. eye pupil / catchlight)
    # Stroke 1: Short 3px vertical tick (e.g. eyelash / vertical outline segment)
    strokes = [
        Stroke(points=[(0.45, 0.50)], color_rgb=(20, 20, 20), brush_diameter_frac=0.008),
        Stroke(points=[(0.55, 0.50), (0.55, 0.504)], color_rgb=(20, 20, 20), brush_diameter_frac=0.008),
    ]
    plan = _make_plan(strokes)
    res = executor.execute(plan, profile, timing, countdown_s=0.0)
    assert res.state == "finished"

    # Extract active-drag point sequences for the final 2 canvas strokes
    pos = (0, 0)
    in_down = False
    drag_paths: list[list[tuple[int, int]]] = []
    cur_path: list[tuple[int, int]] = []
    for _, et, args in backend.events:
        if et == "move_to":
            pos = args
            if in_down:
                cur_path.append(pos)
        elif et == "left_down":
            in_down = True
            cur_path = [pos]
        elif et == "left_up" and in_down:
            in_down = False
            drag_paths.append(cur_path)

    dot_path, vert_path = drag_paths[-2], drag_paths[-1]

    # Pure round dot: >=5px anti-bridge travel & >=2 moves, strictly inside <=2px radius (zero 4px whisker!)
    dot_travel = sum(
        ((dot_path[i][0] - dot_path[i - 1][0]) ** 2 + (dot_path[i][1] - dot_path[i - 1][1]) ** 2) ** 0.5
        for i in range(1, len(dot_path))
    )
    dot_max_dx = max(abs(p[0] - dot_path[0][0]) for p in dot_path)
    dot_max_dy = max(abs(p[1] - dot_path[0][1]) for p in dot_path)
    assert len(dot_path) - 1 >= 2
    assert dot_travel >= 5.0
    assert dot_max_dx <= 2 and dot_max_dy <= 2, f"Round dot smeared beyond 2px radius: dx={dot_max_dx}, dy={dot_max_dy}"

    # Short vertical tick: >=5px anti-bridge travel & ZERO horizontal deviation (max_dx == 0)!
    vert_travel = sum(
        ((vert_path[i][0] - vert_path[i - 1][0]) ** 2 + (vert_path[i][1] - vert_path[i - 1][1]) ** 2) ** 0.5
        for i in range(1, len(vert_path))
    )
    vert_max_dx = max(abs(p[0] - vert_path[0][0]) for p in vert_path)
    assert len(vert_path) - 1 >= 2
    assert vert_travel >= 5.0
    assert vert_max_dx == 0, f"Vertical tick smeared horizontally by {vert_max_dx}px!"
