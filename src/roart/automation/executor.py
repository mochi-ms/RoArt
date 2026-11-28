"""Frame-synchronized drawing execution engine with zero-stray-line state machine."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Literal

import numpy as np

from roart.automation.win32_input import HighResTimer, InputBackend, Win32InputBackend
from roart.models import (
    PaintPlan,
    RenderStats,
    SafeZone,
    Stroke,
    TimingProfile,
    WhiteboardProfile,
)


@dataclass
class ExecutionProgress:
    """Real-time progress snapshot emitted during drawing execution."""

    stroke_index: int
    total_strokes: int
    elapsed_s: float
    remaining_s: float
    current_color_rgb: tuple[int, int, int]
    current_pass: str
    state: Literal["idle", "countdown", "running", "paused", "stopped", "finished", "error"]
    message: str = ""


class DrawingExecutor:
    """Thread-safe, frame-synchronized stroke executor guaranteeing zero stray lines."""

    def __init__(self, backend: InputBackend | None = None) -> None:
        self.backend: InputBackend = backend if backend is not None else Win32InputBackend()
        self._lock = threading.Lock()
        self._running = False
        self._paused = False
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._button_down = False
        self._last_cmd_pos: tuple[int, int] | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause(self) -> None:
        """Pause execution safely (lifts mouse button before waiting)."""
        with self._lock:
            if not self._paused:
                self._paused = True
                self._resume_event.clear()

    def resume(self) -> None:
        """Resume a paused execution."""
        with self._lock:
            if self._paused:
                self._paused = False
                self._resume_event.set()

    def toggle_pause(self) -> None:
        """Atomically toggle pause/resume state."""
        with self._lock:
            if self._paused:
                self._paused = False
                self._resume_event.set()
            else:
                self._paused = True
                self._resume_event.clear()

    def stop(self) -> None:
        """Immediately signal execution to stop and release mouse button."""
        with self._lock:
            self._stop_event.set()
            self._paused = False
            self._resume_event.set()

    # ------------------------------------------------------------------
    # Low-level tracked input primitives
    # ------------------------------------------------------------------
    def _move_tracked(self, x: int, y: int) -> None:
        ix, iy = int(x), int(y)
        self.backend.move_to(ix, iy)
        self._last_cmd_pos = (ix, iy)

    def _press_down(self) -> None:
        self.backend.left_down()
        self._button_down = True

    def _release_up(self, wait_ms: float) -> None:
        try:
            self.backend.left_up()
        finally:
            self._button_down = False
        if wait_ms > 0.0:
            self.backend.sleep_ms(wait_ms)

    def _safe_click(
        self,
        x: int,
        y: int,
        move_settle_ms: float,
        hold_ms: float,
        after_up_ms: float,
    ) -> None:
        self._move_tracked(x, y)
        if move_settle_ms > 0.0:
            self.backend.sleep_ms(move_settle_ms)
        self._press_down()
        try:
            if hold_ms > 0.0:
                self.backend.sleep_ms(hold_ms)
        finally:
            self._release_up(after_up_ms)

    # ------------------------------------------------------------------
    # SafeZone hardware guardrails
    # ------------------------------------------------------------------
    @staticmethod
    def _active_safe_zones(profile: WhiteboardProfile) -> list[SafeZone]:
        if not profile.use_safe_zones:
            return []
        return [z for z in profile.safe_zones if z.enabled]

    @staticmethod
    def _is_norm_in_safe_zone(u: float, v: float, zones: list[SafeZone]) -> bool:
        return any(z.rect.contains(u, v) for z in zones)

    @staticmethod
    def _is_pixel_in_safe_zone(
        px: int,
        py: int,
        cx0: int,
        cy0: int,
        cw: int,
        ch: int,
        zones: list[SafeZone],
    ) -> bool:
        if not zones:
            return False
        u = (px - cx0) / float(max(1, cw))
        v = (py - cy0) / float(max(1, ch))
        return any(z.rect.contains(u, v) for z in zones)

    @staticmethod
    def _canvas_to_screen(
        u: float, v: float, cx0: int, cy0: int, cw: int, ch: int
    ) -> tuple[int, int]:
        cu = max(0.0, min(1.0, float(u)))
        cv = max(0.0, min(1.0, float(v)))
        return (int(round(cx0 + cu * cw)), int(round(cy0 + cv * ch)))

    def _build_safe_pixel_polylines(
        self,
        stroke: Stroke,
        cx0: int,
        cy0: int,
        cw: int,
        ch: int,
        step_px: float,
        zones: list[SafeZone],
    ) -> list[list[tuple[int, int]]]:
        """Subdivide stroke segments to <= step_px and split cleanly around SafeZones."""
        if not stroke.points:
            return []

        max_step = max(1.0, float(step_px))
        subpaths: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []

        def push_if_safe(u: float, v: float) -> None:
            nonlocal current
            cu = max(0.0, min(1.0, float(u)))
            cv = max(0.0, min(1.0, float(v)))
            px, py = self._canvas_to_screen(cu, cv, cx0, cy0, cw, ch)
            blocked = self._is_norm_in_safe_zone(cu, cv, zones) or self._is_pixel_in_safe_zone(
                px, py, cx0, cy0, cw, ch, zones
            )
            if blocked:
                if current:
                    subpaths.append(current)
                    current = []
                return
            if not current or current[-1] != (px, py):
                current.append((px, py))

        u0, v0 = stroke.points[0]
        push_if_safe(u0, v0)

        for i in range(len(stroke.points) - 1):
            ua, va = stroke.points[i]
            ub, vb = stroke.points[i + 1]
            xa, ya = self._canvas_to_screen(ua, va, cx0, cy0, cw, ch)
            xb, yb = self._canvas_to_screen(ub, vb, cx0, cy0, cw, ch)
            dist = math.hypot(xb - xa, yb - ya)
            steps = max(1, int(math.ceil(dist / max_step)))
            for s in range(1, steps + 1):
                t = s / float(steps)
                push_if_safe(ua + (ub - ua) * t, va + (vb - va) * t)

        if current:
            subpaths.append(current)

        return subpaths

    # ------------------------------------------------------------------
    # UI control actions (Tool, Brush Slider, Color)
    # ------------------------------------------------------------------
    @staticmethod
    def _rgb_to_hsv_ui_points(
        color_rgb: tuple[int, int, int],
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        r, g, b = color_rgb
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        hx_frac = (1.0 - h) if profile.hsv_hue_reversed else h
        hy_frac = 1.0 - s
        vy_frac = 1.0 - v

        hx0, hy0, hx1, hy1 = profile.hsv_square.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        vx0, vy0, vx1, vy1 = profile.value_bar.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)

        # Keep clicks at least 1px inside the control borders when width/height allows
        def clamp_interior(val: float, lo: int, hi: int) -> int:
            if hi - lo >= 4:
                return max(lo + 1, min(hi - 1, int(round(val))))
            return max(lo, min(hi, int(round(val))))

        hsv_x = clamp_interior(hx0 + hx_frac * (hx1 - hx0), hx0, hx1)
        hsv_y = clamp_interior(hy0 + hy_frac * (hy1 - hy0), hy0, hy1)

        val_x = int(round((vx0 + vx1) * 0.5))
        val_y = clamp_interior(vy0 + vy_frac * (vy1 - vy0), vy0, vy1)
        return (hsv_x, hsv_y), (val_x, val_y)

    def _adjust_brush_slider(
        self,
        diameter_frac: float,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
        last_slider_xy: tuple[int, int] | None,
        down_dwell_ms: float,
        release_ms: float,
    ) -> tuple[int, int]:
        target_pt = profile.slider_point_for_diameter(diameter_frac)
        tx, ty = target_pt.to_pixels(scr_w, scr_h, scr_x, scr_y)
        top_x, top_y = profile.slider_top.to_pixels(scr_w, scr_h, scr_x, scr_y)
        bot_x, bot_y = profile.slider_bottom.to_pixels(scr_w, scr_h, scr_x, scr_y)

        if last_slider_xy is not None:
            sx, sy = last_slider_xy
        else:
            sx = int(round((top_x + bot_x) * 0.5))
            sy = int(round((top_y + bot_y) * 0.5))

        # Ensure a small drag along the track even when starting near target
        if math.hypot(tx - sx, ty - sy) < 3.0:
            mid_y = int(round((top_y + bot_y) * 0.5))
            nudge = 4 if ty <= mid_y else -4
            sy = max(min(top_y, bot_y), min(max(top_y, bot_y), ty + nudge))
            sx = tx

        self._move_tracked(sx, sy)
        self.backend.sleep_ms(timing.move_settle_ms)

        self._press_down()
        try:
            self.backend.sleep_ms(down_dwell_ms)
            dist = math.hypot(tx - sx, ty - sy)
            step_px = max(1.0, float(timing.drag_step_px))
            steps = max(1, int(math.ceil(dist / step_px)))
            for s in range(1, steps + 1):
                if self._stop_event.is_set():
                    break
                t = s / float(steps)
                nx = int(round(sx + (tx - sx) * t))
                ny = int(round(sy + (ty - sy) * t))
                self._move_tracked(nx, ny)
                self.backend.sleep_ms(timing.drag_step_ms)
            self.backend.sleep_ms(timing.end_dwell_ms)
        finally:
            self._release_up(max(timing.brush_change_ms, release_ms))

        return (tx, ty)

    def _switch_color(
        self,
        color_rgb: tuple[int, int, int],
        profile: WhiteboardProfile,
        timing: TimingProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
        down_dwell_ms: float,
        release_ms: float,
    ) -> None:
        if profile.color_mode == "hex":
            hx, hy = profile.hex_input.to_pixels(scr_w, scr_h, scr_x, scr_y)
            self._safe_click(
                hx,
                hy,
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(16.0, down_dwell_ms),
                after_up_ms=max(25.0, release_ms),
            )
            if self._stop_event.is_set():
                return
            r, g, b = color_rgb
            hex_str = f"#{r:02X}{g:02X}{b:02X}" if profile.hex_include_hash else f"{r:02X}{g:02X}{b:02X}"
            self.backend.paste_text_and_enter(hex_str, settle_ms=15.0)
            self.backend.sleep_ms(max(timing.color_change_ms, release_ms))
        else:
            hsv_pt, val_pt = self._rgb_to_hsv_ui_points(
                color_rgb, profile, scr_x, scr_y, scr_w, scr_h
            )
            self._safe_click(
                hsv_pt[0],
                hsv_pt[1],
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(16.0, down_dwell_ms),
                after_up_ms=max(25.0, release_ms),
            )
            if self._stop_event.is_set():
                return
            self._safe_click(
                val_pt[0],
                val_pt[1],
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(16.0, down_dwell_ms),
                after_up_ms=max(timing.color_change_ms, release_ms),
            )

    # ------------------------------------------------------------------
    # Progress, pause, and failsafe helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _emit(
        on_progress: Callable[[ExecutionProgress], None] | None,
        progress: ExecutionProgress,
    ) -> ExecutionProgress:
        if on_progress is not None:
            try:
                on_progress(progress)
            except Exception:
                pass
        return progress

    def _check_failsafe(self, timing: TimingProfile) -> bool:
        """Return True if live user mouse intervention exceeded failsafe_jump_px."""
        if not isinstance(self.backend, Win32InputBackend):
            return False
        if timing.failsafe_jump_px <= 0 or self._last_cmd_pos is None:
            return False
        cur_x, cur_y = self.backend.cursor_pos()
        last_x, last_y = self._last_cmd_pos
        return math.hypot(cur_x - last_x, cur_y - last_y) > float(timing.failsafe_jump_px)

    def _wait_if_paused(
        self,
        stroke_index: int,
        total_strokes: int,
        elapsed_s: float,
        remaining_s: float,
        color_rgb: tuple[int, int, int],
        pass_name: str,
        on_progress: Callable[[ExecutionProgress], None] | None,
        release_ms: float,
        pause_message: str = "일시정지됨 (F7로 재개 / F8로 중단)",
    ) -> tuple[bool, float]:
        """Block cleanly while paused; returns (should_continue, paused_duration_s)."""
        if not self._paused:
            return (not self._stop_event.is_set(), 0.0)

        if self._button_down:
            self._release_up(release_ms)

        self._emit(
            on_progress,
            ExecutionProgress(
                stroke_index=stroke_index,
                total_strokes=total_strokes,
                elapsed_s=elapsed_s,
                remaining_s=remaining_s,
                current_color_rgb=color_rgb,
                current_pass=pass_name,
                state="paused",
                message=pause_message,
            ),
        )

        pause_t0 = time.perf_counter()
        while self._paused and not self._stop_event.is_set():
            self._resume_event.wait(0.05)
        paused_dt = time.perf_counter() - pause_t0

        if self._stop_event.is_set():
            return (False, paused_dt)

        # Clear commanded cursor anchor so movement done while paused does not re-trigger failsafe
        self._last_cmd_pos = None
        self._emit(
            on_progress,
            ExecutionProgress(
                stroke_index=stroke_index,
                total_strokes=total_strokes,
                elapsed_s=elapsed_s,
                remaining_s=remaining_s,
                current_color_rgb=color_rgb,
                current_pass=pass_name,
                state="running",
                message="그리기 재개됨",
            ),
        )
        return (True, paused_dt)

    # ------------------------------------------------------------------
    # Polyline stroke execution
    # ------------------------------------------------------------------
    def _draw_safe_polyline(
        self,
        pts: list[tuple[int, int]],
        cx0: int,
        cy0: int,
        cw: int,
        ch: int,
        timing: TimingProfile,
        zones: list[SafeZone],
        down_dwell_ms: float,
        release_ms: float,
        pause_wait_fn: Callable[[], bool],
    ) -> None:
        """Draw one pre-validated safe pixel polyline with guaranteed zero stray lines."""
        if not pts or self._stop_event.is_set():
            return

        idx = 0
        total_pts = len(pts)

        while idx < total_pts and not self._stop_event.is_set():
            if self._paused:
                if not pause_wait_fn():
                    return

            start_x, start_y = pts[idx]
            # Hardware guardrail: never press down inside an enabled SafeZone
            if self._is_pixel_in_safe_zone(start_x, start_y, cx0, cy0, cw, ch, zones):
                idx += 1
                continue

            # Step 1: Move to stroke start and settle
            self._move_tracked(start_x, start_y)
            self.backend.sleep_ms(timing.move_settle_ms)
            if self._stop_event.is_set():
                return
            if self._paused:
                continue

            # Step 2: Press down and dwell >= max(down_dwell_ms, 1000/target_fps)
            self._press_down()
            paused_mid_stroke = False
            try:
                self.backend.sleep_ms(down_dwell_ms)

                # Compute remaining polyline span to detect single-point dots
                if idx == total_pts - 1:
                    # Single-point dot: nudge slightly horizontally (or fallback direction)
                    # only if destination pixel is also outside all enabled SafeZones.
                    nudge = max(1, int(round(timing.min_drag_for_dot_px)))
                    cx1 = cx0 + cw
                    cy1 = cy0 + ch
                    candidates = [
                        (start_x + nudge, start_y),
                        (start_x - nudge, start_y),
                        (start_x, start_y + nudge),
                        (start_x, start_y - nudge),
                    ]
                    for nx, ny in candidates:
                        if cx0 <= nx <= cx1 and cy0 <= ny <= cy1:
                            if not self._is_pixel_in_safe_zone(nx, ny, cx0, cy0, cw, ch, zones):
                                self._move_tracked(nx, ny)
                                self.backend.sleep_ms(timing.drag_step_ms)
                                break
                    idx = total_pts
                else:
                    idx += 1
                    while idx < total_pts:
                        if self._stop_event.is_set():
                            break
                        if self._paused:
                            paused_mid_stroke = True
                            break
                        nx, ny = pts[idx]
                        # Final defense-in-depth hardware check before every dragged move
                        if self._is_pixel_in_safe_zone(nx, ny, cx0, cy0, cw, ch, zones):
                            idx += 1
                            break
                        self._move_tracked(nx, ny)
                        self.backend.sleep_ms(timing.drag_step_ms)
                        idx += 1

                # Step 4: Dwell cleanly at the stroke endpoint before releasing
                if not self._stop_event.is_set():
                    self.backend.sleep_ms(timing.end_dwell_ms)
            finally:
                # Step 5 (CRITICAL): Release mouse button AND stay motionless at endpoint
                # for >= max(after_up_ms, min_safe_release_ms()) before any next move!
                self._release_up(release_ms)

            if paused_mid_stroke and not self._stop_event.is_set():
                if not pause_wait_fn():
                    return

    # ------------------------------------------------------------------
    # Public execution API
    # ------------------------------------------------------------------
    def execute(
        self,
        plan: PaintPlan,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        on_progress: Callable[[ExecutionProgress], None] | None = None,
        countdown_s: float = 3.0,
    ) -> ExecutionProgress:
        """Execute a PaintPlan on the target whiteboard with frame-safe timing."""
        with self._lock:
            self._running = True
            self._paused = False
            self._stop_event.clear()
            self._resume_event.set()
            self._button_down = False
            self._last_cmd_pos = None

        total_strokes = len(plan.strokes)
        frame_ms = 1000.0 / max(24, int(timing.target_fps))
        down_dwell_ms = max(float(timing.down_dwell_ms), frame_ms)
        release_ms = max(float(timing.after_up_ms), float(timing.min_safe_release_ms()))

        if profile.monitor_width > 0 and profile.monitor_height > 0:
            scr_x, scr_y, scr_w, scr_h = (
                int(profile.monitor_left),
                int(profile.monitor_top),
                int(profile.monitor_width),
                int(profile.monitor_height),
            )
        else:
            scr_x, scr_y, scr_w, scr_h = self.backend.screen_rect()

        cx0, cy0, cx1, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        cw = max(1, cx1 - cx0)
        ch = max(1, cy1 - cy0)
        active_zones = self._active_safe_zones(profile)

        est_total_s = max(0.0, float(plan.stats.estimated_seconds))
        last_color: tuple[int, int, int] = plan.background_rgb
        last_pass = ""
        stroke_idx = 0
        paused_total_s = 0.0
        start_wall = time.perf_counter()

        def active_elapsed_s() -> float:
            return max(0.0, time.perf_counter() - start_wall - paused_total_s)

        def estimate_remaining_s(done: int) -> float:
            if total_strokes <= 0 or done >= total_strokes:
                return 0.0
            frac_left = (total_strokes - done) / float(total_strokes)
            plan_rem = est_total_s * frac_left
            if done < 5:
                return plan_rem
            elapsed = active_elapsed_s()
            if elapsed <= 0.0:
                return plan_rem
            live_rem = (elapsed / float(done)) * (total_strokes - done)
            return 0.65 * live_rem + 0.35 * plan_rem

        try:
            with HighResTimer():
                # Countdown phase
                if countdown_s > 0.0:
                    rem_ms = countdown_s * 1000.0
                    while rem_ms > 0.0:
                        if self._stop_event.is_set():
                            return self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=0,
                                    total_strokes=total_strokes,
                                    elapsed_s=0.0,
                                    remaining_s=est_total_s,
                                    current_color_rgb=last_color,
                                    current_pass="대기",
                                    state="stopped",
                                    message="카운트다운 중 중단됨",
                                ),
                            )
                        self._emit(
                            on_progress,
                            ExecutionProgress(
                                stroke_index=0,
                                total_strokes=total_strokes,
                                elapsed_s=0.0,
                                remaining_s=est_total_s,
                                current_color_rgb=last_color,
                                current_pass="카운트다운",
                                state="countdown",
                                message=f"{rem_ms / 1000.0:.1f}초 후 그리기 시작 (F7 일시정지 / F8 중단)",
                            ),
                        )
                        step = min(100.0, rem_ms)
                        self.backend.sleep_ms(step)
                        rem_ms -= step

                start_wall = time.perf_counter()
                current_tool: Literal["pencil", "bucket"] | None = None
                current_brush: float | None = None
                current_color: tuple[int, int, int] | None = None
                last_slider_xy: tuple[int, int] | None = None

                self._emit(
                    on_progress,
                    ExecutionProgress(
                        stroke_index=0,
                        total_strokes=total_strokes,
                        elapsed_s=0.0,
                        remaining_s=est_total_s,
                        current_color_rgb=last_color,
                        current_pass="시작",
                        state="running",
                        message="그리기 시작",
                    ),
                )

                for idx, stroke in enumerate(plan.strokes):
                    stroke_idx = idx
                    last_color = stroke.color_rgb
                    last_pass = stroke.pass_name or ("배경 채우기" if stroke.is_bucket_fill else "드로잉")

                    if self._stop_event.is_set():
                        return self._emit(
                            on_progress,
                            ExecutionProgress(
                                stroke_index=idx,
                                total_strokes=total_strokes,
                                elapsed_s=active_elapsed_s(),
                                remaining_s=estimate_remaining_s(idx),
                                current_color_rgb=last_color,
                                current_pass=last_pass,
                                state="stopped",
                                message="사용자에 의해 중단됨",
                            ),
                        )

                    # Failsafe: detect user mouse intervention on live Win32 backend
                    if self._check_failsafe(timing):
                        self.pause()
                        ok, dt = self._wait_if_paused(
                            stroke_index=idx,
                            total_strokes=total_strokes,
                            elapsed_s=active_elapsed_s(),
                            remaining_s=estimate_remaining_s(idx),
                            color_rgb=last_color,
                            pass_name=last_pass,
                            on_progress=on_progress,
                            release_ms=release_ms,
                            pause_message="사용자 마우스 개입 감지 — 일시정지됨",
                        )
                        paused_total_s += dt
                        if not ok:
                            return self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=idx,
                                    total_strokes=total_strokes,
                                    elapsed_s=active_elapsed_s(),
                                    remaining_s=estimate_remaining_s(idx),
                                    current_color_rgb=last_color,
                                    current_pass=last_pass,
                                    state="stopped",
                                    message="사용자에 의해 중단됨",
                                ),
                            )

                    # Pause gate before starting each stroke
                    if self._paused:
                        ok, dt = self._wait_if_paused(
                            stroke_index=idx,
                            total_strokes=total_strokes,
                            elapsed_s=active_elapsed_s(),
                            remaining_s=estimate_remaining_s(idx),
                            color_rgb=last_color,
                            pass_name=last_pass,
                            on_progress=on_progress,
                            release_ms=release_ms,
                        )
                        paused_total_s += dt
                        if not ok:
                            return self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=idx,
                                    total_strokes=total_strokes,
                                    elapsed_s=active_elapsed_s(),
                                    remaining_s=estimate_remaining_s(idx),
                                    current_color_rgb=last_color,
                                    current_pass=last_pass,
                                    state="stopped",
                                    message="사용자에 의해 중단됨",
                                ),
                            )

                    # Pre-validate non-bucket stroke against SafeZones before switching tool/color
                    safe_subpaths: list[list[tuple[int, int]]] = []
                    if not stroke.is_bucket_fill:
                        safe_subpaths = self._build_safe_pixel_polylines(
                            stroke,
                            cx0=cx0,
                            cy0=cy0,
                            cw=cw,
                            ch=ch,
                            step_px=timing.drag_step_px,
                            zones=active_zones,
                        )
                        if not safe_subpaths:
                            self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=idx + 1,
                                    total_strokes=total_strokes,
                                    elapsed_s=active_elapsed_s(),
                                    remaining_s=estimate_remaining_s(idx + 1),
                                    current_color_rgb=last_color,
                                    current_pass=last_pass,
                                    state="running",
                                    message="안전 영역 내부 스트로크 건너뜀",
                                ),
                            )
                            continue

                    # 1. Tool switch
                    desired_tool: Literal["pencil", "bucket"] = (
                        "bucket" if stroke.is_bucket_fill else "pencil"
                    )
                    if current_tool != desired_tool:
                        btn = profile.bucket_btn if desired_tool == "bucket" else profile.pencil_btn
                        bx, by = btn.to_pixels(scr_w, scr_h, scr_x, scr_y)
                        self._safe_click(
                            bx,
                            by,
                            move_settle_ms=timing.move_settle_ms,
                            hold_ms=down_dwell_ms,
                            after_up_ms=max(timing.brush_change_ms, release_ms),
                        )
                        current_tool = desired_tool
                        if self._stop_event.is_set():
                            return self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=idx,
                                    total_strokes=total_strokes,
                                    elapsed_s=active_elapsed_s(),
                                    remaining_s=estimate_remaining_s(idx),
                                    current_color_rgb=last_color,
                                    current_pass=last_pass,
                                    state="stopped",
                                    message="사용자에 의해 중단됨",
                                ),
                            )

                    # 2. Brush slider adjustment (only when diameter changes by > 0.002)
                    if not stroke.is_bucket_fill:
                        if (
                            current_brush is None
                            or abs(stroke.brush_diameter_frac - current_brush) > 0.002
                        ):
                            last_slider_xy = self._adjust_brush_slider(
                                diameter_frac=stroke.brush_diameter_frac,
                                profile=profile,
                                timing=timing,
                                scr_x=scr_x,
                                scr_y=scr_y,
                                scr_w=scr_w,
                                scr_h=scr_h,
                                last_slider_xy=last_slider_xy,
                                down_dwell_ms=down_dwell_ms,
                                release_ms=release_ms,
                            )
                            current_brush = stroke.brush_diameter_frac
                            if self._stop_event.is_set():
                                return self._emit(
                                    on_progress,
                                    ExecutionProgress(
                                        stroke_index=idx,
                                        total_strokes=total_strokes,
                                        elapsed_s=active_elapsed_s(),
                                        remaining_s=estimate_remaining_s(idx),
                                        current_color_rgb=last_color,
                                        current_pass=last_pass,
                                        state="stopped",
                                        message="사용자에 의해 중단됨",
                                    ),
                                )

                    # 3. Color switch (only when color changes)
                    if current_color != stroke.color_rgb:
                        self._switch_color(
                            color_rgb=stroke.color_rgb,
                            profile=profile,
                            timing=timing,
                            scr_x=scr_x,
                            scr_y=scr_y,
                            scr_w=scr_w,
                            scr_h=scr_h,
                            down_dwell_ms=down_dwell_ms,
                            release_ms=release_ms,
                        )
                        current_color = stroke.color_rgb
                        if self._stop_event.is_set():
                            return self._emit(
                                on_progress,
                                ExecutionProgress(
                                    stroke_index=idx,
                                    total_strokes=total_strokes,
                                    elapsed_s=active_elapsed_s(),
                                    remaining_s=estimate_remaining_s(idx),
                                    current_color_rgb=last_color,
                                    current_pass=last_pass,
                                    state="stopped",
                                    message="사용자에 의해 중단됨",
                                ),
                            )

                    # 4. Execute bucket fill or drawing stroke
                    if stroke.is_bucket_fill:
                        # Always use canvas center (0.5, 0.5) if empty or inside any SafeZone
                        if stroke.points:
                            bu, bv = stroke.points[0]
                            if self._is_norm_in_safe_zone(bu, bv, active_zones):
                                bu, bv = 0.5, 0.5
                        else:
                            bu, bv = 0.5, 0.5
                        fx, fy = self._canvas_to_screen(bu, bv, cx0, cy0, cw, ch)
                        if self._is_pixel_in_safe_zone(fx, fy, cx0, cy0, cw, ch, active_zones):
                            fx, fy = self._canvas_to_screen(0.5, 0.5, cx0, cy0, cw, ch)
                        self._safe_click(
                            fx,
                            fy,
                            move_settle_ms=timing.move_settle_ms,
                            hold_ms=down_dwell_ms,
                            after_up_ms=max(timing.color_change_ms, release_ms),
                        )
                    else:
                        def _mid_stroke_pause_wait() -> bool:
                            nonlocal paused_total_s
                            ok_mid, dt_mid = self._wait_if_paused(
                                stroke_index=idx,
                                total_strokes=total_strokes,
                                elapsed_s=active_elapsed_s(),
                                remaining_s=estimate_remaining_s(idx),
                                color_rgb=last_color,
                                pass_name=last_pass,
                                on_progress=on_progress,
                                release_ms=release_ms,
                            )
                            paused_total_s += dt_mid
                            return ok_mid

                        for subpath in safe_subpaths:
                            if self._stop_event.is_set():
                                break
                            self._draw_safe_polyline(
                                pts=subpath,
                                cx0=cx0,
                                cy0=cy0,
                                cw=cw,
                                ch=ch,
                                timing=timing,
                                zones=active_zones,
                                down_dwell_ms=down_dwell_ms,
                                release_ms=release_ms,
                                pause_wait_fn=_mid_stroke_pause_wait,
                            )

                    if self._stop_event.is_set():
                        return self._emit(
                            on_progress,
                            ExecutionProgress(
                                stroke_index=idx,
                                total_strokes=total_strokes,
                                elapsed_s=active_elapsed_s(),
                                remaining_s=estimate_remaining_s(idx),
                                current_color_rgb=last_color,
                                current_pass=last_pass,
                                state="stopped",
                                message="사용자에 의해 중단됨",
                            ),
                        )

                    self._emit(
                        on_progress,
                        ExecutionProgress(
                            stroke_index=idx + 1,
                            total_strokes=total_strokes,
                            elapsed_s=active_elapsed_s(),
                            remaining_s=estimate_remaining_s(idx + 1),
                            current_color_rgb=last_color,
                            current_pass=last_pass,
                            state="running",
                            message=f"{idx + 1} / {total_strokes}",
                        ),
                    )

                return self._emit(
                    on_progress,
                    ExecutionProgress(
                        stroke_index=total_strokes,
                        total_strokes=total_strokes,
                        elapsed_s=active_elapsed_s(),
                        remaining_s=0.0,
                        current_color_rgb=last_color,
                        current_pass=last_pass,
                        state="finished",
                        message="그리기 완료!",
                    ),
                )
        except Exception as exc:
            return self._emit(
                on_progress,
                ExecutionProgress(
                    stroke_index=stroke_idx,
                    total_strokes=total_strokes,
                    elapsed_s=active_elapsed_s(),
                    remaining_s=0.0,
                    current_color_rgb=last_color,
                    current_pass=last_pass,
                    state="error",
                    message=f"실행 오류: {exc}",
                ),
            )
        finally:
            try:
                self.backend.left_up()
            except Exception:
                pass
            with self._lock:
                self._button_down = False
                self._running = False
                self._paused = False
                self._resume_event.set()

    def run_timing_diagnostic(
        self,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        on_progress: Callable[[ExecutionProgress], None] | None = None,
        countdown_s: float = 2.0,
    ) -> ExecutionProgress:
        """Draw 5 crisp parallel dashes in the safe canvas center to verify clean line breaks."""
        brush_frac = max(profile.brush_min_diameter_frac, 0.012)
        diag_color = (24, 24, 28)
        y_rows = [0.34, 0.42, 0.50, 0.58, 0.66]
        strokes = [
            Stroke(
                points=[(0.32, y), (0.68, y)],
                color_rgb=diag_color,
                brush_diameter_frac=brush_frac,
                brush_tier_idx=0,
                is_bucket_fill=False,
                pass_name="타이밍 진단",
            )
            for y in y_rows
        ]
        blank = np.full((64, 64, 3), 255, dtype=np.uint8)
        plan = PaintPlan(
            strokes=strokes,
            palette_rgb=[diag_color],
            background_rgb=(255, 255, 255),
            styled_image=blank,
            simulated_canvas=blank,
            stats=RenderStats(
                stroke_count=len(strokes),
                point_count=len(strokes) * 2,
                color_count=1,
                color_switches=1,
                brush_switches=1,
                estimated_seconds=1.5,
                ssim_score=1.0,
                psnr_db=60.0,
                mean_delta_e=0.0,
            ),
            canvas_res=64,
        )
        return self.execute(
            plan=plan,
            profile=profile,
            timing=timing,
            on_progress=on_progress,
            countdown_s=countdown_s,
        )
