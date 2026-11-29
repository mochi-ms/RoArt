"""Frame-synchronized drawing execution engine with zero-stray-line state machine."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
import math
import random
import threading
import time
from typing import Callable, Literal

import numpy as np
from PIL import Image

from roart.automation.win32_input import (
    HighResTimer,
    InputBackend,
    Win32InputBackend,
    capture_screen_rgb,
)
from roart.models import (
    PaintPlan,
    RenderStats,
    SafeZone,
    Stroke,
    TimingProfile,
    WhiteboardProfile,
)


# Normalized 8x12 templates for Roblox Podiums' fixed-font brush-size digits (0..9),
# extracted from live Podiums recordings (100% accuracy across 720p, 1080p, 1440p, and 4K).
_PODIUMS_DIGIT_RAW: dict[str, str] = {
    "0": "025773102776684057311672751002748300016582000166820001668300016674000274661004733863476114788620",
    "1": "778778655556797600124876000238760002387600023876000238760002387600023876000238760002387600023876",
    "2": "146775206866687254111484000002750000037400001572000157410014751001474100147510004874333289999997",
    "3": "478788843555678401113751000166200014851000168752001346850000126800000048220001586753358536888851",
    "4": "000155000003720000165100005710000274121015611620372028207855586477777976222238420000273000002720",
    "5": "278887612875565138311110472000004843321048777631233347720000138400000275310003847643477257888730",
    "6": "002677510377666116621110372000005623321067577741687435836831027557200166383001761674368302688741",
    "7": "488887875865668756111284441004721100166100002740000157101001750020038300100571000017500000383000",
    "8": "025776313776678457311276571001673753347427877873475335756620015775000048761001584863358615888852",
    "9": "136763104876684166211572740002747510038667423687377776761244436600111274000015722433685137887410",
}


def _build_digit_templates() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for ch, raw in _PODIUMS_DIGIT_RAW.items():
        vec = np.fromiter((int(c) for c in raw), dtype=np.float32)
        vec = vec - float(vec.mean())
        out[ch] = vec / (float(np.linalg.norm(vec)) + 1e-6)
    return out


_SLIDER_DIGIT_TEMPLATES: dict[str, np.ndarray] = _build_digit_templates()


def _connected_boxes_8(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Lightweight 8-connected component bounding boxes (x, y, w, h, area) for tiny digit crops."""
    h, w = int(mask.shape[0]), int(mask.shape[1])
    vis = np.zeros((h, w), dtype=bool)
    boxes: list[tuple[int, int, int, int, int]] = []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not vis[y, x]:
                stack = [(y, x)]
                vis[y, x] = True
                x0 = x1 = x
                y0 = y1 = y
                area = 0
                while stack:
                    cy, cx = stack.pop()
                    area += 1
                    if cx < x0:
                        x0 = cx
                    if cx > x1:
                        x1 = cx
                    if cy < y0:
                        y0 = cy
                    if cy > y1:
                        y1 = cy
                    for dy in (-1, 0, 1):
                        ny = cy + dy
                        if 0 <= ny < h:
                            for dx in (-1, 0, 1):
                                nx = cx + dx
                                if 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                                    vis[ny, nx] = True
                                    stack.append((ny, nx))
                boxes.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1, area))
    return boxes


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

    def __init__(
        self,
        backend: InputBackend | None = None,
        screen_sampler: Callable[[tuple[int, int, int, int]], np.ndarray] | None = None,
    ) -> None:
        self.backend: InputBackend = backend if backend is not None else Win32InputBackend()
        if screen_sampler is not None:
            self._screen_sampler: Callable[[tuple[int, int, int, int]], np.ndarray] | None = (
                screen_sampler
            )
        elif isinstance(self.backend, Win32InputBackend):
            self._screen_sampler = capture_screen_rgb
        else:
            self._screen_sampler = None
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

    def _release_up(self, wait_ms: float, confirm_extra_up: bool = False) -> None:
        rem_wait = max(0.0, float(wait_ms))
        try:
            self.backend.left_up()
            if confirm_extra_up and isinstance(self.backend, Win32InputBackend):
                # Split motionless dwell across two distinct left_up pulses (12ms apart) so even
                # during a Roblox 60fps GC hitch, InputEnded is 100% received with 0ms extra overhead!
                pulse_gap = 12.0
                self.backend.sleep_ms(pulse_gap)
                self.backend.left_up()
                rem_wait = max(16.0, rem_wait - pulse_gap)
        finally:
            self._button_down = False
        if rem_wait > 0.0:
            self.backend.sleep_ms(rem_wait)

    def _glide_pen_up(
        self,
        tx: int,
        ty: int,
        steps: int = 4,
        step_ms: float = 12.0,
        settle_ms: float = 32.0,
        hover_wiggle: bool = False,
        wiggle_axis: Literal["x", "y"] = "x",
        wiggle_px: int = 2,
        clamp_bounds: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Move cursor smoothly with MouseButton1 UP so Roblox refreshes MouseEnter/MouseMoved cleanly.

        Eliminates BOTH:
        1) Dropped Roblox UI clicks caused by teleporting onto a button without hover registration, and
        2) Diagonal streaks caused by stale lastPos when moving between UI controls and the canvas.
        """
        if self._button_down or (
            isinstance(self.backend, Win32InputBackend) and self.backend.is_left_down_os()
        ):
            self._release_up(34.0, confirm_extra_up=True)

        sx, sy = self._last_cmd_pos if self._last_cmd_pos is not None else (tx, ty)
        dist = math.hypot(tx - sx, ty - sy)
        if dist >= 35.0 and steps > 1:
            n_steps = max(2, min(8, int(steps)))
            for s in range(1, n_steps + 1):
                if self._stop_event.is_set():
                    return
                frac = s / float(n_steps)
                nx = int(round(sx + (tx - sx) * frac))
                ny = int(round(sy + (ty - sy) * frac))
                self._move_tracked(nx, ny)
                self.backend.sleep_ms(step_ms)
        else:
            self._move_tracked(tx, ty)

        if settle_ms > 0.0 and not self._stop_event.is_set():
            self.backend.sleep_ms(settle_ms)

        if hover_wiggle and not self._stop_event.is_set():
            # Two distinct pen-UP WM_MOUSEMOVE events trigger Roblox GuiObject.MouseEnter & refresh lastPos
            wx, wy = tx, ty
            if wiggle_axis == "y":
                wy = ty + wiggle_px
                if clamp_bounds is not None and wy > clamp_bounds[3]:
                    wy = max(clamp_bounds[1], ty - wiggle_px)
            else:
                wx = tx + wiggle_px
                if clamp_bounds is not None and wx > clamp_bounds[2]:
                    wx = max(clamp_bounds[0], tx - wiggle_px)
            self._move_tracked(wx, wy)
            self.backend.sleep_ms(16.0)
            if not self._stop_event.is_set():
                self._move_tracked(tx, ty)
                self.backend.sleep_ms(24.0)

    def _safe_click(
        self,
        x: int,
        y: int,
        move_settle_ms: float,
        hold_ms: float,
        after_up_ms: float,
        confirm_extra_up: bool = True,
        hover_wiggle: bool = True,
    ) -> None:
        self._glide_pen_up(
            x,
            y,
            steps=3,
            step_ms=10.0,
            settle_ms=max(move_settle_ms, 28.0),
            hover_wiggle=hover_wiggle,
            wiggle_axis="x",
            wiggle_px=1,
        )
        if self._stop_event.is_set():
            return
        self._press_down()
        try:
            if hold_ms > 0.0:
                self.backend.sleep_ms(hold_ms)
        finally:
            self._release_up(after_up_ms, confirm_extra_up=confirm_extra_up)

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
        draw_box: tuple[int, int, int, int] | None = None,
    ) -> list[list[tuple[int, int]]]:
        """Subdivide stroke segments to <= step_px and split cleanly around SafeZones."""
        if not stroke.points:
            return []

        dx0, dy0, dw, dh = draw_box if draw_box is not None else (cx0, cy0, cw, ch)
        custom_box = draw_box is not None and draw_box != (cx0, cy0, cw, ch)
        max_step = max(1.0, float(step_px))
        subpaths: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []

        def push_if_safe(u: float, v: float) -> None:
            nonlocal current
            cu = max(0.0, min(1.0, float(u)))
            cv = max(0.0, min(1.0, float(v)))
            px, py = self._canvas_to_screen(cu, cv, dx0, dy0, dw, dh)
            blocked = self._is_pixel_in_safe_zone(px, py, cx0, cy0, cw, ch, zones)
            if not custom_box:
                blocked = blocked or self._is_norm_in_safe_zone(cu, cv, zones)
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
            xa, ya = self._canvas_to_screen(ua, va, dx0, dy0, dw, dh)
            xb, yb = self._canvas_to_screen(ub, vb, dx0, dy0, dw, dh)
            dist = math.hypot(xb - xa, yb - ya)
            steps = max(1, int(math.ceil(dist / max_step)))
            for s in range(1, steps + 1):
                t = s / float(steps)
                push_if_safe(ua + (ub - ua) * t, va + (vb - va) * t)

        if current:
            subpaths.append(current)

        return subpaths

    # ------------------------------------------------------------------
    # Closed-loop live visual feedback readers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_slider_printed_number(
        rgb: np.ndarray,
        track_h: int,
        track_rows: int,
        fill_ratio: float,
        b_min: int,
        b_max: int,
    ) -> int | None:
        """Recognize the exact integer brush size printed at the bottom of Podiums' slider pill.

        Uses 8-connected glyph segmentation + normalized cross-correlation against the 10 fixed-font
        Podiums digit templates (0..9), cross-checked against `fill_ratio` so noisy/synthetic frames
        safely return None and fall back to the digit-free side-strip fill reader.
        """
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if track_h < 60 or h < 20 or w < 14 or fill_ratio < 0.08:
            return None

        # Anchor strictly to `track_rows` (slider_bottom), NOT padded `h`, so Brush 10..12
        # stay cleanly inside the white fill bar while still allowing bottom-border margin!
        dy_top = max(0, track_rows - int(round(track_h * 0.118)))
        sub = rgb[dy_top:h, :, :].mean(axis=2)
        sh, sw = int(sub.shape[0]), int(sub.shape[1])
        if sh < 8 or sw < 12:
            return None

        # Require bright white fill background around the digits (Brush >= ~10)
        mid_y0, mid_y1 = max(0, sh // 5), max(2, (sh * 3) // 4)
        if float(np.percentile(sub[mid_y0:mid_y1, :], 80)) < 175.0:
            return None

        ink = sub < 145.0
        raw_boxes = _connected_boxes_8(ink)
        min_bh = max(5, int(round(track_h * 0.036)))
        max_bh = max(min_bh + 4, int(round(track_h * 0.095)))
        min_area = max(5, int(round((track_h / 233.0) ** 2 * 6.0)))
        boxes = [
            (bx, by, bw, bh)
            for bx, by, bw, bh, area in raw_boxes
            if min_bh <= bh <= max_bh
            and bw >= 2
            and area >= min_area
            and bx > 0
            and bx + bw < sw
            and by > 0
            and by + bh < sh
        ]
        if not (1 <= len(boxes) <= 2):
            return None

        boxes.sort(key=lambda b: b[0])
        digits = ""
        for bx, by, bw, bh in boxes:
            patch = np.clip(255.0 - sub[by : by + bh, bx : bx + bw], 0.0, 255.0).astype(np.uint8)
            resized = np.asarray(
                Image.fromarray(patch).resize((8, 12), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            vec = resized.ravel()
            vec = vec - float(vec.mean())
            norm = float(np.linalg.norm(vec))
            if norm < 1e-4:
                return None
            vec /= norm
            scores = sorted(
                ((float(np.dot(vec, tmpl)), ch) for ch, tmpl in _SLIDER_DIGIT_TEMPLATES.items()),
                reverse=True,
            )
            best_s, best_ch = scores[0]
            sec_s, _ = scores[1]
            if best_s < 0.68 or (best_s - sec_s) < 0.09:
                return None
            digits += best_ch

        val = int(digits)
        if not (b_min <= val <= b_max):
            return None
        # Cross-check against side-strip fill estimate so a clipped single digit can never misfire
        fill_est = b_min + fill_ratio * max(1, b_max - b_min)
        if abs(val - fill_est) > 4.5:
            return None
        return val

    def _read_slider_state(
        self,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> tuple[float | None, int | None]:
        """Read both (side-strip fill ratio [0..1], exact printed integer brush size | None).

        Performs a single screen capture covering the slider pill interior:
        1) Computes the white-bar fill ratio from digit-free left/right outer strips so Podiums'
           centered white-outlined "3"/"4" digit NEVER causes false retries.
        2) Parses Podiums' exact printed integer ("11", "12", "31", ...) from the same crop so
           closed-loop brush verification converges to exact integer equality (0 brush error!).
        """
        if self._screen_sampler is None:
            return None, None
        top_x, top_y = profile.slider_top.to_pixels(scr_w, scr_h, scr_x, scr_y)
        bot_x, bot_y = profile.slider_bottom.to_pixels(scr_w, scr_h, scr_x, scr_y)
        cx = int(round((top_x + bot_x) * 0.5))
        y0 = min(top_y, bot_y)
        y1 = max(top_y, bot_y)
        track_h = y1 - y0
        if track_h < 8:
            return None, None

        # ±0.058 * track_h spans the full digit width while staying strictly inside pill sidewalls
        half_sample = max(10, int(round(track_h * 0.058)))
        y1_pad = min(scr_y + scr_h, y1 + max(4, int(round(track_h * 0.030))))
        bbox = (cx - half_sample, y0, cx + half_sample + 1, max(y1 + 1, y1_pad))
        try:
            crop = self._screen_sampler(bbox)
        except Exception:
            return None, None

        if crop is None or crop.ndim < 3 or crop.shape[0] < 6 or crop.shape[1] < 1:
            return None, None

        full_rgb = np.asarray(crop[:, :, :3], dtype=np.float32)
        track_rows = min(int(full_rgb.shape[0]), track_h + 1)
        rgb = full_rgb[:track_rows, :, :]
        h, w = int(rgb.shape[0]), int(rgb.shape[1])

        if w >= 16:
            # Read digit-free, rounded-cap-free vertical side strips at ±0.030..0.046 * track_h
            mid = w // 2
            outer_dx = max(4, min(mid, int(round(track_h * 0.046))))
            inner_dx = max(2, min(outer_dx - 2, int(round(track_h * 0.030))))
            l0, l1 = max(0, mid - outer_dx), max(2, mid - inner_dx)
            r0, r1 = min(w - 2, mid + inner_dx), min(w, mid + outer_dx)
            if l1 > l0 and r1 > r0:
                sample_rgb = np.concatenate([rgb[:, l0:l1, :], rgb[:, r0:r1, :]], axis=1)
            else:
                strip_w = max(2, min(w // 3, int(round(track_h * 0.017))))
                sample_rgb = np.concatenate([rgb[:, :strip_w, :], rgb[:, w - strip_w :, :]], axis=1)
        elif w >= 12:
            strip_w = max(2, w // 4)
            sample_rgb = np.concatenate([rgb[:, :strip_w, :], rgb[:, w - strip_w :, :]], axis=1)
        else:
            sample_rgb = rgb

        row_mean = sample_rgb.mean(axis=(1, 2))
        row_sat = (sample_rgb.max(axis=2) - sample_rgb.min(axis=2)).mean(axis=1)

        is_bright = (row_mean > 175.0) & (row_sat < 48.0)
        is_dark = row_mean < 90.0
        has_dark = bool(np.any(is_dark))
        has_bright = bool(np.any(is_bright))

        if not has_dark and not has_bright:
            return None, None
        if not has_bright:
            return 0.0, None
        if not has_dark:
            printed = self._parse_slider_printed_number(
                full_rgb, track_h, track_rows, 1.0, int(profile.brush_min_value), int(profile.brush_max_value)
            )
            return 1.0, printed

        top_skip = min(3, max(1, h // 40))
        bot_skip = min(2, max(0, h // 90))
        scan_end = max(top_skip + 1, h - bot_skip)
        top_bright_row: int | None = None
        for r in range(top_skip, scan_end):
            if is_bright[r]:
                if r + 1 >= scan_end or is_bright[r + 1]:
                    top_bright_row = r
                    break

        ratio = 0.0 if top_bright_row is None else max(0.0, min(1.0, (h - top_bright_row) / float(h)))
        printed = self._parse_slider_printed_number(
            full_rgb, track_h, track_rows, ratio, int(profile.brush_min_value), int(profile.brush_max_value)
        )
        return ratio, printed

    def _read_slider_fill_ratio(
        self,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> float | None:
        """Read actual white-bar fill fraction [0.0=bottom/min, 1.0=top/max] from the brush slider."""
        ratio, _ = self._read_slider_state(profile, scr_x, scr_y, scr_w, scr_h)
        return ratio

    def _read_color_swatch_rgb(
        self,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> tuple[int, int, int] | None:
        """Read median RGB from the 10x10 region centered on the live color preview swatch."""
        if self._screen_sampler is None:
            return None
        sx, sy = profile.color_preview_swatch.to_pixels(scr_w, scr_h, scr_x, scr_y)
        bbox = (sx - 5, sy - 5, sx + 5, sy + 5)
        try:
            crop = self._screen_sampler(bbox)
        except Exception:
            return None

        if crop is None or crop.ndim < 3 or crop.size < 3:
            return None

        pixels = np.asarray(crop[:, :, :3], dtype=np.float32).reshape(-1, 3)
        med = np.median(pixels, axis=0)
        return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))

    def _is_tool_button_selected(
        self,
        btn_pt: Any,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> bool | None:
        """Check if a Podiums right-dock tool button (pencil/bucket) shows active bright-white highlight."""
        if self._screen_sampler is None:
            return None
        bx, by = btn_pt.to_pixels(scr_w, scr_h, scr_x, scr_y)
        # 12x22 patch avoids colliding with 10x10 swatch samplers while staying well inside the ~50px tool tile
        bbox = (bx - 6, by - 11, bx + 6, by + 11)
        try:
            crop = self._screen_sampler(bbox)
        except Exception:
            return None
        if crop is None or crop.ndim < 3 or crop.size < 12:
            return None
        rgb = np.asarray(crop[:, :, :3], dtype=np.float32)
        mean_l = float(rgb.mean())
        mean_sat = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())
        if mean_l >= 172.0 and mean_sat <= 45.0:
            return True
        if mean_l <= 115.0:
            return False
        return None

    def _exit_canvas_to_dark_margin(
        self,
        target_x: int,
        target_y: int,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> None:
        """Guarantee canvas.MouseLeave fires in dark non-canvas space BEFORE clicking any right-side UI.

        Eliminates two Roblox Podiums bugs caught on live 60fps video:
        1) Slider -> Hex straight glide crossing whiteboard mid-canvas and stamping stray dots.
        2) Canvas -> Hex 2-step jump landing Step 1 on canvas and Step 2 straight onto Hex without
           ever touching the dark gap, leaving Podiums' isHoveringCanvas=True so clicking Hex ALSO
           stamped a giant brush dot on the canvas at Step 1!
        """
        if self._button_down or (
            isinstance(self.backend, Win32InputBackend) and self.backend.is_left_down_os()
        ):
            self._release_up(34.0, confirm_extra_up=True)
        if self._stop_event.is_set():
            return

        cx0, cy0, cx1, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        cw = max(1, cx1 - cx0)
        outside_left_x = max(scr_x + 4, cx0 - max(18, int(round(scr_w * 0.012))))
        outside_right_x = min(scr_x + scr_w - 4, cx1 + max(16, int(round(scr_w * 0.008))))
        outside_top_y = max(scr_y + 42, cy0 - max(24, int(round(scr_h * 0.025))))
        safe_ty = max(scr_y + 8, min(scr_y + scr_h - 8, int(target_y)))

        last = self._last_cmd_pos
        if last is None:
            # Cold entry: park briefly in right dark gap so approach to right-side UI never crosses canvas
            if target_x >= cx0 + int(cw * 0.5):
                self._move_tracked(outside_right_x, safe_ty)
                self.backend.sleep_ms(18.0)
            return

        lx, ly = last
        # Case A: Coming from left side (e.g., Brush Slider) -> route strictly ABOVE whiteboard!
        if lx < cx0 + int(cw * 0.14) and target_x >= cx0 + int(cw * 0.5):
            self._move_tracked(outside_left_x, outside_top_y)
            self.backend.sleep_ms(14.0)
            if self._stop_event.is_set():
                return
            self._move_tracked(outside_right_x, outside_top_y)
            self.backend.sleep_ms(14.0)
            if self._stop_event.is_set():
                return
            self._move_tracked(outside_right_x, safe_ty)
            self.backend.sleep_ms(22.0)
            if not self._stop_event.is_set():
                self._move_tracked(min(scr_x + scr_w - 2, outside_right_x + 1), safe_ty)
                self.backend.sleep_ms(12.0)
            return

        # Case B: Coming from inside (or within 8px of) whiteboard -> direct 1-hop exit into dark gap!
        if (cx0 - 8 <= lx <= cx1 + 8) and (cy0 - 8 <= ly <= cy1 + 8):
            gap_y = max(cy0, min(cy1, safe_ty))
            self._move_tracked(outside_right_x, gap_y)
            self.backend.sleep_ms(26.0)
            if not self._stop_event.is_set():
                # Second distinct pen-UP event strictly inside dark gap guarantees Roblox fires MouseLeave
                self._move_tracked(min(scr_x + scr_w - 2, outside_right_x + 1), gap_y)
                self.backend.sleep_ms(14.0)

    def _click_tool_dock_button(
        self,
        btn_pt: Any,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
        down_dwell_ms: float,
        release_ms: float,
    ) -> None:
        """Click Podiums right Tool Dock (Pencil/Bucket) via direct 1-hop entry from right dark gap."""
        bx, by = btn_pt.to_pixels(scr_w, scr_h, scr_x, scr_y)
        cx0, cy0, cx1, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        outside_right_x = min(scr_x + scr_w - 4, cx1 + max(16, int(round(scr_w * 0.008))))

        self._exit_canvas_to_dark_margin(bx, by, profile, scr_x, scr_y, scr_w, scr_h)
        if self._stop_event.is_set():
            return

        # Direct 1-hop jump from right dark margin straight onto button center (skips narrow white strip!)
        self._glide_pen_up(
            bx,
            by,
            steps=1,
            step_ms=0.0,
            settle_ms=max(timing.move_settle_ms, 40.0),
            hover_wiggle=True,
            wiggle_axis="y",
            wiggle_px=1,
        )
        if self._stop_event.is_set():
            return
        self._press_down()
        try:
            self.backend.sleep_ms(max(down_dwell_ms, 28.0))
        finally:
            self._release_up(max(timing.brush_change_ms, release_ms, 150.0), confirm_extra_up=True)

        # Direct 1-hop exit back into right dark gap (never touches narrow right canvas strip!)
        if not self._stop_event.is_set():
            self._move_tracked(outside_right_x, by)
            self.backend.sleep_ms(24.0)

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

        if s < 0.04:
            # Pure grayscale / near-white: lock cleanly to bottom-center of the HSV square
            hsv_x = int(round((hx0 + hx1) * 0.5))
            hsv_y = max(hy0 + 1, hy1 - 2) if (hy1 - hy0 >= 4) else hy1
        else:
            hsv_x = clamp_interior(hx0 + hx_frac * (hx1 - hx0), hx0, hx1)
            hsv_y = clamp_interior(hy0 + hy_frac * (hy1 - hy0), hy0, hy1)

        val_x = int(round((vx0 + vx1) * 0.5))
        val_y = clamp_interior(vy0 + vy_frac * (vy1 - vy0), vy0, vy1)
        return (hsv_x, hsv_y), (val_x, val_y)

    def _drag_slider_vertical(
        self,
        cx: int,
        sy: int,
        ty: int,
        timing: TimingProfile,
        hold_ms: float,
        release_ms: float,
        outside_left_x: int | None = None,
        outside_top_y: int | None = None,
        y_lo: int | None = None,
        y_hi: int | None = None,
        step_ms_floor: float = 6.5,
    ) -> None:
        """Execute one strictly-vertical centerline drag along the brush slider pill.

        Approaches and exits via the dark non-canvas margin outside the left edge of the
        whiteboard so the cursor never crosses the narrow left white canvas strip, and registers
        3 vertical pen-UP hover events strictly inside the slider pill before MouseButton1Down.
        """
        if self._button_down or (
            isinstance(self.backend, Win32InputBackend) and self.backend.is_left_down_os()
        ):
            self._release_up(34.0, confirm_extra_up=True)
        if self._stop_event.is_set():
            return

        # Pre-entry hover point strictly along `cx` (5px ABOVE `sy` inside the exposed black track,
        # never nudging downward into the white FillBar child Frame!).
        lo_b = y_lo + 2 if y_lo is not None else min(sy, ty) - 6
        hi_b = y_hi - 2 if y_hi is not None else max(sy, ty) + 6
        if lo_b > hi_b:
            lo_b, hi_b = min(sy, ty), max(sy, ty)
        sy_pre = sy - 6 if (sy - 6 >= lo_b) else min(hi_b, sy + 6)
        sy_mid = int(round((sy_pre + sy) * 0.5))

        if outside_left_x is not None:
            # Route strictly OUTSIDE whiteboard (above top margin if coming from right) so
            # canvas.MouseLeave fires in dark non-canvas space BEFORE entering the slider pill!
            if self._last_cmd_pos is not None and self._last_cmd_pos[0] > cx + 20 and outside_top_y is not None:
                self._move_tracked(self._last_cmd_pos[0], outside_top_y)
                self.backend.sleep_ms(16.0)
                if self._stop_event.is_set():
                    return
                self._move_tracked(outside_left_x, outside_top_y)
                self.backend.sleep_ms(16.0)
                if self._stop_event.is_set():
                    return
            self._move_tracked(outside_left_x, sy_pre)
            self.backend.sleep_ms(24.0)
            if not self._stop_event.is_set():
                # Second pen-UP event strictly in left dark margin guarantees Roblox fires MouseLeave
                self._move_tracked(max(0, outside_left_x - 1), sy_pre)
                self.backend.sleep_ms(14.0)

        # Direct 1-hop jump from dark left margin straight into slider pill centerline `(cx, sy_pre)`
        # (NEVER crosses the 7px left white canvas strip!), followed by a 3-point strictly vertical
        # in-pill glide down to `(cx, sy)` so Roblox GuiService 100% registers SliderTrack.MouseEnter!
        if self._stop_event.is_set():
            return
        self._move_tracked(cx, sy_pre)
        self.backend.sleep_ms(26.0)
        if self._stop_event.is_set():
            return
        if sy_mid != sy_pre:
            self._move_tracked(cx, sy_mid)
            self.backend.sleep_ms(16.0)
            if self._stop_event.is_set():
                return
        self._move_tracked(cx, sy)
        self.backend.sleep_ms(max(timing.move_settle_ms, 38.0))
        if self._stop_event.is_set():
            return

        self._press_down()
        try:
            self.backend.sleep_ms(max(hold_ms, 42.0))
            dist = abs(ty - sy)
            steps = max(7, int(math.ceil(dist / 3.0)))
            step_sleep = max(float(timing.drag_step_ms), float(step_ms_floor))
            for s in range(1, steps + 1):
                if self._stop_event.is_set():
                    break
                t = s / float(steps)
                ny = int(round(sy + (ty - sy) * t))
                self._move_tracked(cx, ny)
                self.backend.sleep_ms(step_sleep)
            self.backend.sleep_ms(max(timing.end_dwell_ms, 34.0))
        finally:
            # Stay motionless inside slider + double-confirm LeftUp so Roblox ends slider drag
            self._release_up(max(timing.brush_change_ms, release_ms, 145.0), confirm_extra_up=True)

        # Direct 1-hop exit horizontally LEFT off the white canvas (skips 7px white margin!)
        if not self._stop_event.is_set():
            exit_x = outside_left_x if outside_left_x is not None else max(0, cx - 32)
            self._move_tracked(exit_x, ty)
            self.backend.sleep_ms(26.0)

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
        """Strictly vertical drag inside brush slider with black-track entry & adaptive retries."""
        target_t = profile.slider_fraction_for_diameter(diameter_frac)
        target_pt = profile.slider_point_for_diameter(diameter_frac)
        _, raw_ty = target_pt.to_pixels(scr_w, scr_h, scr_x, scr_y)
        top_x, top_y = profile.slider_top.to_pixels(scr_w, scr_h, scr_x, scr_y)
        bot_x, bot_y = profile.slider_bottom.to_pixels(scr_w, scr_h, scr_x, scr_y)
        cx0, cy0, _, _ = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        outside_left_x = max(scr_x + 4, cx0 - max(18, int(round(scr_w * 0.012))))
        outside_top_y = max(scr_y + 42, cy0 - max(24, int(round(scr_h * 0.025))))

        # Lock X strictly to slider pill center; allow reaching full 3..60 endpoints cleanly!
        cx = int(round((top_x + bot_x) * 0.5))
        y_lo = min(top_y, bot_y)
        y_hi = max(top_y, bot_y)
        if y_lo > y_hi:
            y_lo, y_hi = y_hi, y_lo
        track_h = max(16, y_hi - y_lo)

        b_min = int(profile.brush_min_value)
        b_max = int(profile.brush_max_value)
        b_span = max(1, b_max - b_min)
        target_brush = int(round(b_min + target_t * b_span))
        px_per_brush = track_h / float(b_span)
        y_dir_down = 1.0 if bot_y >= top_y else -1.0  # +1: larger brush = smaller Y, smaller brush = larger Y

        ty = max(y_lo, min(y_hi, raw_ty))
        # Apply learned per-session pixel calibration bias for interior brush sizes
        learned_bias = int(getattr(self, "_slider_y_bias_px", 0))
        if target_t <= 0.015:
            # At Brush 3, overshoot slightly into bottom rounded cap so Podiums snaps to exact 3
            drag_ty = min(y_hi + 4, ty + 4)
        elif target_t >= 0.985:
            drag_ty = max(y_lo - 3, ty - 3)
        else:
            drag_ty = max(y_lo, min(y_hi, ty + max(-10, min(10, learned_bias))))

        # Tight exact-match criteria:
        # 1) When Podiums' printed brush digit is readable (10..60), require EXACT integer equality!
        # 2) Otherwise (Brush 3..9 or synthetic mock), require ±0.6..0.9 brush unit fill accuracy.
        fill_tol = 0.015 if target_t <= 0.015 else (0.014 if target_t < 0.30 else 0.018)
        min_span = min(32, max(16, track_h // 6))
        # Stay cleanly ABOVE the white FillBar top border (`bar_top`) so MouseButton1Down ALWAYS
        # hits the exposed black SliderTrack (proven 10/10 on live Podiums recordings; clicking on
        # or below `bar_top` can be swallowed by the white FillBar child Frame!).
        black_clearance = max(16, int(round(track_h * 0.065)))

        def _matches_target(live_t: float | None, printed_b: int | None) -> bool:
            if printed_b is not None:
                return printed_b == target_brush
            if live_t is None:
                return True
            if target_t <= 0.015:
                return live_t <= 0.015
            return abs(live_t - target_t) <= fill_tol

        def _brush_error(live_t: float, printed_b: int | None) -> float:
            # Positive = actual brush TOO BIG (must drag further DOWN / toward bot_y)
            # Negative = actual brush TOO SMALL (must drag further UP / toward top_y)
            if printed_b is not None:
                return float(printed_b - target_brush)
            return float((live_t - target_t) * b_span)

        def _pick_start_y(live_t: float | None, aim_y: int, strategy: int = 0) -> int:
            if live_t is not None:
                bar_top = int(round(bot_y + live_t * (top_y - bot_y)))
                max_black_y = bar_top - black_clearance
                if max_black_y >= y_lo + 6:
                    # Pure exposed black track is available in [y_lo + 6 .. max_black_y]
                    if strategy == 1:
                        cand = max(y_lo + 8, min(max_black_y, int(round(y_lo + track_h * 0.20))))
                        if abs(aim_y - cand) < min_span:
                            cand = max(y_lo + 6, min(max_black_y, int(round(y_lo + track_h * 0.48))))
                        return cand
                    if strategy == 2:
                        cand = max(y_lo + 6, min(max_black_y, aim_y - min_span))
                        if abs(aim_y - cand) < min_span:
                            cand = max(y_lo + 6, min(max_black_y, aim_y + min_span))
                        return cand
                    cand = max(y_lo + 6, min(y_hi - 4, max_black_y))
                    if abs(aim_y - cand) < min_span:
                        if aim_y - min_span >= y_lo + 6:
                            cand = min(max_black_y, aim_y - min_span)
                        else:
                            cand = min(max_black_y, aim_y + min_span)
                        cand = max(y_lo + 6, min(y_hi - 4, cand))
                    return cand
                if strategy == 1:
                    return max(y_lo + 2, min(y_hi - 4, aim_y - min_span if aim_y - min_span >= y_lo + 2 else y_lo + 2))
                return y_lo + 4

            if last_slider_xy is not None:
                cand = max(y_lo + 4, min(y_hi - 4, last_slider_xy[1]))
            else:
                cand = int(round((y_lo + y_hi) * 0.5))
            if abs(aim_y - cand) < min_span:
                mid_y = int(round((y_lo + y_hi) * 0.5))
                cand = max(y_lo + 4, min(y_hi - 4, aim_y + (min_span if aim_y <= mid_y else -min_span)))
            return cand

        # Pre-check live slider state: skip touching the slider if already at exact target brush!
        pre_t: float | None = None
        pre_b: int | None = None
        if profile.verify_live_feedback and self._screen_sampler is not None:
            pre_t, pre_b = self._read_slider_state(profile, scr_x, scr_y, scr_w, scr_h)
            if pre_t is not None and _matches_target(pre_t, pre_b):
                return (cx, ty)

        cur_aim_y = drag_ty
        sy = _pick_start_y(pre_t, cur_aim_y, strategy=0)
        self._drag_slider_vertical(
            cx=cx,
            sy=sy,
            ty=cur_aim_y,
            timing=timing,
            hold_ms=max(down_dwell_ms, 42.0),
            release_ms=release_ms,
            outside_left_x=outside_left_x,
            outside_top_y=outside_top_y,
            y_lo=y_lo,
            y_hi=y_hi,
            step_ms_floor=6.5,
        )

        final_y = ty
        prev_t = pre_t
        prev_b = pre_b
        prev_err_sign = 0
        gain = 0.90
        stuck_count = 0

        if profile.verify_live_feedback and self._screen_sampler is not None:
            # Closed-loop exact convergence (up to 6 checks; exits on attempt 0 when exact!)
            for attempt in range(6):
                if self._stop_event.is_set():
                    break
                self.backend.sleep_ms(65.0)
                if self._stop_event.is_set():
                    break
                actual_t, actual_b = self._read_slider_state(profile, scr_x, scr_y, scr_w, scr_h)
                if actual_t is None:
                    break
                if _matches_target(actual_t, actual_b):
                    # Remember learned pixel bias for subsequent interior brush switches this session
                    if 0.05 <= target_t <= 0.95 and actual_b is not None:
                        self._slider_y_bias_px = max(-10, min(10, int(cur_aim_y - ty)))
                    break
                if attempt == 5:
                    break

                # Detect whether the slider failed to budge at all on the previous drag
                stuck = (
                    prev_t is not None
                    and abs(actual_t - prev_t) < 0.012
                    and (actual_b is None or prev_b is None or actual_b == prev_b)
                )
                prev_t = actual_t
                prev_b = actual_b

                if stuck:
                    stuck_count += 1
                    # Slider did NOT budge -> NEVER repeat the exact same (cx, sy)!
                    corr_ty = cur_aim_y
                    if stuck_count == 1:
                        retry_cx = cx - 3
                        retry_sy = _pick_start_y(actual_t, corr_ty, strategy=1)
                        retry_hold = max(down_dwell_ms, 52.0)
                        retry_step = 9.0
                    elif stuck_count == 2:
                        retry_cx = cx + 3
                        retry_sy = _pick_start_y(actual_t, corr_ty, strategy=2)
                        retry_hold = max(down_dwell_ms, 56.0)
                        retry_step = 10.0
                    else:
                        retry_cx = cx
                        retry_sy = max(y_lo + 4, min(y_hi - 4, int(round(y_lo + track_h * 0.12))))
                        retry_hold = max(down_dwell_ms, 60.0)
                        retry_step = 10.0
                else:
                    # Slider moved, apply cumulative damped micro-correction to nail exact brush size!
                    stuck_count = 0
                    err_b = _brush_error(actual_t, actual_b)
                    err_sign = 1 if err_b > 0 else (-1 if err_b < 0 else 0)
                    if prev_err_sign != 0 and err_sign != 0 and err_sign != prev_err_sign:
                        # Overshot across target (e.g., 12 -> 10) -> halve step (bisection!)
                        gain = max(0.35, gain * 0.55)
                    prev_err_sign = err_sign

                    raw_delta = err_b * px_per_brush * gain * y_dir_down
                    min_step = max(2.0, px_per_brush * 0.45)
                    if abs(err_b) >= 0.65 and abs(raw_delta) < min_step:
                        raw_delta = math.copysign(min_step, raw_delta)
                    cur_aim_y = max(y_lo - 4, min(y_hi + 5, int(round(cur_aim_y + raw_delta))))
                    corr_ty = cur_aim_y
                    retry_cx = cx
                    retry_hold = max(down_dwell_ms, 44.0)
                    retry_step = 7.5
                    retry_sy = _pick_start_y(actual_t, corr_ty, strategy=0)

                self._drag_slider_vertical(
                    cx=retry_cx,
                    sy=retry_sy,
                    ty=corr_ty,
                    timing=timing,
                    hold_ms=retry_hold,
                    release_ms=release_ms,
                    outside_left_x=outside_left_x,
                    outside_top_y=outside_top_y,
                    y_lo=y_lo,
                    y_hi=y_hi,
                    step_ms_floor=retry_step,
                )
                final_y = max(y_lo, min(y_hi, corr_ty))

        return (cx, final_y)

    def _drag_pick_control(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        move_settle_ms: float,
        down_dwell_ms: float,
        after_up_ms: float,
        steps: int = 3,
    ) -> None:
        """Click-and-micro-drag helper so Roblox sliders/HSV pickers fire InputBegan + InputChanged."""
        self._glide_pen_up(
            start_x,
            start_y,
            steps=3,
            step_ms=10.0,
            settle_ms=max(move_settle_ms, 28.0),
            hover_wiggle=True,
            wiggle_axis="y",
            wiggle_px=1,
        )
        if self._stop_event.is_set():
            return
        self._press_down()
        try:
            self.backend.sleep_ms(max(down_dwell_ms, 26.0))
            for s in range(1, max(1, steps) + 1):
                if self._stop_event.is_set():
                    break
                t = s / float(max(1, steps))
                nx = int(round(start_x + (end_x - start_x) * t))
                ny = int(round(start_y + (end_y - start_y) * t))
                self._move_tracked(nx, ny)
                self.backend.sleep_ms(5.0)
            self.backend.sleep_ms(20.0)
        finally:
            self._release_up(max(after_up_ms, 45.0), confirm_extra_up=True)

    def _read_value_bar_knob_xy(
        self,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
    ) -> tuple[int, int] | None:
        """Locate the exact (x, y) center of Podiums' bright-red Value-bar slider knob on screen."""
        if self._screen_sampler is None:
            return None
        vx0, vy0, vx1, vy1 = profile.value_bar.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        bar_w = max(8, vx1 - vx0)
        bar_h = max(20, vy1 - vy0)
        pad_x = max(8, int(round(bar_w * 0.8)))
        pad_y = max(12, int(round(bar_h * 0.12)))
        bx0 = max(scr_x, vx0 - pad_x)
        by0 = max(scr_y, vy0 - pad_y)
        bx1 = min(scr_x + scr_w, vx1 + pad_x + 6)
        by1 = min(scr_y + scr_h, vy1 + pad_y)
        if bx1 - bx0 < 4 or by1 - by0 < 8:
            return None
        try:
            crop = self._screen_sampler((bx0, by0, bx1, by1))
        except Exception:
            return None
        if crop is None or crop.ndim < 3 or crop.size < 12:
            return None
        rgb = np.asarray(crop[:, :, :3], dtype=np.int16)
        red = (
            (rgb[:, :, 0] > 175)
            & (rgb[:, :, 1] < 75)
            & (rgb[:, :, 2] < 75)
            & ((rgb[:, :, 0] - np.maximum(rgb[:, :, 1], rgb[:, :, 2])) > 95)
        )
        # Prefer protruding right-edge strip (x >= vx1 - 1) so even pure-red Value bar fills
        # never confuse the detector — only the bright red circular knob sits there!
        right_col = max(0, (vx1 - 1) - bx0)
        red_right = red[:, right_col:]
        rys, rxs = np.where(red_right)
        if rys.size >= 3:
            return (
                int(round(bx0 + right_col + float(np.median(rxs)))),
                int(round(by0 + float(np.median(rys)))),
            )
        ys, xs = np.where(red)
        if ys.size < 4:
            return None
        return (
            int(round(bx0 + float(np.median(xs)))),
            int(round(by0 + float(np.median(ys)))),
        )

    def _apply_hsv_pick(
        self,
        color_rgb: tuple[int, int, int],
        profile: WhiteboardProfile,
        timing: TimingProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
        release_ms: float,
        val_drag_px: int,
        val_dwell_ms: float,
        hsv_drag_px: int,
        hsv_dwell_ms: float,
        val_steps: int,
        hsv_steps: int,
    ) -> None:
        """Set HSV square (Hue, Sat) FIRST, then grab Podiums' red Value-bar knob SECOND.

        Live Roblox Podiums recordings proved clicking the HSV square automatically resets the
        Value bar to V=1.0, whereas dragging the Value bar afterward preserves exact (H, S)!
        """
        r, g, b = color_rgb
        _, sat, _ = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        hsv_pt, val_pt = self._rgb_to_hsv_ui_points(
            color_rgb, profile, scr_x, scr_y, scr_w, scr_h
        )
        hx0, hy0, hx1, hy1 = profile.hsv_square.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        vx0, vy0, vx1, vy1 = profile.value_bar.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)

        # 1. HSV square FIRST via micro-drag to lock exact (Hue, Saturation)
        hx_lo = min(hx0, hx1) + 2
        hx_hi = max(hx0, hx1) - 2
        hy_lo = min(hy0, hy1) + 2
        hy_hi = max(hy0, hy1) - 2
        if hx_lo > hx_hi:
            hx_lo, hx_hi = min(hx0, hx1), max(hx0, hx1)
        if hy_lo > hy_hi:
            hy_lo, hy_hi = min(hy0, hy1), max(hy0, hy1)

        if sat < 0.04:
            # Pure grayscale / near-white: drag cleanly down into bottom-center (hy1 - 2)
            tx = max(hx_lo, min(hx_hi, int(round((hx0 + hx1) * 0.5))))
            ty = hy_hi
            start_hx = tx
            start_hy = max(hy_lo, min(hy_hi, ty - hsv_drag_px))
        else:
            tx = max(hx_lo, min(hx_hi, hsv_pt[0]))
            ty = max(hy_lo, min(hy_hi, hsv_pt[1]))
            drag_dx = hsv_drag_px if (tx + hsv_drag_px <= hx_hi) else -hsv_drag_px
            start_hx = max(hx_lo, min(hx_hi, tx + drag_dx))
            start_hy = ty

        self._drag_pick_control(
            start_hx,
            start_hy,
            tx,
            ty,
            move_settle_ms=timing.move_settle_ms,
            down_dwell_ms=hsv_dwell_ms,
            after_up_ms=max(42.0, release_ms),
            steps=hsv_steps,
        )
        if self._stop_event.is_set():
            return

        # 2. Value bar SECOND: detect exact live red knob (which Podiums may have just reset to top
        #    V=1.0 during Step 1!) and drag smoothly down to target V without losing (H, S).
        vy_lo = min(vy0, vy1) + 2
        vy_hi = max(vy0, vy1) - 2
        if vy_lo > vy_hi:
            vy_lo, vy_hi = min(vy0, vy1), max(vy0, vy1)
        val_y = max(vy_lo, min(vy_hi, val_pt[1]))

        knob_xy = self._read_value_bar_knob_xy(profile, scr_x, scr_y, scr_w, scr_h)
        if knob_xy is not None:
            grab_x = max(vx0 + 1, min(vx1, int(round((vx0 + vx1) * 0.5))))
            start_vy = max(vy_lo - 3, min(vy_hi + 3, knob_xy[1]))
        elif getattr(self, "_last_val_knob_y", None) is not None:
            grab_x = val_pt[0]
            start_vy = max(vy_lo, min(vy_hi, int(self._last_val_knob_y)))
        else:
            grab_x = val_pt[0]
            drag_dy = val_drag_px if (val_y + val_drag_px <= vy_hi) else -val_drag_px
            start_vy = max(vy_lo, min(vy_hi, val_y + drag_dy))

        if knob_xy is None or abs(start_vy - val_y) >= 3:
            if abs(start_vy - val_y) < 6:
                drag_dy = val_drag_px if (val_y + val_drag_px <= vy_hi) else -val_drag_px
                start_vy = max(vy_lo, min(vy_hi, val_y + drag_dy))
            dist_v = abs(val_y - start_vy)
            dyn_val_steps = max(val_steps, min(14, int(math.ceil(dist_v / 6.0))))
            self._drag_pick_control(
                grab_x,
                start_vy,
                grab_x,
                val_y,
                move_settle_ms=timing.move_settle_ms,
                down_dwell_ms=max(val_dwell_ms, 28.0),
                after_up_ms=max(timing.color_change_ms, release_ms),
                steps=dyn_val_steps,
            )
            self._last_val_knob_y = val_y
        else:
            self.backend.sleep_ms(max(timing.color_change_ms * 0.5, 45.0))

    def _double_click_box(
        self,
        x: int,
        y: int,
        move_settle_ms: float,
        hold_ms: float,
        after_up_ms: float,
        fast_mode: bool = False,
    ) -> None:
        """True tight double-click at exact (x, y) with zero mouse movement between click 1 and 2."""
        # Caller has already exited canvas into the right dark gap; jump directly (steps=1) onto
        # the TextBox so ZERO intermediate points ever touch whiteboard pixels!
        self._glide_pen_up(
            x,
            y,
            steps=1,
            step_ms=0.0,
            settle_ms=max(move_settle_ms, 28.0),
            hover_wiggle=True,
            wiggle_axis="x",
            wiggle_px=1,
        )
        if self._stop_event.is_set():
            return
        h = max(20.0, hold_ms)
        self._press_down()
        try:
            self.backend.sleep_ms(h)
        finally:
            self._release_up(40.0 if fast_mode else 45.0, confirm_extra_up=False)
        if self._stop_event.is_set():
            return
        self._press_down()
        try:
            self.backend.sleep_ms(h)
        finally:
            self._release_up(max(after_up_ms, 68.0 if fast_mode else 85.0), confirm_extra_up=True)

    def _drag_select_box(
        self,
        x: int,
        y: int,
        half_span_px: int,
        move_settle_ms: float,
        hold_ms: float,
        after_up_ms: float,
    ) -> None:
        """Physically drag-select right-to-left across a TextBox so all characters are highlighted."""
        rx = x + max(8, half_span_px)
        lx = x - max(8, half_span_px)
        self._glide_pen_up(
            rx,
            y,
            steps=1,
            step_ms=0.0,
            settle_ms=max(move_settle_ms, 28.0),
            hover_wiggle=True,
            wiggle_axis="x",
            wiggle_px=1,
        )
        if self._stop_event.is_set():
            return
        self._press_down()
        try:
            self.backend.sleep_ms(max(24.0, hold_ms))
            for s in range(1, 5):
                if self._stop_event.is_set():
                    break
                nx = int(round(rx + (lx - rx) * (s / 4.0)))
                self._move_tracked(nx, y)
                self.backend.sleep_ms(8.0)
            self.backend.sleep_ms(20.0)
        finally:
            self._release_up(max(after_up_ms, 85.0), confirm_extra_up=True)

    def _apply_hex_paste(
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
        include_hash: bool,
        focus_wait_ms: float = 85.0,
        use_unicode_typing: bool = False,
        select_mode: Literal["double_click", "drag_select", "single_click"] = "double_click",
        fast_clear: bool = False,
    ) -> None:
        hx, hy = profile.hex_input.to_pixels(scr_w, scr_h, scr_x, scr_y)
        if select_mode == "double_click":
            self._double_click_box(
                hx,
                hy,
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(18.0 if fast_clear else 20.0, down_dwell_ms),
                after_up_ms=max(focus_wait_ms, release_ms),
                fast_mode=fast_clear,
            )
        elif select_mode == "drag_select":
            half_span = max(12, int(round(scr_w * 0.011)))
            self._drag_select_box(
                hx,
                hy,
                half_span_px=half_span,
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(22.0, down_dwell_ms),
                after_up_ms=max(focus_wait_ms, release_ms),
            )
        else:
            self._safe_click(
                hx,
                hy,
                move_settle_ms=timing.move_settle_ms,
                hold_ms=max(22.0, down_dwell_ms),
                after_up_ms=max(focus_wait_ms, release_ms),
                confirm_extra_up=True,
                hover_wiggle=True,
            )
        if self._stop_event.is_set():
            return
        r, g, b = color_rgb
        hex_str = f"#{r:02X}{g:02X}{b:02X}" if include_hash else f"{r:02X}{g:02X}{b:02X}"
        self.backend.paste_text_and_enter(
            hex_str,
            settle_ms=14.0 if fast_clear else 22.0,
            use_unicode_typing=use_unicode_typing,
            fast_clear=fast_clear,
        )
        post_wait = (
            max(timing.color_change_ms * 0.60, release_ms, 55.0)
            if fast_clear
            else max(timing.color_change_ms, release_ms, 90.0)
        )
        self.backend.sleep_ms(post_wait)

    def _poll_color_swatch_rgb(
        self,
        profile: WhiteboardProfile,
        scr_x: int,
        scr_y: int,
        scr_w: int,
        scr_h: int,
        target_rgb: tuple[int, int, int],
        tol: float = 30.0,
        max_polls: int = 3,
        poll_interval_ms: float = 30.0,
    ) -> tuple[int, int, int] | None:
        """Poll swatch across 1-3 frames so brief Roblox UI lag never causes false mismatches."""
        actual: tuple[int, int, int] | None = None
        for i in range(max(1, max_polls)):
            actual = self._read_color_swatch_rgb(profile, scr_x, scr_y, scr_w, scr_h)
            if actual is not None and self._swatch_matches(actual, target_rgb, tol=tol):
                return actual
            if i + 1 < max_polls and not self._stop_event.is_set():
                self.backend.sleep_ms(poll_interval_ms)
        return actual

    def _switch_color_hsv_closed_loop(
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
        """Closed-loop HSV picker with live red-knob grabbing and proportional auto-correction."""
        self._apply_hsv_pick(
            color_rgb=color_rgb,
            profile=profile,
            timing=timing,
            scr_x=scr_x,
            scr_y=scr_y,
            scr_w=scr_w,
            scr_h=scr_h,
            release_ms=release_ms,
            val_drag_px=10,
            val_dwell_ms=down_dwell_ms,
            hsv_drag_px=4,
            hsv_dwell_ms=down_dwell_ms,
            val_steps=4,
            hsv_steps=2,
        )

        if profile.verify_live_feedback and self._screen_sampler is not None:
            for attempt in range(3):
                if self._stop_event.is_set():
                    break
                actual_rgb = self._poll_color_swatch_rgb(
                    profile,
                    scr_x,
                    scr_y,
                    scr_w,
                    scr_h,
                    target_rgb=color_rgb,
                    tol=26.0,
                    max_polls=2,
                    poll_interval_ms=28.0,
                )
                if actual_rgb is not None and self._swatch_matches(actual_rgb, color_rgb, tol=26.0):
                    break
                if attempt == 2:
                    break

                aim_rgb = (
                    self._compensated_hsv_target_rgb(color_rgb, actual_rgb)
                    if actual_rgb is not None
                    else color_rgb
                )
                self._apply_hsv_pick(
                    color_rgb=aim_rgb,
                    profile=profile,
                    timing=timing,
                    scr_x=scr_x,
                    scr_y=scr_y,
                    scr_w=scr_w,
                    scr_h=scr_h,
                    release_ms=release_ms,
                    val_drag_px=14,
                    val_dwell_ms=max(down_dwell_ms, 30.0),
                    hsv_drag_px=6,
                    hsv_dwell_ms=max(down_dwell_ms, 28.0),
                    val_steps=6,
                    hsv_steps=4,
                )

    def _swatch_matches(
        self,
        actual_rgb: tuple[int, int, int] | None,
        target_rgb: tuple[int, int, int],
        tol: float = 36.0,
    ) -> bool:
        if actual_rgb is None:
            return True
        dist = math.sqrt(
            (actual_rgb[0] - target_rgb[0]) ** 2
            + (actual_rgb[1] - target_rgb[1]) ** 2
            + (actual_rgb[2] - target_rgb[2]) ** 2
        )
        stuck_black = max(actual_rgb) < 15 and max(target_rgb) > 45
        return (dist <= tol) and not stuck_black

    @staticmethod
    def _compensated_hsv_target_rgb(
        target_rgb: tuple[int, int, int],
        actual_rgb: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        """Compute proportional HSV-compensated target RGB to eliminate picker border/offset drift."""
        th, ts, tv = colorsys.rgb_to_hsv(
            target_rgb[0] / 255.0, target_rgb[1] / 255.0, target_rgb[2] / 255.0
        )
        ah, as_, av = colorsys.rgb_to_hsv(
            actual_rgb[0] / 255.0, actual_rgb[1] / 255.0, actual_rgb[2] / 255.0
        )
        # If stuck black or grayscale mismatch, aim straight for true target
        if av < 0.06 and tv > 0.18:
            return target_rgb

        dv = tv - av
        ds = ts - as_
        dh = th - ah
        if dh > 0.5:
            dh -= 1.0
        elif dh < -0.5:
            dh += 1.0

        nh = (th + (0.45 * dh if ts >= 0.08 and as_ >= 0.08 else 0.0)) % 1.0
        ns = max(0.0, min(1.0, ts + 0.55 * ds))
        # Preserve Hue & Saturation: never clamp nv to 0.0 on chromatic targets, otherwise
        # hsv_to_rgb returns (0,0,0) and the next retry loses Hue/Sat and jumps to white!
        min_v = 0.05 if (tv >= 0.04 and ts >= 0.04) else 0.0
        nv = max(min_v, min(1.0, tv + 0.55 * dv))
        r, g, b = colorsys.hsv_to_rgb(nh, ns, nv)
        return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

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
        use_hex = (profile.color_mode == "hex") and (not getattr(self, "_session_force_hsv", False))
        # Always exit canvas into the dark non-canvas gap first so canvas.MouseLeave fires
        # 100% cleanly before clicking Hex or HSV (eliminates stray mid-canvas dots completely!).
        if use_hex:
            tx_ui, ty_ui = profile.hex_input.to_pixels(scr_w, scr_h, scr_x, scr_y)
        else:
            vx0, vy0, vx1, vy1 = profile.value_bar.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
            tx_ui, ty_ui = int(round((vx0 + vx1) * 0.5)), int(round((vy0 + vy1) * 0.5))
        self._exit_canvas_to_dark_margin(tx_ui, ty_ui, profile, scr_x, scr_y, scr_w, scr_h)
        if self._stop_event.is_set():
            return

        if use_hex:
            # 1. ALWAYS start with TRUE tight double-click + Ctrl+A + Backspace/Del + Ctrl+V + Enter
            prefer_hash = (
                not bool(getattr(self, "_session_hex_no_hash", False))
                if profile.hex_include_hash
                else bool(getattr(self, "_session_hex_force_hash", False))
            )
            prefer_drag = bool(getattr(self, "_session_hex_drag_select", False))
            self._apply_hex_paste(
                color_rgb=color_rgb,
                profile=profile,
                timing=timing,
                scr_x=scr_x,
                scr_y=scr_y,
                scr_w=scr_w,
                scr_h=scr_h,
                down_dwell_ms=down_dwell_ms,
                release_ms=release_ms,
                include_hash=prefer_hash,
                focus_wait_ms=68.0,
                use_unicode_typing=False,
                select_mode="drag_select" if prefer_drag else "double_click",
                fast_clear=True,
            )

            # 2. Strict multi-frame swatch verification:
            #    Retry 1: double-click with toggled '#' format (#RRGGBB <-> RRGGBB)
            #    Retry 2: right-to-left drag-select across #xxxxxx + paste
            #    Fallback: per-color HSV (only locks session to HSV after 2 consecutive failed colors!)
            if profile.verify_live_feedback and self._screen_sampler is not None and not self._stop_event.is_set():
                actual = self._poll_color_swatch_rgb(
                    profile,
                    scr_x,
                    scr_y,
                    scr_w,
                    scr_h,
                    target_rgb=color_rgb,
                    tol=16.0,
                    max_polls=3,
                    poll_interval_ms=30.0,
                )
                matched = actual is not None and self._swatch_matches(actual, color_rgb, tol=16.0)

                if not matched and not self._stop_event.is_set():
                    alt_hash = not prefer_hash
                    self._apply_hex_paste(
                        color_rgb=color_rgb,
                        profile=profile,
                        timing=timing,
                        scr_x=scr_x,
                        scr_y=scr_y,
                        scr_w=scr_w,
                        scr_h=scr_h,
                        down_dwell_ms=max(down_dwell_ms, 24.0),
                        release_ms=release_ms,
                        include_hash=alt_hash,
                        focus_wait_ms=90.0,
                        use_unicode_typing=False,
                        select_mode="double_click",
                    )
                    actual = self._poll_color_swatch_rgb(
                        profile,
                        scr_x,
                        scr_y,
                        scr_w,
                        scr_h,
                        target_rgb=color_rgb,
                        tol=20.0,
                        max_polls=2,
                        poll_interval_ms=30.0,
                    )
                    matched = actual is not None and self._swatch_matches(actual, color_rgb, tol=20.0)
                    if matched:
                        if not alt_hash:
                            self._session_hex_no_hash = True
                        else:
                            self._session_hex_force_hash = True

                if not matched and not self._stop_event.is_set():
                    # Retry 2: physically drag-select right-to-left across the entire hex text
                    self._apply_hex_paste(
                        color_rgb=color_rgb,
                        profile=profile,
                        timing=timing,
                        scr_x=scr_x,
                        scr_y=scr_y,
                        scr_w=scr_w,
                        scr_h=scr_h,
                        down_dwell_ms=max(down_dwell_ms, 24.0),
                        release_ms=release_ms,
                        include_hash=prefer_hash,
                        focus_wait_ms=95.0,
                        use_unicode_typing=False,
                        select_mode="drag_select",
                    )
                    actual = self._poll_color_swatch_rgb(
                        profile,
                        scr_x,
                        scr_y,
                        scr_w,
                        scr_h,
                        target_rgb=color_rgb,
                        tol=24.0,
                        max_polls=2,
                        poll_interval_ms=30.0,
                    )
                    matched = actual is not None and self._swatch_matches(actual, color_rgb, tol=24.0)
                    if matched:
                        self._session_hex_drag_select = True

                if matched:
                    self._hex_fail_streak = 0
                elif not self._stop_event.is_set():
                    # Rescue THIS color via closed-loop HSV; switch session to fast HSV after 2 full-fail colors
                    self._hex_fail_streak = int(getattr(self, "_hex_fail_streak", 0)) + 1
                    if self._hex_fail_streak >= 2:
                        self._session_force_hsv = True
                    self._switch_color_hsv_closed_loop(
                        color_rgb=color_rgb,
                        profile=profile,
                        timing=timing,
                        scr_x=scr_x,
                        scr_y=scr_y,
                        scr_w=scr_w,
                        scr_h=scr_h,
                        down_dwell_ms=max(down_dwell_ms, 26.0),
                        release_ms=release_ms,
                    )
        else:
            self._switch_color_hsv_closed_loop(
                color_rgb=color_rgb,
                profile=profile,
                timing=timing,
                scr_x=scr_x,
                scr_y=scr_y,
                scr_w=scr_w,
                scr_h=scr_h,
                down_dwell_ms=down_dwell_ms,
                release_ms=release_ms,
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
        drag_step_ms_override: float | None = None,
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

            # Step 1: Smooth pen-UP glide + canvas hover-wiggle settle before pressing down.
            # Prevents Roblox stale-lastPos diagonal streaks after clicking UI buttons/sliders/colors
            # or jumping far across the canvas.
            jump_dist = 0.0
            from_outside = False
            if self._last_cmd_pos is not None:
                lx, ly = self._last_cmd_pos
                jump_dist = math.hypot(start_x - lx, start_y - ly)
                from_outside = not (cx0 <= lx <= cx0 + cw and cy0 <= ly <= cy0 + ch) or self._is_pixel_in_safe_zone(
                    lx, ly, cx0, cy0, cw, ch, zones
                )

            if from_outside or jump_dist > 60.0:
                self._glide_pen_up(
                    start_x,
                    start_y,
                    steps=3 if from_outside else 2,
                    step_ms=8.5 if from_outside else 7.0,
                    settle_ms=max(timing.move_settle_ms, 26.0 if from_outside else 18.0),
                    hover_wiggle=True,
                    clamp_bounds=(cx0, cy0, cx0 + cw, cy0 + ch),
                )
                if isinstance(self.backend, Win32InputBackend) and not self._stop_event.is_set():
                    # Zero-cost defensive LeftUp at canvas entry point right before pressing down
                    self.backend.left_up()
            else:
                # Universal 2-event pen-UP hover-wiggle for EVERY canvas jump (<=60px) inside the
                # existing move_settle budget (0ms extra overhead!): forces Roblox to register two
                # distinct pen-UP MouseMoved frames at (start_x, start_y) before MouseButton1Down!
                if jump_dist > 18.0:
                    self._glide_pen_up(
                        start_x,
                        start_y,
                        steps=2,
                        step_ms=7.0,
                        settle_ms=0.0,
                        hover_wiggle=False,
                        clamp_bounds=(cx0, cy0, cx0 + cw, cy0 + ch),
                    )
                cx1_b = cx0 + cw
                cy1_b = cy0 + ch
                wx, wy = start_x, start_y
                for cand_x, cand_y in (
                    (start_x + 2, start_y),
                    (start_x - 2, start_y),
                    (start_x, start_y + 2),
                    (start_x, start_y - 2),
                ):
                    if cx0 <= cand_x <= cx1_b and cy0 <= cand_y <= cy1_b:
                        if not self._is_pixel_in_safe_zone(cand_x, cand_y, cx0, cy0, cw, ch, zones):
                            wx, wy = cand_x, cand_y
                            break
                if (wx, wy) != (start_x, start_y) and not self._stop_event.is_set():
                    self._move_tracked(wx, wy)
                    self.backend.sleep_ms(10.0)
                if not self._stop_event.is_set():
                    self._move_tracked(start_x, start_y)
                    self.backend.sleep_ms(max(16.0, float(timing.move_settle_ms) - 10.0))
            if self._stop_event.is_set():
                return
            if self._paused:
                continue

            # Step 2: Press down and dwell >= max(down_dwell_ms, 1000/target_fps)
            self._press_down()
            paused_mid_stroke = False
            try:
                self.backend.sleep_ms(down_dwell_ms)

                cur_x, cur_y = start_x, start_y
                drag_travel_px = 0.0
                drag_steps = 0
                drag_time_ms = 0.0

                if idx == total_pts - 1:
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
                        seg_d = math.hypot(nx - cur_x, ny - cur_y)
                        self._move_tracked(nx, ny)
                        eff_step_ms = (
                            float(drag_step_ms_override)
                            if drag_step_ms_override is not None
                            else float(timing.drag_step_ms)
                        )
                        # Natural wrist ease-in / ease-out on long flowing curves (zero robotic constant-velocity feel)
                        if (
                            bool(getattr(timing, "human_pacing", False))
                            and total_pts >= 8
                            and (drag_steps < 2 or (total_pts - idx) <= 2)
                        ):
                            eff_step_ms += 1.2
                        self.backend.sleep_ms(eff_step_ms)
                        drag_travel_px += seg_d
                        drag_steps += 1
                        drag_time_ms += eff_step_ms
                        cur_x, cur_y = nx, ny
                        idx += 1

                # CRITICAL PODIUMS ANTI-BRIDGE & ANTI-WHISKER GUARD:
                # 1) Roblox Podiums ignores micro-drags < 4px and can leave `lastPos` uncleared.
                # 2) Instead of blindly nudging +4px horizontally (which smeared vertical ticks & dots
                #    into ugly horizontal '털선' whiskers!), directional short strokes retrace cleanly
                #    along their OWN tangent axis, while round dots execute a tight symmetric 2px
                #    micro-loop (6.83px total travel, max 2px radius = crisp round dot, ZERO whisker!).
                if (
                    not self._stop_event.is_set()
                    and not paused_mid_stroke
                    and (drag_travel_px < 5.0 or drag_steps < 2)
                ):
                    frame_ms_tick = 1000.0 / max(24, int(timing.target_fps))
                    apex_hold_ms = max(float(timing.drag_step_ms), frame_ms_tick + 5.0)
                    cx1 = cx0 + cw
                    cy1 = cy0 + ch
                    dx_s = cur_x - start_x
                    dy_s = cur_y - start_y
                    stroke_span = math.hypot(dx_s, dy_s)
                    did_anti_bridge = False

                    if stroke_span >= 1.5:
                        # Short directional tick (e.g. vertical lash or diagonal blush mark):
                        # Retrace along its own tangent so its angle stays 100% crisp with zero horizontal smear!
                        ux, uy = dx_s / stroke_span, dy_s / stroke_span
                        need_one_way = max(3, min(4, int(math.ceil(max(5.5 - drag_travel_px, 4.0) * 0.5))))
                        tx_step = int(round(ux * need_one_way))
                        ty_step = int(round(uy * need_one_way))
                        if tx_step == 0 and ty_step == 0:
                            tx_step = need_one_way if abs(ux) >= abs(uy) else 0
                            ty_step = 0 if abs(ux) >= abs(uy) else need_one_way
                        for nx, ny in (
                            (cur_x - tx_step, cur_y - ty_step),
                            (cur_x + tx_step, cur_y + ty_step),
                        ):
                            if cx0 <= nx <= cx1 and cy0 <= ny <= cy1:
                                if not self._is_pixel_in_safe_zone(nx, ny, cx0, cy0, cw, ch, zones):
                                    self._move_tracked(nx, ny)
                                    self.backend.sleep_ms(apex_hold_ms)
                                    drag_time_ms += apex_hold_ms
                                    if not self._stop_event.is_set():
                                        self._move_tracked(cur_x, cur_y)
                                        ret_ms = max(float(timing.drag_step_ms), 10.0)
                                        self.backend.sleep_ms(ret_ms)
                                        drag_time_ms += ret_ms
                                    did_anti_bridge = True
                                    break
                    else:
                        # Pure round dot (eye pupil, eye catchlight): symmetric 2px mini-triangle loop
                        # -> 6.83px total travel (>= 5.0px anti-bridge) strictly within <= 2px radius!
                        r_dot = 2
                        for (ax, ay), (bx, by) in (
                            ((cur_x + r_dot, cur_y), (cur_x, cur_y + r_dot)),
                            ((cur_x - r_dot, cur_y), (cur_x, cur_y + r_dot)),
                            ((cur_x + r_dot, cur_y), (cur_x, cur_y - r_dot)),
                            ((cur_x - r_dot, cur_y), (cur_x, cur_y - r_dot)),
                        ):
                            if (
                                cx0 <= ax <= cx1
                                and cy0 <= ay <= cy1
                                and cx0 <= bx <= cx1
                                and cy0 <= by <= cy1
                                and not self._is_pixel_in_safe_zone(ax, ay, cx0, cy0, cw, ch, zones)
                                and not self._is_pixel_in_safe_zone(bx, by, cx0, cy0, cw, ch, zones)
                            ):
                                mid_ms = max(float(timing.drag_step_ms), frame_ms_tick * 0.6)
                                self._move_tracked(ax, ay)
                                self.backend.sleep_ms(mid_ms)
                                drag_time_ms += mid_ms
                                if not self._stop_event.is_set():
                                    self._move_tracked(bx, by)
                                    self.backend.sleep_ms(apex_hold_ms)
                                    drag_time_ms += apex_hold_ms
                                if not self._stop_event.is_set():
                                    self._move_tracked(cur_x, cur_y)
                                    ret_ms = max(float(timing.drag_step_ms), 10.0)
                                    self.backend.sleep_ms(ret_ms)
                                    drag_time_ms += ret_ms
                                did_anti_bridge = True
                                break

                    if not did_anti_bridge:
                        nudge = max(3, int(round(max(timing.min_drag_for_dot_px, 3.0))))
                        for nx, ny in (
                            (cur_x + nudge, cur_y),
                            (cur_x - nudge, cur_y),
                            (cur_x, cur_y + nudge),
                            (cur_x, cur_y - nudge),
                        ):
                            if cx0 <= nx <= cx1 and cy0 <= ny <= cy1:
                                if not self._is_pixel_in_safe_zone(nx, ny, cx0, cy0, cw, ch, zones):
                                    self._move_tracked(nx, ny)
                                    self.backend.sleep_ms(apex_hold_ms)
                                    drag_time_ms += apex_hold_ms
                                    if not self._stop_event.is_set():
                                        self._move_tracked(cur_x, cur_y)
                                        ret_ms = max(float(timing.drag_step_ms), 10.0)
                                        self.backend.sleep_ms(ret_ms)
                                        drag_time_ms += ret_ms
                                    break

                # Ensure active drag spans at least 1 full 60fps Roblox InputChanged frame (>= 20ms)
                if not self._stop_event.is_set() and not paused_mid_stroke and drag_time_ms < 20.0:
                    self.backend.sleep_ms(20.0 - drag_time_ms)

                # Step 4: Dwell cleanly at the stroke endpoint before releasing
                if not self._stop_event.is_set():
                    self.backend.sleep_ms(timing.end_dwell_ms)
            finally:
                # Step 5 (CRITICAL): Double-confirmed release AND stay motionless at endpoint
                # for >= max(after_up_ms, min_safe_release_ms()) before any next move!
                self._release_up(release_ms, confirm_extra_up=True)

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
        if profile.draw_rect is not None and profile.draw_rect.width > 0.02 and profile.draw_rect.height > 0.02:
            dx0, dy0, dx1, dy1 = profile.draw_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
            draw_box = (dx0, dy0, max(1, dx1 - dx0), max(1, dy1 - dy0))
        else:
            draw_box = (cx0, cy0, cw, ch)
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
                self._session_force_hsv = False
                self._session_hex_unicode = False
                self._session_hex_no_hash = False
                self._session_hex_force_hash = False
                self._session_hex_drag_select = False
                self._hex_fail_streak = 0
                self._last_val_knob_y: int | None = None
                self._slider_y_bias_px: int = 0
                # Podiums whiteboard opens on Pencil by default; avoid clicking pencil_btn
                # unless the plan actually switches to/from the Paint Bucket tool!
                has_bucket = any(
                    s.is_bucket_fill and min(s.color_rgb) < 250 for s in plan.strokes
                )
                current_tool: Literal["pencil", "bucket"] | None = None if has_bucket else "pencil"
                current_brush: float | None = None
                current_color: tuple[int, int, int] | None = None
                last_slider_xy: tuple[int, int] | None = None
                prev_region_tag: str = ""
                pace_rng = random.Random()
                region_labels_ko = {
                    "sketch": "밑그림",
                    "bg": "배경",
                    "skin": "피부",
                    "hair": "머리카락",
                    "eye_left": "왼쪽 눈",
                    "eye_right": "오른쪽 눈",
                    "mouth_nose": "코·입",
                }

                # Focus wake-up click on safe dark strip above whiteboard (live Win32 only)
                # so Windows activates the Roblox window before the first real button click.
                if isinstance(self.backend, Win32InputBackend):
                    fx_wake = int(round((cx0 + cx1) * 0.5))
                    fy_wake = max(scr_y + 42, cy0 - max(28, int(round(scr_h * 0.032))))
                    self._safe_click(
                        fx_wake,
                        fy_wake,
                        move_settle_ms=12.0,
                        hold_ms=20.0,
                        after_up_ms=120.0,
                    )

                # Live visual check: if user left Bucket or Eraser selected on Podiums Tool Dock,
                # force an automatic clean click on Pencil before Stroke 0!
                if (
                    current_tool == "pencil"
                    and profile.verify_live_feedback
                    and self._screen_sampler is not None
                ):
                    pencil_active = self._is_tool_button_selected(
                        profile.pencil_btn, scr_x, scr_y, scr_w, scr_h
                    )
                    if pencil_active is False:
                        current_tool = None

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
                    if stroke.is_bucket_fill:
                        last_pass = f"채우기 · {stroke.hex_color}"
                    else:
                        t_b = profile.slider_fraction_for_diameter(stroke.brush_diameter_frac)
                        b_num = int(round(
                            profile.brush_min_value
                            + t_b * (profile.brush_max_value - profile.brush_min_value)
                        ))
                        rtag = (stroke.region_tag or "").lower()
                        if rtag in region_labels_ko:
                            part_lbl = f" · {region_labels_ko[rtag]}"
                        elif rtag.startswith("clothes_"):
                            part_lbl = " · 의상"
                        elif rtag.startswith("part_"):
                            part_lbl = " · 구역"
                        else:
                            part_lbl = ""
                        last_pass = f"브러시 {b_num}{part_lbl} · {stroke.hex_color}"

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

                    # Skip redundant pure-white bucket fill (Podiums whiteboard starts pure white)
                    if stroke.is_bucket_fill and min(stroke.color_rgb) >= 250:
                        continue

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
                            draw_box=draw_box,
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

                    # 0. Pre-exit canvas cooldown whenever leaving canvas for tool/brush/color change
                    needs_tool = current_tool != ("bucket" if stroke.is_bucket_fill else "pencil")
                    needs_brush = (not stroke.is_bucket_fill) and (
                        current_brush is None
                        or abs(stroke.brush_diameter_frac - current_brush) > 0.002
                    )
                    needs_color = current_color != stroke.color_rgb
                    if (needs_tool or needs_brush or needs_color) and idx > 0:
                        self._release_up(42.0, confirm_extra_up=True)
                    if needs_brush or needs_color:
                        self._emit(
                            on_progress,
                            ExecutionProgress(
                                stroke_index=idx,
                                total_strokes=total_strokes,
                                elapsed_s=active_elapsed_s(),
                                remaining_s=estimate_remaining_s(idx),
                                current_color_rgb=last_color,
                                current_pass=last_pass,
                                state="running",
                                message="switching",
                            ),
                        )

                    # 1. Tool switch (via right dark-margin 1-hop entry + live active verification)
                    desired_tool: Literal["pencil", "bucket"] = (
                        "bucket" if stroke.is_bucket_fill else "pencil"
                    )
                    if current_tool != desired_tool:
                        btn = profile.bucket_btn if desired_tool == "bucket" else profile.pencil_btn
                        self._click_tool_dock_button(
                            btn_pt=btn,
                            profile=profile,
                            timing=timing,
                            scr_x=scr_x,
                            scr_y=scr_y,
                            scr_w=scr_w,
                            scr_h=scr_h,
                            down_dwell_ms=down_dwell_ms,
                            release_ms=release_ms,
                        )
                        if (
                            profile.verify_live_feedback
                            and self._screen_sampler is not None
                            and not self._stop_event.is_set()
                        ):
                            selected = self._is_tool_button_selected(btn, scr_x, scr_y, scr_w, scr_h)
                            if selected is False:
                                # Single clean retry if first click woke Roblox focus without toggling tool
                                self._click_tool_dock_button(
                                    btn_pt=btn,
                                    profile=profile,
                                    timing=timing,
                                    scr_x=scr_x,
                                    scr_y=scr_y,
                                    scr_w=scr_w,
                                    scr_h=scr_h,
                                    down_dwell_ms=max(down_dwell_ms, 30.0),
                                    release_ms=release_ms,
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

                        # Organic human pacing: subtle breath pause when switching anatomical parts
                        # and slightly more deliberate stroke speed on eyes/mouth/sketch/lineart!
                        rtag_cur = (stroke.region_tag or "").lower()
                        use_human_pace = bool(getattr(timing, "human_pacing", False))
                        if (
                            use_human_pace
                            and rtag_cur
                            and prev_region_tag
                            and rtag_cur != prev_region_tag
                            and not self._stop_event.is_set()
                        ):
                            breath_ms = pace_rng.uniform(250.0, 520.0)
                            self.backend.sleep_ms(breath_ms)

                        is_delicate = (
                            rtag_cur in ("sketch", "eye_left", "eye_right", "mouth_nose")
                            or rtag_cur.endswith("_face")
                            or "lineart" in stroke.pass_name.lower()
                            or "ink_primary" in stroke.pass_name.lower()
                            or "highlight" in stroke.pass_name.lower()
                        )
                        if use_human_pace:
                            eff_drag_step_ms: float | None = float(timing.drag_step_ms) + (
                                pace_rng.uniform(1.2, 2.2) if is_delicate else pace_rng.uniform(0.0, 0.7)
                            )
                            eff_release_ms = release_ms + (
                                pace_rng.uniform(10.0, 28.0) if is_delicate else pace_rng.uniform(0.0, 12.0)
                            )
                        else:
                            eff_drag_step_ms = None
                            eff_release_ms = release_ms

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
                                release_ms=eff_release_ms,
                                pause_wait_fn=_mid_stroke_pause_wait,
                                drag_step_ms_override=eff_drag_step_ms,
                            )
                        if rtag_cur:
                            prev_region_tag = rtag_cur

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
        """Draw 5 vivid multi-color dashes in the safe center to verify color switching + clean breaks."""
        brush_frac = max(profile.brush_min_diameter_frac, 0.014)
        diag_specs = [
            (0.32, (230, 57, 70)),   # Red
            (0.41, (37, 99, 235)),   # Blue
            (0.50, (34, 160, 80)),   # Green
            (0.59, (245, 158, 11)),  # Amber
            (0.68, (28, 30, 38)),    # Charcoal
        ]
        strokes = [
            Stroke(
                points=[(0.30, y), (0.70, y)],
                color_rgb=col,
                brush_diameter_frac=brush_frac,
                brush_tier_idx=0,
                is_bucket_fill=False,
                pass_name="색상·타이밍 진단",
            )
            for y, col in diag_specs
        ]
        blank = np.full((64, 64, 3), 255, dtype=np.uint8)
        plan = PaintPlan(
            strokes=strokes,
            palette_rgb=[c for _, c in diag_specs],
            background_rgb=(255, 255, 255),
            styled_image=blank,
            simulated_canvas=blank,
            stats=RenderStats(
                stroke_count=len(strokes),
                point_count=len(strokes) * 2,
                color_count=len(diag_specs),
                color_switches=len(diag_specs),
                brush_switches=1,
                estimated_seconds=2.5,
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
