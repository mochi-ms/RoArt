"""Realistic 60 FPS Roblox Podiums Whiteboard Simulator for automated verification.

Models the exact quirks that break naive Roblox auto-drawers:
1. Frame-boundary input polling (default 60 FPS = 16.67ms per frame).
   If LeftUp and a subsequent Move+LeftDown land in the SAME render frame,
   the simulator reproduces the real Roblox "stray connecting bridge line" bug!
2. Overlay UI buttons sitting INSIDE the 1:1 square canvas
   (Undo/Redo, Red Trash Clear, Close X, Brush Slider, Tool Dock).
   If a drawing stroke touches Trash, the entire canvas is wiped and a violation
   is logged; touching any overlay button increments `button_violations`.
3. Exact Podiums brush range (3..60) mapped linearly along the left vertical slider.
4. Both Hex input box and reversed-Hue HSV color picker support.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from roart.models import WhiteboardProfile


@dataclass
class SimulationReport:
    canvas_rgb: np.ndarray
    stray_bridge_count: int = 0
    button_violations: list[str] = field(default_factory=list)
    trash_wipes: int = 0
    strokes_rendered: int = 0
    color_changes: int = 0
    brush_changes: int = 0
    bucket_fills: int = 0
    final_mouse_down: bool = False


class MockRobloxPodiumsWhiteboard:
    """Replays RecordingMockBackend events under 60 FPS Roblox frame semantics."""

    def __init__(
        self,
        profile: WhiteboardProfile,
        screen_w: int = 1920,
        screen_h: int = 1080,
        canvas_res: int = 384,
        fps: float = 60.0,
    ) -> None:
        self.profile = profile
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.canvas_res = canvas_res
        self.frame_ms = 1000.0 / max(15.0, fps)

        self.cx0, self.cy0, self.cx1, self.cy1 = profile.canvas_rect.to_pixel_rect(
            screen_w, screen_h
        )
        self.cw = max(1, self.cx1 - self.cx0)
        self.ch = max(1, self.cy1 - self.cy0)

    def _screen_to_canvas_norm(self, sx: int, sy: int) -> tuple[float, float]:
        return ((sx - self.cx0) / self.cw, (sy - self.cy0) / self.ch)

    def _hit_button_name(self, sx: int, sy: int) -> str | None:
        nx, ny = self._screen_to_canvas_norm(sx, sy)
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return None
        # Tight physical button boxes matching measured Podiums UI
        buttons = [
            ("Undo / Redo", 0.003, 0.003, 0.207, 0.107),
            ("Trash / Close", 0.793, 0.003, 0.993, 0.107),
            ("Brush Slider", 0.010, 0.297, 0.072, 0.703),
            ("Tool Dock", 0.885, 0.356, 0.975, 0.646),
        ]
        for name, x0, y0, x1, y1 in buttons:
            if x0 <= nx <= x1 and y0 <= ny <= y1:
                return name
        return None

    def _near_point(self, sx: int, sy: int, norm_pt: Any, tol_px: int = 28) -> bool:
        px, py = norm_pt.to_pixels(self.screen_w, self.screen_h)
        return math.hypot(sx - px, sy - py) <= tol_px

    @staticmethod
    def _parse_hex(text: str) -> tuple[int, int, int] | None:
        cleaned = text.strip().lstrip("#")
        if len(cleaned) != 6:
            return None
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            return None

    def replay(self, events: list[tuple[float, str, tuple[Any, ...]]]) -> SimulationReport:
        canvas = np.full((self.canvas_res, self.canvas_res, 3), 255, dtype=np.uint8)
        report = SimulationReport(canvas_rgb=canvas)

        tool = "pencil"
        color_rgb = (0, 0, 0)
        brush_frac = self.profile.brush_min_diameter_frac
        hex_focused = False
        slider_dragging = False
        value_dragging = False
        hsv_dragging = False

        cur_x, cur_y = 0, 0
        is_down = False
        drawing_active = False
        last_draw_pt: tuple[int, int] | None = None
        last_up_frame: int = -999
        last_up_draw_pt: tuple[int, int] | None = None

        sx_top, sy_top = self.profile.slider_top.to_pixels(self.screen_w, self.screen_h)
        sx_bot, sy_bot = self.profile.slider_bottom.to_pixels(self.screen_w, self.screen_h)
        hsv_x0, hsv_y0, hsv_x1, hsv_y1 = self.profile.hsv_square.to_pixel_rect(
            self.screen_w, self.screen_h
        )
        vb_x0, vb_y0, vb_x1, vb_y1 = self.profile.value_bar.to_pixel_rect(
            self.screen_w, self.screen_h
        )
        hsv_h, hsv_s, hsv_v = 0.0, 0.0, 0.0

        def to_canvas_px(sx: int, sy: int) -> tuple[int, int]:
            nx, ny = self._screen_to_canvas_norm(sx, sy)
            return (
                int(round(max(0.0, min(1.0, nx)) * (self.canvas_res - 1))),
                int(round(max(0.0, min(1.0, ny)) * (self.canvas_res - 1))),
            )

        def brush_px() -> int:
            return max(1, int(round(brush_frac * self.canvas_res)))

        for ts_ms, etype, args in events:
            frame_idx = int(ts_ms // self.frame_ms)

            if etype == "move_to":
                cur_x, cur_y = int(args[0]), int(args[1])
                if is_down and slider_dragging:
                    span = max(1.0, float(sy_bot - sy_top))
                    t = max(0.0, min(1.0, (sy_bot - cur_y) / span))
                    brush_frac = (
                        self.profile.brush_min_diameter_frac
                        + t
                        * (
                            self.profile.brush_max_diameter_frac
                            - self.profile.brush_min_diameter_frac
                        )
                    )
                elif is_down and value_dragging:
                    import colorsys

                    hsv_v = max(0.0, min(1.0, 1.0 - (cur_y - vb_y0) / max(1, vb_y1 - vb_y0)))
                    r, g, b = colorsys.hsv_to_rgb(hsv_h % 1.0, max(0.0, min(1.0, hsv_s)), hsv_v)
                    color_rgb = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
                elif is_down and hsv_dragging:
                    import colorsys

                    u = max(0.0, min(1.0, (cur_x - hsv_x0) / max(1, hsv_x1 - hsv_x0)))
                    v = max(0.0, min(1.0, (cur_y - hsv_y0) / max(1, hsv_y1 - hsv_y0)))
                    hsv_h = (1.0 - u) if self.profile.hsv_hue_reversed else u
                    hsv_s = 1.0 - v
                    r, g, b = colorsys.hsv_to_rgb(hsv_h % 1.0, max(0.0, min(1.0, hsv_s)), max(0.0, min(1.0, hsv_v)))
                    color_rgb = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
                elif is_down and drawing_active:
                    hit = self._hit_button_name(cur_x, cur_y)
                    if hit is not None:
                        report.button_violations.append(f"drag@{hit}({cur_x},{cur_y})")
                        if hit == "Trash / Close":
                            canvas[:] = 255
                            report.trash_wipes += 1
                    pt = to_canvas_px(cur_x, cur_y)
                    b_px = brush_px()
                    cv_t = 1 if b_px <= 2 else max(2, (b_px - 1) & ~1)
                    if last_draw_pt is not None:
                        cv2.line(canvas, last_draw_pt, pt, color_rgb, cv_t, cv2.LINE_8)
                    else:
                        cv2.line(canvas, pt, pt, color_rgb, cv_t, cv2.LINE_8)
                    last_draw_pt = pt

            elif etype == "left_down":
                is_down = True
                hex_focused = False
                slider_dragging = False
                value_dragging = False
                hsv_dragging = False
                drawing_active = False

                # Check external UI controls first
                if self._near_point(cur_x, cur_y, self.profile.hex_input, tol_px=34):
                    hex_focused = True
                elif hsv_x0 <= cur_x <= hsv_x1 and hsv_y0 <= cur_y <= hsv_y1:
                    hsv_dragging = True
                    u = (cur_x - hsv_x0) / max(1, hsv_x1 - hsv_x0)
                    v = (cur_y - hsv_y0) / max(1, hsv_y1 - hsv_y0)
                    hsv_h = (1.0 - u) if self.profile.hsv_hue_reversed else u
                    hsv_s = 1.0 - v
                    import colorsys

                    r, g, b = colorsys.hsv_to_rgb(hsv_h % 1.0, max(0.0, min(1.0, hsv_s)), hsv_v)
                    color_rgb = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
                    report.color_changes += 1
                elif vb_x0 - 8 <= cur_x <= vb_x1 + 8 and vb_y0 - 6 <= cur_y <= vb_y1 + 6:
                    value_dragging = True
                    hsv_v = max(0.0, min(1.0, 1.0 - (cur_y - vb_y0) / max(1, vb_y1 - vb_y0)))
                    import colorsys

                    r, g, b = colorsys.hsv_to_rgb(hsv_h % 1.0, max(0.0, min(1.0, hsv_s)), max(0.0, min(1.0, hsv_v)))
                    color_rgb = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
                elif self._near_point(cur_x, cur_y, self.profile.pencil_btn, tol_px=26):
                    tool = "pencil"
                elif self._near_point(cur_x, cur_y, self.profile.bucket_btn, tol_px=26):
                    tool = "bucket"
                elif self._near_point(cur_x, cur_y, self.profile.eraser_btn, tol_px=26):
                    tool = "eraser"
                elif abs(cur_x - sx_top) <= 22 and (sy_top - 22) <= cur_y <= (sy_bot + 22):
                    slider_dragging = True
                    report.brush_changes += 1
                    span = max(1.0, float(sy_bot - sy_top))
                    t = max(0.0, min(1.0, (sy_bot - cur_y) / span))
                    brush_frac = (
                        self.profile.brush_min_diameter_frac
                        + t
                        * (
                            self.profile.brush_max_diameter_frac
                            - self.profile.brush_min_diameter_frac
                        )
                    )
                else:
                    nx, ny = self._screen_to_canvas_norm(cur_x, cur_y)
                    if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                        hit = self._hit_button_name(cur_x, cur_y)
                        if hit is not None:
                            report.button_violations.append(f"down@{hit}({cur_x},{cur_y})")
                            if hit == "Trash / Close":
                                canvas[:] = 255
                                report.trash_wipes += 1
                        elif tool == "bucket":
                            canvas[:] = color_rgb
                            report.bucket_fills += 1
                        elif tool == "pencil":
                            drawing_active = True
                            pt = to_canvas_px(cur_x, cur_y)
                            # Reproduce Roblox same-frame stray-line bug!
                            if frame_idx == last_up_frame and last_up_draw_pt is not None:
                                dist = math.hypot(
                                    pt[0] - last_up_draw_pt[0], pt[1] - last_up_draw_pt[1]
                                )
                                if dist > 3.0:
                                    report.stray_bridge_count += 1
                                    b_px = brush_px()
                                    cv_t = 1 if b_px <= 2 else max(2, (b_px - 1) & ~1)
                                    cv2.line(
                                        canvas,
                                        last_up_draw_pt,
                                        pt,
                                        color_rgb,
                                        cv_t,
                                        cv2.LINE_8,
                                    )
                            b_px = brush_px()
                            cv_t = 1 if b_px <= 2 else max(2, (b_px - 1) & ~1)
                            cv2.line(canvas, pt, pt, color_rgb, cv_t, cv2.LINE_8)
                            last_draw_pt = pt
                            report.strokes_rendered += 1

            elif etype == "left_up":
                if drawing_active:
                    last_up_frame = frame_idx
                    last_up_draw_pt = last_draw_pt
                is_down = False
                drawing_active = False
                slider_dragging = False
                value_dragging = False
                hsv_dragging = False
                last_draw_pt = None

            elif etype == "paste_text_and_enter":
                text = str(args[0]) if args else ""
                if hex_focused:
                    parsed = self._parse_hex(text)
                    if parsed is not None:
                        color_rgb = parsed
                        report.color_changes += 1

        report.final_mouse_down = is_down
        return report
