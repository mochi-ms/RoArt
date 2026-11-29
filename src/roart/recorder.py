"""Lightweight background screen-region video recorder for automatic Roblox drawing capture."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Callable

import cv2
import numpy as np

from roart.automation.win32_input import capture_screen_rgb
from roart.models import WhiteboardProfile


def _safe_video_stem(name: str, fallback: str = "roart_recording") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:48] if cleaned else fallback


def compute_recording_bbox(
    profile: WhiteboardProfile,
    scr_rect: tuple[int, int, int, int],
    margin_px: int = 22,
) -> tuple[int, int, int, int]:
    """Compute screen bbox covering the whiteboard + brush slider + tool dock + color picker.

    Captures the full canvas alongside the live brush size indicator, HSV picker, Value knob,
    color preview swatch, and Hex field so recorded videos are directly usable for visual QA.
    """
    scr_x, scr_y, scr_w, scr_h = scr_rect
    rects = [
        profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y),
        profile.hsv_square.to_pixel_rect(scr_w, scr_h, scr_x, scr_y),
        profile.value_bar.to_pixel_rect(scr_w, scr_h, scr_x, scr_y),
    ]
    pts = [
        profile.slider_top.to_pixels(scr_w, scr_h, scr_x, scr_y),
        profile.slider_bottom.to_pixels(scr_w, scr_h, scr_x, scr_y),
        profile.pencil_btn.to_pixels(scr_w, scr_h, scr_x, scr_y),
        profile.bucket_btn.to_pixels(scr_w, scr_h, scr_x, scr_y),
        profile.hex_input.to_pixels(scr_w, scr_h, scr_x, scr_y),
        profile.color_preview_swatch.to_pixels(scr_w, scr_h, scr_x, scr_y),
    ]

    x0 = min([r[0] for r in rects] + [p[0] - 24 for p in pts]) - margin_px
    y0 = min([r[1] for r in rects] + [p[1] - 20 for p in pts]) - margin_px
    x1 = max([r[2] for r in rects] + [p[0] + 54 for p in pts]) + margin_px
    y1 = max([r[3] for r in rects] + [p[1] + 24 for p in pts]) + margin_px

    sx1 = scr_x + max(16, scr_w)
    sy1 = scr_y + max(16, scr_h)
    bx0 = max(scr_x, min(sx1 - 16, int(round(x0))))
    by0 = max(scr_y, min(sy1 - 16, int(round(y0))))
    bx1 = max(bx0 + 16, min(sx1, int(round(x1))))
    by1 = max(by0 + 16, min(sy1, int(round(y1))))
    return (bx0, by0, bx1, by1)


@dataclass
class RecordingResult:
    """Summary metadata produced when a recording session finishes cleanly."""

    file_path: Path
    frame_count: int
    duration_s: float
    width: int
    height: int
    file_size_bytes: int


class WhiteboardVideoRecorder:
    """Low-overhead threaded screen-region MP4/AVI recorder with non-intrusive telemetry footer."""

    FOOTER_HEIGHT = 24

    def __init__(
        self,
        frame_capturer: Callable[[tuple[int, int, int, int]], np.ndarray] | None = None,
    ) -> None:
        self._capturer: Callable[[tuple[int, int, int, int]], np.ndarray] = (
            frame_capturer if frame_capturer is not None else capture_screen_rgb
        )
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status_tuple: tuple[int, int, str, str, str] = (0, 0, "", "", "idle")
        self._result: RecordingResult | None = None
        self._output_path: Path | None = None
        self._extra_export_dir: Path | None = None
        self._bbox: tuple[int, int, int, int] = (0, 0, 320, 240)
        self._fps: float = 10.0
        self._max_width: int = 1024
        self._start_wall: float = 0.0
        self._error: str = ""

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> str:
        return self._error

    def update_status(
        self,
        stroke_index: int,
        total_strokes: int,
        brush_text: str = "",
        hex_color: str = "",
        state: str = "running",
    ) -> None:
        """Thread-safely update live ASCII telemetry stamped into the 24px footer strip."""
        with self._status_lock:
            self._status_tuple = (
                int(stroke_index),
                int(total_strokes),
                str(brush_text),
                str(hex_color),
                str(state),
            )

    def start(
        self,
        bbox: tuple[int, int, int, int],
        output_dir: str | Path,
        title_stem: str = "roart",
        fps: float = 10.0,
        max_width: int = 1024,
        extra_export_dir: str | Path | None = None,
    ) -> Path:
        """Start recording `bbox` in a daemon thread and return the planned output video path."""
        if self.is_recording:
            self.stop()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = _safe_video_stem(title_stem, fallback="drawing")
        self._output_path = out_dir / f"{stamp}_{safe}.mp4"
        self._extra_export_dir = Path(extra_export_dir) if extra_export_dir else None
        self._bbox = tuple(int(v) for v in bbox)  # type: ignore[assignment]
        self._fps = max(2.0, min(30.0, float(fps)))
        self._max_width = max(320, int(max_width))
        self._result = None
        self._error = ""
        self._stop_event.clear()
        self._start_wall = time.perf_counter()

        self._thread = threading.Thread(
            target=self._record_loop,
            name="RoArt-VideoRecorder",
            daemon=True,
        )
        self._thread.start()
        return self._output_path

    def stop(self, timeout_s: float = 4.0) -> RecordingResult | None:
        """Signal the recorder thread to flush & close the video file cleanly."""
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=max(0.5, float(timeout_s)))
        self._thread = None
        return self._result

    def _compute_output_dims(self, src_w: int, src_h: int) -> tuple[int, int, int]:
        """Compute even (out_w, body_h, total_h) scaled to <= max_width with footer strip."""
        if src_w > self._max_width:
            scale = self._max_width / float(src_w)
            out_w = int(round(src_w * scale))
            body_h = int(round(src_h * scale))
        else:
            out_w = int(src_w)
            body_h = int(src_h)
        # Video codecs (mp4v / H.264) require even dimensions
        out_w = max(64, out_w & ~1)
        body_h = max(64, body_h & ~1)
        total_h = (body_h + self.FOOTER_HEIGHT) & ~1
        return out_w, body_h, total_h

    def _open_writer(self, path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter | None, Path]:
        candidates = [
            (path.with_suffix(".mp4"), "mp4v"),
            (path.with_suffix(".avi"), "MJPG"),
        ]
        for cand_path, codec in candidates:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            vw = cv2.VideoWriter(str(cand_path), fourcc, fps, size)
            if vw.isOpened():
                return vw, cand_path
            try:
                vw.release()
            except Exception:
                pass
        return None, path

    def _compose_frame_bgr(
        self,
        rgb: np.ndarray,
        out_w: int,
        body_h: int,
        total_h: int,
        elapsed_s: float,
    ) -> np.ndarray:
        if rgb.shape[1] != out_w or rgb.shape[0] != body_h:
            resized = cv2.resize(rgb, (out_w, body_h), interpolation=cv2.INTER_AREA)
        else:
            resized = rgb
        body_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)

        frame = np.empty((total_h, out_w, 3), dtype=np.uint8)
        frame[:body_h, :, :] = body_bgr
        # Flat obsidian studio telemetry footer below Roblox frame (never covers canvas!)
        frame[body_h:, :, :] = (22, 20, 18)  # BGR for #121416
        frame[body_h : body_h + 1, :, :] = (54, 46, 42)

        with self._status_lock:
            s_idx, s_tot, brush_txt, hex_txt, state = self._status_tuple

        m, sec = divmod(max(0.0, elapsed_s), 60.0)
        pct = int(round((100.0 * s_idx / s_tot))) if s_tot > 0 else 0
        parts = [
            f"REC {int(m):02d}:{sec:04.1f}",
            f"Stroke {s_idx}/{s_tot} ({pct}%)",
        ]
        if brush_txt:
            parts.append(brush_txt)
        if hex_txt:
            parts.append(f"Target {hex_txt}")
        if state:
            parts.append(state)
        text = "  |  ".join(parts)

        # Crisp red REC dot + monospace ASCII overlay
        cy = body_h + (total_h - body_h) // 2
        cv2.circle(frame, (12, cy), 4, (68, 68, 239), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            text,
            (24, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 214, 210),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _record_loop(self) -> None:
        writer: cv2.VideoWriter | None = None
        actual_path = self._output_path
        if actual_path is None:
            return

        frame_interval = 1.0 / self._fps
        frame_count = 0
        out_w = 0
        body_h = 0
        total_h = 0

        try:
            next_tick = time.perf_counter()
            while not self._stop_event.is_set():
                now = time.perf_counter()
                try:
                    rgb = self._capturer(self._bbox)
                except Exception as exc:
                    self._error = str(exc)
                    self._stop_event.wait(min(0.15, frame_interval))
                    continue

                if rgb is None or rgb.ndim < 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
                    self._stop_event.wait(min(0.10, frame_interval))
                    continue

                if writer is None:
                    out_w, body_h, total_h = self._compute_output_dims(int(rgb.shape[1]), int(rgb.shape[0]))
                    writer, actual_path = self._open_writer(actual_path, self._fps, (out_w, total_h))
                    if writer is None:
                        self._error = "OpenCV VideoWriter failed to initialize"
                        return
                    self._output_path = actual_path

                elapsed_s = max(0.0, now - self._start_wall)
                frame_bgr = self._compose_frame_bgr(rgb[:, :, :3], out_w, body_h, total_h, elapsed_s)
                writer.write(frame_bgr)
                frame_count += 1

                next_tick += frame_interval
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0.002:
                    self._stop_event.wait(sleep_s)
                else:
                    next_tick = time.perf_counter()

            # Write 2 crisp closing frames of the final state when stopping cleanly
            if writer is not None and frame_count > 0:
                try:
                    rgb_end = self._capturer(self._bbox)
                    if rgb_end is not None and rgb_end.ndim >= 3 and rgb_end.shape[0] >= 8:
                        el = max(0.0, time.perf_counter() - self._start_wall)
                        f_end = self._compose_frame_bgr(rgb_end[:, :, :3], out_w, body_h, total_h, el)
                        for _ in range(3):
                            writer.write(f_end)
                            frame_count += 1
                except Exception:
                    pass
        except Exception as exc:
            self._error = str(exc)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

        if actual_path is not None and actual_path.exists() and frame_count > 0:
            sz = actual_path.stat().st_size
            dur = max(0.0, time.perf_counter() - self._start_wall)
            if self._extra_export_dir is not None:
                try:
                    self._extra_export_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(actual_path, self._extra_export_dir / actual_path.name)
                except Exception:
                    pass
            self._result = RecordingResult(
                file_path=actual_path,
                frame_count=frame_count,
                duration_s=dur,
                width=out_w,
                height=total_h,
                file_size_bytes=sz,
            )
        elif actual_path is not None and actual_path.exists() and frame_count == 0:
            try:
                actual_path.unlink()
            except Exception:
                pass


def extract_video_thumbnail_rgb(video_path: str | Path, max_dim: int = 96) -> np.ndarray | None:
    """Extract a clean representative thumbnail (near end of video) as an RGB uint8 numpy array."""
    p = Path(video_path)
    if not p.is_file():
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 3:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            rgb = cv2.resize(rgb, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    finally:
        cap.release()
