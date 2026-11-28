"""Full-screen dual-mode guided whiteboard calibration overlay with 4x pixel magnifier loupe."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from roart.models import NormalizedPoint, NormalizedRect, WhiteboardProfile
from roart.profiles import default_podiums_profile
from roart.ui.icons import svg_icon
from roart.ui.theme import COLORS, make_mono_font, make_ui_font
from roart.ui.widgets.canvas_view import rgb_array_to_qimage

CalibrationMode = Literal["quick_area", "full"]


@dataclass(frozen=True)
class _CalibrationStep:
    key: str
    kind: Literal["rect", "point"]
    title: str
    hint: str
    min_w: float = 0.01
    min_h: float = 0.01


_QUICK_AREA_STEPS: list[_CalibrationStep] = [
    _CalibrationStep(
        "draw_rect",
        "rect",
        "그림 그릴 빈 공간 드래그",
        "실행취소·휴지통·슬라이더·도구바를 피해 흰색 빈 영역만 드래그하세요",
        min_w=0.02,
        min_h=0.02,
    ),
]

_FULL_STEPS: list[_CalibrationStep] = [
    _CalibrationStep(
        "draw_rect",
        "rect",
        "그림 그릴 빈 공간 드래그",
        "버튼들을 제외한 흰색 빈 공간만 드래그하세요",
        min_w=0.02,
        min_h=0.02,
    ),
    _CalibrationStep(
        "hsv_square",
        "rect",
        "HSV 색상 사각형 드래그",
        "오른쪽 아래 무지개 색상 사각형 좌상단에서 우하단으로 드래그",
        min_w=0.01,
        min_h=0.01,
    ),
    _CalibrationStep(
        "value_bar",
        "rect",
        "명도 바 드래그",
        "무지개 옆 세로 명도 바(흰~검) 좌상단에서 우하단으로 드래그",
        min_w=0.003,
        min_h=0.015,
    ),
    _CalibrationStep(
        "slider_top",
        "point",
        "브러시 최상단 (60) 클릭",
        "왼쪽 브러시 슬라이더 맨 위(60) 클릭",
    ),
    _CalibrationStep(
        "slider_bottom",
        "point",
        "브러시 최하단 (3) 클릭",
        "왼쪽 브러시 슬라이더 맨 아래(3) 클릭",
    ),
    _CalibrationStep(
        "pencil_btn",
        "point",
        "연필 아이콘 클릭",
        "오른쪽 도구바의 연필 아이콘 중앙 클릭",
    ),
]


class CalibratorOverlay(QWidget):
    """Frameless full-screen calibration overlay supporting quick_area (1-step) and full (6-step) modes."""

    calibration_completed = Signal(object)  # WhiteboardProfile
    calibration_cancelled = Signal()

    def __init__(
        self,
        base_profile: WhiteboardProfile | None = None,
        screenshot_rgb: np.ndarray | None = None,
        mode: CalibrationMode = "full",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._mode: CalibrationMode = mode
        self._steps: list[_CalibrationStep] = (
            list(_QUICK_AREA_STEPS) if mode == "quick_area" else list(_FULL_STEPS)
        )
        self._profile = deepcopy(base_profile) if base_profile is not None else default_podiums_profile()
        self._step_idx: int = 0
        self._captured_rects: dict[str, NormalizedRect] = {}
        self._captured_points: dict[str, NormalizedPoint] = {}

        self._cursor_pos: QPoint = QPoint(0, 0)
        self._has_cursor: bool = False
        self._drag_start: QPoint | None = None
        self._drag_end: QPoint | None = None

        self._screen_geo: QRect = QRect(0, 0, 1920, 1080)
        self._bg_pixmap: QPixmap | None = None
        self._bg_image: QImage | None = None

        self._init_screen_backdrop(screenshot_rgb)
        self._build_instruction_pill()
        self._sync_step_ui()

    @property
    def mode(self) -> CalibrationMode:
        return self._mode

    def _init_screen_backdrop(self, screenshot_rgb: np.ndarray | None) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self._screen_geo = screen.geometry()
        self.setGeometry(self._screen_geo)

        if screenshot_rgb is not None:
            qimg = rgb_array_to_qimage(screenshot_rgb)
            if qimg is not None:
                self._bg_image = qimg
                self._bg_pixmap = QPixmap.fromImage(qimg)
                return

        if screen is not None:
            try:
                pm = screen.grabWindow(0)
                if not pm.isNull():
                    self._bg_pixmap = pm
                    self._bg_image = pm.toImage()
            except Exception:
                self._bg_pixmap = None
                self._bg_image = None

    def _build_instruction_pill(self) -> None:
        self._pill = QFrame(self)
        self._pill.setObjectName("CalibratorPill")
        self._pill.setFixedHeight(44)
        self._pill.setStyleSheet(
            f"""
            QFrame#CalibratorPill {{
                background-color: rgba(22, 24, 28, 244);
                border: 1px solid {COLORS["border_hover"]};
                border-radius: 8px;
            }}
            """
        )
        row = QHBoxLayout(self._pill)
        row.setContentsMargins(12, 6, 8, 6)
        row.setSpacing(10)

        self._badge_lbl = QLabel("1/1", self._pill)
        self._badge_lbl.setFont(make_mono_font(11, QFont.Weight.DemiBold))
        self._badge_lbl.setStyleSheet(
            f"background-color: {COLORS['accent_muted']}; color: #93C5FD; "
            f"border: 1px solid {COLORS['accent']}; border-radius: 4px; padding: 2px 7px;"
        )
        row.addWidget(self._badge_lbl)

        self._title_lbl = QLabel("", self._pill)
        self._title_lbl.setFont(make_ui_font(13, QFont.Weight.DemiBold))
        self._title_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        row.addWidget(self._title_lbl)

        self._hint_lbl = QLabel("", self._pill)
        self._hint_lbl.setFont(make_ui_font(11))
        self._hint_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(self._hint_lbl)

        div = QFrame(self._pill)
        div.setObjectName("VDivider")
        div.setFixedSize(1, 20)
        row.addWidget(div)

        self._btn_skip = QPushButton("건너뛰기", self._pill)
        self._btn_skip.setProperty("variant", "subtle")
        self._btn_skip.setFixedHeight(28)
        self._btn_skip.setIcon(svg_icon("skip", "#C9CFD9", 13))
        self._btn_skip.setIconSize(QSize(13, 13))
        self._btn_skip.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_skip.clicked.connect(self.skip_step)
        self._btn_skip.setVisible(self._mode != "quick_area")
        row.addWidget(self._btn_skip)

        self._btn_cancel = QPushButton("취소 (ESC)", self._pill)
        self._btn_cancel.setProperty("variant", "danger")
        self._btn_cancel.setFixedHeight(28)
        self._btn_cancel.setIcon(svg_icon("x", "#F87171", 13))
        self._btn_cancel.setIconSize(QSize(13, 13))
        self._btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_cancel.clicked.connect(self.cancel)
        row.addWidget(self._btn_cancel)

        self._position_pill()

    def _position_pill(self) -> None:
        self._pill.adjustSize()
        pw = self._pill.width()
        x = max(12, (self.width() - pw) // 2)
        self._pill.move(x, 18)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._position_pill()

    def _current_step(self) -> _CalibrationStep:
        return self._steps[min(self._step_idx, len(self._steps) - 1)]

    def _sync_step_ui(self) -> None:
        step = self._current_step()
        if self._mode == "quick_area":
            self._badge_lbl.setText("영역 지정")
        else:
            self._badge_lbl.setText(f"{self._step_idx + 1}/{len(self._steps)}")
        self._title_lbl.setText(step.title)
        self._hint_lbl.setText(step.hint)
        self._position_pill()
        self.update()

    def _to_norm(self, pt: QPoint) -> tuple[float, float]:
        w = max(1, self.width())
        h = max(1, self.height())
        return (max(0.0, min(1.0, pt.x() / w)), max(0.0, min(1.0, pt.y() / h)))

    def skip_step(self) -> None:
        if self._mode == "quick_area":
            return
        self._drag_start = None
        self._drag_end = None
        self._advance()

    def cancel(self) -> None:
        self.calibration_cancelled.emit()
        self.close()

    def _advance(self) -> None:
        self._step_idx += 1
        if self._step_idx >= len(self._steps):
            self._finish()
            return
        self._sync_step_ui()

    def _finish(self) -> None:
        prof = deepcopy(self._profile)

        # CRITICAL DPI FIX: NEVER store Qt logical screen size (e.g. 2048 at 125% scaling).
        # Keeping monitor_* at 0 guarantees Win32 SendInput always maps against physical pixels.
        prof.monitor_left = 0
        prof.monitor_top = 0
        prof.monitor_width = 0
        prof.monitor_height = 0

        if "draw_rect" in self._captured_rects:
            prof.draw_rect = self._captured_rects["draw_rect"]

        if self._mode == "full":
            if "hsv_square" in self._captured_rects:
                hsv = self._captured_rects["hsv_square"]
                prof.hsv_square = hsv
                if "value_bar" not in self._captured_rects:
                    gap = max(0.004, hsv.width * 0.065)
                    bar_w = max(0.010, hsv.width * 0.14)
                    prof.value_bar = NormalizedRect(
                        min(0.99, hsv.x1 + gap),
                        hsv.y0,
                        min(0.998, hsv.x1 + gap + bar_w),
                        hsv.y1,
                    )
            if "value_bar" in self._captured_rects:
                prof.value_bar = self._captured_rects["value_bar"]
            if "slider_top" in self._captured_points:
                prof.slider_top = self._captured_points["slider_top"]
            if "slider_bottom" in self._captured_points:
                prof.slider_bottom = self._captured_points["slider_bottom"]
            if "pencil_btn" in self._captured_points:
                prof.pencil_btn = self._captured_points["pencil_btn"]

            # Derive Podiums live color preview swatch & hex_input cleanly below hsv_square
            hsv_ref = prof.hsv_square
            prof.color_preview_swatch = NormalizedPoint(
                max(0.0, min(0.995, hsv_ref.x0 + 0.16 * hsv_ref.width)),
                min(0.99, hsv_ref.y1 + 0.24 * hsv_ref.height),
            )
            prof.hex_input = NormalizedPoint(
                max(0.0, min(0.995, hsv_ref.x1 + 0.03 * hsv_ref.width)),
                min(0.99, hsv_ref.y1 + 0.24 * hsv_ref.height),
            )
            prof.color_mode = "hsv"

            if "(보정됨)" not in prof.name and "Custom" not in prof.name and "사용자" not in prof.name:
                prof.name = f"{prof.name} (보정됨)"

        self.calibration_completed.emit(prof)
        self.close()

    # Input Events
    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancel()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Tab) and self._mode != "quick_area":
            self.skip_step()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        self._cursor_pos = pos
        self._has_cursor = True
        if self._drag_start is not None:
            self._drag_end = pos
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.cancel()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        if self._pill.geometry().contains(pos):
            return
        step = self._current_step()
        if step.kind == "point":
            nx, ny = self._to_norm(pos)
            self._captured_points[step.key] = NormalizedPoint(nx, ny)
            self._advance()
        else:
            self._drag_start = pos
            self._drag_end = pos
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._drag_start is None:
            return
        end_pos = event.position().toPoint()
        step = self._current_step()
        x0, y0 = self._to_norm(self._drag_start)
        x1, y1 = self._to_norm(end_pos)
        rx0, rx1 = min(x0, x1), max(x0, x1)
        ry0, ry1 = min(y0, y1), max(y0, y1)
        self._drag_start = None
        self._drag_end = None
        if (rx1 - rx0) >= step.min_w and (ry1 - ry0) >= step.min_h:
            self._captured_rects[step.key] = NormalizedRect(rx0, ry0, rx1, ry1)
            self._advance()
        else:
            self.update()

    # Painting
    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        if self._bg_pixmap is not None and not self._bg_pixmap.isNull():
            p.drawPixmap(0, 0, w, h, self._bg_pixmap)
        else:
            p.fillRect(self.rect(), QColor(COLORS["bg_viewport"]))

        # Translucent dark scrim so crosshairs and selections stand out sharply
        p.fillRect(self.rect(), QColor(10, 12, 16, 112))

        # Draw already captured rects and points
        mono = make_mono_font(10, QFont.Weight.DemiBold)
        p.setFont(mono)
        for key, nr in self._captured_rects.items():
            rr = QRectF(nr.x0 * w, nr.y0 * h, nr.width * w, nr.height * h)
            if self._bg_pixmap is not None and not self._bg_pixmap.isNull():
                p.save()
                p.setClipRect(rr)
                p.drawPixmap(0, 0, w, h, self._bg_pixmap)
                p.restore()
            p.setPen(QPen(QColor("#22C55E"), 1.5))
            p.setBrush(QColor(34, 197, 94, 24))
            p.drawRect(rr)
            p.setPen(QColor("#86EFAC"))
            p.drawText(QPointF(rr.left() + 6, rr.top() + 14), key)

        for idx, step in enumerate(self._steps):
            pt = self._captured_points.get(step.key)
            if pt is not None:
                px, py = pt.x * w, pt.y * h
                p.setPen(QPen(QColor("#22C55E"), 1.5))
                p.setBrush(QColor(15, 16, 18, 200))
                p.drawEllipse(QPointF(px, py), 6.0, 6.0)
                p.setPen(QColor("#ECEEF2"))
                p.drawText(QPointF(px + 10, py + 4), f"{idx + 1}")

        # Active drag rectangle
        if self._drag_start is not None and self._drag_end is not None:
            dr = QRectF(self._drag_start, self._drag_end).normalized()
            if self._bg_pixmap is not None and not self._bg_pixmap.isNull() and dr.width() > 2 and dr.height() > 2:
                p.save()
                p.setClipRect(dr)
                p.drawPixmap(0, 0, w, h, self._bg_pixmap)
                p.restore()
            p.setPen(QPen(QColor(COLORS["accent"]), 1.5))
            p.setBrush(QColor(59, 130, 246, 30))
            p.drawRect(dr)
            dim = f"{int(dr.width())} x {int(dr.height())} px"
            p.setPen(QColor("#ECEEF2"))
            p.drawText(QPointF(dr.left() + 6, max(16.0, dr.top() - 6)), dim)

        # Crisp full-screen crosshair guides + 4x pixel magnifier loupe
        if self._has_cursor:
            cx, cy = self._cursor_pos.x(), self._cursor_pos.y()
            p.setPen(QPen(QColor(236, 238, 242, 130), 1.0))
            p.drawLine(0, cy, w, cy)
            p.drawLine(cx, 0, cx, h)
            self._paint_loupe(p, cx, cy)

        p.end()

    def _paint_loupe(self, p: QPainter, cx: int, cy: int) -> None:
        loupe_size = 136
        footer_h = 24
        total_h = loupe_size + footer_h
        offset = 22

        lx = cx + offset
        ly = cy + offset
        if lx + loupe_size > self.width() - 12:
            lx = cx - offset - loupe_size
        if ly + total_h > self.height() - 12:
            ly = cy - offset - total_h
        lx = max(12, lx)
        ly = max(72, ly)

        box = QRectF(lx, ly, loupe_size, total_h)
        img_box = QRectF(lx, ly, loupe_size, loupe_size)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#111317"))
        p.drawRect(box)

        hex_str = "#000000"
        if self._bg_image is not None and not self._bg_image.isNull():
            iw, ih = self._bg_image.width(), self._bg_image.height()
            sx = int(round(cx * iw / max(1, self.width())))
            sy = int(round(cy * ih / max(1, self.height())))
            sample_span = loupe_size // 4
            half = sample_span // 2
            src = QRect(
                max(0, min(iw - sample_span, sx - half)),
                max(0, min(ih - sample_span, sy - half)),
                min(sample_span, iw),
                min(sample_span, ih),
            )
            p.save()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            p.drawImage(img_box, self._bg_image, QRectF(src))
            p.restore()
            if 0 <= sx < iw and 0 <= sy < ih:
                col = self._bg_image.pixelColor(sx, sy)
                hex_str = f"#{col.red():02X}{col.green():02X}{col.blue():02X}"

        # Center 4x4 pixel reticle
        mid_x = lx + loupe_size * 0.5
        mid_y = ly + loupe_size * 0.5
        p.setPen(QPen(QColor(236, 238, 242, 160), 1.0))
        p.drawLine(QPointF(lx, mid_y), QPointF(mid_x - 3, mid_y))
        p.drawLine(QPointF(mid_x + 3, mid_y), QPointF(lx + loupe_size, mid_y))
        p.drawLine(QPointF(mid_x, ly), QPointF(mid_x, mid_y - 3))
        p.drawLine(QPointF(mid_x, mid_y + 3), QPointF(mid_x, ly + loupe_size))
        p.setPen(QPen(QColor(COLORS["accent"]), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(mid_x - 2.5, mid_y - 2.5, 5.0, 5.0))

        # Footer readout strip
        footer = QRectF(lx, ly + loupe_size, loupe_size, footer_h)
        p.fillRect(footer, QColor("#16181C"))
        nx, ny = self._to_norm(QPoint(cx, cy))
        p.setFont(make_mono_font(9))
        p.setPen(QColor("#D4D8E1"))
        p.drawText(
            footer.adjusted(6, 0, -6, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"{nx:.3f},{ny:.3f} {hex_str}",
        )

        # Crisp outer border
        p.setPen(QPen(QColor("#D4D8E1"), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
