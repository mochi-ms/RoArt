"""Interactive studio comparison viewport with Before/After wipe, playback scrubber, and safe-zone overlay."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from roart.models import PaintPlan, SafeZone, Stroke
from roart.ui.icons import svg_icon, svg_pixmap
from roart.ui.theme import COLORS, make_mono_font, make_ui_font

ViewMode = Literal["compare", "simulated", "original"]
_SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def rgb_array_to_qimage(arr: np.ndarray | None) -> QImage | None:
    """Safely convert an (H, W, 3) uint8 RGB numpy array to an owned QImage."""
    if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
        return None
    rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return qimg.copy()


def _fallback_simulate_strokes(
    strokes: list[Stroke],
    canvas_res: int,
    background_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Lightweight QPainter fallback simulator when roart.engine is unavailable."""
    res = max(32, int(canvas_res))
    img = QImage(res, res, QImage.Format.Format_RGB888)
    img.fill(QColor(*background_rgb))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for st in strokes:
        col = QColor(*st.color_rgb)
        if st.is_bucket_fill:
            painter.fillRect(0, 0, res, res, col)
            continue
        if not st.points:
            continue
        diam = max(1.0, st.brush_diameter_frac * res)
        pen = QPen(col, diam, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        if len(st.points) == 1:
            x, y = st.points[0]
            painter.drawPoint(QPointF(x * res, y * res))
        else:
            path = QPainterPath()
            x0, y0 = st.points[0]
            path.moveTo(x0 * res, y0 * res)
            for x, y in st.points[1:]:
                path.lineTo(x * res, y * res)
            painter.drawPath(path)
    painter.end()

    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((res, img.bytesPerLine()))
    return arr[:, : res * 3].reshape((res, res, 3)).copy()


def _simulate_prefix(plan: PaintPlan, count: int) -> np.ndarray:
    """Simulate the first `count` strokes using roart.engine.simulate_strokes if available."""
    try:
        from roart.engine import simulate_strokes  # type: ignore

        return simulate_strokes(
            plan.strokes,
            canvas_res=plan.canvas_res,
            bg_rgb=plan.background_rgb,
            max_strokes=count,
        )
    except Exception:
        return _fallback_simulate_strokes(plan.strokes[:count], plan.canvas_res, plan.background_rgb)


def _format_pass_label(stroke: Stroke | None, is_complete: bool) -> str:
    if is_complete:
        return "전체 완성"
    if stroke is None:
        return "초기 캔버스"
    if stroke.is_bucket_fill:
        return "배경 채우기"
    raw = (stroke.pass_name or "").lower()
    if "line" in raw or "contour" in raw or "edge" in raw or "sketch" in raw:
        return "윤곽선 패스"
    if "coarse" in raw or "base" in raw or "large" in raw or stroke.brush_tier_idx == 0:
        return "거친 붓"
    if "mid" in raw or "medium" in raw or stroke.brush_tier_idx == 1:
        return "중간 붓"
    if "fine" in raw or "detail" in raw or stroke.brush_tier_idx >= 2:
        return "정밀 디테일"
    return stroke.pass_name or "드로잉"


class _ScrubTrack(QWidget):
    """Compact flat horizontal playback scrubber track."""

    ratio_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ratio: float = 1.0
        self._dragging: bool = False
        self._hovered: bool = False
        self.setFixedHeight(16)
        self.setMinimumWidth(140)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_ratio(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, ratio))
        if abs(clamped - self._ratio) > 1e-6:
            self._ratio = clamped
            self.update()

    def _x_to_ratio(self, x: float) -> float:
        m = 5.0
        return max(0.0, min(1.0, (x - m) / max(1.0, self.width() - m * 2.0)))

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._ratio = self._x_to_ratio(event.position().x())
            self.update()
            self.ratio_changed.emit(self._ratio)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._ratio = self._x_to_ratio(event.position().x())
            self.update()
            self.ratio_changed.emit(self._ratio)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._ratio = self._x_to_ratio(event.position().x())
            self.update()
            self.ratio_changed.emit(self._ratio)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        m = 5.0
        w = max(2.0, self.width() - m * 2.0)
        cy = self.height() * 0.5
        tx = m + self._ratio * w

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#262A35"))
        p.drawRoundedRect(QRectF(m, cy - 1.5, w, 3.0), 1.5, 1.5)

        if tx > m + 0.5:
            p.setBrush(QColor(COLORS["accent"]))
            p.drawRoundedRect(QRectF(m, cy - 1.5, tx - m, 3.0), 1.5, 1.5)

        r = 5.0 if (self._hovered or self._dragging) else 4.2
        p.setPen(QPen(QColor("#0F1012"), 1.3))
        p.setBrush(QColor("#ECEEF2"))
        p.drawEllipse(QRectF(tx - r, cy - r, r * 2.0, r * 2.0))
        p.end()


class CanvasView(QWidget):
    """Dominant studio comparison viewport with interactive split wipe, scrubber, zoom/pan, and safe zones."""

    image_dropped = Signal(str)
    open_requested = Signal()
    sample_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(460, 400)

        self._plan: PaintPlan | None = None
        self._original_img: QImage | None = None
        self._simulated_full_img: QImage | None = None
        self._simulated_display_img: QImage | None = None
        self._safe_zones: list[SafeZone] = []
        self._safe_inset_frame: bool = False
        self._custom_draw_area: bool = False

        self._mode: ViewMode = "compare"
        self._show_safe_zones: bool = True
        self._split_ratio: float = 0.50
        self._zoom: float = 1.0
        self._pan: QPointF = QPointF(0.0, 0.0)

        self._dragging_split: bool = False
        self._panning: bool = False
        self._pan_last: QPointF = QPointF(0.0, 0.0)
        self._drag_hover: bool = False

        # Playback state
        self._scrub_count: int = 0
        self._pending_scrub_count: int | None = None
        self._scrub_throttle = QTimer(self)
        self._scrub_throttle.setSingleShot(True)
        self._scrub_throttle.setInterval(30)
        self._scrub_throttle.timeout.connect(self._flush_scrub_render)

        self._playing: bool = False
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(45)
        self._play_timer.timeout.connect(self._advance_playback)

        # Subtle top-edge busy progress bar animation
        self._busy: bool = False
        self._busy_phase: float = 0.0
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(24)
        self._busy_timer.timeout.connect(self._tick_busy)

        self._build_empty_overlay()
        self._build_floating_scrubber()
        self._build_floating_toolbar()
        self._update_overlay_visibility()

    def _build_empty_overlay(self) -> None:
        self._empty_card = QFrame(self)
        self._empty_card.setObjectName("EmptyDropCard")
        self._empty_card.setFixedSize(368, 214)
        self._empty_card.setStyleSheet(
            f"""
            QFrame#EmptyDropCard {{
                background-color: #13151A;
                border: 1px dashed {COLORS["border_hover"]};
                border-radius: 8px;
            }}
            """
        )
        lay = QVBoxLayout(self._empty_card)
        lay.setContentsMargins(24, 24, 24, 22)
        lay.setSpacing(8)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        icon_lbl = QLabel(self._empty_card)
        icon_lbl.setPixmap(svg_pixmap("upload", "#7C8496", 28))
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(icon_lbl)
        lay.addSpacing(4)

        title = QLabel("이미지를 드래그하거나 열기 버튼을 클릭하세요", self._empty_card)
        title.setFont(make_ui_font(13, QFont.Weight.Medium))
        title.setStyleSheet(f"color: {COLORS['text_primary']};")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)

        fmt = QLabel("PNG · JPG · WEBP · BMP", self._empty_card)
        fmt.setFont(make_mono_font(10))
        fmt.setStyleSheet(f"color: {COLORS['text_muted']};")
        fmt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(fmt)
        lay.addSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn_open = QPushButton("이미지 열기", self._empty_card)
        btn_open.setProperty("variant", "subtle")
        btn_open.setIcon(svg_icon("upload", "#D4D8E1", 14))
        btn_open.setIconSize(QSize(14, 14))
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.clicked.connect(self.open_requested.emit)
        btn_row.addWidget(btn_open)

        btn_sample = QPushButton("샘플 이미지 불러오기", self._empty_card)
        btn_sample.setProperty("variant", "ghost")
        btn_sample.setIcon(svg_icon("image", "#9097A6", 14))
        btn_sample.setIconSize(QSize(14, 14))
        btn_sample.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_sample.clicked.connect(self.sample_requested.emit)
        btn_row.addWidget(btn_sample)

        lay.addLayout(btn_row)

    def _build_floating_scrubber(self) -> None:
        self._scrubber_bar = QFrame(self)
        self._scrubber_bar.setObjectName("FloatingScrubber")
        self._scrubber_bar.setFixedHeight(32)
        self._scrubber_bar.setFixedWidth(440)
        self._scrubber_bar.setStyleSheet(
            f"""
            QFrame#FloatingScrubber {{
                background-color: rgba(22, 24, 28, 238);
                border: 1px solid {COLORS["border_hover"]};
                border-radius: 6px;
            }}
            """
        )
        row = QHBoxLayout(self._scrubber_bar)
        row.setContentsMargins(6, 0, 10, 0)
        row.setSpacing(8)

        self._btn_play_scrub = QPushButton(self._scrubber_bar)
        self._btn_play_scrub.setProperty("variant", "icon")
        self._btn_play_scrub.setFixedSize(22, 22)
        self._btn_play_scrub.setIcon(svg_icon("play", "#D4D8E1", 12))
        self._btn_play_scrub.setIconSize(QSize(12, 12))
        self._btn_play_scrub.setToolTip("획 생성 과정 재생 / 정지")
        self._btn_play_scrub.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_play_scrub.clicked.connect(self._toggle_playback)
        row.addWidget(self._btn_play_scrub)

        self._scrub_pass_lbl = QLabel("전체 완성", self._scrubber_bar)
        self._scrub_pass_lbl.setFont(make_ui_font(11, QFont.Weight.Medium))
        self._scrub_pass_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._scrub_pass_lbl.setFixedWidth(66)
        row.addWidget(self._scrub_pass_lbl)

        self._scrub_track = _ScrubTrack(self._scrubber_bar)
        self._scrub_track.ratio_changed.connect(self._on_scrub_ratio)
        row.addWidget(self._scrub_track, 1)

        self._scrub_count_lbl = QLabel("0 / 0", self._scrubber_bar)
        self._scrub_count_lbl.setFont(make_mono_font(10))
        self._scrub_count_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._scrub_count_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._scrub_count_lbl.setMinimumWidth(82)
        row.addWidget(self._scrub_count_lbl)

        self._scrub_pct_lbl = QLabel("100%", self._scrubber_bar)
        self._scrub_pct_lbl.setFont(make_mono_font(10))
        self._scrub_pct_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        self._scrub_pct_lbl.setFixedWidth(34)
        self._scrub_pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._scrub_pct_lbl)

    def _build_floating_toolbar(self) -> None:
        self._toolbar = QFrame(self)
        self._toolbar.setObjectName("FloatingToolbar")
        self._toolbar.setFixedHeight(36)
        self._toolbar.setStyleSheet(
            f"""
            QFrame#FloatingToolbar {{
                background-color: rgba(22, 24, 28, 242);
                border: 1px solid {COLORS["border_hover"]};
                border-radius: 7px;
            }}
            """
        )
        row = QHBoxLayout(self._toolbar)
        row.setContentsMargins(6, 4, 6, 4)
        row.setSpacing(4)

        self._mode_buttons: dict[ViewMode, QPushButton] = {}
        mode_specs: list[tuple[ViewMode, str, str]] = [
            ("compare", "비교", "split"),
            ("simulated", "시뮬레이션", "eye"),
            ("original", "원본", "image"),
        ]
        for key, label, icon_name in mode_specs:
            btn = QPushButton(label, self._toolbar)
            btn.setCheckable(True)
            btn.setProperty("variant", "ghost")
            btn.setFixedHeight(26)
            btn.setIcon(svg_icon(icon_name, "#C9CFD9", 13))
            btn.setIconSize(QSize(13, 13))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, m=key: self.set_view_mode(m))
            row.addWidget(btn)
            self._mode_buttons[key] = btn

        row.addWidget(self._make_vdivider(self._toolbar))

        self._btn_safe = QPushButton("안전영역", self._toolbar)
        self._btn_safe.setCheckable(True)
        self._btn_safe.setChecked(self._show_safe_zones)
        self._btn_safe.setProperty("variant", "ghost")
        self._btn_safe.setFixedHeight(26)
        self._btn_safe.setIcon(svg_icon("shield", "#C9CFD9", 13))
        self._btn_safe.setIconSize(QSize(13, 13))
        self._btn_safe.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_safe.toggled.connect(self.set_show_safe_zones)
        row.addWidget(self._btn_safe)

        row.addWidget(self._make_vdivider(self._toolbar))

        btn_zout = QPushButton(self._toolbar)
        btn_zout.setProperty("variant", "icon")
        btn_zout.setFixedSize(26, 26)
        btn_zout.setIcon(svg_icon("zoom_out", "#C9CFD9", 14))
        btn_zout.setIconSize(QSize(14, 14))
        btn_zout.setToolTip("축소")
        btn_zout.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_zout.clicked.connect(lambda: self.adjust_zoom(1.0 / 1.2))
        row.addWidget(btn_zout)

        self._zoom_lbl = QLabel("100%", self._toolbar)
        self._zoom_lbl.setFont(make_mono_font(11))
        self._zoom_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; padding: 0 3px;")
        self._zoom_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zoom_lbl.setFixedWidth(44)
        row.addWidget(self._zoom_lbl)

        btn_zin = QPushButton(self._toolbar)
        btn_zin.setProperty("variant", "icon")
        btn_zin.setFixedSize(26, 26)
        btn_zin.setIcon(svg_icon("zoom_in", "#C9CFD9", 14))
        btn_zin.setIconSize(QSize(14, 14))
        btn_zin.setToolTip("확대")
        btn_zin.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_zin.clicked.connect(lambda: self.adjust_zoom(1.2))
        row.addWidget(btn_zin)

        btn_fit = QPushButton("맞춤", self._toolbar)
        btn_fit.setProperty("variant", "ghost")
        btn_fit.setFixedHeight(26)
        btn_fit.setIcon(svg_icon("fit", "#C9CFD9", 13))
        btn_fit.setIconSize(QSize(13, 13))
        btn_fit.setToolTip("화면 맞춤")
        btn_fit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_fit.clicked.connect(self.reset_view)
        row.addWidget(btn_fit)

        self._sync_mode_buttons()
        self._toolbar.adjustSize()

    @staticmethod
    def _make_vdivider(parent: QWidget) -> QFrame:
        div = QFrame(parent)
        div.setObjectName("VDivider")
        div.setFixedSize(1, 16)
        return div

    def _sync_mode_buttons(self) -> None:
        for key, btn in self._mode_buttons.items():
            btn.setChecked(key == self._mode)

    def _update_overlay_visibility(self) -> None:
        has_image = self._original_img is not None or self._simulated_display_img is not None
        self._empty_card.setVisible(not has_image)
        self._toolbar.setVisible(has_image)
        has_strokes = self._plan is not None and len(self._plan.strokes) > 0
        self._scrubber_bar.setVisible(has_image and has_strokes and self._mode != "original")
        self._position_floating_controls()

    def _position_floating_controls(self) -> None:
        w, h = self.width(), self.height()
        ec_w, ec_h = self._empty_card.width(), self._empty_card.height()
        self._empty_card.move((w - ec_w) // 2, (h - ec_h) // 2)

        self._toolbar.adjustSize()
        tb_w, tb_h = self._toolbar.width(), self._toolbar.height()
        tb_y = h - tb_h - 14
        self._toolbar.move((w - tb_w) // 2, max(12, tb_y))

        sc_w = min(460, max(320, w - 48))
        self._scrubber_bar.setFixedWidth(sc_w)
        sc_y = tb_y - self._scrubber_bar.height() - 8
        self._scrubber_bar.move((w - sc_w) // 2, max(12, sc_y))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._position_floating_controls()

    # Public API
    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            if not self._busy_timer.isActive():
                self._busy_timer.start()
        else:
            self._busy_timer.stop()
        self.update()

    def _tick_busy(self) -> None:
        self._busy_phase = (self._busy_phase + 0.032) % 1.0
        self.update()

    def set_safe_zones(
        self,
        zones: list[SafeZone],
        inset_frame: bool = False,
        custom_draw_area: bool = False,
    ) -> None:
        self._safe_zones = list(zones)
        self._safe_inset_frame = bool(inset_frame)
        self._custom_draw_area = bool(custom_draw_area)
        self.update()

    def set_show_safe_zones(self, show: bool) -> None:
        self._show_safe_zones = bool(show)
        if self._btn_safe.isChecked() != self._show_safe_zones:
            self._btn_safe.setChecked(self._show_safe_zones)
        self.update()

    def set_view_mode(self, mode: ViewMode) -> None:
        if mode != self._mode:
            self._mode = mode
            self._sync_mode_buttons()
            self._update_overlay_visibility()
            self.update()

    def set_preview_image(self, image_rgb: np.ndarray | None) -> None:
        """Display a raw/styled image immediately before plan synthesis finishes."""
        self._stop_playback()
        self._original_img = rgb_array_to_qimage(image_rgb)
        if self._simulated_full_img is None:
            self._simulated_display_img = self._original_img
        self._update_overlay_visibility()
        self.update()

    def set_plan(self, plan: PaintPlan | None) -> None:
        self._stop_playback()
        self._plan = plan
        if plan is None:
            self._original_img = None
            self._simulated_full_img = None
            self._simulated_display_img = None
            self._scrub_count = 0
            self._update_overlay_visibility()
            self.update()
            return

        self._original_img = rgb_array_to_qimage(plan.styled_image)
        self._simulated_full_img = rgb_array_to_qimage(plan.simulated_canvas)
        self._simulated_display_img = self._simulated_full_img
        total = len(plan.strokes)
        self._scrub_count = total
        self._scrub_track.set_ratio(1.0)
        self._update_scrubber_labels(total, total)
        self._update_overlay_visibility()
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._zoom_lbl.setText("100%")
        self.update()

    def adjust_zoom(self, factor: float, anchor: QPointF | None = None) -> None:
        old_zoom = self._zoom
        new_zoom = max(0.5, min(5.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-5:
            return
        if anchor is not None:
            center = self._viewport_center()
            rel = anchor - center - self._pan
            ratio = new_zoom / old_zoom
            self._pan = self._pan - rel * (ratio - 1.0)
        self._zoom = new_zoom
        self._zoom_lbl.setText(f"{int(round(self._zoom * 100))}%")
        self.update()

    # Playback scrubbing
    def _update_scrubber_labels(self, count: int, total: int) -> None:
        pct = 100 if total <= 0 else int(round((count / total) * 100))
        self._scrub_count_lbl.setText(f"{count:,} / {total:,}")
        self._scrub_pct_lbl.setText(f"{pct}%")
        stroke = None
        if self._plan is not None and 0 < count <= len(self._plan.strokes):
            stroke = self._plan.strokes[count - 1]
        self._scrub_pass_lbl.setText(_format_pass_label(stroke, is_complete=(count >= total and total > 0)))

    def _on_scrub_ratio(self, ratio: float) -> None:
        if self._plan is None or not self._plan.strokes:
            return
        self._stop_playback()
        total = len(self._plan.strokes)
        count = int(round(ratio * total))
        self._set_scrub_count(count)

    def _set_scrub_count(self, count: int) -> None:
        if self._plan is None:
            return
        total = len(self._plan.strokes)
        count = max(0, min(total, count))
        self._scrub_count = count
        self._update_scrubber_labels(count, total)
        if count == total:
            self._pending_scrub_count = None
            self._scrub_throttle.stop()
            self._simulated_display_img = self._simulated_full_img
            self.update()
            return
        self._pending_scrub_count = count
        if not self._scrub_throttle.isActive():
            self._scrub_throttle.start()

    def _flush_scrub_render(self) -> None:
        if self._plan is None or self._pending_scrub_count is None:
            return
        count = self._pending_scrub_count
        self._pending_scrub_count = None
        arr = _simulate_prefix(self._plan, count)
        self._simulated_display_img = rgb_array_to_qimage(arr)
        self.update()

    def _toggle_playback(self) -> None:
        if self._plan is None or not self._plan.strokes:
            return
        if self._playing:
            self._stop_playback()
            return
        if self._scrub_count >= len(self._plan.strokes):
            self._scrub_count = 0
        self._playing = True
        self._btn_play_scrub.setIcon(svg_icon("pause", "#ECEEF2", 12))
        self._play_timer.start()

    def _stop_playback(self) -> None:
        if self._playing:
            self._playing = False
            self._play_timer.stop()
            self._btn_play_scrub.setIcon(svg_icon("play", "#D4D8E1", 12))

    def _advance_playback(self) -> None:
        if self._plan is None or not self._plan.strokes:
            self._stop_playback()
            return
        total = len(self._plan.strokes)
        step = max(1, total // 55)
        nxt = min(total, self._scrub_count + step)
        self._scrub_track.set_ratio(nxt / total)
        self._set_scrub_count(nxt)
        if nxt >= total:
            self._stop_playback()

    # Geometry helpers
    def _viewport_center(self) -> QPointF:
        reserve_bottom = 86.0 if self._scrubber_bar.isVisible() else 52.0
        usable_h = max(120.0, self.height() - reserve_bottom)
        return QPointF(self.width() * 0.5, 16.0 + usable_h * 0.5)

    def _artboard_rect(self) -> QRectF:
        img = self._simulated_display_img or self._original_img
        if img is None or img.isNull():
            return QRectF()
        reserve_bottom = 96.0 if self._scrubber_bar.isVisible() else 62.0
        avail_w = max(120.0, self.width() - 64.0)
        avail_h = max(120.0, self.height() - reserve_bottom - 36.0)
        aspect = img.width() / max(1, img.height())
        if avail_w / avail_h > aspect:
            base_h = avail_h
            base_w = base_h * aspect
        else:
            base_w = avail_w
            base_h = base_w / aspect
        w = base_w * self._zoom
        h = base_h * self._zoom
        c = self._viewport_center() + self._pan
        return QRectF(c.x() - w * 0.5, c.y() - h * 0.5, w, h)

    def _split_line_x(self, art: QRectF) -> float:
        return art.left() + art.width() * self._split_ratio

    def _near_split_handle(self, pos: QPointF, art: QRectF) -> bool:
        if self._mode != "compare" or art.isEmpty():
            return False
        sx = self._split_line_x(art)
        return abs(pos.x() - sx) <= 12.0 and (art.top() - 4.0) <= pos.y() <= (art.bottom() + 4.0)

    # Drag & Drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in _SUPPORTED_EXTS:
                    self._drag_hover = True
                    self._empty_card.setStyleSheet(
                        f"""
                        QFrame#EmptyDropCard {{
                            background-color: #161A22;
                            border: 1px dashed {COLORS["accent"]};
                            border-radius: 8px;
                        }}
                        """
                    )
                    self.update()
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:  # type: ignore[override]
        self._drag_hover = False
        self._empty_card.setStyleSheet(
            f"""
            QFrame#EmptyDropCard {{
                background-color: #13151A;
                border: 1px dashed {COLORS["border_hover"]};
                border-radius: 8px;
            }}
            """
        )
        self.update()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_hover = False
        self._empty_card.setStyleSheet(
            f"""
            QFrame#EmptyDropCard {{
                background-color: #13151A;
                border: 1px dashed {COLORS["border_hover"]};
                border-radius: 8px;
            }}
            """
        )
        for url in event.mimeData().urls():
            if url.isLocalFile():
                fpath = url.toLocalFile()
                if Path(fpath).suffix.lower() in _SUPPORTED_EXTS:
                    event.acceptProposedAction()
                    self.image_dropped.emit(fpath)
                    self.update()
                    return
        self.update()

    # Mouse interaction
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._original_img is None and self._simulated_display_img is None:
            return
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self.adjust_zoom(factor, anchor=event.position())
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        art = self._artboard_rect()
        if art.isEmpty():
            return
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and self._near_split_handle(pos, art):
            self._dragging_split = True
            self.setCursor(Qt.CursorShape.SplitHCursor)
            event.accept()
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton, Qt.MouseButton.LeftButton):
            self._panning = True
            self._pan_last = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        art = self._artboard_rect()
        pos = event.position()
        if self._dragging_split and not art.isEmpty():
            ratio = (pos.x() - art.left()) / max(1.0, art.width())
            self._split_ratio = max(0.02, min(0.98, ratio))
            self.update()
            return
        if self._panning:
            delta = pos - self._pan_last
            self._pan_last = pos
            self._pan += delta
            self.update()
            return
        if self._near_split_handle(pos, art):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif not art.isEmpty() and art.contains(pos):
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_split or self._panning:
            self._dragging_split = False
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._artboard_rect().isEmpty():
            self.reset_view()

    # Painting
    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Studio obsidian backdrop + subtle 16px architectural grid
        p.fillRect(self.rect(), QColor(COLORS["bg_viewport"]))
        grid_pen = QPen(QColor(COLORS["bg_grid"]), 1.0)
        p.setPen(grid_pen)
        step = 16
        w, h = self.width(), self.height()
        for x in range(step, w, step):
            p.drawLine(x, 0, x, h)
        for y in range(step, h, step):
            p.drawLine(0, y, w, y)

        if self._drag_hover:
            p.setPen(QPen(QColor(COLORS["accent"]), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(QColor(59, 130, 246, 16))
            p.drawRect(self.rect().adjusted(6, 6, -6, -6))

        art = self._artboard_rect()
        if not art.isEmpty():
            self._paint_artboard(p, art)

        # Subtle top-edge 2px indeterminate loading accent bar
        if self._busy:
            bar_w = max(90.0, w * 0.24)
            x0 = (w + bar_w) * self._busy_phase - bar_w
            p.fillRect(QRectF(0.0, 0.0, w, 2.0), QColor("#1D2230"))
            p.fillRect(QRectF(x0, 0.0, bar_w, 2.0), QColor(COLORS["accent"]))

        p.end()

    def _paint_artboard(self, p: QPainter, art: QRectF) -> None:
        # Subtle artboard header readout
        img_ref = self._simulated_display_img or self._original_img
        if img_ref is not None:
            meta = f"{img_ref.width()} x {img_ref.height()}  ·  {int(round(self._zoom * 100))}%"
            p.setFont(make_mono_font(10))
            p.setPen(QColor("#6E7687"))
            p.drawText(QPointF(art.left(), art.top() - 7.0), meta)

        # Solid paper base
        p.fillRect(art, QColor("#FFFFFF"))

        orig = self._original_img
        sim = self._simulated_display_img or orig

        if self._mode == "original" and orig is not None:
            p.drawImage(art, orig)
        elif self._mode == "simulated" and sim is not None:
            p.drawImage(art, sim)
        elif self._mode == "compare":
            sx = self._split_line_x(art)
            if orig is not None:
                p.save()
                p.setClipRect(QRectF(art.left(), art.top(), sx - art.left(), art.height()))
                p.drawImage(art, orig)
                p.restore()
            if sim is not None:
                p.save()
                p.setClipRect(QRectF(sx, art.top(), art.right() - sx, art.height()))
                p.drawImage(art, sim)
                p.restore()

        # Safe zone overlay (Podiums button exclusions or custom user-dragged area)
        if self._show_safe_zones and (self._safe_zones or self._custom_draw_area):
            self._paint_safe_zones(p, art)

        # Compare wipe divider + minimal labels
        if self._mode == "compare":
            self._paint_compare_divider(p, art)

        # Crisp 1px artboard frame hairline
        p.setPen(QPen(QColor("#2E3340"), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(art)

    def _paint_safe_zones(self, p: QPainter, art: QRectF) -> None:
        p.save()
        p.setClipRect(art)

        label_font = make_mono_font(9, QFont.Weight.Medium)
        p.setFont(label_font)

        if self._custom_draw_area:
            inner = art.adjusted(2.0, 2.0, -2.0, -2.0)
            p.setPen(QPen(QColor(34, 197, 94, 210), 1.2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(inner)
            text = "사용자 지정 영역 (100%)"
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text) + 10
            th = fm.height() + 4
            badge = QRectF(art.left() + 6.0, art.top() + 6.0, float(tw), float(th))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(14, 24, 18, 215))
            p.drawRoundedRect(badge, 3.0, 3.0)
            p.setPen(QColor("#86EFAC"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)
            p.restore()
            return

        # Optional inner safe-inset rectangle indicator (matches engine's exact obstacle-free square)
        if self._safe_inset_frame:
            avail_w = 0.851 - 0.104
            avail_h = 0.975 - 0.140
            side = min(avail_w, avail_h)
            ix0 = 0.104 + 0.5 * (avail_w - side)
            iy0 = 0.140 + 0.5 * (avail_h - side)
            inset = QRectF(
                art.left() + art.width() * ix0,
                art.top() + art.height() * iy0,
                art.width() * side,
                art.height() * side,
            )
            p.setPen(QPen(QColor(34, 197, 94, 185), 1.0, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(inset)

        for zone in self._safe_zones:
            r = zone.rect
            zr = QRectF(
                art.left() + r.x0 * art.width(),
                art.top() + r.y0 * art.height(),
                r.width * art.width(),
                r.height * art.height(),
            )
            if zone.enabled:
                fill = QColor(239, 68, 68, 38)
                stroke = QColor(239, 68, 68, 200)
                badge_bg = QColor(24, 14, 16, 210)
                badge_fg = QColor("#FCA5A5")
            else:
                fill = QColor(245, 158, 11, 22)
                stroke = QColor(245, 158, 11, 140)
                badge_bg = QColor(24, 20, 14, 190)
                badge_fg = QColor("#FCD34D")

            p.setPen(QPen(stroke, 1.0, Qt.PenStyle.DashLine))
            p.setBrush(fill)
            p.drawRect(zr)

            # Compact corner label inside zone (use concise alias for narrow zones, no ugly ellipsis)
            if zr.width() >= 34 and zr.height() >= 18:
                fm = p.fontMetrics()
                max_text_w = max(14, int(zr.width()) - 12)
                short_aliases = {
                    "Brush Slider": "Brush",
                    "Tool Dock": "Tools",
                    "Undo / Redo": "Undo",
                    "Trash / Close": "Trash",
                }
                label = zone.name
                if fm.horizontalAdvance(label) > max_text_w and label in short_aliases:
                    label = short_aliases[label]
                text = fm.elidedText(label, Qt.TextElideMode.ElideRight, max_text_w)
                tw = fm.horizontalAdvance(text) + 8
                th = fm.height() + 3
                badge = QRectF(zr.left() + 3.0, zr.top() + 3.0, float(tw), float(th))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(badge_bg)
                p.drawRoundedRect(badge, 2.5, 2.5)
                p.setPen(badge_fg)
                p.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

        p.restore()

    def _paint_compare_divider(self, p: QPainter, art: QRectF) -> None:
        sx = self._split_line_x(art)
        # Subtle dark contrast backing for bright whiteboards + crisp 1px white line
        p.setPen(QPen(QColor(15, 16, 18, 130), 3.0))
        p.drawLine(QPointF(sx, art.top()), QPointF(sx, art.bottom()))
        p.setPen(QPen(QColor("#ECEEF2"), 1.2))
        p.drawLine(QPointF(sx, art.top()), QPointF(sx, art.bottom()))

        # Minimal center drag grip pill
        cy = art.center().y()
        grip = QRectF(sx - 8.0, cy - 15.0, 16.0, 30.0)
        p.setPen(QPen(QColor("#D4D8E1"), 1.0))
        p.setBrush(QColor(22, 24, 28, 236))
        p.drawRoundedRect(grip, 4.0, 4.0)

        p.setPen(QPen(QColor("#ECEEF2"), 1.2))
        for dy in (-4.0, 0.0, 4.0):
            p.drawLine(QPointF(sx - 3.0, cy + dy), QPointF(sx + 3.0, cy + dy))

        # Subtle corner badges (bottom-left / bottom-right so they don't collide with top safe zones)
        badge_font = make_ui_font(10, QFont.Weight.Medium)
        p.setFont(badge_font)
        if sx - art.left() > 64:
            left_b = QRectF(art.left() + 8.0, art.bottom() - 26.0, 42.0, 18.0)
            p.setPen(QPen(QColor(54, 59, 71, 200), 1.0))
            p.setBrush(QColor(15, 16, 18, 205))
            p.drawRoundedRect(left_b, 3.5, 3.5)
            p.setPen(QColor("#DCE0E8"))
            p.drawText(left_b, Qt.AlignmentFlag.AlignCenter, "원본")
        if art.right() - sx > 84:
            right_b = QRectF(art.right() - 72.0, art.bottom() - 26.0, 64.0, 18.0)
            p.setPen(QPen(QColor(54, 59, 71, 200), 1.0))
            p.setBrush(QColor(15, 16, 18, 205))
            p.drawRoundedRect(right_b, 3.5, 3.5)
            p.setPen(QColor("#DCE0E8"))
            p.drawText(right_b, Qt.AlignmentFlag.AlignCenter, "시뮬레이션")
