"""Ultra-compact frameless always-on-top dark progress pill shown during drawing."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from roart.ui.icons import svg_icon
from roart.ui.theme import COLORS, make_mono_font, make_ui_font


def _format_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


class _ColorChip(QWidget):
    """Crisp 12x12 rounded square displaying the active stroke RGB color."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor("#ECEEF2")
        self.setFixedSize(14, 14)

    def set_rgb(self, rgb: tuple[int, int, int]) -> None:
        r, g, b = rgb
        col = QColor(int(r), int(g), int(b))
        if col != self._color:
            self._color = col
            self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor("#4A5162"), 1.0))
        p.setBrush(self._color)
        p.drawRoundedRect(QRectF(1.0, 1.0, 12.0, 12.0), 3.0, 3.0)
        p.end()


class _FlatProgressBar(QWidget):
    """Crisp 3px flat dark progress bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ratio: float = 0.0
        self._paused: bool = False
        self.setFixedHeight(4)

    def set_state(self, ratio: float, paused: bool = False) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        if abs(clamped - self._ratio) > 1e-4 or paused != self._paused:
            self._ratio = clamped
            self._paused = paused
            self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#232731"))
        p.drawRoundedRect(QRectF(0.0, 0.5, w, 3.0), 1.5, 1.5)
        fill_w = w * self._ratio
        if fill_w > 0.5:
            col = COLORS["status_paused"] if self._paused else COLORS["accent"]
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(0.0, 0.5, fill_w, 3.0), 1.5, 1.5)
        p.end()


class MiniHUD(QWidget):
    """Compact 360x54px frameless always-on-top drawing progress pill."""

    pause_toggled = Signal()
    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(360, 54)

        self._drag_offset: QPoint | None = None
        self._paused: bool = False

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 8, 10, 8)
        root.setSpacing(10)

        # Left: active color chip + pass & stroke readout
        self._chip = _ColorChip(self)
        root.addWidget(self._chip, 0, Qt.AlignmentFlag.AlignVCenter)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(1)

        self._pass_lbl = QLabel("준비 중", self)
        self._pass_lbl.setFont(make_ui_font(11, QFont.Weight.DemiBold))
        self._pass_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._pass_lbl.setFixedWidth(92)
        left_col.addWidget(self._pass_lbl)

        self._count_lbl = QLabel("0 / 0", self)
        self._count_lbl.setFont(make_mono_font(10))
        self._count_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._count_lbl.setFixedWidth(92)
        left_col.addWidget(self._count_lbl)
        root.addLayout(left_col)

        # Center: pct + remaining time + crisp 3px progress bar
        mid_col = QVBoxLayout()
        mid_col.setContentsMargins(0, 2, 0, 2)
        mid_col.setSpacing(5)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(4)

        self._pct_lbl = QLabel("0%", self)
        self._pct_lbl.setFont(make_mono_font(10, QFont.Weight.DemiBold))
        self._pct_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        meta_row.addWidget(self._pct_lbl)
        meta_row.addStretch(1)

        self._eta_lbl = QLabel("--:-- 남음", self)
        self._eta_lbl.setFont(make_mono_font(10))
        self._eta_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        meta_row.addWidget(self._eta_lbl)
        mid_col.addLayout(meta_row)

        self._bar = _FlatProgressBar(self)
        mid_col.addWidget(self._bar)
        root.addLayout(mid_col, 1)

        # Right: Pause (F7) & Stop (F8) monochrome icon buttons
        self._btn_pause = QPushButton(self)
        self._btn_pause.setProperty("variant", "subtle")
        self._btn_pause.setFixedSize(28, 28)
        self._btn_pause.setIcon(svg_icon("pause", "#D4D8E1", 13))
        self._btn_pause.setIconSize(QSize(13, 13))
        self._btn_pause.setToolTip("일시정지 / 재개 (F7)")
        self._btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_pause.clicked.connect(self.pause_toggled.emit)
        root.addWidget(self._btn_pause)

        self._btn_stop = QPushButton(self)
        self._btn_stop.setProperty("variant", "danger")
        self._btn_stop.setFixedSize(28, 28)
        self._btn_stop.setIcon(svg_icon("stop", "#F87171", 13))
        self._btn_stop.setIconSize(QSize(13, 13))
        self._btn_stop.setToolTip("긴급 중단 (F8)")
        self._btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_stop.clicked.connect(self.stop_requested.emit)
        root.addWidget(self._btn_stop)

    def position_top_center(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + 14
        self.move(x, y)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._btn_pause.setIcon(
            svg_icon("play" if self._paused else "pause", "#F59E0B" if self._paused else "#D4D8E1", 13)
        )
        if self._paused:
            self._pass_lbl.setText("일시정지")
        self._bar.set_state(self._bar._ratio, paused=self._paused)

    def update_progress(self, progress: Any) -> None:
        """Accept ExecutionProgress dataclass or dict safely."""
        if isinstance(progress, dict):
            get = progress.get
        else:
            get = lambda k, default=None: getattr(progress, k, default)

        done = int(get("stroke_index", get("completed_strokes", get("current_stroke", 0))) or 0)
        total = int(get("total_strokes", 0) or 0)
        rgb = get("current_color_rgb", get("color_rgb", (236, 238, 242))) or (236, 238, 242)
        pass_name = str(get("current_pass", get("pass_name", get("phase", ""))) or "")
        message = str(get("message", "") or "")
        eta = float(get("remaining_s", get("eta_seconds", get("remaining_seconds", 0.0))) or 0.0)
        state = str(get("state", "") or "").lower()
        paused = bool(get("is_paused", get("paused", state == "paused")))

        self._paused = paused
        self._chip.set_rgb(tuple(rgb[:3]))
        self._count_lbl.setText(f"{done:,} / {total:,}")

        ratio = (done / total) if total > 0 else 0.0
        pct = int(round(max(0.0, min(1.0, ratio)) * 100))
        self._pct_lbl.setText(f"{pct}%")
        self._eta_lbl.setText(f"{_format_mmss(eta)} 남음" if total > 0 and state != "countdown" else "--:-- 남음")
        self._bar.set_state(ratio, paused=paused)

        if paused:
            self._pass_lbl.setText("일시정지")
            self._btn_pause.setIcon(svg_icon("play", "#F59E0B", 13))
        elif state == "countdown":
            lbl = message if message else "시작 대기"
            self._pass_lbl.setText(lbl[:11])
            self._btn_pause.setIcon(svg_icon("pause", "#D4D8E1", 13))
        else:
            label = pass_name if pass_name else "그리는 중"
            if len(label) > 10:
                label = label[:10]
            self._pass_lbl.setText(label)
            self._btn_pause.setIcon(svg_icon("pause", "#D4D8E1", 13))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setPen(QPen(QColor("#2E3340"), 1.0))
        p.setBrush(QColor(20, 22, 26, 246))
        p.drawRoundedRect(rect, 8.0, 8.0)
        p.end()
