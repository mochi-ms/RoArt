"""Ultra-compact frameless always-on-top dark progress pill with explicit F7/F8 keycap controls."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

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


class _KeycapButton(QPushButton):
    """Flat studio hotkey button showing a crisp monospace keycap badge + Korean action label."""

    def __init__(
        self,
        keycap: str,
        label: str,
        tone: str = "neutral",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._keycap = keycap
        self._label = label
        self._tone = tone  # "neutral" | "amber" | "danger"
        self._hovered = False
        self._pressed = False
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(30)
        self._font_key = make_mono_font(10, QFont.Weight.DemiBold)
        self._font_lbl = make_ui_font(11, QFont.Weight.DemiBold)
        self.setText(f"{keycap} {label}")

    def set_appearance(self, keycap: str, label: str, tone: str) -> None:
        changed = (keycap != self._keycap) or (label != self._label) or (tone != self._tone)
        self._keycap = keycap
        self._label = label
        self._tone = tone
        self.setText(f"{keycap} {label}")
        if changed:
            self.update()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self._pressed = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._tone == "danger":
            bg = "#3E1B21" if self._pressed else ("#351A1F" if self._hovered else "#281619")
            border = "#EF4444" if self._hovered else "#63262E"
            key_bg = "#1D1013"
            key_border = "#7B303A"
            key_fg = "#FCA5A5"
            lbl_fg = "#FCA5A5"
        elif self._tone == "amber":
            bg = "#3D2C12" if self._pressed else ("#332511" if self._hovered else "#261C0E")
            border = "#F59E0B" if self._hovered else "#785116"
            key_bg = "#1A140A"
            key_border = "#8C5E18"
            key_fg = "#FCD34D"
            lbl_fg = "#FDE68A"
        else:
            bg = "#282D38" if self._pressed else ("#232730" if self._hovered else "#1B1E25")
            border = "#3E4554" if self._hovered else "#2D323E"
            key_bg = "#111317"
            key_border = "#343946"
            key_fg = "#C9CFD9"
            lbl_fg = "#E4E7EE"

        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setPen(QPen(QColor(border), 1.0))
        p.setBrush(QColor(bg))
        p.drawRoundedRect(outer, 5.5, 5.5)

        # Optically center [keycap badge + gap + action label] inside the button
        p.setFont(self._font_lbl)
        lbl_w = float(p.fontMetrics().horizontalAdvance(self._label))
        key_w = 24.0
        key_h = 18.0
        gap = 5.0
        content_w = key_w + gap + lbl_w
        key_x = max(5.0, (self.width() - content_w) * 0.5)
        key_y = (self.height() - key_h) * 0.5
        key_rect = QRectF(key_x, key_y, key_w, key_h)
        p.setPen(QPen(QColor(key_border), 1.0))
        p.setBrush(QColor(key_bg))
        p.drawRoundedRect(key_rect, 3.5, 3.5)

        p.setFont(self._font_key)
        p.setPen(QColor(key_fg))
        p.drawText(key_rect, Qt.AlignmentFlag.AlignCenter, self._keycap)

        lbl_rect = QRectF(key_x + key_w + gap, 0.0, lbl_w + 4.0, float(self.height()))
        p.setFont(self._font_lbl)
        p.setPen(QColor(lbl_fg))
        p.drawText(lbl_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._label)

        p.end()


class MiniHUD(QWidget):
    """Compact 446x56px frameless always-on-top drawing progress pill with F7/F8 keycap controls."""

    pause_toggled = Signal()
    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(492, 56)

        self._drag_offset: QPoint | None = None
        self._paused: bool = False
        self._recording: bool = False

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 8, 10, 8)
        root.setSpacing(10)

        # Left: active color chip + live brush/hex pass & stroke readout
        self._chip = _ColorChip(self)
        root.addWidget(self._chip, 0, Qt.AlignmentFlag.AlignVCenter)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(1)

        self._pass_lbl = QLabel("준비 중", self)
        self._pass_lbl.setFont(make_mono_font(10, QFont.Weight.DemiBold))
        self._pass_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._pass_lbl.setFixedWidth(128)
        left_col.addWidget(self._pass_lbl)

        self._count_lbl = QLabel("0 / 0", self)
        self._count_lbl.setFont(make_mono_font(10))
        self._count_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._count_lbl.setFixedWidth(128)
        left_col.addWidget(self._count_lbl)
        root.addLayout(left_col)

        # Center: pct + REC badge + remaining time + crisp 3px progress bar
        mid_col = QVBoxLayout()
        mid_col.setContentsMargins(0, 2, 0, 2)
        mid_col.setSpacing(5)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(5)

        self._pct_lbl = QLabel("0%", self)
        self._pct_lbl.setFont(make_mono_font(10, QFont.Weight.DemiBold))
        self._pct_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        meta_row.addWidget(self._pct_lbl)

        self._rec_lbl = QLabel("REC", self)
        self._rec_lbl.setFont(make_mono_font(9, QFont.Weight.DemiBold))
        self._rec_lbl.setStyleSheet(
            "color: #F87171; background-color: #2B1518; border: 1px solid #7F2D36; "
            "border-radius: 3px; padding: 0px 5px;"
        )
        self._rec_lbl.setVisible(False)
        meta_row.addWidget(self._rec_lbl)

        meta_row.addStretch(1)

        self._eta_lbl = QLabel("--:-- 남음", self)
        self._eta_lbl.setFont(make_mono_font(10))
        self._eta_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        meta_row.addWidget(self._eta_lbl)
        mid_col.addLayout(meta_row)

        self._bar = _FlatProgressBar(self)
        mid_col.addWidget(self._bar)
        root.addLayout(mid_col, 1)

        # Right: Explicit F7 일시정지 / F8 중단 keycap buttons
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)

        self._btn_pause = _KeycapButton("F7", "일시정지", tone="neutral", parent=self)
        self._btn_pause.setFixedWidth(88)
        self._btn_pause.setToolTip("일시정지 / 재개 (F7)")
        self._btn_pause.clicked.connect(self.pause_toggled.emit)
        btn_row.addWidget(self._btn_pause)

        self._btn_stop = _KeycapButton("F8", "중단", tone="danger", parent=self)
        self._btn_stop.setFixedWidth(66)
        self._btn_stop.setToolTip("긴급 중단 (F8)")
        self._btn_stop.clicked.connect(self.stop_requested.emit)
        btn_row.addWidget(self._btn_stop)

        root.addLayout(btn_row)

    def position_top_center(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + 14
        self.move(x, y)

    def set_recording(self, active: bool) -> None:
        self._recording = bool(active)
        self._rec_lbl.setVisible(self._recording)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if self._paused:
            self._btn_pause.set_appearance("F7", "재개", tone="amber")
            self._pass_lbl.setText("일시정지")
        else:
            self._btn_pause.set_appearance("F7", "일시정지", tone="neutral")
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
        self._eta_lbl.setText(
            f"{_format_mmss(eta)} 남음" if total > 0 and state != "countdown" else "--:-- 남음"
        )
        self._bar.set_state(ratio, paused=paused)

        if paused:
            self._pass_lbl.setText("일시정지")
            self._btn_pause.set_appearance("F7", "재개", tone="amber")
        elif state == "countdown":
            lbl = message if message else "시작 대기"
            self._pass_lbl.setText(lbl[:16])
            self._btn_pause.set_appearance("F7", "일시정지", tone="neutral")
        else:
            label = pass_name if pass_name else "그리는 중"
            if len(label) > 18:
                label = label[:18]
            self._pass_lbl.setText(label)
            self._btn_pause.set_appearance("F7", "일시정지", tone="neutral")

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
