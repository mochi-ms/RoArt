"""Custom studio parameter controls for RoArt (Figma / Linear / Capture One style)."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from roart.ui.theme import COLORS, make_mono_font, make_ui_font


class SectionHeader(QWidget):
    """Crisp 11px muted studio section header with a subtle 1px bottom hairline."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 4)
        layout.setSpacing(5)

        self._label = QLabel(title, self)
        self._label.setFont(make_ui_font(11, QFont.Weight.DemiBold))
        self._label.setStyleSheet(f"color: {COLORS['text_muted']}; letter-spacing: 0.3px;")
        layout.addWidget(self._label)

        self._line = QWidget(self)
        self._line.setFixedHeight(1)
        self._line.setStyleSheet(f"background-color: {COLORS['border_subtle']};")
        layout.addWidget(self._line)


class SegmentedControl(QWidget):
    """Sleek flat recessed segmented bar with equal-width segments."""

    changed = Signal(str)

    def __init__(
        self,
        options: list[tuple[str, str]],
        parent: QWidget | None = None,
        height: int = 30,
    ) -> None:
        super().__init__(parent)
        self._options: list[tuple[str, str]] = list(options)
        self._selected_idx: int = 0
        self._hover_idx: int = -1
        self.setFixedHeight(height)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._font_normal = make_ui_font(11, QFont.Weight.Normal)
        self._font_active = make_ui_font(11, QFont.Weight.DemiBold)

    def value(self) -> str:
        if not self._options:
            return ""
        return self._options[self._selected_idx][0]

    def set_value(self, key: str, emit: bool = False) -> None:
        for idx, (opt_key, _) in enumerate(self._options):
            if opt_key == key:
                if idx != self._selected_idx:
                    self._selected_idx = idx
                    self.update()
                    if emit:
                        self.changed.emit(key)
                return

    def _index_at(self, x: float) -> int:
        count = len(self._options)
        if count <= 0:
            return -1
        pad = 2.0
        usable = max(1.0, self.width() - pad * 2.0)
        seg_w = usable / count
        idx = int((x - pad) / seg_w)
        return max(0, min(count - 1, idx))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._index_at(event.position().x())
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._index_at(event.position().x())
            if 0 <= idx < len(self._options) and idx != self._selected_idx:
                self._selected_idx = idx
                self.update()
                self.changed.emit(self._options[idx][0])

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setPen(QPen(QColor(COLORS["border"]), 1.0))
        painter.setBrush(QColor(COLORS["bg_recessed"]))
        painter.drawRoundedRect(rect, 5.5, 5.5)

        count = len(self._options)
        if count == 0:
            painter.end()
            return

        pad = 2.5
        seg_w = (self.width() - pad * 2.0) / count
        seg_h = self.height() - pad * 2.0

        for idx, (_, label) in enumerate(self._options):
            sx = pad + idx * seg_w
            seg_rect = QRectF(sx, pad, seg_w, seg_h)
            is_selected = idx == self._selected_idx
            is_hovered = idx == self._hover_idx

            if is_selected:
                pill_rect = seg_rect.adjusted(0.5, 0.5, -0.5, -0.5)
                painter.setPen(QPen(QColor(COLORS["border_hover"]), 1.0))
                painter.setBrush(QColor("#232732"))
                painter.drawRoundedRect(pill_rect, 4.0, 4.0)
                painter.setFont(self._font_active)
                painter.setPen(QColor(COLORS["text_primary"]))
            elif is_hovered:
                pill_rect = seg_rect.adjusted(0.5, 0.5, -0.5, -0.5)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#191C22"))
                painter.drawRoundedRect(pill_rect, 4.0, 4.0)
                painter.setFont(self._font_normal)
                painter.setPen(QColor("#C6CCD8"))
            else:
                painter.setFont(self._font_normal)
                painter.setPen(QColor(COLORS["text_secondary"]))

            painter.drawText(seg_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.end()


class _HairlineSliderTrack(QWidget):
    """Slim 2px custom-painted hairline track with crisp 10px circular thumb."""

    ratio_changed = Signal(float)
    ratio_committed = Signal(float)
    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ratio: float = 0.5
        self._dragging: bool = False
        self._hovered: bool = False
        self.setFixedHeight(18)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_ratio(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, ratio))
        if abs(clamped - self._ratio) > 1e-6:
            self._ratio = clamped
            self.update()

    def _x_to_ratio(self, x: float) -> float:
        margin = 6.0
        span = max(1.0, self.width() - margin * 2.0)
        return max(0.0, min(1.0, (x - margin) / span))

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
            self.ratio_committed.emit(self._ratio)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.reset_requested.emit()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        margin = 6.0
        w = max(2.0, self.width() - margin * 2.0)
        cy = self.height() * 0.5
        thumb_x = margin + self._ratio * w

        # Base 2px recessed track
        track_rect = QRectF(margin, cy - 1.0, w, 2.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#242833"))
        painter.drawRoundedRect(track_rect, 1.0, 1.0)

        # Active fill track
        active_w = max(0.0, thumb_x - margin)
        if active_w > 0.5:
            active_color = COLORS["accent"] if (self._hovered or self._dragging) else "#2F66BE"
            painter.setBrush(QColor(active_color))
            painter.drawRoundedRect(QRectF(margin, cy - 1.0, active_w, 2.0), 1.0, 1.0)

        # Crisp circular thumb (10px normal, 11px hover/drag)
        r = 5.5 if (self._hovered or self._dragging) else 4.8
        ring_color = QColor(COLORS["accent"]) if self._dragging else QColor("#0F1012")
        painter.setPen(QPen(ring_color, 1.5))
        painter.setBrush(QColor("#ECEEF2"))
        painter.drawEllipse(QRectF(thumb_x - r, cy - r, r * 2.0, r * 2.0))

        painter.end()


class StudioSlider(QWidget):
    """Studio parameter slider: label left, tabular readout right, slim 2px track."""

    value_changed = Signal(float)
    value_committed = Signal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        value: float,
        step: float = 1.0,
        suffix: str = "",
        decimals: int = 0,
        caption: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = max(1e-6, float(step))
        self._default = float(value)
        self._value = self._snap(value)
        self._suffix = suffix
        self._decimals = max(0, int(decimals))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self._label = QLabel(label, self)
        self._label.setFont(make_ui_font(12))
        self._label.setStyleSheet("color: #C2C8D4;")
        top_row.addWidget(self._label)
        top_row.addStretch(1)

        self._readout = QLabel(self)
        self._readout.setFont(make_mono_font(11))
        self._readout.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_row.addWidget(self._readout)
        layout.addLayout(top_row)

        self._track = _HairlineSliderTrack(self)
        self._track.ratio_changed.connect(self._on_track_changed)
        self._track.ratio_committed.connect(self._on_track_committed)
        self._track.reset_requested.connect(self._on_reset)
        layout.addWidget(self._track)

        if caption:
            cap = QLabel(caption, self)
            cap.setFont(make_ui_font(10))
            cap.setStyleSheet(f"color: {COLORS['text_muted']};")
            cap.setWordWrap(True)
            cap.setMinimumWidth(0)
            cap.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(cap)

        self._sync_ui()

    def _snap(self, raw: float) -> float:
        clamped = max(self._min, min(self._max, float(raw)))
        steps = round((clamped - self._min) / self._step)
        snapped = self._min + steps * self._step
        return max(self._min, min(self._max, snapped))

    def _ratio_to_val(self, ratio: float) -> float:
        raw = self._min + ratio * (self._max - self._min)
        return self._snap(raw)

    def _val_to_ratio(self, val: float) -> float:
        span = max(1e-6, self._max - self._min)
        return max(0.0, min(1.0, (val - self._min) / span))

    def _format_value(self, val: float) -> str:
        if self._decimals == 0:
            num = f"{int(round(val)):,}"
        else:
            num = f"{val:.{self._decimals}f}"
        return f"{num}{self._suffix}"

    def _sync_ui(self) -> None:
        self._track.set_ratio(self._val_to_ratio(self._value))
        self._readout.setText(self._format_value(self._value))

    def _on_track_changed(self, ratio: float) -> None:
        new_val = self._ratio_to_val(ratio)
        if abs(new_val - self._value) > 1e-7:
            self._value = new_val
            self._sync_ui()
            self.value_changed.emit(self._value)

    def _on_track_committed(self, ratio: float) -> None:
        new_val = self._ratio_to_val(ratio)
        changed = abs(new_val - self._value) > 1e-7
        self._value = new_val
        self._sync_ui()
        if changed:
            self.value_changed.emit(self._value)
        self.value_committed.emit(self._value)

    def _on_reset(self) -> None:
        self.set_value(self._default, emit=True)
        self.value_committed.emit(self._value)

    def value(self) -> float:
        return self._value

    def set_value(self, val: float, emit: bool = False) -> None:
        snapped = self._snap(val)
        if abs(snapped - self._value) > 1e-7:
            self._value = snapped
            self._sync_ui()
            if emit:
                self.value_changed.emit(self._value)
        else:
            self._sync_ui()


class _MinimalSwitch(QWidget):
    """Crisp flat 28x16 Linear/iOS-style toggle switch."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(30, 16)

    def set_checked(self, checked: bool) -> None:
        if self._checked != checked:
            self._checked = checked
            self.update()

    def is_checked(self) -> bool:
        return self._checked

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        radius = rect.height() * 0.5
        if self._checked:
            painter.setPen(QPen(QColor("#4E91FA"), 1.0))
            painter.setBrush(QColor(COLORS["accent"]))
        else:
            painter.setPen(QPen(QColor(COLORS["border_hover"]), 1.0))
            painter.setBrush(QColor(COLORS["bg_recessed"]))
        painter.drawRoundedRect(rect, radius, radius)

        knob_d = 10.0
        knob_y = (self.height() - knob_d) * 0.5
        knob_x = self.width() - knob_d - 3.0 if self._checked else 3.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF") if self._checked else QColor("#7B8394"))
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        painter.end()


class ToggleRow(QWidget):
    """Full-width clickable studio option row with right-aligned minimal 30x16 switch."""

    toggled = Signal(bool)

    def __init__(
        self,
        label: str,
        checked: bool = True,
        subtitle: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(10)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)

        self._label = QLabel(label, self)
        self._label.setFont(make_ui_font(12))
        self._label.setStyleSheet("color: #D2D7E2;")
        text_col.addWidget(self._label)

        if subtitle:
            sub = QLabel(subtitle, self)
            sub.setFont(make_ui_font(10))
            sub.setStyleSheet(f"color: {COLORS['text_muted']};")
            sub.setWordWrap(True)
            sub.setMinimumWidth(0)
            sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            text_col.addWidget(sub)

        row.addLayout(text_col, 1)

        self._switch = _MinimalSwitch(checked=checked, parent=self)
        row.addWidget(self._switch, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def is_checked(self) -> bool:
        return self._switch.is_checked()

    def set_checked(self, checked: bool, emit: bool = False) -> None:
        changed = self._switch.is_checked() != checked
        self._switch.set_checked(checked)
        if changed and emit:
            self.toggled.emit(checked)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_checked(not self.is_checked(), emit=True)


class _SwatchBar(QWidget):
    """14px tall segmented color swatch strip with interactive tooltip readout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._colors: list[tuple[int, int, int]] = []
        self._counts: dict[tuple[int, int, int], int] = {}
        self._hover_idx: int = -1
        self.setFixedHeight(16)
        self.setMouseTracking(True)

    def set_data(
        self,
        colors: list[tuple[int, int, int]],
        counts: dict[tuple[int, int, int], int] | None = None,
    ) -> None:
        self._colors = list(colors)
        self._counts = dict(counts) if counts else {}
        self._hover_idx = -1
        self.update()

    def _idx_at(self, x: float) -> int:
        n = len(self._colors)
        if n <= 0:
            return -1
        inner_w = max(1.0, self.width() - 2.0)
        idx = int(((x - 1.0) / inner_w) * n)
        return max(0, min(n - 1, idx))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._idx_at(event.position().x())
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        if 0 <= idx < len(self._colors):
            rgb = self._colors[idx]
            hex_str = f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
            cnt = self._counts.get(rgb)
            tip = f"{hex_str}  ·  {cnt:,}획" if cnt is not None else f"{hex_str}  ({idx + 1}/{len(self._colors)})"
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(outer.adjusted(0.5, 0.5, -0.5, -0.5), 3.5, 3.5)

        if not self._colors:
            painter.setPen(QPen(QColor(COLORS["border"]), 1.0))
            painter.setBrush(QColor(COLORS["bg_recessed"]))
            painter.drawRoundedRect(outer, 4.0, 4.0)
            painter.end()
            return

        painter.save()
        painter.setClipPath(clip)
        n = len(self._colors)
        inner_w = self.width() - 2.0
        seg_w = inner_w / n
        for i, (r, g, b) in enumerate(self._colors):
            x0 = 1.0 + i * seg_w
            w = (1.0 + (i + 1) * seg_w) - x0 + 0.5
            painter.fillRect(QRectF(x0, 1.0, w, self.height() - 2.0), QColor(r, g, b))
        if 0 <= self._hover_idx < n:
            x0 = 1.0 + self._hover_idx * seg_w
            painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(x0, 1.5, max(2.0, seg_w), self.height() - 3.0))
        painter.restore()

        painter.setPen(QPen(QColor(COLORS["border_hover"]), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(outer, 4.0, 4.0)
        painter.end()


class PaletteStrip(QWidget):
    """Active quantized palette summary header + 14px interactive color swatch bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(5)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        title = QLabel("활성 팔레트", self)
        title.setFont(make_ui_font(11))
        title.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(title)
        row.addStretch(1)

        self._count_lbl = QLabel("0색", self)
        self._count_lbl.setFont(make_mono_font(11))
        self._count_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        row.addWidget(self._count_lbl)
        layout.addLayout(row)

        self._bar = _SwatchBar(self)
        layout.addWidget(self._bar)

    def set_palette(
        self,
        colors: list[tuple[int, int, int]],
        stroke_counts: dict[tuple[int, int, int], int] | None = None,
    ) -> None:
        self._bar.set_data(colors, stroke_counts)
        self._count_lbl.setText(f"{len(colors)}색")
        self._count_lbl.setStyleSheet(
            f"color: {COLORS['text_primary'] if colors else COLORS['text_muted']};"
        )
