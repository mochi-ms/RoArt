"""Main 3-zone studio workstation window for RoArt (간편 모드 + 전문가 설정)."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from roart.app_icon import AppSettings, AppSettingsStore, create_custom_icon_shortcut
from roart.library import LibraryItem, LibraryStore, compute_capture_bbox
from roart.recorder import RecordingResult, WhiteboardVideoRecorder, compute_recording_bbox
from roart.models import (
    PaintPlan,
    RenderConfig,
    RenderStats,
    StyleConfig,
    TIMING_PRESETS,
    TimingProfile,
    WhiteboardProfile,
)
from roart.profiles import ProfileStore, default_generic_profile, default_podiums_profile
from roart.ui.icons import load_app_icon, load_brand_pixmap, svg_icon, svg_pixmap
from roart.ui.theme import COLORS, make_mono_font, make_ui_font
from roart.ui.widgets.calibrator_overlay import CalibrationMode, CalibratorOverlay
from roart.ui.widgets.canvas_view import CanvasView
from roart.ui.widgets.controls import (
    PaletteStrip,
    SectionHeader,
    SegmentedControl,
    StudioSlider,
    ToggleRow,
)
from roart.ui.widgets.library_panel import LibraryPanel
from roart.ui.widgets.mini_hud import MiniHUD


def _format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "00:00"
    total = int(round(seconds))
    m, s = divmod(total, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def generate_studio_sample_image(size: int = 512) -> np.ndarray:
    """Generate a rich alpine twilight landscape artwork for immediate studio preview."""
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1, w - 1)
    ny = yy / max(1, h - 1)

    horizon = 0.60
    img = np.zeros((h, w, 3), dtype=np.float32)

    sky_t = np.clip(ny / horizon, 0.0, 1.0)
    c_top = np.array([24.0, 36.0, 64.0], dtype=np.float32)
    c_mid = np.array([154.0, 74.0, 96.0], dtype=np.float32)
    c_hor = np.array([242.0, 178.0, 102.0], dtype=np.float32)
    lo = np.clip(sky_t * 2.0, 0.0, 1.0)[:, :, None]
    hi = np.clip((sky_t - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
    sky = np.where(sky_t[:, :, None] < 0.5, c_top * (1.0 - lo) + c_mid * lo, c_mid * (1.0 - hi) + c_hor * hi)
    img[:] = sky

    sun_x, sun_y = 0.66, 0.34
    dist = np.sqrt((nx - sun_x) ** 2 + (ny - sun_y) ** 2)
    halo = np.exp(-((dist / 0.22) ** 2))[:, :, None]
    img = np.clip(img + halo * np.array([45.0, 26.0, 8.0], dtype=np.float32), 0, 255)
    img[dist < 0.068] = np.array([254.0, 240.0, 206.0], dtype=np.float32)

    cloud_wave = 0.22 + 0.025 * np.sin(nx * 10.0) + 0.014 * np.cos(nx * 23.0)
    cloud_band = np.exp(-(((ny - cloud_wave) / 0.032) ** 2)) * np.clip(1.0 - np.abs(nx - 0.34) * 2.2, 0.0, 1.0)
    img = img * (1.0 - cloud_band[:, :, None] * 0.55) + np.array([246.0, 198.0, 162.0]) * (cloud_band[:, :, None] * 0.55)

    ridge_far = (
        0.50
        - 0.14 * np.exp(-(((nx - 0.26) / 0.17) ** 2))
        - 0.19 * np.exp(-(((nx - 0.54) / 0.19) ** 2))
        - 0.11 * np.exp(-(((nx - 0.84) / 0.16) ** 2))
        + 0.014 * np.sin(nx * 36.0)
    )
    far_mask = (ny >= ridge_far) & (ny <= horizon)
    slope = np.gradient(ridge_far[0])
    lit = np.broadcast_to((slope > 0).astype(np.float32)[None, :], (h, w))
    far_col = np.where(
        lit[:, :, None] > 0.5,
        np.array([106.0, 86.0, 118.0], dtype=np.float32),
        np.array([58.0, 52.0, 84.0], dtype=np.float32),
    )
    img = np.where(far_mask[:, :, None], far_col, img)

    ridge_mid = (
        0.58
        - 0.21 * np.exp(-(((nx - 0.35) / 0.15) ** 2))
        - 0.16 * np.exp(-(((nx - 0.78) / 0.18) ** 2))
        + 0.012 * np.cos(nx * 44.0)
    )
    mid_mask = (ny >= ridge_mid) & (ny <= horizon)
    slope_m = np.gradient(ridge_mid[0])
    lit_m = np.broadcast_to((slope_m > 0).astype(np.float32)[None, :], (h, w))
    mid_col = np.where(
        lit_m[:, :, None] > 0.5,
        np.array([72.0, 68.0, 96.0], dtype=np.float32),
        np.array([34.0, 38.0, 62.0], dtype=np.float32),
    )
    snow_mask = mid_mask & ((ny - ridge_mid) < 0.042) & (ny < 0.45)
    img = np.where(mid_mask[:, :, None], mid_col, img)
    img[snow_mask] = np.array([234.0, 224.0, 226.0], dtype=np.float32)

    lake_rows = np.where(ny[:, 0] > horizon)[0]
    for y in lake_rows:
        dy = (y / h) - horizon
        src_y = int(np.clip((horizon - dy * 1.15) * h, 0, h - 1))
        ripple = int(round(2.5 * np.sin(dy * 95.0)))
        ref = np.roll(img[src_y], ripple, axis=0)
        tint = np.array([22.0, 38.0, 58.0], dtype=np.float32)
        blend = np.clip(0.28 + dy * 0.95, 0.0, 0.72)
        img[y] = ref * (1.0 - blend) + tint * blend

    shimmer = (
        (ny > horizon)
        & (np.abs(nx - sun_x) < (0.04 + (ny - horizon) * 0.12))
        & (np.sin(ny * 170.0 + nx * 18.0) > 0.35)
    )
    img[shimmer] = img[shimmer] * 0.45 + np.array([250.0, 206.0, 128.0]) * 0.55

    bank_l = 0.74 + 0.14 * np.clip((nx - 0.02) / 0.36, 0.0, 1.0) ** 1.4 - 0.025 * np.abs(np.sin(nx * 95.0))
    bank_r = 0.76 + 0.14 * np.clip((0.98 - nx) / 0.34, 0.0, 1.0) ** 1.4 - 0.022 * np.abs(np.cos(nx * 88.0))
    fg_mask = ((nx < 0.40) & (ny >= bank_l)) | ((nx > 0.62) & (ny >= bank_r))
    img[fg_mask] = np.array([18.0, 26.0, 34.0], dtype=np.float32)

    return np.ascontiguousarray(np.clip(np.round(img), 0, 255).astype(np.uint8))


def _load_image_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, im).convert("RGB")
        return np.ascontiguousarray(np.array(comp, dtype=np.uint8))


class _StudioComboBox(QComboBox):
    """Flat studio combo box painting a crisp 1.5px monochrome chevron_down SVG."""

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        p = QPainter(self)
        pm = svg_pixmap("chevron_down", "#9097A6", 13)
        x = self.width() - 20
        y = (self.height() - 13) // 2
        p.drawPixmap(x, y, pm)
        p.end()


class _StatusIndicator(QWidget):
    """Minimal status dot + concise studio label."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dot_color = QColor(COLORS["status_ready"])
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(6)

        self._dot = QWidget(self)
        self._dot.setFixedSize(8, 8)
        self._dot.paintEvent = self._paint_dot  # type: ignore[method-assign]
        row.addWidget(self._dot)

        self._text = QLabel("준비됨", self)
        self._text.setFont(make_ui_font(11, QFont.Weight.Medium))
        self._text.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(self._text)

    def _paint_dot(self, event) -> None:
        p = QPainter(self._dot)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._dot_color)
        p.drawEllipse(QRectF(0.5, 0.5, 7.0, 7.0))
        p.end()

    def set_status(self, state: str, text: str) -> None:
        palette = {
            "ready": COLORS["status_ready"],
            "busy": COLORS["accent"],
            "drawing": COLORS["accent"],
            "paused": COLORS["status_paused"],
            "error": COLORS["status_danger"],
        }
        self._dot_color = QColor(palette.get(state, COLORS["text_muted"]))
        self._text.setText(text)
        self._text.adjustSize()
        self.updateGeometry()
        self._dot.update()


class _InspectorTabBar(QWidget):
    """Clean 2-tab flat underline switcher (간편 모드 | 전문가 설정)."""

    current_changed = Signal(int)

    def __init__(self, labels: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels = list(labels)
        self._current = 0
        self._hover = -1
        self.setFixedHeight(38)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._font_normal = make_ui_font(12, QFont.Weight.Medium)
        self._font_active = make_ui_font(12, QFont.Weight.DemiBold)

    def current_index(self) -> int:
        return self._current

    def set_current_index(self, idx: int) -> None:
        if 0 <= idx < len(self._labels) and idx != self._current:
            self._current = idx
            self.update()
            self.current_changed.emit(idx)

    def _idx_at(self, x: float) -> int:
        n = max(1, len(self._labels))
        return max(0, min(n - 1, int(x / (self.width() / n))))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._idx_at(event.position().x())
        if idx != self._hover:
            self._hover = idx
            self.update()

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if self._hover != -1:
            self._hover = -1
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_current_index(self._idx_at(event.position().x()))

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        p.fillRect(self.rect(), QColor(COLORS["bg_panel"]))

        p.setPen(QPen(QColor(COLORS["border"]), 1.0))
        p.drawLine(0, int(h) - 1, int(w), int(h) - 1)

        n = len(self._labels)
        if n == 0:
            p.end()
            return
        tab_w = w / n
        for idx, text in enumerate(self._labels):
            rect = QRectF(idx * tab_w, 0.0, tab_w, h - 2.0)
            if idx == self._current:
                p.setFont(self._font_active)
                p.setPen(QColor(COLORS["text_primary"]))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                p.fillRect(QRectF(idx * tab_w + 18.0, h - 2.0, tab_w - 36.0, 2.0), QColor(COLORS["accent"]))
            else:
                p.setFont(self._font_normal)
                col = "#C4CBD8" if idx == self._hover else COLORS["text_secondary"]
                p.setPen(QColor(col))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class _RenderWorker(QThread):
    """Background worker generating PaintPlan without blocking the UI thread."""

    plan_ready = Signal(int, object)  # job_id, PaintPlan
    plan_failed = Signal(int, str)

    def __init__(
        self,
        job_id: int,
        image_rgb: np.ndarray,
        style_cfg: StyleConfig,
        render_cfg: RenderConfig,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._job_id = job_id
        self._image_rgb = image_rgb
        self._style_cfg = deepcopy(style_cfg)
        self._render_cfg = deepcopy(render_cfg)
        self._profile = deepcopy(profile)
        self._timing = deepcopy(timing)

    def run(self) -> None:
        try:
            plan = self._compute_plan()
            self.plan_ready.emit(self._job_id, plan)
        except Exception as exc:
            self.plan_failed.emit(self._job_id, str(exc))

    def _compute_plan(self) -> PaintPlan:
        try:
            from roart.engine import build_paint_plan  # type: ignore

            return build_paint_plan(
                source_rgb=self._image_rgb,
                style_cfg=self._style_cfg,
                render_cfg=self._render_cfg,
                profile=self._profile,
                timing=self._timing,
            )
        except ImportError:
            res = self._render_cfg.canvas_res
            pil = Image.fromarray(self._image_rgb).resize((res, res), Image.Resampling.LANCZOS)
            styled = np.ascontiguousarray(np.array(pil, dtype=np.uint8))
            quant = Image.fromarray(styled).quantize(colors=min(32, self._render_cfg.num_colors))
            pal_raw = quant.getpalette() or []
            palette = [
                (int(pal_raw[i]), int(pal_raw[i + 1]), int(pal_raw[i + 2]))
                for i in range(0, min(len(pal_raw), 3 * 24), 3)
            ]
            bg = palette[0] if palette else (255, 255, 255)
            stats = RenderStats(0, 0, len(palette), 0, 0, 0.0, 1.0, 40.0, 0.0)
            return PaintPlan([], palette, bg, styled, styled.copy(), stats, res)


class _ExecutionWorker(QThread):
    """Background worker executing DrawingExecutor plan or diagnostic test strokes."""

    progress_updated = Signal(object)
    finished_ok = Signal(str, str, int, float)  # state, message, stroke_count, elapsed_s
    failed = Signal(str)

    def __init__(
        self,
        profile: WhiteboardProfile,
        timing: TimingProfile,
        plan: PaintPlan | None = None,
        diagnostic_only: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._profile = deepcopy(profile)
        self._timing = deepcopy(timing)
        self._plan = plan
        self._diagnostic_only = diagnostic_only
        self._executor: Any = None

    def toggle_pause(self) -> bool:
        ex = self._executor
        if ex is None:
            return False
        ex.toggle_pause()
        return bool(ex.is_paused)

    def request_stop(self) -> None:
        ex = self._executor
        if ex is not None:
            ex.stop()

    def run(self) -> None:
        try:
            from roart.automation import DrawingExecutor  # type: ignore
        except Exception as exc:
            self.failed.emit(f"자동화 모듈을 불러올 수 없습니다: {exc}")
            return

        try:
            self._executor = DrawingExecutor()
            if self._diagnostic_only:
                res = self._executor.run_timing_diagnostic(
                    profile=self._profile,
                    timing=self._timing,
                    on_progress=self._emit_progress,
                    countdown_s=2.0,
                )
            else:
                if self._plan is None or not self._plan.strokes:
                    self.failed.emit("실행할 드로잉 플랜이 없습니다")
                    return
                res = self._executor.execute(
                    plan=self._plan,
                    profile=self._profile,
                    timing=self._timing,
                    on_progress=self._emit_progress,
                    countdown_s=3.0,
                )

            state = getattr(res, "state", "finished")
            msg = getattr(res, "message", "")
            s_cnt = int(getattr(res, "stroke_index", 0) or getattr(res, "total_strokes", 0))
            el_s = float(getattr(res, "elapsed_s", 0.0))
            if state == "error":
                self.failed.emit(msg or "실행 중 오류가 발생했습니다")
            elif state == "stopped":
                self.finished_ok.emit("stopped", msg or "사용자에 의해 중단되었습니다", s_cnt, el_s)
            else:
                default_msg = "테스트 획 진단이 완료되었습니다" if self._diagnostic_only else "드로잉이 완료되었습니다"
                self.finished_ok.emit("finished", msg or default_msg, s_cnt, el_s)
        except Exception as exc:
            self.failed.emit(str(exc))

    def _emit_progress(self, progress: Any) -> None:
        self.progress_updated.emit(progress)


class MainWindow(QMainWindow):
    """RoArt 3-zone desktop studio workstation with Easy Mode + Expert Settings."""

    _hotkey_pause_sig = Signal()
    _hotkey_stop_sig = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RoArt Studio")
        self.setWindowIcon(load_app_icon())
        self.resize(1240, 800)
        self.setMinimumSize(1020, 680)

        # Persistent profiles, library store, app preferences & active configurations
        self._store = ProfileStore()
        self._profiles, self._active_profile_name, self._timing = self._store.load_all()
        self._library = LibraryStore()
        self._app_settings_store = AppSettingsStore()
        self._app_settings: AppSettings = self._app_settings_store.load()
        self._exec_was_diagnostic: bool = False
        self._recorder: WhiteboardVideoRecorder | None = None
        self._record_session_id: int = 0
        prof = self.active_profile()

        self._style_cfg = StyleConfig()  # fit_mode="contain", style_mode="original"
        self._render_cfg = RenderConfig.from_preset(
            "balanced",
            engine_mode="precision_rle",
            min_brush_frac=prof.brush_min_diameter_frac,
        )
        self._render_cfg.use_bucket_bg = prof.use_bucket_bg
        self._render_cfg.respect_safe_zones = prof.use_safe_zones
        if prof.draw_rect is not None:
            self._render_cfg.safe_inset_frame = False

        self._source_image: np.ndarray | None = None
        self._source_name: str = ""
        self._plan: PaintPlan | None = None
        self._syncing_controls: bool = False

        # Background workers
        self._render_job_id: int = 0
        self._render_worker: _RenderWorker | None = None
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(140)
        self._debounce.timeout.connect(self._start_render_job)

        self._exec_worker: _ExecutionWorker | None = None
        self._hotkey_monitor: Any = None
        self._mini_hud = MiniHUD()
        self._mini_hud.pause_toggled.connect(self._toggle_execution_pause)
        self._mini_hud.stop_requested.connect(self._stop_execution)
        self._calibrator: CalibratorOverlay | None = None
        self._pending_cal_mode: CalibrationMode = "quick_area"

        self._hotkey_pause_sig.connect(self._toggle_execution_pause)
        self._hotkey_stop_sig.connect(self._stop_execution)

        self._build_ui()
        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._update_action_states()
        self._canvas.setFocus()

    def active_profile(self) -> WhiteboardProfile:
        return self._profiles[self._active_profile_name]

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Zone 1: Compact 44px Header Bar
        root.addWidget(self._build_top_bar())

        # Zone 2: Left 304px 2-Tab Inspector + Dominant Center Viewport
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._build_left_inspector())

        self._canvas = CanvasView(self)
        self._canvas.image_dropped.connect(self.load_image_file)
        self._canvas.open_requested.connect(self._open_image_dialog)
        self._canvas.sample_requested.connect(self.load_sample_image)
        body.addWidget(self._canvas, 1)

        root.addLayout(body, 1)

        # Zone 3: Crisp 28px Bottom Telemetry Bar
        root.addWidget(self._build_bottom_bar())

    def _build_top_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("TopBar")
        bar.setFixedHeight(44)

        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(8)

        # Clickable 20x20 brand mark (lets user change program photo/icon directly) + RoArt wordmark
        self._brand_mark = QLabel(bar)
        self._brand_mark.setFixedSize(22, 22)
        self._brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._brand_mark.setPixmap(load_brand_pixmap(20))
        self._brand_mark.setCursor(Qt.CursorShape.PointingHandCursor)
        self._brand_mark.setToolTip("클릭하여 프로그램 사진(아이콘) 변경")
        self._brand_mark.mousePressEvent = lambda _e: self._change_app_photo()  # type: ignore[method-assign]
        row.addWidget(self._brand_mark)

        wordmark = QLabel("RoArt", bar)
        wordmark.setFont(make_ui_font(13, QFont.Weight.DemiBold))
        wordmark.setStyleSheet(f"color: {COLORS['text_primary']}; letter-spacing: 0.4px;")
        row.addWidget(wordmark)

        row.addWidget(self._make_vdivider(bar, 18))

        self._combo_profile = _StudioComboBox(bar)
        self._combo_profile.setMinimumWidth(180)
        self._combo_profile.setMaximumWidth(216)
        self._combo_profile.currentTextChanged.connect(self._on_profile_selected)
        row.addWidget(self._combo_profile)

        self._btn_detect = QPushButton("자동 감지", bar)
        self._btn_detect.setProperty("variant", "subtle")
        self._btn_detect.setIcon(svg_icon("scan", "#C9CFD9", 14))
        self._btn_detect.setIconSize(QSize(14, 14))
        self._btn_detect.setToolTip("화면에서 Roblox Podiums 화이트보드 UI 자동 감지")
        self._btn_detect.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_detect.clicked.connect(self._run_auto_detect)
        row.addWidget(self._btn_detect)

        self._btn_quick_area = QPushButton("영역 드래그", bar)
        self._btn_quick_area.setProperty("variant", "subtle")
        self._btn_quick_area.setIcon(svg_icon("fit", "#C9CFD9", 14))
        self._btn_quick_area.setIconSize(QSize(14, 14))
        self._btn_quick_area.setToolTip("1단계 빠른 설정: 그림 그릴 흰색 빈 공간만 드래그")
        self._btn_quick_area.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_quick_area.clicked.connect(lambda: self._open_calibrator("quick_area"))
        row.addWidget(self._btn_quick_area)

        self._btn_calibrate = QPushButton("버튼 매핑", bar)
        self._btn_calibrate.setProperty("variant", "subtle")
        self._btn_calibrate.setIcon(svg_icon("crosshair", "#C9CFD9", 14))
        self._btn_calibrate.setIconSize(QSize(14, 14))
        self._btn_calibrate.setToolTip("6단계 정밀 설정: 그릴 영역·HSV·명도 바·슬라이더·연필 위치 직접 지정")
        self._btn_calibrate.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_calibrate.clicked.connect(lambda: self._open_calibrator("full"))
        row.addWidget(self._btn_calibrate)

        row.addStretch(1)

        self._status_ind = _StatusIndicator(bar)
        row.addWidget(self._status_ind)

        row.addWidget(self._make_vdivider(bar, 18))

        self._btn_test = QPushButton("테스트 획", bar)
        self._btn_test.setProperty("variant", "subtle")
        self._btn_test.setIcon(svg_icon("brush", "#C9CFD9", 14))
        self._btn_test.setIconSize(QSize(14, 14))
        self._btn_test.setToolTip("현재 프로필 좌표와 빗금 방지 타이밍을 5회 테스트 획으로 점검")
        self._btn_test.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_test.clicked.connect(self._run_test_strokes)
        row.addWidget(self._btn_test)

        self._btn_start = QPushButton("그리기 시작", bar)
        self._btn_start.setProperty("variant", "primary")
        self._btn_start.setIcon(svg_icon("play", "#FFFFFF", 13))
        self._btn_start.setIconSize(QSize(13, 13))
        self._btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_start.clicked.connect(self._start_execution)
        row.addWidget(self._btn_start)

        return bar

    def _build_left_inspector(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("LeftInspector")
        panel.setFixedWidth(304)

        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)

        self._tab_bar = _InspectorTabBar(["간편 모드", "라이브러리", "전문가 설정"], parent=panel)
        col.addWidget(self._tab_bar)

        self._library_panel = LibraryPanel(self._library)
        self._library_panel.item_load_requested.connect(self._load_library_item)
        self._library_panel.save_current_requested.connect(self._save_current_to_library)
        self._library_panel.manual_capture_requested.connect(self._manual_capture_whiteboard)
        self._library_panel.status_message.connect(self._flash_telemetry)

        self._stack = QStackedWidget(panel)
        self._stack.addWidget(self._wrap_scroll(self._build_tab_easy()))
        self._stack.addWidget(self._wrap_scroll(self._library_panel))
        self._stack.addWidget(self._wrap_scroll(self._build_tab_expert()))
        col.addWidget(self._stack, 1)

        self._tab_bar.current_changed.connect(self._stack.setCurrentIndex)
        return panel

    @staticmethod
    def _wrap_scroll(content: QWidget) -> QScrollArea:
        content.setMinimumWidth(0)
        content.setMaximumWidth(298)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    # ------------------------------------------------------------------
    # Tab 1: 간편 모드 (Easy Mode)
    # ------------------------------------------------------------------
    def _build_tab_easy(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 4, 14, 14)
        lay.setSpacing(7)

        # 1. 사진 선택
        lay.addWidget(SectionHeader("1. 사진 선택", page))

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        btn_open = QPushButton("이미지 열기", page)
        btn_open.setProperty("variant", "subtle")
        btn_open.setIcon(svg_icon("upload", "#D4D8E1", 14))
        btn_open.setIconSize(QSize(14, 14))
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.clicked.connect(self._open_image_dialog)
        btn_row.addWidget(btn_open, 1)

        btn_sample = QPushButton("샘플", page)
        btn_sample.setProperty("variant", "ghost")
        btn_sample.setIcon(svg_icon("image", "#9097A6", 13))
        btn_sample.setIconSize(QSize(13, 13))
        btn_sample.setToolTip("내장 테스트 이미지 불러오기")
        btn_sample.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_sample.clicked.connect(self.load_sample_image)
        btn_row.addWidget(btn_sample)
        lay.addLayout(btn_row)

        file_box = QFrame(page)
        file_box.setObjectName("InfoBox")
        file_box.setFixedHeight(28)
        fb_row = QHBoxLayout(file_box)
        fb_row.setContentsMargins(9, 0, 9, 0)
        self._file_lbl = QLabel("이미지 없음", file_box)
        self._file_lbl.setFont(make_mono_font(10))
        self._file_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        self._file_lbl.setMinimumWidth(0)
        self._file_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fb_row.addWidget(self._file_lbl)
        lay.addWidget(file_box)

        self._seg_fit_easy = SegmentedControl(
            [("contain", "맞춤"), ("cover", "채우기")],
            parent=page,
        )
        self._seg_fit_easy.changed.connect(self._on_easy_fit_changed)
        lay.addWidget(self._seg_fit_easy)

        self._seg_style_easy = SegmentedControl(
            [("original", "원본"), ("anime", "애니"), ("oil", "유화"), ("sketch", "스케치")],
            parent=page,
        )
        self._seg_style_easy.changed.connect(self._on_easy_style_changed)
        lay.addWidget(self._seg_style_easy)

        # 2. 화질 · 속도
        lay.addWidget(SectionHeader("2. 화질 · 속도", page))

        self._seg_quality_easy = SegmentedControl(
            [("fast", "빠름"), ("balanced", "추천 고퀄"), ("ultra", "초고퀄")],
            parent=page,
        )
        self._seg_quality_easy.changed.connect(self._on_quality_preset_changed)
        lay.addWidget(self._seg_quality_easy)

        self._seg_engine_easy = SegmentedControl(
            [
                ("precision_rle", "정밀 고화질"),
                ("painterly", "회화"),
                ("vector_anime", "애니선화"),
                ("fast_sketch", "스케치"),
            ],
            parent=page,
        )
        self._seg_engine_easy.changed.connect(self._on_easy_engine_changed)
        lay.addWidget(self._seg_engine_easy)

        self._seg_order_easy = SegmentedControl(
            [("artist", "자연스러운 화가 순서"), ("fast", "최속 순서")],
            parent=page,
        )
        self._seg_order_easy.changed.connect(self._on_drawing_order_changed)
        lay.addWidget(self._seg_order_easy)

        # 3. 안전 · 그릴 영역
        lay.addWidget(SectionHeader("3. 안전 · 그릴 영역", page))

        self._tog_safe_inset = ToggleRow(
            "버튼 안 닿게 안쪽 자동 배치",
            checked=True,
            subtitle="상단 버튼·슬라이더·도구바를 피해 안쪽에 맞춤",
            parent=page,
        )
        self._tog_safe_inset.toggled.connect(self._on_safe_inset_toggled)
        lay.addWidget(self._tog_safe_inset)

        self._tog_live_feedback = ToggleRow(
            "실시간 색상·브러시 자동 보정",
            checked=True,
            subtitle="화면 픽셀을 확인해 색상과 굵기 오차를 보정",
            parent=page,
        )
        self._tog_live_feedback.toggled.connect(self._on_live_feedback_toggled)
        lay.addWidget(self._tog_live_feedback)

        self._tog_auto_capture_easy = ToggleRow(
            "완료 시 비율 맞춤 자동 스샷",
            checked=self._app_settings.auto_capture_enabled,
            subtitle="그림 종료 후 버튼 제외 비율 그대로 라이브러리에 저장",
            parent=page,
        )
        self._tog_auto_capture_easy.toggled.connect(self._on_auto_capture_toggled)
        lay.addWidget(self._tog_auto_capture_easy)

        self._tog_auto_record_easy = ToggleRow(
            "그리기 중 자동 영상 녹화",
            checked=self._app_settings.auto_record_enabled,
            subtitle="화이트보드·브러시·색상창 전체를 MP4로 자동 녹화",
            parent=page,
        )
        self._tog_auto_record_easy.toggled.connect(self._on_auto_record_toggled)
        lay.addWidget(self._tog_auto_record_easy)

        # Custom draw_rect active status strip (shown only when profile.draw_rect is set)
        self._draw_rect_bar = QFrame(page)
        self._draw_rect_bar.setObjectName("DrawRectBar")
        self._draw_rect_bar.setStyleSheet(
            """
            QFrame#DrawRectBar {
                background-color: #131F18;
                border: 1px solid #244733;
                border-radius: 5px;
            }
            """
        )
        dr_row = QHBoxLayout(self._draw_rect_bar)
        dr_row.setContentsMargins(9, 4, 5, 4)
        dr_row.setSpacing(6)

        dr_icon = QLabel(self._draw_rect_bar)
        dr_icon.setPixmap(svg_pixmap("check", "#22C55E", 13))
        dr_row.addWidget(dr_icon)

        dr_lbl = QLabel("사용자 지정 영역 적용 중", self._draw_rect_bar)
        dr_lbl.setFont(make_ui_font(11, QFont.Weight.Medium))
        dr_lbl.setStyleSheet("color: #86EFAC;")
        dr_lbl.setMinimumWidth(0)
        dr_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        dr_row.addWidget(dr_lbl, 1)

        btn_clear_rect = QPushButton("초기화", self._draw_rect_bar)
        btn_clear_rect.setProperty("variant", "ghost")
        btn_clear_rect.setFixedHeight(22)
        btn_clear_rect.setStyleSheet(
            "QPushButton { color: #A7F3D0; font-size: 11px; padding: 0 6px; min-height: 22px; }"
            "QPushButton:hover { background-color: #1B3325; border-color: #2E5C42; color: #ECFDF5; }"
        )
        btn_clear_rect.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear_rect.clicked.connect(self._clear_custom_draw_rect)
        dr_row.addWidget(btn_clear_rect)
        lay.addWidget(self._draw_rect_bar)

        # Clean 1-line recessed guide card
        guide_box = QFrame(page)
        guide_box.setObjectName("InfoBox")
        gb_lay = QVBoxLayout(guide_box)
        gb_lay.setContentsMargins(9, 7, 9, 7)
        guide_lbl = QLabel(
            "Roblox 창을 최대화한 상태에서 '자동 감지' 또는 '영역 드래그'를 권장합니다.",
            guide_box,
        )
        guide_lbl.setFont(make_ui_font(10))
        guide_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        guide_lbl.setWordWrap(True)
        guide_lbl.setMinimumWidth(0)
        guide_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        gb_lay.addWidget(guide_lbl)
        lay.addWidget(guide_box)

        div = QFrame(page)
        div.setObjectName("HDivider")
        lay.addSpacing(2)
        lay.addWidget(div)
        self._palette_strip = PaletteStrip(page)
        lay.addWidget(self._palette_strip)

        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Tab 2: 전문가 설정 (Expert Settings)
    # ------------------------------------------------------------------
    def _build_tab_expert(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 4, 14, 18)
        lay.setSpacing(6)

        # Section A: 색감 미세 보정
        lay.addWidget(SectionHeader("색감 미세 보정", page))

        self._seg_fit_exp = SegmentedControl(
            [("contain", "맞춤"), ("cover", "채우기"), ("stretch", "늘리기")],
            parent=page,
        )
        self._seg_fit_exp.changed.connect(self._on_expert_fit_changed)
        lay.addWidget(self._seg_fit_exp)

        self._seg_style_exp = SegmentedControl(
            [
                ("original", "원본"),
                ("anime", "애니"),
                ("oil", "유화"),
                ("watercolor", "수채"),
                ("sketch", "스케치"),
            ],
            parent=page,
        )
        self._seg_style_exp.changed.connect(self._on_expert_style_changed)
        lay.addWidget(self._seg_style_exp)

        self._sl_strength = StudioSlider("스타일 강도", 0, 100, 60, step=5, suffix="%", parent=page)
        self._sl_brightness = StudioSlider("밝기", -40, 40, 0, step=1, suffix="", parent=page)
        self._sl_contrast = StudioSlider("대비", 0.60, 1.60, 1.04, step=0.02, decimals=2, parent=page)
        self._sl_saturation = StudioSlider("채도", 0.00, 2.00, 1.06, step=0.02, decimals=2, parent=page)
        self._sl_sharpness = StudioSlider("선명도", 0, 100, 25, step=5, suffix="%", parent=page)
        self._sl_lineart = StudioSlider("윤곽선 비중", 0, 100, 35, step=5, suffix="%", parent=page)

        for sl in (
            self._sl_strength,
            self._sl_brightness,
            self._sl_contrast,
            self._sl_saturation,
            self._sl_sharpness,
            self._sl_lineart,
        ):
            sl.value_changed.connect(self._on_style_slider_changed)
            lay.addWidget(sl)

        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        btn_reset_style = QPushButton("보정 초기화", page)
        btn_reset_style.setProperty("variant", "ghost")
        btn_reset_style.setIcon(svg_icon("refresh", "#9097A6", 12))
        btn_reset_style.setIconSize(QSize(12, 12))
        btn_reset_style.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset_style.clicked.connect(self._reset_style_config)
        reset_row.addWidget(btn_reset_style)
        lay.addLayout(reset_row)

        # Section B: 엔진 고급
        lay.addWidget(SectionHeader("엔진 고급", page))

        self._sl_colors = StudioSlider("팔레트 색상 수", 16, 140, 64, step=2, suffix="색", parent=page)
        self._sl_max_strokes = StudioSlider("최대 획 수", 400, 6000, 2400, step=100, suffix="획", parent=page)
        self._sl_detail_thr = StudioSlider("디테일 임계값", 2.0, 18.0, 6.0, step=0.5, decimals=1, parent=page)
        self._sl_edge_boost = StudioSlider("엣지 집중도", 0.50, 3.00, 1.65, step=0.05, decimals=2, suffix="x", parent=page)

        for sl in (self._sl_colors, self._sl_max_strokes, self._sl_detail_thr, self._sl_edge_boost):
            sl.value_changed.connect(self._on_engine_param_changed)
            lay.addWidget(sl)

        self._tog_bucket = ToggleRow(
            "페인트통 배경 채우기",
            checked=False,
            subtitle="배경 대표색을 페인트통으로 우선 채움",
            parent=page,
        )
        self._tog_safe = ToggleRow(
            "안전영역 회피",
            checked=True,
            subtitle="상단 버튼·슬라이더·도구바 영역 클릭 차단",
            parent=page,
        )
        self._tog_lineart_pass = ToggleRow(
            "마무리 윤곽선 패스",
            checked=False,
            subtitle="주요 경계선에 정밀 마무리 선 추가",
            parent=page,
        )
        self._tog_clean_light_bg = ToggleRow(
            "밝은 배경 자동 생략",
            checked=True,
            subtitle="연회색·미백 스튜디오 배경을 생략해 속도와 인물 디테일 강화",
            parent=page,
        )
        self._tog_under_sketch = ToggleRow(
            "밑그림 스케치 먼저 그리기",
            checked=True,
            subtitle="화가 순서 모드에서 얇은 펜으로 윤곽 밑그림을 먼저 잡은 뒤 채색",
            parent=page,
        )
        self._tog_human_pacing = ToggleRow(
            "사람처럼 속도·숨고르기 조절",
            checked=True,
            subtitle="부위 전환 시 짧은 멈춤과 눈·입·선화 세밀 속도 자동 조절",
            parent=page,
        )
        for tog in (
            self._tog_bucket,
            self._tog_safe,
            self._tog_lineart_pass,
            self._tog_clean_light_bg,
            self._tog_under_sketch,
        ):
            tog.toggled.connect(self._on_engine_param_changed)
            lay.addWidget(tog)
        self._tog_human_pacing.toggled.connect(self._on_human_pacing_toggled)
        lay.addWidget(self._tog_human_pacing)

        # Section C: 타이밍 · 프로필
        lay.addWidget(SectionHeader("타이밍 · 프로필", page))

        self._seg_timing = SegmentedControl(
            [("turbo", "터보"), ("balanced", "60fps"), ("safe", "초안전")],
            parent=page,
        )
        self._seg_timing.changed.connect(self._on_timing_preset_changed)
        lay.addWidget(self._seg_timing)

        self._seg_color_mode = SegmentedControl(
            [("hsv", "HSV 자동보정 (Podiums)"), ("hex", "헥스 복붙 (편집 가능 보드)")],
            parent=page,
        )
        self._seg_color_mode.changed.connect(self._on_target_param_changed)
        lay.addWidget(self._seg_color_mode)

        self._sl_after_up = StudioSlider(
            "MouseUp 대기",
            10,
            60,
            24,
            step=1,
            suffix=" ms",
            caption="20ms 이상 유지 시 Roblox 빗금·선 튐 현상 방지",
            parent=page,
        )
        self._sl_down_dwell = StudioSlider("MouseDown 유지", 6, 40, 18, step=1, suffix=" ms", parent=page)
        self._sl_drag_step = StudioSlider("드래그 간격", 2, 16, 6, step=1, suffix=" px", parent=page)
        self._sl_color_ms = StudioSlider("색상 전환", 40, 200, 95, step=5, suffix=" ms", parent=page)
        self._sl_min_brush = StudioSlider(
            "최소 브러시 비율",
            0.45,
            3.00,
            0.56,
            step=0.02,
            decimals=2,
            suffix=" %",
            caption="Podiums 3~60 브러시 실측 기본값 0.56%",
            parent=page,
        )

        for sl in (self._sl_after_up, self._sl_down_dwell, self._sl_drag_step, self._sl_color_ms):
            sl.value_changed.connect(self._on_timing_slider_changed)
            lay.addWidget(sl)

        self._sl_min_brush.value_changed.connect(self._on_min_brush_changed)
        lay.addWidget(self._sl_min_brush)

        lay.addWidget(SectionHeader("프로필 요약", page))
        summary_box = QFrame(page)
        summary_box.setObjectName("InfoBox")
        sb_lay = QVBoxLayout(summary_box)
        sb_lay.setContentsMargins(10, 8, 10, 8)
        sb_lay.setSpacing(4)

        self._lbl_prof_canvas = QLabel("", summary_box)
        self._lbl_prof_canvas.setFont(make_mono_font(10))
        self._lbl_prof_canvas.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._lbl_prof_canvas.setMinimumWidth(0)
        self._lbl_prof_canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        sb_lay.addWidget(self._lbl_prof_canvas)

        self._lbl_prof_draw_rect = QLabel("", summary_box)
        self._lbl_prof_draw_rect.setFont(make_mono_font(10))
        self._lbl_prof_draw_rect.setStyleSheet("color: #86EFAC;")
        self._lbl_prof_draw_rect.setMinimumWidth(0)
        self._lbl_prof_draw_rect.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        sb_lay.addWidget(self._lbl_prof_draw_rect)

        self._lbl_prof_zones = QLabel("", summary_box)
        self._lbl_prof_zones.setFont(make_mono_font(10))
        self._lbl_prof_zones.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._lbl_prof_zones.setMinimumWidth(0)
        self._lbl_prof_zones.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        sb_lay.addWidget(self._lbl_prof_zones)

        self._lbl_prof_brush = QLabel("", summary_box)
        self._lbl_prof_brush.setFont(make_mono_font(10))
        self._lbl_prof_brush.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._lbl_prof_brush.setMinimumWidth(0)
        self._lbl_prof_brush.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        sb_lay.addWidget(self._lbl_prof_brush)
        lay.addWidget(summary_box)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        btn_save = QPushButton("프로필 저장", page)
        btn_save.setProperty("variant", "subtle")
        btn_save.setIcon(svg_icon("save", "#D4D8E1", 13))
        btn_save.setIconSize(QSize(13, 13))
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._save_profiles)
        btn_row.addWidget(btn_save, 1)

        btn_restore = QPushButton("기본값 복원", page)
        btn_restore.setProperty("variant", "ghost")
        btn_restore.setIcon(svg_icon("refresh", "#9097A6", 13))
        btn_restore.setIconSize(QSize(13, 13))
        btn_restore.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_restore.clicked.connect(self._restore_default_profile)
        btn_row.addWidget(btn_restore)
        lay.addLayout(btn_row)

        # 앱 설정 · 자동 스샷 · 자동 녹화 · 프로그램 사진 변경
        lay.addWidget(SectionHeader("앱 설정 · 스샷 · 녹화 · 아이콘", page))

        self._tog_auto_capture_expert = ToggleRow(
            "완료 시 비율 맞춤 자동 스샷 저장",
            checked=self._app_settings.auto_capture_enabled,
            subtitle="그린 비율 그대로 잘라 라이브러리와 폴더에 자동 저장",
            parent=page,
        )
        self._tog_auto_capture_expert.toggled.connect(self._on_auto_capture_toggled)
        lay.addWidget(self._tog_auto_capture_expert)

        cap_dir_row = QHBoxLayout()
        cap_dir_row.setSpacing(6)
        btn_cap_dir = QPushButton("스샷 추가 폴더", page)
        btn_cap_dir.setProperty("variant", "subtle")
        btn_cap_dir.setIcon(svg_icon("folder", "#C9CFD9", 13))
        btn_cap_dir.setIconSize(QSize(13, 13))
        btn_cap_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cap_dir.clicked.connect(self._choose_capture_export_dir)
        cap_dir_row.addWidget(btn_cap_dir)

        self._lbl_cap_dir = QLabel(self._format_capture_dir_label(), page)
        self._lbl_cap_dir.setFont(make_mono_font(9))
        self._lbl_cap_dir.setStyleSheet(f"color: {COLORS['text_muted']};")
        self._lbl_cap_dir.setMinimumWidth(0)
        self._lbl_cap_dir.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        cap_dir_row.addWidget(self._lbl_cap_dir, 1)
        lay.addLayout(cap_dir_row)

        self._tog_auto_record_expert = ToggleRow(
            "그리기 중 자동 영상 녹화 (MP4)",
            checked=self._app_settings.auto_record_enabled,
            subtitle="캔버스·슬라이더·색상 피커 전체를 10fps MP4로 저장",
            parent=page,
        )
        self._tog_auto_record_expert.toggled.connect(self._on_auto_record_toggled)
        lay.addWidget(self._tog_auto_record_expert)

        rec_dir_row = QHBoxLayout()
        rec_dir_row.setSpacing(6)
        btn_rec_dir = QPushButton("녹화 추가 폴더", page)
        btn_rec_dir.setProperty("variant", "subtle")
        btn_rec_dir.setIcon(svg_icon("video", "#C9CFD9", 13))
        btn_rec_dir.setIconSize(QSize(13, 13))
        btn_rec_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rec_dir.clicked.connect(self._choose_record_export_dir)
        rec_dir_row.addWidget(btn_rec_dir)

        self._lbl_rec_dir = QLabel(self._format_record_dir_label(), page)
        self._lbl_rec_dir.setFont(make_mono_font(9))
        self._lbl_rec_dir.setStyleSheet(f"color: {COLORS['text_muted']};")
        self._lbl_rec_dir.setMinimumWidth(0)
        self._lbl_rec_dir.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        rec_dir_row.addWidget(self._lbl_rec_dir, 1)
        lay.addLayout(rec_dir_row)

        icon_row = QHBoxLayout()
        icon_row.setSpacing(6)
        btn_icon_change = QPushButton("프로그램 사진 변경", page)
        btn_icon_change.setProperty("variant", "subtle")
        btn_icon_change.setIcon(svg_icon("image", "#D4D8E1", 13))
        btn_icon_change.setIconSize(QSize(13, 13))
        btn_icon_change.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_icon_change.clicked.connect(self._change_app_photo)
        icon_row.addWidget(btn_icon_change, 1)

        btn_icon_reset = QPushButton("기본 복원", page)
        btn_icon_reset.setProperty("variant", "ghost")
        btn_icon_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_icon_reset.clicked.connect(self._reset_app_photo)
        icon_row.addWidget(btn_icon_reset)
        lay.addLayout(icon_row)

        btn_shortcut = QPushButton("바탕화면 커스텀 아이콘 바로가기 만들기", page)
        btn_shortcut.setProperty("variant", "ghost")
        btn_shortcut.setIcon(svg_icon("star", "#9097A6", 12))
        btn_shortcut.setIconSize(QSize(12, 12))
        btn_shortcut.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_shortcut.clicked.connect(self._create_desktop_icon_shortcut)
        lay.addWidget(btn_shortcut)

        lay.addStretch(1)
        return page

    def _build_bottom_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("BottomBar")
        bar.setFixedHeight(28)

        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(12)

        self._telemetry_lbl = QLabel("획 0  ·  색상 0  ·  유사도 —  ·  예상 시간 —", bar)
        self._telemetry_lbl.setFont(make_mono_font(11))
        self._telemetry_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(self._telemetry_lbl)

        row.addStretch(1)

        hotkeys_lbl = QLabel("F7 일시정지  ·  F8 긴급 중단", bar)
        hotkeys_lbl.setFont(make_ui_font(11))
        hotkeys_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        row.addWidget(hotkeys_lbl)

        return bar

    @staticmethod
    def _make_vdivider(parent: QWidget, height: int = 18) -> QFrame:
        div = QFrame(parent)
        div.setObjectName("VDivider")
        div.setFixedSize(1, height)
        return div

    # ------------------------------------------------------------------
    # State Sync
    # ------------------------------------------------------------------
    def _sync_all_controls_from_state(self) -> None:
        self._syncing_controls = True
        try:
            self._combo_profile.blockSignals(True)
            self._combo_profile.clear()
            for name in self._profiles:
                self._combo_profile.addItem(name)
            self._combo_profile.setCurrentText(self._active_profile_name)
            self._combo_profile.blockSignals(False)

            prof = self.active_profile()

            # Easy tab
            if self._style_cfg.fit_mode in ("contain", "cover"):
                self._seg_fit_easy.set_value(self._style_cfg.fit_mode)
            if self._style_cfg.style_mode in ("original", "anime", "oil", "sketch"):
                self._seg_style_easy.set_value(self._style_cfg.style_mode)

            easy_q = self._render_cfg.quality_preset
            if easy_q == "high":
                easy_q = "balanced"
            self._seg_quality_easy.set_value(easy_q)
            self._seg_engine_easy.set_value(self._render_cfg.engine_mode)
            self._seg_order_easy.set_value(self._render_cfg.drawing_order)
            self._tog_safe_inset.set_checked(self._render_cfg.safe_inset_frame)
            self._tog_live_feedback.set_checked(prof.verify_live_feedback)
            self._draw_rect_bar.setVisible(prof.draw_rect is not None)

            # Expert tab: style
            self._seg_fit_exp.set_value(self._style_cfg.fit_mode)
            self._seg_style_exp.set_value(self._style_cfg.style_mode)
            self._sl_strength.set_value(self._style_cfg.strength * 100.0)
            self._sl_brightness.set_value(self._style_cfg.brightness * 100.0)
            self._sl_contrast.set_value(self._style_cfg.contrast)
            self._sl_saturation.set_value(self._style_cfg.saturation)
            self._sl_sharpness.set_value(self._style_cfg.sharpness * 100.0)
            self._sl_lineart.set_value(self._style_cfg.lineart_weight * 100.0)

            # Expert tab: engine
            self._sl_colors.set_value(self._render_cfg.num_colors)
            self._sl_max_strokes.set_value(self._render_cfg.max_strokes)
            self._sl_detail_thr.set_value(self._render_cfg.detail_error_threshold)
            self._sl_edge_boost.set_value(self._render_cfg.edge_boost)
            self._tog_bucket.set_checked(self._render_cfg.use_bucket_bg)
            self._tog_safe.set_checked(self._render_cfg.respect_safe_zones)
            self._tog_lineart_pass.set_checked(self._render_cfg.add_lineart_pass)
            self._tog_clean_light_bg.set_checked(self._render_cfg.clean_light_bg)
            self._tog_under_sketch.set_checked(self._render_cfg.add_under_sketch)
            self._tog_human_pacing.set_checked(bool(getattr(self._timing, "human_pacing", True)))

            # Expert tab: timing & profile
            self._seg_color_mode.set_value(prof.color_mode)
            self._seg_timing.set_value(self._match_timing_preset(self._timing))
            self._sl_after_up.set_value(self._timing.after_up_ms)
            self._sl_down_dwell.set_value(self._timing.down_dwell_ms)
            self._sl_drag_step.set_value(self._timing.drag_step_px)
            self._sl_color_ms.set_value(self._timing.color_change_ms)
            self._sl_min_brush.set_value(prof.brush_min_diameter_frac * 100.0)

            self._canvas.set_safe_zones(
                prof.safe_zones,
                inset_frame=self._render_cfg.safe_inset_frame,
                custom_draw_area=(prof.draw_rect is not None),
            )
        finally:
            self._syncing_controls = False

    @staticmethod
    def _match_timing_preset(timing: TimingProfile) -> str:
        name = (timing.preset_name or "").lower()
        if "turbo" in name:
            return "turbo"
        if "safe" in name:
            return "safe"
        return "balanced"

    def _refresh_profile_summary(self) -> None:
        prof = self.active_profile()
        r = prof.canvas_rect
        self._lbl_prof_canvas.setText(f"캔버스    {r.x0:.3f}, {r.y0:.3f} - {r.x1:.3f}, {r.y1:.3f}")
        if prof.draw_rect is not None:
            dr = prof.draw_rect
            self._lbl_prof_draw_rect.setText(f"지정영역  {dr.x0:.3f}, {dr.y0:.3f} - {dr.x1:.3f}, {dr.y1:.3f}")
            self._lbl_prof_draw_rect.setVisible(True)
        else:
            self._lbl_prof_draw_rect.setVisible(False)
        enabled_zones = sum(1 for z in prof.safe_zones if z.enabled)
        self._lbl_prof_zones.setText(
            f"안전영역  {enabled_zones} / {len(prof.safe_zones)} 활성  ·  {prof.color_mode.upper()}"
        )
        self._lbl_prof_brush.setText(
            f"브러시    {prof.brush_min_diameter_frac * 100:.2f}% - "
            f"{prof.brush_max_diameter_frac * 100:.2f}% ({prof.brush_min_value}-{prof.brush_max_value})"
        )
        self._draw_rect_bar.setVisible(prof.draw_rect is not None)
        self._canvas.set_safe_zones(
            prof.safe_zones,
            inset_frame=self._render_cfg.safe_inset_frame,
            custom_draw_area=(prof.draw_rect is not None),
        )

    def _update_action_states(self) -> None:
        running = self._exec_worker is not None and self._exec_worker.isRunning()
        has_plan = self._plan is not None and len(self._plan.strokes) > 0
        self._btn_start.setEnabled((not running) and has_plan)
        self._btn_test.setEnabled(not running)
        self._btn_detect.setEnabled(not running)
        self._btn_quick_area.setEnabled(not running)
        self._btn_calibrate.setEnabled(not running)

    def _update_telemetry(self) -> None:
        if self._plan is None:
            self._telemetry_lbl.setText("획 0  ·  색상 0  ·  유사도 —  ·  예상 시간 —")
            return
        st = self._plan.stats
        est_sec = st.estimated_seconds
        try:
            from roart.engine import estimate_draw_time  # type: ignore

            prof = self.active_profile()
            rect_ref = prof.draw_rect if prof.draw_rect is not None else prof.canvas_rect
            canvas_px = max(320, int(round(rect_ref.width * (prof.monitor_width or 1920))))
            est_sec, _, _ = estimate_draw_time(self._plan.strokes, self._timing, canvas_px=canvas_px)
        except Exception:
            pass
        ssim_pct = max(0.0, min(100.0, st.ssim_score * 100.0))
        self._telemetry_lbl.setText(
            f"획 {st.stroke_count:,}  ·  색상 {st.color_count}  ·  "
            f"유사도 {ssim_pct:.1f}% ({st.psnr_db:.1f} dB)  ·  "
            f"예상 시간 {_format_duration(est_sec)}"
        )

    # ------------------------------------------------------------------
    # Image Loading
    # ------------------------------------------------------------------
    def _open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "이미지 열기",
            "",
            "이미지 파일 (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self.load_image_file(path)

    def load_image_file(self, path: str) -> None:
        try:
            rgb = _load_image_rgb(path)
        except Exception as exc:
            QMessageBox.warning(self, "이미지 로드 실패", f"이미지를 열 수 없습니다.\n{exc}")
            return
        self._source_image = rgb
        self._source_name = Path(path).name
        h, w = rgb.shape[:2]
        self._file_lbl.setText(f"{self._source_name}  ·  {w}x{h}")
        self._file_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._canvas.set_preview_image(rgb)
        self._canvas.reset_view()
        self._schedule_render(immediate=True)

    def load_sample_image(self) -> None:
        rgb = generate_studio_sample_image(512)
        self._source_image = rgb
        self._source_name = "studio_alpine_sample.png"
        self._file_lbl.setText("studio_alpine_sample.png  ·  512x512")
        self._file_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        self._canvas.set_preview_image(rgb)
        self._canvas.reset_view()
        self._schedule_render(immediate=True)

    # ------------------------------------------------------------------
    # Parameter Callbacks (Synchronized between Easy & Expert tabs)
    # ------------------------------------------------------------------
    def _on_easy_fit_changed(self, fit: str) -> None:
        if self._syncing_controls:
            return
        self._style_cfg.fit_mode = fit  # type: ignore[assignment]
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_expert_fit_changed(self, fit: str) -> None:
        if self._syncing_controls:
            return
        self._style_cfg.fit_mode = fit  # type: ignore[assignment]
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_easy_style_changed(self, style: str) -> None:
        if self._syncing_controls:
            return
        self._style_cfg.style_mode = style  # type: ignore[assignment]
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_expert_style_changed(self, style: str) -> None:
        if self._syncing_controls:
            return
        self._style_cfg.style_mode = style  # type: ignore[assignment]
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_style_slider_changed(self, *_args: Any) -> None:
        if self._syncing_controls:
            return
        self._style_cfg.strength = self._sl_strength.value() / 100.0
        self._style_cfg.brightness = self._sl_brightness.value() / 100.0
        self._style_cfg.contrast = self._sl_contrast.value()
        self._style_cfg.saturation = self._sl_saturation.value()
        self._style_cfg.sharpness = self._sl_sharpness.value() / 100.0
        self._style_cfg.lineart_weight = self._sl_lineart.value() / 100.0
        self._schedule_render()

    def _reset_style_config(self) -> None:
        self._style_cfg = StyleConfig(fit_mode=self._style_cfg.fit_mode)
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_quality_preset_changed(self, preset: str) -> None:
        if self._syncing_controls:
            return
        prof = self.active_profile()
        fresh = RenderConfig.from_preset(
            preset,  # type: ignore[arg-type]
            engine_mode=self._render_cfg.engine_mode,
            min_brush_frac=prof.brush_min_diameter_frac,
        )
        fresh.use_bucket_bg = self._render_cfg.use_bucket_bg
        fresh.respect_safe_zones = self._render_cfg.respect_safe_zones
        fresh.safe_inset_frame = self._render_cfg.safe_inset_frame
        fresh.add_lineart_pass = self._render_cfg.add_lineart_pass
        fresh.clean_light_bg = self._render_cfg.clean_light_bg
        fresh.drawing_order = self._render_cfg.drawing_order
        fresh.add_under_sketch = self._render_cfg.add_under_sketch
        self._render_cfg = fresh
        self._sync_all_controls_from_state()
        self._schedule_render()

    def _on_easy_engine_changed(self, engine: str) -> None:
        if self._syncing_controls:
            return
        self._render_cfg.engine_mode = engine  # type: ignore[assignment]
        self._schedule_render()

    def _on_drawing_order_changed(self, order: str) -> None:
        if self._syncing_controls:
            return
        self._render_cfg.drawing_order = order  # type: ignore[assignment]
        self._schedule_render()

    def _on_human_pacing_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self._timing.human_pacing = bool(checked)
        self._update_telemetry()

    def _on_safe_inset_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self._render_cfg.safe_inset_frame = bool(checked)
        self._refresh_profile_summary()
        self._schedule_render()

    def _on_live_feedback_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self.active_profile().verify_live_feedback = bool(checked)

    def _clear_custom_draw_rect(self) -> None:
        prof = self.active_profile()
        prof.draw_rect = None
        self._render_cfg.safe_inset_frame = True
        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._save_profiles_quietly()
        self._status_ind.set_status("ready", "기본 영역 복원됨")
        self._schedule_render()

    def _on_engine_param_changed(self, *_args: Any) -> None:
        if self._syncing_controls:
            return
        self._render_cfg.num_colors = int(round(self._sl_colors.value()))
        self._render_cfg.max_strokes = int(round(self._sl_max_strokes.value()))
        self._render_cfg.detail_error_threshold = float(self._sl_detail_thr.value())
        self._render_cfg.edge_boost = float(self._sl_edge_boost.value())
        self._render_cfg.use_bucket_bg = self._tog_bucket.is_checked()
        self._render_cfg.respect_safe_zones = self._tog_safe.is_checked()
        self._render_cfg.add_lineart_pass = self._tog_lineart_pass.is_checked()
        self._render_cfg.clean_light_bg = self._tog_clean_light_bg.is_checked()
        self._render_cfg.add_under_sketch = self._tog_under_sketch.is_checked()

        prof = self.active_profile()
        prof.use_bucket_bg = self._render_cfg.use_bucket_bg
        prof.use_safe_zones = self._render_cfg.respect_safe_zones
        self._refresh_profile_summary()
        self._schedule_render()

    def _on_timing_preset_changed(self, key: str) -> None:
        if self._syncing_controls:
            return
        preset = TIMING_PRESETS.get(key)
        if preset is not None:
            keep_pace = bool(getattr(self._timing, "human_pacing", True))
            self._timing = deepcopy(preset)
            self._timing.human_pacing = keep_pace
            self._sync_all_controls_from_state()
            self._update_telemetry()

    def _on_timing_slider_changed(self, *_args: Any) -> None:
        if self._syncing_controls:
            return
        self._timing.after_up_ms = float(self._sl_after_up.value())
        self._timing.down_dwell_ms = float(self._sl_down_dwell.value())
        self._timing.drag_step_px = float(self._sl_drag_step.value())
        self._timing.color_change_ms = float(self._sl_color_ms.value())
        self._update_telemetry()

    def _on_target_param_changed(self, *_args: Any) -> None:
        if self._syncing_controls:
            return
        self.active_profile().color_mode = self._seg_color_mode.value()  # type: ignore[assignment]
        self._refresh_profile_summary()

    def _on_min_brush_changed(self, val_pct: float) -> None:
        if self._syncing_controls:
            return
        prof = self.active_profile()
        prof.brush_min_diameter_frac = max(0.004, min(0.05, val_pct / 100.0))
        rebuilt = RenderConfig.from_preset(
            self._render_cfg.quality_preset,
            engine_mode=self._render_cfg.engine_mode,
            min_brush_frac=prof.brush_min_diameter_frac,
        )
        self._render_cfg.brush_tiers = rebuilt.brush_tiers
        self._refresh_profile_summary()
        self._schedule_render()

    # ------------------------------------------------------------------
    # Profiles, Auto-Detect & Dual-Mode Calibration
    # ------------------------------------------------------------------
    def _on_profile_selected(self, name: str) -> None:
        if self._syncing_controls or not name or name not in self._profiles:
            return
        self._active_profile_name = name
        prof = self.active_profile()
        self._render_cfg.use_bucket_bg = prof.use_bucket_bg
        self._render_cfg.respect_safe_zones = prof.use_safe_zones
        self._render_cfg.safe_inset_frame = prof.draw_rect is None
        rebuilt = RenderConfig.from_preset(
            self._render_cfg.quality_preset,
            engine_mode=self._render_cfg.engine_mode,
            min_brush_frac=prof.brush_min_diameter_frac,
        )
        self._render_cfg.brush_tiers = rebuilt.brush_tiers
        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._schedule_render()

    def _save_profiles_quietly(self) -> None:
        try:
            self._store.save_all(self._profiles, self._active_profile_name, self._timing)
        except Exception:
            pass

    def _save_profiles(self) -> None:
        try:
            self._store.save_all(self._profiles, self._active_profile_name, self._timing)
            self._status_ind.set_status("ready", "프로필 저장됨")
        except Exception as exc:
            QMessageBox.warning(self, "저장 실패", f"프로필 저장 중 오류가 발생했습니다.\n{exc}")

    def _restore_default_profile(self) -> None:
        if "Generic" in self._active_profile_name:
            fresh = default_generic_profile()
        else:
            fresh = default_podiums_profile()
        fresh.name = self._active_profile_name
        self._profiles[self._active_profile_name] = fresh
        self._timing = deepcopy(TIMING_PRESETS["balanced"])
        self._render_cfg.use_bucket_bg = fresh.use_bucket_bg
        self._render_cfg.respect_safe_zones = fresh.use_safe_zones
        self._render_cfg.safe_inset_frame = True
        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._save_profiles_quietly()
        self._status_ind.set_status("ready", "기본값 복원됨")
        self._schedule_render()

    def _run_auto_detect(self) -> None:
        self._status_ind.set_status("busy", "화면 감지 중")
        try:
            from roart.automation import capture_screen_rgb, detect_podiums_layout  # type: ignore

            self.hide()
            QTimer.singleShot(260, lambda: self._finish_auto_detect(capture_screen_rgb, detect_podiums_layout))
        except Exception as exc:
            self._status_ind.set_status("error", "감지 불가")
            QMessageBox.information(self, "자동 감지", f"자동 감지 모듈을 사용할 수 없습니다.\n{exc}")

    def _finish_auto_detect(self, capture_fn: Any, detect_fn: Any) -> None:
        try:
            shot = capture_fn()
            detected = detect_fn(shot)
        except Exception as exc:
            self.show()
            self.activateWindow()
            self._status_ind.set_status("error", "감지 실패")
            QMessageBox.warning(self, "자동 감지 오류", str(exc))
            return

        self.show()
        self.activateWindow()
        if detected is None:
            self._status_ind.set_status("ready", "보드 미감지")
            QMessageBox.information(
                self,
                "화이트보드 미감지",
                "화면에서 Roblox Podiums 화이트보드를 찾지 못했습니다.\n"
                "화이트보드가 보이는 상태에서 다시 시도하거나 '영역 드래그'를 사용하세요.",
            )
            return

        self._profiles[detected.name] = detected
        self._active_profile_name = detected.name
        self._render_cfg.safe_inset_frame = detected.draw_rect is None
        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._save_profiles_quietly()
        self._status_ind.set_status("ready", "자동 감지 완료")
        self._schedule_render()

    def _open_calibrator(self, mode: CalibrationMode = "quick_area") -> None:
        self._pending_cal_mode = mode
        self.hide()
        QTimer.singleShot(240, self._launch_calibrator_overlay)

    def _launch_calibrator_overlay(self) -> None:
        shot: np.ndarray | None = None
        try:
            from roart.automation import capture_screen_rgb  # type: ignore

            shot = capture_screen_rgb()
        except Exception:
            shot = None

        self._calibrator = CalibratorOverlay(
            base_profile=self.active_profile(),
            screenshot_rgb=shot,
            mode=self._pending_cal_mode,
        )
        self._calibrator.calibration_completed.connect(self._on_calibration_completed)
        self._calibrator.calibration_cancelled.connect(self._on_calibration_cancelled)
        self._calibrator.showFullScreen()
        self._calibrator.activateWindow()

    def _on_calibration_completed(self, profile: WhiteboardProfile) -> None:
        mode = self._calibrator.mode if self._calibrator is not None else self._pending_cal_mode
        self._calibrator = None

        self._profiles[profile.name] = profile
        self._active_profile_name = profile.name

        # When user drags exact draw_rect, disable safe_inset_frame so artwork fills 100% without double-shrinking
        if profile.draw_rect is not None:
            self._render_cfg.safe_inset_frame = False

        self._sync_all_controls_from_state()
        self._refresh_profile_summary()
        self._save_profiles_quietly()
        self.show()
        self.activateWindow()
        self._status_ind.set_status("ready", "영역 지정 완료" if mode == "quick_area" else "버튼 매핑 완료")
        self._schedule_render()

    def _on_calibration_cancelled(self) -> None:
        self._calibrator = None
        self.show()
        self.activateWindow()

    # ------------------------------------------------------------------
    # Background Plan Rendering (140ms Debounced)
    # ------------------------------------------------------------------
    def _schedule_render(self, immediate: bool = False) -> None:
        if self._source_image is None:
            return
        if immediate:
            self._debounce.stop()
            self._start_render_job()
        else:
            self._debounce.start()

    def _start_render_job(self) -> None:
        if self._source_image is None:
            return
        self._render_job_id += 1
        job_id = self._render_job_id

        self._canvas.set_busy(True)
        self._status_ind.set_status("busy", "계산 중")

        worker = _RenderWorker(
            job_id=job_id,
            image_rgb=self._source_image,
            style_cfg=self._style_cfg,
            render_cfg=self._render_cfg,
            profile=self.active_profile(),
            timing=self._timing,
            parent=self,
        )
        worker.plan_ready.connect(self._on_plan_ready)
        worker.plan_failed.connect(self._on_plan_failed)
        worker.finished.connect(worker.deleteLater)
        self._render_worker = worker
        worker.start()

    def _on_plan_ready(self, job_id: int, plan: PaintPlan) -> None:
        if job_id != self._render_job_id:
            return
        self._plan = plan
        self._canvas.set_busy(False)
        self._canvas.set_plan(plan)

        counts = Counter(st.color_rgb for st in plan.strokes if not st.is_bucket_fill)
        self._palette_strip.set_palette(plan.palette_rgb, dict(counts))
        self._update_telemetry()
        self._status_ind.set_status("ready", "준비됨")
        self._update_action_states()

    def _on_plan_failed(self, job_id: int, error_msg: str) -> None:
        if job_id != self._render_job_id:
            return
        self._canvas.set_busy(False)
        self._status_ind.set_status("error", "계산 오류")
        self._telemetry_lbl.setText(f"렌더링 오류: {error_msg}")

    # ------------------------------------------------------------------
    # Drawing Execution & MiniHUD + Global Hotkeys
    # ------------------------------------------------------------------
    def _run_test_strokes(self) -> None:
        if self._exec_worker is not None and self._exec_worker.isRunning():
            return
        self._begin_execution(diagnostic_only=True)

    def _start_execution(self) -> None:
        if self._exec_worker is not None and self._exec_worker.isRunning():
            return
        if self._plan is None or not self._plan.strokes:
            return
        self._begin_execution(diagnostic_only=False)

    def _begin_execution(self, diagnostic_only: bool) -> None:
        self._exec_was_diagnostic = bool(diagnostic_only)
        self._stop_auto_recording()
        self._record_session_id += 1
        rec_session_id = self._record_session_id
        will_record = (not diagnostic_only) and self._app_settings.auto_record_enabled

        self._status_ind.set_status("drawing", "테스트 중" if diagnostic_only else "그리는 중")
        self._start_hotkeys()

        self._mini_hud.position_top_center()
        total = 5 if diagnostic_only else len(self._plan.strokes if self._plan else [])
        self._mini_hud.set_recording(will_record)
        self._mini_hud.update_progress(
            {
                "stroke_index": 0,
                "total_strokes": total,
                "current_pass": "테스트 획" if diagnostic_only else "준비 중",
                "remaining_s": 0.0,
                "state": "countdown",
                "message": "시작 대기",
            }
        )
        self._mini_hud.show()
        self.showMinimized()

        if will_record:
            QTimer.singleShot(260, lambda sid=rec_session_id: self._start_auto_recording(sid))

        worker = _ExecutionWorker(
            profile=self.active_profile(),
            timing=self._timing,
            plan=None if diagnostic_only else self._plan,
            diagnostic_only=diagnostic_only,
            parent=self,
        )
        worker.progress_updated.connect(self._on_exec_progress)
        worker.finished_ok.connect(self._on_exec_finished)
        worker.failed.connect(self._on_exec_failed)
        worker.finished.connect(worker.deleteLater)
        self._exec_worker = worker
        self._update_action_states()
        worker.start()

    def _active_screen_rect(self) -> tuple[int, int, int, int]:
        from roart.automation.win32_input import Win32InputBackend

        prof = self.active_profile()
        if prof.monitor_width > 0 and prof.monitor_height > 0:
            return (
                int(prof.monitor_left),
                int(prof.monitor_top),
                int(prof.monitor_width),
                int(prof.monitor_height),
            )
        return Win32InputBackend().screen_rect()

    def _start_auto_recording(self, session_id: int) -> None:
        if session_id != self._record_session_id:
            return
        if self._exec_worker is None or not self._exec_worker.isRunning():
            self._mini_hud.set_recording(False)
            return
        try:
            prof = self.active_profile()
            scr_rect = self._active_screen_rect()
            bbox = compute_recording_bbox(prof, scr_rect)
            stem = Path(self._source_name).stem if self._source_name else "whiteboard"
            rec = WhiteboardVideoRecorder()
            total = len(self._plan.strokes) if self._plan is not None else 0
            rec.update_status(0, total, "Init", "", "countdown")
            rec.start(
                bbox=bbox,
                output_dir=self._library.videos_dir,
                title_stem=stem,
                fps=8.0,
                max_width=860,
                extra_export_dir=self._app_settings.auto_record_dir or None,
            )
            self._recorder = rec
            self._mini_hud.set_recording(True)
        except Exception:
            self._recorder = None
            self._mini_hud.set_recording(False)

    def _stop_auto_recording(self) -> RecordingResult | None:
        self._record_session_id += 1
        rec = self._recorder
        self._recorder = None
        self._mini_hud.set_recording(False)
        if rec is None:
            return None
        try:
            return rec.stop(timeout_s=8.0)
        except Exception:
            return None

    def _start_hotkeys(self) -> None:
        self._stop_hotkeys()
        try:
            from roart.automation import GlobalHotkeyMonitor  # type: ignore

            self._hotkey_monitor = GlobalHotkeyMonitor(
                on_pause_toggle=lambda: self._hotkey_pause_sig.emit(),
                on_stop=lambda: self._hotkey_stop_sig.emit(),
            )
            self._hotkey_monitor.start()
        except Exception:
            self._hotkey_monitor = None

    def _stop_hotkeys(self) -> None:
        if self._hotkey_monitor is not None:
            try:
                self._hotkey_monitor.stop()
            except Exception:
                pass
            self._hotkey_monitor = None

    def _toggle_execution_pause(self) -> None:
        if self._exec_worker is None or not self._exec_worker.isRunning():
            return
        paused = self._exec_worker.toggle_pause()
        self._mini_hud.set_paused(paused)
        self._status_ind.set_status("paused" if paused else "drawing", "일시정지" if paused else "그리는 중")

    def _stop_execution(self) -> None:
        if self._exec_worker is not None and self._exec_worker.isRunning():
            self._exec_worker.request_stop()
            self._status_ind.set_status("ready", "중단 요청됨")

    def _on_exec_progress(self, progress: Any) -> None:
        self._mini_hud.update_progress(progress)
        if self._recorder is not None and self._recorder.is_recording:
            if isinstance(progress, dict):
                s_idx = int(progress.get("stroke_index", 0) or 0)
                s_tot = int(progress.get("total_strokes", 0) or 0)
                rgb = progress.get("current_color_rgb", (255, 255, 255)) or (255, 255, 255)
                p_txt = str(progress.get("current_pass", "") or "")
                st = str(progress.get("state", "running") or "running")
                msg_txt = str(progress.get("message", "") or "")
            else:
                s_idx = int(getattr(progress, "stroke_index", 0) or 0)
                s_tot = int(getattr(progress, "total_strokes", 0) or 0)
                rgb = getattr(progress, "current_color_rgb", (255, 255, 255)) or (255, 255, 255)
                p_txt = str(getattr(progress, "current_pass", "") or "")
                st = str(getattr(progress, "state", "running") or "running")
                msg_txt = str(getattr(progress, "message", "") or "")
            hex_c = f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"
            # Convert Korean pass string (e.g. "브러시 3 · #AABBCC") to clean ASCII for video footer
            brush_ascii = ""
            if "브러시" in p_txt:
                parts = p_txt.split("·")[0].replace("브러시", "").strip()
                brush_ascii = f"Brush {parts}" if parts else "Brush"
            elif "채우기" in p_txt:
                brush_ascii = "Bucket"
            rec_state = "switching" if msg_txt == "switching" else ("drawing" if st == "running" else st)
            self._recorder.update_status(s_idx, s_tot, brush_ascii, hex_c, rec_state)

    def _on_exec_finished(self, state: str, message: str, stroke_count: int, elapsed_s: float) -> None:
        should_capture = (
            state == "finished"
            and not self._exec_was_diagnostic
            and self._app_settings.auto_capture_enabled
        )
        has_recorder = self._recorder is not None
        if should_capture or has_recorder:
            # Keep RoArt minimized & hide MiniHUD briefly so Roblox whiteboard is 100% unobstructed!
            self._stop_hotkeys()
            self._mini_hud.hide()
            self._exec_worker = None
            QTimer.singleShot(
                260,
                lambda: self._finalize_post_execution(
                    message, stroke_count, elapsed_s, should_capture
                ),
            )
            return

        self._cleanup_after_execution()
        self._status_ind.set_status("ready", "완료됨")
        self._telemetry_lbl.setText(message)
        QTimer.singleShot(2500, self._update_telemetry)

    def _finalize_post_execution(
        self,
        message: str,
        stroke_count: int,
        elapsed_s: float,
        should_capture: bool,
    ) -> None:
        saved_item: LibraryItem | None = None
        if should_capture:
            try:
                saved_item = self._capture_whiteboard_now(
                    stroke_count=stroke_count,
                    elapsed_s=elapsed_s,
                )
            except Exception:
                saved_item = None

        rec_res = self._stop_auto_recording()
        if rec_res is not None:
            self._library_panel.refresh()

        self._cleanup_after_execution()
        self._status_ind.set_status("ready", "완료됨")

        notes: list[str] = []
        if saved_item is not None:
            notes.append(f"스샷 ({saved_item.width}x{saved_item.height})")
        if rec_res is not None:
            mb = rec_res.file_size_bytes / (1024.0 * 1024.0)
            sz_txt = f"{mb:.1f} MB" if mb >= 0.1 else f"{max(1, rec_res.file_size_bytes // 1024)} KB"
            notes.append(f"녹화 영상 ({sz_txt})")

        if notes:
            self._telemetry_lbl.setText(f"완료 · {' + '.join(notes)} 자동 저장됨")
        else:
            self._telemetry_lbl.setText(message)
        QTimer.singleShot(4000, self._update_telemetry)

    def _capture_whiteboard_now(
        self,
        stroke_count: int = 0,
        elapsed_s: float = 0.0,
    ) -> LibraryItem | None:
        from roart.automation.win32_input import Win32InputBackend, capture_screen_rgb

        prof = self.active_profile()
        if prof.monitor_width > 0 and prof.monitor_height > 0:
            scr_rect = (
                int(prof.monitor_left),
                int(prof.monitor_top),
                int(prof.monitor_width),
                int(prof.monitor_height),
            )
        else:
            scr_rect = Win32InputBackend().screen_rect()

        src_shape = (
            (int(self._source_image.shape[0]), int(self._source_image.shape[1]))
            if self._source_image is not None
            else None
        )
        bbox = compute_capture_bbox(
            profile=prof,
            scr_rect=scr_rect,
            render_cfg=self._render_cfg,
            style_cfg=self._style_cfg,
            source_shape=src_shape,
        )
        # Park cursor briefly in the dark strip above the whiteboard so Podiums hides its brush ring
        try:
            sx, sy, sw, sh = scr_rect
            cx0, cy0, cx1, _ = prof.canvas_rect.to_pixel_rect(sw, sh, sx, sy)
            park_x = int(round((cx0 + cx1) * 0.5))
            park_y = max(sy + 36, cy0 - max(24, int(round(sh * 0.025))))
            inp = Win32InputBackend()
            inp.move_to(park_x, park_y)
            inp.sleep_ms(65.0)
        except Exception:
            pass
        crop_rgb = capture_screen_rgb(bbox)
        if crop_rgb is None or crop_rgb.size == 0:
            return None

        base_name = Path(self._source_name).stem if self._source_name else "화이트보드"
        item = self._library.add_capture(
            capture_rgb=crop_rgb,
            title=f"{base_name}_완성",
            stroke_count=stroke_count,
            elapsed_s=elapsed_s,
            style_mode=self._style_cfg.style_mode,
            engine_mode=self._render_cfg.engine_mode,
            quality_preset=self._render_cfg.quality_preset,
            extra_export_dir=self._app_settings.auto_capture_dir or None,
        )
        self._library_panel.refresh()
        return item

    # ------------------------------------------------------------------
    # Library, Auto-Screenshot & Program Photo/Icon Management
    # ------------------------------------------------------------------
    def _flash_telemetry(self, msg: str) -> None:
        self._telemetry_lbl.setText(msg)
        QTimer.singleShot(3000, self._update_telemetry)

    def _format_capture_dir_label(self) -> str:
        d = self._app_settings.auto_capture_dir.strip()
        return d if d else "기본: ~/.roart/library/captures"

    def _format_record_dir_label(self) -> str:
        d = self._app_settings.auto_record_dir.strip()
        return d if d else "기본: ~/.roart/library/videos"

    def _on_auto_capture_toggled(self, checked: bool) -> None:
        self._app_settings.auto_capture_enabled = bool(checked)
        self._app_settings_store.save(self._app_settings)
        self._tog_auto_capture_easy.set_checked(checked, emit=False)
        self._tog_auto_capture_expert.set_checked(checked, emit=False)

    def _on_auto_record_toggled(self, checked: bool) -> None:
        self._app_settings.auto_record_enabled = bool(checked)
        self._app_settings_store.save(self._app_settings)
        self._tog_auto_record_easy.set_checked(checked, emit=False)
        self._tog_auto_record_expert.set_checked(checked, emit=False)

    def _choose_capture_export_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "완성 스샷 추가 저장 폴더 선택",
            self._app_settings.auto_capture_dir or str(Path.home() / "Pictures"),
        )
        if chosen:
            self._app_settings.auto_capture_dir = chosen
            self._app_settings_store.save(self._app_settings)
            self._lbl_cap_dir.setText(self._format_capture_dir_label())
            self._flash_telemetry(f"스샷 추가 저장 폴더 설정됨: {Path(chosen).name}")

    def _choose_record_export_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "녹화 영상 추가 저장 폴더 선택",
            self._app_settings.auto_record_dir or str(Path.home() / "Videos"),
        )
        if chosen:
            self._app_settings.auto_record_dir = chosen
            self._app_settings_store.save(self._app_settings)
            self._lbl_rec_dir.setText(self._format_record_dir_label())
            self._flash_telemetry(f"녹화 추가 저장 폴더 설정됨: {Path(chosen).name}")

    def _save_current_to_library(self) -> None:
        if self._source_image is None:
            QMessageBox.information(self, "도안 없음", "먼저 이미지를 열어 주세요.")
            return
        default_title = Path(self._source_name).stem if self._source_name else "내_도안"
        item = self._library.add_artwork(
            self._source_image,
            title=default_title,
            style_mode=self._style_cfg.style_mode,
            engine_mode=self._render_cfg.engine_mode,
            quality_preset=self._render_cfg.quality_preset,
        )
        self._library_panel.set_active_kind("artwork")
        self._library_panel.refresh()
        self._flash_telemetry(f"현재 도안 '{item.title}' 라이브러리에 저장됨")

    def _load_library_item(self, item: LibraryItem) -> None:
        img_path = self._library.resolve_path(item)
        if not img_path.is_file():
            QMessageBox.warning(self, "파일 없음", f"이미지 파일을 찾을 수 없습니다:\n{img_path}")
            return
        if item.kind == "artwork":
            self._syncing_controls = True
            try:
                self._style_cfg.style_mode = item.style_mode  # type: ignore[assignment]
                self._render_cfg = RenderConfig.from_preset(
                    item.quality_preset,  # type: ignore[arg-type]
                    engine_mode=item.engine_mode,  # type: ignore[arg-type]
                    min_brush_frac=self.active_profile().brush_min_diameter_frac,
                )
                self._render_cfg.use_bucket_bg = self.active_profile().use_bucket_bg
                self._render_cfg.respect_safe_zones = self.active_profile().use_safe_zones
                self._render_cfg.safe_inset_frame = self._tog_safe_inset.is_checked()
            finally:
                self._syncing_controls = False
            self._sync_all_controls_from_state()
        self.load_image_file(str(img_path))
        self._source_name = item.title
        if self._source_image is not None:
            h, w = self._source_image.shape[:2]
            self._file_lbl.setText(f"{item.title}  ·  {w}x{h}")
        self._flash_telemetry(f"라이브러리에서 '{item.title}' 불러옴")

    def _manual_capture_whiteboard(self) -> None:
        if self._exec_worker is not None and self._exec_worker.isRunning():
            return
        self.showMinimized()
        QTimer.singleShot(380, self._finish_manual_capture)

    def _finish_manual_capture(self) -> None:
        saved: LibraryItem | None = None
        try:
            saved = self._capture_whiteboard_now()
        except Exception as exc:
            saved = None
            err = str(exc)
        else:
            err = ""
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        if saved is not None:
            self._library_panel.set_active_kind("capture")
            self._tab_bar.set_current_index(1)
            self._flash_telemetry(f"화이트보드 스샷 저장됨 ({saved.width}x{saved.height})")
        elif err:
            QMessageBox.warning(self, "스샷 오류", f"화면 캡처에 실패했습니다: {err}")

    def _apply_live_app_icon(self) -> None:
        new_icon = load_app_icon()
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(new_icon)  # type: ignore[attr-defined]
        self.setWindowIcon(new_icon)
        self._mini_hud.setWindowIcon(new_icon)
        self._brand_mark.setPixmap(load_brand_pixmap(20))

    def _change_app_photo(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "프로그램 사진(아이콘)으로 사용할 이미지 선택",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.ico)",
        )
        if not path:
            return
        try:
            self._app_settings_store.install_custom_icon(path)
            self._app_settings = self._app_settings_store.load()
            self._apply_live_app_icon()
            self._flash_telemetry(f"프로그램 사진(창·작업표시줄·로고)이 '{Path(path).name}'로 변경되었습니다")
        except Exception as exc:
            QMessageBox.warning(self, "아이콘 변경 실패", f"이미지를 적용할 수 없습니다:\n{exc}")

    def _reset_app_photo(self) -> None:
        self._app_settings_store.reset_custom_icon()
        self._app_settings = self._app_settings_store.load()
        self._apply_live_app_icon()
        self._flash_telemetry("프로그램 사진이 기본 RoArt 아이콘으로 복원되었습니다")

    def _create_desktop_icon_shortcut(self) -> None:
        import sys as _sys

        ico = self._app_settings_store.active_custom_icon_ico()
        if ico is None:
            QMessageBox.information(
                self,
                "커스텀 사진 필요",
                "먼저 '프로그램 사진 변경'으로 원하는 사진을 선택해 주세요.",
            )
            return
        target = Path(_sys.executable) if getattr(_sys, "frozen", False) else (Path.home() / "Desktop" / "RoArt.exe")
        if not target.exists():
            QMessageBox.information(
                self,
                "실행 파일 없음",
                f"바로가기를 연결할 실행 파일을 찾지 못했습니다:\n{target}",
            )
            return
        lnk = create_custom_icon_shortcut(target, ico)
        if lnk is not None:
            self._flash_telemetry(f"바탕화면 커스텀 아이콘 바로가기 생성됨: {lnk.name}")
        else:
            QMessageBox.warning(self, "바로가기 생성 실패", "바탕화면 바로가기를 만들지 못했습니다.")

    def _on_exec_failed(self, error_msg: str) -> None:
        self._cleanup_after_execution()
        self._status_ind.set_status("error", "실행 오류")
        QMessageBox.warning(self, "실행 오류", error_msg)

    def _cleanup_after_execution(self) -> None:
        self._stop_hotkeys()
        self._stop_auto_recording()
        self._mini_hud.hide()
        self._exec_worker = None
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        self._update_action_states()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_hotkeys()
        self._stop_auto_recording()
        if self._exec_worker is not None and self._exec_worker.isRunning():
            self._exec_worker.request_stop()
            self._exec_worker.wait(1200)
        self._mini_hud.close()
        if self._calibrator is not None:
            self._calibrator.close()
        super().closeEvent(event)
