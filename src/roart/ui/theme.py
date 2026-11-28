"""Obsidian/graphite flat studio design tokens and Qt stylesheet for RoArt."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtGui import QFont, QFontDatabase

COLORS: dict[str, str] = {
    # Surfaces
    "bg_viewport": "#0F1012",
    "bg_grid": "#15181E",
    "bg_panel": "#16181C",
    "bg_surface": "#1C1F25",
    "bg_hover": "#232730",
    "bg_active": "#282D38",
    "bg_recessed": "#111317",
    # Borders
    "border": "#262932",
    "border_subtle": "#1E2129",
    "border_hover": "#363B47",
    "border_strong": "#464D5D",
    # Typography
    "text_primary": "#ECEEF2",
    "text_secondary": "#9097A6",
    "text_muted": "#5F6675",
    # Single restrained primary accent
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_pressed": "#1D4ED8",
    "accent_muted": "#1D3254",
    # Semantic status
    "status_ready": "#22C55E",
    "status_paused": "#F59E0B",
    "status_danger": "#EF4444",
    "danger_bg": "#261619",
    "danger_bg_hover": "#361B20",
    "danger_border": "#5A242B",
}

UI_FONT_FAMILIES: tuple[str, ...] = ("Pretendard", "Malgun Gothic", "Segoe UI")
MONO_FONT_FAMILIES: tuple[str, ...] = (
    "Cascadia Mono",
    "Consolas",
    "D2Coding",
    "Malgun Gothic",
    "Courier New",
)

_FONTS_REGISTERED: bool = False


def ensure_fonts_loaded() -> None:
    """Register system TTF fonts when Qt runs headless/offscreen with an empty font DB."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    _FONTS_REGISTERED = True
    try:
        if QFontDatabase.families():
            return
        if sys.platform == "win32":
            fonts_dir = Path("C:/Windows/Fonts")
            for fname in (
                "malgun.ttf",
                "malgunbd.ttf",
                "CascadiaMono.ttf",
                "consola.ttf",
                "consolab.ttf",
                "segoeui.ttf",
                "segoeuib.ttf",
            ):
                fpath = fonts_dir / fname
                if fpath.is_file():
                    QFontDatabase.addApplicationFont(str(fpath))
    except Exception:
        pass


def make_ui_font(px: int = 12, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    ensure_fonts_loaded()
    font = QFont()
    font.setFamilies(list(UI_FONT_FAMILIES))
    font.setPixelSize(px)
    font.setWeight(weight)
    return font


def make_mono_font(px: int = 11, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    ensure_fonts_loaded()
    font = QFont()
    font.setFamilies(list(MONO_FONT_FAMILIES))
    font.setPixelSize(px)
    font.setWeight(weight)
    font.setStyleHint(QFont.StyleHint.Monospace)
    return font


def build_stylesheet() -> str:
    c = COLORS
    return f"""
/* Base */
QMainWindow, QDialog {{
    background-color: {c["bg_viewport"]};
    color: {c["text_primary"]};
}}

QWidget {{
    color: {c["text_primary"]};
    font-family: "Pretendard", "Malgun Gothic", "Segoe UI", sans-serif;
    font-size: 12px;
    selection-background-color: {c["accent"]};
    selection-color: #FFFFFF;
}}

QLabel {{
    background: transparent;
    border: none;
}}

QLabel[role="muted"] {{
    color: {c["text_muted"]};
    font-size: 11px;
}}

QLabel[role="secondary"] {{
    color: {c["text_secondary"]};
    font-size: 11px;
}}

QLabel[role="mono"] {{
    font-family: "Cascadia Mono", "Consolas", "D2Coding", monospace;
    font-size: 11px;
    color: {c["text_secondary"]};
}}

/* Structural Frames */
QFrame#TopBar {{
    background-color: {c["bg_panel"]};
    border: none;
    border-bottom: 1px solid {c["border"]};
}}

QFrame#LeftInspector {{
    background-color: {c["bg_panel"]};
    border: none;
    border-right: 1px solid {c["border"]};
}}

QFrame#BottomBar {{
    background-color: {c["bg_panel"]};
    border: none;
    border-top: 1px solid {c["border"]};
}}

QFrame#VDivider {{
    background-color: {c["border"]};
    max-width: 1px;
    min-width: 1px;
    border: none;
}}

QFrame#HDivider {{
    background-color: {c["border"]};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

QFrame#InfoBox {{
    background-color: {c["bg_recessed"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
}}

/* Buttons */
QPushButton {{
    background-color: {c["bg_surface"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
    padding: 0px 10px;
    min-height: 28px;
    font-size: 12px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {c["bg_hover"]};
    border-color: {c["border_hover"]};
}}

QPushButton:pressed {{
    background-color: {c["bg_active"]};
    border-color: {c["border_strong"]};
}}

QPushButton:disabled {{
    background-color: {c["bg_recessed"]};
    color: {c["text_muted"]};
    border-color: {c["border_subtle"]};
}}

QPushButton[variant="primary"] {{
    background-color: {c["accent"]};
    color: #FFFFFF;
    border: 1px solid #4E91FA;
    font-weight: 600;
    padding: 0px 14px;
}}

QPushButton[variant="primary"]:hover {{
    background-color: {c["accent_hover"]};
    border-color: {c["accent"]};
}}

QPushButton[variant="primary"]:pressed {{
    background-color: {c["accent_pressed"]};
    border-color: {c["accent_hover"]};
}}

QPushButton[variant="primary"]:disabled {{
    background-color: #1A2842;
    color: #5C7299;
    border-color: #213456;
}}

QPushButton[variant="subtle"] {{
    background-color: {c["bg_surface"]};
    color: #DCE0E8;
    border: 1px solid {c["border"]};
    padding: 0px 10px;
}}

QPushButton[variant="subtle"]:hover {{
    background-color: {c["bg_hover"]};
    border-color: {c["border_hover"]};
    color: {c["text_primary"]};
}}

QPushButton[variant="subtle"]:checked {{
    background-color: {c["accent_muted"]};
    border-color: {c["accent"]};
    color: #FFFFFF;
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    color: {c["text_secondary"]};
    border: 1px solid transparent;
    padding: 0px 8px;
}}

QPushButton[variant="ghost"]:hover {{
    background-color: {c["bg_surface"]};
    color: {c["text_primary"]};
    border-color: {c["border"]};
}}

QPushButton[variant="ghost"]:pressed {{
    background-color: {c["bg_hover"]};
}}

QPushButton[variant="ghost"]:checked {{
    background-color: {c["bg_active"]};
    color: {c["text_primary"]};
    border-color: {c["border_hover"]};
}}

QPushButton[variant="danger"] {{
    background-color: {c["danger_bg"]};
    color: #F87171;
    border: 1px solid {c["danger_border"]};
    padding: 0px 10px;
}}

QPushButton[variant="danger"]:hover {{
    background-color: {c["danger_bg_hover"]};
    color: #FCA5A5;
    border-color: {c["status_danger"]};
}}

QPushButton[variant="danger"]:pressed {{
    background-color: #421C22;
}}

QPushButton[variant="icon"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 0px;
    min-height: 26px;
    min-width: 26px;
}}

QPushButton[variant="icon"]:hover {{
    background-color: {c["bg_hover"]};
    border-color: {c["border"]};
}}

QPushButton[variant="icon"]:checked {{
    background-color: {c["accent_muted"]};
    border-color: {c["accent"]};
}}

/* ComboBox */
QComboBox {{
    background-color: {c["bg_recessed"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
    padding: 0px 26px 0px 10px;
    min-height: 28px;
    font-size: 12px;
}}

QComboBox:hover {{
    border-color: {c["border_hover"]};
}}

QComboBox:focus, QComboBox:on {{
    border-color: {c["accent"]};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: none;
    background: transparent;
}}

QComboBox::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
    border: none;
}}

QComboBox QAbstractItemView {{
    background-color: {c["bg_panel"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_hover"]};
    border-radius: 5px;
    padding: 3px;
    outline: none;
    selection-background-color: {c["bg_active"]};
    selection-color: {c["text_primary"]};
}}

QComboBox QAbstractItemView::item {{
    min-height: 26px;
    padding: 2px 8px;
    border-radius: 3px;
}}

QComboBox QAbstractItemView::item:hover {{
    background-color: {c["bg_hover"]};
}}

/* Inputs */
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {c["bg_recessed"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
    padding: 3px 8px;
    min-height: 26px;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {c["accent"]};
}}

/* CheckBox */
QCheckBox {{
    spacing: 8px;
    color: {c["text_primary"]};
    background: transparent;
}}

QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {c["border_hover"]};
    background-color: {c["bg_recessed"]};
}}

QCheckBox::indicator:hover {{
    border-color: {c["border_strong"]};
}}

QCheckBox::indicator:checked {{
    background-color: {c["accent"]};
    border-color: {c["accent"]};
}}

/* ScrollArea & Minimal 6px ScrollBar */
QScrollArea {{
    background: transparent;
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 4px 1px 4px 1px;
}}

QScrollBar::handle:vertical {{
    background: #2A2E38;
    border-radius: 3px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: #3E4454;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
    border: none;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 1px 4px 1px 4px;
}}

QScrollBar::handle:horizontal {{
    background: #2A2E38;
    border-radius: 3px;
    min-width: 28px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #3E4454;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
    border: none;
}}

/* Tabs & StackedWidget */
QTabBar {{
    background-color: {c["bg_panel"]};
    border-bottom: 1px solid {c["border"]};
}}

QTabBar::tab {{
    background: transparent;
    color: {c["text_secondary"]};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 9px 10px 8px 10px;
    font-size: 12px;
    font-weight: 500;
}}

QTabBar::tab:hover {{
    color: {c["text_primary"]};
}}

QTabBar::tab:selected {{
    color: {c["text_primary"]};
    border-bottom: 2px solid {c["accent"]};
}}

QStackedWidget {{
    background: transparent;
    border: none;
}}

/* Splitter */
QSplitter::handle {{
    background-color: {c["border"]};
}}

QSplitter::handle:horizontal {{
    width: 1px;
}}

QSplitter::handle:vertical {{
    height: 1px;
}}

/* Menus & ToolTips */
QMenu {{
    background-color: {c["bg_panel"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_hover"]};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 14px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background-color: {c["bg_hover"]};
}}

QMenu::separator {{
    height: 1px;
    background-color: {c["border"]};
    margin: 4px 6px;
}}

QToolTip {{
    background-color: {c["bg_panel"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_hover"]};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
}}
"""
