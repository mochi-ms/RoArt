"""Crisp 1.5px monochrome inline SVG icon library rendered via PySide6.QtSvg."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SVG_PATHS: dict[str, str] = {
    "app_mark": (
        '<rect x="3" y="3" width="18" height="18" rx="3"/>'
        '<path d="M8 16L16 8"/>'
        '<path d="M8 10.5V8H10.5"/>'
        '<circle cx="15.5" cy="15.5" r="1.5"/>'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "play": '<polygon points="6 4 20 12 6 20 6 4"/>',
    "pause": (
        '<rect x="6" y="4" width="4" height="16" rx="1"/>'
        '<rect x="14" y="4" width="4" height="16" rx="1"/>'
    ),
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "target": (
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="5"/>'
        '<circle cx="12" cy="12" r="1.2"/>'
    ),
    "scan": (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/>'
        '<path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/>'
        '<path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<line x1="6" y1="12" x2="18" y2="12"/>'
    ),
    "sliders": (
        '<line x1="4" y1="6" x2="20" y2="6"/>'
        '<line x1="4" y1="12" x2="20" y2="12"/>'
        '<line x1="4" y1="18" x2="20" y2="18"/>'
        '<circle cx="9" cy="6" r="2" fill="#16181C"/>'
        '<circle cx="15" cy="12" r="2" fill="#16181C"/>'
        '<circle cx="10" cy="18" r="2" fill="#16181C"/>'
    ),
    "layers": (
        '<polygon points="12 3 21 8 12 13 3 8 12 3"/>'
        '<polyline points="3 12.5 12 17.5 21 12.5"/>'
        '<polyline points="3 17 12 22 21 17"/>'
    ),
    "shield": (
        '<path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6l7-3z"/>'
    ),
    "eye": (
        '<path d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12z"/>'
        '<circle cx="12" cy="12" r="2.8"/>'
    ),
    "split": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<line x1="12" y1="4" x2="12" y2="20"/>'
    ),
    "image": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<circle cx="8.5" cy="9.5" r="1.5"/>'
        '<path d="M21 16l-5-5-6 6-2.5-2.5L3 19"/>'
    ),
    "refresh": (
        '<path d="M20 11a8 8 0 1 0 2 5.3"/>'
        '<polyline points="20 4 20 11 13 11"/>'
    ),
    "zoom_in": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<line x1="20" y1="20" x2="15.2" y2="15.2"/>'
        '<line x1="10.5" y1="7.5" x2="10.5" y2="13.5"/>'
        '<line x1="7.5" y1="10.5" x2="13.5" y2="10.5"/>'
    ),
    "zoom_out": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<line x1="20" y1="20" x2="15.2" y2="15.2"/>'
        '<line x1="7.5" y1="10.5" x2="13.5" y2="10.5"/>'
    ),
    "fit": (
        '<polyline points="15 3 21 3 21 9"/>'
        '<polyline points="9 21 3 21 3 15"/>'
        '<polyline points="21 15 21 21 15 21"/>'
        '<polyline points="3 9 3 3 9 3"/>'
    ),
    "check": '<polyline points="4 12.5 9.5 18 20 6.5"/>',
    "x": (
        '<line x1="6" y1="6" x2="18" y2="18"/>'
        '<line x1="18" y1="6" x2="6" y2="18"/>'
    ),
    "wrench": (
        '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.1-3.1a5.5 5.5 0 0 1-7.3 7.3l-6.6 6.6a2.1 2.1 0 0 1-3-3l6.6-6.6a5.5 5.5 0 0 1 7.3-7.3l-3.1 3.1z"/>'
    ),
    "palette": (
        '<path d="M12 3a9 9 0 0 0 0 18h1.2a2.2 2.2 0 0 0 1.6-3.7 1.8 1.8 0 0 1 1.3-3H18a3 3 0 0 0 3-3A8.5 8.5 0 0 0 12 3z"/>'
        '<circle cx="7.5" cy="10.5" r="1"/>'
        '<circle cx="11" cy="7.5" r="1"/>'
        '<circle cx="15.5" cy="9.5" r="1"/>'
    ),
    "brush": (
        '<path d="M18.4 3.6a2.1 2.1 0 0 1 3 3L11 17l-4 1 1-4L18.4 3.6z"/>'
        '<path d="M5 19c1.5 0 2.5-.5 3-2"/>'
    ),
    "bolt": '<polygon points="13 2 4 14 11 14 10 22 20 10 13 10 13 2"/>',
    "crosshair": (
        '<circle cx="12" cy="12" r="7"/>'
        '<line x1="12" y1="2" x2="12" y2="6"/>'
        '<line x1="12" y1="18" x2="12" y2="22"/>'
        '<line x1="2" y1="12" x2="6" y2="12"/>'
        '<line x1="18" y1="12" x2="22" y2="12"/>'
    ),
    "save": (
        '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/>'
        '<polyline points="17 21 17 13 7 13 7 21"/>'
        '<polyline points="7 3 7 8 15 8"/>'
    ),
    "trash": (
        '<polyline points="3 6 5 6 21 6"/>'
        '<path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/>'
        '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>'
        '<line x1="10" y1="11" x2="10" y2="17"/>'
        '<line x1="14" y1="11" x2="14" y2="17"/>'
    ),
    "chevron_down": '<polyline points="6 9 12 15 18 9"/>',
    "skip": (
        '<polygon points="5 5 14 12 5 19 5 5"/>'
        '<line x1="18" y1="5" x2="18" y2="19"/>'
    ),
    "camera": (
        '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>'
        '<circle cx="12" cy="13" r="4"/>'
    ),
    "folder": (
        '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>'
    ),
    "edit": (
        '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>'
        '<path d="M18.5 2.5a2.12 2.12 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>'
    ),
    "plus": (
        '<line x1="12" y1="5" x2="12" y2="19"/>'
        '<line x1="5" y1="12" x2="19" y2="12"/>'
    ),
    "search": (
        '<circle cx="11" cy="11" r="7"/>'
        '<line x1="21" y1="21" x2="16.65" y2="16.65"/>'
    ),
    "star": (
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>'
    ),
    "star_filled": (
        '<polygon fill="#EAB308" stroke="#EAB308" points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>'
    ),
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" y1="15" x2="12" y2="3"/>'
    ),
    "library": (
        '<rect x="3" y="4" width="6" height="16" rx="1"/>'
        '<rect x="11" y="4" width="4" height="16" rx="1"/>'
        '<path d="M17 5l4 14"/>'
    ),
    "video": (
        '<rect x="2" y="6" width="14" height="12" rx="2"/>'
        '<polygon points="16 10 22 7 22 17 16 14"/>'
    ),
}

_PIXMAP_CACHE: dict[tuple[str, str, int, float], QPixmap] = {}
_ICON_CACHE: dict[tuple[str, str, int, str], QIcon] = {}


def _build_svg(name: str, color: str) -> bytes:
    inner = _SVG_PATHS.get(name, _SVG_PATHS["target"])
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.6" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f"{inner}"
        "</svg>"
    )
    return svg.encode("utf-8")


def svg_pixmap(name: str, color: str = "#D4D8E1", size: int = 16, dpr: float = 2.0) -> QPixmap:
    key = (name, color, size, dpr)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached

    px_size = max(1, int(round(size * dpr)))
    pixmap = QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)

    renderer = QSvgRenderer(QByteArray(_build_svg(name, color)))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(px_size), float(px_size)))
    painter.end()
    pixmap.setDevicePixelRatio(dpr)

    _PIXMAP_CACHE[key] = pixmap
    return pixmap


def svg_icon(
    name: str,
    color: str = "#D4D8E1",
    size: int = 16,
    disabled_color: str = "#4E5564",
) -> QIcon:
    key = (name, color, size, disabled_color)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    icon = QIcon()
    icon.addPixmap(svg_pixmap(name, color, size, dpr=2.0), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(svg_pixmap(name, color, size, dpr=2.0), QIcon.Mode.Active, QIcon.State.Off)
    icon.addPixmap(svg_pixmap(name, disabled_color, size, dpr=2.0), QIcon.Mode.Disabled, QIcon.State.Off)
    _ICON_CACHE[key] = icon
    return icon


def resolve_asset_path(filename: str) -> Path | None:
    """Resolve an asset path safely in both source checkouts and PyInstaller bundles."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = Path(meipass)
        candidates.append(base / "assets" / filename)
        candidates.append(base / filename)

    # Project root when running from src/roart/ui/icons.py
    pkg_root = Path(__file__).resolve().parents[3]
    candidates.append(pkg_root / "assets" / filename)
    candidates.append(Path.cwd() / "assets" / filename)

    for path in candidates:
        if path.is_file():
            return path
    return None


def _custom_icon_paths() -> tuple[Path | None, Path | None]:
    try:
        from roart.app_icon import AppSettingsStore

        store = AppSettingsStore()
        return store.active_custom_icon_ico(), store.active_custom_icon_png()
    except Exception:
        return None, None


def load_app_icon(config_dir: Path | None = None) -> QIcon:
    """Load the user's custom RoArt photo/icon if installed, else bundled RoArt icon."""
    icon = QIcon()
    if config_dir is not None:
        from roart.app_icon import AppSettingsStore

        st = AppSettingsStore(config_dir)
        custom_ico, custom_png = st.active_custom_icon_ico(), st.active_custom_icon_png()
    else:
        custom_ico, custom_png = _custom_icon_paths()

    if custom_png is not None and custom_png.is_file():
        icon.addFile(str(custom_png))
    if custom_ico is not None and custom_ico.is_file():
        icon.addFile(str(custom_ico))
    if not icon.isNull():
        return icon

    ico_path = resolve_asset_path("roart.ico")
    png_path = resolve_asset_path("roart.png")
    if ico_path is not None:
        icon.addFile(str(ico_path))
    if png_path is not None:
        icon.addFile(str(png_path))
    if not icon.isNull():
        return icon
    return svg_icon("app_mark", "#ECEEF2", 32)


def load_brand_pixmap(size: int = 20, dpr: float = 2.0, config_dir: Path | None = None) -> QPixmap:
    """Load a HiDPI-crisp square brand mark pixmap (custom user photo or bundled icon)."""
    if config_dir is not None:
        from roart.app_icon import AppSettingsStore

        _, custom_png = (
            AppSettingsStore(config_dir).active_custom_icon_ico(),
            AppSettingsStore(config_dir).active_custom_icon_png(),
        )
    else:
        _, custom_png = _custom_icon_paths()

    png_path = custom_png if (custom_png is not None and custom_png.is_file()) else resolve_asset_path("roart.png")
    if png_path is not None:
        src = QPixmap(str(png_path))
        if not src.isNull():
            px = max(1, int(round(size * dpr)))
            scaled = src.scaled(
                px,
                px,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(dpr)
            return scaled
    return svg_pixmap("app_mark", "#ECEEF2", size=size, dpr=dpr)

