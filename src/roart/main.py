"""RoArt Studio application entry point."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from roart.ui.icons import load_app_icon
from roart.ui.main_window import MainWindow
from roart.ui.theme import build_stylesheet, make_ui_font


def _init_windows_platform() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RoArt.Studio.1")
        except Exception:
            pass
    try:
        from roart.automation import enable_dpi_awareness  # type: ignore

        enable_dpi_awareness()
    except Exception:
        pass


def main() -> int:
    _init_windows_platform()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("RoArt Studio")
    app.setOrganizationName("RoArt")
    app.setWindowIcon(load_app_icon())
    app.setFont(make_ui_font(12))
    app.setStyleSheet(build_stylesheet())

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
