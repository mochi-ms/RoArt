"""RoArt Windows input automation, hotkey monitoring, UI detection, and stroke execution."""

from __future__ import annotations

from roart.automation.auto_detect import detect_podiums_layout
from roart.automation.executor import DrawingExecutor, ExecutionProgress
from roart.automation.hotkeys import GlobalHotkeyMonitor
from roart.automation.win32_input import (
    HighResTimer,
    InputBackend,
    RecordingMockBackend,
    Win32InputBackend,
    capture_screen_rgb,
    enable_dpi_awareness,
)

__all__ = [
    "InputBackend",
    "Win32InputBackend",
    "RecordingMockBackend",
    "HighResTimer",
    "enable_dpi_awareness",
    "capture_screen_rgb",
    "GlobalHotkeyMonitor",
    "detect_podiums_layout",
    "DrawingExecutor",
    "ExecutionProgress",
]
