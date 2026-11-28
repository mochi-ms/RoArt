"""Global Windows hotkey polling monitor (F7 pause/resume, F8 emergency stop)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from typing import Callable

IS_WINDOWS = sys.platform == "win32"

VK_F7 = 0x76
VK_F8 = 0x77

_GET_ASYNC_KEY_STATE = None
if IS_WINDOWS:
    try:
        _user32 = ctypes.WinDLL("user32", use_last_error=True)
        _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        _user32.GetAsyncKeyState.restype = wintypes.SHORT
        _GET_ASYNC_KEY_STATE = _user32.GetAsyncKeyState
    except Exception:
        _GET_ASYNC_KEY_STATE = None


def _is_key_pressed(vk: int) -> bool:
    if _GET_ASYNC_KEY_STATE is None:
        return False
    try:
        return bool(_GET_ASYNC_KEY_STATE(vk) & 0x8000)
    except Exception:
        return False


class GlobalHotkeyMonitor:
    """Background daemon polling GetAsyncKeyState(F7/F8) with rising-edge debounce."""

    def __init__(
        self,
        on_pause_toggle: Callable[[], None],
        on_stop: Callable[[], None],
        poll_hz: int = 60,
        debounce_ms: float = 150.0,
    ) -> None:
        self._on_pause_toggle = on_pause_toggle
        self._on_stop = on_stop
        self._poll_interval = 1.0 / max(10, int(poll_hz))
        self._debounce_s = max(0.0, float(debounce_ms)) * 0.001

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the background hotkey polling thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="RoArt-GlobalHotkeyMonitor",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the background hotkey polling thread cleanly (idempotent)."""
        with self._lock:
            thread = self._thread
            self._stop_event.set()
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _poll_loop(self) -> None:
        # Capture initial key state so keys held prior to start do not fire immediately.
        prev_f7 = _is_key_pressed(VK_F7)
        prev_f8 = _is_key_pressed(VK_F8)
        last_f7_ts = 0.0
        last_f8_ts = 0.0

        while not self._stop_event.is_set():
            now = time.perf_counter()
            cur_f7 = _is_key_pressed(VK_F7)
            cur_f8 = _is_key_pressed(VK_F8)

            if cur_f7 and not prev_f7 and (now - last_f7_ts) >= self._debounce_s:
                last_f7_ts = now
                try:
                    self._on_pause_toggle()
                except Exception:
                    pass

            if cur_f8 and not prev_f8 and (now - last_f8_ts) >= self._debounce_s:
                last_f8_ts = now
                try:
                    self._on_stop()
                except Exception:
                    pass

            prev_f7 = cur_f7
            prev_f8 = cur_f8

            self._stop_event.wait(self._poll_interval)
