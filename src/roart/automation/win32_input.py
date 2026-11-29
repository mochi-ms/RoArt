"""Win32 SendInput backend, high-resolution timer, DPI awareness, and mock backend."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from PIL import ImageGrab

from roart.models import WhiteboardProfile

IS_WINDOWS = sys.platform == "win32"

# Win32 SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_BACK = 0x08
VK_RETURN = 0x0D
VK_CONTROL = 0x11
VK_LCONTROL = 0xA2
VK_DELETE = 0x2E
VK_A = 0x41
VK_V = 0x56

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


def _setup_win32_apis() -> tuple[Any, Any, Any]:
    """Load and configure Win32 user32, kernel32, winmm function prototypes safely."""
    if not IS_WINDOWS:
        return None, None, None

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    winmm = ctypes.WinDLL("winmm", use_last_error=True)

    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int

    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = wintypes.SHORT

    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
    winmm.timeBeginPeriod.restype = wintypes.UINT
    winmm.timeEndPeriod.argtypes = [wintypes.UINT]
    winmm.timeEndPeriod.restype = wintypes.UINT

    return user32, kernel32, winmm


_USER32, _KERNEL32, _WINMM = _setup_win32_apis()


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness on Windows safely (no-op on failure)."""
    if not IS_WINDOWS:
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        set_ctx = user32.SetProcessDpiAwarenessContext
        set_ctx.argtypes = [ctypes.c_void_p]
        set_ctx.restype = wintypes.BOOL
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == (DPI_AWARENESS_CONTEXT)-4
        if set_ctx(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass

    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        set_aware = shcore.SetProcessDpiAwareness
        set_aware.argtypes = [ctypes.c_int]
        set_aware.restype = ctypes.c_long
        # PROCESS_PER_MONITOR_DPI_AWARE == 2
        if set_aware(2) == 0:
            return
    except Exception:
        pass

    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SetProcessDPIAware.argtypes = []
        user32.SetProcessDPIAware.restype = wintypes.BOOL
        user32.SetProcessDPIAware()
    except Exception:
        pass


class HighResTimer:
    """Windows 1ms multimedia timer context manager with sub-millisecond hybrid sleep."""

    _lock = threading.Lock()
    _refcount = 0

    def __init__(self) -> None:
        self._entered = False

    def __enter__(self) -> HighResTimer:
        if not self._entered:
            with HighResTimer._lock:
                if HighResTimer._refcount == 0 and _WINMM is not None:
                    try:
                        _WINMM.timeBeginPeriod(1)
                    except Exception:
                        pass
                HighResTimer._refcount += 1
            self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._entered:
            with HighResTimer._lock:
                if HighResTimer._refcount > 0:
                    HighResTimer._refcount -= 1
                    if HighResTimer._refcount == 0 and _WINMM is not None:
                        try:
                            _WINMM.timeEndPeriod(1)
                        except Exception:
                            pass
            self._entered = False

    @classmethod
    def is_active(cls) -> bool:
        with cls._lock:
            return cls._refcount > 0

    @staticmethod
    def precise_sleep_ms(ms: float) -> None:
        """Sleep for `ms` milliseconds with <0.3ms accuracy via hybrid sleep + spin-wait."""
        if ms <= 0.0:
            return
        target = time.perf_counter() + (ms * 0.001)
        remaining = target - time.perf_counter()
        if remaining > 0.002:
            # Sleep leaving the final ~1.5ms for tight perf_counter spin-wait
            time.sleep(remaining - 0.0015)
        while time.perf_counter() < target:
            pass


class InputBackend(ABC):
    """Abstract input automation backend (live Win32 or deterministic test mock)."""

    @abstractmethod
    def screen_rect(self) -> tuple[int, int, int, int]:
        """Return target screen rectangle as (left, top, width, height)."""

    @abstractmethod
    def cursor_pos(self) -> tuple[int, int]:
        """Return current cursor position (x, y) in virtual desktop pixels."""

    @abstractmethod
    def move_to(self, x: int, y: int) -> None:
        """Move cursor to absolute screen coordinates (x, y)."""

    @abstractmethod
    def left_down(self) -> None:
        """Press left mouse button."""

    @abstractmethod
    def left_up(self) -> None:
        """Release left mouse button."""

    @abstractmethod
    def click(self, x: int, y: int, hold_ms: float = 16.0) -> None:
        """Move to (x, y), press left button for hold_ms, and release."""

    @abstractmethod
    def paste_text_and_enter(
        self,
        text: str,
        settle_ms: float = 15.0,
        use_unicode_typing: bool = False,
        fast_clear: bool = False,
    ) -> None:
        """Select all, clear, paste (or Unicode-type) text, and press Enter."""

    @abstractmethod
    def sleep_ms(self, ms: float) -> None:
        """Pause for `ms` milliseconds."""


class Win32InputBackend(InputBackend):
    """Native Win32 SendInput automation backend with virtual-desktop mapping."""

    def __init__(
        self,
        monitor_left: int = 0,
        monitor_top: int = 0,
        monitor_width: int = 0,
        monitor_height: int = 0,
        profile: WhiteboardProfile | None = None,
    ) -> None:
        self._monitor_left = int(monitor_left)
        self._monitor_top = int(monitor_top)
        self._monitor_width = int(monitor_width)
        self._monitor_height = int(monitor_height)
        if profile is not None:
            self.configure_from_profile(profile)

    def configure_from_profile(self, profile: WhiteboardProfile) -> None:
        """Apply optional monitor rectangle override from a WhiteboardProfile."""
        self._monitor_left = int(profile.monitor_left)
        self._monitor_top = int(profile.monitor_top)
        self._monitor_width = int(profile.monitor_width)
        self._monitor_height = int(profile.monitor_height)

    def screen_rect(self) -> tuple[int, int, int, int]:
        if self._monitor_width > 0 and self._monitor_height > 0:
            return (
                self._monitor_left,
                self._monitor_top,
                self._monitor_width,
                self._monitor_height,
            )
        if _USER32 is None:
            return (0, 0, 1920, 1080)
        w = max(1, int(_USER32.GetSystemMetrics(SM_CXSCREEN)))
        h = max(1, int(_USER32.GetSystemMetrics(SM_CYSCREEN)))
        return (0, 0, w, h)

    def _virtual_desktop_rect(self) -> tuple[int, int, int, int]:
        if _USER32 is None:
            return (0, 0, 1920, 1080)
        vx = int(_USER32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(_USER32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = max(1, int(_USER32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
        vh = max(1, int(_USER32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
        return (vx, vy, vw, vh)

    def cursor_pos(self) -> tuple[int, int]:
        if _USER32 is None:
            return (0, 0)
        pt = wintypes.POINT()
        if _USER32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return (0, 0)

    def is_left_down_os(self) -> bool:
        """Check live OS left mouse button state via GetAsyncKeyState(VK_LBUTTON)."""
        if _USER32 is None:
            return False
        try:
            return bool(int(_USER32.GetAsyncKeyState(0x01)) & 0x8000)
        except Exception:
            return False

    def _send_inputs(self, inputs: list[_INPUT]) -> None:
        if _USER32 is None or not inputs:
            return
        arr = (_INPUT * len(inputs))(*inputs)
        _USER32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))

    def move_to(self, x: int, y: int) -> None:
        vx, vy, vw, vh = self._virtual_desktop_rect()
        cx = max(vx, min(vx + vw - 1, int(x)))
        cy = max(vy, min(vy + vh - 1, int(y)))
        # Windows maps absolute [0..65535] via (n * dim) >> 16; adding +0.5 before
        # scaling by 65536/dim guarantees an exact 1:1 round-trip for every pixel.
        nx = max(0, min(65535, int(((cx - vx) + 0.5) * 65536.0 / vw)))
        ny = max(0, min(65535, int(((cy - vy) + 0.5) * 65536.0 / vh)))
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._send_inputs([inp])

    def left_down(self) -> None:
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTDOWN,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._send_inputs([inp])

    def left_up(self) -> None:
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTUP,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._send_inputs([inp])

    def click(self, x: int, y: int, hold_ms: float = 16.0) -> None:
        self.move_to(x, y)
        self.sleep_ms(6.0)
        try:
            self.left_down()
            self.sleep_ms(max(0.0, hold_ms))
        finally:
            self.left_up()

    def _send_vk(self, vk: int, key_up: bool = False) -> None:
        scan = 0
        if _USER32 is not None:
            try:
                scan = int(_USER32.MapVirtualKeyW(int(vk), 0)) & 0xFF
            except Exception:
                scan = 0
        flags = KEYEVENTF_KEYUP if key_up else 0
        if vk == VK_DELETE:
            # Scan 0x53 without EXTENDEDKEY is Numpad '.' on Windows!
            flags |= KEYEVENTF_EXTENDEDKEY
        inp = _INPUT(
            type=INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
        )
        self._send_inputs([inp])

    def _tap_vk(self, vk: int, hold_ms: float = 18.0) -> None:
        try:
            self._send_vk(vk, key_up=False)
            self.sleep_ms(hold_ms)
        finally:
            self._send_vk(vk, key_up=True)

    def _send_ctrl_combo(self, vk: int, hold_ms: float = 28.0) -> None:
        # Use VK_LCONTROL (0xA2, scan 0x1D) — Roblox often ignores generic VK_CONTROL (0x11)
        try:
            self._send_vk(VK_LCONTROL, key_up=False)
            self.sleep_ms(24.0)
            try:
                self._send_vk(vk, key_up=False)
                self.sleep_ms(hold_ms)
            finally:
                self._send_vk(vk, key_up=True)
            self.sleep_ms(24.0)
        finally:
            self._send_vk(VK_LCONTROL, key_up=True)

    def _type_unicode_fallback(self, text: str) -> None:
        for ch in text:
            code = ord(ch)
            down = _INPUT(
                type=INPUT_KEYBOARD,
                ki=_KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0),
            )
            up = _INPUT(
                type=INPUT_KEYBOARD,
                ki=_KEYBDINPUT(
                    wVk=0,
                    wScan=code,
                    dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
            self._send_inputs([down, up])
            self.sleep_ms(4.0)

    def _open_clipboard_retry(self, retries: int = 6) -> bool:
        if _USER32 is None:
            return False
        for _ in range(retries):
            if _USER32.OpenClipboard(None):
                return True
            self.sleep_ms(5.0)
        return False

    def _read_clipboard_text_unlocked(self) -> str | None:
        if _USER32 is None or _KERNEL32 is None:
            return None
        if not _USER32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        handle = _USER32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = _KERNEL32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            _KERNEL32.GlobalUnlock(handle)

    def _write_clipboard_text_unlocked(self, text: str) -> bool:
        if _USER32 is None or _KERNEL32 is None:
            return False
        data = (text + "\x00").encode("utf-16-le")
        hmem = _KERNEL32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not hmem:
            return False
        ptr = _KERNEL32.GlobalLock(hmem)
        if not ptr:
            _KERNEL32.GlobalFree(hmem)
            return False
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            _KERNEL32.GlobalUnlock(hmem)

        if not _USER32.EmptyClipboard():
            _KERNEL32.GlobalFree(hmem)
            return False
        if not _USER32.SetClipboardData(CF_UNICODETEXT, hmem):
            _KERNEL32.GlobalFree(hmem)
            return False
        # Ownership of hmem now belongs to the OS clipboard; do NOT free it.
        return True

    def paste_text_and_enter(
        self,
        text: str,
        settle_ms: float = 15.0,
        use_unicode_typing: bool = False,
        fast_clear: bool = False,
    ) -> None:
        # 1. Pre-stage clipboard BEFORE clearing so Ctrl+V has zero race condition
        saved_text: str | None = None
        clipboard_written = False
        if not use_unicode_typing and self._open_clipboard_retry():
            try:
                saved_text = self._read_clipboard_text_unlocked()
                clipboard_written = self._write_clipboard_text_unlocked(text)
            finally:
                if _USER32 is not None:
                    _USER32.CloseClipboard()

        try:
            # 2. Select all & wipe existing text:
            #    fast_clear=True (Attempt 1 after double-click): tight 60fps-safe Ctrl+A + 2x BS
            #    fast_clear=False (retry fallback): full Ctrl+A + 8x Backspace + 4x Extended Delete
            if fast_clear:
                self._send_ctrl_combo(VK_A, hold_ms=18.0)
                self.sleep_ms(max(settle_ms, 18.0))
                for _ in range(2):
                    self._tap_vk(VK_BACK, hold_ms=10.0)
                    self.sleep_ms(6.0)
                self.sleep_ms(max(settle_ms, 14.0))
            else:
                self._send_ctrl_combo(VK_A, hold_ms=26.0)
                self.sleep_ms(max(settle_ms, 26.0))
                for _ in range(8):
                    self._tap_vk(VK_BACK, hold_ms=12.0)
                    self.sleep_ms(8.0)
                for _ in range(4):
                    self._tap_vk(VK_DELETE, hold_ms=12.0)
                    self.sleep_ms(8.0)
                self.sleep_ms(max(settle_ms, 22.0))

            # 3. Paste via LControl+V (bypasses Korean IME '한') or Unicode fallback, then Enter
            if use_unicode_typing or not clipboard_written:
                self._type_unicode_fallback(text)
                self.sleep_ms(max(settle_ms, 35.0))
            else:
                self._send_ctrl_combo(VK_V, hold_ms=22.0 if fast_clear else 30.0)
                # Keep clipboard intact for >= 3 full 60fps frames (55ms fast / 90ms retry)
                self.sleep_ms(max(settle_ms, 55.0 if fast_clear else 90.0))

            self._tap_vk(VK_RETURN, hold_ms=20.0 if fast_clear else 28.0)
            self.sleep_ms(max(settle_ms, 36.0 if fast_clear else 60.0))
        finally:
            if clipboard_written and saved_text is not None:
                if self._open_clipboard_retry():
                    try:
                        self._write_clipboard_text_unlocked(saved_text)
                    finally:
                        if _USER32 is not None:
                            _USER32.CloseClipboard()

    def sleep_ms(self, ms: float) -> None:
        if ms <= 0.0:
            return
        if HighResTimer.is_active():
            HighResTimer.precise_sleep_ms(ms)
        else:
            with HighResTimer():
                HighResTimer.precise_sleep_ms(ms)


class RecordingMockBackend(InputBackend):
    """Deterministic recording mock backend for zero-stray-line unit testing."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        left: int = 0,
        top: int = 0,
        realtime: bool = False,
    ) -> None:
        self._screen = (int(left), int(top), int(width), int(height))
        self.realtime = bool(realtime)
        self.now_ms: float = 0.0
        self.is_down: bool = False
        self.cursor: tuple[int, int] = (int(left), int(top))
        self.pasted_texts: list[str] = []
        self.events: list[tuple[float, str, tuple[Any, ...]]] = []

    def screen_rect(self) -> tuple[int, int, int, int]:
        return self._screen

    def cursor_pos(self) -> tuple[int, int]:
        return self.cursor

    def move_to(self, x: int, y: int) -> None:
        self.cursor = (int(x), int(y))
        self.events.append((self.now_ms, "move_to", (int(x), int(y))))

    def left_down(self) -> None:
        self.is_down = True
        self.events.append((self.now_ms, "left_down", ()))

    def left_up(self) -> None:
        self.is_down = False
        self.events.append((self.now_ms, "left_up", ()))

    def click(self, x: int, y: int, hold_ms: float = 16.0) -> None:
        self.move_to(x, y)
        self.sleep_ms(6.0)
        try:
            self.left_down()
            self.sleep_ms(max(0.0, hold_ms))
        finally:
            self.left_up()

    def paste_text_and_enter(
        self,
        text: str,
        settle_ms: float = 15.0,
        use_unicode_typing: bool = False,
        fast_clear: bool = False,
    ) -> None:
        self.pasted_texts.append(text)
        self.events.append(
            (self.now_ms, "paste_text_and_enter", (text, float(settle_ms), bool(use_unicode_typing)))
        )
        self.sleep_ms(max(0.0, settle_ms))

    def sleep_ms(self, ms: float) -> None:
        delay = max(0.0, float(ms))
        self.events.append((self.now_ms, "sleep_ms", (delay,)))
        if self.realtime and delay > 0.0:
            t0 = time.perf_counter()
            time.sleep(delay * 0.001)
            self.now_ms += (time.perf_counter() - t0) * 1000.0
        else:
            self.now_ms += delay


def capture_screen_rgb(bbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Capture screen (or bounding box) as a (H, W, 3) uint8 RGB NumPy array."""
    try:
        img = ImageGrab.grab(bbox=bbox, all_screens=(bbox is not None))
    except (TypeError, OSError):
        img = ImageGrab.grab(bbox=bbox)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)
