"""Cross-platform clipboard image backend and Windows global hotkey helper (zero extra dependencies)."""

from __future__ import annotations

import ctypes
import io
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Protocol

from PIL import Image

CF_DIB = 8
GMEM_MOVEABLE = 0x0002

# Win32 hotkey constants
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_P = 0x50
VK_Z = 0x5A


class ClipboardBackend(Protocol):
    """Minimal protocol for polling, reading, and writing clipboard images."""

    def get_sequence(self) -> int | None:
        """Return a monotonic change counter if supported, else None."""
        ...

    def read_image(self) -> Image.Image | None:
        """Read current clipboard image as RGB PIL Image, or None if clipboard has no image."""
        ...

    def write_image(self, image: Image.Image) -> int | None:
        """Write RGB image to clipboard and return the post-write sequence number (if supported)."""
        ...


def encode_dib_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image to Win32 CF_DIB payload (BMP bytes without 14-byte BITMAPFILEHEADER)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="BMP")
    raw = buf.getvalue()
    if len(raw) <= 14 or raw[:2] != b"BM":
        raise ValueError("Failed to encode image as BMP/CF_DIB.")
    return raw[14:]


def encode_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image to PNG bytes."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


class WindowsClipboard:
    """Native Win32 clipboard image backend using ctypes + Pillow ImageGrab."""

    def __init__(self, open_retries: int = 10, retry_delay_s: float = 0.025) -> None:
        if platform.system() != "Windows":
            raise RuntimeError("WindowsClipboard is only supported on Windows.")
        from ctypes import wintypes

        self._retries = max(1, open_retries)
        self._retry_delay = retry_delay_s

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        # Explicit 64-bit safe signatures to prevent pointer/handle truncation
        self._user32.OpenClipboard.argtypes = [wintypes.HWND]
        self._user32.OpenClipboard.restype = wintypes.BOOL
        self._user32.CloseClipboard.argtypes = []
        self._user32.CloseClipboard.restype = wintypes.BOOL
        self._user32.EmptyClipboard.argtypes = []
        self._user32.EmptyClipboard.restype = wintypes.BOOL
        self._user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        self._user32.SetClipboardData.restype = wintypes.HANDLE
        self._user32.GetClipboardData.argtypes = [wintypes.UINT]
        self._user32.GetClipboardData.restype = wintypes.HANDLE
        self._user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        self._user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        self._user32.GetClipboardSequenceNumber.argtypes = []
        self._user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
        self._user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
        self._user32.RegisterClipboardFormatW.restype = wintypes.UINT

        self._kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        self._kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        self._kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalSize.restype = ctypes.c_size_t
        self._kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalLock.restype = wintypes.LPVOID
        self._kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalUnlock.restype = wintypes.BOOL
        self._kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalFree.restype = wintypes.HGLOBAL

        self._cf_png = int(self._user32.RegisterClipboardFormatW("PNG"))

    def get_sequence(self) -> int:
        return int(self._user32.GetClipboardSequenceNumber())

    def _read_native_bitmap(self) -> Image.Image | None:
        """Read PNG or CF_DIB directly via Win32 API so CF_HDROP (file path) cannot shadow screenshot bitmaps."""
        candidates: list[tuple[int, str]] = []
        if self._cf_png:
            candidates.append((self._cf_png, "PNG"))
        candidates.append((CF_DIB, "DIB"))

        # Quick check without holding clipboard open if neither format exists
        if not any(bool(self._user32.IsClipboardFormatAvailable(fmt)) for fmt, _ in candidates):
            return None

        payload: tuple[str, bytes] | None = None
        self._open_with_retry()
        try:
            for fmt, fmt_name in candidates:
                if not self._user32.IsClipboardFormatAvailable(fmt):
                    continue
                hmem = self._user32.GetClipboardData(fmt)
                if not hmem:
                    continue
                size = int(self._kernel32.GlobalSize(hmem))
                if size <= 0:
                    continue
                ptr = self._kernel32.GlobalLock(hmem)
                if not ptr:
                    continue
                try:
                    raw = ctypes.string_at(ptr, size)
                finally:
                    self._kernel32.GlobalUnlock(hmem)
                payload = (fmt_name, raw)
                break
        finally:
            self._user32.CloseClipboard()

        if payload is None:
            return None
        fmt_name, raw = payload
        img = Image.open(io.BytesIO(raw), formats=[fmt_name])
        img.load()
        return img.convert("RGB")

    def read_image(self) -> Image.Image | None:
        from PIL import ImageGrab

        try:
            native = self._read_native_bitmap()
            if native is not None:
                return native
        except Exception:
            pass

        last_err: Exception | None = None
        for attempt in range(self._retries):
            try:
                data = ImageGrab.grabclipboard()
                if isinstance(data, Image.Image):
                    return data.convert("RGB")
                return None
            except OSError as exc:
                last_err = exc
                if attempt + 1 < self._retries:
                    time.sleep(self._retry_delay)
        if last_err is not None:
            raise last_err
        return None

    def _alloc_global(self, payload: bytes) -> int:
        hmem = self._kernel32.GlobalAlloc(GMEM_MOVEABLE, len(payload))
        if not hmem:
            raise ctypes.WinError(ctypes.get_last_error())
        ptr = self._kernel32.GlobalLock(hmem)
        if not ptr:
            err = ctypes.get_last_error()
            self._kernel32.GlobalFree(hmem)
            raise ctypes.WinError(err)
        try:
            ctypes.memmove(ptr, payload, len(payload))
        finally:
            self._kernel32.GlobalUnlock(hmem)
        return int(hmem)

    def _open_with_retry(self) -> None:
        for attempt in range(self._retries):
            if self._user32.OpenClipboard(None):
                return
            if attempt + 1 < self._retries:
                time.sleep(self._retry_delay)
        raise ctypes.WinError(ctypes.get_last_error())

    def write_image(self, image: Image.Image) -> int:
        dib_bytes = encode_dib_bytes(image)
        png_bytes = encode_png_bytes(image)

        self._open_with_retry()
        try:
            if not self._user32.EmptyClipboard():
                raise ctypes.WinError(ctypes.get_last_error())

            # Provide both CF_DIB (universal Win32 apps) and PNG (modern browsers/IM clients)
            formats: list[tuple[int, bytes]] = [(CF_DIB, dib_bytes)]
            if self._cf_png:
                formats.append((self._cf_png, png_bytes))

            for fmt, payload in formats:
                hmem = self._alloc_global(payload)
                if not self._user32.SetClipboardData(fmt, hmem):
                    err = ctypes.get_last_error()
                    self._kernel32.GlobalFree(hmem)
                    raise ctypes.WinError(err)
        finally:
            self._user32.CloseClipboard()

        return self.get_sequence()


class MacOSClipboard:
    """macOS clipboard image backend using Pillow ImageGrab + AppleScript."""

    def get_sequence(self) -> int | None:
        return None

    def read_image(self) -> Image.Image | None:
        from PIL import ImageGrab

        data = ImageGrab.grabclipboard()
        if isinstance(data, Image.Image):
            return data.convert("RGB")
        return None

    def write_image(self, image: Image.Image) -> int | None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            image.convert("RGB").save(tmp_path, format="PNG")
            script = f'set the clipboard to (read (POSIX file "{tmp_path.as_posix()}") as «class PNGf»)'
            subprocess.run(["osascript", "-e", script], check=True)
        finally:
            tmp_path.unlink(missing_ok=True)
        return None


def create_default_clipboard() -> ClipboardBackend:
    system = platform.system()
    if system == "Windows":
        return WindowsClipboard()
    if system == "Darwin":
        return MacOSClipboard()
    raise RuntimeError(
        f"Clipboard auto-redaction is not yet supported on {system} "
        "(currently supports Windows natively and macOS)."
    )


class WindowsHotkeyListener:
    """Non-blocking single-thread Win32 global hotkey helper.

    Default bindings avoid VS Code / browser shortcuts:
    - Ctrl+Alt+Shift+P: toggle pause/resume
    - Ctrl+Alt+Shift+Z: restore the last original (unredacted) screenshot to clipboard
    """

    ID_TOGGLE_PAUSE = 1
    ID_RESTORE_LAST = 2

    def __init__(self) -> None:
        self._active_ids: list[int] = []
        self._user32 = None
        self._msg_cls = None
        if platform.system() == "Windows":
            from ctypes import wintypes

            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            self._user32.RegisterHotKey.restype = wintypes.BOOL
            self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            self._user32.UnregisterHotKey.restype = wintypes.BOOL
            self._user32.PeekMessageW.argtypes = [
                ctypes.POINTER(wintypes.MSG),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ]
            self._user32.PeekMessageW.restype = wintypes.BOOL
            self._msg_cls = wintypes.MSG

    def register(self) -> dict[str, bool]:
        status = {"pause": False, "restore": False}
        if self._user32 is None:
            return status
        mods = MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT
        if self._user32.RegisterHotKey(None, self.ID_TOGGLE_PAUSE, mods, VK_P):
            self._active_ids.append(self.ID_TOGGLE_PAUSE)
            status["pause"] = True
        if self._user32.RegisterHotKey(None, self.ID_RESTORE_LAST, mods, VK_Z):
            self._active_ids.append(self.ID_RESTORE_LAST)
            status["restore"] = True
        return status

    def poll(self) -> list[str]:
        if self._user32 is None or not self._active_ids or self._msg_cls is None:
            return []
        actions: list[str] = []
        msg = self._msg_cls()
        while self._user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
            if msg.wParam == self.ID_TOGGLE_PAUSE:
                actions.append("toggle_pause")
            elif msg.wParam == self.ID_RESTORE_LAST:
                actions.append("restore_last")
        return actions

    def unregister(self) -> None:
        if self._user32 is None:
            return
        for hid in self._active_ids:
            self._user32.UnregisterHotKey(None, hid)
        self._active_ids.clear()


def play_notify_beep() -> None:
    if platform.system() == "Windows":
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_OK)
        except Exception:
            pass
