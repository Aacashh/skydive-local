"""Safe, OS-guarded Win32 clipboard utilities with secret redaction.

Importable on any platform (non-Windows calls degrade cleanly to no-ops/None).
"""
from __future__ import annotations

import re
import sys
from typing import Optional

__all__ = [
    "get_clipboard_sequence",
    "read_clipboard_text",
    "write_clipboard_text",
    "sanitize_clipboard_preview",
]

_SECRET_PATTERNS = re.compile(
    r"(?:"
    r"\bsk-[A-Za-z0-9_-]{16,}\b|"
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bAIza[0-9A-Za-z_-]{30,}\b|"
    r"\bBearer\s+[A-Za-z0-9._-]{20,}\b|"
    r"\b(?:password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*\S+"
    r")",
    re.IGNORECASE,
)


def get_clipboard_sequence() -> int:
    """Return the Windows clipboard sequence number (0 on non-Windows or error)."""
    if sys.platform != "win32":
        return 0
    try:
        import ctypes as ct
        from ctypes import wintypes as w

        user32 = ct.WinDLL("user32", use_last_error=True)
        user32.GetClipboardSequenceNumber.argtypes = ()
        user32.GetClipboardSequenceNumber.restype = w.DWORD
        return int(user32.GetClipboardSequenceNumber() or 0)
    except Exception:
        return 0


def read_clipboard_text(*, max_chars: int = 2000) -> Optional[str]:
    """Safely read Unicode text from the Windows clipboard without altering it."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes as ct
        from ctypes import wintypes as w

        user32 = ct.WinDLL("user32", use_last_error=True)
        kernel32 = ct.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = (w.HWND,)
        user32.OpenClipboard.restype = w.BOOL
        user32.CloseClipboard.argtypes = ()
        user32.CloseClipboard.restype = w.BOOL
        user32.IsClipboardFormatAvailable.argtypes = (w.UINT,)
        user32.IsClipboardFormatAvailable.restype = w.BOOL
        user32.GetClipboardData.argtypes = (w.UINT,)
        user32.GetClipboardData.restype = w.HANDLE
        kernel32.GlobalLock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalLock.restype = ct.c_void_p
        kernel32.GlobalUnlock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalUnlock.restype = w.BOOL

        CF_UNICODETEXT = 13
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        if not user32.OpenClipboard(None):
            return None
        try:
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                raw = ct.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
        if raw is None:
            return None
        if max_chars > 0 and len(raw) > max_chars:
            return raw[:max_chars]
        return raw
    except Exception:
        return None


def write_clipboard_text(text: str) -> bool:
    """Safely write Unicode text to the Windows clipboard."""
    if sys.platform != "win32" or text is None or "\x00" in text:
        return False
    try:
        import ctypes as ct
        from ctypes import wintypes as w

        user32 = ct.WinDLL("user32", use_last_error=True)
        kernel32 = ct.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = (w.HWND,)
        user32.OpenClipboard.restype = w.BOOL
        user32.CloseClipboard.argtypes = ()
        user32.CloseClipboard.restype = w.BOOL
        user32.EmptyClipboard.argtypes = ()
        user32.EmptyClipboard.restype = w.BOOL
        user32.SetClipboardData.argtypes = (w.UINT, w.HANDLE)
        user32.SetClipboardData.restype = w.HANDLE
        kernel32.GlobalAlloc.argtypes = (w.UINT, ct.c_size_t)
        kernel32.GlobalAlloc.restype = w.HGLOBAL
        kernel32.GlobalLock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalLock.restype = ct.c_void_p
        kernel32.GlobalUnlock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalUnlock.restype = w.BOOL

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002

        clip_text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        raw = (clip_text + "\x00").encode("utf-16-le")
        hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw))
        if not hmem:
            return False
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            return False
        ct.memmove(ptr, raw, len(raw))
        kernel32.GlobalUnlock(hmem)

        if not user32.OpenClipboard(None):
            return False
        try:
            user32.EmptyClipboard()
            res = user32.SetClipboardData(CF_UNICODETEXT, hmem)
            return bool(res)
        finally:
            user32.CloseClipboard()
    except Exception:
        return False


def sanitize_clipboard_preview(
    text: Optional[str],
    *,
    max_chars: int = 140,
    redact: bool = False,
) -> str:
    """Return a safe single-line clipboard preview, redacting secrets/passwords."""
    if not text:
        return ""
    if redact:
        return "[redacted]"
    clean = " ".join(str(text).replace('"', "'").split()).strip()
    if not clean:
        return ""
    if _SECRET_PATTERNS.search(clean):
        return "[redacted]"
    if len(clean) > max_chars:
        return clean[: max_chars - 1] + "…"
    return clean
