"""Non-interactive installer worker; progress stays in the installer's window."""

import os
import sys
from pathlib import Path


def _output():
    if sys.stdout is None and sys.platform == "win32":
        # PyInstaller's windowed bootloader clears sys.stdout, but Inno's
        # ExecAndLogOutput still supplies a valid inherited pipe handle.
        import ctypes
        import msvcrt

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.restype = ctypes.c_void_p
        handle = kernel.GetStdHandle(-11)
        if handle and handle != ctypes.c_void_p(-1).value:
            descriptor = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
            sys.stdout = os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)
    return sys.stdout


def configure(selected, cancel_path=None):
    """Remove the former managed NVIDIA runtime when it is safe to do so."""
    from .legacy_gpu_cleanup import remove_legacy_gpu_runtime

    stream = _output()
    remove_legacy_gpu_runtime()
    if stream:
        print("PNGPU|1000|cpugrad GPU/CPU training support is ready",
              file=stream, flush=True)
    return 0
