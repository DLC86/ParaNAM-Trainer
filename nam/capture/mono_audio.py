"""Read-only checks for OS accessibility mono mixing (never on the audio callback)."""
import ctypes as ct
import functools
import subprocess
import sys
import time


class _Address(ct.Structure):
    _fields_ = [("selector", ct.c_uint32), ("scope", ct.c_uint32),
                ("element", ct.c_uint32)]


def _fourcc(value):
    return int.from_bytes(value.encode("ascii"), "big")


@functools.lru_cache(maxsize=1)
def _coreaudio_getter():
    lib = ct.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
    get = lib.AudioObjectGetPropertyData
    get.argtypes = [ct.c_uint32, ct.POINTER(_Address), ct.c_uint32, ct.c_void_p,
                    ct.POINTER(ct.c_uint32), ct.c_void_p]
    get.restype = ct.c_int32
    return get


def _mac_mono():
    address = _Address(_fourcc("stmo"), _fourcc("glob"), 0)
    value = ct.c_uint32()
    size = ct.c_uint32(ct.sizeof(value))
    status = _coreaudio_getter()(1, ct.byref(address), 0, None,
                                 ct.byref(size), ct.byref(value))
    return bool(value.value) if status == 0 and size.value == 4 and value.value in (0, 1) else None


def _windows_mono():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Multimedia\Audio") as key:
        value, kind = winreg.QueryValueEx(key, "AccessibilityMonoMixState")
    return bool(value) if kind == winreg.REG_DWORD and value in (0, 1) else None


def _linux_mono():
    # PipeWire's PulseAudio compatibility server supports a read-only query.
    # Older servers return an error or null. No shell, no preference changes.
    result = subprocess.run(
        ["pactl", "send-message", "/core", "pipewire-pulse:force-mono-output"],
        capture_output=True, text=True, timeout=0.25, check=False,
    )
    if result.returncode == 0:
        return {"true": True, "false": False}.get(result.stdout.strip().lower())
    return None


def mono_enabled():
    """True, False, or None when no reliable query is available."""
    try:
        if sys.platform == "darwin":
            return _mac_mono()
        if sys.platform == "win32":
            return _windows_mono()
        if sys.platform.startswith("linux"):
            return _linux_mono()
    except (OSError, AttributeError, ImportError, ValueError, subprocess.SubprocessError):
        pass
    return None


def mono_blocks(host_api):
    # ASIO and direct ALSA/JACK may bypass the system mixer; warn, not block.
    if sys.platform == "darwin":
        return host_api in (None, "Core Audio")
    if sys.platform == "win32":
        return host_api in ("Windows WASAPI", "Windows DirectSound", "MME")
    return sys.platform.startswith("linux") and "pulse" in (host_api or "").lower()


def mono_message(host_api, *, blocking_only=False):
    if blocking_only and not mono_blocks(host_api):
        return None
    if mono_enabled() is not True:
        return None
    if sys.platform == "darwin":
        setting = 'System Settings > Accessibility > Audio > Play stereo audio as mono'
    elif sys.platform == "win32":
        setting = 'Settings > Accessibility > Audio > Mono audio'
    else:
        setting = 'the mono audio option in your sound/accessibility settings (PipeWire)'
    if mono_blocks(host_api):
        return ("System mono audio is enabled. It can mix Send and Loopback and invalidate "
                "calibration and captures. Disable " + setting + " before continuing.")
    return ("System mono audio is enabled. Your audio driver may bypass the system mixer; "
            "verify independent physical outputs before calibrating or capturing. Disable " + setting + " if needed.")


class MonoGuard:
    """Latch an observed unsafe state for one operation, even if later disabled."""
    def __init__(self, host_api):
        self.host_api = host_api
        self.message = None
        self.next_check = 0.0

    def check(self, *, force=False):
        now = time.monotonic()
        if self.message is None and (force or now >= self.next_check):
            self.next_check = now + (1.0 if sys.platform.startswith("linux") else 0.1)
            self.message = mono_message(self.host_api, blocking_only=True)
        return self.message

    def require(self):
        message = self.check(force=True)
        if message:
            raise ValueError(message)
