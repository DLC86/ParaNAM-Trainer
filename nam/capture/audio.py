"""
Audio device enumeration and simultaneous playback/recording.

Everything hardware-facing hides behind the :class:`PlaybackRecorder` protocol so the
capture session (and its tests) can run against a fake recorder without opening a
stream. ``sounddevice`` is imported lazily: enumerating or streaming only happens on
user action, and the GUI must be able to start even if PortAudio is unhappy.
"""

from __future__ import annotations

import contextlib as _contextlib
import math as _math
import os as _os
import sys as _sys
import time as _time
from dataclasses import dataclass as _dataclass
from typing import Callable as _Callable
from typing import Literal
from typing import Optional as _Optional
from typing import Protocol as _Protocol
from typing import Tuple as _Tuple
from typing import Union as _Union

import numpy as _np

VERIFIED_TIMESTAMP_NOTICE = (
    "loopback timing checks passed. Driver timestamps may be unreliable."
)


def _enable_asio_on_windows() -> None:
    """
    Ask ``sounddevice`` for its ASIO-enabled PortAudio build, on Windows only.

    ASIO is the only Windows backend this app supports: the only one with
    DAW-comparable round-trip latency, and the only one presenting an interface as a
    single duplex device. The rest split it in two and so never survive the device
    picker's duplex filter, which excludes them for free.

    ``sounddevice`` picks its DLL when first imported and reads this variable then, so
    this must run before any ``import sounddevice`` -- hence module scope, which every
    other reference in this module being lazy makes sufficient.

    ``sounddevice`` checks only that the variable exists, so ``SD_ENABLE_ASIO=0`` still
    selects ASIO. ``setdefault`` leaves an explicit setting alone, but there is no
    value that acts as an off switch.
    """
    if _sys.platform == "win32":
        _os.environ.setdefault("SD_ENABLE_ASIO", "1")


_enable_asio_on_windows()


# CoInitializeEx apartment flag, and the two HRESULTs that own a matching
# CoUninitialize: S_OK means this call created the apartment, S_FALSE that the thread
# was already in one. Anything else -- RPC_E_CHANGED_MODE above all, meaning the thread
# is already in a different apartment model -- is not ours to undo.
_COINIT_APARTMENTTHREADED = 0x2
_S_OK = 0
_S_FALSE = 1


@_contextlib.contextmanager
def asio_com_apartment():
    """
    Put the calling thread in a single-threaded COM apartment for the duration of the
    block, on Windows. A no-op everywhere else.

    ASIO drivers are in-process COM servers, loaded when a stream is *opened*, on
    whichever thread opens it. A thread with no apartment cannot load one, which
    PortAudio surfaces as ``Unanticipated host error ... 'Failed to load ASIO
    driver'``. Python's main thread lands in an apartment incidentally, so only the
    capture QThread needs this.

    Reinitialising PortAudio on the worker thread is the intuitive fix and the wrong
    one: ``Pa_Initialize`` is reference-counted so it does nothing while PortAudio is
    up, and forcing a real one binds the driver to a thread that dies with the capture,
    after which the main thread can no longer open a stream.
    """
    if _sys.platform != "win32":
        yield
        return

    import ctypes

    try:
        ole32 = ctypes.windll.ole32
        # ctypes defaults restype to c_int, so the HRESULT arrives already signed.
        result = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    except (AttributeError, OSError):
        # COM could not be reached at all. The apartment is a precondition, not the
        # job, so let the capture be attempted rather than failing before it starts.
        yield
        return

    try:
        yield
    finally:
        # Only unwind an apartment this call actually entered.
        if result in (_S_OK, _S_FALSE):
            ole32.CoUninitialize()


# Suggested stream latency: seconds, or one of PortAudio's per-device presets.
_Latency = _Union[float, Literal["low", "high"]]

# Offered latency settings, coarsest first, as ``(label, value)``. sounddevice's own
# default is "high", which is why the capture app measured a ~150 ms round trip before
# this was settable; PortAudio's high-latency suggestion for an interface can be an
# order of magnitude above what the same hardware does in a DAW (an iD44 asks for 0.1 s
# on the input alone). A tighter setting costs dropout headroom, not accuracy -- and a
# dropout is caught, see :class:`AudioDropoutError`.
#
# Note that these interact with the block size rather than adding to it: once the
# latency hint is small, a large ``blocksize`` puts it back, because PortAudio inserts
# its own ring buffer when the requested block does not match the device's. A tight
# latency wants "Auto" or a small block size.
LATENCY_CHOICES: _Tuple[_Tuple[str, _Latency], ...] = (
    ("System default (safest)", "high"),
    ("Low (device default)", "low"),
    ("5 ms", 0.005),
    ("2 ms", 0.002),
)


class _CallbackTimingGuard:
    """Reject callback timestamp resets or large gaps when the host exposes them."""

    _FIELDS = ("inputBufferAdcTime", "outputBufferDacTime")

    def __init__(self, sample_rate: int):
        self.sample_rate = float(sample_rate)
        self.position = 0
        self.previous = {}
        self.suspect = {}

    def check(self, frames: int, timing) -> None:
        if frames <= 0:
            raise AudioDropoutError("The audio driver delivered an empty callback block.")
        position = self.position
        self.position += frames
        discontinuity = None
        for field in self._FIELDS:
            value = getattr(timing, field, None)
            if value is None:
                continue
            current = float(value)
            # Zero, missing and repeated values can be stale driver metadata.
            if current == 0 or not _math.isfinite(current):
                continue
            previous = self.previous.get(field)
            if previous is not None:
                old_time, old_position = previous
                delta = current - old_time
                expected = (position - old_position) / self.sample_rate
                # Keep the last trusted anchor until a later callback confirms
                # the jump or returns to the original sample timeline.
                pending = self.suspect.get(field)
                if pending is not None:
                    suspect_time, suspect_position = pending
                    hop = current - suspect_time
                    if hop == 0:
                        continue
                    hop_expected = (position - suspect_position) / self.sample_rate
                    hop_error = abs(hop - hop_expected)
                    if (
                        hop > 0
                        and hop_error <= max(0.002, hop_expected * 0.25)
                        and hop_error < abs(delta - expected)
                    ):
                        jump = suspect_time - old_time
                        jump_expected = (suspect_position - old_position) / self.sample_rate
                        if discontinuity is None or suspect_position < discontinuity.frame:
                            discontinuity = _CallbackTimestampJump(
                                f"Consecutive callbacks confirmed that the audio driver's "
                                f"{field} timestamp jumped by {jump:.6f} seconds "
                                f"(expected about {jump_expected:.6f}).",
                                position, suspect_position, frames, self.sample_rate,
                            )
                        self.suspect.pop(field, None)
                        self.previous[field] = (current, position)
                        continue
                if delta == 0:
                    continue
                if delta < 0 or delta > expected + max(0.02, expected * 2.0):
                    self.suspect[field] = (current, position)
                    continue
                self.suspect.pop(field, None)
            self.previous[field] = (current, position)
        if discontinuity is not None:
            raise discontinuity


def validate_recording(recording, expected_shape, *, label="recording"):
    """Validate captured samples outside the real-time callback."""
    array = _np.asarray(recording)
    if array.shape != tuple(expected_shape):
        raise AudioDeviceError(
            f"Recorder returned {label} shape {array.shape}; expected {tuple(expected_shape)}"
        )
    if not _np.isfinite(array).all():
        raise AudioDropoutError(
            f"The {label} contains NaN or infinite samples. The capture was not saved; "
            "check the audio driver and reconnect the interface before retrying."
        )
    return array


class CaptureCancelled(Exception):
    """
    Raised when the user cancels an in-flight capture.
    """

    pass


class AudioDeviceError(RuntimeError):
    pass


class AudioDropoutError(AudioDeviceError):
    """
    The stream dropped samples: PortAudio reported an input overflow (recorded audio
    was lost) or an output underflow (a gap in what was played).

    A capture this happens to is silently wrong -- a hole somewhere in the middle that
    no delay measurement or QA level check would notice -- so it is raised rather than
    returned, and the capture is refused. It is the counterweight to a low
    ``latency`` setting: small buffers are what make dropouts possible in the first
    place, and without this check lowering the latency would trade a known, measurable
    delay for silent data corruption.
    """

    pass


class _CallbackTimestampJump(AudioDropoutError):
    """A discontinuity in callback metadata, with no dropout flag required."""

    def __init__(
        self, message: str, frames_played: int, frame: int, blocksize: int, rate: float
    ):
        super().__init__(f"{message} The capture was not saved.")
        self.detail = message
        self.frames_played = frames_played
        self.frame = frame
        self.blocksize = blocksize
        self.seconds = frame / rate


# A dB value low enough to stand in for silence without producing -inf, which would
# break JSON round-tripping and numeric formatting.
DBFS_FLOOR = -120.0


def peak_to_dbfs(peak: float) -> float:
    """
    Convert a linear peak amplitude (0-1 full scale) to dBFS, where 0 dBFS is full
    scale and level drops negative from there. Floored at ``DBFS_FLOOR`` so silence
    doesn't produce -inf.
    """
    if peak <= 0:
        return DBFS_FLOOR
    return max(20.0 * float(_np.log10(peak)), DBFS_FLOOR)


@_dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


@_dataclass(frozen=True)
class CoreAudioDevicePair:
    """Two independent Core Audio endpoints presented as one UI routing choice."""

    input: DeviceInfo
    output: DeviceInfo

    @property
    def host_api(self):
        return "Core Audio"

    @property
    def name(self):
        return f"{self.input.name} → {self.output.name}"

    @property
    def index(self):
        return self.input.index

    @property
    def max_input_channels(self):
        return self.input.max_input_channels

    @property
    def max_output_channels(self):
        return self.output.max_output_channels

    @property
    def default_samplerate(self):
        return self.input.default_samplerate


def device_indices(device):
    if isinstance(device, CoreAudioDevicePair):
        return device.input.index, device.output.index
    return device.index, device.index


def device_names(device):
    if isinstance(device, CoreAudioDevicePair):
        return device.input.name, device.output.name
    return device.name, device.name


def list_devices(refresh: bool = False) -> list[DeviceInfo]:
    """
    Enumerate the audio devices PortAudio currently sees.

    PortAudio reads each device's ``default_samplerate`` (and the rest of the table)
    once when it initialises and caches it, so a sample rate changed in the OS while
    the app is running is not reflected until PortAudio is reinitialised. Pass
    ``refresh=True`` to force that reinitialisation and pick up such changes.
    """
    import sounddevice as sd

    if refresh:
        # No streams are open on the refresh path, so terminating and reinitialising
        # PortAudio is safe and is the only way to re-read the current device table.
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    host_apis = sd.query_hostapis()
    devices = []
    for index, device in enumerate(sd.query_devices()):
        devices.append(
            DeviceInfo(
                index=index,
                name=device["name"],
                host_api=host_apis[device["hostapi"]]["name"],
                max_input_channels=device["max_input_channels"],
                max_output_channels=device["max_output_channels"],
                default_samplerate=device["default_samplerate"],
            )
        )
    return devices


def reports_current_sample_rate(device: DeviceInfo) -> bool:
    """
    Whether ``device.default_samplerate`` means "the rate this hardware is running at".

    For most host APIs it does: the device is locked to a rate chosen in the OS, and a
    capture at a different rate would be resampled or refused -- worth warning about.

    ASIO is the exception. PortAudio never asks the driver what rate it is on; it walks
    a fixed list starting at 44100 and reports the first the driver supports, so an
    iD44 running at 48 kHz reports 44100 permanently. And there would be nothing to
    warn about even if it did, because an ASIO driver retunes to whatever the stream
    asks for. A rate it genuinely cannot do fails at stream open, which beats a warning
    derived from a number that means something else.
    """
    return device.host_api != "ASIO"


def current_device_sample_rates() -> dict[str, float]:
    """
    Map device name -> its *current* nominal sample rate in Hz, read live.

    PortAudio latches each device's ``default_samplerate`` when it initialises, so it
    cannot see a rate changed in the OS while the app is running. macOS can be asked
    for the real thing cheaply; nowhere else can, so nowhere else gets live rates.

    Returns an empty dict when it cannot produce live values; callers then fall back to
    :attr:`DeviceInfo.default_samplerate`.
    """
    if _sys.platform == "darwin":
        try:
            return _coreaudio_sample_rates()
        except Exception:
            return {}

    # Off macOS the only way to re-read the rates is to reinitialise PortAudio, and this
    # is polled on a timer. PortAudio enumerates ASIO by loading every installed driver,
    # so a reinit costs ~90 ms of blocked GUI thread and races the capture thread for
    # the same driver. "Refresh devices" still reinitialises, which is where someone who
    # just changed their interface's rate would look anyway.
    return {}


def _coreaudio_sample_rates() -> dict[str, float]:
    import ctypes
    import ctypes.util

    def fourcc(code: str) -> int:
        return (
            (ord(code[0]) << 24)
            | (ord(code[1]) << 16)
            | (ord(code[2]) << 8)
            | ord(code[3])
        )

    class _Addr(ctypes.Structure):
        _fields_ = [
            ("mSelector", ctypes.c_uint32),
            ("mScope", ctypes.c_uint32),
            ("mElement", ctypes.c_uint32),
        ]

    system_object = 1
    scope_global = fourcc("glob")
    element_main = 0
    prop_devices = fourcc("dev#")
    prop_name = fourcc("lnam")
    prop_nominal_rate = fourcc("nsrt")
    utf8 = 0x08000100

    core_audio = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    core_foundation = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    core_foundation.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    core_foundation.CFStringGetCString.restype = ctypes.c_bool

    addr = _Addr(prop_devices, scope_global, element_main)
    size = ctypes.c_uint32(0)
    core_audio.AudioObjectGetPropertyDataSize(
        system_object, ctypes.byref(addr), 0, None, ctypes.byref(size)
    )
    count = size.value // ctypes.sizeof(ctypes.c_uint32)
    device_ids = (ctypes.c_uint32 * count)()
    core_audio.AudioObjectGetPropertyData(
        system_object, ctypes.byref(addr), 0, None, ctypes.byref(size), device_ids
    )

    rates: dict[str, float] = {}
    for device_id in device_ids:
        name_addr = _Addr(prop_name, scope_global, element_main)
        cfstr = ctypes.c_void_p()
        name_size = ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
        if (
            core_audio.AudioObjectGetPropertyData(
                device_id,
                ctypes.byref(name_addr),
                0,
                None,
                ctypes.byref(name_size),
                ctypes.byref(cfstr),
            )
            != 0
            or not cfstr.value
        ):
            continue
        buffer = ctypes.create_string_buffer(256)
        ok = core_foundation.CFStringGetCString(cfstr, buffer, 256, utf8)
        core_foundation.CFRelease(cfstr)
        if not ok:
            continue
        name = buffer.value.decode("utf-8", "replace")

        rate_addr = _Addr(prop_nominal_rate, scope_global, element_main)
        rate = ctypes.c_double(0)
        rate_size = ctypes.c_uint32(ctypes.sizeof(ctypes.c_double))
        if (
            core_audio.AudioObjectGetPropertyData(
                device_id,
                ctypes.byref(rate_addr),
                0,
                None,
                ctypes.byref(rate_size),
                ctypes.byref(rate),
            )
            == 0
            and rate.value > 0
        ):
            rates[name] = rate.value
    return rates


def find_device(
    name: str,
    *,
    kind: str,
    host_api: _Optional[str] = None,
) -> DeviceInfo:
    """
    Resolve a stored device name to today's device table. Names are stored instead of
    indices because indices shift as hardware comes and goes.

    :param kind: "input" or "output" — the direction the device must support.
    """
    if kind not in ("input", "output"):
        raise ValueError(f"kind must be 'input' or 'output'; got {kind!r}")
    candidates = [
        device
        for device in list_devices()
        if device.name == name
        and (host_api is None or device.host_api == host_api)
        and (
            device.max_input_channels > 0
            if kind == "input"
            else device.max_output_channels > 0
        )
    ]
    if len(candidates) == 0:
        available = ", ".join(
            sorted(
                {
                    device.name
                    for device in list_devices()
                    if (
                        device.max_input_channels > 0
                        if kind == "input"
                        else device.max_output_channels > 0
                    )
                }
            )
        )
        raise AudioDeviceError(
            f"No {kind} device named {name!r}"
            + (f" on host API {host_api!r}" if host_api else "")
            + f". Available: {available}"
        )
    return candidates[0]


class PlaybackRecorder(_Protocol):
    def playrec(
        self,
        playback: _np.ndarray,
        sample_rate: int,
        *,
        output_device: _Optional[int] = None,
        input_device: _Optional[int] = None,
        output_channel: int = 1,
        send_outputs=(),
        input_channel: int = 1,
        input_channels: _Optional[tuple[int, ...]] = None,
        loopback_output_channel: _Optional[int] = None,
        loopback_input_channel: _Optional[int] = None,
        loopback_playback: _Optional[_np.ndarray] = None,
        verify_asio_timing: bool = True,
        monitor_return_enabled: bool | _Callable[[], bool] = False,
        monitor_output_left: _Optional[int] = None,
        monitor_output_right: _Optional[int] = None,
        blocksize: int = 0,
        latency: _Latency = "low",
        host_api: _Optional[str] = None,
        progress: _Optional[_Callable[[float], None]] = None,
        cancel: _Optional[_Callable[[], bool]] = None,
        meter: _Optional[_Callable[[float, float, float, float], None]] = None,
        on_timing_recording=None,
        timing_warnings=None,
    ) -> _Tuple[_np.ndarray, _Optional[_np.ndarray]]:
        """
        Play ``playback`` (mono, float32 in [-1, 1]) on ``output_channel`` (1-based)
        of the output device while recording ``input_channel`` of the input device.

        Returns ``(recording, loopback_recording)``, both mono and time-aligned with
        the playback. When ``loopback_output_channel``/``loopback_input_channel`` are
        given, ``loopback_playback`` (mono, same length as ``playback``) is played on
        the loopback output channel and that input channel is returned as the second
        element; otherwise ``loopback_recording`` is ``None``. The loopback channels
        must differ from the primary channels and share the same devices.

        ``blocksize`` and ``latency`` set the stream's block size in frames (0 = let
        PortAudio choose) and its suggested latency in seconds, or one of PortAudio's
        per-device presets ("low"/"high"). Together they set the round-trip delay; see
        :data:`LATENCY_CHOICES`.

        ``progress`` is called with a fraction in [0, 1]; ``cancel`` is polled and a
        truthy return aborts the stream by raising :class:`CaptureCancelled`.
        ``meter`` receives linear send, return, loopback-send and loopback-return
        peak levels from the polling thread, never the real-time callback.

        Raises :class:`AudioDropoutError` if the stream over- or underflowed, since the
        recording is then silently missing samples.
        """
        ...


def _device_channels(index: _Optional[int], *, kind: str) -> int:
    """
    Number of channels the device exposes in ``kind`` ("input" or "output"). ``None``
    means PortAudio's default device for that direction.
    """
    import sounddevice as sd

    info = sd.query_devices(kind=kind) if index is None else sd.query_devices(index)
    return int(info[f"max_{kind}_channels"])


def _raise_on_dropout(status, *, latency: _Latency, blocksize: int) -> None:
    """
    Turn PortAudio's accumulated callback status flags into an
    :class:`AudioDropoutError`, or return quietly if the stream ran clean.

    Only the two flags that mean lost audio on a callback duplex stream are fatal:
    ``input_overflow`` (recorded samples discarded) and ``output_underflow`` (silence
    inserted into the playback). ``input_underflow``/``output_overflow`` are artefacts
    of PortAudio's blocking read/write API and never indicate a problem here, and
    ``priming_output`` is normal at stream start.
    """
    lost_input = bool(getattr(status, "input_overflow", False))
    lost_output = bool(getattr(status, "output_underflow", False))
    if not (lost_input or lost_output):
        return
    what = []
    if lost_input:
        what.append("recorded samples were dropped")
    if lost_output:
        what.append("gaps were played into the output")
    raise AudioDropoutError(
        f"The audio stream could not keep up: {' and '.join(what)}. The capture is "
        "missing audio and was not saved. Raise 'Stream latency' (currently "
        f"{latency!r}) or the buffer size (currently "
        f"{'Auto' if blocksize == 0 else blocksize}) in Audio settings, close other "
        "audio applications, and capture again."
    )


class SounddeviceRecorder:
    def __init__(self):
        self._asio = None
        self._persistent_host = None

    @property
    def actual_blocksize(self):
        return None if self._asio is None else self._asio.actual_blocksize

    def close(self):
        if self._asio is not None:
            self._asio.close()
            self._asio = None
        self._persistent_host = None

    def reserve(self, *, host_api, on_error, **settings):
        from ._asio_stream import AsioRecorder

        if self._asio is None or self._persistent_host != host_api:
            self.close()
            self._asio = AsioRecorder(native_asio=host_api == "ASIO")
            self._persistent_host = host_api
        self._asio.reserve(on_error, **settings)

    def set_idle_callback(self, callback, *, amplitude=None, meter=None, input_meter=None, output_meter=None):
        if self._asio is not None:
            self._asio.idle_callback = callback
            self._asio.native_idle = (
                (amplitude, meter, input_meter, output_meter) if amplitude is not None and meter is not None else None
            )

    def set_calibration(self, worker):
        if self._asio is None or not self._asio.thread.is_alive():
            if worker is not None:
                raise AudioDeviceError("The persistent audio stream is unavailable.")
            return
        self._asio.calibration = worker

    _POLL_MS = 50

    def playrec(
        self,
        playback: _np.ndarray,
        sample_rate: int,
        *,
        output_device: _Optional[int] = None,
        input_device: _Optional[int] = None,
        output_channel: int = 1,
        send_outputs=(),
        input_channel: int = 1,
        input_channels: _Optional[tuple[int, ...]] = None,
        loopback_output_channel: _Optional[int] = None,
        loopback_input_channel: _Optional[int] = None,
        loopback_playback: _Optional[_np.ndarray] = None,
        verify_asio_timing: bool = True,
        monitor_return_enabled: bool | _Callable[[], bool] = False,
        monitor_output_left: _Optional[int] = None,
        monitor_output_right: _Optional[int] = None,
        blocksize: int = 0,
        latency: _Latency = "low",
        host_api: _Optional[str] = None,
        progress: _Optional[_Callable[[float], None]] = None,
        cancel: _Optional[_Callable[[], bool]] = None,
        meter=None,
        on_timing_recording=None,
        timing_warnings=None,
    ) -> _Tuple[_np.ndarray, _Optional[_np.ndarray]]:
        import sounddevice as sd

        if input_channel is None or output_channel is None:
            raise AudioDeviceError(
                "Select a Send output and Return input before capturing audio."
            )
        playback = _np.asarray(playback, dtype=_np.float32)
        from ._send_outputs import send_output_gains
        sends = send_output_gains(send_outputs, main_channel=output_channel,
                                  loopback_channel=loopback_output_channel,
                                  peak=float(_np.max(_np.abs(playback))) if playback.size else 0.0)
        use_verified_loopback = (
            verify_asio_timing
            and loopback_playback is not None
            and loopback_input_channel is not None
            and loopback_output_channel is not None
        )
        if host_api == "ASIO" or use_verified_loopback or (
            self._asio is not None and self._persistent_host == host_api
        ):
            from ._asio_stream import AsioRecorder

            if self._asio is None or self._persistent_host != host_api:
                self.close()
                self._asio = AsioRecorder(native_asio=host_api == "ASIO")
                self._persistent_host = host_api
            main, loopback = self._asio.playrec(
                playback=playback,
                sample_rate=sample_rate,
                input_device=input_device,
                output_device=output_device,
                input_channel=input_channel,
                **({"input_channels": input_channels} if input_channels is not None else {}),
                output_channel=output_channel,
                **({"send_outputs": send_outputs} if send_outputs else {}),
                loopback_input_channel=loopback_input_channel,
                loopback_output_channel=loopback_output_channel,
                loopback_playback=loopback_playback,
                verify_asio_timing=verify_asio_timing,
                monitor_return_enabled=monitor_return_enabled,
                monitor_output_left=monitor_output_left,
                monitor_output_right=monitor_output_right,
                blocksize=blocksize,
                latency=latency,
                progress=progress,
                cancel=cancel,
                **({"meter": meter} if meter is not None else {}),
                on_timing_recording=on_timing_recording,
                timing_warnings=timing_warnings,
            )
            return main, loopback

        self.close()
        if playback.ndim != 1:
            raise ValueError(f"Expected mono playback; got shape {playback.shape}")

        use_loopback = (
            loopback_output_channel is not None and loopback_input_channel is not None
        )
        if use_loopback:
            if loopback_playback is None:
                raise ValueError(
                    "loopback_playback is required when loopback channels are set."
                )
            loopback_playback = _np.asarray(loopback_playback, dtype=_np.float32)
            if loopback_playback.shape != playback.shape:
                raise ValueError(
                    f"loopback_playback shape {loopback_playback.shape} must match the "
                    f"playback shape {playback.shape}."
                )

        # Open the device at its full channel width and place the signal on the exact
        # channel index, the way a DAW does. sounddevice's channel *mapping* would
        # instead open only max(mapping) channels; a 1-channel stream on a
        # multichannel interface is routed by CoreAudio to the device's default pair
        # rather than physical output 1, so "output on channel 1" would land
        # elsewhere. Addressing full-width buffers keeps channel numbers literal.
        output_channels = _device_channels(output_device, kind="output")
        input_channels_count = _device_channels(input_device, kind="input")
        if not 1 <= output_channel <= output_channels:
            raise AudioDeviceError(
                f"Output channel {output_channel} is out of range for a device with "
                f"{output_channels} output channels."
            )
        if not 1 <= input_channel <= input_channels_count:
            raise AudioDeviceError(
                f"Input channel {input_channel} is out of range for a device with "
                f"{input_channels_count} input channels."
            )
        if monitor_return_enabled:
            monitors = [
                channel for channel in (monitor_output_left, monitor_output_right)
                if channel is not None
            ]
            if not monitors:
                raise AudioDeviceError(
                    "Select at least one Monitor output in Audio settings to monitor Return."
                )
            if any(not 1 <= channel <= output_channels for channel in monitors):
                raise AudioDeviceError("Monitor output is outside the device's channel range.")
            reserved = {output_channel, *(channel for channel, _ in sends)}
            if use_loopback:
                reserved.add(loopback_output_channel)
            if len(set(monitors)) != len(monitors) or any(
                channel in reserved for channel in monitors
            ):
                raise AudioDeviceError(
                    "Monitor outputs must be distinct from Send and loopback outputs."
                )
        if use_loopback:
            if not 1 <= loopback_output_channel <= output_channels:
                raise AudioDeviceError(
                    f"Loopback output channel {loopback_output_channel} is out of range "
                    f"for a device with {output_channels} output channels."
                )
            if not 1 <= loopback_input_channel <= input_channels_count:
                raise AudioDeviceError(
                    f"Loopback input channel {loopback_input_channel} is out of range "
                    f"for a device with {input_channels_count} input channels."
                )
            if loopback_output_channel == output_channel:
                raise AudioDeviceError(
                    "Loopback output channel must differ from the capture output "
                    f"channel (both {output_channel})."
                )
            if loopback_input_channel == input_channel:
                raise AudioDeviceError(
                    "Loopback input channel must differ from the capture input "
                    f"channel (both {input_channel})."
                )

        playback_frame = _np.zeros((len(playback), output_channels), dtype=_np.float32)
        playback_frame[:, output_channel - 1] = playback
        sends = send_output_gains(send_outputs, main_channel=output_channel,
                                  loopback_channel=loopback_output_channel, maximum=output_channels)
        for channel, gain in sends:
            playback_frame[:, channel - 1] = playback * gain
        if use_loopback:
            playback_frame[:, loopback_output_channel - 1] = loopback_playback

        if input_channels is not None:
            if (not input_channels or len(set(input_channels)) != len(input_channels)
                    or any(type(c) is not int or not 1 <= c <= input_channels_count
                           for c in input_channels)):
                raise AudioDeviceError("Select distinct available capture input channels")
            if use_loopback and loopback_input_channel in input_channels:
                raise AudioDeviceError("The clean loopback cannot also be a capture input")
        recording = _np.empty((len(playback), input_channels_count), dtype=_np.float32)
        position = 0
        dropout = None
        timing_guard = _CallbackTimingGuard(sample_rate)
        timestamp_jumps = []
        review_blocks = []

        def callback(incoming, outgoing, frames, timing, status):
            nonlocal position, dropout
            try:
                outgoing.fill(0)
                if status.input_overflow or status.output_underflow:
                    dropout = status
                    raise sd.CallbackAbort
                try:
                    timing_guard.check(frames, timing)
                except _CallbackTimestampJump as exc:
                    timestamp_jumps.append(exc)
                if incoming.shape[0] < frames or outgoing.shape[0] < frames:
                    raise AudioDropoutError(
                        "The audio driver supplied an incomplete callback block. The capture was not saved."
                    )
                count = min(frames, len(playback) - position)
                end = position + count
                review_blocks.append((position, count))
                outgoing[:count] = playback_frame[position:end]
                monitoring = (
                    monitor_return_enabled() if callable(monitor_return_enabled)
                    else monitor_return_enabled
                )
                if monitoring:
                    # CoreAudio/non-ASIO uses this callback, not AsioRecorder.
                    # Monitor the live Return directly on the chosen physical
                    # outputs, never on Send or the clean loopback.
                    returned = incoming[:count, input_channel - 1]
                    if monitor_output_left is not None:
                        outgoing[:count, monitor_output_left - 1] = returned
                    if monitor_output_right is not None:
                        outgoing[:count, monitor_output_right - 1] = returned
                recording[position:end] = incoming[:count]
                position = end
            except sd.CallbackAbort:
                raise
            except Exception as exc:
                dropout = exc if isinstance(exc, AudioDeviceError) else AudioDropoutError(
                    f"Capture callback failed ({type(exc).__name__}): {exc}"
                )
                raise sd.CallbackAbort from exc
            if position == len(playback):
                raise sd.CallbackStop

        with sd.Stream(
            samplerate=sample_rate,
            device=(input_device, output_device),
            channels=(input_channels_count, output_channels),
            dtype="float32",
            blocksize=blocksize,
            latency=latency,
            callback=callback,
        ) as stream:
            metered = previous = 0
            last_frame = _time.monotonic()
            try:
                while stream.active:
                    if cancel is not None and cancel():
                        raise CaptureCancelled()
                    end = position
                    if end != previous:
                        previous = end
                        last_frame = _time.monotonic()
                    elif end < len(playback) and _time.monotonic() - last_frame > 2:
                        if position == end and stream.active:
                            raise AudioDropoutError(
                                f"The audio stream is active but recording did not advance "
                                f"for 2 seconds ({end}/{len(playback)} samples recorded)."
                            )
                    if progress is not None:
                        progress(end / len(playback))
                    if meter is not None and end > metered:
                        meter(
                            float(_np.max(_np.abs(playback[metered:end]))),
                            float(_np.max(_np.abs(recording[metered:end, input_channel - 1]))),
                            float(_np.max(_np.abs(loopback_playback[metered:end]))) if use_loopback else 0.0,
                            float(_np.max(_np.abs(recording[metered:end, loopback_input_channel - 1])))
                            if use_loopback else 0.0,
                        )
                        metered = end
                    sd.sleep(self._POLL_MS)
                if isinstance(dropout, AudioDeviceError):
                    raise dropout
                _raise_on_dropout(dropout, latency=latency, blocksize=blocksize)
                if position != len(playback):
                    raise AudioDropoutError(
                        f"The audio stream became inactive before recording completed "
                        f"({position}/{len(playback)} samples recorded)."
                    )
            except BaseException:
                stream.abort()
                raise
        if progress is not None:
            progress(1.0)
        main = recording[:, [c - 1 for c in input_channels]].copy() if input_channels is not None else recording[:, input_channel - 1].copy()
        loopback = (
            recording[:, loopback_input_channel - 1].copy()
            if use_loopback
            else None
        )
        from ._asio_stream import review_recording
        review_recording(playback, main, loopback_playback if use_loopback else None,
                         loopback, sample_rate, timestamp_jumps, cancel, blocksize=blocksize,
                         blocks=review_blocks, archive=on_timing_recording, warnings=timing_warnings)
        if meter is not None:
            meter(
                float(_np.max(_np.abs(playback))),
                float(_np.max(_np.abs(main))),
                float(_np.max(_np.abs(loopback_playback))) if use_loopback else 0.0,
                float(_np.max(_np.abs(loopback))) if use_loopback else 0.0,
            )
        return main, loopback

