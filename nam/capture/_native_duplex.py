"""Run PortAudio's sample transfer without entering the Python interpreter."""

import ctypes as ct
import functools
import math
from pathlib import Path
import sys

import numpy as np

from .audio import AudioDeviceError, AudioDropoutError

TEST_CONNECTION_HZ = 1000.0


class BlockTime(ct.Structure):
    _fields_ = [
        ("inputBufferAdcTime", ct.c_double),
        ("outputBufferDacTime", ct.c_double),
        ("frames", ct.c_ulong),
    ]


@functools.lru_cache(maxsize=1)
def capture_runtime():
    filename = {
        "win32": "paranam_capture.dll", "darwin": "libparanam_capture.dylib",
    }.get(sys.platform, "libparanam_capture.so")
    path = Path(__file__).resolve().parents[2] / "paranam" / "native" / filename
    if not path.is_file() and not getattr(sys, "frozen", False):
        return None  # A Python-only source checkout can still use sounddevice.
    try:
        library = ct.CDLL(str(path))
    except OSError as exc:
        raise AudioDeviceError("The native capture engine could not be loaded.") from exc
    handle = ct.c_void_p
    integer = ct.c_int
    count = ct.c_size_t
    block = ct.c_ulong
    for name, result, args in (
        ("new", handle, (integer, integer, block)),
        ("free", None, (handle,)),
        ("idle", None, (handle, integer, integer, integer, integer, ct.c_double)),
        ("idle_levels", None, (handle, ct.c_float, ct.POINTER(ct.c_float))),
        ("input_levels", None, (handle, ct.POINTER(ct.c_float), integer)),
        ("output_levels", None, (handle, ct.POINTER(ct.c_float), integer)),
        ("send_outputs", None, (handle, ct.POINTER(ct.c_float), integer)),
        ("tone", ct.c_uint, (handle, integer, integer, ct.c_float, ct.c_float, ct.c_float)),
        ("tone_read", count, (handle, ct.c_uint, ct.POINTER(ct.c_float), count,
                              ct.POINTER(integer), ct.POINTER(integer))),
        ("monitor", None, (handle, integer)),
        ("start", integer, (handle, handle, handle, handle, handle, count,
                            ct.POINTER(BlockTime), count) + (integer,) * 6),
        ("inputs", integer, (handle, handle, handle, integer)),
        ("cancel", None, (handle,)),
        ("poll", integer, (handle, ct.POINTER(count), ct.POINTER(block))),
        ("finish", integer, (handle, ct.POINTER(count), ct.POINTER(block))),
    ):
        function = getattr(library, "pn_capture_" + name)
        function.restype = result
        function.argtypes = args
    return library


def _channel(settings, key):
    value = settings[key]
    return -1 if value is None else value - 1


class NativeDuplex:
    DONE = 3

    def __init__(self, runtime, ins, outs, expected_block, options):
        import sounddevice as sd

        self.runtime = runtime
        self.expected_block = expected_block
        self.handle = runtime.pn_capture_new(ins, outs, expected_block)
        if not self.handle:
            raise AudioDeviceError("Unable to allocate the native capture engine.")
        self.buffers = None
        self.stream = None
        self._position = ct.c_size_t()
        self._block = ct.c_ulong()
        self._peaks = (ct.c_float * 4)()
        self._input_peaks = (ct.c_float * ins)()
        self._output_peaks = (ct.c_float * outs)()
        self._tone_key = None
        self._tone_generation = 0
        self._tone_samples = np.empty(65536, dtype=np.float32)
        self._tone_bad = ct.c_int()
        self._tone_silent = ct.c_int()
        try:
            self.stream = sd._StreamBase(
                kind="duplex", **options,
                callback=sd._ffi.cast("PaStreamCallback*", ct.cast(
                    runtime.pn_capture_callback, ct.c_void_p
                ).value),
                userdata=sd._ffi.cast("void *", self.handle),
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.stream is not None:
            # PortAudio must finish using the handle before we release it or any
            # pinned NumPy buffers, including after a device or watchdog failure.
            self.stream.close()
            self.stream = None
        if self.handle:
            self.runtime.pn_capture_free(self.handle)
            self.handle = None
        self.buffers = None

    def configure_idle(self, settings):
        channels = tuple(
            _channel(settings, key) for key in (
                "input_channel", "loopback_input_channel", "output_channel", "loopback_output_channel",
            )
        )
        phase_step = math.tau * TEST_CONNECTION_HZ / settings["sample_rate"]
        self.runtime.pn_capture_idle(self.handle, *channels, phase_step)
        from ._send_outputs import send_output_gains
        gains = (ct.c_float * len(self._output_peaks))()
        for channel, gain in send_output_gains(settings.get("send_outputs"), main_channel=settings.get("output_channel"),
                                               loopback_channel=settings.get("loopback_output_channel"), maximum=len(gains)):
            gains[channel - 1] = gain
        self.runtime.pn_capture_send_outputs(self.handle, gains, len(gains))

    def output_levels(self):
        self.runtime.pn_capture_output_levels(self.handle, self._output_peaks, len(self._output_peaks))
        return {channel + 1: float(value) for channel, value in enumerate(self._output_peaks)}

    def idle_levels(self, amplitude):
        self.runtime.pn_capture_idle_levels(self.handle, amplitude, self._peaks)
        main, loop, send, loop_send = self._peaks
        return send, main, loop_send, loop

    def input_levels(self):
        self.runtime.pn_capture_input_levels(self.handle, self._input_peaks, len(self._input_peaks))
        return {channel + 1: float(value) for channel, value in enumerate(self._input_peaks)}

    def calibration_tick(self, worker):
        # All native control calls are serialized on the stream-owning thread.
        if worker is None:
            if self._tone_key is not None:
                self._tone_generation = self.runtime.pn_capture_tone(
                    self.handle, -1, -1, 48000, 1000, 0
                )
                self._tone_key = None
            # Drain stale PCM, including the last callback of a stopped tone.
            self.runtime.pn_capture_tone_read(
                self.handle, self._tone_generation,
                self._tone_samples.ctypes.data_as(ct.POINTER(ct.c_float)),
                len(self._tone_samples), ct.byref(self._tone_bad),
                ct.byref(self._tone_silent),
            )
            return
        frequency, level = worker.parameters
        stopping = worker.stopping.is_set()
        amplitude = 0.0 if stopping or level is None else 10 ** (level / 20)
        key = (worker, frequency, level, stopping)
        if key != self._tone_key:
            self._tone_generation = self.runtime.pn_capture_tone(
                self.handle, worker.input_channel - 1, worker.output_channel - 1,
                worker.rate, frequency, amplitude,
            )
            self._tone_key = key
        size = self.runtime.pn_capture_tone_read(
            self.handle, self._tone_generation,
            self._tone_samples.ctypes.data_as(ct.POINTER(ct.c_float)),
            len(self._tone_samples), ct.byref(self._tone_bad),
            ct.byref(self._tone_silent),
        )
        if stopping:
            if self._tone_silent.value:
                worker.audio_stopped.set()
        elif size or self._tone_bad.value:
            worker.receive(self._tone_samples[:size], bool(self._tone_bad.value),
                           frequency, level)

    def monitor(self, enabled):
        self.runtime.pn_capture_monitor(self.handle, bool(enabled))

    def start(self, main, loop, settings):
        def output():
            buffer = np.empty(len(main), dtype=np.float32)
            buffer.fill(0)  # Commit pages outside the audio callback.
            return buffer

        main = np.ascontiguousarray(main, dtype=np.float32)
        if loop is not None:
            loop = np.ascontiguousarray(loop, dtype=np.float32)
        returned, recorded = output(), None if loop is None else output()
        channels = tuple(_channel(settings, key) for key in (
            "input_channel", "output_channel", "loopback_input_channel",
            "loopback_output_channel", "monitor_output_left", "monitor_output_right",
        ))
        if min(channels[:2]) < 0 or (loop is not None and min(channels[:4]) < 0):
            raise AudioDeviceError("Select the Send, Return and configured loopback channels.")
        # Reserve metadata for variable host buffers as small as 16 frames. The
        # native ASIO route with a requested block size checks it on every block.
        capacity = len(main) // (self.expected_block or 16) + 2
        times = (BlockTime * capacity)()
        ct.memset(times, 1, ct.sizeof(times))
        selected = settings.get("input_channels")
        extra = (np.zeros((len(main), len(selected)), dtype=np.float32)
                 if selected is not None else None)
        indices = None if selected is None else np.asarray(selected, dtype=np.int32) - 1
        if not self.runtime.pn_capture_inputs(
            self.handle, None if extra is None else extra.ctypes.data,
            None if indices is None else indices.ctypes.data, 0 if selected is None else len(selected)
        ):
            raise AudioDeviceError("Unable to configure simultaneous capture inputs")
        buffers = (main, loop, returned, recorded, extra, indices, times)
        pointers = [x.ctypes.data if x is not None else None for x in buffers[:4]]
        if not self.runtime.pn_capture_start(
            self.handle, *pointers, len(main), times, capacity, *channels
        ):
            raise AudioDeviceError("The native capture engine already has a pending recording.")
        self.buffers = buffers
        return (extra if extra is not None else returned), recorded

    def poll(self):
        state = self.runtime.pn_capture_poll(
            self.handle, ct.byref(self._position), ct.byref(self._block)
        )
        return state == self.DONE, self._position.value, self._block.value

    def cancel(self):
        self.runtime.pn_capture_cancel(self.handle)

    def finish(self, expected_block):
        import sounddevice as sd

        count = ct.c_size_t()
        flags = ct.c_ulong()
        error = self.runtime.pn_capture_finish(self.handle, ct.byref(count), ct.byref(flags))
        if error < 0:
            raise AudioDeviceError("The native capture has not finished.")
        times = self.buffers[-1]
        self.buffers = None
        if error == 1:
            raise AudioDeviceError(
                f"ASIO requested {expected_block} samples but the driver uses "
                f"{self._block.value}. Choose a supported native buffer size."
            )
        if error == 4:
            raise AudioDropoutError(
                f"The driver lost audio: {sd.CallbackFlags(flags.value)}. "
                "Increase the buffer and record again."
            )
        if error == 3:
            raise AudioDropoutError("The host supplied too many short callbacks to verify capture timing.")
        if error:
            raise AudioDropoutError("The audio driver supplied an incomplete callback block.")
        return (times[i] for i in range(count.value))
