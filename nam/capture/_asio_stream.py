"""Persistent duplex recording and loopback-based timing verification."""

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .audio import (
    AudioDeviceError,
    AudioDropoutError,
    CaptureCancelled,
    _CallbackTimestampJump,
    _CallbackTimingGuard,
    _device_channels,
    asio_com_apartment,
)
from ._native_duplex import NativeDuplex, capture_runtime


class _UnstableReference(AudioDeviceError):
    pass


def _timestamp_failure(exc, phase):
    return AudioDeviceError(
        f"Audio timing could not be verified {exc.seconds:.3f} seconds into {phase}. "
        f"{exc.detail} The capture was not saved."
    )


def _verify_timestamp_jumps(playback, recorded, rate, jumps, cancel):
    """Check the waveform at each timestamp jump using the actual loopback response."""
    from scipy.signal import fftconvolve

    from .latency import BlipPreamble

    first, second = BlipPreamble(rate).blip_locations
    error = _timestamp_failure(jumps[0], "the recording")
    search = rate // 2
    if len(recorded) < second + search or not playback[first] or not playback[second]:
        raise error
    # The startup markers are isolated impulses. Their recorded shapes predict the
    # actual converter response, including fractional delay and frequency coloration.
    responses = []
    for marker in (first, second):
        silence = playback[marker - search // 2:marker + search]
        if np.count_nonzero(silence) != 1:
            raise error
        response = recorded[marker:marker + search].astype(np.float64)
        response /= playback[marker]
        responses.append(response)
    delay = int(np.argmax(np.abs(responses[0])))
    taps = delay + max(8, rate // 50)
    if taps >= search or delay != np.argmax(np.abs(responses[1])):
        raise error
    first_response, second_response = (x[:taps] for x in responses)
    impulse = (first_response + second_response) / 2
    energy = np.linalg.norm(impulse)
    if (
        not np.isfinite(energy)
        or energy < 1e-5
        or np.linalg.norm(first_response - second_response) > 0.12 * energy
    ):
        raise error
    fade = max(2, rate // 200)
    impulse[-fade:] *= np.linspace(1, 0, fade)
    for jump in jumps:
        if cancel is not None and cancel():
            raise CaptureCancelled()
        # Cover both input and output at the suspect callback. An output gap can
        # reach the recorded clean input later, after the round-trip delay.
        block = jump.blocksize
        start = jump.frame - block
        end = jump.frames_played + delay + 2 * block
        width = max(128, block // 2)
        end += (start - end) % width
        if start < taps or end + 1 >= len(recorded):
            raise _timestamp_failure(jump, "the recording")
        source = playback[start - taps:end + 1].astype(np.float64)
        predicted = fftconvolve(source, impulse)[taps - 1:taps + end - start + 1]
        # Check short contiguous regions so a dropout followed by a compensating
        # jump cannot disappear into an aggregate timing measurement.
        for offset in range(0, end - start, width):
            actual = recorded[start + offset:start + offset + width].astype(np.float64)
            actual -= actual.mean()
            expected = predicted[offset:offset + width + 2]
            nominal = expected[1:-1]
            power = np.linalg.norm(nominal - nominal.mean())
            residuals = []
            for shift in range(3):
                candidate = expected[shift:shift + width]
                residuals.append(np.linalg.norm(actual - (candidate - candidate.mean())))
            early, aligned, late = residuals
            if (
                not np.isfinite(residuals).all()
                or power < 1e-5 * np.sqrt(width)
                or aligned > 0.12 * power
                or 2 * aligned >= min(early, late)
            ):
                raise _timestamp_failure(jump, "the recording")


def transfer(x, y, rate):
    from scipy.signal import coherence, csd, welch

    f, power = welch(x, fs=rate, nperseg=2048)
    _, cross = csd(x, y, fs=rate, nperseg=2048)
    with np.errstate(divide="ignore", invalid="ignore"):
        _, coherent = coherence(x, y, fs=rate, nperseg=2048)
    return f, cross / np.maximum(power, 1e-30), power, coherent


def relative_delay(current, reference, rate):
    """Compare only well-excited, coherent frequencies on the clean loopback."""
    f, response, power, coherent = current
    mask = (
        (coherent > 0.98)
        & (reference[3] > 0.98)
        & (power > max(power) * 1e-5)
        & (reference[2] > max(reference[2]) * 1e-5)
        & (f > 100)
        & (f < min(8000, rate * 0.45))
    )
    if np.count_nonzero(mask) < 12:
        return None
    ratio = response[mask] / reference[1][mask]
    ratio /= np.maximum(abs(ratio), 1e-30)
    shifts = np.arange(-256, 257) / 8
    errors = np.mean(
        abs(
            ratio[None, :]
            * np.exp(2j * np.pi * f[mask][None, :] * shifts[:, None] / rate)
            - 1
        )
        ** 2,
        axis=1,
    )
    i = int(np.argmin(errors))
    if errors[i] >= 0.01:
        raise _UnstableReference(
            "The clean loopback response changed and no longer provides a consistent timing reference. This capture was not saved."
        )
    return float(shifts[i])


def _coarse_loopback_offset(playback_window, recorded, expected_start, rate):
    """Find an unambiguous integer offset when a jump destroys local coherence."""
    from scipy.signal import correlate

    margin = rate // 20
    width = len(playback_window)
    left = max(0, expected_start - margin)
    right = min(len(recorded), expected_start + margin + width)
    if right - left < width:
        return None
    template = playback_window.astype(np.float64)
    template -= template.mean()
    actual = recorded[left:right].astype(np.float64)
    dots = correlate(actual, template, mode="valid", method="fft")
    sums = np.r_[0., np.cumsum(actual)]
    squares = np.r_[0., np.cumsum(actual ** 2)]
    local_sums = sums[width:] - sums[:-width]
    energy = squares[width:] - squares[:-width] - local_sums ** 2 / width
    normalizer = np.sqrt(np.maximum(energy * np.dot(template, template), 1e-20))
    scores = np.abs(dots) / normalizer
    peak = int(np.argmax(scores))
    score = scores[peak]
    scores[max(0, peak - 8):peak + 9] = 0
    if score >= 0.55 and score >= 1.12 * scores.max():
        return left + peak - expected_start
    return None


def check_timing(
    playback, recorded, rate, delay, reference, require_measurable=True, cancel=None
):
    """Reject an inconsistent recording before it can be labelled or exported."""
    end = min(len(playback), len(recorded) - delay)
    measured = 0
    # Overlap windows so a step close to a boundary is also measured inside a window.
    for start in range(0, end - rate + 1, rate // 2):
        if cancel is not None and cancel():
            raise CaptureCancelled()
        x = playback[start : start + rate]
        y = recorded[start + delay : start + delay + rate]
        if np.mean(x.astype(np.float64) ** 2) < 1e-10:
            continue
        try:
            shift = relative_delay(transfer(x, y, rate), reference, rate)
            if shift is None:
                # A large sample slip can make every frequency fail the coherence
                # gate. Recenter before measuring phase so it cannot vanish as a
                # skipped window, even if the end markers later match again.
                offset = _coarse_loopback_offset(x, recorded, start + delay, rate)
                if offset:
                    aligned_start = start + delay + offset
                    aligned = recorded[aligned_start:aligned_start + rate]
                    residual = relative_delay(transfer(x, aligned, rate), reference, rate)
                    if residual is not None:
                        shift = offset + residual
        except _UnstableReference as exc:
            raise _UnstableReference(
                f"Clean loopback timing could not be verified near "
                f"{start / rate:.1f} seconds. {exc}"
            ) from exc
        if shift is None:
            continue
        measured += 1
        if abs(shift) > 0.25:
            raise AudioDeviceError(
                f"Clean loopback timing changed by {shift:+.3f} samples near "
                f"{start / rate:.1f} seconds. This capture was not saved. "
                "Keep the audio routing unchanged and retry; the stream will be recalibrated."
            )
    if require_measurable and end >= rate and not measured:
        raise AudioDeviceError(
            "No reliable timing windows were found on the clean loopback. This capture was not saved."
        )
    return measured


@dataclass
class _BlockJob:
    main: np.ndarray
    loop: object
    recorded: np.ndarray
    loop_recorded: object
    position: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    error: object = None
    cancelled: bool = False
    timing_guard: object = None
    timestamp_jumps: list | None = None
    first_signal: int = 0


class AsioRecorder:
    """Keep one duplex stream on its owning thread across capture jobs."""

    _STABILIZATION_WINDOW = 20
    _STABILIZATION_TIMEOUT = 210

    def __init__(self, *, native_asio=True):
        self.native_asio = native_asio
        self.commands = queue.Queue()
        self.thread = threading.Thread(
            target=self._serve, name="NAM Capture Audio", daemon=True
        )
        self.stream = None
        self.config = None
        self.job = None
        self.idle_callback = None
        self.native_idle = None
        self.calibration = None
        self.native = None
        self.reference = None
        self.actual_blocksize = None
        self.last_status = None
        self.thread.start()

    def playrec(self, **settings):
        done = threading.Event()
        result = []
        self.commands.put((settings, done, result))
        while not done.wait(0.1):
            if not self.thread.is_alive():
                raise AudioDeviceError("The ASIO audio thread stopped unexpectedly.")
        if isinstance(result[0], BaseException):
            raise result[0]
        return result[0]

    def reserve(self, on_error, **settings):
        """Open the same silent duplex stream that will record the next take."""
        self.commands.put((settings, None, on_error))

    def close(self):
        self.commands.put(None)
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise AudioDeviceError(
                "The ASIO stream did not close; do not refresh the device yet."
            )

    def _serve(self):
        with asio_com_apartment():
            try:
                while True:
                    try:
                        command = self.commands.get(timeout=0.05)
                    except queue.Empty:
                        if self.native is not None:
                            self.actual_blocksize = self.native.poll()[2] or None
                            tone = self.calibration
                            self.native.calibration_tick(tone)
                            idle = self.native_idle
                            if tone is not None or idle is None:
                                self.native.idle_levels(0)
                            else:
                                amplitude, meter, *input_meter = idle
                                levels = self.native.idle_levels(amplitude())
                                if self.native_idle is idle:
                                    try:
                                        meter(*levels)
                                        if input_meter and input_meter[0] is not None:
                                            input_meter[0](self.native.input_levels())
                                        if len(input_meter) > 1 and input_meter[1] is not None:
                                            input_meter[1](self.native.output_levels())
                                    except RuntimeError:
                                        # The Qt receiver can be destroyed while leaving Settings.
                                        if self.native_idle is idle:
                                            self.native_idle = None
                        tone = self.calibration
                        if tone is not None and (
                            self.stream is None or not self.stream.active
                        ):
                            tone.audio_failed.set()
                        continue
                    if command is None:
                        return
                    settings, done, result = command
                    try:
                        if done is None:
                            self._open(settings)
                        else:
                            if self.calibration is not None:
                                raise AudioDeviceError("Stop calibration before capturing.")
                            if self.native is not None:
                                self.native.calibration_tick(None)
                            result.append(self._capture(**settings))
                    except BaseException as exc:
                        self.reference = None
                        if isinstance(exc, AudioDropoutError) and not isinstance(
                            exc, _CallbackTimestampJump
                        ):
                            try:
                                self._close_stream()
                            except Exception:
                                pass  # Preserve the original recording failure.
                        if done is None:
                            result(exc)
                        else:
                            result.append(exc)
                    finally:
                        if done is not None:
                            done.set()
                        # Do not retain a completed recording or a retired GUI
                        # worker's bound callbacks while waiting for the next job.
                        del command, settings, done, result
            finally:
                self._close_stream()

    def _close_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                native = getattr(self, "native", None)
                if native is None:
                    self.stream.close()
                else:
                    native.close()
                    self.native = None
                self.stream = None
        self.config = None
        self.reference = None

    def _open(self, settings):
        import sounddevice as sd

        # Import DSP code before starting the real-time callback. First imports can
        # hold the interpreter long enough to starve a small ASIO buffer.
        from scipy import signal  # noqa: F401

        keys = (
            "sample_rate",
            "input_device",
            "output_device",
            "input_channel",
            "input_channels",
            "output_channel",
            "send_outputs",
            "loopback_input_channel",
            "loopback_output_channel",
            "monitor_return_enabled",
            "monitor_output_left",
            "monitor_output_right",
            "blocksize",
            "latency",
        )
        configured = {
            key: settings.get(key, False if key == "monitor_return_enabled" else None)
            for key in keys
        }
        config = tuple(configured[key] for key in (
            "sample_rate", "input_device", "output_device", "blocksize", "latency",
        ))
        rate = settings["sample_rate"]
        requested = settings["blocksize"]
        native_asio = getattr(self, "native_asio", True)
        ins = _device_channels(settings["input_device"], kind="input")
        outs = _device_channels(settings["output_device"], kind="output")
        for name, maximum in (
            ("input_channel", ins),
            ("loopback_input_channel", ins),
            ("output_channel", outs),
            ("loopback_output_channel", outs),
            ("monitor_output_left", outs),
            ("monitor_output_right", outs),
        ):
            value = settings.get(name)
            if value is not None and not 1 <= value <= maximum:
                raise AudioDeviceError(f"{name} is outside the device's channel range.")
        from ._send_outputs import send_output_gains
        sends = send_output_gains(settings.get("send_outputs"), main_channel=settings.get("output_channel"),
                                  loopback_channel=settings.get("loopback_output_channel"), maximum=outs)
        configured["send_gains"] = sends
        selected = settings.get("input_channels")
        if selected is not None and (
            not selected or len(set(selected)) != len(selected)
            or any(type(c) is not int or not 1 <= c <= ins for c in selected)
            or settings.get("loopback_input_channel") in selected
        ):
            raise AudioDeviceError("Select distinct available capture inputs, separate from loopback")
        if settings.get("monitor_return_enabled", False):
            monitors = [
                channel
                for channel in (
                    settings.get("monitor_output_left"),
                    settings.get("monitor_output_right"),
                )
                if channel is not None
            ]
            if not monitors:
                raise AudioDeviceError(
                    "Select at least one Monitor output in Audio settings to monitor Return."
                )
            if len(set(monitors)) != len(monitors) or any(
                channel in {settings.get("output_channel"), settings.get("loopback_output_channel"), *(c for c, _ in sends)}
                for channel in monitors
            ):
                raise AudioDeviceError(
                    "Monitor outputs must be distinct from Send and loopback outputs."
                )
        if self.stream is not None and self.config == config and self.stream.active:
            loopback_keys = ("loopback_input_channel", "loopback_output_channel")
            if any(self.settings[key] != configured[key] for key in loopback_keys):
                self.reference = None
            self.settings = configured
            if getattr(self, "native", None) is not None:
                self.native.configure_idle(configured)
            return
        self._close_stream()
        self.settings = configured
        self.actual_blocksize = None
        self.last_status = None
        # With ASIO and no software block adapter, callback frames expose the native
        # host buffer. The explicit latency requests the selected native size, even
        # if PortAudio's cached default latency predates a control-panel change.
        options = dict(
            samplerate=rate,
            device=(settings["input_device"], settings["output_device"]),
            channels=(ins, outs),
            dtype="float32",
            blocksize=0 if native_asio else requested,
            latency=(
                (requested / rate if requested else "low")
                if native_asio
                else settings.get("latency", "low")
            ),
        )
        runtime = (
            capture_runtime()
            if isinstance(sd.Stream, type) and issubclass(sd.Stream, sd._StreamBase)
            else None
        )
        if runtime is None:
            self.stream = sd.Stream(**options, callback=self._callback)
        else:
            self.native = NativeDuplex(runtime, ins, outs, (requested or 0) if native_asio else 0, options)
            self.native.configure_idle(configured)
            self.stream = self.native.stream
        self.config = config
        self.opened = time.monotonic()
        try:
            self.stream.start()
        except BaseException:
            try:
                self._close_stream()
            except Exception:
                pass
            raise

    def _callback(self, incoming, outgoing, frames, timing, status):
        job = self.job
        try:
            outgoing.fill(0)
            self.actual_blocksize = frames
            if job is None:
                calibration = getattr(self, "calibration", None)
                if calibration is not None:
                    calibration.process(incoming, outgoing, frames, status)
                    return
                idle = getattr(self, "idle_callback", None)
                if idle is not None:
                    idle(incoming, outgoing, frames, timing, status)
                return
            if job.cancelled:
                self.job = None
                job.done.set()
                return
            if status.input_overflow or status.output_underflow:
                self.last_status = str(status)
            if self.last_status:
                backend = "ASIO" if getattr(self, "native_asio", True) else "Capture"
                raise AudioDropoutError(
                    f"{backend} lost audio: {self.last_status}. Increase the buffer and record again."
                )
            requested = self.settings["blocksize"]
            if job.timing_guard is not None:
                try:
                    job.timing_guard.check(frames, timing)
                except _CallbackTimestampJump as exc:
                    if job.timestamp_jumps is None or job.position <= job.first_signal:
                        raise
                    job.timestamp_jumps.append(exc)
            if incoming.shape[0] < frames or outgoing.shape[0] < frames:
                raise AudioDropoutError(
                    "The audio driver supplied an incomplete callback block. The capture was not saved."
                )
            if getattr(self, "native_asio", True) and requested and frames != requested:
                raise AudioDeviceError(
                    f"ASIO requested {requested} samples but the driver uses {frames}. Choose a supported native buffer size."
                )
            start = job.position
            n = min(frames, len(job.main) - start)
            stop = start + n
            outgoing[:n, self.settings["output_channel"] - 1] = job.main[start:stop]
            for channel, gain in self.settings.get("send_gains", ()):
                outgoing[:n, channel - 1] = job.main[start:stop] * gain
            monitoring = self.settings["monitor_return_enabled"]
            if callable(monitoring):
                monitoring = monitoring()
            if monitoring:
                returned = incoming[:n, self.settings["input_channel"] - 1]
                for channel in (
                    self.settings["monitor_output_left"],
                    self.settings["monitor_output_right"],
                ):
                    if channel is not None:
                        outgoing[:n, channel - 1] = returned
            selected = self.settings.get("input_channels")
            job.recorded[start:stop] = (incoming[:n, [c - 1 for c in selected]]
                                       if selected is not None else
                                       incoming[:n, self.settings["input_channel"] - 1])
            if job.loop is not None:
                outgoing[:n, self.settings["loopback_output_channel"] - 1] = job.loop[
                    start:stop
                ]
                job.loop_recorded[start:stop] = incoming[
                    :n, self.settings["loopback_input_channel"] - 1
                ]
            job.position = stop
            if stop == len(job.main):
                self.job = None
                job.done.set()
        except Exception as exc:
            if job is None:
                raise
            job.error = exc if isinstance(exc, AudioDeviceError) else AudioDropoutError(
                f"Capture callback failed ({type(exc).__name__}): {exc}"
            )
            self.job = None
            job.done.set()
            outgoing.fill(0)

    def _exchange(
        self, main, loop, cancel, progress=None, meter=None, *, timestamp_jumps=None
    ):
        if cancel is not None and cancel():
            raise CaptureCancelled()
        from ._send_outputs import send_output_gains
        settings = getattr(self, "settings", None) or {}
        send_output_gains(settings.get("send_outputs"), main_channel=settings.get("output_channel"),
                          loopback_channel=settings.get("loopback_output_channel"),
                          peak=float(np.max(np.abs(main))) if len(main) else 0.0)
        if getattr(self, "native", None) is not None:
            return self._exchange_native(main, loop, cancel, progress, meter, timestamp_jumps)
        settings = getattr(self, "settings", None) or {}
        sample_rate = settings.get("sample_rate")
        first_signal = 0
        if timestamp_jumps is not None:
            first_signal = len(main)
            for signal in (main, loop):
                active = signal != 0
                index = int(np.argmax(active))
                if active[index]:
                    first_signal = min(first_signal, index)
        job = _BlockJob(
            main,
            loop,
            (np.zeros((len(main), len(settings["input_channels"])), dtype=np.float32)
             if settings.get("input_channels") is not None else np.zeros_like(main)),
            None if loop is None else np.zeros_like(loop),
            timing_guard=(
                _CallbackTimingGuard(sample_rate) if sample_rate else None
            ),
            timestamp_jumps=timestamp_jumps,
            first_signal=first_signal,
        )
        self.job = job
        metered = 0

        def report_meter():
            nonlocal metered
            end = job.position
            if meter is not None and end > metered:
                meter(
                    float(np.max(np.abs(main[metered:end]))),
                    float(np.max(np.abs(job.recorded[metered:end]))),
                    (
                        float(np.max(np.abs(loop[metered:end])))
                        if loop is not None
                        else 0.0
                    ),
                    (
                        float(np.max(np.abs(job.loop_recorded[metered:end])))
                        if loop is not None
                        else 0.0
                    ),
                )
                metered = end

        previous = 0
        last_frame = time.monotonic()
        while not job.done.wait(0.05):
            report_meter()
            if cancel is not None and cancel():
                job.cancelled = True
                self.job = None
                raise CaptureCancelled()
            position = job.position
            if position != previous:
                previous = position
                last_frame = time.monotonic()
            active = self.stream.active
            if not active or time.monotonic() - last_frame > 2:
                if job.done.is_set():
                    break
                # A callback could have advanced while the worker was checking.
                if not active or job.position == position:
                    job.cancelled = True
                    self.job = None
                    backend = "ASIO" if getattr(self, "native_asio", True) else "Audio"
                    detail = (
                        "stream is active but recording did not advance for 2 seconds"
                        if active else "stream became inactive before recording completed"
                    )
                    raise AudioDropoutError(
                        f"{backend} {detail} ({job.position}/{len(main)} samples recorded)."
                    )
            if progress is not None:
                progress(position / len(main))
        if job.error is not None:
            raise job.error
        report_meter()
        return job.recorded, job.loop_recorded

    def _exchange_native(self, main, loop, cancel, progress, meter, timestamp_jumps):
        native = self.native
        settings = self.settings
        monitoring = settings["monitor_return_enabled"]
        expected = settings["blocksize"] if self.native_asio else 0
        native.idle_levels(0)
        native.monitor(monitoring() if callable(monitoring) else monitoring)
        returned, recorded = native.start(main, loop, settings)
        previous = 0
        last_frame = time.monotonic()
        try:
            while True:
                done, position, self.actual_blocksize = native.poll()
                if position > previous:
                    if meter is not None:
                        meter(*(float(np.max(np.abs(signal[previous:position])))
                                if signal is not None else 0.0
                                for signal in (main, returned, loop, recorded)))
                    if progress is not None:
                        progress(position / len(main))
                    previous = position
                    last_frame = time.monotonic()
                if done:
                    break
                if cancel is not None and cancel():
                    raise CaptureCancelled()
                if not self.stream.active or time.monotonic() - last_frame > 2:
                    raise AudioDropoutError(f"The stream stopped delivering samples ({position}/{len(main)} recorded).")
                if callable(monitoring):
                    native.monitor(monitoring())
                time.sleep(0.025)
        except BaseException:
            native.cancel()
            deadline = time.monotonic() + 0.25
            while self.stream.active and time.monotonic() < deadline:
                if native.poll()[0]:
                    native.finish(expected)
                    raise
                time.sleep(0.005)
            self._close_stream()
            raise

        guard = _CallbackTimingGuard(settings["sample_rate"])
        for block in native.finish(expected):
            try:
                guard.check(block.frames, block)
            except _CallbackTimestampJump as exc:
                if timestamp_jumps is None:
                    # The full buffer has already played in the native callback.
                    exc.frames_played = position
                    raise
                timestamp_jumps.append(exc)
        return returned, recorded

    def _probe(self, cancel):
        from scipy.signal import correlate

        rate = self.settings["sample_rate"]
        rng = np.random.default_rng(917)
        pilot = np.concatenate(
            (rng.normal(0, 0.04, 2 * rate), np.zeros(rate // 2))
        ).astype(np.float32)
        _, returned = self._exchange(np.zeros_like(pilot), pilot, cancel)
        corr = correlate(returned, pilot, method="fft")
        lag = int(np.argmax(abs(corr))) - len(pilot) + 1
        if not 0 <= lag < rate // 2:
            raise _UnstableReference(
                "The clean loopback was not detected. Check its channels and cable."
            )
        x = pilot[: 2 * rate]
        y = returned[lag : lag + len(x)]
        reference = transfer(x, y, rate)
        band = (reference[0] > 100) & (reference[0] < min(8000, rate * 0.45))
        # Converter filters and fractional delay can lower waveform correlation
        # substantially even on a clean path. Spectral coherence tests linearity
        # without assuming an impulse-shaped hardware response.
        if (
            np.mean(y.astype(np.float64) ** 2) < 1e-10
            or np.count_nonzero(reference[3][band] > 0.98) < np.count_nonzero(band) // 2
        ):
            raise _UnstableReference(
                "The loopback is not a reliable clean reference. Check routing and levels."
            )
        return lag, reference

    def _stabilize(self, cancel):
        # Compare against a fixed anchor across the whole observation window.
        # Comparing adjacent probes can miss a small, cumulative delay change.
        anchor = None
        stable_since = None
        timestamp_errors = 0
        deadline = time.monotonic() + self._STABILIZATION_TIMEOUT
        while time.monotonic() < deadline:
            try:
                lag, current = self._probe(cancel)
            except _CallbackTimestampJump as exc:
                anchor = None
                timestamp_errors += 1
                if timestamp_errors == 3:
                    raise _timestamp_failure(exc, "the pre-capture loopback probe") from exc
                continue
            except _UnstableReference:
                anchor = None
                continue
            timestamp_errors = 0
            now = time.monotonic()
            delta = None
            if anchor is not None:
                try:
                    delta = self._probe_delta(anchor, (lag, current))
                except _UnstableReference:
                    pass
            if delta is None or abs(delta) > 0.125:
                anchor = lag, current
                stable_since = now
            elif now - stable_since >= self._STABILIZATION_WINDOW:
                self.reference = lag, current
                return
        raise AudioDeviceError(
            "Audio timing did not stabilize. Check the clean loopback and retry."
        )

    def _probe_delta(self, baseline, probe):
        old_lag, old = baseline
        lag, current = probe
        residual = relative_delay(current, old, self.settings["sample_rate"])
        return None if residual is None else lag - old_lag + residual

    def _capture(self, **settings):
        main = settings["playback"]
        loop = settings["loopback_playback"]
        if main.ndim != 1 or not len(main):
            raise AudioDeviceError("Playback must be non-empty mono audio.")
        from ._send_outputs import send_output_gains
        send_output_gains(settings.get("send_outputs"), main_channel=settings.get("output_channel"),
                          loopback_channel=settings.get("loopback_output_channel"), peak=float(np.max(np.abs(main))))
        verify_timing = loop is not None and settings.get("verify_asio_timing", True)
        if loop is not None:
            loop = np.asarray(loop, dtype=np.float32)
            if loop.shape != main.shape:
                raise AudioDeviceError(
                    "Loopback playback must have the same shape as playback."
                )
            if (
                settings["loopback_input_channel"] is None
                or settings["loopback_output_channel"] is None
            ):
                raise AudioDeviceError("Both clean loopback channels must be selected.")
            if (
                settings["loopback_input_channel"] == settings["input_channel"]
                or settings["loopback_output_channel"] == settings["output_channel"]
            ):
                raise AudioDeviceError(
                    "Clean loopback channels must differ from the capture channels."
                )
        self._open(settings)
        cancel = settings["cancel"]
        if verify_timing:
            if self.reference is None or self.last_status:
                self.last_status = None
                self._stabilize(cancel)
            else:
                try:
                    shift = self._probe_delta(self.reference, self._probe(cancel))
                except (_UnstableReference, _CallbackTimestampJump):
                    shift = None
                if shift is None or abs(shift) > 0.125:
                    self.reference = None
                    self._stabilize(cancel)
        exchange_args = (
            settings["playback"],
            loop,
            cancel,
            settings["progress"],
            settings.get("meter"),
        )
        timestamp_jumps = []
        exchange_options = (
            {"timestamp_jumps": timestamp_jumps} if loop is not None else {}
        )
        try:
            main, recorded = self._exchange(*exchange_args, **exchange_options)
        except _CallbackTimestampJump as exc:
            # Restart the silent lead-in once on the same stream. Once a marker
            # or other signal has been sent, a retry would replay it into the DUT.
            played = exc.frames_played
            if np.any(main[:played]) or (loop is not None and np.any(loop[:played])):
                raise _timestamp_failure(exc, "the recording") from exc
            if verify_timing:
                self.reference = None
                self._stabilize(cancel)
            if settings["progress"] is not None:
                settings["progress"](0.0)
            try:
                main, recorded = self._exchange(*exchange_args, **exchange_options)
            except _CallbackTimestampJump as retry_exc:
                raise _timestamp_failure(retry_exc, "the recording after retry") from retry_exc
        if timestamp_jumps:
            _verify_timestamp_jumps(
                loop, recorded, settings["sample_rate"], timestamp_jumps, cancel
            )
        if verify_timing:
            lag, reference = self.reference
            try:
                end_probe = self._probe(cancel)
            except _CallbackTimestampJump:
                try:
                    end_probe = self._probe(cancel)
                except _CallbackTimestampJump as exc:
                    raise _timestamp_failure(exc, "the post-capture loopback probe") from exc
            shift = self._probe_delta(self.reference, end_probe)
            if shift is None or abs(shift) > 0.25:
                raise AudioDeviceError(
                    "Clean loopback timing changed by the end of the capture. "
                    "This capture was not saved. Keep the stream open and retry."
                )
            check_timing(
                loop, recorded, settings["sample_rate"], lag, reference, cancel=cancel
            )
        if settings["progress"] is not None:
            settings["progress"](1.0)
        return main, recorded
