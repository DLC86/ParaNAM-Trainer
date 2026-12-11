import threading
from types import SimpleNamespace

import numpy as np
import pytest

from nam.capture._asio_stream import AsioRecorder, _BlockJob, check_timing, transfer
from nam.capture.audio import AudioDeviceError, SounddeviceRecorder
from nam.capture.audio import AudioDropoutError, _CallbackTimestampJump, _CallbackTimingGuard
from nam.capture.latency import BlipPreamble


@pytest.fixture
def signal():
    return np.random.default_rng(4).normal(0, 0.04, 4 * 48000).astype(np.float32)


def test_stable_loopback_is_accepted_despite_level_changes(signal):
    rate, delay = 48000, 450
    recorded = np.concatenate((np.zeros(delay), signal))[: len(signal)]
    reference = transfer(signal[:rate], recorded[delay : delay + rate], rate)
    recorded[2 * rate :] *= 0.7
    assert check_timing(signal, recorded, rate, delay, reference) >= 3


@pytest.mark.parametrize("jump", [7, 8, -7, 144, -144])
def test_mid_capture_timing_change_is_refused(signal, jump):
    rate, delay = 48000, 450
    original = np.concatenate((np.zeros(delay), signal))[: len(signal)]
    reference = transfer(signal[:rate], original[delay : delay + rate], rate)
    recorded = original.copy()
    start = 2 * rate
    indices = np.arange(start, len(signal)) + jump
    recorded[start:] = original[np.clip(indices, 0, len(signal) - 1)]
    with pytest.raises(AudioDeviceError, match="timing (changed|could not be verified)"):
        check_timing(signal, recorded, rate, delay, reference)


def test_mid_capture_jump_detected_even_when_markers_agree(signal):
    rate = 48000
    reference = transfer(signal[:rate], signal[:rate], rate)
    recorded = signal.copy()
    recorded[rate:3 * rate] = signal[rate + 144:3 * rate + 144]
    with pytest.raises(AudioDeviceError, match="timing (changed|could not be verified)"):
        check_timing(signal, recorded, rate, 0, reference)


def test_missing_loopback_is_not_silently_accepted(signal):
    rate = 48000
    reference = transfer(signal[:rate], signal[:rate], rate)
    with pytest.raises(AudioDeviceError, match="No reliable timing"):
        check_timing(signal, np.zeros_like(signal), rate, 0, reference)


def test_changed_loopback_filter_is_refused(signal):
    rate = 48000
    reference = transfer(signal[:rate], signal[:rate], rate)
    with pytest.raises(AudioDeviceError, match="response changed"):
        check_timing(signal, -signal, rate, 0, reference)


def engine():
    obj = AsioRecorder.__new__(AsioRecorder)
    obj.stream = None
    obj.config = None
    obj.reference = None
    obj.last_status = None
    obj.actual_blocksize = None
    obj.job = None
    return obj


def settings():
    return dict(
        sample_rate=48000,
        input_device=0,
        output_device=0,
        input_channel=1,
        output_channel=7,
        loopback_input_channel=2,
        loopback_output_channel=8,
        blocksize=2048,
    )


def test_native_callback_transfers_and_monitors_samples_without_a_python_callback(monkeypatch):
    import os
    import sounddevice as sd

    from nam.capture._native_duplex import NativeDuplex, capture_runtime

    runtime = capture_runtime()
    if runtime is None:
        assert not os.environ.get("PARANAM_REQUIRE_NATIVE_CAPTURE")
        pytest.skip("Native capture library is built on the release runners")

    class Stream:
        def __init__(self, **options):
            self.callback = options["callback"]
            self.context = options["userdata"]

        def close(self):
            pass

    monkeypatch.setattr(sd, "_StreamBase", Stream)
    native = NativeDuplex(runtime, 2, 8, 4, {})
    try:
        options = dict(settings(), monitor_output_left=3, monitor_output_right=4,
                       send_outputs=[{"channel": 5, "name": "Send 2", "level_offset_db": -6.020599913279624}])
        send = np.arange(6, dtype=np.float32)
        pilot = send + 20
        inputs = np.arange(8, dtype=np.float32).reshape(4, 2)
        outputs = np.full((4, 8), np.nan, dtype=np.float32)
        time_info = sd._ffi.new("PaStreamCallbackTimeInfo *", {
            "inputBufferAdcTime": 1.0, "outputBufferDacTime": 1.01,
        })

        def callback(flags=0):
            return native.stream.callback(
                sd._ffi.cast("const void *", inputs.ctypes.data),
                sd._ffi.cast("void *", outputs.ctypes.data),
                4, time_info, flags, native.stream.context,
            )

        native.configure_idle(options)
        assert native.idle_levels(0.1) == (0.0, 0.0, 0.0, 0.0)
        assert callback() == 0
        assert native.input_levels() == {1: 6.0, 2: 7.0}
        assert native.input_levels() == {1: 0.0, 2: 0.0}
        np.testing.assert_allclose(outputs[:, 6], 0.1 * np.sin(np.arange(4) * np.pi / 24))
        np.testing.assert_allclose(outputs[:, 4], outputs[:, 6] * 0.5)
        assert native.output_levels()[5] == pytest.approx(float(np.max(np.abs(outputs[:, 4]))))
        assert native.output_levels()[5] == 0
        levels = native.idle_levels(0)
        assert levels[1] == 6 and levels[3] == 7
        assert 0 < levels[0] == levels[2] <= 0.1
        # The same callback can switch to a calibration sine, receive the
        # selected PCM channel, reject a flagged block and ramp back to zero.
        packets = []
        tone = SimpleNamespace(
            input_channel=2, output_channel=7, rate=48000,
            parameters=(1000.0, -6.0), stopping=threading.Event(),
            audio_stopped=threading.Event(),
            receive=lambda x, bad, frequency, level: packets.append((x.copy(), bad)),
        )
        native.calibration_tick(tone)
        for _ in range(250):
            callback()
            assert not outputs[:, :6].any() and not outputs[:, 7].any()
        native.calibration_tick(tone)
        np.testing.assert_array_equal(packets[-1][0], np.tile(inputs[:, 1], 250))
        assert not packets[-1][1]
        callback(0x02)
        native.calibration_tick(tone)
        assert packets[-1][1]
        tone.stopping.set()
        native.calibration_tick(tone)
        for _ in range(250):
            callback()
        native.calibration_tick(tone)
        assert tone.audio_stopped.is_set()
        assert not outputs.any()
        native.calibration_tick(None)
        native.monitor(True)
        returned, loop = native.start(send, pilot, options)
        assert callback() == 0
        assert native.poll() == (False, 4, 4)
        np.testing.assert_array_equal(outputs[:, 6], send[:4])
        np.testing.assert_array_equal(outputs[:, 4], send[:4] * 0.5)
        np.testing.assert_array_equal(outputs[:, 7], pilot[:4])
        np.testing.assert_array_equal(outputs[:, 2], inputs[:, 0])
        np.testing.assert_array_equal(outputs[:, 3], inputs[:, 0])
        assert callback() == 0
        assert native.poll() == (True, 6, 4)
        assert not np.any(outputs[2:])
        np.testing.assert_array_equal(returned, [0, 2, 4, 6, 0, 2])
        np.testing.assert_array_equal(loop, [1, 3, 5, 7, 1, 3])
        times = list(native.finish(4))
        assert [(time.frames, time.inputBufferAdcTime) for time in times] == [(4, 1.0)] * 2

        multiple, _ = native.start(send, None, {**options, "input_channels": (2, 1)})
        callback()
        callback()
        assert native.poll() == (True, 6, 4)
        list(native.finish(4))
        np.testing.assert_array_equal(multiple[:4, 0], inputs[:, 1])
        np.testing.assert_array_equal(multiple[:4, 1], inputs[:, 0])
        np.testing.assert_array_equal(multiple[4:, 0], inputs[:2, 1])
        assert multiple.shape == (6, 2)
        native.start(send, None, options)
        callback(0x02)
        assert native.poll() == (True, 0, 4)
        with pytest.raises(AudioDropoutError, match="input overflow"):
            native.finish(4)
        native.start(send, None, options)
        native.cancel()
        callback()
        assert native.poll() == (True, 0, 4)
        assert not list(native.finish(4))
    finally:
        native.close()


def test_python_capture_callback_mirrors_compensated_sends():
    obj = engine()
    obj.native_asio = False
    obj.settings = dict(settings(), blocksize=0, monitor_return_enabled=False,
                        send_gains=((3, 10 ** (-2 / 20)),))
    main = np.linspace(-0.2, 0.2, 64).astype(np.float32)
    job = _BlockJob(main, None, np.zeros(64), None)
    obj.job = job
    outputs = np.empty((64, 8), np.float32)
    obj._callback(np.zeros((64, 2), np.float32), outputs, 64, None,
                  SimpleNamespace(input_overflow=False, output_underflow=False))
    assert job.error is None
    np.testing.assert_array_equal(outputs[:, 6], main)
    np.testing.assert_allclose(outputs[:, 2], main * 10 ** (-2 / 20), atol=1e-7)
    assert not outputs[:, [0, 1, 3, 4, 5, 7]].any()


def test_requested_native_buffer_is_verified_before_playback():
    obj = engine()
    obj.settings = settings()
    obj.job = _BlockJob(np.ones(100), np.ones(100), np.zeros(100), np.zeros(100))
    job = obj.job
    output = np.ones((64, 8))
    obj._callback(
        np.zeros((64, 8)),
        output,
        64,
        None,
        SimpleNamespace(input_overflow=False, output_underflow=False),
    )
    assert isinstance(job.error, AudioDeviceError)
    assert "driver uses 64" in str(job.error)
    assert job.done.is_set()
    assert not output.any()


def test_asio_callback_rejects_a_large_hardware_timestamp_gap():
    obj = engine()
    obj.native_asio = False
    obj.settings = dict(settings(), blocksize=0, monitor_return_enabled=False)
    job = _BlockJob(
        np.ones(192),
        None,
        np.zeros(192),
        None,
        timing_guard=_CallbackTimingGuard(48000),
    )
    obj.job = job
    status = SimpleNamespace(input_overflow=False, output_underflow=False)
    incoming = np.zeros((64, 8))
    outgoing = np.zeros_like(incoming)
    obj._callback(
        incoming, outgoing, 64,
        SimpleNamespace(inputBufferAdcTime=1.0), status,
    )
    assert job.position == 64
    obj._callback(
        incoming, outgoing, 64,
        SimpleNamespace(inputBufferAdcTime=1.1), status,
    )
    assert job.position == 128
    obj._callback(
        incoming, outgoing, 64,
        SimpleNamespace(inputBufferAdcTime=1.1 + 64 / 48000), status,
    )
    assert isinstance(job.error, AudioDropoutError)
    assert "timestamp jumped" in str(job.error)
    assert job.done.is_set()


@pytest.mark.parametrize("overflow", [False, True])
def test_loopback_callback_defers_timestamp_jump_but_rejects_overflow(overflow):
    obj = engine()
    obj.settings = dict(
        settings(), blocksize=512, monitor_return_enabled=False,
    )
    samples = np.ones(3 * 512)
    job = _BlockJob(
        samples, samples, np.zeros_like(samples), np.zeros_like(samples),
        timing_guard=_CallbackTimingGuard(48000), timestamp_jumps=[],
    )
    obj.job = job
    incoming = np.ones((512, 8))
    outgoing = np.zeros_like(incoming)
    for i, timestamp in enumerate((1.0, 1.123020, 1.123020 + 512 / 48000)):
        status = SimpleNamespace(input_overflow=overflow and i == 2, output_underflow=False)
        timing = SimpleNamespace(
            inputBufferAdcTime=timestamp, outputBufferDacTime=timestamp + 0.03,
        )
        obj._callback(incoming, outgoing, 512, timing, status)
    assert job.done.is_set()
    if overflow:
        assert isinstance(job.error, AudioDropoutError)
        assert not job.timestamp_jumps
        assert job.position == 1024
    else:
        assert job.error is None
        assert [jump.frame for jump in job.timestamp_jumps] == [512]
        np.testing.assert_array_equal(job.loop_recorded, samples)


@pytest.mark.parametrize("verify_timing", [False, True])
@pytest.mark.parametrize("gap", [0.123020, 0.128971, -0.000151])
@pytest.mark.parametrize("fault", ["none", "shift", "short shift", "silence"])
def test_timestamp_jump_requires_local_sample_continuity(
    monkeypatch, signal, verify_timing, gap, fault
):
    from scipy.signal import fftconvolve

    rate = 48000
    blocksize = 512
    preamble = BlipPreamble(rate).render()
    playback = np.concatenate((preamble, signal))
    frame = 333 * blocksize
    if fault == "silence":
        playback[frame - 5000:frame + 5000] = 0
    impulse = np.r_[np.zeros(369), 0.1, 0.5, 0.3, -0.1]
    recorded = fftconvolve(playback, impulse)[:len(playback)].astype(np.float32)
    if fault == "shift":
        recorded[frame:-144] = recorded[frame + 144:]
    if fault == "short shift":
        recorded[frame:frame + 512] = recorded[frame + 144:frame + 656]
    guard = _CallbackTimingGuard(rate)
    for i in range(frame // blocksize):
        guard.check(blocksize, SimpleNamespace(inputBufferAdcTime=1 + i * blocksize / rate))
    gap_time = 1 + (frame - blocksize) / rate + gap
    guard.check(blocksize, SimpleNamespace(inputBufferAdcTime=gap_time))
    with pytest.raises(_CallbackTimestampJump) as jump:
        guard.check(blocksize, SimpleNamespace(inputBufferAdcTime=gap_time + blocksize / rate))
    guard.check(blocksize, SimpleNamespace(inputBufferAdcTime=gap_time + 2 * blocksize / rate))

    obj = engine()
    obj.settings = settings()
    monkeypatch.setattr(obj, "_open", lambda options: None)

    def exchange(main, loop, cancel, progress, meter, *, timestamp_jumps):
        timestamp_jumps.append(jump.value)
        return playback, recorded

    monkeypatch.setattr(obj, "_exchange", exchange)
    if verify_timing:
        import nam.capture._asio_stream as module

        reference = (370, object())
        monkeypatch.setattr(obj, "_stabilize", lambda cancel: setattr(obj, "reference", reference))
        monkeypatch.setattr(obj, "_probe", lambda cancel: reference)
        monkeypatch.setattr(obj, "_probe_delta", lambda *args: 0)
        monkeypatch.setattr(module, "check_timing", lambda *args, **kwargs: None)
    options = dict(
        settings(), playback=playback, loopback_playback=playback, cancel=None,
        progress=None, verify_asio_timing=verify_timing,
    )
    if fault == "none":
        _, result = obj._capture(**options)
        np.testing.assert_array_equal(result, recorded)
    else:
        with pytest.raises(AudioDeviceError, match=r"3\.552 seconds into the recording"):
            obj._capture(**options)


def test_cancelled_job_is_acknowledged_without_playing_audio():
    obj = engine()
    obj.settings = settings()
    job = _BlockJob(np.ones(100), None, np.zeros(100), None, cancelled=True)
    obj.job = job
    output = np.ones((64, 8))
    obj._callback(
        np.zeros((64, 8)),
        output,
        64,
        None,
        SimpleNamespace(input_overflow=False, output_underflow=False),
    )
    assert job.done.is_set()
    assert obj.job is None
    assert not output.any()


def test_stream_is_reused_and_reopened_only_for_changed_settings(monkeypatch):
    import sounddevice as sd

    streams = []

    class Stream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.active = False
            self.closed = False
            streams.append(self)

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(sd, "Stream", Stream)
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda *a: dict(max_input_channels=8, max_output_channels=8),
    )
    obj = engine()
    obj._open(settings())
    obj._open(settings())
    assert len(streams) == 1
    assert streams[0].kwargs["blocksize"] == 0
    assert streams[0].kwargs["latency"] == 2048 / 48000
    changed = dict(settings(), blocksize=64)
    obj._open(changed)
    assert len(streams) == 2
    assert streams[0].closed
    obj._close_stream()
    assert streams[1].closed


def test_owner_closes_on_its_own_thread(monkeypatch):
    import nam.capture._asio_stream as module
    from contextlib import nullcontext

    monkeypatch.setattr(module, "asio_com_apartment", nullcontext)
    threads = []
    monkeypatch.setattr(
        AsioRecorder, "_capture", lambda self, **kw: threading.get_ident()
    )
    monkeypatch.setattr(
        AsioRecorder,
        "_close_stream",
        lambda self: threads.append(threading.get_ident()),
    )
    obj = AsioRecorder()
    owner = obj.playrec()
    assert obj.playrec() == owner
    obj.close()
    assert threads == [owner]
    assert not obj.thread.is_alive()


def test_public_recorder_closes_persistent_owner():
    recorder = SounddeviceRecorder()
    closed = []
    recorder._asio = SimpleNamespace(close=lambda: closed.append(True))
    recorder.close()
    recorder.close()
    assert closed == [True]


@pytest.mark.parametrize("host_api", ["ASIO", "Core Audio"])
def test_silent_reservation_and_recording_use_the_same_stream(monkeypatch, host_api):
    import sounddevice as sd
    from contextlib import nullcontext
    from nam.capture import _asio_stream

    streams = []
    silence = []
    status = SimpleNamespace(input_overflow=False, output_underflow=False)

    class Stream:
        def __init__(self, callback, **kwargs):
            self.callback = callback
            self.active = False
            streams.append(self)

        def start(self):
            self.active = True
            outgoing = np.ones((8, 2), dtype=np.float32)
            self.callback(np.zeros_like(outgoing), outgoing, 8, None, status)
            silence.append(not outgoing.any())

        def stop(self):
            self.active = False

        def close(self):
            pass

    def exchange(self, main, loop, cancel, progress, meter, *, timestamp_jumps):
        job = _BlockJob(main, loop, np.zeros_like(main), None)
        self.job = job
        incoming = np.ones((8, 2), dtype=np.float32) * 0.25
        outgoing = np.zeros_like(incoming)
        self.stream.callback(incoming, outgoing, 8, None, status)
        assert job.done.is_set()
        assert np.array_equal(outgoing[:, 0], main)
        return job.recorded, None

    monkeypatch.setattr(_asio_stream, "asio_com_apartment", nullcontext)
    monkeypatch.setattr(AsioRecorder, "_exchange", exchange)
    monkeypatch.setattr(sd, "Stream", Stream)
    monkeypatch.setattr(
        sd, "query_devices", lambda *_: dict(max_input_channels=2, max_output_channels=2)
    )
    recorder = SounddeviceRecorder()
    routing = dict(input_device=0, output_device=0, input_channel=1,
                   output_channel=1, blocksize=0, latency="low", host_api=host_api)
    playback = np.ones(8, dtype=np.float32) * 0.5
    errors = []
    try:
        recorder.reserve(sample_rate=48000, on_error=errors.append, **routing)
        for _ in range(2):
            result, _ = recorder.playrec(playback, 48000, **routing)
            assert np.array_equal(result, playback * 0.5)
        assert not errors
        assert silence == [True]
        assert len(streams) == 1
        assert streams[0].active
    finally:
        recorder.close()
    assert not streams[0].active


def test_initially_stable_measurements_do_not_skip_startup_observation(
    monkeypatch, signal
):
    import nam.capture._asio_stream as module

    clock = [0.0]
    count = [0]
    reference = transfer(signal[:48000], signal[:48000], 48000)
    obj = engine()
    obj.settings = settings()
    obj.opened = 0.0
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def probe(cancel):
        clock[0] += 2.5
        count[0] += 1
        return (450 if count[0] <= 5 else 443), reference

    monkeypatch.setattr(obj, "_probe", probe)
    obj._stabilize(None)
    assert count[0] == 14
    assert obj.reference[0] == 443


def test_initial_timestamp_jump_restarts_stability_observation(monkeypatch):
    import nam.capture._asio_stream as module

    obj = engine()
    obj.settings = settings()
    clock = 0.0
    probe_times = []
    anchor = (370, object())
    monkeypatch.setattr(module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(obj, "_probe_delta", lambda *args: 0.0)

    def probe(cancel):
        nonlocal clock
        clock += 2.5
        probe_times.append(clock)
        if clock == 17.5:
            raise _CallbackTimestampJump("ADC", 1024, 512, 512, 48000)
        return anchor

    monkeypatch.setattr(obj, "_probe", probe)
    obj._stabilize(None)
    assert probe_times[-1] == 40.0
    assert obj.reference == anchor


def test_probe_accepts_clean_fractional_filtered_response(monkeypatch):
    from scipy.signal import fftconvolve
    from nam.capture.resample import fractional_delay_kernel

    obj = engine()
    obj.settings = settings()

    def exchange(main, loop, cancel):
        filtered = fftconvolve(loop, fractional_delay_kernel(0.5), mode="same")
        return main, np.concatenate((np.zeros(450), filtered))[: len(loop)]

    monkeypatch.setattr(obj, "_exchange", exchange)
    delay, reference = obj._probe(None)
    assert delay in (450, 451)
    assert np.median(reference[3][10:300]) > 0.99


def test_program_timing_check_can_be_cancelled(signal):
    from nam.capture.audio import CaptureCancelled

    reference = transfer(signal[:48000], signal[:48000], 48000)
    with pytest.raises(CaptureCancelled):
        check_timing(signal, signal, 48000, 0, reference, cancel=lambda: True)


@pytest.mark.parametrize("host_api", ["ASIO", "Core Audio", "Windows WASAPI"])
@pytest.mark.parametrize("end_shift", [0, 144])
def test_verified_loopback_brackets_capture_on_any_backend(
    monkeypatch, signal, host_api, end_shift
):
    def open_stream(self, options):
        self.opened = 0
        self.settings = options

    reference = transfer(signal[:48000], signal[:48000], 48000)
    events = []

    def stabilize(self, cancel):
        assert self.native_asio == (host_api == "ASIO")
        self.reference = (0, reference)
        events.append("before")

    def exchange(self, main, loop, cancel, progress, meter, *, timestamp_jumps):
        events.append("take")
        return main, loop

    def probe(self, cancel):
        events.append("after")
        return end_shift, reference

    monkeypatch.setattr(AsioRecorder, "_open", open_stream)
    monkeypatch.setattr(AsioRecorder, "_stabilize", stabilize)
    monkeypatch.setattr(AsioRecorder, "_exchange", exchange)
    monkeypatch.setattr(AsioRecorder, "_probe", probe)
    recorder = SounddeviceRecorder()
    options = dict(host_api=host_api, loopback_input_channel=2,
                   loopback_output_channel=2, loopback_playback=signal)
    try:
        if end_shift:
            with pytest.raises(AudioDeviceError, match="changed by the end"):
                recorder.playrec(signal, 48000, **options)
        else:
            main, loop = recorder.playrec(signal, 48000, **options)
            np.testing.assert_array_equal(main, signal)
            np.testing.assert_array_equal(loop, signal)
    finally:
        recorder.close()
    assert events == ["before", "take", "after"]


def test_audit_does_not_report_training_safe_for_an_unstable_stream():
    from nam.capture.session import CaptureAudit, audit_problems

    audit = CaptureAudit(
        y_path="capture.wav",
        offset=3.0,
        stream_timing_problem="Loopback timing changed by -7 samples",
    )
    problems = audit_problems([audit])
    assert any("timing changed" in message for message in problems)
    assert not any(
        "Training on them as they are is fine" in message for message in problems
    )


@pytest.mark.parametrize(
    "active, expected",
    [(False, "became inactive"), (True, "did not advance for 2 seconds")],
)
def test_watchdog_distinguishes_inactive_stream_from_stall(monkeypatch, active, expected):
    from nam.capture import _asio_stream

    times = iter((0.0, 2.1))
    monkeypatch.setattr(_asio_stream, "time", SimpleNamespace(monotonic=lambda: next(times)))
    obj = engine()
    obj.native_asio = False
    obj.stream = SimpleNamespace(active=active)
    with pytest.raises(AudioDropoutError, match=f"Audio stream .*{expected}"):
        obj._exchange(np.ones(32), None, None)


def test_callback_forwards_an_error_before_copying_samples():
    class InvalidStatus:
        @property
        def input_overflow(self):
            raise RuntimeError("broken status")

    obj = engine()
    job = _BlockJob(np.ones(100), None, np.zeros(100), None)
    obj.job = job
    audio = np.zeros((64, 8))
    obj._callback(audio, audio, 64, None, InvalidStatus())
    assert job.done.is_set()
    assert isinstance(job.error, AudioDropoutError)
    assert "RuntimeError): broken status" in str(job.error)


def test_no_loopback_timestamp_jumps_are_deferred_and_warned(monkeypatch, signal):
    obj = engine()
    obj.settings = settings()
    monkeypatch.setattr(obj, "_open", lambda options: None)
    warnings = []
    def exchange(main, loop, cancel, progress, meter, *, timestamp_jumps):
        timestamp_jumps.append(_CallbackTimestampJump("ADC", 3072, 2048, 1024, 48000))
        return signal.copy(), None
    monkeypatch.setattr(obj, "_exchange", exchange)
    main, loop = obj._capture(**dict(settings(), playback=signal, loopback_playback=None,
                                    cancel=None, progress=None, timing_warnings=warnings))
    np.testing.assert_array_equal(main, signal)
    assert loop is None and "no clean loopback" in warnings[0]


def test_no_loopback_checks_detect_duplicates_and_digital_silence(signal):
    from nam.capture._asio_stream import review_recording
    jump = _CallbackTimestampJump("ADC", 3072, 2048, 1024, 48000)
    duplicated = signal.copy()
    duplicated[2048:3072] = duplicated[1024:2048]
    archived = []
    warnings = []
    review_recording(signal, duplicated, None, None, 48000, [jump], None,
                     blocksize=1024, archive=lambda *args: archived.append(args),
                     warnings=warnings)
    assert any("Possible duplicated samples" in warning for warning in warnings)
    assert len(archived) == 1
    np.testing.assert_array_equal(archived[0][0], duplicated)
    zeroed = signal.copy()
    zeroed[2048:3072] = 0
    with pytest.raises(AudioDeviceError, match="Unexpected digital silence"):
        review_recording(signal, zeroed, None, None, 48000, [jump], None,
                         blocksize=1024)
    # Auto/variable buffers use the actual callback boundaries even without
    # a timestamp discontinuity. A planned silence must not be rejected.
    with pytest.raises(AudioDeviceError, match="Unexpected digital silence"):
        review_recording(signal, zeroed, None, None, 48000, [], None,
                         blocks=[(0, 2048), (2048, 1024), (3072, 1024)])
    silent_source = signal.copy()
    silent_source[2048:3072] = 0
    review_recording(silent_source, zeroed, None, None, 48000, [], None,
                     blocks=[(0, 2048), (2048, 1024), (3072, 1024)])


@pytest.mark.parametrize("with_loopback", [False, True])
def test_capture_rejects_recurring_partial_callback_copies(with_loopback):
    from nam.capture._asio_stream import review_recording

    rate, block, lag, width = 48000, 2048, 12000, 288
    playback = np.random.default_rng(42).normal(0, .04, 2 * rate).astype(np.float32)
    recorded = playback.copy()
    for start in range(5 * block, 15 * block, block):
        recorded[start + lag:start + lag + width] = playback[start:start + width]
    blocks = [(start, min(block, len(playback) - start))
              for start in range(0, len(playback), block)]
    loop = playback if with_loopback else None
    with pytest.raises(AudioDeviceError, match=r"288-sample fragments repeated after 12000"):
        review_recording(playback, recorded, loop, loop, rate, [], None, blocks=blocks)


def test_capture_accepts_intentional_delay_and_repeated_dry_audio():
    from nam.capture._asio_stream import review_recording

    rate, block, lag, width = 48000, 2048, 12000, 288
    rng = np.random.default_rng(31)
    playback = np.zeros(2 * rate, dtype=np.float32)
    # Even echoes whose start/end happen to match callback edges are allowed
    # when the corresponding later dry signal is silent.
    for start in range(block, 6 * block, block):
        playback[start:start + width] = rng.normal(0, .04, width)
    echo = playback.copy()
    echo[lag:] += playback[:-lag]
    warnings = []
    review_recording(playback, echo, None, None, rate, [], None,
                     blocksize=block, warnings=warnings)
    assert any("Possible duplicated samples" in warning for warning in warnings)
    warnings.clear()
    review_recording(echo, echo, None, None, rate, [], None,
                     blocksize=block, warnings=warnings)
    assert warnings == []


@pytest.mark.parametrize("fault", ["none", "shift", "duplicate", "silence"])
def test_noisy_marker_fallback_uses_held_out_noise_reference(signal, fault):
    from scipy.signal import fftconvolve
    from nam.capture._asio_stream import _verify_program_timestamp_jumps, _verify_timestamp_jumps
    rate, b = 48000, 1024
    preamble = BlipPreamble(rate).render()
    playback = np.concatenate((preamble, signal))
    impulse = np.r_[np.zeros(369), .1, .5, .3, -.1]
    recorded = fftconvolve(playback, impulse)[:len(playback)].astype(np.float32)
    rng = np.random.default_rng(42)
    # Force the old long-impulse estimate to fail while keeping the main
    # marker shape and program path stable.
    for marker in BlipPreamble(rate).blip_locations:
        recorded[marker + 500:marker + 1200] += rng.normal(0, .003, 700)
    recorded += rng.normal(0, .0001, len(recorded))
    pos = ((len(preamble) + 2 * rate) // b) * b
    jump = _CallbackTimestampJump("ADC", pos + b, pos, b, rate)
    if fault == "shift":
        recorded[pos:pos + b] = recorded[pos + 1:pos + b + 1]
    if fault == "duplicate":
        recorded[pos:pos + b] = recorded[pos - b:pos]
    if fault == "silence":
        recorded[pos:pos + b] = 0
    for verifier in (_verify_program_timestamp_jumps, _verify_timestamp_jumps):
        if fault == "none":
            verifier(playback, recorded, rate, [jump], None)
        else:
            with pytest.raises(AudioDeviceError):
                verifier(playback, recorded, rate, [jump], None)



@pytest.mark.parametrize("fault", ["none", "shift1", "shift144", "duplicate", "zero",
                                  "persistent", "marker", "return_duplicate", "return_zero"])
def test_framed_loopback_with_early_timestamp_jump(signal, fault):
    """Regression: real ASIO report at 1.408s, before the broadband reference."""
    from scipy.signal import fftconvolve
    from nam.capture._asio_stream import review_recording

    rate, b, delay = 48000, 1024, 4344
    preamble = BlipPreamble(rate).render()
    playback = np.concatenate((preamble, signal, preamble, np.zeros(rate // 2, np.float32)))
    impulse = np.r_[np.zeros(delay - 1), .10, .50, .30, -.10]
    recorded = fftconvolve(playback, impulse)[:len(playback)].astype(np.float32)
    rng = np.random.default_rng(42)
    recorded += rng.normal(0, .0001, len(recorded)).astype(np.float32)
    # A noisy tail of the marker response is not evidence of a dropout.
    for marker in BlipPreamble(rate).blip_locations:
        recorded[marker + delay + 500:marker + delay + 1200] += rng.normal(0, .003, 700)
    main = playback.copy()
    pos = 236544
    jumps = [_CallbackTimestampJump("ADC", frame + b, frame, b, rate)
             for frame in (67584, pos)]
    if fault == "shift1":
        recorded[pos:pos + b] = recorded[pos + 1:pos + b + 1]
    elif fault == "shift144":
        recorded[pos:pos + b] = recorded[pos + 144:pos + b + 144]
    elif fault == "duplicate":
        recorded[pos:pos + b] = recorded[pos - b:pos]
    elif fault == "zero":
        recorded[pos:pos + b] = 0
    elif fault == "persistent":
        recorded[pos:-1] = recorded[pos + 1:]
    elif fault == "marker":
        recorded[67584:108000] = recorded[67585:108001]
    elif fault == "return_duplicate":
        main[pos:pos + b] = main[pos - b:pos]
    elif fault == "return_zero":
        main[pos:pos + b] = 0
    warnings = []
    if fault in ("none", "return_duplicate"):
        review_recording(playback, main, playback, recorded, rate, jumps, None,
                         blocksize=b, warnings=warnings)
        assert any("loopback timing checks passed" in warning for warning in warnings)
        if fault == "return_duplicate":
            assert any("Possible duplicated samples" in warning for warning in warnings)
    else:
        with pytest.raises(AudioDeviceError):
            review_recording(playback, main, playback, recorded, rate, jumps, None, blocksize=b)
