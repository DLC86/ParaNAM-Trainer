from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pytest

from paranam import gpugrad_model as gm
from nam._hyper_activations import HIDDEN_ACTIVATIONS

requires_gpu = pytest.mark.skipif(os.environ.get("PARANAM_TEST_CPUGRAD_GPU") != "1",
                                  reason="requires the cpugrad Vulkan build")

def test_balance_requires_measurements_and_predicts_improvement():
    pair = gm.GpugradPair.__new__(gm.GpugradPair)
    pair.devices, pair.batch, pair.sizes = [0, 1], 16, [8, 8]
    pair.active_sides = (0,)
    pair.parts = [[SimpleNamespace(last_step_ms=8.), SimpleNamespace(last_step_ms=16.)], None]
    pair._balance_samples, pair._last_timed = [], True
    assert pair.balance_proposal() is None
    for _ in range(8):
        pair.record_balance_sample()
    proposed = pair.balance_proposal()
    assert sum(proposed) == 16 and proposed[0] > proposed[1]
    pair.parts = [None, None]


def test_short_batch_reuses_exact_size_and_falls_back_on_allocation_error(monkeypatch):
    pair = gm.GpugradPair.__new__(gm.GpugradPair)
    pair.batch, pair.ir_taps, pair.residual_requested = 4, 0, False
    pair.lib = SimpleNamespace(capabilities=lambda: gm.CAP_GPU_DIRECT_MRSTFT)
    pair.frames, pair.scales, pair.active_sides = 2048, (1., 1.), (0,)
    pair.devices, pair.device_index = None, 0
    pair.activation, pair.channels = "LeakyReLU", (3, 8)
    pair.half, pair.deterministic, pair.floor_dbfs = False, False, -300.
    pair.spectral_convergence, pair._profiling = True, False
    pair._partial, pair._partial_rejected = None, set()
    class Partial:
        def __init__(self, frames, count, *args, **kwargs):
            if count == 2:
                raise MemoryError()
            self.batch = count
        def close(self):
            pass
    monkeypatch.setattr(gm, "GpugradPair", Partial)
    assert pair._partial_pair(3) is pair._partial_pair(3)
    assert pair._partial_pair(2) is None
    assert pair._partial_pair(2) is None
    pair._partial = None
    pair.parts = [None, None]


def test_cpu_spectral_window_pool_matches_serial():
    class State:
        samples = 2048
        counts = np.array([3, 4, 5], np.float64)

        def forward(self, pred, target):
            self.value = float(pred[0] - target[0])
            return np.array([self.value ** 2, 1.] * 3)

        def backward(self, norms, sizes, grad):
            grad[:] += self.value * (1 + norms[0]) / sizes[0]

    spectral = gm.GpugradSpectral.__new__(gm.GpugradSpectral)
    spectral.samples, spectral.batch = 2048, 4
    spectral.floor_dbfs, spectral.spectral_convergence = -300., True
    spectral.states = [State() for _ in range(4)]
    pred = np.repeat(np.arange(4, dtype=np.float32)[:, None], 2048, axis=1)
    target = np.zeros_like(pred)
    expected = spectral.gradient(pred, target)
    with ThreadPoolExecutor(4) as workers:
        actual = spectral.gradient(pred, target, workers.map)
    np.testing.assert_array_equal(actual, expected)


def test_split_spectral_combines_device_norms():
    pair = gm.GpugradPair.__new__(gm.GpugradPair)
    pair.batch, pair.frames, pair.engine_frames = 2, 4, 4
    pair.ir_taps, pair.residual_requested = 0, False
    pair.active_sides = (0,)
    pair._chains = None
    pair.bounds = [(0, 1), (1, 2)]
    pair.lib = SimpleNamespace(capabilities=lambda: gm.CAP_GPU_DIRECT_MRSTFT,
                               has=lambda name: True)
    received = []

    class Part:
        def __init__(self, value):
            self.value = value

        def spectral_begin(self, weights, inputs, targets, coefficients, total):
            assert total == 2 and len(inputs) == len(targets) == 1
            return np.full(6, self.value, np.float32)

        def spectral_finish(self, norms):
            received.append(norms.copy())
            return np.array([self.value], np.float32)

    pair.parts = [[Part(3), Part(4)], None]
    try:
        result = pair.spectral_step([np.ones(1), None], [np.zeros(1)] * 2,
                                    np.zeros((2, 4)), np.ones((2, 8)))
        np.testing.assert_array_equal(result[0], [7])
        for norms in received:
            np.testing.assert_array_equal(norms, np.full(6, 5))
        pair.residual_requested = True
        assert pair.spectral_step([np.ones(1), None], [np.zeros(1)] * 2,
                                  np.zeros((2, 4)), np.ones((2, 8))) is None
    finally:
        # This test constructs the pair without native resources.
        pair.parts = [None, None]


@requires_gpu
@pytest.mark.parametrize("convergence", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_gpu_spectral_matches_host(convergence, residual):
    rng = np.random.default_rng(42)
    frames, batch = 2048, 2
    pair = gm.GpugradPair(frames, batch, (1., 1.), active_sides=(0,), devices=[0],
                          deterministic=True, spectral=True, residual=residual,
                          spectral_convergence=convergence)
    try:
        weights = [rng.normal(0, .03, gm.weight_count(3)).astype(np.float32), None]
        samples = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        targets = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        co = np.zeros((batch, 8), np.float32)
        co[:, 0], co[:, 3], co[:, 6] = 2 / targets.size, .0005, 1

        def loss(side, prediction):
            return (co[0, 0] * (prediction - targets)
                    + co[0, 3] * pair.spectral[side].gradient(prediction, targets))

        expected = pair.step(weights, samples, loss, summed=True)[0]
        actual = pair.spectral_step(weights, samples, targets, co)[0]
        np.testing.assert_allclose(actual, expected, rtol=.03, atol=2e-5)
        assert np.linalg.norm(actual - expected) < .02 * np.linalg.norm(expected)
        # A second step must refresh both weights and audio on resubmission.
        weights[0] *= .97
        samples *= .91
        targets *= 1.03
        actual = pair.spectral_step(weights, samples, targets, co)[0]
        expected = pair.step(weights, samples, loss, summed=True)[0]
        np.testing.assert_allclose(actual, expected, rtol=.03, atol=2e-5)
        # Mix a cached target FFT and one computed live in the same step.
        data = np.concatenate((samples.ravel(), targets.ravel()))
        offsets = np.column_stack((np.arange(batch) * samples.shape[1],
                                   samples.size + np.arange(batch) * frames)).astype(np.uint32)
        assert pair.attach_data(data, offsets[:1, 1]) == 1
        uncached = pair.step_resident(weights, offsets, co)[0]
        pair.use_target_spectra(True)
        cached = pair.step_resident(weights, offsets, co)[0]
        # Exercise the stored commands and the refreshed spectra offsets.
        repeated = pair.step_resident(weights, offsets[::-1].copy(), co)[0]
        np.testing.assert_allclose(cached, uncached, rtol=.003, atol=2e-6)
        np.testing.assert_allclose(repeated, cached, rtol=.003, atol=2e-6)
        # Switch between all-cached and mixed batches without rebuilding the
        # context. The former can use the upstream fused log-MRSTFT kernel;
        # the latter must never replay it with an uncached target offset.
        all_cached = np.repeat(offsets[:1], batch, axis=0)
        pair.use_target_spectra(False)
        cached_reference = pair.step_resident(weights, all_cached, co)[0]
        pair.use_target_spectra(True)
        for positions, reference in ((all_cached, cached_reference), (offsets, uncached),
                                     (all_cached, cached_reference)):
            result = pair.step_resident(weights, positions, co)[0]
            np.testing.assert_allclose(result, reference, rtol=.03, atol=2e-5)
            assert np.linalg.norm(result-reference) < .02*np.linalg.norm(reference)
    finally:
        pair.close()


@requires_gpu
@pytest.mark.parametrize("film,packed,activation", [
    (film, packed, "LeakyReLU") for film in (False, True) for packed in (False, True)
] + [
    (film, packed, name) for name in HIDDEN_ACTIVATIONS if name != "LeakyReLU"
    for film, packed in ((False, True), (True, False))
])
def test_gpu_conditioner_reuses_recordings(film, packed, activation):
    from paranam.fast_cpu_model import Conditioner, HyperBranch, hidden_slope, learned_count

    slope = hidden_slope(activation)
    ncoeff = learned_count(slope)

    rng = np.random.default_rng(591)
    engine = gm._Engine(gm._library(), 3, 384, 1, .01, "LeakyReLU", None,
                        packed_scales=(.01, .01) if packed else None)
    other = engine.packed_view() if packed else None
    base = rng.normal(0, .1, 12).astype(np.float32)
    try:
        if film:
            widths = [2, 4, 5, 3]
            ix, slots = np.array([3, 7]), np.array([0, 1])
            bias_ix, bias_slot = np.array([3]), np.array([2])
            engine.gpu_film_create(base.size, widths, slope, ix, slots, bias_ix, bias_slot)
            if other:
                other.gpu_film_create(base.size, widths, slope, ix, slots, bias_ix, bias_slot)
        else:
            widths = [2, 4, 5, 13]
            table = [(0, 0, 3, 0, 0, 0), (1, 4, 6, 2, 2, 3)]
            anchor = rng.normal(0, .1, widths[-1]).astype(np.float32)
            engine.gpu_hyper_create(base.size, widths, slope, anchor, table)
            if other:
                other.gpu_hyper_create(base.size, widths, slope, anchor, table)
        shapes = []
        for layer, (a, b) in enumerate(zip(widths, widths[1:])):
            shapes.extend(((b, a), (b,)))
            if ncoeff and layer < len(widths) - 2:
                shapes.append((ncoeff,))
        count = sum(int(np.prod(shape)) for shape in shapes)
        for _ in range(3):
            flat = rng.normal(0, .1, count).astype(np.float32)
            controls = rng.normal(0, .3, widths[0]).astype(np.float32)
            acoustic = rng.normal(0, .1, base.size).astype(np.float32)
            if film:
                net = Conditioner(flat, shapes, slope)
                coefficients = net.forward(controls)
                expected = base.copy()
                expected[ix] *= 1 + coefficients[slots]
                expected[bias_ix] += coefficients[bias_slot]
                expected_base = acoustic.copy()
                expected_base[ix] *= 1 + coefficients[slots]
                dcoeff = np.zeros_like(coefficients)
                dcoeff[slots] = acoustic[ix] * base[ix]
                dcoeff[bias_slot] = acoustic[bias_ix]
                expected_net = net.backward(dcoeff)
            else:
                targets = [dict(mode="full", export_offset=0, numel=3),
                           dict(mode="rank", export_offset=4, numel=6,
                                out_features=2, rank=2, rest_features=3)]
                branch = HyperBranch(base, Conditioner(np.concatenate((flat, anchor)), shapes, slope), targets)
                expected = branch.forward(controls)
                expected_base, *expected_net = branch.backward(acoustic)
            actual = engine.gpu_conditioner_forward(base, flat, controls)
            if other:
                other.gpu_conditioner_forward(base, flat * .5, controls * -.3)
            actual_base, actual_net = engine.gpu_conditioner_backward(acoustic, base.size, count)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(actual_base, expected_base, rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(actual_net, np.concatenate([g.ravel() for g in expected_net]),
                                       rtol=2e-5, atol=2e-6)
    finally:
        if other:
            other.close()
        engine.close()


@requires_gpu
def test_streamed_batches_preserve_resident_audio():
    rng = np.random.default_rng(911)
    frames, batch = 384, 2
    pair = gm.GpugradPair(frames, batch, (.01, .01), active_sides=(0,), prefetch=True)
    try:
        weights = [rng.normal(0, .03, gm.weight_count(3)).astype(np.float32), None]
        x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        coefficients = np.zeros((batch, 8), np.float32)
        coefficients[:, 0], coefficients[:, 6] = 2 / y.size, 1.
        pair.attach_data(np.concatenate((x.ravel(), y.ravel())))
        offsets = np.column_stack((np.arange(batch) * x.shape[1],
                                   x.size + np.arange(batch) * frames)).astype(np.uint32)
        reference = pair.waveform_step(weights, x, y, coefficients)[0]
        np.testing.assert_allclose(pair.step_resident(weights, offsets, coefficients)[0],
                                   reference, rtol=2e-5, atol=2e-6)
        other_x, other_y = np.ascontiguousarray(x * .5), np.ascontiguousarray(y * .3)
        streamed = pair.waveform_step(weights, other_x, other_y, coefficients)[0]
        if pair.enable_batch_uploads():
            batches = [(other_x, other_y), (x, y)]
            tickets = [pair.prefetch_batch(*values, i) for i, values in enumerate(batches)]
            assert all(tickets)
            for ticket, values, expected in zip(tickets, batches, (streamed, reference)):
                pair.select_batch_uploads(ticket)
                candidate = pair.waveform_step(weights, *values, coefficients)[0]
                pair.release_batch_uploads(ticket)
                np.testing.assert_allclose(candidate, expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(pair.step_resident(weights, offsets, coefficients)[0],
                                   reference, rtol=2e-5, atol=2e-6)
    finally:
        pair.close()


@requires_gpu
def test_async_adam_matches_synchronous_update():
    rng = np.random.default_rng(512)
    engine = gm._Engine(gm._library(), 3, 384, 1, .01, "LeakyReLU", None)
    try:
        weights = rng.normal(0, .1, 17).astype(np.float32)
        gradient = rng.normal(0, .1, 17).astype(np.float32)
        scales = np.array([1., .3], np.float32)
        moments = np.zeros(2 * weights.size, np.float32)
        engine.gpu_adam_create((10, 7), scales)
        engine.gpu_adam_set_state(moments)
        expected = engine.gpu_adam_update(weights, gradient, scales, 1, .001, 1., .0001)
        expected_state = engine.gpu_adam_get_state(moments.size)
        engine.gpu_adam_set_state(moments)
        engine.gpu_adam_update(weights, gradient, scales, 1, .001, 1., .0001, defer=True)
        np.testing.assert_array_equal(engine.gpu_adam_finish(weights.size), expected)
        np.testing.assert_array_equal(engine.gpu_adam_get_state(moments.size), expected_state)
    finally:
        engine.close()


@requires_gpu
@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
@pytest.mark.parametrize("defer", [False, True])
def test_gpu_adam_coupled_and_decoupled_weight_decay(kind, defer):
    from paranam.fast_cpu_training import optimize
    lib = gm._library()
    if not lib.has("pnam_gpu_adam_update_mode"):
        pytest.skip("requires native coupled Adam")
    rng = np.random.default_rng(413)
    pair = gm.GpugradPair(384, 1, (.01,.01), active_sides=(0,), use_profile=False)
    try:
        initial = [rng.normal(0,.1,n).astype(np.float32) for n in (10,7)]
        expected = [v.copy() for v in initial]
        actual = [v.copy() for v in initial]
        ref_moments = [(np.zeros_like(v),np.zeros_like(v)) for v in initial]
        moments = [(np.zeros_like(v),np.zeros_like(v)) for v in initial]
        optimizer = {"class":kind,"weight_decay":.1}
        rates = [.001,.0003]
        for step in range(1,5):
            gradients = [rng.normal(0,.2,v.shape).astype(np.float32) for v in initial]
            optimize(expected, gradients, ref_moments, step, rates, optimizer, .05)
            pair.update_gpu_adam(actual, gradients, moments, rates, step, .05, optimizer, defer=defer)
            pair.finish_gpu_adam(actual)
            pair.get_gpu_adam_state(moments)
            for x,y in zip(actual,expected):
                np.testing.assert_allclose(x,y,rtol=3e-5,atol=2e-7)
            for a,b in zip(moments,ref_moments):
                for x,y in zip(a,b):
                    np.testing.assert_allclose(x,y,rtol=4e-4,atol=2e-8)
    finally:
        pair.close()


@requires_gpu
@pytest.mark.parametrize("kind", ["HyperA2", "neural"])
def test_parametric_gpu_worker_applies_saved_choices_without_timing(kind, tmp_path, monkeypatch, capsys):
    from paranam.fast_cpu_training import read, run, save
    from tests.paranam.test_vulkan_a2 import _parametric_job

    monkeypatch.setattr("paranam.workspace.Workspace", lambda _: SimpleNamespace(fingerprint=lambda: "test"))
    def unexpected_tuning(*args, **kwargs):
        pytest.fail("The training worker must not measure candidate configurations")

    monkeypatch.setattr("paranam.native_autotune.choose", unexpected_tuning)
    monkeypatch.setattr("paranam.native_autotune.measure", unexpected_tuning)
    monkeypatch.setattr("paranam.hardware_optimization.gpu_benchmark_options",
                        lambda *args, **kwargs: {"hyper": True, "film": True, "adam": True,
                                                "activation_reuse": True, "prefetch": False})
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    job = _parametric_job(tmp_path, ny=2048, batch=2, epochs=1, vulkan=True, kind=kind)
    spec = read(job / "spec.json")
    spec["model"]["optimizer"] = {"class": "AdamW", "weight_decay": 0.}
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan_16bit"] = False
    save(job / "spec.json", spec)

    run(job, require_vulkan=True)
    log = capsys.readouterr().out
    assert "cpugrad GPU HyperA2/FiLM conditioner enabled" in log
    assert "cpugrad GPU Adam enabled" in log
    assert "asynchronous batch preparation" not in log
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as checkpoint:
        assert int(checkpoint["step"]) > 0
        assert np.isfinite(checkpoint["w0"]).all()


@requires_gpu
@pytest.mark.parametrize("spectral, convergence", [(False, True), (True, True), (True, False)])
def test_gpu_fir_and_level_match_host_fir_and_level(spectral, convergence):
    library = gm._library()
    if not library.has("pnam_gpu_ir_mode"):
        pytest.skip("requires native GPU FIR")
    frames, batch, taps = 1153, 2, 32
    rng = np.random.default_rng(128)
    from paranam.hardware_optimization import _weights
    base = _weights(3, gm.weight_count(3), rng)
    weights = np.concatenate((base, rng.normal(0, .003, taps - 1).astype(np.float32)))
    x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD + taps - 1)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    coefficients = np.zeros((batch, 8), np.float32)
    coefficients[:, 0] = 2. / y.size
    coefficients[:, 3] = .0005 if spectral else 0
    coefficients[:, 4] = .00001
    coefficients[:, 5] = 10 * np.log10(np.mean(y * y, axis=1))
    coefficients[:, 6] = 1.
    engine = gm._Engine(library, 3, frames, batch, .01, "LeakyReLU", None,
                        ir_taps=taps, spectral_convergence=convergence)
    try:
        engine.step_options(level=False)
        host = engine.step(weights, x, y, coefficients)
        engine.ir_mode(True)
        engine.step_options(level=True)
        device = engine.step(weights, x, y, coefficients)
        for actual, expected in ((device[:-taps+1], host[:-taps+1]), (device[-taps+1:], host[-taps+1:])):
            assert np.linalg.norm(actual - expected) <= .0003 * np.linalg.norm(expected)
    finally:
        engine.close()


@requires_gpu
@pytest.mark.parametrize("channels,mode", [(8, 1), (8, 2), (3, 2), (8, 3)])
def test_packed_gpu_arithmetic_executes_forward_and_backward(channels, mode):
    from paranam.hardware_optimization import _weights, relative_error

    frames, batch = 1024, 2
    lib = gm._library()
    engine = gm._Engine(lib, channels, frames, batch, .01, "LeakyReLU", None, half=True)
    try:
        if not engine.arithmetic_modes() & (1 << mode):
            pytest.skip("requires the selected FP16 arithmetic mode")
        rng = np.random.default_rng(128)
        w = _weights(channels, gm.weight_count(channels), rng)
        x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        co = np.zeros((batch, 8), np.float32)
        co[:, 0], co[:, 6] = 2 / y.size, 1
        ref = engine.step(w, x, y, co)
        ref_out, _ = engine.forward(w, x)
        engine.arithmetic(mode)
        gradient = engine.step(w, x, y, co)
        output, _ = engine.forward(w, x)
        for actual, expected in ((gradient, ref), (output, ref_out)):
            error = relative_error(actual, expected)
            assert error is not None and error < .02
        engine.arithmetic(0)
        np.testing.assert_array_equal(engine.step(w, x, y, co), ref)
    finally:
        engine.close()


@requires_gpu
@pytest.mark.parametrize("workload", ["hyper", "film"])
@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("clip", [None, .0001])
@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
@pytest.mark.parametrize("resident_audio", [False, True])
@pytest.mark.parametrize("arithmetic", [0, 1, 2, 3])
def test_resident_parametric_updates_match_regular_gpu_training(workload, spectral, clip, kind, resident_audio, arithmetic):
    from copy import deepcopy
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_training import optimize
    from paranam.hardware_optimization import relative_error

    lib = gm._library()
    if not lib.has("pnam_gpu_resident_init"):
        pytest.skip("requires native resident parametric API")
    source = ParametricProbe(workload, 8)
    model = source.model
    resident_model = deepcopy(model)
    frames, batch = 1153, 2
    rng = np.random.default_rng(128)
    x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    co = np.zeros((batch, 8), np.float32)
    co[:, 0], co[:, 3], co[:, 6] = 2 / y.size, .0005 if spectral else 0., 1.
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    resident_moments = [(np.zeros_like(p), np.zeros_like(p)) for p in resident_model.params]
    rates = [rate for group in model.groups for rate in [.001] + [.0003] * (len(group) - 1)]
    optimizer = {"class": kind, "weight_decay": .0001}
    reference = gm.GpugradPair(frames, batch, model.scales, spectral=spectral, use_profile=False, half=arithmetic != 0)
    actual = gm.GpugradPair(frames, batch, resident_model.scales, spectral=spectral, use_profile=False, half=arithmetic != 0)
    try:
        if arithmetic:
            if not any(engine.arithmetic_modes() & (1 << arithmetic) for engine in actual.engines):
                pytest.skip("requires this arithmetic mode for an acoustic width")
            for engine in (*reference.engines, *actual.engines):
                if engine.arithmetic_modes() & (1 << arithmetic):
                    engine.arithmetic(arithmetic)
        for engine in (*reference.engines, *actual.engines):
            engine.tuning(True, 32)
        if arithmetic:
            # Keep conditioner arithmetic identical before FP16 quantization;
            # this comparison isolates residency and optimizer transfers.
            assert reference.configure_conditioner(model)
        resident = gm.ResidentParametric(actual, resident_model, resident_moments)
        offsets = None
        if resident_audio:
            actual.attach_data(np.concatenate((x.ravel(), y.ravel())))
            offsets = np.column_stack((np.arange(batch) * x.shape[1],
                                       x.size + np.arange(batch) * frames)).astype(np.uint32)
        for step in (1, 2):
            controls = source.controls.copy()
            controls[0] += .1 * step
            weights = reference.conditioner_forward(model, controls) if arithmetic else model.forward(controls)
            acoustic = reference.step_single(weights, x, y, co)
            gradients = reference.conditioner_backward(model, acoustic) if arithmetic else model.backward(acoustic)
            optimize(model.params, gradients, moments, step, rates, optimizer, clip)
            assert resident.step(controls, x, y, co, step, .001, .0003, .0001, clip, kind == "AdamW", offsets)
        resident.sync()
        # Adam rounding differences can cross FP16 quantization boundaries on
        # the next step. Use the same 2% limit as the packed acoustic kernels.
        tolerance = .02 if arithmetic else .001
        for result, expected in zip(resident_model.params, model.params):
            assert relative_error(result, expected) < tolerance
        for result, expected in zip(resident_moments, moments):
            for value, reference_value in zip(result, expected):
                assert relative_error(value, reference_value) < (.03 if arithmetic else .003)
    finally:
        reference.close()
        actual.close()


@requires_gpu
@pytest.mark.parametrize("kind", ["HyperA2", "neural"])
def test_worker_uses_resident_parameters_and_writes_complete_checkpoint(kind, tmp_path, monkeypatch, capsys):
    from paranam.fast_cpu_training import read, run, save
    from tests.paranam.test_vulkan_a2 import _parametric_job

    if not gm._library().has("pnam_gpu_resident_prepare"):
        pytest.skip("requires native resident parametric API")
    monkeypatch.setattr("paranam.workspace.Workspace", lambda _: SimpleNamespace(fingerprint=lambda: "test"))
    monkeypatch.setenv("PARANAM_CPUGRAD_PARAMETRIC_RESIDENT", "1")
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    job = _parametric_job(tmp_path, ny=2048, batch=2, epochs=1, vulkan=True, kind=kind)
    spec = read(job / "spec.json")
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan_16bit"] = False
    save(job / "spec.json", spec)
    run(job, require_vulkan=True)
    output = capsys.readouterr().out
    assert "parameters, gradients and Adam resident on GPU" in output
    assert "Training throughput epoch" not in output
    assert "Training step timing epoch" not in output
    assert " | Validation ESR | " in output
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as checkpoint:
        previous_step = int(checkpoint["step"])
        assert previous_step > 0
        assert np.isfinite(checkpoint["w0"]).all()
        assert np.isfinite(checkpoint["m0"]).all()
    save(job / "epoch-target.json", {"epochs": 2})
    run(job, require_vulkan=True)
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as checkpoint:
        assert int(checkpoint["epoch"]) == 2
        assert int(checkpoint["step"]) > previous_step
        assert np.isfinite(checkpoint["w0"]).all()
        assert np.isfinite(checkpoint["m0"]).all()


@requires_gpu
@pytest.mark.parametrize("workload", ["hyper", "film"])
def test_resident_nonfinite_batch_preserves_parameters_and_moments(workload):
    from paranam.cpugrad_tuning import ParametricProbe

    if not gm._library().has("pnam_gpu_resident_prepare"):
        pytest.skip("requires native resident parametric API")
    probe = ParametricProbe(workload, 8)
    model = probe.model
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    initial = [p.copy() for p in model.params]
    pair = gm.GpugradPair(512, 1, model.scales, use_profile=False)
    try:
        resident = gm.ResidentParametric(pair, model, moments)
        x = np.full((1, 512 + gm.RECEPTIVE_FIELD), np.nan, np.float32)
        y = np.zeros((1, 512), np.float32)
        coefficients = np.zeros((1, 8), np.float32)
        coefficients[:, 0], coefficients[:, 6] = 2 / 512, 1.
        assert not resident.step(probe.controls, x, y, coefficients, 1, .001, .0003, 0., 1.)
        resident.sync()
        for actual, expected in zip(model.params, initial):
            np.testing.assert_array_equal(actual, expected)
        assert all(np.count_nonzero(value) == 0 for pair in moments for value in pair)
    finally:
        pair.close()


@requires_gpu
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_gpu_mute_waveform_matches_host(half, normalized):
    from paranam.fast_cpu_loss import waveform_gradient, waveform_coefficients
    from paranam.hardware_optimization import _weights
    rng = np.random.default_rng(47)
    frames, batch = 2048, 2
    pair = gm.GpugradPair(frames, batch, (.01, .01), active_sides=(0,),
                          devices=[0], half=half, spectral=False, use_profile=False)
    try:
        weights = [_weights(3, gm.weight_count(3), rng), None]
        samples = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        targets = np.zeros((batch, frames), np.float32)
        settings = dict(waveform_loss="dual_file_esr", dual_pre_emphasis=.85,
                        synthetic_mute_loss_weight=.7, waveform_loss_scale=.5,
                        synthetic_mute_loss_normalized=normalized)
        reference = (.02, .03)
        co = waveform_coefficients(targets, settings, reference, True)
        expected = pair.step(weights, samples, lambda side, pred:
                             waveform_gradient(pred, targets, settings, reference, True), summed=True)[0]
        actual = pair.waveform_step(weights, samples, targets, co)[0]
        np.testing.assert_allclose(actual, expected, rtol=.03 if half else .003, atol=2e-5)
        assert np.linalg.norm(actual - expected) <= (.02 if half else .003)*np.linalg.norm(expected)
    finally:
        pair.close()


@requires_gpu
@pytest.mark.parametrize("half", [False, True])
def test_shared_packed_matches_separate_contexts(half):
    rng = np.random.default_rng(814)
    frames, batch = 2048, 2
    kwargs = dict(half=half, spectral=True, use_profile=False)
    packed = gm.GpugradPair(frames, batch, (1., 1.), shared_packed=True, **kwargs)
    separate = gm.GpugradPair(frames, batch, (1., 1.), shared_packed=False, **kwargs)
    try:
        assert packed.shared_packed
        assert packed.engines[0].handle == packed.engines[1].handle
        # One shared data buffer gets the same budget as one separate buffer,
        # not half merely because the native packed handle has two models.
        assert packed.data_budget_bytes == separate.data_budget_bytes
        weights = [rng.normal(0, .03, gm.weight_count(c)).astype(np.float32) for c in (3,8)]
        x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        co = np.zeros((batch, 8), np.float32)
        co[:, 0], co[:, 3], co[:, 6] = 2/y.size, .0005, 1
        for pair in (packed, separate):
            for engine in pair.engines:
                engine.step_options(reuse=True)
        def check(actual, expected):
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, rtol=.03 if half else .003, atol=2e-5)
                assert np.linalg.norm(a-b) <= (.03 if half else .003)*np.linalg.norm(b) + 1e-8
        for _ in range(3):
            check(packed.spectral_step(weights, x, y, co), separate.spectral_step(weights, x, y, co))
            for w in weights:
                w *= .97
            x *= .95
        data = np.concatenate((x.ravel(), y.ravel()))
        offsets = np.column_stack((np.arange(batch)*x.shape[1], x.size+np.arange(batch)*frames)).astype(np.uint32)
        for pair in (packed, separate):
            assert pair.attach_data(data, offsets[:,1]) == batch
            pair.use_target_spectra(True)
        altered = co.copy()
        altered[:, 0] *= .73
        for positions, coefficients in ((offsets, co), (offsets[::-1].copy(), altered), (offsets, co)):
            check(packed.step_resident(weights, positions, coefficients),
                  separate.step_resident(weights, positions, coefficients))
        check(packed.forward(weights, x), separate.forward(weights, x))
        errors = [rng.normal(0, .01, y.shape).astype(np.float32) for _ in (0,1)]
        check(packed.backward(errors, summed=True), separate.backward(errors, summed=True))
    finally:
        packed.close()
        separate.close()


@requires_gpu
@pytest.mark.parametrize("workload", ["hyper", "film"])
@pytest.mark.parametrize("half_audio", [False, True])
def test_shared_resident_parametric_matches_separate(workload, half_audio):
    from copy import deepcopy
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.hardware_optimization import relative_error

    probe = ParametricProbe(workload, 8)
    models = [probe.model, deepcopy(probe.model)]
    frames, batch = 1153, 2
    pairs = [gm.GpugradPair(frames, batch, model.scales, spectral=True, use_profile=False,
                           shared_packed=shared) for model, shared in zip(models, (False, True))]
    try:
        assert pairs[1].shared_packed
        moments = [[(np.zeros_like(p), np.zeros_like(p)) for p in model.params] for model in models]
        residents = [gm.ResidentParametric(pair, model, state) for pair, model, state in zip(pairs, models, moments)]
        rng = np.random.default_rng(128)
        x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        # Odd starting offset and odd-length data exercise both half lanes.
        data = np.concatenate(([0.], x.ravel(), y.ravel())).astype(np.float16 if half_audio else np.float32)
        x = data[1:1+x.size].astype(np.float32).reshape(x.shape)
        y = data[1+x.size:].astype(np.float32).reshape(y.shape)
        offsets = np.column_stack((1+np.arange(batch)*x.shape[1], 1+x.size+np.arange(batch)*frames)).astype(np.uint32)
        co = np.zeros((batch, 8), np.float32)
        co[:, 0], co[:, 3], co[:, 6] = 2/y.size, .0005, 1
        # The reference stores the same rounded audio as FP32, to isolate storage.
        assert pairs[0].attach_data(data.astype(np.float32), offsets[:, 1]) == batch
        assert pairs[1].attach_data(data, offsets[:, 1]) == batch
        for pair in pairs:
            pair.use_target_spectra(True)
        for step, positions in enumerate((offsets, None, offsets), 1):
            controls = probe.controls.copy()
            controls[0] += .1*step
            for resident in residents:
                assert resident.step(controls, x, y, co, step, .001, .0003, .0001, .01, True, positions)
        for resident in residents:
            resident.sync()
        for a, b in zip(models[0].params, models[1].params):
            assert relative_error(a, b) < .001
        for a, b in zip(moments[0], moments[1]):
            for x, y in zip(a, b):
                assert relative_error(x, y) < .003
    finally:
        for pair in pairs:
            pair.close()


@requires_gpu
@pytest.mark.parametrize("half_audio", [False, True])
def test_resident_validation_preserves_capture_recordings(half_audio):
    frames, batch = 1153, 2
    rng = np.random.default_rng(42)
    pair = gm.GpugradPair(frames, batch, (1., 1.), use_profile=False, shared_packed=True)
    reference = gm.GpugradPair(frames, batch, (1., 1.), use_profile=False, shared_packed=False)
    try:
        assert pair.shared_packed
        assert pair.supports_evaluation_prediction
        pair.set_packed_cache_limit(24)
        for engine in pair.engines:
            engine.step_options(reuse=True)
        weights = [rng.normal(0, .03, gm.weight_count(c)).astype(np.float32) for c in (3, 8)]
        x = rng.normal(0, .1, (batch, frames + gm.RECEPTIVE_FIELD)).astype(np.float32)
        y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
        data = np.concatenate(([0.], x.ravel(), y.ravel())).astype(np.float16 if half_audio else np.float32)
        x = data[1:1+x.size].astype(np.float32).reshape(x.shape)
        y = data[1+x.size:].astype(np.float32).reshape(y.shape)
        starts = 1 + np.arange(batch)*x.shape[1]
        offsets = np.column_stack((starts, 1+x.size+np.arange(batch)*frames)).astype(np.uint32)
        pair.attach_data(data)
        co = np.zeros((batch, 8), np.float32)
        co[:, 6] = 1
        first = None
        for i in range(20):
            co[:, 0] = (i+1)/y.size
            result = pair.step_resident(weights, offsets, co)
            if i == 0:
                first = result
        recording_count = pair.lib.symbols["pnam_gpu_packed_recording_count"]
        assert recording_count(pair.engines[0].handle) == 20
        expected = np.stack([np.sum((v.astype(np.float64)-y)**2, axis=1)
                             for v in reference.forward(weights, x)], axis=1)
        np.testing.assert_allclose(pair.evaluation_errors(weights, x, y, starts), expected, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(pair.evaluation_errors(weights, x, y), expected, rtol=1e-4, atol=1e-6)
        assert recording_count(pair.engines[0].handle) == 20
        co[:, 0] = 1/y.size
        for actual, expected_grad in zip(pair.step_resident(weights, offsets, co), first):
            np.testing.assert_allclose(actual, expected_grad, rtol=1e-4, atol=1e-6)
        assert recording_count(pair.engines[0].handle) == 20
    finally:
        pair.close()
        reference.close()


def test_resident_dual_esr_defers_host_targets_without_changing_loss(monkeypatch):
    from paranam.fast_cpu_training import prepare_training_batch, parametric_gradients

    frames, batch, context = 8, 2, 3
    x = np.arange(30, dtype=np.float32) / 30
    y = -x.copy()
    p = np.zeros(3, np.float32)
    windows = [(0, 0), (0, 8)]
    settings = dict(waveform_loss="dual_file_esr", dual_pre_emphasis=.85)
    expected = [np.array([.25], np.float32), np.array([.5], np.float32)]
    calls = []

    def resident(weights, offsets, coefficients):
        calls.append("resident")
        return expected

    def streamed(weights, samples, targets, coefficients):
        calls.append("streamed")
        np.testing.assert_array_equal(targets, reference[3])
        np.testing.assert_array_equal(coefficients, reference[5])
        return expected

    gpu = SimpleNamespace(backend="cpugrad", single_submit=True, split_submit=False,
                          spectral_on_device=True, batch=batch, joined=False,
                          step_resident=resident, spectral_step=streamed)
    kwargs = dict(gpu=gpu, gpu_spectral=True, hyper_data=None, device_hyper=False,
                  resident_data=([0], [30]), use_recipe=True, modern=True,
                  waveform="dual_file_esr", spectral_weight=.0005, synthetic_indices=set(),
                  learning=settings, energies=[(.5, .25)], scales=[1.],
                  spectral_scales=[1.], reduction=1.)
    reference = prepare_training_batch(windows, [(x, y, p)], context, frames, batch, **kwargs)
    lazy = prepare_training_batch(windows, [(x, y, p)], context, frames, batch,
                                  defer_resident_targets=True, **kwargs)
    assert isinstance(lazy[3], list) and all(np.shares_memory(a, y) for a in lazy[3])
    np.testing.assert_array_equal(lazy[3], reference[3])
    np.testing.assert_array_equal(lazy[5], reference[5])
    audio = SimpleNamespace(gpu=gpu, gpu_spectral=True, active_sides=(0, 1))
    for weights in (expected, [w[None, :] for w in expected]):
        result = parametric_gradients(None, audio, weights, lazy[2], lazy[3], settings,
                                      (.5, .25), False, 1., .0005, 1.,
                                      device_offsets=lazy[4], prepared_coefficients=lazy[5])
        for a, b in zip(result, expected):
            np.testing.assert_array_equal(a, b)
    assert calls == ["resident", "streamed"]


@requires_gpu
@pytest.mark.parametrize("sides", [(0,), (1,), (0, 1)])
def test_bolt_reference_offsets_and_capture_reuse(monkeypatch, sides):
    frames, batch = 1153, 2
    rng = np.random.default_rng(43)
    # Reference-shader selection is fixed when each context is created,
    # so test both routes with separate contexts rather than changing the
    # environment of an already-created engine.
    monkeypatch.setenv("PARANAM_CPUGRAD_REFERENCE_SHADERS", "0")
    ref = gm.GpugradPair(frames, batch, (1., 1.), active_sides=sides, half=False,
                         use_profile=False, shared_packed=True, spectral_convergence=True)
    monkeypatch.setenv("PARANAM_CPUGRAD_REFERENCE_SHADERS", "1")
    pair = gm.GpugradPair(frames, batch, (1., 1.), active_sides=sides, half=False,
                          use_profile=False, shared_packed=True, spectral_convergence=True)
    try:
        if not pair.lib.has("pnam_gpu_step_times"):
            pytest.skip("reference shader ABI unavailable")
        for p in (ref, pair):
            p.attach_spectral(-300., spectral_convergence=True)
            p.set_packed_cache_limit(16)
            for engine in p.engines:
                if engine is not None:
                    engine.step_options(reuse=True)
        n = gm.RECEPTIVE_FIELD + 4*frames
        data = rng.normal(0, .1, 3*n).astype(np.float32)
        ref.attach_data(data)
        pair.attach_data(data)
        weights = [rng.normal(0, .03, gm.weight_count(c)).astype(np.float32) for c in (3, 8)]
        starts = np.array([0, frames], np.uint32)
        offsets = [np.column_stack((starts, starts+j*n+gm.RECEPTIVE_FIELD)).astype(np.uint32)
                   for j in (1, 2)]
        co = np.zeros((batch, 8), np.float32)
        co[:, 0], co[:, 1], co[:, 2], co[:, 3], co[:, 6] = .001, .0005, .85, .0005, 1.
        expected = [ref.step_resident(weights, o, co) for o in offsets]
        pair.native_step_times(reset=True)
        for i in (0, 1, 0, 1):
            actual = pair.step_resident(weights, offsets[i], co)
            for side in sides:
                np.testing.assert_allclose(actual[side], expected[i][side], rtol=2e-3, atol=2e-5)
        timings = pair.native_step_times(reset=True)
        assert timings and all(row["reused"] >= 2 for row in timings)
    finally:
        pair.close()
        ref.close()


@requires_gpu
@pytest.mark.parametrize("workload,sides,kind,streamed", [
    ("hyper", (0, 1), "Adam",False), ("hyper", (0,), "AdamW",False),
    ("hyper", (1,), "Adam",False), ("film", (0, 1), "AdamW",False),
    ("hyper",(0,1),"Adam",True), ("static",(0,1),"AdamW",True),
])
def test_native_host_parametric_step_matches_separate_step(workload, sides, kind, streamed):
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_training import optimize
    from paranam.fast_cpu_loss import waveform_coefficients
    from paranam.hardware_optimization import relative_error

    if workload=="static":
        from paranam.fast_cpu_training import Model
        from paranam import packed_tuning as tuning
        _,options=tuning.defaults("static")
        template=tuning.template("static",options)
        model,actual=Model(template),Model(template)
        controls=np.empty(0,np.float32)
    else:
        source=ParametricProbe(workload,8)
        model,actual=source.model,ParametricProbe(workload,8).model
        controls=source.controls.copy()
    frames, batch = 1153, 2
    rng = np.random.default_rng(128)
    n = gm.RECEPTIVE_FIELD + 3*frames
    x = rng.normal(0, .1, n).astype(np.float32)
    y = rng.normal(0, .1, n).astype(np.float32)
    train = [(x, y, controls)]
    data = np.concatenate((x, y))
    cache = ([0], [n])
    settings = dict(waveform_loss="mse" if workload=="static" else "dual_file_esr", dual_pre_emphasis=.85)
    energies, scales = [None if workload=="static" else (.01,.02)], [1.]
    spectral = .0005
    windows = [(0, 0), (0, frames)]
    co = waveform_coefficients(np.zeros((batch, frames), np.float32), settings, energies[0], False, 1.)
    co[:, 3], co[:, 6] = spectral, 1.
    offsets = gm.cache_offsets(cache, 0, windows, model.context)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    actual_moments = [(np.zeros_like(p), np.zeros_like(p)) for p in actual.params]
    rates = [rate for group in model.groups for rate in [.001] + [.0003]*(len(group)-1)]
    active_views = None
    if len(sides) == 1:
        side = sides[0]
        start = sum(len(g) for g in model.groups[:side])
        active_views = [(i, slice(None)) for i in range(start, start+len(model.groups[side]))]
    ref = gm.GpugradPair(frames, batch, model.scales, active_sides=sides, use_profile=False,
                         shared_packed=True, spectral=True)
    pair = gm.GpugradPair(frames, batch, actual.scales, active_sides=sides, use_profile=False,
                          shared_packed=True, spectral=True)
    session = None
    try:
        if not pair.lib.has("pnam_host_parametric_step"):
            pytest.skip("requires native host parametric ABI")
        for p in (ref, pair):
            p.attach_spectral(-300., spectral_convergence=True)
            p.attach_data(data)
            for e in p.engines:
                if e is not None:
                    e.tuning(True, 0)
                    e.step_options(reuse=True)
        if workload == "hyper":
            assert model.enable_host_hyper()
        if streamed and not pair.lib.has("pnam_host_parametric_capture_host"):
            pytest.skip("native streamed training ABI unavailable")
        session = gm.NativeHostParametric(pair, actual, actual_moments, train, None if streamed else cache,
            settings, energies, scales, scales, 1., spectral, set())
        assert session.can_step(windows)
        assert session.can_step(windows[:1]) == session.variable_batches
        sampled = session.can_sample(1)
        if sampled:
            # std::mt19937 and NumPy's legacy MT19937 use the same uint32
            # sequence for the fixed Bolt benchmark seed.
            sample_rng = np.random.RandomState(1)
        scheduled = session.can_run_schedule()
        later = []
        for step in (range(1, 5) if scheduled else (1, 2)):
            if sampled and step == 2:
                positions = sample_rng.randint(0, 2**32, size=batch, dtype=np.uint32) % 3
                windows = [(0, int(pos)*frames) for pos in positions]
                offsets = gm.cache_offsets(cache, 0, windows, model.context)
            weights = model.forward(controls)
            gradients = ref.step_resident(weights, offsets, co)
            if workload == "hyper" and len(sides) == 1:
                grads = model.branches[sides[0]].backward(gradients[sides[0]])
                gradients = [g for j, group in enumerate(model.groups)
                             for g in (grads if j == sides[0] else [np.zeros_like(p) for p in group])]
            else:
                gradients = model.backward(gradients)
            optimize(model.params, gradients, moments, step, rates,
                     {"class": kind, "weight_decay": .0001}, 1., active_views=active_views,
                     reference_host=True)
            if scheduled and step > 2:
                later.append((0, np.asarray([pos for _, pos in windows], dtype=np.uint32)))
            elif sampled and step == 2:
                assert session.sampled(step, 1, 3, frames, 0., .001, .0003, .0001, 1., kind == "AdamW") == 1
            else:
                assert session.step(windows, step, .001, .0003, .0001, 1., kind == "AdamW")
        if scheduled:
            if pair.lib.has("pnam_training_batch_loop"):
                driver = gm.NativeTrainingDriver(pair.lib)
                fallback_indices, accepted = [], []
                def fallback(i):
                    fallback_indices.append(i)
                    # A rejected CPU/streaming fallback does not advance Adam.
                    return 0
                assert driver.batches(4, batch, 3, lambda _: True, fallback,
                    lambda done, count, skipped, elapsed: accepted.append((done,count,skipped)),
                    native=session, schedule=[None,later[0],None,later[1]],
                    rates=[[.001,.0003]]*4, decay=.0001, clip=1., adamw=kind=="AdamW")
                assert fallback_indices == [0,2]
                assert accepted == [(2,1,0),(4,1,0)]
            else:
                assert session.run_schedule(later, 3, [[.001, .0003]]*2, .0001, 1.,
                                            kind == "AdamW", seconds=60.) == (2, 0)
        for got, expected in zip(actual.params, model.params):
            assert relative_error(got, expected) < .002
        for (m, v), (em, ev) in zip(actual_moments, moments):
            np.testing.assert_allclose(m, em, rtol=.01, atol=1e-6)
            np.testing.assert_allclose(v, ev, rtol=.02, atol=1e-8)
        assert session.times(reset=True)["acoustic GPU step"] > 0
        assert session.times() == {}
    finally:
        if session is not None:
            session.close()
        pair.close()
        ref.close()


@requires_gpu
@pytest.mark.parametrize("waveform", ["mse", "segment_esr", "dual_file_esr_level"])
def test_native_gpu_variable_batches(waveform):
    from paranam.fast_cpu_training import Model, optimize
    from paranam.fast_cpu_loss import waveform_gradient, spectral_gradient
    from paranam import packed_tuning as tuning
    _, opts = tuning.defaults("static")
    template = tuning.template("static", opts)
    expected, actual = Model(template), Model(template)
    for a,b in zip(actual.params,expected.params):
        a[:] = b
    frames,batch = 1153,2
    rng = np.random.default_rng(991)
    x = rng.normal(0,.1,actual.context+3*frames).astype(np.float32)
    y = rng.normal(0,.1,len(x)).astype(np.float32)
    # Force different eligibility and level between the two windows.
    y[actual.context:actual.context+frames] *= .00001
    controls = np.empty(0,np.float32)
    settings = dict(waveform_loss=waveform, dual_pre_emphasis=.85,
                    segment_esr_min_rms_dbfs=-60., rms_level_min_rms_dbfs=-60., rms_level_weight=.2)
    energies = (.01,.02) if waveform.startswith("dual_file") else None
    state = [(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
    ref_state = [(np.zeros_like(p),np.zeros_like(p)) for p in expected.params]
    spectral = .0005
    pair = gm.GpugradPair(frames,batch,actual.scales,use_profile=False,shared_packed=True,spectral=True)
    ref = gm.GpugradPair(frames,batch,expected.scales,use_profile=False,shared_packed=False)
    session = None
    states = [[], []]
    try:
        if not pair.lib.has("pnam_host_parametric_capture_batch"):
            pytest.skip("native variable batch ABI unavailable")
        pair.attach_spectral(-300.,spectral_convergence=True)
        # ref.step runs the separate Lite/Full chains concurrently. Each
        # MRSTFT state stores the forward spectra needed by its backward;
        # sharing states between the two callbacks races and corrupts the
        # CPU reference gradient. Keep one independent set per side.
        for side in ref.active_sides:
            states[side] = [gm.CpugradSpectralState(frames, library=ref.lib)
                            for _ in range(batch)]
        session = gm.NativeHostParametric(pair,actual,state,[(x,y,controls)],None,settings,
                                        [energies],[1.],[1.],1.,spectral,set())
        for step,positions in enumerate(([0,frames],[frames],[0,frames]),1):
            windows = [(0,p) for p in positions]
            samples = [x[p:p+frames+actual.context] for p in positions]
            target = np.stack([y[p+actual.context:p+actual.context+frames] for p in positions])
            weights = expected.forward(controls)
            def loss(side,pred):
                return (waveform_gradient(pred,target,settings,energies,False,1.) +
                        spectral*spectral_gradient(pred,target,native=states[side][:len(positions)]))
            grad = expected.backward(ref.step(weights,samples,loss,summed=True))
            optimize(expected.params,grad,ref_state,step,[.001]*len(expected.params),
                     {"class":"AdamW","weight_decay":.0001},1.,reference_host=True)
            assert session.can_step(windows)
            assert session.run_schedule(session.prepare_schedule([windows]),step,[[.001,.0003]],
                                        .0001,1.,True,seconds=60.) == (1,0)
        for (m,v),(em,ev) in zip(state,ref_state):
            np.testing.assert_allclose(m,em,rtol=.03,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.06,atol=2e-8)
    finally:
        if session is not None:
            session.close()
        for side_states in states:
            for state_ in side_states:
                state_.close()
        ref.close()
        pair.close()


def test_native_cpu_mse_and_waveform_mrstft_match_reference():
    from paranam import gpugrad_model as gm
    from paranam.fast_cpu_loss import waveform_gradient, waveform_coefficients, spectral_gradient
    native = gm.NativeCpuPool.try_create_for_cpu(2)
    if native is None:
        pytest.skip("native CPU MSE pool unavailable")
    kernels, states = [], []
    rng = np.random.default_rng(321)
    frames = 2048
    try:
        kernels = [gm.CpugradKernel(c, frames, 1.) for c in (3,8)]
        weights = [rng.normal(0,.01,k.count).astype(np.float32) for k in kernels]
        samples = [rng.normal(0,.1,frames+gm.RECEPTIVE_FIELD).astype(np.float32) for k in kernels]
        target = rng.normal(0,.1,(2,frames)).astype(np.float32)
        mse = native.mse([3,8], [1.,1.], weights, samples, target, "LeakyReLU", .7)
        for actual, kernel, w, x, y in zip(mse,kernels,weights,samples,target):
            np.testing.assert_allclose(actual,kernel.mse(w,x,y,.7),rtol=1e-5,atol=1e-7)
        pred = rng.normal(0,.1,target.shape).astype(np.float32)
        settings = {"waveform_loss":"dual_file_esr", "dual_pre_emphasis":.85}
        energies = (.02,.04)
        coeff = waveform_coefficients(target,settings,energies,False,.8)
        coeff[:,3] = .0005
        coeff[:,6] = .5
        if not native.lib.has("pnam_cpu_pool_loss"):
            pytest.skip("native CPU loss unavailable")
        states = [gm.CpugradSpectralState(frames,library=native.lib) for _ in range(2)]
        for convergence in (False,True):
            expected = (waveform_gradient(pred,target,settings,energies,False,.8) +
                        .0005*spectral_gradient(pred,target,native=states,spectral_convergence=convergence))*.5
            actual = native.loss(pred,target,coeff,states,convergence)
            np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=2e-7)
    finally:
        native.close()
        for state in states:
            state.close()
        for kernel in kernels:
            kernel.close()


@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
@pytest.mark.parametrize("clip", [None,.03,1000.])
def test_grouped_native_adam_matches_reference(kind, clip):
    from paranam import gpugrad_model as gm
    from paranam.fast_cpu_training import optimize
    rng = np.random.default_rng(108)
    params = [rng.normal(0,.1,n).astype(np.float32) for n in (33,79)]
    actual = [p.copy() for p in params]
    gradients = [rng.normal(0,.03,p.shape).astype(np.float32) for p in params]
    expected_state = [(np.zeros_like(p),np.zeros_like(p)) for p in params]
    actual_state = [(np.zeros_like(p),np.zeros_like(p)) for p in actual]
    rates = [.001,.0003]
    for step in (1,2,3):
        optimize(params,gradients,expected_state,step,rates,{"class":kind,"weight_decay":.005},clip)
        if not gm.grouped_host_adam(actual,gradients,actual_state,step,rates,.005,clip,kind=="AdamW",True):
            pytest.skip("native grouped Adam unavailable")
    for p,q in zip(params,actual):
        np.testing.assert_allclose(p,q,rtol=1e-6,atol=1e-7)
    for (m,v),(em,ev) in zip(actual_state,expected_state):
        np.testing.assert_allclose(m,em,rtol=1e-6,atol=1e-8)
        np.testing.assert_allclose(v,ev,rtol=1e-6,atol=1e-9)


@pytest.mark.parametrize("workload", ["hyper","film"])
def test_native_host_conditioners_match_numpy(workload):
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.hardware_optimization import relative_error
    source = ParametricProbe(workload,8)
    expected = source.model
    actual = ParametricProbe(workload,8).model
    for target, param in zip(actual.params,expected.params):
        target[:] = param
    if not (actual.enable_host_film() if workload=="film" else actual.enable_host_hyper()):
        pytest.skip("native host conditioner unavailable")
    rng = np.random.default_rng(13)
    ref = expected.forward(source.controls)
    got = actual.forward(source.controls)
    for a,b in zip(got,ref):
        assert relative_error(a,b) < 1e-4
    acoustic = [rng.normal(0,.01,w.shape).astype(np.float32) for w in ref]
    for a,b in zip(actual.backward(acoustic),expected.backward(acoustic)):
        assert relative_error(a,b) < 1e-3


@pytest.mark.parametrize("workload,waveform,spectral",[
    ("static","mse",0.),("static","mse",.0005),("hyper","dual_file_esr",.0005),
    ("film","dual_file_esr",.0005),("hyper","segment_esr",.0005),
    ("film","dual_file_esr_level",.0005)])
@pytest.mark.parametrize("short", [False, True])
def test_full_native_cpu_step_matches_host(workload,waveform,spectral,short):
    from concurrent.futures import ThreadPoolExecutor
    from paranam import gpugrad_model as gm, packed_tuning as tuning
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_training import Model, Audio, parametric_gradients, optimize
    from paranam.hardware_optimization import relative_error
    if workload=="static":
        _,options=tuning.defaults("static")
        template=tuning.template("static",options)
        reference,actual=Model(template),Model(template,native_storage=True)
        controls=np.empty(0,np.float32)
    else:
        source=ParametricProbe(workload,8)
        reference,actual=source.model,ParametricProbe(workload,8).model
        controls=source.controls
    for target,param in zip(actual.params,reference.params):
        target[:]=param
    frames,batch=1153,2
    rng=np.random.default_rng(45)
    x=rng.normal(0,.1,reference.context+3*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    train=[(x,y,controls)]
    settings={"waveform_loss":waveform,"dual_pre_emphasis":.85,
              "segment_esr_min_rms_dbfs":-60.,"rms_level_min_rms_dbfs":-60.,"rms_level_weight":.2}
    energies=[(.01,.02) if waveform.startswith("dual_file") else None]
    ref_state=[(np.zeros_like(p),np.zeros_like(p)) for p in reference.params]
    state=[(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
    ref_audio,actual_audio=Audio(reference,frames),Audio(actual,frames)
    ref_audio.deterministic=True
    actual_audio.mrstft_backend=ref_audio.mrstft_backend="native-audiofft"
    session=gm.NativeHostCpu.try_create(actual_audio,actual,state,train,settings,energies,[1.],[1.],
                                        1.,spectral,set(),batch,2,False,True)
    if session is None:
        pytest.skip("full native CPU training unavailable")
    try:
        windows=[(0,0)] if short else [(0,0),(0,frames)]
        samples=[x[pos:pos+frames+reference.context] for _,pos in windows]
        targets=np.stack([y[pos+reference.context:pos+reference.context+frames] for _,pos in windows])
        rates=[r for group in reference.groups for r in [.001]+[.0003]*(len(group)-1)]
        with ThreadPoolExecutor(2) as pool:
            w=reference.forward(controls)
            acoustic=parametric_gradients(pool,ref_audio,w,samples,targets,settings,energies[0],
                                           False,1.,spectral,1.)
            optimize(reference.params,reference.backward(acoustic),ref_state,1,rates,
                     {"class":"AdamW","weight_decay":.0001},1.)
        driver=gm.NativeTrainingDriver(session.lib)
        done=[]
        assert driver.batches(1,batch,1,lambda _:True,lambda _:pytest.fail("unexpected CPU fallback"),
                lambda d,c,s,t: done.append((d,c,s)),native=session,schedule=session.prepare_schedule([windows]),
                rates=[[.001,.0003]],decay=.0001,clip=1.,adamw=True)
        assert done==[(1,1,0)]
        for a,b in zip(actual.params,reference.params):
            np.testing.assert_allclose(a,b,rtol=.003,atol=2e-6)
        for (m,v),(em,ev) in zip(state,ref_state):
            np.testing.assert_allclose(m,em,rtol=.02,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.04,atol=1e-8)
    finally:
        session.close()


@pytest.mark.parametrize("frames,taps", [(17,2),(1153,19),(8192,513),(8192,8192)])
def test_native_trainable_ir_fft_forward_and_both_adjoints(frames,taps):
    from scipy.signal import convolve, correlate
    rng=np.random.default_rng(42)
    raw=rng.normal(0,.1,frames+taps-1).astype(np.float32)
    tail=rng.normal(0,.01,taps-1).astype(np.float32)
    error=rng.normal(0,.01,frames).astype(np.float32)
    try:
        native=gm.NativeFirFFT(raw,tail)
    except gm.CpugradUnavailable:
        pytest.skip("native FFT FIR ABI unavailable")
    try:
        w=np.r_[np.float32(1),tail]
        np.testing.assert_allclose(native.forward(),convolve(raw,w,"valid"),rtol=3e-4,atol=2e-6)
        dx,dh=native.backward(error)
        np.testing.assert_allclose(dx,convolve(error,w[::-1],"full"),rtol=3e-4,atol=2e-6)
        np.testing.assert_allclose(dh,correlate(raw,error,"valid")[::-1][1:],rtol=3e-4,atol=2e-6)
        dx2,dh2=native.backward(error)
        np.testing.assert_array_equal(dx,dx2)
        np.testing.assert_array_equal(dh,dh2)
    finally:
        native.close()


@requires_gpu
@pytest.mark.parametrize("taps,fft", [(0,False),(19,False),(513,True)])
@pytest.mark.parametrize("strict_native", [False, True])
def test_deterministic_native_gpu_step_and_trainable_ir(taps,fft,monkeypatch,strict_native):
    from paranam.fast_cpu_training import Model
    from paranam import packed_tuning as tuning
    from paranam.trainable_ir import wrap_nam

    monkeypatch.setenv("PARANAM_CPUGRAD_GPU_IR","0")
    monkeypatch.setenv("PARANAM_FAST_CPU_IR_FFT","1" if fft else "0")
    _,options=tuning.defaults("static")
    template=tuning.template("static",options)
    if taps:
        for sub in template["model"]["config"]["submodels"]:
            sub["model"]=wrap_nam(sub["model"],np.zeros(taps-1,np.float32))
    frames,batch=1153,2
    rng=np.random.default_rng(45)
    model=Model(template)
    x=rng.normal(0,.1,model.context+3*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    train=[(x,y,np.empty(0,np.float32))]
    results=[]
    for repeat in range(2):
        actual=Model(template,native_storage=True)
        moments=[(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
        pair=gm.GpugradPair(frames,batch,actual.scales,ir_taps=taps,deterministic=strict_native,
                            use_profile=False,spectral=True)
        session=None
        try:
            session=gm.NativeHostParametric(pair,actual,moments,train,None,
                {"waveform_loss":"mse"},[None],[1.],[1.],1.,.0005,set(),gpu_spectral=not taps)
            windows=[(0,0),(0,frames)]
            assert session.can_step(windows)
            assert session.step(windows,1,.001,.001,0.,1.,True)
            results.append([p.copy() for p in actual.params])
            if taps:
                assert any(np.any(p[-(taps-1):] != 0) for p in actual.bases)
        finally:
            if session is not None:
                session.close()
            pair.close()
    for a,b in zip(*results):
        np.testing.assert_array_equal(a,b)


@requires_gpu
@pytest.mark.parametrize("workload,sides,half", [
    ("hyper", (0,1), False), ("hyper", (0,1), True),
    ("hyper", (0,), True), ("hyper", (1,), True),
    ("film", (0,1), True),
])
@pytest.mark.parametrize("strict_native", [False, True])
def test_deterministic_gpu_respects_precision_and_shared_context(workload, sides, half, monkeypatch, strict_native):
    from paranam.fast_cpu_training import Model
    from paranam import packed_tuning as tuning

    monkeypatch.delenv("PARANAM_CPUGRAD_SHARED_CONTEXT", raising=False)
    _, options = tuning.defaults(workload)
    options["hypernetwork_activation"] = "AdaptiveTanh"
    template = tuning.template(workload, options)
    frames,batch = 1153,2
    rng = np.random.default_rng(43)
    x = rng.normal(0,.1,gm.RECEPTIVE_FIELD+3*frames).astype(np.float32)
    y = rng.normal(0,.1,len(x)).astype(np.float32)
    controls = rng.uniform(-.5,.5,4).astype(np.float32)
    snapshots = []
    for repeat in range(2):
        model = Model(template,native_storage=True)
        state = [(np.zeros_like(p),np.zeros_like(p)) for p in model.params]
        try:
            pair = gm.GpugradPair(frames,batch,model.scales,active_sides=sides,
                half=half,deterministic=strict_native,shared_packed=True,use_profile=False,spectral=True)
        except RuntimeError as error:
            if half and "no 16-bit storage buffer access" in str(error):
                pytest.skip("Vulkan device lacks FP16 storage")
            raise
        session = None
        try:
            assert pair.lib.capabilities() & gm.CAP_GPU_FIXED_ORDER_PARALLEL
            assert pair.shared_packed == (len(sides)==2)
            assert all(item["storage16"] == half for item in pair.precision_report())
            pair.attach_spectral(-300.,spectral_convergence=True)
            cache = None
            if half:
                pair.attach_data(np.concatenate((x,y)))
                cache = ([0],[len(x)])
            session = gm.NativeHostParametric(pair,model,state,[(x,y,controls)],cache,
                {"waveform_loss":"dual_file_esr", "dual_pre_emphasis":.85},
                [(.01,.02)],[1.],[1.],1.,.0005,set(),ir_workers=3)
            for step, positions in enumerate(((0,frames),(frames,),(frames,0),(0,frames)),1):
                assert session.step([(0,p) for p in positions],step,.001,.0003,.0001,.1,True)
            snapshots.append([p.copy() for p in model.params] + [v.copy() for m in state for v in m])
        finally:
            if session is not None:
                session.close()
            pair.close()
    for a,b in zip(*snapshots):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a,b)


@requires_gpu
@pytest.mark.parametrize("mode", ["conditioner","adam","resident","resident_short","prefetch"])
def test_native_optimized_schedule_matches_host_step(mode):
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_training import optimize
    from paranam.fast_cpu_loss import waveform_coefficients
    from paranam.hardware_optimization import relative_error

    source=ParametricProbe("hyper",8)
    ref,actual=source.model,ParametricProbe("hyper",8).model
    for target,value in zip(actual.params,ref.params):
        target[:]=value
    frames,batch=1153,2
    rng=np.random.default_rng(202)
    x=rng.normal(0,.1,ref.context+3*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    train=[(x,y,source.controls)]
    settings={"waveform_loss":"dual_file_esr","dual_pre_emphasis":.85}
    energies=[(.01,.02)]
    co=waveform_coefficients(np.zeros((batch,frames),np.float32),settings,energies[0],False,1.)
    co[:,3],co[:,6]=.0005,1.
    moments=[(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
    ref_moments=[(np.zeros_like(p),np.zeros_like(p)) for p in ref.params]
    rates=[r for group in ref.groups for r in [.001]+[.0003]*(len(group)-1)]
    reference=gm.GpugradPair(frames,batch,ref.scales,use_profile=False,spectral=True)
    pair=gm.GpugradPair(frames,batch,actual.scales,use_profile=False,spectral=True,
                         shared_packed=mode!="prefetch",prefetch=mode=="prefetch")
    session=None
    resident=None
    try:
        for engine in (reference,pair):
            for side in engine.active_sides:
                engine.engines[side].tuning(True,0)
        if mode=="conditioner":
            assert pair.configure_conditioner(actual)
        elif mode=="adam":
            pair.configure_gpu_adam(actual.params,moments)
        elif mode in ("resident","resident_short"):
            resident=gm.ResidentParametric(pair,actual,moments)
        session=gm.NativeHostParametric(pair,actual,moments,train,None,settings,energies,
            [1.],[1.],1.,.0005,set(),resident_optimizer=mode in ("resident","resident_short"),
            device_conditioner=mode=="conditioner",device_adam=mode=="adam",
            async_adam=mode=="adam",host_prefetch=mode=="prefetch")
        windows=[(0,0),(0,frames)]
        batches=[windows,windows[:1],windows] if mode=="resident_short" else [windows,windows]
        if mode=="resident_short" and not session.variable_batches:
            pytest.skip("native variable batch ABI unavailable")
        for step,current in enumerate(batches,1):
            samples=[x[pos:pos+frames+ref.context] for _,pos in current]
            targets=np.stack([y[pos+ref.context:pos+ref.context+frames] for _,pos in current])
            coeff=waveform_coefficients(targets,settings,energies[0],False,1.)
            coeff[:,3],coeff[:,6]=.0005,1.
            gradients=reference.spectral_step(ref.forward(source.controls),samples,targets,coeff)
            optimize(ref.params,ref.backward(gradients),ref_moments,step,rates,
                {"class":"AdamW","weight_decay":.0001},1.,reference_host=True)
        schedule=session.prepare_schedule(batches)
        assert session.run_schedule(schedule,1,[[.001,.0003]]*len(batches),.0001,1.,True,seconds=60.)==(len(batches),0)
        if mode=="resident_short":
            assert not session.resident_active()
        elif resident is not None:
            resident.sync()
        if mode=="adam":
            pair.get_gpu_adam_state(moments)
        for actual_param,expected in zip(actual.params,ref.params):
            assert relative_error(actual_param,expected)<.003
        for (m,v),(em,ev) in zip(moments,ref_moments):
            np.testing.assert_allclose(m,em,rtol=.03,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.05,atol=1e-8)
    finally:
        if session is not None:
            session.close()
        pair.close()
        reference.close()


@requires_gpu
@pytest.mark.parametrize("mode", ["conditioner", "adam", "resident", "prefetch"])
def test_standard_native_gpu_optimizations_repeat_bitwise(mode):
    """Fixed inputs/initial state, but no legacy deterministic kernel policy."""
    from paranam.fast_cpu_training import Model
    from paranam import packed_tuning as tuning

    _, options = tuning.defaults("hyper")
    options["hypernetwork_activation"] = "Softplus"
    template = tuning.template("hyper", options)
    frames, batch = 1153, 2
    rng = np.random.default_rng(938)
    x = rng.normal(0, .1, gm.RECEPTIVE_FIELD + 3*frames).astype(np.float32)
    y = rng.normal(0, .1, len(x)).astype(np.float32)
    controls = rng.uniform(-.5, .5, 4).astype(np.float32)
    snapshots = []
    for _ in range(2):
        model = Model(template, native_storage=True)
        moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
        pair = gm.GpugradPair(frames, batch, model.scales, spectral=True,
            deterministic=False, use_profile=False,
            shared_packed=mode != "prefetch", prefetch=mode == "prefetch")
        session = resident = None
        try:
            for side in pair.active_sides:
                pair.engines[side].tuning(True, 0)
            if mode == "conditioner":
                assert pair.configure_conditioner(model)
            elif mode == "adam":
                pair.configure_gpu_adam(model.params, moments)
            elif mode == "resident":
                resident = gm.ResidentParametric(pair, model, moments)
            session = gm.NativeHostParametric(pair, model, moments, [(x, y, controls)],
                None, {"waveform_loss": "dual_file_esr", "dual_pre_emphasis": .85},
                [(.01,.02)], [1.], [1.], 1., .0005, set(),
                resident_optimizer=resident is not None, device_conditioner=mode == "conditioner",
                device_adam=mode == "adam", async_adam=mode == "adam",
                host_prefetch=mode == "prefetch")
            batches = [[(0, 0), (0, frames)], [(0, frames), (0, 2*frames)], [(0, 0), (0, frames)]]
            schedule = session.prepare_schedule(batches)
            assert session.run_schedule(schedule, 1, [[.001,.0003]]*len(batches),
                .0001, 1., True, seconds=60.) == (len(batches), 0)
            if resident is not None:
                resident.sync()
            if mode == "adam":
                pair.finish_gpu_adam(model.params)
                pair.get_gpu_adam_state(moments)
            snapshots.append([p.copy() for p in model.params] +
                [v.copy() for m in moments for v in m])
        finally:
            if session is not None:
                session.close()
            pair.close()
    for a, b in zip(*snapshots):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)


def test_native_cpu_legacy_clock_mask_and_profile():
    from concurrent.futures import ThreadPoolExecutor
    from paranam import gpugrad_model as gm, packed_tuning as tuning
    from paranam.fast_cpu_training import Model, Audio, optimize
    _, opts=tuning.defaults("static")
    template=tuning.template("static",opts)
    ref,actual=Model(template),Model(template,native_storage=True)
    for a,b in zip(actual.params,ref.params): a[:]=b
    frames,batch=1153,2
    rng=np.random.default_rng(44)
    x=rng.normal(0,.1,ref.context+3*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    controls=np.empty(0,np.float32)
    train=[(x,np.full_like(y,np.nan),controls),(x,y,controls)]
    settings={"waveform_loss":"mse"}
    # A legacy disconnected span and the nonselected Full branch must be
    # untouched even with nonzero previous Adam moments and weight decay.
    views=[(0,slice(3,None))]
    state=[(np.full_like(p,.01),np.full_like(p,.02)) for p in actual.params]
    ref_state=[(m.copy(),v.copy()) for m,v in state]
    initial=[p.copy() for p in actual.params]
    audio,ref_audio=Audio(actual,frames),Audio(ref,frames)
    audio.active_sides=ref_audio.active_sides=(0,)
    audio.mrstft_backend=ref_audio.mrstft_backend="native-audiofft"
    session=gm.NativeHostCpu.try_create(audio,actual,state,train,settings,[None,None],[1.,1.],[1.,1.],
                 1.,0.,set(),batch,2,False,True,optimizer_views=views,legacy_clock=True,profiling=True)
    if session is None: pytest.skip("native legacy policy unavailable")
    try:
        # The valid short batch must use the first LR, not the second,
        # because the preceding nonfinite update was rejected.
        with ThreadPoolExecutor(2) as pool:
            samples=[x[:ref.context+frames]]
            target=np.stack([y[ref.context:ref.context+frames]])
            gradients=ref.backward(ref_audio.cpu_mse_gradients(ref.forward(controls),samples,target,1.,pool))
            optimize(ref.params,gradients,ref_state,1,[.001,.001],
                     {"class":"AdamW","weight_decay":.1},1.,active_views=views,native_grouped=True)
        driver=gm.NativeTrainingDriver(session.lib)
        progress=[]
        schedule=session.prepare_schedule([[(0,0),(0,frames)],[(1,0)]])
        assert all(item is not None for item in schedule)
        assert driver.batches(2,batch,1,lambda _:True,lambda _:pytest.fail("legacy Python fallback"),
                 lambda d,c,s,t:progress.append((d,c,s)),native=session,schedule=schedule,
                 rates=[[.001,.0003],[.03,.01]],decay=.1,clip=1.,adamw=True)
        assert sum(row[2] for row in progress)==1
        np.testing.assert_array_equal(actual.params[0][:3],initial[0][:3])
        np.testing.assert_array_equal(actual.params[1],initial[1])
        for a,b in zip(actual.params,ref.params): np.testing.assert_allclose(a,b,rtol=.003,atol=2e-6)
        for (m,v),(em,ev) in zip(state,ref_state):
            np.testing.assert_allclose(m,em,rtol=.02,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.04,atol=1e-8)
        phases=session.phase_totals()
        assert phases["acoustic CPU step"]>0 and phases["adam"]>0
        assert session.phase_totals()=={}
    finally:
        session.close()


@requires_gpu
def test_native_joined_partitioned_gpu_profile():
    from paranam import packed_tuning as tuning
    from paranam.fast_cpu_training import Model, optimize
    from paranam.fast_cpu_loss import waveform_coefficients
    _,opts=tuning.defaults("static")
    template=tuning.template("static",opts)
    ref,actual=Model(template),Model(template)
    for a,b in zip(actual.params,ref.params):a[:]=b
    # Two independent Vulkan contexts on one device exercise the same
    # native partition dispatcher without needing two physical GPUs in CI.
    frames,batch=1153,4
    rng=np.random.default_rng(321)
    x=rng.normal(0,.1,ref.context+5*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    controls=np.empty(0,np.float32)
    state=[(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
    ref_state=[(np.zeros_like(p),np.zeros_like(p)) for p in ref.params]
    pair=gm.GpugradPair(frames,batch,actual.scales,devices=[0,0],use_profile=False)
    reference=gm.GpugradPair(frames,batch,ref.scales,use_profile=False)
    session=None
    try:
        if not pair.lib.has("pnam_host_training_options"):
            pytest.skip("native profiling policy unavailable")
        settings={"waveform_loss":"mse"}
        session=gm.NativeHostParametric(pair,actual,state,[(x,y,controls)],None,settings,
                   [None],[1.],[1.],1.,0.,set(),activation_reuse=True,profiling=True)
        positions=[0,3*frames,frames,4*frames]
        windows=[(0,i) for i in positions]
        xs=[x[i:i+frames+ref.context] for i in positions]
        ys=np.stack([y[i+ref.context:i+ref.context+frames] for i in positions])
        co=waveform_coefficients(ys,settings)
        grad=reference.step(ref.forward(controls),xs,lambda side,pred:2*(pred-ys)/ys.size,summed=True)
        optimize(ref.params,ref.backward(grad),ref_state,1,[.001,.001],
                 {"class":"AdamW","weight_decay":.0001},1.)
        assert session.native_activation_reuse
        assert session.run_schedule(session.prepare_schedule([windows]),1,[[.001,.0003]],
                                    .0001,1.,True,seconds=60.)==(1,0)
        for (m,v),(em,ev) in zip(state,ref_state):
            np.testing.assert_allclose(m,em,rtol=.03,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.05,atol=1e-8)
        assert session.phase_totals()["acoustic GPU step"]>0
        stats=session.gpu_profile()
        if stats:
            assert any("GPU 0 joined" in key for key in stats)
            assert any("GPU 1 joined" in key for key in stats)
        assert session.gpu_profile()=={}
    finally:
        if session is not None: session.close()
        pair.close()
        reference.close()


@requires_gpu
@pytest.mark.parametrize("half", [False, True])
def test_mixed_capture_gpu_accumulates_capture_local_gradients(half):
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_loss import file_energies

    frames, batch = 1153, 4
    rng = np.random.default_rng(42)
    probe = ParametricProbe("hyper", 8)
    model = probe.model
    length = gm.RECEPTIVE_FIELD + 4 * frames
    train = [(rng.normal(0, .1, length).astype(np.float32),
              rng.normal(0, scale, length).astype(np.float32),
              probe.controls.copy() * sign)
             for scale, sign in ((.1, 1), (.02, -1))]
    settings = dict(waveform_loss="dual_file_esr", dual_pre_emphasis=.85)
    energies = file_energies([y[gm.RECEPTIVE_FIELD:] for _, y, _ in train], set(), .85, 40.)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    pair = gm.GpugradPair(frames, batch, model.scales, active_sides=(1,),
                          use_profile=False, half=half, spectral=True)
    session = None
    try:
        pair.attach_spectral(-300., spectral_convergence=True)
        for e in pair.engines:
            if e is not None:
                e.tuning(True, 0)
                e.step_options(reuse=True)
        session = gm.NativeHostParametric(pair, model, moments, train, None,
            settings, energies, [1., 1.], [1., 1.], 1., .0005, set())
        assert session.variable_batches
        groups = [[(0, 0), (0, frames), (0, 2 * frames)], [(1, frames)]]
        original = [p.copy() for p in model.params]
        expected = [np.zeros_like(p) for p in model.params]
        for group in groups:
            assert session.step(group, 1, 0., 0., 0., None, False)
            for dst, (m, v) in zip(expected, moments):
                dst += m * (len(group) / batch)
                m.fill(0.)
                v.fill(0.)
        for p, initial in zip(model.params, original):
            np.testing.assert_array_equal(p, initial)
        driver = gm.NativeTrainingDriver(pair.lib)
        # Even old callers that request global normalization must now use
        # the established capture-local loss.
        driver.configure_mixed_levels(session, energies)
        windows = groups[0] + groups[1]
        reports = []
        assert driver.mixed_batches([windows], 1, lambda _: True,
            lambda done, count, skipped, _: reports.append((done, count, skipped)),
            native=session, rates=[[0., 0.]], decay=0., clip=None, adamw=False)
        assert reports == [(1, 1, 0)]
        assert any(np.linalg.norm(m) > 0 for m in expected)
        for (m, v), ref in zip(moments, expected):
            np.testing.assert_allclose(m, ref, rtol=2e-4, atol=1e-8)
            np.testing.assert_allclose(v, .1 * ref**2, rtol=5e-4, atol=1e-11)
        # Repeated actual updates, alternating the order and short groups.
        for step in range(2, 5):
            ordered = windows if step % 2 else groups[1] + groups[0]
            assert driver.mixed_batches([ordered], step, lambda _: True,
                lambda done, count, skipped, _: reports.append((done, count, skipped)),
                native=session, rates=[[.001, .0003]], decay=0., clip=1., adamw=False)
        assert all(skipped == 0 for _, _, skipped in reports)
        assert all(np.isfinite(p).all() for p in model.params)
        assert all(np.isfinite(a).all() for pair in moments for a in pair)
    finally:
        if session is not None:
            session.close()
        pair.close()
