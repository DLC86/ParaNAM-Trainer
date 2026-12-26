from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pytest

from paranam import gpugrad_model as gm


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


@pytest.mark.skipif(os.environ.get("PARANAM_TEST_CPUGRAD_GPU") != "1",
                    reason="requires the cpugrad Vulkan build")
@pytest.mark.parametrize("convergence", [False, True])
def test_gpu_direct_spectral_matches_host(convergence):
    rng = np.random.default_rng(42)
    frames, batch = 2048, 2
    pair = gm.GpugradPair(frames, batch, (1., 1.), active_sides=(0,), devices=[0],
                          deterministic=True, spectral=True,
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
    finally:
        pair.close()
