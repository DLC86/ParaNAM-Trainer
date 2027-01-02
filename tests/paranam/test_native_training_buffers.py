"""Native optimizer arena, exact averaging and zero-copy buffer ownership."""
import gc
import weakref
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.native_training_buffers import NativeTrainingBuffers
from paranam.training_strategies import WeightAverage


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def test_native_buffer_averaging_parity(library):
    rng = np.random.default_rng(42)
    for mode in ("off", "ema", "swa"):
        params = [rng.normal(size=s).astype(np.float32) for s in ((8, 8, 6), (16, 3), (6,))]
        native = NativeTrainingBuffers(library, params, mode, 11)
        reference = WeightAverage(mode, 11)
        for i, (p, (m, v)) in enumerate(zip(params, native.moments)):
            assert p.shape == m.shape == v.shape
            assert np.all(m == 0) and np.all(v == 0)
            m.fill(i+1)
            v.fill(i+2)
        addresses = [(m.ctypes.data, v.ctypes.data) for m, v in native.moments]
        for epoch in range(1, 12):
            for p in params:
                p[:] = rng.normal(size=p.shape)
            reference.update(epoch, params)
            native.update(epoch, params)
            assert native.count == reference.count
            assert len(native.weights) == len(reference.weights)
            for a, b in zip(native.weights, reference.weights):
                np.testing.assert_array_equal(a, b)
            assert addresses == [(m.ctypes.data, v.ctypes.data) for m, v in native.moments]
            for i, (m, v) in enumerate(native.moments):
                assert np.all(m == i+1) and np.all(v == i+2)


def test_native_buffer_step_ema_and_lifetime(library):
    p = np.arange(6, dtype=np.float32).reshape(2, 3)
    native = NativeTrainingBuffers(library, [p], "ema", 10, True)
    assert not native.weights
    native.initialize_step([p])
    np.testing.assert_array_equal(native.weights[0], p)
    shadow = native.weights[0]
    shadow[:] += 2
    native.counter[0] = 4  # same address written by pnam_host_training_policy
    native.initialize_step([p])
    native.update(1, [p])
    assert native.count == 4
    np.testing.assert_array_equal(shadow, p+2)
    with pytest.raises(ValueError):
        native.update(2, [p.copy()])
    owner = weakref.ref(native._owner)
    view = native.moments[0][0][:, 1:]
    del native
    gc.collect()
    assert owner() is not None
    view[:] = 7
    assert np.all(view == 7)
    del shadow, view
    gc.collect()
    assert owner() is None


def test_native_buffer_resume(library, tmp_path):
    from paranam.native_checkpoint_io import (
        NativeCheckpoint, write_training_checkpoint, read_training_clocks, restore_training_tensors)
    params = [np.arange(12, dtype=np.float32).reshape(3, 4), np.arange(4, dtype=np.float32)]
    original = NativeTrainingBuffers(library, params, "ema", 10)
    original.update(1, params)
    for p, (m, v) in zip(params, original.moments):
        p[:] *= 2
        m[:] = 2
        v[:] = 3
    original.update(2, params)
    path = tmp_path / "resume.ckpt"
    write_training_checkpoint(path, {}, params, original.moments, epoch=2, step=5,
                              schedule_step=5, best=.1, lite_best=.2,
                              average_count=original.count, averages=original.weights, library=library)
    live = [np.zeros_like(p) for p in params]
    resumed = NativeTrainingBuffers(library, live, "ema", 10)
    with NativeCheckpoint(path, library=library) as saved:
        clocks = read_training_clocks(saved)
        resumed.restore_count(clocks.average_count, clocks.epoch)
        restore_training_tensors(saved, live, resumed.moments, resumed.weights)
    assert resumed.count == original.count == 2
    for p, q in zip(params, live):
        np.testing.assert_array_equal(p, q)
    for (m, v), (sm, sv) in zip(original.moments, resumed.moments):
        np.testing.assert_array_equal(m, sm)
        np.testing.assert_array_equal(v, sv)
    for p, q in zip(params, live):
        p[:] += 5
        q[:] += 5
    original.update(3, params)
    resumed.update(3, live)
    for a, b in zip(original.weights, resumed.weights):
        np.testing.assert_array_equal(a, b)


def test_native_optimizer_policy_views(library):
    params = [np.zeros(8, np.float32), np.zeros(6, np.float32)]
    groups = [[params[0]], [params[1]]]
    spans = [[(0, 1), (3, 5), (5, 6)], [(1, 2), (5, 6)]]
    def ranges(policy):
        return [(i, s.indices(params[i].size)[:2]) for i, s in policy.optimizer_views]
    expected = [(0, (1, 3)), (0, (6, 8)), (1, (0, 1)), (1, (2, 5))]
    for sides in ((0, 1), (0,), (1,)):
        native = NativeTrainingBuffers(library, params, "off", 10)
        policy = native.configure_policy(groups, sides, False, 2, spans, True)
        assert ranges(policy) == [row for row in expected if row[0] in sides]
        np.testing.assert_array_equal(policy.inactive_steps, [-1, -1])
        np.testing.assert_array_equal(policy.typical, [0., 0.])
        np.testing.assert_array_equal(policy.seen, [0, 0])
    # Whole multidimensional tensors and a shared FiLM group must not be sliced.
    w = np.zeros((2, 3), np.float32)
    native = NativeTrainingBuffers(library, [w, params[1]], "off", 10)
    policy = native.configure_policy([[w], [params[1]]], (0,), False, 0, (), False)
    assert policy.optimizer_views == [(0, slice(None))]
    assert policy.inactive_steps is None and not policy.enabled and policy.state() == {}
    native = NativeTrainingBuffers(library, [w], "off", 10)
    policy = native.configure_policy([[w]], (1,), True, 0, (), False)
    assert policy.optimizer_views is None


def test_native_optimizer_policy_checkpoint_snapshot(library, tmp_path):
    from paranam.native_checkpoint_io import (
        NativeCheckpoint, write_training_checkpoint, restore_inactive_clocks, restore_gradient_guard)
    params = [np.zeros(8, np.float32), np.zeros(6, np.float32)]
    groups = [[params[0]], [params[1]]]
    spans = [[(0, 1)], [(1, 2)]]
    native = NativeTrainingBuffers(library, params, "off", 10)
    policy = native.configure_policy(groups, (0, 1), False, 2, spans, True)
    policy.inactive_steps[:] = [-1, 3]
    policy.typical[:] = [.125, 1.5]
    policy.seen[:] = [4, 5]
    metadata = dict(policy.state(snapshot=True), inactive_adam_steps=policy.inactive_steps.copy())
    # Simulate the training of the next epoch while validating the previous one.
    policy.typical[:] = [2., 3.]
    policy.seen[:] += 8
    policy.inactive_steps[:] = [7, 8]
    path = tmp_path / "policy.ckpt"
    write_training_checkpoint(path, metadata, params, native.moments, epoch=1, step=5,
                              schedule_step=5, best=.1, lite_best=.2, library=library)
    resumed = NativeTrainingBuffers(library, params, "off", 10)
    restored = resumed.configure_policy(groups, (0, 1), False, 2, spans, True)
    address = restored.inactive_steps.ctypes.data
    with NativeCheckpoint(path, library=library) as saved:
        assert restore_inactive_clocks(saved, 5, 2, destination=restored.inactive_steps) is restored.inactive_steps
        restore_gradient_guard(saved, restored)
    assert restored.inactive_steps.ctypes.data == address
    np.testing.assert_array_equal(restored.inactive_steps, [-1, 3])
    np.testing.assert_array_equal(restored.typical, [.125, 1.5])
    np.testing.assert_array_equal(restored.seen, [4, 5])
    owner = weakref.ref(resumed._owner)
    retained = restored.seen
    del restored, resumed
    gc.collect()
    assert owner() is not None
    retained[0] = 9
    del retained
    gc.collect()
    assert owner() is None
