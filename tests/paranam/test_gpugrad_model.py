"""cpugrad backend integration: loader, routing, capability gating, cloud.

A fake DSO stands in for paranam_cpugrad: linear A2 (output = input
segment * first weight), placeholder MRSTFT gradient, recorded calls.
No GPU and no native library are needed.
"""
import ctypes
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from paranam import gpugrad_model as gm


class FakeFn:
    def __init__(self, fn):
        self.fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.fn(*args)


class FakeLib:
    """Minimal cpugrad DSO with the exact native/cpugrad/engine.h ABI.

    Options: omit=set(names), fail_create=True, cpu_residual=False (the
    mrstft_* states refuse residual), has_gpu=False (CPU-only build)."""

    def __init__(self, omit=(), fail_create=False, cpu_residual=True,
                 has_gpu=True):
        self.omit = set(omit)
        self.fail_create = fail_create
        self.cpu_residual = cpu_residual
        self.has_gpu = has_gpu
        self.calls = []
        self.engines = {}
        self.cpu = {}
        self.mrstft = {}
        self._next = 1
        symbols = {
            "pnam_cpugrad_version": lambda: b"paranam-cpugrad 1 (fake)",
            "pnam_last_error": lambda: b"fake native error",
            "pnam_capabilities": lambda: 1 | (2 | 4 if self.has_gpu else 0) | 8 | 16,
            "pnam_cpugrad_has_gpu": lambda: int(self.has_gpu),
            "pnam_gpu_create": lambda batch, frames, half, device:
                self._gpu_create(batch, frames, half, device, 0, -300.0, 0),
            "pnam_gpu_create_ex": self._gpu_create_ex,
            "pnam_gpu_destroy": lambda h: self.engines.pop(h, None),
            "pnam_gpu_device_name": lambda h: b"Fake GPU",
            "pnam_gpu_add_side": self._gpu_add_side,
            "pnam_gpu_side_count": lambda h, side:
                gm.weight_count(self.engines[h]["sides"][side]["channels"]),
            "pnam_gpu_side_channels": lambda h, side:
                self.engines[h]["sides"][side]["channels"],
            "pnam_gpu_set_weights": lambda h, side, w: 0,
            "pnam_gpu_forward": lambda h, side, w, x, t, y, e:
                self._gpu_forward(h, side, w, x, t, y, e, per_window=False),
            "pnam_gpu_forward_per_window": lambda h, side, w, x, t, y, e:
                self._gpu_forward(h, side, w, x, t, y, e, per_window=True),
            "pnam_gpu_backward": lambda h, side, error, grad:
                self._gpu_backward(h, side, error, grad, per_window=False),
            "pnam_gpu_backward_per_window": lambda h, side, error, grad:
                self._gpu_backward(h, side, error, grad, per_window=True),
            "pnam_gpu_step": self._gpu_step,
            "a2_create": lambda c, f, s: self._cpu_create(c, f, s, 0),
            "a2_create_activation": lambda c, f, s, a: self._cpu_create(c, f, s, a),
            "a2_destroy": lambda h: self.cpu.pop(h, None),
            "a2_count": lambda h: gm.weight_count(self.cpu[h]["channels"]),
            "a2_forward": self._cpu_forward,
            "a2_backward": self._cpu_backward,
            "a2_mse": self._cpu_mse,
            "mrstft_create": lambda n, fast: self._mrstft_create(n, fast, -300.0),
            "mrstft_create_floor": lambda n, fast, floor: self._mrstft_create(n, fast, floor),
            "mrstft_destroy": lambda h: self.mrstft.pop(h, None),
            "mrstft_count": lambda h, r: (10, 20, 30)[r],
            "mrstft_forward": self._mrstft_forward,
            "mrstft_backward": self._mrstft_backward,
            "mrstft_enable_residual": self._mrstft_residual,
            "adam_update": self._adam,
        }
        self.symbols = {name: FakeFn(fn) for name, fn in symbols.items()
                        if name not in self.omit}

    def __getattr__(self, name):
        symbols = self.__dict__.get("symbols", {})
        if name in symbols:
            return symbols[name]
        raise AttributeError(name)

    def _handle(self, table, state):
        handle = self._next
        self._next += 1
        table[handle] = state
        return handle

    # GPU engine (engine.h): pred = input segment * first weight.
    def _gpu_create_ex(self, options_ptr):
        o = ctypes.cast(options_ptr, ctypes.POINTER(gm._GpuOptions)).contents
        return self._gpu_create(o.batch, o.frames, o.half, o.device_index,
                                o.deterministic, o.mrstft_floor_dbfs,
                                o.mrstft_residual)

    def _gpu_create(self, batch, frames, half, device, deterministic,
                    floor_dbfs, residual):
        self.calls.append(("gpu_create", batch, frames, half, device,
                           deterministic, floor_dbfs, residual))
        if self.fail_create or not self.has_gpu:
            return None
        return self._handle(self.engines, dict(
            batch=batch, frames=frames, half=half, device=device,
            deterministic=deterministic, floor_dbfs=floor_dbfs,
            residual=residual, sides=[], last=None))

    def _gpu_add_side(self, handle, channels, scale, activation, ir_taps):
        self.calls.append(("gpu_add_side", channels, scale, activation, ir_taps))
        self.engines[handle]["sides"].append(dict(
            channels=channels, scale=scale, activation=activation,
            ir_taps=ir_taps))
        return len(self.engines[handle]["sides"]) - 1

    def _segment(self, state, inputs):
        return inputs[:, gm.RECEPTIVE_FIELD:gm.RECEPTIVE_FIELD + state["frames"]]

    def _gpu_forward(self, handle, side, weights, inputs, targets_ptr,
                     output, errors_ptr, per_window):
        state = self.engines[handle]
        weights = np.array(weights)
        first = weights[:, :1] if per_window else weights[:1]
        state["last"] = (weights, np.array(inputs), per_window)
        output[:] = self._segment(state, inputs) * first
        if targets_ptr:
            targets = (ctypes.c_float * (state["batch"] * state["frames"])
                       ).from_address(targets_ptr)
            targets = np.ctypeslib.as_array(targets).reshape(
                state["batch"], state["frames"])
            errors = (ctypes.c_double * (state["batch"] * 2)).from_address(errors_ptr)
            errors = np.ctypeslib.as_array(errors).reshape(state["batch"], 2)
            errors[:, 0] = np.mean((output - targets) ** 2, axis=1)
            errors[:, 1] = np.mean(targets ** 2, axis=1)
        return 0

    def _gpu_backward(self, handle, side, error, gradient, per_window):
        state = self.engines[handle]
        _, inputs, last_per_window = state["last"]
        assert per_window == last_per_window, "backward must match forward kind"
        per = np.zeros((state["batch"], gradient.shape[-1]), np.float32)
        per[:, 0] = np.sum(error * self._segment(state, inputs), axis=1)
        gradient[:] = per if per_window else per.sum(axis=0)
        return 0

    def _gpu_step(self, handle, side, weights, inputs, targets,
                  coefficients, gradient, stats_ptr):
        state = self.engines[handle]
        assert np.all(coefficients[:, 3] == 0), "spectral column must stay zero"
        # Native coefficients must be homogeneous outside column 5.
        assert np.all(coefficients[:, [0, 1, 2, 3, 4, 6]] ==
                      coefficients[0, [0, 1, 2, 3, 4, 6]])
        segment = self._segment(state, inputs)
        pred = segment * weights[0]
        error = coefficients[:, 6:7] * coefficients[:, 0:1] * (pred - targets)
        gradient[:] = 0
        gradient[0] = np.sum(error * segment)
        self.calls.append(("gpu_step", np.array(coefficients)))
        return 0

    # CPU A2 / MRSTFT
    def _cpu_create(self, channels, frames, scale, activation):
        self.calls.append(("a2_create", channels, frames, scale, activation))
        return self._handle(self.cpu, dict(channels=channels, frames=frames,
                                           scale=scale, activation=activation, last=None))

    def _cpu_forward(self, handle, w, x, y):
        state = self.cpu[handle]
        state["last"] = np.array(x)
        y[:] = x[gm.RECEPTIVE_FIELD:] * w[0]
        return 0

    def _cpu_backward(self, handle, error, gradient):
        state = self.cpu[handle]
        gradient[:] = 0
        gradient[0] = np.sum(error * state["last"][gm.RECEPTIVE_FIELD:])
        return 0

    def _cpu_mse(self, handle, w, x, target, factor, gradient):
        state = self.cpu[handle]
        segment = x[gm.RECEPTIVE_FIELD:]
        gradient[:] = 0
        gradient[0] = np.sum(factor * (segment * w[0] - target) * segment)
        return 0

    def _mrstft_create(self, samples, fast, floor_dbfs):
        self.calls.append(("mrstft_create", samples, fast, floor_dbfs))
        return self._handle(self.mrstft, dict(samples=samples, fast=fast,
                                              floor=floor_dbfs, residual=False, last=None))

    def _mrstft_residual(self, handle):
        if not self.cpu_residual:
            return 1
        self.mrstft[handle]["residual"] = True
        return 0

    def _mrstft_forward(self, handle, pred, target, sums):
        self.mrstft[handle]["last"] = (np.array(pred), np.array(target))
        sums[:] = [np.sum((pred - target) ** 2), np.sum(target ** 2)] * 3
        return 0

    def _mrstft_backward(self, handle, norms, sizes, grad):
        pred, target = self.mrstft[handle]["last"]
        grad[:] += (pred - target) * 0.01
        return 0

    def _adam(self, w, g, m, v, size, factor, wide, mode, decay, keep, lr, bias2):
        self.calls.append(("adam_update", size, mode))
        weights = (ctypes.c_float * size).from_address(w)
        grads = (ctypes.c_float * size).from_address(g)
        for i in range(size):
            weights[i] -= 0.001 * grads[i]


@pytest.fixture
def fake_lib(tmp_path, monkeypatch):
    lib = FakeLib()
    path = tmp_path / "libparanam_cpugrad.so"
    path.write_bytes(b"fake")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll", lambda p: lib)
    gm.reset_library_cache()
    yield lib
    gm.reset_library_cache()


def make_pair(fake_lib, frames=2048, batch=4, **kwargs):
    kwargs.setdefault("spectral", True)
    return gm.GpugradPair(frames, batch, (0.01, 0.02), **kwargs)


def batch_data(frames=2048, batch=4, seed=1):
    rng = np.random.default_rng(seed)
    samples = [rng.normal(0, 0.1, frames + gm.RECEPTIVE_FIELD).astype(np.float32)
               for _ in range(batch)]
    targets = rng.normal(0, 0.1, (batch, frames)).astype(np.float32)
    weights = [np.full(gm.weight_count(3), 0.5, np.float32),
               np.full(gm.weight_count(8), 0.25, np.float32)]
    return weights, samples, targets


# ---------------------------------------------------------------- loader

def test_library_filenames_and_env_override(tmp_path, monkeypatch):
    assert gm.library_filename("win32") == "paranam_cpugrad.dll"
    assert gm.library_filename("darwin") == "libparanam_cpugrad.dylib"
    assert gm.library_filename("linux") == "libparanam_cpugrad.so"
    monkeypatch.delenv("PARANAM_CPUGRAD_LIBRARY", raising=False)
    assert gm.library_path().name == gm.library_filename()
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(tmp_path / "x.so"))
    assert gm.library_path() == tmp_path / "x.so"
    assert not gm.available()


def test_missing_library_and_symbols_are_named(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(tmp_path / "absent.so"))
    gm.reset_library_cache()
    with pytest.raises(gm.CpugradUnavailable, match="not installed"):
        gm._library()
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll",
                        lambda p: FakeLib(omit={"pnam_gpu_forward", "pnam_gpu_create_ex"}))
    gm.reset_library_cache()
    assert not gm.gpu_available()
    with pytest.raises(gm.CpugradUnavailable, match="pnam_gpu_create_ex"):
        make_pair(None)
    gm.reset_library_cache()


def test_version_and_last_error(fake_lib):
    assert gm.version() == "paranam-cpugrad 1 (fake)"
    assert gm.has_gpu() is True
    assert gm._library().last_error() == "fake native error"


# ------------------------------------------------------------------- pair

def test_pair_surface_forward_backward_errors(fake_lib):
    pair = make_pair(fake_lib)
    try:
        assert pair.device == "Fake GPU" and pair.driver == ""  # no driver query in engine.h
        assert pair.devices is None and pair.batch == 4 and pair.channels == (3, 8)
        assert pair.activation == "LeakyReLU" and pair.active_sides == (0, 1)
        assert pair.capabilities["resident"] is False
        assert pair.capabilities["autotune"] is False
        assert pair.capabilities["joined"] is True
        assert pair.single_submit is False and pair.split_submit is False
        weights, samples, targets = batch_data()
        outputs = pair.forward(weights, samples)
        assert outputs[0].shape == outputs[1].shape == (4, 2048)
        per_window = pair.backward([np.ones((4, 2048), np.float32)] * 2)
        assert per_window[0].shape == (4, gm.weight_count(3))
        summed = pair.backward([np.ones((4, 2048), np.float32)] * 2, summed=True)
        np.testing.assert_allclose(summed[1], per_window[1].sum(axis=0), rtol=1e-5)
        # errors() with per-window weights
        stacked = [np.stack([weights[0]] * 4), np.stack([weights[1]] * 4)]
        errors = pair.errors(stacked, samples, list(targets))
        expected = np.sum((outputs[0] - targets) ** 2, axis=1)
        np.testing.assert_allclose(errors[:, 0], expected, rtol=1e-4)
        report = pair.precision_report()
        assert [r["width"] for r in report] == ["Lite", "Full"]
        assert report[0]["storage16"] is False and report[0]["backend"] == "cpugrad"
        assert pair.spectral[0].gradient(outputs[0], targets).shape == (4, 2048)
        assert pair.start_spectral(0, outputs[0], targets).result().shape == (4, 2048)
    finally:
        pair.close()


def test_pair_step_and_mse_step(fake_lib):
    pair = make_pair(fake_lib)
    try:
        weights, samples, targets = batch_data()
        grads = pair.step(weights, samples,
                          lambda side, pred: (pred - targets) * 0.001, summed=True)
        assert grads[0].shape == (gm.weight_count(3),)
        assert np.isfinite(grads[1]).all()
        mse = pair.mse_step(weights, samples, targets, 2.0)
        assert any(call[0] == "gpu_step" for call in fake_lib.calls)
        # Native fused MSE equals the generic forward/backward objective.
        outputs = pair.forward(weights, samples)
        factor = 2 * 2.0 / (4 * 2048)
        generic = pair.backward([(outputs[0] - targets) * factor,
                                 (outputs[1] - targets) * factor], summed=True)
        np.testing.assert_allclose(mse[0], generic[0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(mse[1], generic[1], rtol=1e-4, atol=1e-6)
        # Short final batch: homogeneous native coefficients cannot
        # zero-weight padded windows, so the generic path runs.
        short = pair.mse_step(weights, samples[:3], targets[:3], 1.0)
        assert np.isfinite(short[0]).all()
    finally:
        pair.close()


def test_mse_step_without_native_step_symbol(tmp_path, monkeypatch):
    lib = FakeLib(omit={"pnam_gpu_step"})
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll", lambda p: lib)
    gm.reset_library_cache()
    pair = make_pair(lib)
    try:
        weights, samples, targets = batch_data()
        mse = pair.mse_step(weights, samples, targets, 1.0)
        assert np.isfinite(mse[0]).all() and np.isfinite(mse[1]).all()
    finally:
        pair.close()
        gm.reset_library_cache()


def test_pair_single_side_ir_fasttanh_half_deterministic(fake_lib):
    pair = gm.GpugradPair(1024, 2, (0.01, 0.02), active_sides=(1,),
                          activation="Fasttanh", ir_taps=16, half=True,
                          deterministic=True, spectral=False)
    try:
        creates = [c for c in fake_lib.calls if c[0] == "gpu_create"]
        # pnam_gpu_create_ex(batch, frames, half, device, deterministic, ...)
        assert creates[0][1] == 2 and creates[0][2] == 1024 + 15  # frames incl. IR tail
        assert creates[0][3] == 1 and creates[0][5] == 1  # half, deterministic
        sides = [c for c in fake_lib.calls if c[0] == "gpu_add_side"]
        assert sides[0][1] == 8 and sides[0][3] == 1  # Full, Fasttanh
        weights = [None, np.full(gm.weight_count(8) + 15, 0.1, np.float32)]
        samples = [np.random.default_rng(2).normal(
            0, 0.1, 1024 + 15 + gm.RECEPTIVE_FIELD).astype(np.float32)] * 2
        outputs = pair.forward(weights, samples)
        assert outputs[0] is None and outputs[1].shape == (2, 1024)
        grads = pair.step(weights, samples,
                          lambda side, pred: pred * 0.001, summed=True)
        assert grads[0] is None
        assert grads[1].shape == (gm.weight_count(8) + 15,)
        mse = pair.mse_step(weights, samples, np.zeros((2, 1024), np.float32), 1.0)
        assert mse[1].shape == grads[1].shape
        stacked = [None, np.stack([weights[1]] * 2)]
        errors = pair.errors(stacked, samples, [np.zeros(1024, np.float32)] * 2)
        np.testing.assert_allclose(errors[:, 0], errors[:, 1])  # inactive copies active
        # Deterministic forces half memory off in the engine.
        assert pair.precision_report()[0]["storage16"] is False
    finally:
        pair.close()


def test_pair_multi_device_split(fake_lib):
    pair = make_pair(fake_lib, batch=5, devices=[0, 1])
    try:
        assert pair.devices == [0, 1] and pair.sizes == [3, 2]
        assert pair.device == "2 x Fake GPU"
        weights, samples, targets = batch_data(batch=5)
        outputs = pair.forward(weights, samples)
        assert outputs[0].shape == (5, 2048)
        grads = pair.step(weights, samples,
                          lambda side, pred: (pred - targets) * 0.001, summed=True)
        assert np.isfinite(grads[0]).all()
        mse = pair.mse_step(weights, samples, targets, 1.0)
        assert np.isfinite(mse[1]).all()
        # Spectral norms span the whole batch on one spectral engine.
        assert pair.spectral[0].batch == 5
    finally:
        pair.close()


def test_residual_checkbox_is_authoritative(tmp_path, monkeypatch):
    """Residual off = direct mrstft_* states; on = residual states or refusal.

    The fake library exposes neither GPU spectral formulation, so the
    requested CPU loss must retain the user's FFT selection."""
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    for residual, cpu_residual, ok in ((False, True, True), (True, True, True),
                                       (True, False, False)):
        lib = FakeLib(cpu_residual=cpu_residual)
        monkeypatch.setattr(gm, "_cdll", lambda p, lib=lib: lib)
        gm.reset_library_cache()
        if ok:
            pair = make_pair(lib, residual=residual)
            assert pair.spectral[0].residual_enabled is residual
            assert all(state.residual is residual
                       for state in pair.spectral[0].states)
            creates = [c for c in lib.calls if c[0] == "gpu_create"]
            assert creates[0][7] == int(residual)  # options.mrstft_residual
            pair.close()
        else:
            with pytest.raises(gm.CpugradUnavailable, match="residual"):
                make_pair(lib, residual=residual)
    gm.reset_library_cache()


def test_cpu_only_library_refuses_gpu(tmp_path, monkeypatch):
    lib = FakeLib(has_gpu=False)
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll", lambda p: lib)
    gm.reset_library_cache()
    assert gm.has_gpu() is False and not gm.gpu_available()
    assert gm.cpu_available()
    with pytest.raises(gm.CpugradUnavailable, match="CPU-only"):
        make_pair(lib)
    gm.reset_library_cache()


def test_spectral_floor(tmp_path, monkeypatch):
    lib = FakeLib()
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll", lambda p: lib)
    gm.reset_library_cache()
    pair = make_pair(lib, floor_dbfs=-80.0, residual=True)
    try:
        creates = [c for c in lib.calls if c[0] == "mrstft_create"]
        assert creates and creates[0][3] == -80.0
        weights, samples, targets = batch_data()
        outputs = pair.forward(weights, samples)
        grad = pair.spectral[0].gradient(outputs[0], targets)
        assert grad.shape == (4, 2048) and np.isfinite(grad).all()
    finally:
        pair.close()
        gm.reset_library_cache()


# ------------------------------------------------------------- CPU surface

def test_cpu_kernel_spectral_adam(fake_lib):
    kernel = gm.CpugradKernel(3, 512, 0.01, "Fasttanh")
    assert kernel.count == gm.weight_count(3)
    w = np.full(kernel.count, 0.5, np.float32)
    x = np.random.default_rng(3).normal(0, 0.1, 512 + gm.RECEPTIVE_FIELD).astype(np.float32)
    y = kernel.forward(w, x)
    assert y.shape == (512,)
    assert kernel.backward(np.ones(512, np.float32)).shape == (kernel.count,)
    assert kernel.mse(w, x, np.zeros(512, np.float32)).shape == (kernel.count,)
    kernel.close()
    state = gm.CpugradSpectralState(2048, True, -80.0, residual=True)
    assert state.residual is True
    sums = state.forward(np.zeros(2048, np.float32), np.ones(2048, np.float32))
    assert sums.shape == (6,)
    grad = np.zeros(2048, np.float32)
    state.backward(np.ones(6), np.ones(6), grad)
    state.close()
    assert gm.adam_update() is not None
    assert gm.cpu_available() and gm.cpu_mrstft_available() and gm.gpu_available()


def test_audio_cpu_routing_prefers_cpugrad(fake_lib, monkeypatch):
    from paranam import fast_cpu_training as native
    audio = native.Audio.__new__(native.Audio)
    audio.model = SimpleNamespace(scales=(0.01, 0.02), channels=(3, 8),
                                  activation="LeakyReLU", ir_taps=0)
    audio.frames = 2048
    audio.spectral = []
    audio.spectral_cache = None
    audio.mrstft_backend = "native-audiofft"
    audio.mrstft_floor_dbfs = -300.0
    assert isinstance(audio.kernel(3, 2048, 0.01), gm.CpugradKernel)
    monkeypatch.delenv("PARANAM_FAST_CPU_MRSTFT_RESIDUAL", raising=False)
    states = audio.spectral_states(2)
    assert all(isinstance(s, gm.CpugradSpectralState) for s in states)
    assert not any(s.residual for s in states)  # never on by default
    monkeypatch.setattr(native, "_adam", None)
    assert native.native_adam() is not None
    assert any(c[0] == "adam_update" for c in fake_lib.calls) is False  # not called yet
    params = [np.ones(4, np.float32)]
    native.optimize(params, [np.ones(4, np.float32)],
                    [(np.zeros(4, np.float32), np.zeros(4, np.float32))],
                    1, [0.001], {"class": "Adam", "weight_decay": 0.0}, None)
    assert any(c[0] == "adam_update" for c in fake_lib.calls)


# ---------------------------------------------------------------- routing

def fake_audio():
    return SimpleNamespace(
        gpu=None, gpu_spectral=None, active_sides=(0, 1), deterministic=False,
        mrstft_floor_dbfs=-300.0,
        model=SimpleNamespace(scales=(0.01, 0.02), channels=(3, 8),
                              activation="LeakyReLU", ir_taps=0))


def test_attach_gpugrad_required_and_auto(fake_lib, monkeypatch, capsys):
    from paranam import fast_cpu_training as native
    audio = fake_audio()
    assert native.attach_gpugrad(audio, 2048, 4, 0.0005, True, required=True, half=True)
    assert isinstance(audio.gpu, gm.GpugradPair)
    assert audio.gpu_spectral is audio.gpu.spectral
    assert "cpugrad" in capsys.readouterr().out
    audio.gpu.close()
    # Residual follows the checkbox env exactly.
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "1")
    audio = fake_audio()
    assert native.attach_gpugrad(audio, 2048, 4, 0.0005, True, required=True)
    assert audio.gpu.spectral[0].residual_enabled is True
    audio.gpu.close()
    # At MRSTFT weight 0 no spectral state is attached, but both MRSTFT
    # contracts are still logged: residual off (even with the checkbox
    # env set, there is no MRSTFT term to apply it to) and spectral
    # convergence on by default, off only when explicitly disabled.
    capsys.readouterr()
    audio = fake_audio()
    assert native.attach_gpugrad(audio, 2048, 4, 0.0, True, required=True)
    assert audio.gpu_spectral is None
    out = capsys.readouterr().out
    assert "MRSTFT residual FFT: off" in out
    assert "MRSTFT spectral convergence: on" in out
    audio.gpu.close()
    audio = fake_audio()
    audio.mrstft_spectral_convergence = False
    assert native.attach_gpugrad(audio, 2048, 4, 0.0, True, required=True)
    out = capsys.readouterr().out
    assert "MRSTFT residual FFT: off" in out
    assert "MRSTFT spectral convergence: off (log-magnitude only)" in out
    audio.gpu.close()


def test_attach_gpugrad_unavailable_semantics(tmp_path, monkeypatch, capsys):
    from paranam import fast_cpu_training as native
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(tmp_path / "absent.so"))
    gm.reset_library_cache()
    audio = fake_audio()
    assert not native.attach_gpugrad(audio, 2048, 4, 0.0005, True)  # auto falls back
    assert audio.gpu is None
    with pytest.raises(native.VulkanUnavailable):
        native.attach_gpugrad(audio, 2048, 4, 0.0005, True, required=True)
    gm.reset_library_cache()


def test_attach_training_gpu_routing(fake_lib, monkeypatch):
    from paranam import fast_cpu_training as native
    legacy = []
    monkeypatch.setattr(native, "attach_vulkan",
                        lambda *a, **k: legacy.append(k) or True, raising=False)
    audio = fake_audio()
    assert native.attach_training_gpu(audio, 2048, 4, 0.0005, True, required=True)
    assert isinstance(audio.gpu, gm.GpugradPair) and not legacy
    audio.gpu.close()
    # Legacy mac driver devices migrate to cpugrad GPU (system driver),
    # never to the legacy Vulkan engine.
    audio = fake_audio()
    assert native.attach_training_gpu(audio, 2048, 4, 0.0005, True,
                                      required=True, requested_driver="moltenvk")
    assert isinstance(audio.gpu, gm.GpugradPair) and not legacy
    audio.gpu.close()


def test_attach_training_gpu_no_legacy_fallback(tmp_path, monkeypatch):
    from paranam import fast_cpu_training as native
    legacy = []
    monkeypatch.setattr(native, "attach_vulkan",
                        lambda *a, **k: legacy.append(k) or True, raising=False)
    # DSO absent: explicit GPU hard-fails; non-explicit falls back to CPU
    # (returns False), never to the legacy Vulkan engine.
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(tmp_path / "absent.so"))
    gm.reset_library_cache()
    with pytest.raises(native.VulkanUnavailable):
        native.attach_training_gpu(fake_audio(), 2048, 4, 0.0005, True, required=True)
    assert not native.attach_training_gpu(fake_audio(), 2048, 4, 0.0005, True)
    assert not legacy
    # DSO present but GPU creation fails: same semantics.
    path = tmp_path / "lib.so"
    path.write_bytes(b"x")
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(path))
    monkeypatch.setattr(gm, "_cdll", lambda p: FakeLib(fail_create=True))
    gm.reset_library_cache()
    with pytest.raises(native.VulkanUnavailable):
        native.attach_training_gpu(fake_audio(), 2048, 4, 0.0005, True, required=True)
    assert not native.attach_training_gpu(fake_audio(), 2048, 4, 0.0005, True)
    assert not legacy
    gm.reset_library_cache()


def test_capability_gating(fake_lib):
    from paranam import fast_cpu_training as native
    pair = make_pair(fake_lib)
    try:
        assert native.gpu_capability(pair, "joined") is True
        assert native.gpu_capability(pair, "resident") is False
        assert native.gpu_capability(pair, "autotune") is False
        assert native.gpu_capability(pair, "prefetch") is False
        assert native.gpu_capability(SimpleNamespace(), "joined") is True  # legacy
        audio = native.Audio(fake_audio().model, 2048)
        audio.gpu = pair
        weights, samples, targets = batch_data()
        with ThreadPoolExecutor(2) as pool:
            assert native.Audio._joined_vulkan(audio, samples, targets, pool) is None
            assert native.Audio.partial_vulkan_step(
                audio, weights, samples, targets, np.zeros((4, 8), np.float32)) is None
    finally:
        pair.close()


def test_parametric_gradients_all_waveform_losses(fake_lib):
    """Every waveform-loss advanced setting goes through the Python loss."""
    from paranam import fast_cpu_training as native
    pair = make_pair(fake_lib)
    try:
        audio = fake_audio()
        audio.gpu = pair
        audio.gpu_spectral = pair.spectral
        audio.frames = 2048
        weights, samples, targets = batch_data()
        cases = [
            {"waveform_loss": "mse"},
            {"waveform_loss": "segment_esr", "segment_esr_min_rms_dbfs": -60.0},
            {"waveform_loss": "dual_file_esr", "dual_pre_emphasis": 0.85,
             "dual_raw_weight": 1.0, "dual_floor_db": 30.0, "waveform_loss_scale": 0.5},
            {"waveform_loss": "dual_file_esr_level", "dual_pre_emphasis": 0.0,
             "dual_raw_weight": 1.0, "dual_floor_db": 80.0,
             "rms_level_weight": 0.1, "rms_level_min_rms_dbfs": -60.0},
        ]
        with ThreadPoolExecutor(2) as pool:
            for settings in cases:
                for synthetic in (False, True):
                    grads = native.parametric_gradients(
                        pool, audio, weights, samples, targets, settings,
                        (0.01, 0.01), synthetic, 1.0, 0.0005, 1.0)
                    assert np.isfinite(grads[0]).all() and np.isfinite(grads[1]).all()
            # Branch-loss reduction (mean = 0.5) scales the gradient.
            full = native.parametric_gradients(
                pool, audio, weights, samples, targets, cases[0], None,
                False, 1.0, 0.0, 1.0)
            half = native.parametric_gradients(
                pool, audio, weights, samples, targets, cases[0], None,
                False, 1.0, 0.0, 0.5)
            np.testing.assert_allclose(half[0], full[0] * 0.5, rtol=1e-5, atol=1e-8)
    finally:
        pair.close()


def test_parametric_mrstft_prefers_fused_gpu_step_over_joined_windows(monkeypatch):
    from paranam.fast_cpu_training import parametric_gradients

    weights, samples, targets = batch_data()
    calls = []

    def spectral_step(*args):
        calls.append("fused")
        return [np.zeros_like(w) for w in weights]

    def joined(*args):
        pytest.fail("A compatible fused MRSTFT batch should not use the joined host path")

    audio = SimpleNamespace(
        gpu=SimpleNamespace(batch=len(samples), spectral_step=spectral_step, backend="cpugrad",
                            benchmark_options={"activation_reuse": True}),
        gpu_spectral=True, active_sides=(0, 1), joined_vulkan_gradients=joined,
    )
    parametric_gradients(None, audio, weights, list(samples), targets,
                         {"waveform_loss": "mse"}, None, False, 1., .0005, 1.)
    assert calls == ["fused"]


# ------------------------------------------------------------ device model

def test_four_device_model_and_legacy_mapping(monkeypatch):
    from paranam.fast_cpu_options import (DEVICE_LABELS, TRAINING_DEVICES,
                                          canonical_device, migrate_preferences,
                                          uses_cloud_vulkan, uses_native_training)
    assert TRAINING_DEVICES == ("auto", "gpu", "cpu", "kaggle", "colab_auto")
    assert [DEVICE_LABELS[d] for d in TRAINING_DEVICES] == \
        ["Auto", "GPU", "CPU", "Kaggle", "Colab"]
    mapping = {"vulkan": "gpu", "kosmickrisp": "gpu", "moltenvk": "gpu",
               "gpu": "gpu", "cuda": "gpu", "mps": "gpu",
               "fast_cpu": "cpu", "cpu": "cpu",
               "kaggle": "kaggle", "colab": "colab_auto", "colab_auto": "colab_auto"}
    for legacy, canonical in mapping.items():
        assert canonical_device(legacy)[0] == canonical
    assert canonical_device("vulkan")[1]  # migration is never silent
    assert canonical_device("gpu")[1] is None
    prefs = {"device": "fast_cpu", "advanced_training": {"fast_cpu_vulkan": True},
             "cloud_training_engine": "pytorch"}
    notes = migrate_preferences(prefs)
    assert prefs["device"] == "gpu" and prefs["cloud_training_engine"] == "vulkan"
    assert len(notes) == 3
    # Automatic keys on the GPU backend being built in, not on the DSO
    # merely being present (a CPU-only build resolves to CPU).
    monkeypatch.setattr("paranam.fast_cpu_options._automatic_gpu_name", lambda: "Test GPU")
    prefs = {"device": "auto"}
    notes = migrate_preferences(prefs)
    assert prefs["device"] == "gpu" and "Automatic" in notes[0]
    monkeypatch.setattr("paranam.fast_cpu_options._automatic_gpu_name", lambda: None)
    prefs = {"device": "auto"}
    migrate_preferences(prefs)
    assert prefs["device"] == "cpu"
    assert uses_cloud_vulkan({"device": "colab", "cloud_training_engine": "pytorch"})
    assert uses_native_training({"device": "vulkan"})
    with pytest.raises(ValueError):
        canonical_device("tpu")


def test_effective_engine_device_mapping(fake_lib, monkeypatch):
    from paranam import fast_cpu_options
    from paranam.fast_cpu_training import effective_engine
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    monkeypatch.delenv("PARANAM_FAST_CPU_ENGINE", raising=False)
    assert effective_engine({}, "gpu") == "vulkan"
    assert effective_engine({}, "cpu") == "cpu"
    assert effective_engine({}, "kaggle") == "vulkan"
    assert effective_engine({}, "colab") == "vulkan"
    assert effective_engine({}, "vulkan") == "vulkan"
    assert effective_engine({}, "fast_cpu") == "cpu"
    assert effective_engine({"fast_cpu_vulkan": True}, "cpu") == "vulkan"
    assert effective_engine({}, "auto") == "vulkan"  # fake DSO present


def test_wizard_menu_includes_auto():
    source = (os.path.join(os.path.dirname(__file__), "..", "..",
                           "paranam", "wizard.py"))
    text = open(source, encoding="utf-8").read()
    menu = text[text.index("self.accelerator = QComboBox()"):]
    menu = menu[:menu.index("form.addRow(\"Epochs per model")]
    items = [line for line in menu.splitlines() if "accelerator.addItem" in line]
    assert items == ['        self.accelerator.addItem("Auto", "auto")',
                     '        self.accelerator.addItem("GPU", "gpu")',
                     '        self.accelerator.addItem("CPU", "cpu")',
                     '        self.accelerator.addItem("Kaggle", "kaggle")',
                     '        self.accelerator.addItem("Colab", "colab_auto")']


# ------------------------------------------------------------------- cloud

def test_cloud_library_bundle_includes_cpugrad(tmp_path):
    from paranam import cloud_vulkan
    folder = tmp_path / "build" / "cloud-vulkan"
    folder.mkdir(parents=True)
    # Only the cpugrad library ships to cloud workers now.
    assert cloud_vulkan.LIBRARIES == (cloud_vulkan.CPUGRAD_LIBRARY,)
    for name in cloud_vulkan.LIBRARIES:
        (folder / name).write_bytes(b"x")
    files = cloud_vulkan.library_files(tmp_path)
    assert [f.name for f in files] == list(cloud_vulkan.LIBRARIES)
    bundle = tmp_path / "source.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(f"paranam/{cloud_vulkan.CPUGRAD_LIBRARY}", b"x")
    assert cloud_vulkan.bundle_has_cpugrad(bundle)
    assert cloud_vulkan.bundle_has_libraries(bundle)
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("paranam/libparanam_vulkan_a2.so", b"x")
        archive.writestr("paranam/libparanam_fast_cpu.so", b"x")
    assert not cloud_vulkan.bundle_has_cpugrad(bundle)  # legacy bundle refused


def test_cloud_probe_uses_cpugrad(fake_lib, monkeypatch, capsys):
    from paranam import cloud_vulkan
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", "0,1")
    cloud_vulkan.probe_compute()
    assert "cpugrad GPU forward/backward probe passed" in capsys.readouterr().out
    creates = [c for c in fake_lib.calls if c[0] == "gpu_create"]
    assert [c[4] for c in creates] == [0, 1]  # device_index per probe


def test_cloud_runtime_environment_points_at_cpugrad(tmp_path, monkeypatch):
    from paranam import cloud_vulkan
    monkeypatch.delenv("PARANAM_CPUGRAD_LIBRARY", raising=False)
    driver_dir = tmp_path / "nvidia"
    driver_dir.mkdir()
    (driver_dir / "libEGL_nvidia.so.0").write_bytes(b"x")
    monkeypatch.setattr(cloud_vulkan, "NVIDIA_LIBRARIES", (driver_dir,))
    monkeypatch.setattr(cloud_vulkan.shutil, "which", lambda _: "/usr/bin/vulkaninfo")
    monkeypatch.setattr(cloud_vulkan.ctypes.util, "find_library",
                        lambda _: "libvulkan.so.1")
    monkeypatch.setattr(cloud_vulkan.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="deviceName = Fake GPU\ndeviceName = Fake GPU\n", stderr=""))
    job = tmp_path / "job"
    job.mkdir()
    (job / "spec.json").write_text(json.dumps(
        {"preferences": {"device": "kaggle", "batch_size": 16}}))
    env = cloud_vulkan.runtime_environment(job)
    assert "PARANAM_FAST_CPU_ENGINE" not in env  # cpugrad is the only cloud engine
    assert env["PARANAM_VULKAN_DEVICES"] == "0,1"  # homogeneous notebook GPUs
    # The bundled DSO beside the package is advertised when present.
    bundled = os.path.join(os.path.dirname(cloud_vulkan.__file__),
                           cloud_vulkan.CPUGRAD_LIBRARY)
    assert ("PARANAM_CPUGRAD_LIBRARY" in env) == os.path.isfile(bundled)
