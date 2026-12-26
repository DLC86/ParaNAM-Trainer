"""ctypes layer for the cpugrad backend DSO (``paranam_cpugrad``).

One shared library carries both engines that replace the legacy Vulkan A2
library and the Fast CPU library.  The ABI is exactly ``native/cpugrad/
engine.h``; there are no alias names and no optional query symbols:

* ``const char *pnam_cpugrad_version(void)``,
  ``const char *pnam_last_error(void)`` (thread-local),
  ``uint32_t pnam_capabilities(void)`` and
  ``int pnam_cpugrad_has_gpu(void)`` (1 only in gpugrad/Vulkan builds).
* CPU symbols compatible with the Fast CPU library: ``a2_*``, ``mrstft_*``
  and ``adam_update`` (same signatures as ``paranam.fast_cpu_model``).
* GPU (gpugrad/Vulkan) engine, one handle per device/batch/frame count
  with one or two sides added before use::

      PnamGpuEngine *pnam_gpu_create(int batch, int frames, int half,
                                     int device_index);   // -1 = default
      PnamGpuEngine *pnam_gpu_create_ex(const PnamGpuOptions *options);
      void pnam_gpu_destroy(PnamGpuEngine *e);
      const char *pnam_gpu_device_name(PnamGpuEngine *e);
      int pnam_gpu_add_side(PnamGpuEngine *e, int channels, float head_scale,
                            int activation, int ir_taps);  // -> side index
      size_t pnam_gpu_side_count(PnamGpuEngine *e, int side);
      int pnam_gpu_side_channels(PnamGpuEngine *e, int side);
      int pnam_gpu_set_weights(PnamGpuEngine *e, int side, const float *w);
      int pnam_gpu_forward(e, side, weights /*(count,) shared*/,
                           inputs, targets /*nullable*/, outputs,
                           errors /*nullable (batch,2) MSE/power*/);
      int pnam_gpu_forward_per_window(e, side, weights /*(batch,count)*/,
                                      inputs, targets, outputs, errors);
      int pnam_gpu_backward(e, side, error, gradient /*(count,) summed*/);
      int pnam_gpu_backward_per_window(e, side, error,
                                       gradient /*(batch,count)*/);
      int pnam_gpu_step(e, side, weights, inputs, targets,
                        coefficients /*(batch,8), homogeneous*/,
                        gradient /*(count,)*/, stats /*nullable*/);
      int pnam_gpu_step_per_window(...);   // arbitrary per-window coeffs
      int pnam_gpu_step_begin/finish(...); // split step, multi-GPU norms

  ``PnamGpuOptions`` is ``{uint32 struct_size; int batch, frames, half,
  device_index, deterministic, check_nonfinite; float mrstft_floor_dbfs;
  int mrstft_residual; int mrstft_spectral_convergence;}``.  This module creates one engine per side per
  device share (side index 0), because the native backward refers to the
  most recent forward on the same handle: Lite and Full forwards would
  otherwise overwrite each other's backward state.

Return-code convention: 0 = success, negative = failure with
``pnam_last_error()`` describing it.  Create functions return NULL on
failure.  Backward requires the matching forward (shared vs per-window)
on the same engine; ``_Engine`` re-runs a per-window forward when the
training loop asks for per-window gradients after a shared forward.

Direct MR-STFT can run on the GPU with the native fused or split step.
Residual FFT requests use the CPU states, since the GPU split path computes
direct spectra. Older libraries and unsupported batches also use the host path.

Trainable IR is applied on the host (``paranam.trainable_ir``), as with
the legacy Vulkan pair: the engine frames include the IR tail and the
weight tail is stripped before upload.  The native ``ir_taps`` side
option is not used by this layer.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import sys
import time

import numpy as np

RECEPTIVE_FIELD = 6346
CHANNELS = (3, 8)  # Lite, Full (same order as the Fast CPU kernels)

# Kept for callers/tests that describe the request; the native ABI takes
# explicit half/deterministic fields, not a flags word.
FLAG_HALF = 1
FLAG_DETERMINISTIC = 2

ACTIVATIONS = {"LeakyReLU": 0, "Fasttanh": 1}

# pnam_capabilities() bits (engine.h).
CAP_CPU_GRAPH = 1
CAP_GPU = 2
CAP_PER_WINDOW_GPU = 4
CAP_CONDITIONER = 8
CAP_TRAINABLE_IR = 16
CAP_GPU_DIRECT_MRSTFT = 32


class CpugradUnavailable(RuntimeError):
    """The cpugrad library, a required symbol, or a GPU engine is unavailable."""


def library_filename(platform=None):
    platform = sys.platform if platform is None else platform
    return {"win32": "paranam_cpugrad.dll",
            "darwin": "libparanam_cpugrad.dylib"}.get(platform, "libparanam_cpugrad.so")


def library_path():
    override = os.environ.get("PARANAM_CPUGRAD_LIBRARY")
    return Path(override) if override else Path(__file__).with_name(library_filename())


def available():
    """The DSO file is present (symbols/GPU are probed on load/create)."""
    return library_path().is_file()


def _cdll(path):
    return ctypes.CDLL(str(Path(path).resolve()))


class _GpuOptions(ctypes.Structure):
    """PnamGpuOptions from engine.h, field for field."""
    _fields_ = [("struct_size", ctypes.c_uint32),
                ("batch", ctypes.c_int),
                ("frames", ctypes.c_int),
                ("half", ctypes.c_int),
                ("device_index", ctypes.c_int),
                ("deterministic", ctypes.c_int),
                ("check_nonfinite", ctypes.c_int),
                ("mrstft_floor_dbfs", ctypes.c_float),
                ("mrstft_residual", ctypes.c_int),
                ("mrstft_spectral_convergence", ctypes.c_int)]


# Every symbol this layer may call, by its exact engine.h name.
_SYMBOLS = (
    "pnam_cpugrad_version", "pnam_last_error", "pnam_capabilities",
    "pnam_cpugrad_has_gpu",
    "pnam_gpu_create", "pnam_gpu_create_ex", "pnam_gpu_destroy",
    "pnam_gpu_device_name", "pnam_gpu_add_side", "pnam_gpu_side_count",
    "pnam_gpu_side_channels", "pnam_gpu_set_weights", "pnam_gpu_forward",
    "pnam_gpu_forward_per_window", "pnam_gpu_backward",
    "pnam_gpu_backward_per_window", "pnam_gpu_step",
    "pnam_gpu_step_per_window", "pnam_gpu_step_begin", "pnam_gpu_step_finish",
    "pnam_gpu_tuning", "pnam_gpu_profile", "pnam_gpu_weight_grad_us",
    "pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times",
    "a2_create", "a2_create_activation", "a2_destroy", "a2_count",
    "a2_forward", "a2_backward", "a2_mse",
    "mrstft_create", "mrstft_create_floor", "mrstft_destroy",
    "mrstft_enable_residual", "mrstft_cache_create", "mrstft_cache_destroy",
    "mrstft_set_cache", "mrstft_cache_stats", "mrstft_forward",
    "mrstft_backward", "mrstft_count",
    "adam_update",
)

_GPU_REQUIRED = ("pnam_gpu_create_ex", "pnam_gpu_destroy", "pnam_gpu_add_side",
                 "pnam_gpu_side_count", "pnam_gpu_device_name",
                 "pnam_gpu_forward", "pnam_gpu_forward_per_window",
                 "pnam_gpu_backward", "pnam_gpu_backward_per_window")
_CPU_REQUIRED = ("a2_create", "a2_destroy", "a2_count", "a2_forward", "a2_backward")
_CPU_MRSTFT_REQUIRED = ("mrstft_create", "mrstft_destroy", "mrstft_count",
                        "mrstft_forward", "mrstft_backward")


class _Library:
    """A loaded DSO with probed symbols; missing ones are named, not hidden."""

    def __init__(self, raw, path):
        self.raw = raw
        self.path = Path(path)
        self.symbols = {}
        for name in _SYMBOLS:
            fn = getattr(raw, name, None)
            if fn is not None:
                self.symbols[name] = fn
        self._configure()

    def _configure(self):
        handle = ctypes.c_void_p
        f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        s = self.symbols

        def sig(name, argtypes, restype):
            if name in s:
                s[name].argtypes = argtypes
                s[name].restype = restype

        sig("pnam_cpugrad_version", [], ctypes.c_char_p)
        sig("pnam_last_error", [], ctypes.c_char_p)
        sig("pnam_capabilities", [], ctypes.c_uint32)
        sig("pnam_cpugrad_has_gpu", [], ctypes.c_int)
        sig("pnam_gpu_create", [ctypes.c_int] * 4, handle)
        sig("pnam_gpu_create_ex", [ctypes.POINTER(_GpuOptions)], handle)
        sig("pnam_gpu_destroy", [handle], None)
        sig("pnam_gpu_device_name", [handle], ctypes.c_char_p)
        sig("pnam_gpu_add_side",
            [handle, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int],
            ctypes.c_int)
        sig("pnam_gpu_side_count", [handle, ctypes.c_int], ctypes.c_size_t)
        sig("pnam_gpu_side_channels", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_set_weights", [handle, ctypes.c_int, f32], ctypes.c_int)
        sig("pnam_gpu_tuning", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_uint32], ctypes.c_int)
        sig("pnam_gpu_profile", [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_weight_grad_us", [handle, ctypes.c_int], ctypes.c_double)
        sig("pnam_gpu_kernel_time", [handle, ctypes.c_int, ctypes.c_size_t,
                                    ctypes.POINTER(ctypes.c_double),
                                    ctypes.POINTER(ctypes.c_size_t)], ctypes.c_char_p)
        sig("pnam_gpu_clear_kernel_times", [handle, ctypes.c_int], ctypes.c_int)
        for name in ("pnam_gpu_forward", "pnam_gpu_forward_per_window"):
            # targets/errors are nullable: pass None or an array, so the
            # pointer slots stay untyped (c_void_p accepts both via .ctypes).
            sig(name, [handle, ctypes.c_int, f32, f32,
                       ctypes.c_void_p, f32, ctypes.c_void_p], ctypes.c_int)
        for name in ("pnam_gpu_backward", "pnam_gpu_backward_per_window"):
            sig(name, [handle, ctypes.c_int, f32, f32], ctypes.c_int)
        sig("pnam_gpu_step",
            [handle, ctypes.c_int, f32, f32, f32, f32, f32, ctypes.c_void_p],
            ctypes.c_int)
        sig("pnam_gpu_step_per_window",
            [handle, ctypes.c_int, f32, f32, f32, f32,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        sig("pnam_gpu_step_begin",
            [handle, ctypes.c_int, f32, f32, f32, f32, ctypes.c_int, f32],
            ctypes.c_int)
        sig("pnam_gpu_step_finish",
            [handle, ctypes.c_int, f32, f32, ctypes.c_void_p], ctypes.c_int)
        # CPU-compatible surface (identical to fast_cpu_model).
        flat = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        sig("a2_create", [ctypes.c_int, ctypes.c_int, ctypes.c_float], handle)
        sig("a2_create_activation",
            [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int], handle)
        sig("a2_destroy", [handle], None)
        sig("a2_count", [handle], ctypes.c_size_t)
        sig("a2_forward", [handle, flat, flat, flat], ctypes.c_int)
        sig("a2_backward", [handle, flat, flat], ctypes.c_int)
        sig("a2_mse", [handle, flat, flat, flat, ctypes.c_float, flat],
            ctypes.c_int)
        sig("mrstft_create", [ctypes.c_int, ctypes.c_int], handle)
        sig("mrstft_create_floor",
            [ctypes.c_int, ctypes.c_int, ctypes.c_float], handle)
        sig("mrstft_destroy", [handle], None)
        sig("mrstft_enable_residual", [handle], ctypes.c_int)
        sig("mrstft_count", [handle, ctypes.c_int], ctypes.c_int)
        sig("mrstft_forward", [handle, flat, flat, doubles], ctypes.c_int)
        sig("mrstft_backward", [handle, doubles, doubles, flat], ctypes.c_int)
        sig("mrstft_cache_create", [ctypes.c_size_t], handle)
        sig("mrstft_cache_destroy", [handle], None)
        sig("mrstft_set_cache", [handle, handle], None)
        sig("mrstft_cache_stats", [handle, ctypes.POINTER(ctypes.c_size_t)], None)
        sig("adam_update",
            [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_double,
             ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
             ctypes.c_float, ctypes.c_float], None)

    def has(self, name):
        return name in self.symbols

    def require(self, names, what):
        missing = [name for name in names if name not in self.symbols]
        if missing:
            raise CpugradUnavailable(
                f"cpugrad library {self.path} lacks the {what} symbol(s): "
                + ", ".join(missing))
        return [self.symbols[name] for name in names]

    def last_error(self):
        fn = self.symbols.get("pnam_last_error")
        if fn is None:
            return ""
        try:
            value = fn()
        except Exception:
            return ""
        if not value:
            return ""
        return value.decode(errors="replace") if isinstance(value, bytes) else str(value)

    def fail(self, what):
        detail = self.last_error()
        raise CpugradUnavailable(f"{what} failed" + (f": {detail}" if detail else ""))

    def check(self, status, what):
        if status:
            self.fail(what)

    def version(self):
        fn = self.symbols.get("pnam_cpugrad_version")
        if fn is not None:
            value = fn()
            if value:
                return value.decode(errors="replace") if isinstance(value, bytes) else str(value)
        return "unknown"

    def capabilities(self):
        fn = self.symbols.get("pnam_capabilities")
        return int(fn()) if fn is not None else None

    def has_gpu(self):
        fn = self.symbols.get("pnam_cpugrad_has_gpu")
        if fn is not None:
            return bool(fn())
        caps = self.capabilities()
        return bool(caps & CAP_GPU) if caps is not None else False


_lib = None
_lib_path = None


def _library(path=None):
    global _lib, _lib_path
    path = Path(path) if path is not None else library_path()
    if _lib is None or _lib_path != path:
        if not path.is_file():
            raise CpugradUnavailable(
                f"cpugrad library is not installed: {path} "
                "(set PARANAM_CPUGRAD_LIBRARY to its location)")
        try:
            raw = _cdll(path)
        except OSError as error:
            raise CpugradUnavailable(f"cpugrad library {path} cannot be loaded: {error}") from error
        _lib = _Library(raw, path)
        _lib_path = path
    return _lib


def reset_library_cache():
    """Forget the loaded DSO (tests, and PARANAM_CPUGRAD_LIBRARY changes)."""
    global _lib, _lib_path
    _lib = _lib_path = None


def gpu_available():
    """DSO present, GPU symbols exported, and built with gpugrad."""
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return lib.has_gpu() and all(lib.has(name) for name in _GPU_REQUIRED)


def has_gpu():
    """pnam_cpugrad_has_gpu() of the installed DSO (False if absent)."""
    if not available():
        return False
    try:
        return _library().has_gpu()
    except CpugradUnavailable:
        return False


def device_name(device=None):
    """Probe the physical GPU without allocating a training graph."""
    if not gpu_available():
        return None
    lib = _library()
    options = _GpuOptions(struct_size=ctypes.sizeof(_GpuOptions), batch=1, frames=1,
                          device_index=-1 if device is None else int(device),
                          mrstft_floor_dbfs=-300., mrstft_spectral_convergence=1)
    handle = lib.symbols["pnam_gpu_create_ex"](ctypes.byref(options))
    if not handle:
        return None
    try:
        name = lib.symbols["pnam_gpu_device_name"](handle)
        return name.decode(errors="replace") if name else None
    finally:
        lib.symbols["pnam_gpu_destroy"](handle)


def cpu_available():
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return all(lib.has(name) for name in _CPU_REQUIRED)


def cpu_mrstft_available():
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return all(lib.has(name) for name in _CPU_MRSTFT_REQUIRED)


def version():
    return _library().version()


def weight_count(channels):
    return 179 * channels * channels + 86 * channels + 1


def _shares(batch, devices):
    """Equal whole-window shares, at least one window per device."""
    if batch < devices:
        raise ValueError("More GPU devices than windows in the batch")
    return [batch // devices + (i < batch % devices) for i in range(devices)]


class _Engine:
    """One width on one GPU device for a fixed share of the batch.

    A dedicated PnamGpuEngine handle with a single side (index 0), so the
    native last-forward state is never shared between Lite and Full.
    """

    def __init__(self, lib, channels, frames, batch, scale, activation, device,
                 half=False, deterministic=False, floor_dbfs=-300.0,
                 residual=False, spectral_convergence=True):
        self.lib = lib
        self.channels, self.frames, self.batch = channels, frames, batch
        self.device_index = device
        self.half, self.deterministic = bool(half), bool(deterministic)
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        lib.require(_GPU_REQUIRED, "GPU engine")
        if not lib.has_gpu():
            raise CpugradUnavailable(
                f"cpugrad library {lib.path} is a CPU-only build "
                f"({lib.version()}); the GPU backend (gpugrad/Vulkan) is absent")
        options = _GpuOptions(
            struct_size=ctypes.sizeof(_GpuOptions), batch=batch, frames=frames,
            half=int(half), device_index=-1 if device is None else int(device),
            deterministic=int(deterministic), check_nonfinite=0,
            mrstft_floor_dbfs=float(floor_dbfs),
            mrstft_residual=int(bool(residual)),
            mrstft_spectral_convergence=int(bool(spectral_convergence)))
        self.handle = lib.symbols["pnam_gpu_create_ex"](ctypes.byref(options))
        if not self.handle:
            lib.fail(f"cpugrad GPU engine creation (batch={batch}, frames={frames}, "
                     f"half={int(half)}, device={device})")
        try:
            side = lib.symbols["pnam_gpu_add_side"](
                self.handle, channels, float(scale), ACTIVATIONS[activation], 0)
            if side < 0:
                lib.fail(f"cpugrad GPU add_side (channels={channels}, "
                         f"activation={activation})")
            self.side = side
            self.count = weight_count(channels)
            native = int(lib.symbols["pnam_gpu_side_count"](self.handle, side))
            if native != self.count:
                raise CpugradUnavailable(
                    f"cpugrad GPU weight count {native} differs from the A2 layout {self.count}")
            if lib.has("pnam_gpu_side_channels"):
                native_channels = int(lib.symbols["pnam_gpu_side_channels"](
                    self.handle, side))
                if native_channels != channels:
                    raise CpugradUnavailable(
                        f"cpugrad GPU side channels {native_channels} != {channels}")
        except Exception:
            self.close()
            raise
        value = lib.symbols["pnam_gpu_device_name"](self.handle)
        self.device = (value.decode(errors="replace")
                       if isinstance(value, bytes) and value else
                       str(value) if value else "Vulkan GPU (cpugrad)")
        self.driver = ""  # engine.h exposes no driver query
        # 16-bit storage is on exactly when requested and not forced off
        # by deterministic mode (engine.cpp SetHalfMemory(half && !det)).
        self.storage16 = bool(half) and not deterministic
        self.precision_flags = 4 if self.storage16 else 0
        self._last_weights = None   # (count,) shared or (batch, count)
        self._last_inputs = None
        self._last_per_window = False
        self.last_step_ms = 0.

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["pnam_gpu_destroy"](self.handle)
            self.handle = None

    def tuning(self, uniform=False, max_sums=0):
        self.lib.require(("pnam_gpu_tuning",), "GPU tuning")
        if not 0 <= int(max_sums) <= 0xffffffff:
            raise ValueError("Invalid GPU weight-gradient limit")
        self.lib.check(self.lib.symbols["pnam_gpu_tuning"](
            self.handle, self.side, int(bool(uniform)), int(max_sums)), "cpugrad GPU tuning")

    def profile(self, enabled):
        self.lib.require(("pnam_gpu_profile", "pnam_gpu_weight_grad_us"), "GPU profiling")
        self.lib.check(self.lib.symbols["pnam_gpu_profile"](
            self.handle, self.side, int(bool(enabled))), "cpugrad GPU profiling")

    def weight_grad_us(self):
        return float(self.lib.symbols["pnam_gpu_weight_grad_us"](self.handle, self.side))

    def kernel_times(self):
        if not all(self.lib.has(n) for n in ("pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times")):
            return {}
        result = {}
        us, count = ctypes.c_double(), ctypes.c_size_t()
        for i in range(4096):
            name = self.lib.symbols["pnam_gpu_kernel_time"](
                self.handle, self.side, i, ctypes.byref(us), ctypes.byref(count))
            if not name:
                break
            result[name.decode(errors="replace")] = (us.value / 1000., count.value)
        self.lib.check(self.lib.symbols["pnam_gpu_clear_kernel_times"](
            self.handle, self.side), "cpugrad GPU clear timings")
        return result

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def forward(self, weights, inputs, per_window=False, targets=None):
        """Predictions (batch, frames); weights shared (count,) or per-window."""
        weights = np.ascontiguousarray(weights, np.float32)
        inputs = np.ascontiguousarray(inputs, np.float32)
        output = np.empty((self.batch, self.frames), np.float32)
        errors = None
        if targets is not None:
            targets = np.ascontiguousarray(targets, np.float32)
            errors = np.empty((self.batch, 2), np.float64)
        name = "pnam_gpu_forward_per_window" if per_window else "pnam_gpu_forward"
        status = self.lib.symbols[name](
            self.handle, self.side, weights, inputs,
            targets.ctypes.data if targets is not None else None,
            output, errors.ctypes.data if errors is not None else None)
        self.lib.check(status, f"cpugrad GPU forward ({name})")
        self._last_weights, self._last_inputs = weights, inputs
        self._last_per_window = bool(per_window)
        return output, errors

    def backward(self, error, summed=False):
        """Gradient for the last forward: (count,) summed or (batch, count)."""
        error = np.ascontiguousarray(error, np.float32)
        if self._last_weights is None:
            raise CpugradUnavailable("cpugrad GPU backward without a forward")
        if summed and not self._last_per_window:
            result = np.empty(self.count, np.float32)
            status = self.lib.symbols["pnam_gpu_backward"](
                self.handle, self.side, error, result)
            self.lib.check(status, "cpugrad GPU backward")
            return result
        if not self._last_per_window:
            # Per-window gradients after a shared forward: broadcast the
            # weights and re-forward per window (the native backward
            # re-runs its forward anyway), then backward per window.
            weights = np.repeat(self._last_weights[None, :], self.batch, axis=0)
            self.forward(weights, self._last_inputs, per_window=True)
        result = np.empty((self.batch, self.count), np.float32)
        status = self.lib.symbols["pnam_gpu_backward_per_window"](
            self.handle, self.side, error, result)
        self.lib.check(status, "cpugrad GPU backward (per-window)")
        return result.sum(axis=0) if summed else result

    def step(self, weights, inputs, targets, coefficients):
        """Fused shared-weight step with homogeneous coefficients."""
        if np.any(coefficients[:, 3] != 0) and not (
                not self.residual_requested and self.spectral_convergence
                and (self.lib.capabilities() or 0) & CAP_GPU_DIRECT_MRSTFT):
            raise CpugradUnavailable(
                "refusing a GPU step with a spectral coefficient: gpugrad "
                "MR-STFT is residual-only and the residual checkbox is "
                "authoritative; use the mrstft_* spectral gradient instead")
        result = np.empty(self.count, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step"](
            self.handle, self.side,
            np.ascontiguousarray(weights, np.float32),
            np.ascontiguousarray(inputs, np.float32),
            np.ascontiguousarray(targets, np.float32),
            np.ascontiguousarray(coefficients, np.float32), result, None)
        self.lib.check(status, "cpugrad GPU step")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        self._last_weights = None
        return result

    def step_ms(self):
        return 0.0  # engine.h exposes no timing query

    def spectral_begin(self, weights, inputs, targets, coefficients, total):
        norms = np.empty(6, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_begin"](
            self.handle, self.side, np.ascontiguousarray(weights, np.float32),
            np.ascontiguousarray(inputs, np.float32),
            np.ascontiguousarray(targets, np.float32),
            np.ascontiguousarray(coefficients, np.float32), total, norms)
        self.lib.check(status, "cpugrad GPU spectral begin")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        return norms

    def spectral_finish(self, norms):
        result = np.empty(self.count, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_finish"](
            self.handle, self.side, np.ascontiguousarray(norms, np.float32), result, None)
        self.lib.check(status, "cpugrad GPU spectral finish")
        self.last_step_ms += (time.perf_counter() - started) * 1000.
        self._last_weights = None
        return result


class GpugradSpectral:
    """Batch MRSTFT gradient for one side; whole-batch norms.

    engine.h has no standalone GPU spectral-gradient entry point and
    gpugrad's fused GPU MR-STFT is always the residual formulation, so
    the spectral gradient runs on the ``mrstft_*`` states of the same
    DSO: direct FFT when the residual checkbox is off, residual FFT
    only when it is explicitly on.  A residual request the DSO cannot
    honour is refused, never silently dropped; residual is never
    enabled when it was not requested.
    """

    def __init__(self, lib, samples, batch, device=None, floor_dbfs=-300.0,
                 residual=False, deterministic=False, spectral_convergence=True, cache=None):
        self.lib = lib
        self.samples, self.batch = samples, batch
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        lib.require(_CPU_MRSTFT_REQUIRED, "MRSTFT")
        self.states = [CpugradSpectralState(samples, False, floor_dbfs,
                                            cache=cache, residual=residual, library=lib)
                       for _ in range(batch)]
        self.residual_enabled = all(state.residual for state in self.states)
        if residual and not self.residual_enabled:
            self.close()
            raise CpugradUnavailable(
                "MRSTFT residual FFT was requested but the cpugrad backend "
                "did not enable it; refusing to train with the direct FFT instead")
        if not residual and self.residual_enabled:
            self.close()
            raise CpugradUnavailable(
                "cpugrad backend enabled MRSTFT residual FFT although it is "
                "off in the advanced settings; refusing to override the checkbox")

    def close(self):
        self.states = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def gradient(self, pred, target, map=map):
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("cpugrad MRSTFT batch shape mismatch")
        from .fast_cpu_loss import spectral_gradient
        return spectral_gradient(pred, target, map, self.states,
                                 floor_dbfs=self.floor_dbfs,
                                 spectral_convergence=self.spectral_convergence)

    def gpu_ms(self):
        return 0.0


class GpugradPair:
    """Lite/Full cpugrad GPU engines with the VulkanPair duck-type surface.

    The Python training loop keeps the conditioner, waveform/spectral
    losses, Adam, checkpointing, pause and progress; this pair only runs
    the A2 forward/backward (and the batch MRSTFT gradient) through the
    cpugrad DSO.  Capability flags tell the loop which legacy-Vulkan
    machinery must not be used with this backend: no resident
    audio/optimizer, no timed autotune/rebalance, no joined windows, no
    transfer-slot prefetch.  Multi-device batches are split into fixed
    equal shares here, so the loop sees one batch exactly as on a
    single GPU.
    """

    backend = "cpugrad"
    capabilities = {"resident": False, "autotune": False, "joined": False, "balance": True,
                    "prefetch": False, "partial_step": False,
                    "hardware_profile": False, "multi_device": True}
    resident = False
    autotune = False
    joined = False
    single_submit = False
    split_submit = False

    def __init__(self, frames, batch, scales, active_sides=(0, 1), devices=None,
                 activation="LeakyReLU", ir_taps=0, channels=CHANNELS,
                 half=False, deterministic=False, floor_dbfs=-300.0,
                 residual=False, spectral=False, library=None,
                 spectral_convergence=True, partition_sizes=None):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        self.channels = tuple(channels)
        if len(self.channels) != 2 or any(c not in (3, 8) for c in self.channels):
            raise ValueError(
                "Unsupported A2 widths for the GPU engine (Lite 3 / Full 8; "
                "16 channels is CPU-only in engine.h)")
        if batch < 1 or frames < 1:
            raise ValueError("cpugrad GPU batch and NY must be positive")
        self.lib = library if library is not None else _library()
        self.lib.require(_GPU_REQUIRED, "GPU engine")
        if not self.lib.has_gpu():
            raise CpugradUnavailable(
                f"cpugrad library {self.lib.path} is a CPU-only build "
                f"({self.lib.version()}); the GPU backend (gpugrad/Vulkan) is absent")
        self.frames, self.batch = frames, batch
        self.active_sides = tuple(active_sides)
        self.scales, self.activation = tuple(scales), activation
        self.ir_taps = int(ir_taps or 0)
        self.engine_frames = frames + max(0, self.ir_taps - 1)
        self.ir_state = [None, None]
        self.half, self.deterministic = bool(half), bool(deterministic)
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        devices = list(devices) if devices else [None]
        devices = devices[:batch]
        self.devices = devices if len(devices) > 1 else None
        self.device_index = devices[0]
        self.sizes = _shares(batch, len(devices)) if partition_sizes is None else list(partition_sizes)
        if (len(self.sizes) != len(devices) or any(type(n) is not int or n < 1 for n in self.sizes)
                or sum(self.sizes) != batch):
            raise ValueError("Invalid cpugrad GPU partition")
        self.bounds = list(zip(np.cumsum([0, *self.sizes[:-1]]), np.cumsum(self.sizes)))
        self.parts = [None, None]
        self.engines = [None, None]
        self.spectral = [None, None]
        self.spectral_cache = None
        self._partial = None
        self._partial_rejected = set()
        self._profiling = False
        self._last_partial = False
        self._last_timed = False
        self._balance_samples = []
        self._chains = ThreadPoolExecutor(2, thread_name_prefix="cpugrad-side")
        self._spectra = ThreadPoolExecutor(2, thread_name_prefix="cpugrad-mrstft")
        # Native CPU FFT calls release the GIL. Share window workers between
        # sides so residual-FFT and other host fallbacks can run in parallel.
        self._spectral_windows = ThreadPoolExecutor(
            min(batch, os.cpu_count() or 1, 8), thread_name_prefix="cpugrad-fft")
        try:
            for side in self.active_sides:
                self.parts[side] = [
                    _Engine(self.lib, self.channels[side], self.engine_frames, size,
                            self.scales[side], activation, device,
                            half=half, deterministic=deterministic,
                            floor_dbfs=floor_dbfs, residual=residual,
                            spectral_convergence=spectral_convergence)
                    for size, device in zip(self.sizes, devices)]
                self.engines[side] = self.parts[side][0]
            if not deterministic:
                from .hardware_optimization import gpu_tuning
                for side in self.active_sides:
                    for engine in self.parts[side]:
                        choice = gpu_tuning(self.engine_frames, engine.batch, self.channels[side],
                                            half, engine.device, engine.device_index)
                        if choice is not None:
                            engine.tuning(*choice)
            names = [e.device for e in self.parts[self.active_sides[0]]]
            self.device = " + ".join(names) if len(set(names)) > 1 else \
                (f"{len(names)} x {names[0]}" if len(names) > 1 else names[0])
            self.driver = ""
            if spectral:
                self.attach_spectral(floor_dbfs, residual=residual,
                                     spectral_convergence=spectral_convergence)
        except Exception:
            self.close()
            raise

    # -- lifecycle -----------------------------------------------------
    def close(self):
        partial = getattr(self, "_partial", None)
        if partial is not None:
            self._partial = None
            partial.close()
        # Finish spectral work before releasing its native states or workers.
        for name in ("_spectra", "_spectral_windows"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=True)
                setattr(self, name, None)
        for side in (0, 1):
            for engine in (getattr(self, "parts", [None, None])[side] or []):
                engine.close()
            spectral = getattr(self, "spectral", [None, None])[side]
            if spectral is not None:
                spectral.close()
        cache = getattr(self, "spectral_cache", None)
        if cache is not None:
            cache.close()
            self.spectral_cache = None
        self.parts = [None, None]
        self.engines = [None, None]
        self.spectral = [None, None]
        for pool in (getattr(self, "_chains", None),):
            if pool is not None:
                pool.shutdown(wait=False)
        self._chains = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def attach_spectral(self, floor_dbfs=-300.0, residual=False,
                        spectral_convergence=True):
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        if self.spectral_cache is None:
            from .fast_cpu_model import spectral_cache_budget
            self.spectral_cache = CpugradSpectralCache(spectral_cache_budget(), library=self.lib)
        for side in self.active_sides:
            self.spectral[side] = GpugradSpectral(
                self.lib, self.frames, self.batch, self.device_index,
                floor_dbfs, residual=residual, deterministic=self.deterministic,
                spectral_convergence=spectral_convergence, cache=self.spectral_cache)

    # -- reporting -----------------------------------------------------
    def _side_engines(self, side):
        return self.parts[side]

    def precision_report(self):
        records = []
        for side in self.active_sides:
            for engine in self.parts[side]:
                records.append(dict(
                    width=("Lite", "Full")[side], device=engine.device,
                    storage16_supported=None,
                    float16_supported=None,
                    storage16=engine.storage16,
                    packed16=False,
                    cooperative_matrix=False,
                    packed_acc32=False,
                    backend="cpugrad", half_requested=self.half,
                    deterministic=self.deterministic))
        return records

    def kernel_report(self):
        return [dict(width=("Lite", "Full")[side], gpu=i, device=engine.device,
                     batch=engine.batch, config=None)
                for side in self.active_sides
                for i, engine in enumerate(self.parts[side])]

    def batch_gpu_timings(self, *, spectral=False):
        if not self._profiling:
            return {}
        if self._last_partial and self._partial is not None:
            return self._partial.batch_gpu_timings(spectral=spectral)
        timings = {}
        for side in self.active_sides:
            for i, engine in enumerate(self.parts[side]):
                for name, (ms, _) in engine.kernel_times().items():
                    # These are GPU kernel times, summed over dispatches.
                    timings[f"{('Lite', 'Full')[side]} GPU {i} {name}"] = ms
        return timings

    def enable_profiling(self):
        names = ("pnam_gpu_profile", "pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times")
        if not all(self.lib.has(n) for n in names):
            return False
        for side in self.active_sides:
            for engine in self.parts[side]:
                engine.profile(True)
        self._profiling = True
        return True

    def record_balance_sample(self, owner=None, spectral=False, from_data=False):
        if not self.devices or not self._last_timed:
            return
        times = [max(self.parts[s][i].last_step_ms for s in self.active_sides)
                 for i in range(len(self.sizes))]
        if all(np.isfinite(t) and t > 0 for t in times):
            self._balance_samples = (self._balance_samples + [times])[-16:]

    def balance_proposal(self):
        if not self.devices or len(self._balance_samples) < 8:
            return None
        times = np.median(self._balance_samples, axis=0)
        self._balance_samples.clear()
        rates = np.asarray(self.sizes) / times
        from .vulkan_model import shares
        sizes = [int(n) for n in shares(self.batch, len(self.devices), rates)]
        if sizes != self.sizes and max(np.asarray(sizes) / rates) < .9 * max(times):
            return sizes
        return None

    def clone_partition(self, sizes):
        candidate = GpugradPair(
            self.frames, self.batch, self.scales, self.active_sides, self.devices,
            activation=self.activation, ir_taps=self.ir_taps, channels=self.channels,
            half=self.half, deterministic=self.deterministic, floor_dbfs=self.floor_dbfs,
            residual=self.residual_requested, spectral=any(s is not None for s in self.spectral),
            library=self.lib, spectral_convergence=self.spectral_convergence,
            partition_sizes=sizes)
        if self._profiling:
            candidate.enable_profiling()
        return candidate

    # -- batch plumbing -------------------------------------------------
    def _inputs(self, samples):
        if len(samples) > self.batch:
            raise ValueError("More windows than the cpugrad GPU batch")
        shape = (self.batch, self.engine_frames + RECEPTIVE_FIELD)
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 \
                and samples.shape == shape and samples.flags.c_contiguous:
            return samples
        x = np.zeros(shape, np.float32)
        for i, s in enumerate(samples):
            x[i, :len(s)] = s
        return x

    def _side_weights(self, side, weights, count):
        """(per_window, array) for one side, IR tail stripped (host FIR).

        Shared weights stay a (count,) vector for pnam_gpu_forward;
        per-window weights become a padded (batch, count) block for
        pnam_gpu_forward_per_window.
        """
        w = np.asarray(weights[side], np.float32)
        count_weights = weight_count(self.channels[side])
        if self.ir_taps:
            w = w[..., :count_weights]
        if w.ndim == 1:
            return False, np.ascontiguousarray(w)
        out = np.zeros((self.batch, count_weights), np.float32)
        out[:count] = w[:count]
        return True, np.ascontiguousarray(out)

    def _forward_side(self, side, weights, count, x, targets=None):
        per_window, w = self._side_weights(side, weights, count)
        parts = self.parts[side]
        if len(parts) == 1:
            raw, errors = parts[0].forward(w, x, per_window=per_window,
                                           targets=targets)
        else:
            def run(i):
                lo, hi = self.bounds[i]
                return parts[i].forward(
                    w[lo:hi] if per_window else w, x[lo:hi],
                    per_window=per_window,
                    targets=None if targets is None else targets[lo:hi])
            with ThreadPoolExecutor(len(parts),
                                    thread_name_prefix="cpugrad-device") as pool:
                results = list(pool.map(run, range(len(parts))))
            raw = np.concatenate([r[0] for r in results])
            errors = (np.concatenate([r[1] for r in results])
                      if targets is not None else None)
        if targets is not None:
            return raw, errors
        if not self.ir_taps:
            return raw
        from .trainable_ir import forward
        tail = np.asarray(weights[side], np.float32)[..., weight_count(self.channels[side]):]
        tails = np.zeros((self.batch, self.ir_taps - 1), np.float32)
        tails[:count] = tail if tail.ndim == 2 else tail[None, :]
        self.ir_state[side] = (raw, tails)
        return np.stack([forward(y, h) for y, h in zip(raw, tails)])

    def _backward_side(self, side, error, count, summed):
        e = np.zeros((self.batch, self.engine_frames), np.float32)
        ir_grads = None
        if self.ir_taps:
            from .trainable_ir import backward
            raw, tails = self.ir_state[side]
            values = [backward(raw[i], tails[i], error[i]) for i in range(count)]
            e[:count] = np.stack([dx for dx, _ in values])
            ir_grads = np.stack([dh for _, dh in values])
        else:
            e[:count] = error
        parts = self.parts[side]
        if len(parts) == 1:
            grad = parts[0].backward(e, summed=summed)
            if not summed:
                grad = grad[:count]
        else:
            def run(i):
                lo, hi = self.bounds[i]
                return parts[i].backward(np.ascontiguousarray(e[lo:hi]),
                                         summed=summed)
            with ThreadPoolExecutor(len(parts),
                                    thread_name_prefix="cpugrad-device") as pool:
                results = list(pool.map(run, range(len(parts))))
            grad = (np.sum(results, axis=0) if summed
                    else np.concatenate(results)[:count])
        if ir_grads is not None:
            grad = np.concatenate(
                (grad, ir_grads.sum(axis=0) if summed else ir_grads), axis=-1)
        return grad

    def _both(self, run, pool=None):
        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first
        pool = pool if pool is not None else self._chains
        if pool is not None and len(sides) > 1:
            results = list(pool.map(run, sides))
        else:
            results = [run(s) for s in sides]
        out = [None, None]
        for s, r in zip(sides, results):
            out[s] = r
        return out

    # -- VulkanPair duck-type surface -----------------------------------
    def forward(self, weights, samples, pool=None):
        """Predictions per side, each (batch, frames); None if inactive."""
        x = self._inputs(samples)
        count = len(samples)
        return self._both(lambda side: self._forward_side(side, weights, count, x), pool)

    def backward(self, errors, pool=None, *, summed=False):
        """errors[side]: (windows, frames) -> per-window or summed gradients."""
        return self._both(
            lambda side: self._backward_side(side, errors[side], len(errors[side]), summed),
            pool)

    def step(self, weights, samples, loss, *, summed=False):
        """Forward, Python loss(side, predictions), backward, per side.

        This is the path every waveform/spectral advanced setting takes:
        the loss gradient is computed by the training loop, unchanged.
        """
        self._last_timed = False
        self._last_partial = False
        x = self._inputs(samples)
        count = len(samples)

        def chain(side):
            prediction = self._forward_side(side, weights, count, x)[:count]
            return self._backward_side(side, loss(side, prediction), count, summed)

        return self._both(chain)

    def _partial_pair(self, count):
        """Reuse a correctly sized GPU engine for the final short batch.

        Never pad spectral norms with synthetic windows. If the extra arena
        does not fit, retain the established host fallback.
        """
        if (not 0 < count < self.batch or self.ir_taps or self.residual_requested
                or not (self.lib.capabilities() or 0) & CAP_GPU_DIRECT_MRSTFT
                or count in self._partial_rejected):
            return None
        if self._partial is not None and self._partial.batch != count:
            self._partial.close()
            self._partial = None
        if self._partial is None:
            try:
                self._partial = GpugradPair(
                    self.frames, count, self.scales, self.active_sides,
                    self.devices or [self.device_index], activation=self.activation,
                    channels=self.channels, half=self.half, deterministic=self.deterministic,
                    floor_dbfs=self.floor_dbfs, spectral_convergence=self.spectral_convergence,
                    library=self.lib)
                if self._profiling:
                    self._partial.enable_profiling()
            except (RuntimeError, MemoryError, OSError):
                self._partial_rejected.add(count)
                return None
        return self._partial

    def spectral_step(self, weights, samples, targets, coefficients):
        """Run direct MR-STFT on the GPU, sharing norms across devices.

        Return None when the existing host path is needed. In particular,
        residual FFT, trainable IR, padded batches and older libraries retain
        their established behavior.
        """
        self._last_timed = False
        self._last_partial = len(samples) < self.batch
        if len(samples) < self.batch:
            partial = self._partial_pair(len(samples))
            return (partial.spectral_step(weights, samples, targets, coefficients)
                    if partial is not None else None)
        if (self.residual_requested or self.ir_taps or len(samples) != self.batch
                or not (self.lib.capabilities() or 0) & CAP_GPU_DIRECT_MRSTFT
                or not all(self.lib.has(n) for n in
                           ("pnam_gpu_step", "pnam_gpu_step_begin", "pnam_gpu_step_finish"))
                or any(np.ndim(weights[s]) != 1 for s in self.active_sides)):
            return None
        co = np.ascontiguousarray(coefficients, np.float32)
        y = np.ascontiguousarray(targets, np.float32)
        if co.shape != (self.batch, 8) or y.shape != (self.batch, self.frames):
            return None
        # Native split steps accept scalar coefficients except target level.
        if any(np.any(co[:, f] != co[0, f]) for f in (0, 1, 2, 3, 4, 6)):
            return None
        x = self._inputs(samples)

        def chain(side):
            parts = self.parts[side]
            w = np.ascontiguousarray(weights[side], np.float32)

            def begin(i):
                sl = slice(*self.bounds[i])
                return parts[i].spectral_begin(w, x[sl], y[sl], co[sl], self.batch)

            if len(parts) == 1:
                if self.spectral_convergence:
                    return parts[0].step(w, x, y, co)
                norms = [begin(0)]
                return parts[0].spectral_finish(norms[0])
            with ThreadPoolExecutor(len(parts), thread_name_prefix="cpugrad-device") as pool:
                norms = list(pool.map(begin, range(len(parts))))
                combined = np.sqrt(np.sum(np.square(np.asarray(norms, np.float64)), axis=0))
                return np.sum(list(pool.map(lambda p: p.spectral_finish(combined), parts)), axis=0)

        result = self._both(chain)
        self._last_timed = True
        return result

    def mse_step(self, weights, samples, targets, multiplier):
        """Summed MSE gradient per side (mean over windows, as the CPU path).

        Uses the fused native step (pnam_gpu_step, spectral column zero)
        for shared weights on a full batch. Short batches use a cached
        smaller engine when available, or the generic path. The objective is
        ``multiplier * mean((pred-target)^2)`` per side.
        """
        self._last_timed = False
        count = len(samples)
        self._last_partial = count < self.batch
        if not 0 < count <= self.batch:
            return None
        targets = np.ascontiguousarray(targets, np.float32)
        if targets.shape != (count, self.frames):
            return None
        if count < self.batch:
            partial = self._partial_pair(count)
            if partial is not None:
                return partial.mse_step(weights, samples, targets, multiplier)
        factor = 2 * multiplier / (count * self.frames)
        if not self.ir_taps and count == self.batch and \
                self.lib.has("pnam_gpu_step") and \
                all(np.ndim(weights[s]) == 1 for s in self.active_sides):
            x = self._inputs(samples)
            coefficients = np.zeros((self.batch, 8), np.float32)
            coefficients[:, 0] = factor
            coefficients[:, 6] = 1.0

            def chain(side):
                w = np.ascontiguousarray(weights[side], np.float32)
                parts = self.parts[side]
                if len(parts) == 1:
                    return parts[0].step(w, x, targets, coefficients)
                with ThreadPoolExecutor(len(parts),
                                        thread_name_prefix="cpugrad-device") as pool:
                    grads = list(pool.map(
                        lambda i: parts[i].step(
                            w, x[slice(*self.bounds[i])],
                            targets[slice(*self.bounds[i])],
                            coefficients[slice(*self.bounds[i])]),
                        range(len(parts))))
                return np.sum(grads, axis=0)

            result = self._both(chain)
            self._last_timed = True
            return result
        outputs = self.forward(weights, samples)
        errors = [None, None]
        for side in self.active_sides:
            errors[side] = (outputs[side][:count] - targets) * factor
        return self.backward(errors, summed=True)

    def errors(self, weights, samples, targets):
        """Squared-error sum per window and side, float64 (windows, 2)."""
        n = len(samples)
        result = np.zeros((n, 2))

        def chain(side):
            for start in range(0, n, self.batch):
                stop = min(n, start + self.batch)
                chunk_w = {side: np.asarray(weights[side][start:stop], np.float32)}
                if (not self.ir_taps and stop - start == self.batch
                        and all(len(t) == self.frames
                                for t in targets[start:stop])):
                    # Native per-window forward with (batch, 2) MSE/power
                    # errors; squared sum = MSE * frames.  A short final
                    # window must take the host path below: padding its
                    # target with zeros would add prediction energy past
                    # the end of the capture to the ESR numerator.
                    y = np.ascontiguousarray(
                        np.stack([t[:self.frames]
                                  for t in targets[start:stop]]), np.float32)
                    _, errors = self._forward_side(
                        side, chunk_w, self.batch,
                        self._inputs(samples[start:stop]), targets=y)
                    result[start:stop, side] = errors[:, 0] * self.frames
                    continue
                prediction = self._forward_side(
                    side, chunk_w, stop - start, self._inputs(samples[start:stop]))
                for i in range(stop - start):
                    target = targets[start + i]
                    diff = prediction[i, :len(target)] - target
                    result[start + i, side] = float(np.sum(diff ** 2, dtype=np.float64))

        sides = [s for s in (1, 0) if s in self.active_sides]
        futures = [self._chains.submit(chain, s) for s in sides] \
            if self._chains is not None and len(sides) > 1 else None
        if futures:
            for f in futures:
                f.result()
        else:
            for s in sides:
                chain(s)
        if len(sides) == 1:
            result[:, 1 - sides[0]] = result[:, sides[0]]
        return result

    def start_spectral(self, side, prediction, target):
        """The side's MRSTFT gradient, computed while the loop does waveform."""
        if self.spectral[side] is None:
            raise CpugradUnavailable("cpugrad MRSTFT was not attached for this side")
        if self._spectra is None:
            class _Done:
                def __init__(self, value):
                    self._value = value

                def result(self):
                    return self._value
            return _Done(self.spectral[side].gradient(prediction, target))
        windows = getattr(self, "_spectral_windows", None)
        return self._spectra.submit(self.spectral[side].gradient, prediction, target,
                                    windows.map if windows is not None else map)


# ----------------------------------------------------------------------
# CPU surface (Fast CPU path): same contracts as fast_cpu_model.
# ----------------------------------------------------------------------

class CpugradKernel:
    """One A2 network on the CPU through the cpugrad ``a2_*`` symbols."""

    backend = "cpugrad"

    def __init__(self, channels, frames, scale, activation="LeakyReLU", *, library=None):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        self.frames = frames
        self.lib = lib = library if library is not None else _library()
        lib.require(_CPU_REQUIRED, "CPU A2")
        if activation == "Fasttanh":
            if not lib.has("a2_create_activation"):
                raise CpugradUnavailable(
                    "cpugrad library lacks a2_create_activation for FastTanh")
            self.handle = lib.symbols["a2_create_activation"](
                channels, frames, float(scale), 1)
        else:
            self.handle = lib.symbols["a2_create"](channels, frames, float(scale))
        if not self.handle:
            lib.fail("cpugrad CPU A2 creation")
        self.count = int(lib.symbols["a2_count"](self.handle))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["a2_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def forward(self, w, x):
        w, x = [np.ascontiguousarray(v, np.float32) for v in (w, x)]
        if w.shape != (self.count,) or x.shape != (self.frames + RECEPTIVE_FIELD,):
            raise ValueError("Invalid A2 weight or input shape")
        y = np.empty(self.frames, np.float32)
        if self.lib.symbols["a2_forward"](self.handle, w, x, y):
            self.lib.fail("cpugrad CPU A2 forward")
        return y

    def backward(self, error):
        error = np.ascontiguousarray(error, np.float32)
        if error.shape != (self.frames,):
            raise ValueError("Invalid A2 output gradient")
        result = np.empty(self.count, np.float32)
        if self.lib.symbols["a2_backward"](self.handle, error, result):
            self.lib.fail("cpugrad CPU A2 backward (requires a matching forward)")
        return result

    def mse(self, w, x, target, multiplier=1.):
        w, x, target = [np.ascontiguousarray(v, np.float32) for v in (w, x, target)]
        if w.shape != (self.count,) or x.shape != (self.frames + RECEPTIVE_FIELD,) \
                or target.shape != (self.frames,):
            raise ValueError("Invalid A2 MSE shapes")
        factor = 2 * multiplier / self.frames
        if not self.lib.has("a2_mse"):
            return self.backward((self.forward(w, x) - target) * factor)
        grad = np.empty(self.count, np.float32)
        if self.lib.symbols["a2_mse"](self.handle, w, x, target, factor, grad):
            self.lib.fail("cpugrad CPU A2 MSE step")
        return grad


class CpugradSpectralCache:
    """Bounded cache shared by cpugrad CPU MRSTFT states, when exported."""

    def __init__(self, budget, *, library=None):
        self.handle = None
        self.lib = library if library is not None else _library()
        if budget <= 0 or not self.lib.has("mrstft_cache_create"):
            return
        self.handle = self.lib.symbols["mrstft_cache_create"](int(budget))

    def attach(self, spectral):
        if self.handle and self.lib.has("mrstft_set_cache"):
            self.lib.symbols["mrstft_set_cache"](spectral.handle, self.handle)

    def stats(self):
        if not self.handle or not self.lib.has("mrstft_cache_stats"):
            return dict(hits=0, misses=0, bytes=0, entries=0)
        out = (ctypes.c_size_t * 4)()
        self.lib.symbols["mrstft_cache_stats"](self.handle, out)
        return dict(zip(("hits", "misses", "bytes", "entries"), out))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["mrstft_cache_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class CpugradSpectralState:
    """One window's CPU MRSTFT state; contract of fast_cpu_model.Spectral.

    ``residual`` is enabled only when explicitly requested (the checkbox);
    when requested but the DSO cannot enable it, ``self.residual`` stays
    False and the caller reports/refuses instead of silently changing
    the objective.
    """

    RESOLUTIONS = 3
    backend = "cpugrad"

    def __init__(self, samples, fast=False, floor_dbfs=-300.0, cache=None,
                 residual=False, *, library=None):
        self.samples = samples
        self.lib = lib = library if library is not None else _library()
        lib.require(_CPU_MRSTFT_REQUIRED, "CPU MRSTFT")
        if floor_dbfs > -300.0:
            if not lib.has("mrstft_create_floor"):
                raise CpugradUnavailable(
                    "cpugrad library lacks mrstft_create_floor for the MRSTFT soft floor")
            self.handle = lib.symbols["mrstft_create_floor"](
                samples, int(fast), float(floor_dbfs))
        else:
            self.handle = lib.symbols["mrstft_create"](samples, int(fast))
        if not self.handle:
            lib.fail("cpugrad CPU MRSTFT creation")
        self.residual = False
        if residual and lib.has("mrstft_enable_residual"):
            self.residual = lib.symbols["mrstft_enable_residual"](self.handle) == 0
        self.counts = np.array(
            [lib.symbols["mrstft_count"](self.handle, r)
             for r in range(self.RESOLUTIONS)], np.float64)
        if cache is not None:
            cache.attach(self)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["mrstft_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def forward(self, pred, target):
        pred, target = [np.ascontiguousarray(v, np.float32) for v in (pred, target)]
        if pred.shape != (self.samples,) or target.shape != (self.samples,):
            raise ValueError("Invalid native MRSTFT window shape")
        sums = np.empty(2 * self.RESOLUTIONS, np.float64)
        if self.lib.symbols["mrstft_forward"](self.handle, pred, target, sums):
            self.lib.fail("cpugrad CPU MRSTFT forward")
        return sums

    def backward(self, norms, sizes, grad):
        if self.lib.symbols["mrstft_backward"](self.handle, norms, sizes, grad):
            self.lib.fail("cpugrad CPU MRSTFT backward")


def adam_update():
    """The cpugrad ``adam_update`` callable, or None when not exported."""
    if not available():
        return None
    try:
        lib = _library()
    except CpugradUnavailable:
        return None
    return lib.symbols.get("adam_update")
