"""Experimental Vulkan engine for the Fast CPU A2 worker. No torch dependency.

The native library (packaging/build_vulkan_a2.py) runs the A2 forward and backward of a whole batch of
windows on a Vulkan GPU, with the weight layout of the Fast CPU library. The worker keeps everything
else (conditioner, losses, MRSTFT, Adam, checkpoints) unchanged.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import sys

import numpy as np

RECEPTIVE_FIELD = 6346
CHANNELS = (3, 8)  # Lite, Full (same order as the Fast CPU kernels)


def library_path():
    filename = {"win32": "paranam_vulkan_a2.dll", "darwin": "libparanam_vulkan_a2.dylib"}.get(
        sys.platform, "libparanam_vulkan_a2.so")
    override = os.environ.get("PARANAM_VULKAN_LIBRARY")
    return Path(override) if override else Path(__file__).with_name(filename)


def available():
    return library_path().is_file()


_lib = None


def _library():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(library_path().resolve()))
        handle = ctypes.c_void_p
        array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        lib.vk_a2_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.vk_a2_create.restype = handle
        lib.vk_a2_error.argtypes = []
        lib.vk_a2_error.restype = ctypes.c_char_p
        lib.vk_a2_device_name.argtypes = [handle]
        lib.vk_a2_device_name.restype = ctypes.c_char_p
        lib.vk_a2_destroy.argtypes = [handle]
        lib.vk_a2_destroy.restype = None
        lib.vk_a2_count.argtypes = lib.vk_a2_input_length.argtypes = [handle]
        lib.vk_a2_count.restype = lib.vk_a2_input_length.restype = ctypes.c_size_t
        lib.vk_a2_forward.argtypes = [handle, array, array, array]
        lib.vk_a2_backward.argtypes = [handle, array, array]
        lib.vk_a2_gpu_ms.argtypes = [handle, np.ctypeslib.ndpointer(np.float64)]
        lib.vk_a2_gpu_ms.restype = None
        lib.vk_mrstft_create.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.vk_mrstft_create.restype = handle
        lib.vk_mrstft_destroy.argtypes = [handle]
        lib.vk_mrstft_destroy.restype = None
        lib.vk_mrstft_gradient.argtypes = [handle, array, array, array]
        lib.vk_mrstft_gpu_ms.argtypes = [handle]
        lib.vk_mrstft_gpu_ms.restype = ctypes.c_double
        _lib = lib
    return _lib


class VulkanA2:
    """One A2 network (3 or 8 channels) for a fixed batch of windows of `frames` samples."""

    def __init__(self, channels, frames, batch, scale):
        self.lib = lib = _library()
        self.frames, self.batch = frames, batch
        self.handle = lib.vk_a2_create(channels, frames, batch, scale)
        if not self.handle:
            raise RuntimeError(f"Vulkan A2 engine unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        self.count = lib.vk_a2_count(self.handle)
        if lib.vk_a2_input_length(self.handle) != frames + RECEPTIVE_FIELD:
            raise RuntimeError("Vulkan A2 receptive field differs from the Fast CPU kernels")
        self.device = lib.vk_a2_device_name(self.handle).decode(errors="replace")

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_a2_destroy(self.handle)

    def forward(self, weights, inputs):
        """weights: (batch, count); inputs: (batch, frames + 6346). Returns (batch, frames)."""
        output = np.empty((self.batch, self.frames), np.float32)
        if self.lib.vk_a2_forward(self.handle, weights, inputs, output):
            raise RuntimeError(f"Vulkan A2 forward failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return output

    def backward(self, error):
        """error: (batch, frames), dLoss/dOutput of the last forward. Returns (batch, count)."""
        result = np.empty((self.batch, self.count), np.float32)
        if self.lib.vk_a2_backward(self.handle, error, result):
            raise RuntimeError(f"Vulkan A2 backward failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def gpu_ms(self):
        out = np.zeros(2)
        self.lib.vk_a2_gpu_ms(self.handle, out)
        return out


class VulkanSpectral:
    """Gradient of the batch MRSTFT loss on a Vulkan GPU, as fast_cpu_loss.spectral_gradient.

    Fewer windows than the batch are not allowed: the spectral convergence norms span the whole batch.
    """

    def __init__(self, samples, batch):
        self.lib = lib = _library()
        self.samples, self.batch = samples, batch
        self.handle = lib.vk_mrstft_create(samples, batch)
        if not self.handle:
            raise RuntimeError(f"Vulkan MRSTFT unavailable: {lib.vk_a2_error().decode(errors='replace')}")

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_mrstft_destroy(self.handle)

    def gradient(self, pred, target):
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("Vulkan MRSTFT batch shape mismatch")
        grad = np.empty_like(pred)
        if self.lib.vk_mrstft_gradient(self.handle, pred, target, grad):
            raise RuntimeError(f"Vulkan MRSTFT failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return grad

    def gpu_ms(self):
        return self.lib.vk_mrstft_gpu_ms(self.handle)


class VulkanPair:
    """Lite and Full engines for one batch size; both sides run concurrently on two threads.

    Fewer windows than the batch are padded with silence and a zero error, which add nothing to the
    gradients. Windows shorter than `frames` (the end of a validation capture) are padded likewise:
    the network is causal, so the outputs of the real samples do not change.
    """

    def __init__(self, frames, batch, scales, active_sides=(0, 1)):
        self.frames, self.batch, self.active_sides = frames, batch, tuple(active_sides)
        self.engines = [VulkanA2(c, frames, batch, s) if side in self.active_sides else None
                        for side, (c, s) in enumerate(zip(CHANNELS, scales))]
        self.device = next(e.device for e in self.engines if e is not None)
        self.spectral = [None, None]  # per side, so both sides can run their MRSTFT at once (attach_spectral)
        self._chains = ThreadPoolExecutor(2, thread_name_prefix="vulkan-side")

    def attach_spectral(self):
        self.spectral = [VulkanSpectral(self.frames, self.batch) if side in self.active_sides else None
                         for side in range(2)]

    def _inputs(self, samples):
        if len(samples) > self.batch:
            raise ValueError("More windows than the Vulkan batch")
        x = np.zeros((self.batch, self.frames + RECEPTIVE_FIELD), np.float32)
        for i, s in enumerate(samples):
            x[i, :len(s)] = s
        return x

    def _weights(self, side, weights, count):
        """weights[side] is one vector for every window, or one vector per window."""
        w = np.asarray(weights[side], np.float32)
        out = np.zeros((self.batch, self.engines[side].count), np.float32)
        out[:count] = w if w.ndim == 2 else w[None, :]
        return out

    def _both(self, run, pool):
        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first: the longer job
        results = list(pool.map(run, sides)) if pool is not None and len(sides) > 1 else [run(s) for s in sides]
        out = [None, None]
        for s, r in zip(sides, results):
            out[s] = r
        return out

    def step(self, weights, samples, loss):
        """One training step, each side as its own chain on its own thread: forward, then
        loss(side, predictions) -> dLoss/dOutput (CPU waveform loss, GPU MRSTFT), then backward. While one
        side computes its loss on the CPU the GPU runs the other, so it rarely idles. Each side's arithmetic
        is the same as forward + backward. Per-window gradients per side, (windows, count); None if inactive."""
        x = self._inputs(samples)
        count = len(samples)

        def chain(side):
            prediction = self.engines[side].forward(self._weights(side, weights, count), x)[:count]
            e = np.zeros((self.batch, self.frames), np.float32)
            e[:count] = loss(side, prediction)
            return self.engines[side].backward(e)[:count]

        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first: the longer chain
        futures = [self._chains.submit(chain, s) for s in sides]
        out = [None, None]
        for s, f in zip(sides, futures):
            out[s] = f.result()
        return out

    def errors(self, weights, samples, targets):
        """Squared error sum of each window, float64, shape (windows, 2); any number of windows.

        weights[side]: (windows, count), one vector per window. Each side runs all its batches in a row on its
        own thread, so the GPU always has the other side's work while one side sums errors on the CPU.
        An inactive side gets the active side's errors, as the CPU path does."""
        n = len(samples)
        result = np.zeros((n, 2))

        def chain(side):
            engine = self.engines[side]
            for start in range(0, n, self.batch):
                stop = min(n, start + self.batch)
                prediction = engine.forward(self._weights(side, {side: weights[side][start:stop]}, stop - start),
                                            self._inputs(samples[start:stop]))
                for i in range(stop - start):
                    target = targets[start + i]
                    diff = prediction[i, :len(target)] - target
                    result[start + i, side] = float(np.sum(diff**2, dtype=np.float64))

        sides = [s for s in (1, 0) if s in self.active_sides]
        for f in [self._chains.submit(chain, s) for s in sides]:
            f.result()
        if len(sides) == 1:
            result[:, 1 - sides[0]] = result[:, sides[0]]
        return result

    def forward(self, weights, samples, pool=None):
        """Predictions per side, each (batch, frames); None for an inactive side."""
        x = self._inputs(samples)
        count = len(samples)
        return self._both(lambda side: self.engines[side].forward(self._weights(side, weights, count), x), pool)

    def backward(self, errors, pool=None):
        """errors[side]: (windows, frames). Per-window gradients per side, each (windows, count)."""
        def run(side):
            e = np.zeros((self.batch, self.frames), np.float32)
            e[:len(errors[side])] = errors[side]
            return self.engines[side].backward(e)[:len(errors[side])]
        return self._both(run, pool)
