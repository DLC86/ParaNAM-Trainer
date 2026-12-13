"""A2 forward/backward and control conditioning. No torch dependency."""
import ctypes
import os
from pathlib import Path
import sys

import numpy as np


def library_path():
    filename = {"win32": "paranam_fast_cpu.dll", "darwin": "libparanam_fast_cpu.dylib"}.get(
        sys.platform, "libparanam_fast_cpu.so")
    override = os.environ.get("PARANAM_FAST_CPU_LIBRARY")
    return Path(override) if override else Path(__file__).with_name(filename)


def available():
    if not library_path().is_file():
        return False
    import platform
    x86_linux = sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64", "amd64")
    if sys.platform == "win32" or x86_linux:
        try:
            from numpy._core._multiarray_umath import __cpu_features__
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__
        return bool(__cpu_features__.get("AVX2") and
                    (not x86_linux or __cpu_features__.get("FMA3")))
    return True


class Kernel:
    def __init__(self, channels, frames, scale):
        self.frames = frames
        self.lib = lib = ctypes.CDLL(str(library_path().resolve()))
        handle = ctypes.c_void_p
        array = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
        lib.a2_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.a2_create.restype = handle
        lib.a2_destroy.argtypes = [handle]
        lib.a2_destroy.restype = None
        lib.a2_count.argtypes = [handle]
        lib.a2_count.restype = ctypes.c_size_t
        lib.a2_forward.argtypes = [handle, array, array, array]
        lib.a2_backward.argtypes = [handle, array, array]
        self.handle = lib.a2_create(channels, frames, scale)
        if not self.handle:
            raise RuntimeError("Could not allocate the native A2 network")
        self.count = lib.a2_count(self.handle)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.a2_destroy(self.handle)

    def forward(self, w, x):
        w, x = [np.ascontiguousarray(v, np.float32) for v in (w, x)]
        if w.shape != (self.count,) or x.shape != (self.frames + 6346,):
            raise ValueError("Invalid A2 weight or input shape")
        y = np.empty(self.frames, np.float32)
        if self.lib.a2_forward(self.handle, w, x, y):
            raise RuntimeError("Native A2 forward failed")
        return y

    def backward(self, error):
        error = np.ascontiguousarray(error, np.float32)
        if error.shape != (self.frames,):
            raise ValueError("Invalid A2 output gradient")
        result = np.empty(self.count, np.float32)
        if self.lib.a2_backward(self.handle, error, result):
            raise RuntimeError("Native A2 backward requires a matching forward")
        return result


def has_native_mrstft():
    """False for a library built before the native MRSTFT was added."""
    return hasattr(ctypes.CDLL(str(library_path().resolve())), "mrstft_create")


class Spectral:
    """One window's native MRSTFT state; see mrstft_* in engine.cpp.

    fast selects PFFFT (float32 SIMD) instead of AudioFFT (double precision).
    """
    RESOLUTIONS = 3

    def __init__(self, samples, fast=False):
        self.samples = samples
        self.lib = lib = ctypes.CDLL(str(library_path().resolve()))
        handle = ctypes.c_void_p
        floats = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        lib.mrstft_create.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.mrstft_create.restype = handle
        lib.mrstft_destroy.argtypes = [handle]
        lib.mrstft_destroy.restype = None
        lib.mrstft_count.argtypes = [handle, ctypes.c_int]
        lib.mrstft_forward.argtypes = [handle, floats, floats, doubles]
        lib.mrstft_backward.argtypes = [handle, doubles, doubles, floats]
        self.handle = lib.mrstft_create(samples, int(fast))
        if not self.handle:
            raise RuntimeError("Could not allocate the native MRSTFT state")
        # Spectrum elements per window and resolution, for the batch mean.
        self.counts = np.array([lib.mrstft_count(self.handle, r) for r in range(self.RESOLUTIONS)], np.float64)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.mrstft_destroy(self.handle)

    def forward(self, pred, target):
        """Keep this window's spectra; return its error and target energy per resolution."""
        sums = np.empty(2*self.RESOLUTIONS, np.float64)
        if self.lib.mrstft_forward(self.handle, np.ascontiguousarray(pred, np.float32),
                                   np.ascontiguousarray(target, np.float32), sums):
            raise RuntimeError("Native MRSTFT forward failed")
        return sums

    def backward(self, norms, sizes, grad):
        """Add the gradient (not yet averaged over resolutions) into grad."""
        if self.lib.mrstft_backward(self.handle, norms, sizes, grad):
            raise RuntimeError("Native MRSTFT backward failed")


def hidden_slope(activation):
    """Negative slope of a hypernetwork's hidden activation, as nam.models._activations builds it.

    ReLU is 0. Imported capture projects declare LeakyReLU (PyTorch default slope 0.01). Anything else
    is refused: training it with a different activation would export a model that plays differently.
    """
    if activation is None:
        return 0.
    if isinstance(activation, str):
        name, slope = activation, None
    elif isinstance(activation, dict) and set(activation) <= {"name", "negative_slope"}:
        name, slope = activation.get("name"), activation.get("negative_slope")
    else:
        raise ValueError(f"Fast CPU does not support the hypernetwork activation {activation!r}")
    if name == "ReLU" and slope is None:
        return 0.
    if name == "LeakyReLU":
        return .01 if slope is None else float(slope)
    raise ValueError(f"Fast CPU does not support the hypernetwork activation {activation!r}")


class Conditioner:
    """Linear MLP with ReLU or LeakyReLU hidden layers, in PNAM's serialized tensor order."""
    def __init__(self, state, shapes, slope=0.):
        self.slope = np.float32(slope)
        self.params = []
        start = 0
        for shape in shapes:
            end = start + int(np.prod(shape))
            self.params.append(state[start:end].reshape(shape))
            start = end
        self.anchor = state[start:]

    def forward(self, controls):
        x = controls
        self.inputs = []
        for i in range(0, len(self.params), 2):
            self.inputs.append(x)
            x = self.params[i] @ x + self.params[i + 1]
            if i + 2 < len(self.params):
                x = np.maximum(x, 0) if self.slope == 0 else np.where(x > 0, x, self.slope*x)
        return x

    def backward(self, gradient):
        gradients = [None] * len(self.params)
        for i in reversed(range(0, len(self.params), 2)):
            x = self.inputs[i // 2]
            gradients[i:i + 2] = [np.outer(gradient, x), gradient]
            # x is the previous layer's output: with a positive slope its sign is that of the pre-activation.
            gradient = (self.params[i].T @ gradient) * (x > 0 if self.slope == 0 else np.where(x > 0, 1, self.slope))
        return gradients


class HyperBranch:
    def __init__(self, base, conditioner, targets):
        self.base = base
        self.net = conditioner
        self.targets = targets

    def forward(self, controls):
        weights = self.base.copy()
        delta = self.net.forward(controls)
        self.factors = []
        pos = 0
        for t in self.targets:
            start, n = t["export_offset"], t["numel"]
            if t["mode"] == "full":
                weights[start:start+n] += delta[pos:pos+n]
                pos += n
            else:
                out, rank, rest = t["out_features"], t["rank"], t["rest_features"]
                mid, end = pos + out*rank, pos + rank*(out+rest)
                u = (delta[pos:mid] + self.net.anchor[pos:mid]).reshape(out, rank)
                v = (delta[mid:end] + self.net.anchor[mid:end]).reshape(rank, rest)
                self.factors.append((u, v))
                weights[start:start+n] += (u @ v).ravel()
                pos = end
        return weights

    def backward(self, grad):
        parts = []
        factors = iter(self.factors)
        for t in self.targets:
            start = t["export_offset"]
            g = grad[start:start+t["numel"]]
            if t["mode"] == "full":
                parts.append(g)
            else:
                u, v = next(factors)
                g = g.reshape(u.shape[0], v.shape[1])
                parts.extend(((g @ v.T).ravel(), (u.T @ g).ravel()))
        return [grad, *self.net.backward(np.concatenate(parts))]


class FilmBranch:
    """Both widths share Full weights and one conditioner."""
    def __init__(self, base, conditioner, layout):
        self.base = base
        self.net = conditioner
        self.lite = []
        self.gamma = []
        self.beta = []
        offset = 0
        for name, shape in layout:
            length = int(np.prod(shape))
            ix = np.arange(offset, offset + length).reshape(shape)
            self.lite.append((ix[:3, :3] if len(shape) == 3 else ix[:3]).ravel())
            if "._layers." in name and name.endswith(("_conv.weight", "_input_mixer.weight", "_conv.bias")):
                layer = int(name.split("._layers.")[1].split(".")[0])
                slots = (layer*8 + np.arange(shape[0]))*2
                self.gamma.append((ix.ravel(), np.repeat(slots, length//shape[0])))
                if name.endswith("_conv.bias"):
                    self.beta.append((ix.ravel(), slots+1))
            offset += length
        self.lite = np.concatenate(self.lite)

    def forward(self, controls):
        self.coeff = self.net.forward(controls)
        w = self.base.copy()
        for ix, slot in self.gamma:
            w[ix] *= 1 + self.coeff[slot]
        for ix, slot in self.beta:
            w[ix] += self.coeff[slot]
        return w[self.lite], w

    def backward(self, small, full):
        g = full.copy()
        g[self.lite] += small
        coeff = np.zeros_like(self.coeff)
        base = g.copy()
        for ix, slot in self.gamma:
            np.add.at(coeff, slot, g[ix]*self.base[ix])
            base[ix] *= 1+self.coeff[slot]
        for ix, slot in self.beta:
            np.add.at(coeff, slot, g[ix])
        return [base, *self.net.backward(coeff)]
