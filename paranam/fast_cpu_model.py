"""A2 forward/backward and control conditioning. No torch dependency."""
import ctypes
import os
from pathlib import Path
import sys

import numpy as np


def _isa_supported(isa):
    """Check OS support, not just processor marketing names, before dlopen."""
    import platform
    machine = platform.machine().lower()
    if isa == "avx512" and machine in ("x86_64","amd64"):
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as features
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__ as features
        return all(features.get(f, False) for f in
                   ("AVX2","FMA3","AVX512F","AVX512DQ","AVX512BW","AVX512VL","AVX512CD"))
    if isa in ("sve","sve2") and machine in ("aarch64","arm64") and sys.platform.startswith("linux"):
        try:
            aux = ctypes.CDLL(None).getauxval
            aux.argtypes, aux.restype = [ctypes.c_ulong], ctypes.c_ulong
            # Linux arm64 asm/hwcap.h: HWCAP_SVE (22), HWCAP2_SVE2 (1).
            return bool(aux(16) & (1<<22)) and (isa == "sve" or bool(aux(26) & (1<<1)))
        except (OSError, AttributeError):
            return False
    return False


def library_path():
    """The only supported CPU engine is PNAM-Engine / cpugrad."""
    from .gpugrad_model import cpu_library_path
    return cpu_library_path()


def native_isa():
    path = library_path()
    return next((isa for isa in ("avx512","sve2","sve") if path.stem.endswith("_"+isa)), "baseline")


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
    def __init__(self, channels, frames, scale, activation="LeakyReLU", *, library=None):
        self.frames = frames
        self.lib = lib = ctypes.CDLL(str((library or library_path()).resolve()))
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
        if hasattr(lib, "a2_mse"):
            lib.a2_mse.argtypes = [handle, array, array, array, ctypes.c_float, array]
            lib.a2_mse.restype = ctypes.c_int
        if activation not in ("LeakyReLU", "Fasttanh"):
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        if activation == "Fasttanh":
            if not hasattr(lib, "a2_create_activation"):
                raise RuntimeError("The Fast CPU library must be rebuilt for FastTanh")
            lib.a2_create_activation.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
            lib.a2_create_activation.restype = handle
            self.handle = lib.a2_create_activation(channels, frames, scale, 1)
        else:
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


    def mse(self, w, x, target, multiplier=1.):
        """Forward, MSE derivative, backward in one native call, if available."""
        w, x, target = [np.ascontiguousarray(v, np.float32) for v in (w, x, target)]
        if w.shape != (self.count,) or x.shape != (self.frames+6346,) or target.shape != (self.frames,):
            raise ValueError("Invalid A2 MSE shapes")
        factor = 2*multiplier/self.frames
        if not hasattr(self.lib, "a2_mse"):
            return self.backward((self.forward(w,x)-target)*factor)
        grad = np.empty(self.count, np.float32)
        if self.lib.a2_mse(self.handle, w, x, target, factor, grad):
            raise RuntimeError("Native A2 MSE step failed")
        return grad


def has_native_mrstft():
    """False for a missing library or one built before the native MRSTFT."""
    path = library_path()
    if not path.is_file():
        return False
    try:
        return hasattr(ctypes.CDLL(str(path.resolve())), "mrstft_create")
    except OSError:
        return False


class SpectralCache:
    """Bounded, per-training-member cache shared by native FFT states."""
    def __init__(self, budget):
        self.handle = None
        self.lib = lib = ctypes.CDLL(str(library_path().resolve()))
        if budget <= 0 or not hasattr(lib, "mrstft_cache_create"):
            return
        lib.mrstft_cache_create.argtypes = [ctypes.c_size_t]
        lib.mrstft_cache_create.restype = ctypes.c_void_p
        lib.mrstft_cache_destroy.argtypes = [ctypes.c_void_p]
        lib.mrstft_cache_destroy.restype = None
        lib.mrstft_set_cache.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.mrstft_set_cache.restype = None
        lib.mrstft_cache_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.mrstft_cache_stats.restype = None
        self.handle = lib.mrstft_cache_create(budget)

    def attach(self, spectral):
        if self.handle:
            self.lib.mrstft_set_cache(spectral.handle, self.handle)

    def stats(self):
        if not self.handle:
            return dict(hits=0, misses=0, bytes=0, entries=0)
        out = (ctypes.c_size_t * 4)()
        self.lib.mrstft_cache_stats(self.handle, out)
        return dict(zip(("hits", "misses", "bytes", "entries"), out))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.mrstft_cache_destroy(self.handle)


def spectral_cache_budget():
    """Conservative RAM budget; zero disables, an explicit MB override is diagnostic."""
    override = os.environ.get("PARANAM_FAST_CPU_MRSTFT_CACHE_MB")
    if override is not None:
        return int(max(0, min(4096, float(override)))) << 20
    try:
        import psutil
        return min(512 << 20, psutil.virtual_memory().available // 8)
    except (ImportError, OSError):
        return 64 << 20


class Spectral:
    """One window's native MRSTFT state; see mrstft_* in engine.cpp.

    fast selects PFFFT (float32 SIMD) instead of AudioFFT (double precision).
    """
    RESOLUTIONS = 3

    def __init__(self, samples, fast=False, floor_dbfs=-300.0, cache=None, residual=False):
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
        if floor_dbfs > -300.0:
            if not hasattr(lib, "mrstft_create_floor"):
                raise RuntimeError("The Fast CPU library must be rebuilt for the MRSTFT soft floor")
            lib.mrstft_create_floor.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
            lib.mrstft_create_floor.restype = handle
            self.handle = lib.mrstft_create_floor(samples, int(fast), floor_dbfs)
        else:
            self.handle = lib.mrstft_create(samples, int(fast))
        if not self.handle:
            raise RuntimeError("Could not allocate the native MRSTFT state")
        self.residual = False
        if residual and hasattr(lib, "mrstft_enable_residual"):
            lib.mrstft_enable_residual.argtypes = [handle]
            lib.mrstft_enable_residual.restype = ctypes.c_int
            self.residual = lib.mrstft_enable_residual(self.handle) == 0
        # Spectrum elements per window and resolution, for the batch mean.
        self.counts = np.array([lib.mrstft_count(self.handle, r) for r in range(self.RESOLUTIONS)], np.float64)
        if cache is not None:
            cache.attach(self)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.mrstft_destroy(self.handle)

    def forward(self, pred, target):
        """Keep this window's spectra; return its error and target energy per resolution."""
        pred, target = [np.ascontiguousarray(v, np.float32) for v in (pred, target)]
        if pred.shape != (self.samples,) or target.shape != (self.samples,):
            raise ValueError("Invalid native MRSTFT window shape")
        sums = np.empty(2*self.RESOLUTIONS, np.float64)
        if self.lib.mrstft_forward(self.handle, pred, target, sums):
            raise RuntimeError("Native MRSTFT forward failed")
        return sums

    def backward(self, norms, sizes, grad):
        """Add the gradient (not yet averaged over resolutions) into grad."""
        if self.lib.mrstft_backward(self.handle, norms, sizes, grad):
            raise RuntimeError("Native MRSTFT backward failed")


def hidden_slope(activation):
    """Legacy slope or negative fixed-activation ID for the native ABI.

    Unknown activations are refused rather than substituted.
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
        value = .01 if slope is None else float(slope)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid LeakyReLU slope: {value}")
        return value
    if slope is None and name in ("SiLU", "Softplus", "GELU", "Tanh", "Fasttanh", "Mish", "ELU", "Sine"):
        return -1. - ("SiLU", "Softplus", "GELU", "Tanh", "Fasttanh", "Mish", "ELU", "Sine").index(name)
    # Keep the native worker independent of the torch-backed nam package.
    LEARNABLE_ACTIVATIONS = ("LearnablePReLU", "ParametricSwish", "ParametricSoftplus", "AdaptiveTanh", "Rational", "Spline")
    if slope is None and name in LEARNABLE_ACTIVATIONS:
        return -9. - LEARNABLE_ACTIVATIONS.index(name)
    raise ValueError(f"Fast CPU does not support the hypernetwork activation {activation!r}")


def learned_count(code):
    return (1, 1, 1, 2, 3, 5)[int(-code)-9] if code <= -9 else 0


def learned_activation(x, code, p):
    """Value, input derivative, and coefficient derivatives (one row per coefficient)."""
    sig = lambda t: np.exp(-np.logaddexp(0, -t))
    if code == -9:
        return np.where(x>0,x,p[0]*x), np.where(x>0,1,p[0]), np.array([np.where(x>0,0,x)])
    if code in (-10,-11,-12):
        raw = p[1] if code == -12 else p[0]
        b, db = .1+np.logaddexp(0,raw), sig(raw)
        if code == -10:
            q = sig(b*x)
            return x*q, q+b*x*q*(1-q), np.array([x*x*q*(1-q)*db])
        if code == -11:
            y = np.logaddexp(0,b*x)/b
            q = sig(b*x)
            return y,q,np.array([(x*q-y)*db/b])
        t = np.tanh(b*x)
        return p[0]*t,p[0]*b*(1-t*t),np.array([t,p[0]*x*(1-t*t)*db])
    if code == -13:
        d=1+abs(p[2])*x*x
        y=(p[0]*x+p[1])/d
        return y,(p[0]-y*2*abs(p[2])*x)/d,np.array([x/d,1/d,-y*np.sign(p[2])*x*x/d])
    if code == -14:
        v=x[None,:]-np.arange(-2,3,dtype=x.dtype)[:,None]
        h=np.maximum(v,0)
        return x+p@h,1+p@(v>0),h
    raise ValueError(f"Unknown learned activation code {code}")


def conditioner_activation(x, code):
    """Value and derivative from preactivation, matching the native conditioner ABI."""
    if code >= 0:
        return np.where(x > 0, x, code*x), np.where(x > 0, 1, code).astype(x.dtype)
    sig = lambda t: np.exp(-np.logaddexp(0, -t))
    if code == -1:
        s = sig(x)
        return x*s, s + x*s*(1-s)
    if code == -2:
        return np.logaddexp(0, x), sig(x)
    if code == -3:
        t = np.tanh(.7978845608028654*(x+.044715*x*x*x))
        return .5*x*(1+t), .5*(1+t+x*(1-t*t)*.7978845608028654*(1+3*.044715*x*x))
    if code == -4:
        t = np.tanh(x)
        return t, 1-t*t
    if code == -5:
        ax, x2 = np.abs(x), x*x
        a,b,c,e,f = 2.45550750702956,.893229853513558,.821226666969744,2.44506634652299,.814642734961073
        p = a+a*ax+(b+c*ax)*x2
        g = ax+f*x2
        d = e+(e+x2)*g
        dn = a+2*a*ax+3*b*x2+4*c*x2*ax
        xdd = 2*x2*g+(e+x2)*(ax+2*f*x2)
        return x*p/d, (dn*d-p*xdd)/(d*d)
    if code == -6:
        t = np.tanh(np.logaddexp(0,x))
        return x*t, t+x*(1-t*t)*sig(x)
    if code == -7:
        n = np.minimum(x,0)
        return np.where(x>0,x,np.expm1(n)), np.exp(n)
    if code == -8:
        return np.sin(x), np.cos(x)
    raise ValueError(f"Unknown conditioner activation code {code}")


class Conditioner:
    """Linear readout MLP with selectable hidden activation in PNAM tensor order."""
    def __init__(self, state, shapes, slope=0.):
        self.slope = np.float32(slope)
        self.params = []
        start = 0
        for shape in shapes:
            end = start + int(np.prod(shape))
            self.params.append(state[start:end].reshape(shape))
            start = end
        self.anchor = state[start:]
        self._bind_layers()

    @classmethod
    def from_views(cls, params, anchor, slope=0.):
        """Use the native layout's zero-copy tensors, without Python offsets."""
        net = cls.__new__(cls)
        net.slope = np.float32(slope)
        net.params = list(params)
        net.anchor = anchor
        net._bind_layers()
        return net

    def _bind_layers(self):
        self.layers = []
        widths = []
        cursor = 0
        while cursor < len(self.params):
            w, b = self.params[cursor:cursor+2]
            if w.ndim != 2 or b.shape != (w.shape[0],) or (widths and w.shape[1] != widths[-1]):
                raise ValueError("Invalid conditioner weight/bias shapes")
            if not widths:
                widths.append(w.shape[1])
            widths.append(w.shape[0])
            index = cursor
            cursor += 2
            coeff = None
            if cursor < len(self.params) and learned_count(self.slope):
                coeff = cursor
                if self.params[cursor].shape != (learned_count(self.slope),):
                    raise ValueError("Invalid learned activation coefficient shape")
                cursor += 1
            self.layers.append((index, coeff))
        self.widths = np.asarray(widths, np.int32)

    def forward(self, controls):
        x = controls
        self.inputs = []
        self.derivatives = []
        self.coefficient_derivatives = []
        for l, (i, coeff) in enumerate(self.layers):
            self.inputs.append(x)
            x = self.params[i] @ x + self.params[i + 1]
            if l + 1 < len(self.layers):
                if coeff is None:
                    x, derivative = conditioner_activation(x, self.slope)
                    cd = None
                else:
                    x, derivative, cd = learned_activation(x, self.slope, self.params[coeff])
                self.derivatives.append(derivative)
                self.coefficient_derivatives.append(cd)
        return x

    def backward(self, gradient):
        gradients = [None] * len(self.params)
        for l in reversed(range(len(self.layers))):
            i, coeff = self.layers[l]
            if l + 1 < len(self.layers):
                if coeff is not None:
                    gradients[coeff] = self.coefficient_derivatives[l] @ gradient
                gradient = gradient * self.derivatives[l]
            gradients[i:i + 2] = [np.outer(gradient, self.inputs[l]), gradient]
            if l:
                gradient = self.params[i].T @ gradient
        return gradients


class HyperBranch:
    """Adds the conditioner's deltas to the base weights: full targets directly, low-rank ones as u @ v.

    The targets are gathered once into index arrays, so each step runs a few whole-array operations (low-rank
    targets of one shape as one stacked matmul) instead of a Python loop over every target. Each weight still
    gets the same float32 operations as one target at a time, so the results are bit for bit the same.
    """

    def __init__(self, base, conditioner, targets):
        self.base = base
        self.net = conditioner
        self.targets = targets
        full_export, full_delta, groups = [], [], {}
        pos = 0
        for t in targets:
            start, n = t["export_offset"], t["numel"]
            if t["mode"] == "full":
                full_export.append(np.arange(start, start + n))
                full_delta.append(np.arange(pos, pos + n))
                pos += n
            else:
                out, rank, rest = t["out_features"], t["rank"], t["rest_features"]
                if out * rest != n:
                    raise ValueError("Low-rank target size differs from its factors")
                mid, end = pos + out*rank, pos + rank*(out+rest)
                group = groups.setdefault((out, rank, rest), ([], [], []))
                group[0].append(np.arange(pos, mid))
                group[1].append(np.arange(mid, end))
                group[2].append(np.arange(start, start + n))
                pos = end
        if pos != self.net.anchor.size:
            raise ValueError("Hypernetwork targets do not cover its output")
        join = lambda parts: np.concatenate(parts) if parts else np.zeros(0, np.intp)
        self._full = (join(full_export), join(full_delta))
        self._groups = [(shape, np.stack(u), np.stack(v), np.stack(e)) for shape, (u, v, e) in groups.items()]
        covered = np.concatenate([self._full[1]] + [np.concatenate((u.ravel(), v.ravel()))
                                                    for _, u, v, _ in self._groups])
        if not np.array_equal(np.sort(covered), np.arange(pos)):
            raise ValueError("Hypernetwork targets overlap")
        exports = np.concatenate([self._full[0]] + [e.ravel() for *_, e in self._groups])
        if np.unique(exports).size != exports.size:
            raise ValueError("Hypernetwork targets share base weights")

    @classmethod
    def from_maps(cls, base, conditioner, mapping):
        """Use the C++-validated target layout; no Python target expansion."""
        branch = cls.__new__(cls)
        branch.base, branch.net = base, conditioner
        branch.targets = mapping["targets"]
        view = lambda values: np.asarray(values, np.intp)
        branch._full = (view(mapping["full_export"]), view(mapping["full_delta"]))
        branch._groups = [(tuple(g["shape"]), view(g["u"]), view(g["v"]), view(g["export"]))
                          for g in mapping["groups"]]
        return branch

    def forward(self, controls):
        weights = self.base.copy()
        delta = self.net.forward(controls)
        export, positions = self._full
        weights[export] += delta[positions]
        anchored = delta + self.net.anchor
        self.factors = []
        for (out, rank, rest), u_index, v_index, export in self._groups:
            u = anchored[u_index].reshape(-1, out, rank)
            v = anchored[v_index].reshape(-1, rank, rest)
            self.factors.append((u, v))
            weights[export] += (u @ v).reshape(len(export), -1)
        return weights

    def backward(self, grad):
        delta = np.empty(self.net.anchor.size, grad.dtype)
        export, positions = self._full
        delta[positions] = grad[export]
        for ((out, rank, rest), u_index, v_index, export), (u, v) in zip(self._groups, self.factors):
            g = grad[export].reshape(-1, out, rest)
            delta[u_index] = (g @ v.transpose(0, 2, 1)).reshape(len(export), -1)
            delta[v_index] = (u.transpose(0, 2, 1) @ g).reshape(len(export), -1)
        return [grad, *self.net.backward(delta)]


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

    @classmethod
    def from_maps(cls, base, conditioner, mapping):
        """Use the native Full/Lite prefix and coefficient slot mappings."""
        branch = cls.__new__(cls)
        branch.base, branch.net = base, conditioner
        branch.lite = np.asarray(mapping["lite"], np.intp)
        branch.gamma = [(np.asarray(i, np.intp), np.asarray(s, np.intp)) for i, s in mapping["gamma"]]
        branch.beta = [(np.asarray(i, np.intp), np.asarray(s, np.intp)) for i, s in mapping["beta"]]
        return branch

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
