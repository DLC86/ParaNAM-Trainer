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


def _baseline_path():
    filename = {"win32": "paranam_fast_cpu.dll", "darwin": "libparanam_fast_cpu.dylib"}.get(
        sys.platform, "libparanam_fast_cpu.so")
    return Path(__file__).with_name(filename)


def _isa_path(isa):
    baseline = _baseline_path()
    if isa == "baseline":
        return baseline
    if isa in ("avx512", "sve", "sve2") and _isa_supported(isa):
        variant = baseline.with_name(baseline.stem+"_"+isa+baseline.suffix)
        if variant.is_file():
            return variant
    return None


def _cpugrad_path():
    """The cpugrad DSO, which exports the same a2_*/mrstft_*/adam_update
    CPU symbols as the legacy Fast CPU library (see gpugrad_model)."""
    override = os.environ.get("PARANAM_CPUGRAD_LIBRARY")
    if override:
        return Path(override)
    filename = {"win32": "paranam_cpugrad.dll",
                "darwin": "libparanam_cpugrad.dylib"}.get(
                    sys.platform, "libparanam_cpugrad.so")
    return Path(__file__).with_name(filename)


def library_path():
    """Resolve the CPU training DSO.

    Order: explicit legacy override, an installed legacy ISA variant or
    baseline, then the cpugrad DSO. The cpugrad engine is the shipped
    CPU backend, so a bundle without the legacy library must still find
    it here -- every legacy-class caller (Kernel/Spectral/Adam/hardware
    calibration) works against its compatible CPU symbols. When neither
    is installed the cpugrad path is returned so the load error names
    the engine that is actually required, not the retired library.
    """
    override = os.environ.get("PARANAM_FAST_CPU_LIBRARY")
    if override:
        return Path(override)
    legacy = _isa_path(os.environ.get("PARANAM_FAST_CPU_ISA", "baseline").lower())
    if legacy is not None and legacy.is_file():
        return legacy
    from .gpugrad_model import cpu_library_path
    return cpu_library_path()


def calibrate_native_isa(channels, frames, scales, activation, deterministic=False):
    """Select an installed ISA by measured full forward/backward, not CPUID alone.

    Only called by a CPU training worker before allocating its training kernels.
    The representative batch is synthetic and cannot modify model/Adam state.
    """
    choice = os.environ.get("PARANAM_FAST_CPU_ISA", "auto").lower()
    if os.environ.get("PARANAM_FAST_CPU_LIBRARY") or deterministic:
        if deterministic and not os.environ.get("PARANAM_FAST_CPU_LIBRARY"):
            os.environ["PARANAM_FAST_CPU_ISA"] = "baseline"
            os.environ["PARANAM_FAST_CPU_AMX"] = "0"
        return native_isa(), {}
    baseline = _isa_path("baseline")
    candidates = [(isa, _isa_path(isa)) for isa in ("avx512", "sve2", "sve")
                  if choice == "auto" or choice == isa]
    candidates = [(isa, path) for isa, path in candidates if path is not None]
    amx = os.environ.get("PARANAM_FAST_CPU_AMX") == "1"
    if not baseline.is_file() or (not candidates and not amx):
        return native_isa(), {}
    from . import native_autotune as tune
    if not tune.enabled():
        # Prefer an installed, CPUID-compatible native implementation.
        # Do not enable reduced-precision AMX solely from feature detection.
        selected = candidates[0][0] if candidates else "baseline"
        os.environ["PARANAM_FAST_CPU_ISA"] = selected
        os.environ["PARANAM_FAST_CPU_AMX"] = "0"
        return native_isa(), {}
    key=[channels,frames,scales,activation,choice,amx,tune.binary_identity(baseline),
         [(isa,tune.binary_identity(path)) for isa,path in candidates]]
    rng = np.random.default_rng(952701)
    frames = min(frames, 8192)
    fixtures = []
    previous_amx = os.environ.get("PARANAM_FAST_CPU_AMX")
    os.environ["PARANAM_FAST_CPU_AMX"] = "0"
    try:
        for c, scale in zip(channels, scales):
            k = Kernel(c, frames, scale, activation, library=baseline)
            w = rng.normal(0, .025, k.count).astype(np.float32)
            x = rng.normal(0, .15, frames+6346).astype(np.float32)
            e = rng.normal(0, .01, frames).astype(np.float32)
            y = k.forward(w,x)
            g = k.backward(e)
            fixtures.append((c, scale, w, x, e, y, g))
        def trial(path, use_amx=False):
            os.environ["PARANAM_FAST_CPU_AMX"] = "1" if use_amx else "0"
            kernels = [Kernel(c, frames, scale, activation, library=path)
                       for c, scale, *_ in fixtures]
            for k, (_, _, w, x, e, y, g) in zip(kernels, fixtures):
                output, gradient = k.forward(w,x), k.backward(e)
                if any(not np.isfinite(a).all() or
                       np.linalg.norm(a-b) > 2e-4*max(np.linalg.norm(b), 1e-12)
                       for a,b in ((output,y),(gradient,g))):
                    raise RuntimeError("native forward/backward differs from FP32 reference")
            def call():
                for k, (_, _, w, x, e, _, _) in zip(kernels, fixtures):
                    k.forward(w,x)
                    k.backward(e)
                # Forward and backward were already checked against FP32 above.
                return np.array([1.],np.float32)
            return tune.measure(call)
        paths=dict(candidates)
        paths["baseline"]=baseline
        selected,times=tune.choose("cpu-isa-base",key,"baseline",[isa for isa,_ in candidates],
            lambda isa:trial(paths[isa]),cache=tune.enabled())
        stable_amx=False
        if amx:
            try:
                os.environ["PARANAM_FAST_CPU_AMX"] = "1"
                lib = ctypes.CDLL(str(_isa_path(selected).resolve()))
                if not hasattr(lib, "paranam_amx_outer"):
                    raise RuntimeError("AMX kernel unavailable in this build")
                outer = lib.paranam_amx_outer
                outer.argtypes = [ctypes.c_void_p]*3+[ctypes.c_size_t,ctypes.c_int,ctypes.c_int]
                outer.restype = ctypes.c_int
                rows = rng.normal(.5,.2,(257,8)).astype(np.float32)
                cols = rng.normal(.5,.2,(257,8)).astype(np.float32)
                result = np.zeros((8,8),np.float32)
                if not outer(rows.ctypes.data,cols.ctypes.data,result.ctypes.data,257,8,8):
                    raise RuntimeError("CPU or OS does not enable AMX")
                np.testing.assert_allclose(result, cols.T@rows, rtol=2e-5, atol=2e-5)
                selected_amx,amx_times=tune.choose("cpu-amx",key+[selected],False,[True],
                    lambda use:trial(paths[selected],use),cache=tune.enabled())
                times.update({"amx" if k else selected:v for k,v in amx_times.items()})
                stable_amx=selected_amx
            except (OSError, RuntimeError, MemoryError, AssertionError) as error:
                print(f"Fast CPU AMX rejected: {error}", flush=True)
        amx=stable_amx
        os.environ["PARANAM_FAST_CPU_ISA"] = selected
        return selected, {k: round(v*1000,3) for k,v in times.items()}
    finally:
        if previous_amx is None:
            os.environ.pop("PARANAM_FAST_CPU_AMX", None)
        else:
            os.environ["PARANAM_FAST_CPU_AMX"] = "1" if amx else "0"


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
