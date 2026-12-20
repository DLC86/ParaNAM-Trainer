"""Prototype: the HyperA2 conditioner of one A2 width on the Vulkan GPU, compared with the NumPy HyperBranch."""
import ctypes
import hashlib
import os

import numpy as np

from .vulkan_model import (_library, prepare_resident_spectra, enable_batch_uploads, prefetch_batch_uploads,
                           resident_sample_count, upload_resident_audio, resident_audio_dtype, resident_audio_budget,
                           native_kernel_config)

NONE = 0xFFFFFFFF


def tables(branch):
    """The shader's per-weight (forward) and per-delta (backward) tables of a HyperBranch."""
    base, outputs = branch.base.size, branch.net.anchor.size
    fwd = np.tile(np.array([NONE, 0, 0, 0], np.uint32), (base, 1))
    bwd = np.tile(np.array([0, 0, NONE, 0, 0], np.uint32), (outputs, 1))
    pos = 0
    for t in branch.targets:
        start, n = t["export_offset"], t["numel"]
        if t["mode"] == "full":
            fwd[start:start + n, 0] = np.arange(pos, pos + n)
            bwd[pos:pos + n, 0] = np.arange(start, start + n)
            bwd[pos:pos + n, 4] = 1
            pos += n
            continue
        out, rank, rest = t["out_features"], t["rank"], t["rest_features"]
        u, v = pos, pos + out*rank
        i, j = (a.ravel() for a in np.meshgrid(np.arange(out), np.arange(rest), indexing="ij"))
        fwd[start:start + n] = np.stack((u + i*rank, v + j, np.full(n, rank), np.full(n, rest)), axis=1)
        i, r = (a.ravel() for a in np.meshgrid(np.arange(out), np.arange(rank), indexing="ij"))
        bwd[u:v] = np.stack((start + i*rest, np.ones_like(i), v + r*rest, np.ones_like(i), np.full(i.size, rest)), axis=1)
        r, j = (a.ravel() for a in np.meshgrid(np.arange(rank), np.arange(rest), indexing="ij"))
        bwd[v:v + rank*rest] = np.stack((start + j, np.full(j.size, rest), u + r, np.full(j.size, rank),
                                         np.full(j.size, out)), axis=1)
        pos = v + rank*rest
    return fwd, bwd


class VulkanHyper:
    def __init__(self, branch, device=None, film=False):
        self.lib = lib = _library()
        if not hasattr(lib, "vk_hyper_create"):
            raise RuntimeError("The Vulkan library must be rebuilt for the conditioner")
        handle, floats = ctypes.c_void_p, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        uints = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
        lib.vk_hyper_create.argtypes = [ctypes.c_int]*3 + [np.ctypeslib.ndpointer(np.int32), ctypes.c_float,
                                        uints, uints, floats]
        lib.vk_hyper_create.restype = handle
        lib.vk_hyper_destroy.argtypes = [handle]
        lib.vk_hyper_destroy.restype = None
        lib.vk_hyper_set.argtypes = lib.vk_hyper_forward.argtypes = [handle, floats, floats]
        lib.vk_hyper_backward.argtypes = [handle, floats, floats]
        lib.vk_hyper_gpu_ms.argtypes = [handle, np.ctypeslib.ndpointer(np.float64)]
        lib.vk_hyper_gpu_ms.restype = None
        net = branch.net
        self.shapes = [p.shape for p in net.params]
        sizes = np.array([self.shapes[0][1]] + [s[0] for s in self.shapes[::2]], np.int32)
        self.count = branch.base.size
        self.size = sum(p.size for p in net.params)
        if film:
            if not hasattr(lib, "vk_film_create"):
                raise RuntimeError("Rebuild Vulkan library for FiLM")
            lib.vk_film_create.argtypes = lib.vk_hyper_create.argtypes
            lib.vk_film_create.restype = handle
            lib.vk_film_backward.argtypes = [handle, floats, floats, floats]
            lib.vk_film_backward.restype = ctypes.c_int
            fwd = np.full((self.count, 4), NONE, np.uint32)
            for ix, slot in branch.gamma:
                fwd[ix, 0] = slot
            for ix, slot in branch.beta:
                fwd[ix, 1] = slot
            bwd = np.zeros((net.anchor.size, 5), np.uint32)
        else:
            fwd, bwd = tables(branch)
        create = lib.vk_film_create if film else lib.vk_hyper_create
        self.film = film
        self.handle = create(-1 if device is None else device, self.count, len(sizes) - 1, sizes,
                                          float(net.slope), fwd, bwd, np.ascontiguousarray(net.anchor, np.float32))
        if not self.handle:
            raise RuntimeError(f"Vulkan conditioner unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        self.branch = branch
        self.update()

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_hyper_destroy(self.handle)

    def _check(self, status):
        if status:
            raise RuntimeError(f"Vulkan conditioner failed: {self.lib.vk_a2_error().decode(errors='replace')}")

    def update(self):
        """Upload the branch's current parameters and base weights."""
        params = np.concatenate([p.ravel() for p in self.branch.net.params]).astype(np.float32)
        self._check(self.lib.vk_hyper_set(self.handle, params, np.ascontiguousarray(self.branch.base, np.float32)))

    def forward(self, controls):
        weights = np.empty(self.count, np.float32)
        self._check(self.lib.vk_hyper_forward(self.handle, np.ascontiguousarray(controls, np.float32), weights))
        return weights

    def backward(self, gradient):
        """As HyperBranch.backward: [base gradient, then each conditioner tensor's]."""
        flat = np.empty(self.size, np.float32)
        if self.film:
            base = np.empty(self.count, np.float32)
            self._check(self.lib.vk_film_backward(self.handle, np.ascontiguousarray(gradient, np.float32), base, flat))
        else:
            base = gradient
            self._check(self.lib.vk_hyper_backward(self.handle, np.ascontiguousarray(gradient, np.float32), flat))
        parts, at = [], 0
        for shape in self.shapes:
            n = int(np.prod(shape))
            parts.append(flat[at:at + n].reshape(shape))
            at += n
        return [base, *parts]

    def gpu_ms(self):
        out = np.zeros(2)
        self.lib.vk_hyper_gpu_ms(self.handle, out)
        return out



class VulkanFilm:
    """Shared FiLM MLP and weight modulation on one device; merge the
    already-reduced Lite and Full acoustic gradients before differentiation.
    Adam remains on the host, with exactly the original parameter layout."""
    def __init__(self, branch, device=None):
        self.branch = branch
        self.engine = VulkanHyper(branch, device, film=True)

    def calibrate(self, controls, *, force=False):
        """Check CPU/GPU equivalence and avoid an overhead regression on small MLPs."""
        import time
        from statistics import median
        rng = np.random.default_rng(726)
        ref = self.branch.forward(controls)
        grads = [rng.normal(0,.01,w.shape).astype(np.float32) for w in ref]
        expected = self.branch.backward(*grads)
        trial = self.forward(controls)
        actual = self.backward(*grads)
        for a,b in zip([*trial,*actual],[*ref,*expected]):
            if not np.isfinite(a).all() or np.linalg.norm(a-b)>2e-4*max(np.linalg.norm(b),1e-12):
                print("Vulkan FiLM calibration: gradient mismatch; using CPU",flush=True)
                return False
        def timing(forward,backward):
            values=[]
            for _ in range(3):
                start=time.perf_counter()
                forward(controls); backward(*grads)
                values.append(time.perf_counter()-start)
            return median(values)
        cpu=timing(self.branch.forward,self.branch.backward)
        gpu=timing(self.forward,self.backward)
        chosen=force or gpu<cpu*.95
        print(f"Vulkan FiLM calibration: CPU {cpu*1000:.3f} ms; GPU {gpu*1000:.3f} ms; "
              f"{'GPU' if chosen else 'CPU'} selected",flush=True)
        return chosen

    def forward(self, controls):
        self.engine.update()
        full = self.engine.forward(controls)
        return full[self.branch.lite], full

    def backward(self, small, full):
        g = full.copy()
        g[self.branch.lite] += small
        return self.engine.backward(g)


def _declare(lib):
    if not hasattr(lib, "vk_a2_hyper_step_data"):
        raise RuntimeError("The Vulkan library must be rebuilt for the conditioner")
    handle, floats = ctypes.c_void_p, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    uints = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
    lib.vk_a2_create_hyper.argtypes = [ctypes.c_int]*4 + [ctypes.c_float, ctypes.c_int, ctypes.c_float] + [
        ctypes.c_int]*2 + [np.ctypeslib.ndpointer(np.int32), ctypes.c_float, uints, uints, floats, ctypes.c_uint64]
    lib.vk_a2_set_data.argtypes = [handle, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"), ctypes.c_uint64]
    lib.vk_a2_hyper_step_data.argtypes = [handle, floats, floats, uints, floats, ctypes.POINTER(ctypes.c_double)]
    lib.vk_a2_create_hyper.restype = handle
    lib.vk_a2_hyper_state_size.argtypes = [handle]
    lib.vk_a2_hyper_state_size.restype = ctypes.c_size_t
    lib.vk_a2_hyper_upload.argtypes = [handle, floats]
    lib.vk_a2_hyper_flush.argtypes = [handle, floats, floats]
    lib.vk_a2_hyper_step.argtypes = [handle, floats, floats, floats, floats, floats, ctypes.POINTER(ctypes.c_double)]
    if hasattr(lib, "vk_a2_hyper_training_ms"):
        lib.vk_a2_hyper_training_ms.argtypes = [handle, ctypes.c_int]
        lib.vk_a2_hyper_training_ms.restype = ctypes.c_double
    if hasattr(lib, "vk_a2_hyper_waveform"):
        lib.vk_a2_hyper_waveform.argtypes = [handle, floats, floats, handle, handle, handle, floats,
                                             floats, ctypes.POINTER(ctypes.c_double)]
        lib.vk_a2_hyper_waveform_ms.argtypes = [handle, ctypes.c_int]
        lib.vk_a2_hyper_waveform_ms.restype = ctypes.c_double
    if hasattr(lib, "vk_a2_create_split_hyper"):
        lib.vk_a2_create_split_hyper.argtypes = [ctypes.c_int]*5 + [ctypes.c_float, ctypes.c_int, ctypes.c_float] + [
            ctypes.c_int]*2 + [np.ctypeslib.ndpointer(np.int32), ctypes.c_float, uints, uints, floats, ctypes.c_uint64]
        lib.vk_a2_create_split_hyper.restype = handle
        if hasattr(lib, "vk_a2_create_shared_hyper"):
            lib.vk_a2_create_shared_hyper.argtypes = [handle] + lib.vk_a2_create_split_hyper.argtypes
            lib.vk_a2_create_shared_hyper.restype = handle
        lib.vk_a2_hyper_partials.argtypes = [handle, floats, floats, handle, handle, handle, floats, floats]
        lib.vk_a2_hyper_finish.argtypes = [handle, floats, floats]
        lib.vk_a2_hyper_global.argtypes = [handle, floats, ctypes.POINTER(ctypes.c_double)]


class VulkanHyperEngine:
    """One width's training-step engine with its conditioner and Adam state on the device."""

    def __init__(self, engine_args, branch, data=None, peer=None):
        channels, frames, batch, scale, device, fast_tanh, floor_dbfs, *whole = engine_args
        self.lib = lib = _library()
        _declare(lib)
        net = branch.net
        sizes = np.array([net.params[0].shape[1]] + [p.shape[0] for p in net.params[::2]], np.int32)
        fwd, bwd = tables(branch)
        tail = (scale, fast_tanh, floor_dbfs, branch.base.size, len(sizes) - 1, sizes, float(net.slope),
                fwd, bwd, np.ascontiguousarray(net.anchor, np.float32), resident_sample_count(lib, data))
        if peer is not None:
            if not hasattr(lib, "vk_a2_create_shared_hyper"):
                raise RuntimeError("Rebuild Vulkan library for shared resident audio")
            self.handle = lib.vk_a2_create_shared_hyper(peer.handle, device, channels, frames, batch,
                                                        whole[0] if whole else batch, *tail)
        elif whole:
            if not hasattr(lib, "vk_a2_create_split_hyper"):
                raise RuntimeError("Rebuild Vulkan library for split conditioner")
            self.handle = lib.vk_a2_create_split_hyper(device, channels, frames, batch, whole[0], *tail)
        else:
            self.handle = lib.vk_a2_create_hyper(device, channels, frames, batch, *tail)
        self.total, self.count = whole[0] if whole else batch, branch.base.size
        if not self.handle:
            raise RuntimeError(f"Vulkan conditioner unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        self.precision_flags = lib.vk_a2_precision_flags(self.handle)
        self.batch, self.frames = batch, frames
        self.residual_enabled = bool(hasattr(lib, "vk_a2_residual_enabled") and lib.vk_a2_residual_enabled(self.handle))
        self.spectral_data = data if self.residual_enabled else None
        self.state = np.zeros(lib.vk_a2_hyper_state_size(self.handle), np.float32)
        if data is not None and peer is None:
            self._check(upload_resident_audio(lib, self.handle, data))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_a2_destroy(self.handle)

    def _check(self, status):
        if status:
            raise RuntimeError(f"Vulkan conditioner failed: {self.lib.vk_a2_error().decode(errors='replace')}")

    def _views(self, params, moments):
        """(state slice, array) pairs; params/moments: the branch's [base, MLP tensors...]."""
        base, nparams = params[0].size, sum(p.size for p in params[1:])
        at = {"w": [0, base], "m": [base + nparams, 3*base + nparams], "v": [2*base + nparams, 3*base + 2*nparams]}
        for i, (p, (m, v)) in enumerate(zip(params, moments)):
            for key, value in (("w", p), ("m", m), ("v", v)):
                side = min(i, 1)
                start = at[key][side]
                at[key][side] += value.size
                yield slice(start, start + value.size), value

    def upload(self, params, moments):
        for where, value in self._views(params, moments):
            self.state[where] = value.ravel()
        self._check(self.lib.vk_a2_hyper_upload(self.handle, self.state))

    def flush(self, settings, params, moments):
        self._check(self.lib.vk_a2_hyper_flush(self.handle, settings, self.state))
        for where, value in self._views(params, moments):
            value[...] = self.state[where].reshape(value.shape)

    def step(self, settings, controls, inputs, targets, coefficients):
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_step(self.handle, settings, controls, inputs, targets, coefficients,
                                              ctypes.byref(squares)))
        return squares.value


    def waveform(self, settings, controls, inputs, targets, offsets, coefficients):
        def ptr(value):
            return None if value is None else value.ctypes.data
        gradient = np.empty(self.count, np.float32)
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_waveform(self.handle, settings, controls, ptr(inputs),
                                                  ptr(targets), ptr(offsets), coefficients, gradient,
                                                  ctypes.byref(squares)))
        return gradient if self.total != self.batch else squares.value

    def partials(self, settings, controls, inputs, targets, offsets, coefficients):
        sizes = np.zeros(3, np.uintp)
        self.lib.vk_a2_step_partial_sizes(self.handle, sizes)
        sizes = [int(n) for n in sizes]
        out = np.empty(self.batch * sum(sizes), np.float32)
        def ptr(value):
            return None if value is None else value.ctypes.data
        if offsets is not None:
            prepare_resident_spectra(self, offsets)
        self._check(self.lib.vk_a2_hyper_partials(self.handle, settings, controls, ptr(inputs), ptr(targets),
                                                   ptr(offsets), coefficients, out))
        bounds = np.cumsum([0] + [self.batch*n for n in sizes])
        return [out[a:b].reshape(self.batch, n) for a, b, n in zip(bounds, bounds[1:], sizes)]

    def finish(self, whole):
        flat = np.ascontiguousarray(np.concatenate([p.ravel() for p in whole]), np.float32)
        out = np.empty(self.count, np.float32)
        self._check(self.lib.vk_a2_hyper_finish(self.handle, flat, out))
        return out

    def global_gradient(self, gradient):
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_global(self.handle, gradient, ctypes.byref(squares)))
        return squares.value

    def step_data(self, settings, controls, offsets, coefficients):
        squares = ctypes.c_double()
        prepare_resident_spectra(self, offsets)
        self._check(self.lib.vk_a2_hyper_step_data(self.handle, settings, controls, offsets, coefficients,
                                                   ctypes.byref(squares)))
        return squares.value


def device_conditioner(pair, model, moments, optimizer, clip, floor_dbfs, captures=None):
    """The conditioner and Adam on the device, as far as it goes: with the training audio too (captures), without
    it, or not at all. Returns (DeviceConditioner or None, data offsets or None); each step down is a warning.
    """
    if captures is not None:
        try:
            for block, inputs, targets in audio_cache_candidates(captures, pair=pair):
                try:
                    conditioner = DeviceConditioner(pair, model, moments, optimizer, clip, floor_dbfs, block)
                    print_audio_cache(block, inputs, "GPU optimizer")
                    return conditioner, (inputs, targets)
                except (RuntimeError, MemoryError) as error:
                    print(f"WARNING: resident audio allocation failed ({error}); trying a smaller cache", flush=True)
        except (RuntimeError, MemoryError) as error:
            print(f"WARNING: resident audio cache unavailable ({error})", flush=True)
        print("WARNING: training audio stays in system memory", flush=True)
    try:
        return DeviceConditioner(pair, model, moments, optimizer, clip, floor_dbfs), None
    except (RuntimeError, MemoryError) as error:
        print(f"WARNING: hypernetwork and Adam stay on the CPU ({error})", flush=True)
        return None, None


def training_data(captures, max_samples=None, dtype=np.float32):
    """Deduplicate inputs, cache complete capture pairs up to a sample budget.
    Excluded captures have offset -1 and use the ordinary streaming path.
    """
    parts, seen, inputs, targets, at = [], {}, [], [], 0
    for x, y, *_ in captures:
        key = (x.size, hashlib.sha1(np.ascontiguousarray(x).data).digest())
        needed = (0 if key in seen else x.size) + y.size
        if max_samples is not None and at + needed > max_samples:
            inputs.append(-1)
            targets.append(-1)
            continue
        if key not in seen:
            seen[key] = at
            parts.append(x.astype(dtype))
            at += x.size
        inputs.append(seen[key])
        targets.append(at)
        parts.append(y.astype(dtype))
        at += y.size
    block = np.concatenate(parts) if parts else np.empty(0, dtype)
    return block, np.array(inputs, np.int64), np.array(targets, np.int64)


def audio_cache_candidates(captures, *, pair=None, max_bytes=None, dtype=None):
    """Start from the safe free-memory budget on the least available GPU,
    then halve on allocation errors. The diagnostic ceiling cannot bypass it."""
    dtype = np.dtype(dtype if dtype is not None else
                     resident_audio_dtype(pair) if pair is not None else np.float32)
    if pair is not None:
        safe = resident_audio_budget(pair)
        max_bytes = safe if max_bytes is None else min(safe, max_bytes)
    limit = os.environ.get("PARANAM_VULKAN_AUDIO_CACHE_MB")
    if limit is not None:
        try:
            cap = max(0, int(float(limit)*1024**2))
        except (ValueError, OverflowError):
            cap = 0
        max_bytes = cap if max_bytes is None else min(max_bytes, cap)
    budget = min((1 << 32)-1, max_bytes//dtype.itemsize) if max_bytes is not None else (1 << 32)-1
    for _ in range(8):
        if budget <= 0:
            return
        block, inputs, targets = training_data(captures, budget, dtype)
        if not block.size:
            return
        yield block, inputs, targets
        budget = block.size // 2
        del block


def print_audio_cache(block, inputs, mode):
    cached = int(np.count_nonzero(inputs >= 0))
    print(f"Fast CPU: training audio on Vulkan ({block.nbytes/1e9:.2f} GB per GPU, shared Lite/Full; "
          f"{cached}/{len(inputs)} captures; {mode}) - {block.dtype.name}", flush=True)


def cache_offsets(data, index, windows, context):
    if data is None or data[0][index] < 0 or data[1][index] < 0:
        return None
    return np.array([(data[0][index]+pos, data[1][index]+pos+context)
                     for _, pos in windows], np.uint32)


def rounded_audio(value, dtype=np.float32):
    """Keep uncached streamed windows in the same precision as resident audio."""
    return np.asarray(value, dtype).astype(np.float32, copy=False)


class DeviceConditioner:
    """The training loop's view: active conditioners, their Adam and joint clipping.

    The update of a step runs at the start of the next submission, once the active widths' gradient norms are known.
    release() applies the pending update and copies the state back to the NumPy arrays (before anything on the
    CPU reads them: validation, checkpoint, a batch the device step cannot run).
    """

    def __init__(self, pair, model, moments, optimizer, clip, floor_dbfs, data=None):
        self.pair, self.model, self.moments = pair, model, moments
        self.optimizer, self.clip = optimizer, clip
        self.resident = False
        self.pending = np.zeros(8, np.float32)
        self.spans, at = [], 0
        for group in model.groups:
            self.spans.append(slice(at, at + len(group)))
            at += len(group)
        # On multi-GPU each width has one replica per share. All receive the same global
        # A2 gradient before conditioning and Adam. Use homogeneous devices for replicated
        # optimizer state; heterogeneous machines retain the existing safe CPU conditioner.
        self.split = bool(pair.devices)
        self.active_sides = tuple(pair.active_sides)
        self.engines = [None, None]
        self.replicas = [[], []]
        owners = {}
        if self.split and any(len({e.device for e in pair.parts[side]}) != 1 for side in self.active_sides):
            raise RuntimeError("Resident optimizer requires matching Vulkan devices")
        for side in self.active_sides:
            sources = pair.parts[side] if self.split else [pair.engines[side]]
            if self.split and len({e.precision_flags for e in sources}) != 1:
                raise RuntimeError("Resident optimizer requires matching GPU precision")
            for idx, source in enumerate(sources):
                device = pair.devices[idx] if self.split else getattr(pair, "device_index", None)
                flags = source.precision_flags or 0
                wanted = {"PARANAM_VULKAN_FP16": "1" if flags & 4 else "0",
                          "PARANAM_VULKAN_PACKED": "3" if flags & 32 else "2" if flags & 8 else "0"}
                previous = {key: os.environ.get(key) for key in wanted}
                os.environ.update(wanted)
                try:
                    batch = int(pair.bounds[idx][1]-pair.bounds[idx][0]) if self.split else pair.batch
                    args = (getattr(pair, "channels", (3, 8))[side], pair.frames, batch, pair.scales[side],
                            -1 if device is None else device, pair.activation == "Fasttanh", floor_dbfs)
                    if self.split:
                        args += (pair.batch,)
                    peer = owners.get(idx) if data is not None else None
                    engine = VulkanHyperEngine(args, model.branches[side], data, peer=peer)
                    owners.setdefault(idx, engine)
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                if engine.precision_flags != flags:
                    raise RuntimeError("The conditioner engine's precision differs from the training engine's")
                self.replicas[side].append(engine)
            self.engines[side] = self.replicas[side][0]

    def kernel_report(self):
        return [dict(width=("Lite", "Full")[side], gpu=i,
                     device=(self.pair.parts[side][i] if self.split else self.pair.engines[side]).device,
                     batch=engine.batch, config=native_kernel_config(engine))
                for side in self.active_sides for i, engine in enumerate(self.replicas[side])]

    @property
    def waveform_supported(self):
        return (os.environ.get("PARANAM_VULKAN_RESIDENT_MSE", "1") != "0"
                and all(hasattr(engine.lib, "vk_a2_hyper_waveform")
                        for side in self.active_sides for engine in self.replicas[side]))

    def enable_batch_uploads(self):
        return enable_batch_uploads([engine for side in self.active_sides for engine in self.replicas[side]])

    def prefetch_batch(self, samples, targets, slot):
        bounds = self.pair.bounds if self.split else [(0, self.pair.batch)]
        return prefetch_batch_uploads(self.replicas, bounds, samples, targets, slot)

    def _run_sides(self, call):
        # A single width needs no extra submission-thread rendezvous. The
        # multi-device pool still runs its replicas concurrently.
        if len(self.active_sides) == 1:
            return call(self.active_sides[0])
        futures = [self.pair._chains.submit(call, side) for side in reversed(self.active_sides)]
        return sum(f.result() for f in futures)

    def _split_step(self, controls, inputs, targets, offsets, coefficients, waveform=False):
        def chain(side):
            replicas = self.replicas[side]
            def partial(i):
                cut = slice(*self.pair.bounds[i])
                def share(value):
                    return None if value is None else np.ascontiguousarray(value[cut])
                method = replicas[i].waveform if waveform else replicas[i].partials
                return method(self.pending, controls, share(inputs), share(targets),
                              share(offsets), share(coefficients))
            parts = list(self.pair._devices.map(partial, range(len(replicas))))
            if waveform:
                grads = parts
            else:
                whole = [np.concatenate([p[r] for p in parts], axis=0) for r in range(3)]
                grads = list(self.pair._devices.map(lambda e: e.finish(whole), replicas))
            gradient = np.ascontiguousarray(np.sum(grads, axis=0), np.float32)
            norms = list(self.pair._devices.map(lambda e: e.global_gradient(gradient), replicas))
            # Each replica represents the same global gradient, so count only one
            # norm per width, never one per GPU. Skip the update on all if nonfinite.
            return norms[0] if all(np.isfinite(norms)) else float("nan")
        squares = self._run_sides(chain)
        self.pending[:] = 0
        return squares

    def _resident(self):
        if not self.resident:
            for side in self.active_sides:
                s = self.spans[side]
                for engine in self.replicas[side]:
                    engine.upload(self.model.params[s], self.moments[s])
            self.pending[:] = 0
            self.resident = True

    def step(self, controls, samples, targets, coefficients):
        """One step; returns the squared gradient norm of all active widths together."""
        self._resident()
        x = self.pair._inputs(samples)
        controls = np.ascontiguousarray(controls, np.float32)
        if self.split:
            return self._split_step(controls, x, targets, None, coefficients)
        squares = self._run_sides(lambda side: self.engines[side].step(self.pending, controls, x, targets, coefficients))
        self.pending[:] = 0
        return squares

    def step_data(self, controls, offsets, coefficients):
        """step() with the windows already on the device (training_data)."""
        self._resident()
        controls = np.ascontiguousarray(controls, np.float32)
        if self.split:
            return self._split_step(controls, None, None, offsets, coefficients)
        squares = self._run_sides(lambda side: self.engines[side].step_data(self.pending, controls, offsets, coefficients))
        self.pending[:] = 0
        return squares

    def waveform_step(self, controls, samples, targets, offsets, coefficients):
        """Keep conditioner/Adam resident for an MSE batch; no spectral exchange."""
        self._resident()
        x = self.pair._inputs(samples) if offsets is None else None
        y = np.ascontiguousarray(targets, np.float32) if offsets is None else None
        controls = np.ascontiguousarray(controls, np.float32)
        if self.split:
            return self._split_step(controls, x, y, offsets, coefficients, waveform=True)
        squares = self._run_sides(lambda side: self.engines[side].waveform(
            self.pending, controls, x, y, offsets, coefficients))
        self.pending[:] = 0
        return squares

    def waveform_timings(self, from_data):
        return {f"{('Lite', 'Full')[side]} GPU {i} resident MSE":
                engine.lib.vk_a2_hyper_waveform_ms(engine.handle, int(from_data))
                for side in self.active_sides for i, engine in enumerate(self.replicas[side])}

    def timings(self, from_data):
        return {f"{('Lite', 'Full')[side]} GPU {i} resident step":
                engine.lib.vk_a2_hyper_training_ms(engine.handle, int(from_data))
                for side in self.active_sides for i, engine in enumerate(self.replicas[side])
                if hasattr(engine.lib, "vk_a2_hyper_training_ms")}

    def update(self, squares, step, base_lr, net_lr):
        """Schedule Adam for the gradients of the last step (the float operations of optimize())."""
        from nam._training_defaults import DEFAULT_WEIGHT_DECAY

        factor = 1.0 if self.clip is None else min(1.0, self.clip/(np.sqrt(squares) + 1e-6))
        decay = self.optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY)
        adamw = self.optimizer.get("class") == "AdamW"
        first = 1 - 0.9**step
        self.pending[:] = (1, factor, base_lr/first, net_lr/first, 1 - 0.999**step,
                           1 - base_lr*decay if adamw else 1, 1 - net_lr*decay if adamw else 1,
                           0 if adamw else decay)

    def release(self):
        if not self.resident:
            return
        for side in self.active_sides:
            s = self.spans[side]
            self.engines[side].flush(self.pending, self.model.params[s], self.moments[s])
        self.pending[:] = 0
        self.resident = False


