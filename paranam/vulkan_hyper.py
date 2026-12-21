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



def optimizer_state_views(params, moments):
    """(state slice, array) pairs; params/moments: the branch's [base, MLP tensors...]."""
    base, nparams = params[0].size, sum(p.size for p in params[1:])
    at = {"w": [0, base], "m": [base + nparams, 3*base + nparams], "v": [2*base + nparams, 3*base + 2*nparams]}
    for i, (p, (m, v)) in enumerate(zip(params, moments)):
        for key, value in (("w", p), ("m", m), ("v", v)):
            side = min(i, 1)
            start = at[key][side]
            at[key][side] += value.size
            yield slice(start, start + value.size), value


def adam_settings(squares, step, base_lr, net_lr, optimizer, clip):
    from nam._training_defaults import DEFAULT_WEIGHT_DECAY
    factor = 1.0 if clip is None else min(1.0,clip/(np.sqrt(squares)+1e-6))
    decay = optimizer.get("weight_decay",DEFAULT_WEIGHT_DECAY)
    adamw = optimizer.get("class") == "AdamW"
    first = 1-0.9**step
    return (1,factor,base_lr/first,net_lr/first,1-0.999**step,
            1-base_lr*decay if adamw else 1,1-net_lr*decay if adamw else 1,0 if adamw else decay)


class VulkanFilm:
    """Shared FiLM MLP and weight modulation on one device; merge the
    already-reduced Lite and Full acoustic gradients before differentiation.
    One resident Adam state uses the original checkpoint layout."""
    def __init__(self, branch, device=None):
        self.branch = branch
        self.engine = VulkanHyper(branch, device, film=True)
        self.resident = False
        self.optimizer_enabled = False
        self.pending = np.zeros(8,np.float32)
        lib = self.engine.lib
        handle, floats = ctypes.c_void_p, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        self.optimizer_supported = hasattr(lib,"vk_film_state_size")
        if self.optimizer_supported:
            lib.vk_film_state_size.argtypes = [handle]
            lib.vk_film_state_size.restype = ctypes.c_size_t
            lib.vk_film_upload.argtypes = [handle,floats]
            lib.vk_film_resident_forward.argtypes = [handle,floats,floats,floats]
            lib.vk_film_resident_backward.argtypes = [handle,floats,ctypes.POINTER(ctypes.c_double)]
            lib.vk_film_flush.argtypes = [handle,floats,floats]
            self.state = np.empty(lib.vk_film_state_size(self.engine.handle),np.float32)

    def calibrate(self, controls, *, force=False, check_only=False):
        """Check CPU/GPU equivalence and avoid an overhead regression on small MLPs."""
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
        if check_only:
            return True
        from . import native_autotune as tune
        if not tune.enabled():
            return force
        def variant(choice):
            forward,backward=(self.forward,self.backward) if choice=="gpu" else (self.branch.forward,self.branch.backward)
            def call():
                y=forward(controls)
                return [*y,*backward(*grads)]
            return tune.measure(call)
        chosen,times=tune.choose("vulkan-film",[],"cpu",["gpu"],variant,tolerance=2e-4,cache=False)
        print(f"Vulkan FiLM calibration: {chosen}; {times}",flush=True)
        return force or chosen=="gpu"

    def configure_optimizer(self, params, moments, optimizer, clip):
        if not self.optimizer_supported:
            raise RuntimeError("Rebuild Vulkan library for FiLM Adam")
        self.params,self.moments,self.optimizer,self.clip = params,moments,optimizer,clip
        self.pending[:] = 0
        self.resident = False
        self.optimizer_enabled = True

    def _ensure_resident(self):
        if not self.resident:
            for where,value in optimizer_state_views(self.params,self.moments):
                self.state[where] = value.ravel()
            self.engine._check(self.engine.lib.vk_film_upload(self.engine.handle,self.state))
            self.pending[:] = 0
            self.resident = True

    def forward(self, controls):
        if self.optimizer_enabled:
            self._ensure_resident()
            full = np.empty(self.engine.count,np.float32)
            self.engine._check(self.engine.lib.vk_film_resident_forward(
                self.engine.handle,self.pending,np.ascontiguousarray(controls,np.float32),full))
            self.pending[:] = 0
        else:
            self.engine.update()
            full = self.engine.forward(controls)
        return full[self.branch.lite], full

    def backward(self, small, full):
        g = full.copy()
        g[self.branch.lite] += small
        if not self.optimizer_enabled:
            return self.engine.backward(g)
        squares = ctypes.c_double()
        self.engine._check(self.engine.lib.vk_film_resident_backward(
            self.engine.handle,np.ascontiguousarray(g,np.float32),ctypes.byref(squares)))
        return squares.value

    def update(self, squares, step, base_lr, net_lr):
        self.pending[:] = adam_settings(squares,step,base_lr,net_lr,self.optimizer,self.clip)

    def release(self):
        if not self.resident:
            return
        self.engine._check(self.engine.lib.vk_film_flush(self.engine.handle,self.pending,self.state))
        for where,value in optimizer_state_views(self.params,self.moments):
            value[...] = self.state[where].reshape(value.shape)
        self.pending[:] = 0
        self.resident = False

    def calibrate_optimizer(self, controls, optimizer, clip, *, force=False):
        """Compare complete conditioner + Adam steps on isolated synthetic state."""
        import copy
        from .fast_cpu_training import optimize
        if not self.optimizer_supported or not self.calibrate(controls,check_only=True):
            return False
        from . import native_autotune as tune
        rng = np.random.default_rng(746)
        grads = [rng.normal(0,.01,w.shape).astype(np.float32) for w in self.branch.forward(controls)]
        def variant(choice):
            def call():
                # Fresh isolated weights and moments for each timed sequence.
                ref=copy.deepcopy(self.branch)
                params=[ref.base,*ref.net.params]
                moments=[(np.zeros_like(p),np.zeros_like(p)) for p in params]
                if choice=="gpu":
                    self.configure_optimizer(params,moments,optimizer,clip)
                try:
                    for step in range(1,4):
                        if choice=="gpu":
                            self.forward(controls)
                            self.update(self.backward(*grads),step,1e-4,2e-4)
                        else:
                            ref.forward(controls)
                            cg=ref.backward(*grads)
                            optimize(params,cg,moments,step,[1e-4]+[2e-4]*(len(params)-1),optimizer,clip)
                    if choice=="gpu": self.release()
                    return [*params,*[x for mv in moments for x in mv]]
                finally:
                    self.optimizer_enabled=False
                    self.resident=False
                    self.pending[:]=0
            return tune.measure(call)
        if not tune.enabled():
            # Keep the numerical self-check, without any timed trials.
            return force  # CPU Adam is the conservative hardware-independent default.
        selected,times=tune.choose("vulkan-film-adam",[],"cpu",["gpu"],variant,tolerance=3e-4,cache=False)
        print(f"Vulkan FiLM + Adam calibration: {selected}; {times}",flush=True)
        # Explicit force may bypass speed but never the numerical check.
        if force and selected!="gpu":
            a,_=variant("cpu");b,_=variant("gpu")
            return tune.equivalent(a,b,3e-4)
        return selected=="gpu"


def _declare(lib):
    if not hasattr(lib, "vk_a2_hyper_step_data"):
        raise RuntimeError("The Vulkan library must be rebuilt for the conditioner")
    handle, floats = ctypes.c_void_p, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    uints = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
    lib.vk_a2_create_hyper.argtypes = [ctypes.c_int]*4 + [ctypes.c_float, ctypes.c_int, ctypes.c_float] + [
        ctypes.c_int]*2 + [np.ctypeslib.ndpointer(np.int32), ctypes.c_float, uints, uints, floats, ctypes.c_uint64]
    lib.vk_a2_set_data.argtypes = [handle, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"), ctypes.c_uint64]
    lib.vk_a2_hyper_step_data.argtypes = [handle, floats, floats, uints, floats, ctypes.POINTER(ctypes.c_double)]
    if hasattr(lib,"vk_a2_hyper_wait"):
        lib.vk_a2_hyper_wait.argtypes=[handle]
        lib.vk_a2_hyper_wait.restype=ctypes.c_int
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
        if hasattr(lib, "vk_a2_create_joined_hyper"):
            lib.vk_a2_create_joined_hyper.argtypes = lib.vk_a2_create_shared_hyper.argtypes
            lib.vk_a2_create_joined_hyper.restype = handle
            lib.vk_a2_hyper_copy_state.argtypes = [handle, handle]
        if hasattr(lib,"vk_a2_create_grouped_hyper"):
            lib.vk_a2_create_grouped_hyper.argtypes=lib.vk_a2_create_shared_hyper.argtypes
            lib.vk_a2_create_grouped_hyper.restype=handle
        if hasattr(lib,"vk_a2_hyper_read_gradient"):
            lib.vk_a2_hyper_read_gradient.argtypes=[handle,floats]
        lib.vk_a2_hyper_partials.argtypes = [handle, floats, floats, handle, handle, handle, floats, floats]
        lib.vk_a2_hyper_finish.argtypes = [handle, floats, floats]
        lib.vk_a2_hyper_global.argtypes = [handle, floats, ctypes.POINTER(ctypes.c_double)]


class VulkanHyperEngine:
    """One width's training-step engine with its conditioner and Adam state on the device."""

    def __init__(self, engine_args, branch, data=None, peer=None, joined_peer=None, grouped=False):
        channels, frames, batch, scale, device, fast_tanh, floor_dbfs, *whole = engine_args
        self.lib = lib = _library()
        _declare(lib)
        net = branch.net
        sizes = np.array([net.params[0].shape[1]] + [p.shape[0] for p in net.params[::2]], np.int32)
        fwd, bwd = tables(branch)
        self.loss_segments = frames // joined_peer.frames if joined_peer is not None else 1
        self.resident_count = joined_peer.resident_count if joined_peer is not None else resident_sample_count(lib, data)
        tail = (scale, fast_tanh, floor_dbfs, branch.base.size, len(sizes) - 1, sizes, float(net.slope),
                fwd, bwd, np.ascontiguousarray(net.anchor, np.float32), self.resident_count)
        if joined_peer is not None:
            create=lib.vk_a2_create_grouped_hyper if grouped else lib.vk_a2_create_joined_hyper
            self.handle = create(joined_peer.handle, device, channels, frames, batch,
                                 whole[0] if whole else batch, *tail)
        elif peer is not None:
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
        self.spectral_data = (joined_peer.spectral_data if joined_peer is not None else data) if self.residual_enabled else None
        self.state = np.zeros(lib.vk_a2_hyper_state_size(self.handle), np.float32)
        if data is not None and peer is None and joined_peer is None:
            self._check(upload_resident_audio(lib, self.handle, data))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_a2_destroy(self.handle)

    def _check(self, status):
        if status:
            raise RuntimeError(f"Vulkan conditioner failed: {self.lib.vk_a2_error().decode(errors='replace')}")

    def gradient_snapshot(self):
        out=np.empty(self.state.size//3,np.float32)
        self._check(self.lib.vk_a2_hyper_read_gradient(self.handle,out))
        return out

    def copy_state(self, source):
        self._check(self.lib.vk_a2_hyper_copy_state(self.handle, source.handle))

    def _views(self, params, moments):
        return optimizer_state_views(params,moments)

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


    def waveform(self, settings, controls, inputs, targets, offsets, coefficients, async_submit=False):
        def ptr(value):
            return None if value is None else value.ctypes.data
        gradient = np.empty(self.count, np.float32)
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_waveform(self.handle, settings, controls, ptr(inputs),
                                                  ptr(targets), ptr(offsets), coefficients, gradient,
                                                  None if async_submit else ctypes.byref(squares)))
        return gradient if self.total != self.batch else squares.value

    def partials(self, settings, controls, inputs, targets, offsets, coefficients):
        sizes = np.zeros(3, np.uintp)
        self.lib.vk_a2_step_partial_sizes(self.handle, sizes)
        sizes = [int(n) for n in sizes]
        loss_batch = self.batch * self.loss_segments
        out = np.empty(loss_batch * sum(sizes), np.float32)
        def ptr(value):
            return None if value is None else value.ctypes.data
        if offsets is not None:
            prepare_resident_spectra(self, offsets)
        self._check(self.lib.vk_a2_hyper_partials(self.handle, settings, controls, ptr(inputs), ptr(targets),
                                                   ptr(offsets), coefficients, out))
        bounds = np.cumsum([0] + [loss_batch*n for n in sizes])
        return [out[a:b].reshape(loss_batch, n) for a, b, n in zip(bounds, bounds[1:], sizes)]

    def finish(self, whole):
        flat = np.ascontiguousarray(np.concatenate([p.ravel() for p in whole]), np.float32)
        out = np.empty(self.count, np.float32)
        self._check(self.lib.vk_a2_hyper_finish(self.handle, flat, out))
        return out

    def global_gradient(self, gradient):
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_global(self.handle, gradient, ctypes.byref(squares)))
        return squares.value

    def step_data(self, settings, controls, offsets, coefficients, async_submit=False):
        squares = ctypes.c_double()
        prepare_resident_spectra(self, offsets)
        self._check(self.lib.vk_a2_hyper_step_data(self.handle, settings, controls, offsets, coefficients,
                                                   None if async_submit else ctypes.byref(squares)))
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


def joined_group_offsets(offsets, frames, segments=2):
    """Match complete consecutive input AND target runs, preserving original loss rows."""
    if segments not in (2,3,4) or offsets is None or len(offsets) % segments:
        return None
    keys = [tuple(map(int, row)) for row in offsets]
    indices = {key: i for i, key in enumerate(keys)}
    if len(indices) != len(keys):
        return None
    groups, used = [], set()
    for i in sorted(range(len(keys)), key=keys.__getitem__):
        if i in used:
            continue
        x,y = keys[i]
        group = [indices.get((x+k*frames,y+k*frames)) for k in range(segments)]
        if any(j is None or j in used for j in group):
            return None
        groups.append(group)
        used.update(group)
    return np.asarray(groups, dtype=np.intp).reshape(-1,segments)


def mixed_resident_groups(offsets, frames, bounds, max_segments=4):
    """Bucket contiguous runs per GPU, including unmatched and duplicate rows."""
    if offsets is None or max_segments not in (2,3,4):
        return []
    plan=[]
    for device,(first,last) in enumerate(bounds):
        by_key={}
        for i in range(first,last):
            by_key.setdefault(tuple(map(int,offsets[i])),[]).append(i)
        remaining={key:rows[0] for key,rows in by_key.items() if len(rows)==1}
        buckets={n:[] for n in range(1,max_segments+1)}
        for rows in by_key.values():
            if len(rows)>1:
                buckets[1].extend([[i] for i in rows])
        for x,y in sorted(remaining):
            if (x,y) not in remaining:
                continue
            group=[]
            for j in range(max_segments):
                key=x+j*frames,y+j*frames
                if key not in remaining:
                    break
                group.append(remaining.pop(key))
            buckets[len(group)].append(group)
        for segments,groups in buckets.items():
            if groups:
                plan.append((device,segments,np.asarray(groups,dtype=np.intp)))
    return plan


class DeviceConditioner:
    """The training loop's view: active conditioners, their Adam and joint clipping.

    The update of a step runs at the start of the next submission, once the active widths' gradient norms are known.
    release() applies the pending update and copies the state back to the NumPy arrays (before anything on the
    CPU reads them: validation, checkpoint, a batch the device step cannot run).
    """

    def __init__(self, pair, model, moments, optimizer, clip, floor_dbfs, data=None):
        self.pair, self.model, self.moments = pair, model, moments
        self.floor_dbfs = floor_dbfs
        self.joined_replicas = None
        self.joined_unavailable = {2,3,4} if data is None else set()
        self.joined_segments = 0
        self.active_joined = False
        self.allow_async = False
        self.allow_mixed = True
        from .native_autotune import MixedReuseBudget
        self.mixed_budget = MixedReuseBudget()
        self.joined_sample_count=0
        self.joined_eligible_count=0
        self.joined_trial=None
        self.joined_accepted=False
        self.last_mixed = False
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
                          "PARANAM_VULKAN_PACKED": "3" if flags & 32 else "2" if flags & 8 else "0",
                          "PARANAM_VULKAN_COOP": "1" if flags & 16 else "0"}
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

        self.base_replicas = self.replicas

    def _build_joined(self, segments=2):
        if self.joined_replicas is not None and self.joined_segments == segments:
            return True
        if segments in self.joined_unavailable:
            return False
        # At most one extra activation arena; flush its state back before replacing.
        self._switch_joined(False)
        self.joined_replicas = None
        self.joined_segments = 0
        sources = [e for side in self.active_sides for e in self.base_replicas[side]]
        # Packed/Cooperative gradients can be grouped, but automatic selection
        # must compare the actual full loss and all gradients at unchanged precision.
        if (self.pair.frames <= 1024 or any(e.batch % segments or e.total % segments
                     or not hasattr(e.lib,"vk_a2_create_joined_hyper") for e in sources)):
            self.joined_unavailable.add(segments)
            return False
        replicas = [[],[]]
        try:
            for i in range(len(self.base_replicas[self.active_sides[0]])):
                local = [self.base_replicas[side][i] for side in self.active_sides]
                required = sum(e.lib.vk_a2_engine_bytes(e.handle) for e in local)
                if min(e.lib.vk_a2_audio_budget(e.handle) for e in local) < required + (64 << 20):
                    raise RuntimeError("insufficient free VRAM for joined activation arena")
            for side in self.active_sides:
                for i, source in enumerate(self.base_replicas[side]):
                    device = self.pair.devices[i] if self.split else self.pair.device_index
                    settings = {"PARANAM_VULKAN_FP16": "1" if source.precision_flags & 4 else "0",
                                "PARANAM_VULKAN_PACKED": "3" if source.precision_flags & 32 else "2" if source.precision_flags & 8 else "0",
                                "PARANAM_VULKAN_COOP": "1" if source.precision_flags & 16 else "0"}
                    previous = {k: os.environ.get(k) for k in settings}
                    try:
                        os.environ.update(settings)
                        args = (self.pair.channels[side],source.frames*segments,source.batch//segments,self.pair.scales[side],
                                -1 if device is None else device,self.pair.activation=="Fasttanh",self.floor_dbfs,
                                source.total//segments)
                        from .native_autotune import vulkan_probe_scope
                        with vulkan_probe_scope():
                            engine = VulkanHyperEngine(args,self.model.branches[side],joined_peer=source)
                        if engine.precision_flags != source.precision_flags:
                            raise RuntimeError("joined engine precision mismatch")
                        replicas[side].append(engine)
                    finally:
                        for k,v in previous.items():
                            if v is None:
                                os.environ.pop(k,None)
                            else:
                                os.environ[k]=v
        except (RuntimeError,MemoryError) as error:
            self.joined_unavailable.add(segments)
            print(f"Vulkan resident activation reuse unavailable ({error}); using original windows",flush=True)
            return False
        self.joined_replicas = replicas
        self.joined_segments = segments
        return True

    def _switch_joined(self, use_joined):
        if use_joined == self.active_joined:
            return
        target = self.joined_replicas if use_joined else self.base_replicas
        if self.resident:
            # Transfer the pending gradient as well as weights and moments.
            # The next submission still applies Adam exactly once.
            for side in self.active_sides:
                for dst,src in zip(target[side],self.replicas[side]):
                    dst.copy_state(src)
        self.active_joined = use_joined
        self.replicas = target
        self.engines = [r[0] if r else None for r in target]

    def _join_resident(self, offsets, coefficients, controls, waveform=False):
        from . import native_autotune as tune
        from .vulkan_model import library_path,physical_engine
        mode=os.environ.get("PARANAM_VULKAN_REUSE_ACTIVATIONS","auto")
        if os.environ.get("PARANAM_VULKAN_DETERMINISTIC")=="1" or (mode=="auto" and
                not all(physical_engine(e) for side in self.active_sides for e in self.base_replicas[side])):
            mode="0"
        # Explicit diagnostic forcing cannot bypass the full-gradient check for
        # arithmetic whose scaling may depend on the joined window geometry.
        if mode=="1" and any(e.precision_flags & (8|16|32) for side in self.active_sides for e in self.base_replicas[side]):
            mode="auto"
        # Bound the scan and arena changes during randomized batches.
        # Explicit diagnostic mode keeps the original pair-only behavior.
        from time import perf_counter
        started=perf_counter()
        if mode=="auto":
            if ((self.joined_trial is not None and not self.joined_accepted) or
                    (self.joined_sample_count>=128 and self.joined_trial is None)):
                self._switch_joined(False)
                return offsets,coefficients
            self.joined_sample_count+=1
        groups = None
        if mode!="0" and (mode=="1" or tune.enabled()):
            variants=(2,) if mode=="1" else ((self.joined_trial[0],) if self.joined_trial else (4,3,2))
            for segments in variants:
                if segments in self.joined_unavailable or any(
                    e.batch % segments for side in self.active_sides for e in self.base_replicas[side]):
                    continue
                groups = joined_group_offsets(offsets,self.pair.frames,segments)
                if groups is not None:
                    break
        segments = groups.shape[1] if groups is not None else 0
        use_joined = groups is not None
        if use_joined and mode=="auto":
            self.joined_eligible_count+=1
            if self.joined_trial is not None and self.joined_trial!=(segments,waveform):
                self._switch_joined(False)
                return offsets,coefficients
            self.joined_trial=(segments,waveform)
            plan_seconds=perf_counter()-started
            key=[tune.binary_identity(library_path()),self.pair.device,self.pair.driver,
                 self.pair.devices,self.pair.frames,self.pair.batch,self.active_sides,self.pair.channels,
                 self.floor_dbfs,waveform,segments,os.environ.get("PARANAM_VULKAN_MRSTFT_RESIDUAL"),
                 [e.precision_flags for side in self.active_sides for e in self.base_replicas[side]]]
            decisions=getattr(self,"joined_choices",{})
            self.joined_choices=decisions
            token=repr(key)
            selected=decisions.get(token)  # tied to this exact engine/arena
            if selected=="normal":
                use_joined=False
            elif not self._build_joined(segments):
                use_joined=False
            elif selected is None:
                # The first baseline execution consumes any previous pending
                # update exactly once. Further trials use the same weights,
                # no optimizer update, and the same original loss windows.
                joined_offsets=np.ascontiguousarray(offsets[groups[:,0]])
                joined_co=np.ascontiguousarray(coefficients[groups.ravel()])
                def normal():
                    self._switch_joined(False)
                    return self._raw_resident(controls,offsets,coefficients,waveform)
                def joined():
                    self._switch_joined(True)
                    try:
                        return self._raw_resident(controls,joined_offsets,joined_co,waveform)
                    finally:
                        self._switch_joined(False)
                def trial(choice):
                    norm,elapsed=tune.measure(joined if choice=="joined" else normal)
                    # All replicated gradients are already globally reduced.
                    # Read only one per active width, outside the measured interval.
                    gradients=[self.base_replicas[side][0].gradient_snapshot() for side in self.active_sides]
                    return [norm,*gradients],elapsed
                selected,times=tune.choose("resident-joined",key,"normal",["joined"],trial,tolerance=1e-5,cache=False)
                remaining=getattr(self,"reuse_remaining",None)
                if selected=="joined" and remaining is not None:
                    frequency=self.joined_eligible_count/max(1,self.joined_sample_count)
                    gain=(times.get("normal",0)-times.get("joined",0))*remaining*frequency
                    if gain<=perf_counter()-started+plan_seconds*remaining:
                        selected="normal"
                self.joined_accepted=selected=="joined"
                if not self.joined_accepted:
                    self.joined_replicas=None
                    self.joined_segments=0
                print(f"Vulkan resident activation reuse: {selected}; calibration: {times}",flush=True)
                use_joined=selected=="joined"
            else:
                use_joined=True
            if selected is not None:
                decisions[token]=selected
        elif use_joined:
            use_joined=self._build_joined(segments)
        self._switch_joined(use_joined)
        if use_joined:
            if not getattr(self,"joined_reported",False):
                print(f"Vulkan: resident activation reuse enabled ({segments} independent loss windows, GPU Adam)",flush=True)
                self.joined_reported=True
            return np.ascontiguousarray(offsets[groups[:,0]]),np.ascontiguousarray(coefficients[groups.ravel()])
        return offsets,coefficients

    def _mixed_resident(self, controls, offsets, coefficients, waveform=False):
        """Try mixed acoustic groups without padding or altering loss rows.
        Each bucket computes its partial gradients, then the original whole-batch
        MRSTFT normalization and optimizer state are reconstructed.
        """
        from . import native_autotune as tune
        from .vulkan_model import physical_engine
        if (offsets is None or not self.allow_mixed or not tune.enabled() or self.pair.frames<=1024 or
                os.environ.get("PARANAM_VULKAN_REUSE_ACTIVATIONS","auto")!="auto" or
                os.environ.get("PARANAM_VULKAN_DETERMINISTIC")=="1" or
                not all(physical_engine(e) and hasattr(e.lib,"vk_a2_create_grouped_hyper")
                        for side in self.active_sides for e in self.base_replicas[side])):
            return None
        # No geometry scan on every batch once the single calibration was
        # rejected, or after the initial sample budget yielded no recurring shape.
        decisions=getattr(self,"mixed_choices",{})
        if (self.mixed_budget.claimed is not None or self.mixed_budget.observed>=128) and "mixed" not in decisions.values():
            return None
        from time import perf_counter
        started=perf_counter()
        bounds=self.pair.bounds if self.split else [(0,self.pair.batch)]
        plan=mixed_resident_groups(offsets,self.pair.frames,bounds)
        plan_seconds=perf_counter()-started
        if not any(n>1 for _,n,_ in plan) or len({n for _,n,_ in plan})<2:
            self.mixed_budget.observed+=1
            return None  # uniform geometry uses the simpler existing path
        shape=tuple((d,n,len(g)) for d,n,g in plan)
        key=(shape,waveform)
        decisions=getattr(self,"mixed_choices",{})
        self.mixed_choices=decisions
        if decisions.get(key)=="normal":
            return None
        if key not in decisions:
            saved=sum((n-1)*len(g) for _,n,g in plan)
            if not self.mixed_budget.claim(key,saved,self.pair.batch):
                return None
        self._switch_joined(False)
        if getattr(self,"mixed_shape",None)!=shape:
            self.mixed_engines=None
            candidate=[[],[]]
            try:
                for side in self.active_sides:
                    for d,n,g in plan:
                        src=self.base_replicas[side][d]
                        if src.lib.vk_a2_audio_budget(src.handle)<src.lib.vk_a2_engine_bytes(src.handle)+(64<<20):
                            raise RuntimeError("insufficient free VRAM for mixed activation reuse")
                        flags=src.precision_flags
                        opts={"PARANAM_VULKAN_FP16":str(int(bool(flags&4))),
                              "PARANAM_VULKAN_PACKED":"3" if flags&32 else "2" if flags&8 else "0",
                              "PARANAM_VULKAN_COOP":str(int(bool(flags&16)))}
                        previous={k:os.environ.get(k) for k in opts}
                        try:
                            os.environ.update(opts)
                            device=self.pair.devices[d] if self.split else self.pair.device_index
                            args=(self.pair.channels[side],self.pair.frames*n,len(g),self.pair.scales[side],
                                  -1 if device is None else device,self.pair.activation=="Fasttanh",
                                  self.floor_dbfs,self.pair.batch)
                            with tune.vulkan_probe_scope():
                                engine=VulkanHyperEngine(args,self.model.branches[side],joined_peer=src,grouped=True)
                            if engine.precision_flags!=flags:
                                raise RuntimeError("mixed precision differs")
                            candidate[side].append(engine)
                        finally:
                            for k,v in previous.items():
                                if v is None: os.environ.pop(k,None)
                                else: os.environ[k]=v
                self.mixed_engines=candidate
                self.mixed_shape=shape
            except (RuntimeError,MemoryError) as error:
                self.mixed_shape=None
                decisions[key]="normal"
                print(f"Vulkan mixed activation reuse unavailable: {error}",flush=True)
                return None

        def mixed():
            self._resident()
            pending=self.pending.copy()
            ctl=np.ascontiguousarray(controls,np.float32)
            def chain(side):
                replicas=self.mixed_engines[side]
                parts=[]
                # Every bucket starts from identical weights, moments and pending
                # gradient; Adam is applied once to each replica, not once per group.
                for (d,n,g),engine in zip(plan,replicas):
                    engine.copy_state(self.base_replicas[side][d])
                    off=np.ascontiguousarray(offsets[g[:,0]],np.uint32)
                    co=np.ascontiguousarray(coefficients[g.ravel()],np.float32)
                    method=engine.waveform if waveform else engine.partials
                    parts.append(method(pending,ctl,None,None,off,co))
                if waveform:
                    grads=parts
                else:
                    whole=[np.empty((self.pair.batch,p.shape[1]),np.float32) for p in parts[0]]
                    for (_,_,g),part in zip(plan,parts):
                        for dst,src in zip(whole,part):
                            dst[g.ravel()]=src
                    grads=[e.finish(whole) for e in replicas]
                gradient=np.ascontiguousarray(np.sum(grads,axis=0),np.float32)
                # The candidate's own forward pass holds the current conditioner
                # activations. Compute its global gradient before copying state
                # back to the original arena. No CPU recomputation or extra Adam.
                owners={}
                for (d,_,_),e in zip(plan,replicas):
                    owners.setdefault(d,e)
                norms=[e.global_gradient(gradient) for e in owners.values()]
                for d,e in owners.items():
                    self.base_replicas[side][d].copy_state(e)
                return norms[0] if all(np.isfinite(norms)) else float("nan")
            result=self._run_sides(chain)
            self.pending[:]=0
            return result
        if key not in decisions:
            def trial(choice):
                call=mixed if choice=="mixed" else lambda:self._raw_resident(controls,offsets,coefficients,waveform)
                norm,elapsed=tune.measure(call)
                gradients=[self.base_replicas[side][0].gradient_snapshot() for side in self.active_sides]
                return [norm,*gradients],elapsed
            selection,times=tune.choose("resident-mixed",list(key),"normal",["mixed"],trial,tolerance=1e-5,cache=False)
            remaining=getattr(self,"reuse_remaining",None)
            if selection=="mixed" and remaining is not None:
                # The rare geometry's savings must cover planning on all
                # batches, allocation, and the complete calibration itself.
                gain=(times.get("normal",0)-times.get("mixed",0))*remaining*self.mixed_budget.claim_frequency
                cost=perf_counter()-started+plan_seconds*remaining
                if gain<=cost:
                    selection="normal"
                    print(f"Vulkan mixed reuse rejected: predicted savings {gain:.2f}s, overhead {cost:.2f}s",flush=True)
            decisions[key]=selection
            if selection=="normal":
                self.mixed_engines=None
                self.mixed_shape=None
            print(f"Vulkan mixed activation reuse: {selection}; shape={shape}; calibration={times}",flush=True)
        return mixed() if decisions[key]=="mixed" else None

    def _raw_resident(self,controls,offsets,coefficients,waveform=False,async_submit=False):
        self._resident()
        controls=np.ascontiguousarray(controls,np.float32)
        if self.split:
            return self._split_step(controls,None,None,offsets,coefficients,waveform=waveform)
        if waveform:
            squares=self._run_sides(lambda side:self.engines[side].waveform(
                self.pending,controls,None,None,offsets,coefficients,**({"async_submit":True} if async_submit else {})))
        else:
            squares=self._run_sides(lambda side:self.engines[side].step_data(
                self.pending,controls,offsets,coefficients,**({"async_submit":True} if async_submit else {})))
        self.pending[:]=0
        return squares

    def _resident_submission(self,controls,offsets,coefficients,waveform=False):
        # CPU-independent Adam: no clipping and no nonfinite-skip decision.
        # The fence is reaped before the next staging access or checkpoint.
        from . import native_autotune as tune
        if (not self.allow_async or self.split or self.active_joined or self.clip is not None or
                not tune.enabled() or os.environ.get("PARANAM_VULKAN_DETERMINISTIC")=="1" or
                not all(hasattr(e.lib,"vk_a2_hyper_wait") for e in self.engines if e is not None)):
            return self._raw_resident(controls,offsets,coefficients,waveform)
        from .vulkan_model import physical_engine
        if not all(physical_engine(e) for e in self.engines if e is not None):
            return self._raw_resident(controls,offsets,coefficients,waveform)
        choices=getattr(self,"async_choices",{})
        self.async_choices=choices
        if waveform not in choices:
            def trial(choice):
                def call():
                    return self._raw_resident(controls,offsets,coefficients,waveform,async_submit=choice=="async")
                _,elapsed=tune.measure(call)
                gradients=[self.engines[i].gradient_snapshot() for i in self.active_sides]
                return gradients,elapsed
            selection,times=tune.choose("resident-async-submit",[waveform],"sync",["async"],trial,tolerance=1e-4,cache=False)
            choices[waveform]=selection
            print(f"Vulkan resident submission: {selection}; calibration={times}",flush=True)
        return self._raw_resident(controls,offsets,coefficients,waveform,async_submit=choices[waveform]=="async")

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

    def disable_batch_uploads(self):
        from .vulkan_model import disable_batch_uploads
        disable_batch_uploads([engine for side in self.active_sides for engine in self.base_replicas[side]])

    def enable_batch_uploads(self):
        return enable_batch_uploads([engine for side in self.active_sides for engine in self.base_replicas[side]])

    def prefetch_batch(self, samples, targets, slot):
        bounds = self.pair.bounds if self.split else [(0, self.pair.batch)]
        return prefetch_batch_uploads(self.base_replicas, bounds, samples, targets, slot)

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
                a,b = self.pair.bounds[i]
                cut = slice(a,b)
                acoustic_cut = slice(a//self.joined_segments,b//self.joined_segments) if self.active_joined else cut
                def share(value, *, coeff=False):
                    return None if value is None else np.ascontiguousarray(value[cut if coeff else acoustic_cut])
                method = replicas[i].waveform if waveform else replicas[i].partials
                return method(self.pending, controls, share(inputs), share(targets),
                              share(offsets), share(coefficients,coeff=True))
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
        self.last_mixed=False
        self._switch_joined(False)
        self._resident()
        x = self.pair._inputs(samples)
        controls = np.ascontiguousarray(controls, np.float32)
        if self.split:
            return self._split_step(controls, x, targets, None, coefficients)
        squares = self._run_sides(lambda side: self.engines[side].step(self.pending, controls, x, targets, coefficients))
        self.pending[:] = 0
        return squares

    def step_data(self, controls, offsets, coefficients):
        mixed=self._mixed_resident(controls,offsets,coefficients)
        self.last_mixed=mixed is not None
        if mixed is not None:
            return mixed
        offsets,coefficients=self._join_resident(offsets,coefficients,controls)
        return self._resident_submission(controls,offsets,coefficients)

    def waveform_step(self, controls, samples, targets, offsets, coefficients):
        mixed=self._mixed_resident(controls,offsets,coefficients,waveform=True)
        self.last_mixed=mixed is not None
        if mixed is not None:
            return mixed
        offsets,coefficients=self._join_resident(offsets,coefficients,controls,waveform=True)
        if offsets is not None:
            return self._resident_submission(controls,offsets,coefficients,waveform=True)
        self._resident()
        x=self.pair._inputs(samples)
        y=np.ascontiguousarray(targets,np.float32)
        controls=np.ascontiguousarray(controls,np.float32)
        if self.split:
            return self._split_step(controls,x,y,None,coefficients,waveform=True)
        squares=self._run_sides(lambda side:self.engines[side].waveform(
            self.pending,controls,x,y,None,coefficients))
        self.pending[:]=0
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
        self.pending[:] = adam_settings(squares,step,base_lr,net_lr,self.optimizer,self.clip)

    def release(self):
        if not self.resident:
            return
        for side in self.active_sides:
            s = self.spans[side]
            self.engines[side].flush(self.pending, self.model.params[s], self.moments[s])
        self.pending[:] = 0
        self.resident = False


