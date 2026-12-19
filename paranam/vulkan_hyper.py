"""Prototype: the HyperA2 conditioner of one A2 width on the Vulkan GPU, compared with the NumPy HyperBranch."""
import ctypes
import hashlib
import os

import numpy as np

from .vulkan_model import _library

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
    def __init__(self, branch, device=None):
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
        fwd, bwd = tables(branch)
        self.handle = lib.vk_hyper_create(-1 if device is None else device, self.count, len(sizes) - 1, sizes,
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
        self._check(self.lib.vk_hyper_backward(self.handle, np.ascontiguousarray(gradient, np.float32), flat))
        parts, at = [], 0
        for shape in self.shapes:
            n = int(np.prod(shape))
            parts.append(flat[at:at + n].reshape(shape))
            at += n
        return [gradient, *parts]

    def gpu_ms(self):
        out = np.zeros(2)
        self.lib.vk_hyper_gpu_ms(self.handle, out)
        return out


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


class VulkanHyperEngine:
    """One width's training-step engine with its conditioner and Adam state on the device."""

    def __init__(self, engine_args, branch, data=None):
        channels, frames, batch, scale, device, fast_tanh, floor_dbfs = engine_args
        self.lib = lib = _library()
        _declare(lib)
        net = branch.net
        sizes = np.array([net.params[0].shape[1]] + [p.shape[0] for p in net.params[::2]], np.int32)
        fwd, bwd = tables(branch)
        self.handle = lib.vk_a2_create_hyper(device, channels, frames, batch, scale, fast_tanh, floor_dbfs,
                                             branch.base.size, len(sizes) - 1, sizes, float(net.slope), fwd, bwd,
                                             np.ascontiguousarray(net.anchor, np.float32),
                                             0 if data is None else data.size)
        if not self.handle:
            raise RuntimeError(f"Vulkan conditioner unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        self.precision_flags = lib.vk_a2_precision_flags(self.handle)
        self.batch, self.frames = batch, frames
        self.state = np.zeros(lib.vk_a2_hyper_state_size(self.handle), np.float32)
        if data is not None:
            self._check(lib.vk_a2_set_data(self.handle, data.view(np.uint16), data.size))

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


    def step_data(self, settings, controls, offsets, coefficients):
        squares = ctypes.c_double()
        self._check(self.lib.vk_a2_hyper_step_data(self.handle, settings, controls, offsets, coefficients,
                                                   ctypes.byref(squares)))
        return squares.value


def device_conditioner(pair, model, moments, optimizer, clip, floor_dbfs, captures=None):
    """The conditioner and Adam on the device, as far as it goes: with the training audio too (captures), without
    it, or not at all. Returns (DeviceConditioner or None, data offsets or None); each step down is a warning.
    """
    if captures is not None:
        try:
            block, inputs, targets = training_data(captures)
            conditioner = DeviceConditioner(pair, model, moments, optimizer, clip, floor_dbfs, block)
            print(f"Fast CPU: training audio on Vulkan ({block.nbytes/1e9:.2f} GB per width)", flush=True)
            return conditioner, (inputs, targets)
        except (RuntimeError, MemoryError) as error:
            print(f"WARNING: training audio stays in system memory ({error})", flush=True)
    try:
        return DeviceConditioner(pair, model, moments, optimizer, clip, floor_dbfs), None
    except (RuntimeError, MemoryError) as error:
        print(f"WARNING: hypernetwork and Adam stay on the CPU ({error})", flush=True)
        return None, None


def training_data(captures):
    """One 16-bit block with every capture's audio, and where each input and target starts in it.

    captures: (x, y, ...) per capture. Captures with the same input share one copy of it.
    """
    parts, seen, inputs, targets, at = [], {}, [], [], 0
    for x, y, *_ in captures:
        key = (x.size, hashlib.sha1(np.ascontiguousarray(x).data).digest())
        if key not in seen:
            seen[key] = at
            parts.append(x.astype(np.float16))
            at += x.size
        inputs.append(seen[key])
        targets.append(at)
        parts.append(y.astype(np.float16))
        at += y.size
    return np.concatenate(parts), np.array(inputs, np.int64), np.array(targets, np.int64)


class DeviceConditioner:
    """The training loop's view: Lite and Full conditioners, their Adam and the joint clipping.

    The update of a step runs at the start of the next submission, once both widths' gradient norms are known.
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
        # Next to the pair's engines, which keep validation and the batches the device step cannot run
        device = getattr(pair, "device_index", None)
        self.engines = []
        for side in (0, 1):
            # The same 16-bit memory and packed math as the pair's engine, whatever the environment says now
            flags = pair.engines[side].precision_flags or 0
            wanted = {"PARANAM_VULKAN_FP16": "1" if flags & 4 else "0",
                      "PARANAM_VULKAN_PACKED": "2" if flags & 8 else "0"}
            previous = {key: os.environ.get(key) for key in wanted}
            os.environ.update(wanted)
            try:
                engine = VulkanHyperEngine(((3, 8)[side], pair.frames, pair.batch, pair.scales[side],
                                            -1 if device is None else device, pair.activation == "Fasttanh",
                                            floor_dbfs), model.branches[side], data)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            if engine.precision_flags != flags:
                raise RuntimeError("The conditioner engine's precision differs from the training engine's")
            self.engines.append(engine)

    def _resident(self):
        if not self.resident:
            for side in (0, 1):
                s = self.spans[side]
                self.engines[side].upload(self.model.params[s], self.moments[s])
            self.pending[:] = 0
            self.resident = True

    def step(self, controls, samples, targets, coefficients):
        """One step; returns the squared gradient norm of both widths together."""
        self._resident()
        x = self.pair._inputs(samples)
        controls = np.ascontiguousarray(controls, np.float32)
        futures = [self.pair._chains.submit(self.engines[side].step, self.pending, controls, x, targets, coefficients)
                   for side in (1, 0)]
        squares = sum(f.result() for f in futures)
        self.pending[:] = 0
        return squares

    def step_data(self, controls, offsets, coefficients):
        """step() with the windows already on the device (training_data)."""
        self._resident()
        controls = np.ascontiguousarray(controls, np.float32)
        futures = [self.pair._chains.submit(self.engines[side].step_data, self.pending, controls, offsets,
                                            coefficients) for side in (1, 0)]
        squares = sum(f.result() for f in futures)
        self.pending[:] = 0
        return squares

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
        for side in (0, 1):
            s = self.spans[side]
            self.engines[side].flush(self.pending, self.model.params[s], self.moments[s])
        self.pending[:] = 0
        self.resident = False
