"""Temporary JSON/NPZ adapter for PNAM-Engine's native training state ABI."""
import operator
import numpy as np


def uint64(value, name):
    """Reject malformed/negative clocks rather than wrapping at the ABI."""
    if isinstance(value, np.ndarray):
        if value.ndim:
            raise ValueError(f"Invalid {name}")
        value = value.item()
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid {name}")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not 0 <= value < 1 << 64:
        raise ValueError(f"Invalid {name}")
    return value


def rate_plan(library, config, base_rates, epoch, first_update, steps, planned_epochs):
    """Build the whole epoch's two-group schedule in the native engine."""
    fn, = library.require(("pnam_training_rates_v1",), "native learning-rate scheduler")
    epoch = uint64(epoch, "epoch")
    first_update = uint64(first_update, "schedule clock")
    steps = uint64(steps, "steps per epoch")
    if len(base_rates) != 2:
        raise ValueError("Expected audio and conditioner learning rates")
    result = np.empty((2, steps), np.float64)
    config = config or {}
    kind, kwargs = config.get("class"), config.get("kwargs", {})
    for i, base in enumerate(base_rates):
        code, factor, stride, epochs, duration_steps, warmup = 0, 1., 1, 1, 0, 0.
        if kind == "DurationLR":
            code = {"constant": 0, "adaptive_exponential": 3, "cosine": 4}[kwargs["kind"]]
            factor = kwargs["final"]
            epochs = uint64(kwargs["epochs"], "scheduled epochs")
            if "warmup" in kwargs and steps:
                epochs = uint64(planned_epochs or epochs, "planned epochs")
                duration_steps = steps
                warmup = kwargs["warmup"]
        elif config:
            schedule = (kwargs[("audio", "hypernetwork")[i]] if kind == "IndependentGroupLR"
                        else dict(interval=config.get("interval", "epoch"), **kwargs))
            code = 2 if schedule["interval"] == "step" else 1
            factor = schedule["gamma"]
            stride = uint64(schedule.get("step_size", 1), "schedule stride")
        library.check(fn(code, base, factor, stride, epoch, first_update, epochs,
                         duration_steps, warmup, result[i], steps), "native learning-rate schedule")
    return np.ascontiguousarray(result.T)


def checkpoint_array(value, shape):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "fi":
        raise ValueError("Native checkpoint tensor does not match the template")
    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_adam(library, params, moments):
    fn, = library.require(("pnam_training_validate_adam_v1",), "native Adam checkpoint validation")
    if len(params) != len(moments):
        raise ValueError("Native optimizer layout mismatch")
    for i, (p, (m, v)) in enumerate(zip(params, moments)):
        if p.shape != m.shape or p.shape != v.shape:
            raise ValueError("Native optimizer shape mismatch")
        library.check(fn(p, m, v, p.size), f"native Adam checkpoint parameter {i}")


def validate_weights(library, params):
    fn, = library.require(("pnam_training_validate_weights_v1",), "native weight validation")
    for i, p in enumerate(params):
        library.check(fn(p, p.size), f"native checkpoint weight {i}")


def restore_adam(library, saved, params, moments):
    # All tensors must have exactly the frozen parameter shape; never broadcast.
    if len(params) != len(moments) or any(p.shape != m.shape or p.shape != v.shape
                                           for p, (m, v) in zip(params, moments)):
        raise ValueError("Native optimizer layout mismatch")
    values = []
    for i, p in enumerate(params):
        values.append(tuple(checkpoint_array(saved[f"{name}{i}"], p.shape) for name in "wmv"))
    validate_adam(library, [w for w, _, _ in values], [(m, v) for _, m, v in values])
    for (p, (m, v)), (sw, sm, sv) in zip(zip(params, moments), values):
        p[:], m[:], v[:] = sw, sm, sv


def update_average(library, avg, p, rate):
    if avg.shape != p.shape:
        raise ValueError("Native average shape mismatch")
    fn, = library.require(("pnam_training_average_v1",), "native weight averaging")
    library.check(fn(avg, p, p.size, rate), "native weight averaging")


# Temporary ctypes transport only: live clocks and selection policy reside in C++.
import ctypes
import weakref


class SessionClocks(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("epoch", "step", "schedule_step", "committed_epoch")]


class Candidate(ctypes.Structure):
    _fields_ = [("epoch", ctypes.c_uint64), ("validation", ctypes.c_double),
                ("train", ctypes.c_double)]


class TrainingSession:
    def __init__(self, library, epoch, step, schedule_step, modern):
        self.lib = library
        names = tuple("pnam_training_session_" + name + "_v1" for name in
                      ("create", "destroy", "begin", "progress", "finish", "commit"))
        create, destroy, self._begin, self._progress, self._finish, self._commit = library.require(
            names, "native training session")
        self.handle = create(uint64(epoch, "epoch"), uint64(step, "Adam clock"),
                             uint64(schedule_step, "schedule clock"), int(modern))
        if not self.handle:
            library.fail("native training session allocation")
        # Keep the originating DSO alive until the native handle is destroyed.
        try:
            self._cleanup = weakref.finalize(self, destroy, self.handle)
        except BaseException:
            destroy(self.handle)
            raise
        self.clocks = SessionClocks(epoch, step, schedule_step, epoch)

    def begin(self, epoch, batches):
        self.lib.check(self._begin(self.handle, epoch, batches), "native training epoch start")

    def progress(self, done, count, rejected):
        self.lib.check(self._progress(self.handle, done, count, rejected, ctypes.byref(self.clocks)),
                       "native training batch progress")
        return self.clocks.step, self.clocks.schedule_step

    def finish(self):
        self.lib.check(self._finish(self.handle, ctypes.byref(self.clocks)), "native training epoch finish")
        return self.clocks.epoch

    def commit(self, epoch, step, schedule_step):
        self.lib.check(self._commit(self.handle, epoch, step, schedule_step), "native training checkpoint commit")


def native_selection(library, entries, method, alpha, *, append=False):
    if not entries:
        return []
    fn, = library.require(("pnam_training_selection_v1",), "native checkpoint selection")
    candidates = (Candidate * len(entries))(*(Candidate(uint64(item["epoch"], "candidate epoch"),
        item["val"], float("nan") if item.get("train") is None else item["train"]) for item in entries))
    indices = (ctypes.c_size_t * len(entries))()
    count = ctypes.c_size_t()
    library.check(fn(candidates, len(entries), {"validation": 0, "tolerance": 1, "combined": 2}[method],
                     alpha, int(append), indices, ctypes.byref(count)), "native checkpoint selection")
    return [entries[indices[i]] for i in range(count.value)]
