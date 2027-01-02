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


class HistoryRow(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("epoch", "source_index")] + [
        (name, ctypes.c_double) for name in ("full", "lite", "mean", "train_full", "train_lite")]


class TrainingTiming(ctypes.Structure):
    _fields_ = [("batches", ctypes.c_uint64)] + [(name, ctypes.c_double) for name in ("seconds", "rate", "eta")]


def _metric(value):
    return float("nan") if value is None else float(value)


def _optional(value):
    return None if np.isnan(value) else value


class TrainingTelemetry:
    """Native timing/history; retain original JSON rows only for unknown fields."""
    def __init__(self, library, previous_batches, previous_seconds, previous_validation, history):
        self.lib = library
        names = ("create", "destroy", "record", "validation", "timing", "validation_count",
                 "validations", "append", "late", "history_count", "history", "due")
        functions = library.require(tuple("pnam_training_telemetry_" + n + "_v1" for n in names), "native training telemetry")
        self._f = dict(zip(names, functions))
        self._original = [dict(row) for row in history]
        rows = (HistoryRow * len(history))(*(HistoryRow(uint64(row["epoch"], "history epoch"), i+1,
            *(_metric(row.get(k)) for k in ("full", "lite", "mean", "train_full", "train_lite")))
            for i, row in enumerate(history)))
        validations = (ctypes.c_double * len(previous_validation))(*previous_validation)
        self.handle = self._f["create"](uint64(max(0, previous_batches), "timing batches"), previous_seconds,
                                       validations, len(validations), rows, len(rows))
        if not self.handle:
            library.fail("native training telemetry allocation")
        try:
            self._cleanup = weakref.finalize(self, self._f["destroy"], self.handle)
        except BaseException:
            self._f["destroy"](self.handle)
            raise

    def _call(self, name, *args):
        self.lib.check(self._f[name](self.handle, *args), "native training telemetry " + name)

    def record(self, count, elapsed):
        self._call("record", count, elapsed)

    def record_validation(self, elapsed):
        self._call("validation", elapsed)

    def _timing(self, batches=0, passes=0):
        out = TrainingTiming()
        self._call("timing", max(0, batches), max(0, passes), ctypes.byref(out))
        return out

    def snapshot(self):
        value = self._timing()
        return value.batches, value.seconds

    @property
    def iterations_per_second(self):
        return _optional(self._timing().rate)

    def remaining(self, batches, validation_passes=0):
        return _optional(self._timing(batches, validation_passes).eta)

    @property
    def validation_times(self):
        dest = (ctypes.c_double * self._f["validation_count"](self.handle))()
        self._call("validations", dest, len(dest))
        return list(dest)

    def append(self, epoch, full, lite, tf, tl):
        self._call("append", epoch, full, lite, _metric(tf), _metric(tl))

    def update_selected(self, training):
        changed = False
        for i, side in enumerate(("full", "lite")):
            value = training.get(f"train_esr_{side}")
            epoch = training.get(f"epoch_{side}", training.get("epoch"))
            if value is None or epoch is None:
                continue
            flag = ctypes.c_int()
            self._call("late", i, uint64(epoch, "selected epoch"), value, ctypes.byref(flag))
            changed |= bool(flag.value)
        return changed

    def history_snapshot(self):
        rows = (HistoryRow * self._f["history_count"](self.handle))()
        best = ctypes.c_double()
        self._call("history", rows, len(rows), ctypes.byref(best))
        result = []
        for row in rows:
            # Preserve explicit nulls, unknown fields, and historical values exactly.
            item = (dict(self._original[row.source_index-1]) if row.source_index else
                    dict(epoch=row.epoch, full=row.full, lite=row.lite, mean=row.mean))
            for key in ("train_full", "train_lite"):
                value = _optional(getattr(row, key))
                if value is not None and item.get(key) is None:
                    item[key] = value
            result.append(item)
        return result, _optional(best.value)

    def due(self, every, epoch, last, method):
        out = ctypes.c_int()
        self.lib.check(self._f["due"](max(0, every), epoch, last,
            {"validation": 0, "tolerance": 1, "combined": 2}[method], ctypes.byref(out)), "native evaluation cadence")
        return bool(out.value)
