"""Temporary ndarray views over PNAM-Engine's native checkpoint archive ABI.

The C++ library handles ZIP/NPY serialization, bounds and CRC. Python only
marshals typed buffers. Native code owns atomic replacement. No
np.load/np.savez or pickle is used by this adapter.
"""
from collections.abc import Mapping
import ctypes
import os

import numpy as np


class CheckpointEntry(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p), ("dtype", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_uint64)), ("ndim", ctypes.c_size_t),
        ("fortran_order", ctypes.c_int), ("data", ctypes.c_void_p),
        ("data_bytes", ctypes.c_size_t),
    ]


class TrainingCheckpointBlock(ctypes.Structure):
    _fields_ = [
        ("shape", ctypes.POINTER(ctypes.c_uint64)), ("ndim", ctypes.c_size_t),
        ("count", ctypes.c_size_t), ("weights", ctypes.c_void_p),
        ("first", ctypes.c_void_p), ("second", ctypes.c_void_p),
        ("average", ctypes.c_void_p),
    ]


SCHEDULE, AVERAGE, LITE_BEST = 1, 2, 4


class TrainingCheckpointClocks(ctypes.Structure):
    _fields_ = [
        ("epoch", ctypes.c_uint64), ("step", ctypes.c_uint64),
        ("schedule_step", ctypes.c_uint64), ("average_count", ctypes.c_uint64),
        ("best", ctypes.c_double), ("lite_best", ctypes.c_double),
        ("flags", ctypes.c_uint),
    ]


def require_checkpoint_library(library=None):
    if library is None:
        from .gpugrad_model import _library as engine
        library = engine()
    library.require(("pnam_checkpoint_write_v1", "pnam_checkpoint_open_v1",
                     "pnam_checkpoint_close_v1", "pnam_checkpoint_count_v1",
                     "pnam_checkpoint_info_v1", "pnam_checkpoint_read_v1",
                     "pnam_checkpoint_write_atomic_v1", "pnam_checkpoint_replace_field_v1",
                     "pnam_training_checkpoint_write_v1", "pnam_training_checkpoint_clocks_v1",
                     "pnam_training_checkpoint_restore_v1", "pnam_training_checkpoint_inactive_v1",
                     "pnam_training_checkpoint_guard_v1"),
                    "native checkpoint archive")
    return library


def _utf8(path):
    return os.fspath(path).encode("utf-8")


class NativeCheckpoint(Mapping):
    """Lazy native reader. Returned ndarrays own their data; no dangling views."""
    def __init__(self, path, *, library=None):
        self._lib = require_checkpoint_library(library)
        self._handle = self._lib.symbols["pnam_checkpoint_open_v1"](_utf8(path))
        if not self._handle:
            self._lib.fail("native checkpoint open")
        self._entries = {}
        try:
            for index in range(self._lib.symbols["pnam_checkpoint_count_v1"](self._handle)):
                entry = CheckpointEntry()
                self._lib.check(self._lib.symbols["pnam_checkpoint_info_v1"](
                    self._handle, index, ctypes.byref(entry)), "native checkpoint info")
                name = entry.name.decode("ascii")
                dtype = np.dtype(entry.dtype.decode("ascii"))
                shape = tuple(entry.shape[i] for i in range(entry.ndim))
                self._entries[name] = (index, dtype, shape, bool(entry.fortran_order), entry.data_bytes)
        except BaseException:
            self.close()
            raise

    @property
    def files(self):
        return list(self._entries)

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __contains__(self, key):
        return key in self._entries

    def __getitem__(self, key):
        if not self._handle:
            raise ValueError("Checkpoint is closed")
        index, dtype, shape, fortran, nbytes = self._entries[key]
        array = np.empty(shape, dtype=dtype, order="F" if fortran else "C")
        if array.nbytes != nbytes:
            raise ValueError("Native checkpoint dtype/shape mismatch")
        self._lib.check(self._lib.symbols["pnam_checkpoint_read_v1"](
            self._handle, index, array.ctypes.data, nbytes), f"native checkpoint read {key}")
        return array

    def close(self):
        if getattr(self, "_handle", None):
            handle, self._handle = self._handle, None
            self._lib.symbols["pnam_checkpoint_close_v1"](handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def _entries(state):
    entries = (CheckpointEntry * len(state))()
    owners = []
    for i, (name, value) in enumerate(state.items()):
        arr = np.asarray(value)
        if arr.dtype.hasobject or arr.dtype.fields or arr.dtype.subdtype:
            raise ValueError("Object/structured checkpoint tensors are unsupported")
        if not (arr.flags.c_contiguous or arr.flags.f_contiguous):
            arr = np.ascontiguousarray(arr)
        name = name.encode("ascii")
        dtype = arr.dtype.str.encode("ascii")
        shape = (ctypes.c_uint64 * arr.ndim)(*arr.shape)
        owners.append((name, dtype, shape, arr))
        entries[i] = CheckpointEntry(name, dtype, shape, arr.ndim,
                                     int(arr.flags.f_contiguous and not arr.flags.c_contiguous),
                                     arr.ctypes.data, arr.nbytes)
    return entries, owners


def write_checkpoint(path, state, *, library=None):
    """Generic atomic archive transaction (legacy conversion/tool helpers)."""
    library = require_checkpoint_library(library)
    entries, owners = _entries(state)
    library.check(library.symbols["pnam_checkpoint_write_atomic_v1"](
        _utf8(path), entries, len(entries)), "native atomic checkpoint write")


def replace_checkpoint_field(path, name, value, *, library=None):
    library = require_checkpoint_library(library)
    entries, owners = _entries({name: value})
    library.check(library.symbols["pnam_checkpoint_replace_field_v1"](
        _utf8(path), entries), "native checkpoint field update")


def _blocks(params, moments, averages, *, initial=False):
    """Borrow live writable engine buffers, keeping shape owners alive."""
    if (not params or (not initial and len(params) != len(moments))
            or (averages and len(averages) != len(params))):
        raise ValueError("Invalid training checkpoint parameter layout")
    entries = (TrainingCheckpointBlock * len(params))()
    owners = []
    for i, p in enumerate(params):
        m, v = (None, None) if initial else moments[i]
        avg = averages[i] if averages else None
        for arr in (p, m, v, avg):
            if arr is not None and (arr.shape != p.shape or arr.dtype != np.float32
                                    or not arr.flags.c_contiguous or not arr.flags.writeable):
                raise ValueError("Training checkpoint requires writable contiguous float32 buffers")
        shape = (ctypes.c_uint64 * p.ndim)(*p.shape)
        owners.append((shape, p, m, v, avg))
        ptr = lambda a: None if a is None else a.ctypes.data
        entries[i] = TrainingCheckpointBlock(shape, p.ndim, p.size, ptr(p), ptr(m), ptr(v), ptr(avg))
    return entries, owners


def write_training_checkpoint(path, metadata, params, moments, *, epoch, step, best,
                              lite_best, schedule_step=None, average_count=None,
                              averages=(), initial=False, library=None):
    """Native schema builds optimizer tensor names, clocks and initial moments."""
    from .native_training_state import uint64
    library = require_checkpoint_library(library)
    epoch, step = uint64(epoch, "epoch"), uint64(step, "Adam clock")
    flags = LITE_BEST
    if schedule_step is not None:
        flags |= SCHEDULE
    if average_count is not None:
        flags |= AVERAGE
    clocks = TrainingCheckpointClocks(epoch, step,
                                      step if schedule_step is None else uint64(schedule_step, "schedule clock"),
                                      0 if average_count is None else uint64(average_count, "averaging clock"),
                                      best, lite_best, flags)
    blocks, block_owners = _blocks(params, moments, averages, initial=initial)
    entries, entry_owners = _entries(metadata)
    library.check(library.symbols["pnam_training_checkpoint_write_v1"](
        _utf8(path), ctypes.byref(clocks), blocks, len(blocks), entries, len(entries), int(initial)),
                  "native training checkpoint write")


def read_training_clocks(state):
    clocks = TrainingCheckpointClocks()
    state._lib.check(state._lib.symbols["pnam_training_checkpoint_clocks_v1"](
        state._handle, ctypes.byref(clocks)), "native training checkpoint clocks")
    return clocks


def restore_training_tensors(state, params, moments, averages=()):
    blocks, owners = _blocks(params, moments, averages)
    state._lib.check(state._lib.symbols["pnam_training_checkpoint_restore_v1"](
        state._handle, blocks, len(blocks)), "native training checkpoint tensors")


def restore_inactive_clocks(state, step, count, *, destination=None):
    arr = np.empty(count, dtype=np.int64) if destination is None else destination
    if arr.shape != (count,) or arr.dtype != np.int64 or not arr.flags.c_contiguous or not arr.flags.writeable:
        raise ValueError("Invalid inactive Adam clock destination")
    state._lib.check(state._lib.symbols["pnam_training_checkpoint_inactive_v1"](
        state._handle, step, arr.ctypes.data, count), "native inactive Adam clocks")
    return arr


def restore_gradient_guard(state, guard):
    if guard.typical.dtype != np.float64 or guard.seen.dtype != np.uint64:
        raise ValueError("Unexpected gradient guard layout")
    state._lib.check(state._lib.symbols["pnam_training_checkpoint_guard_v1"](
        state._handle, guard.typical.ctypes.data, guard.seen.ctypes.data, 2), "native gradient guard state")
