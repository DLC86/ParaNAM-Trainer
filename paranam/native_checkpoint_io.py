"""Temporary ndarray views over PNAM-Engine's native checkpoint archive ABI.

The C++ library handles ZIP/NPY serialization, bounds and CRC. Python only
marshals typed buffers and retains the current atomic replace policy. No
np.load/np.savez or pickle is used by this adapter.
"""
from collections.abc import Mapping
import ctypes
import os
from pathlib import Path
import tempfile
import time

import numpy as np


class CheckpointEntry(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p), ("dtype", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_uint64)), ("ndim", ctypes.c_size_t),
        ("fortran_order", ctypes.c_int), ("data", ctypes.c_void_p),
        ("data_bytes", ctypes.c_size_t),
    ]


def require_checkpoint_library(library=None):
    if library is None:
        from .gpugrad_model import _library as engine
        library = engine()
    library.require(("pnam_checkpoint_write_v1", "pnam_checkpoint_open_v1",
                     "pnam_checkpoint_close_v1", "pnam_checkpoint_count_v1",
                     "pnam_checkpoint_info_v1", "pnam_checkpoint_read_v1"),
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


def write_checkpoint(path, state, *, library=None):
    """Write all fields through C++ and atomically replace the old archive."""
    library = require_checkpoint_library(library)
    path = Path(path)
    entries = (CheckpointEntry * len(state))()
    owners = []
    for i, (name, value) in enumerate(state.items()):
        arr = np.asarray(value)
        if arr.dtype.hasobject or arr.dtype.fields or arr.dtype.subdtype:
            raise ValueError("Object/structured checkpoint tensors are unsupported")
        if not (arr.flags.c_contiguous or arr.flags.f_contiguous):
            arr = np.ascontiguousarray(arr)
        # Keep names, array and shape alive across the C call, including scalars.
        name = name.encode("ascii")
        dtype = arr.dtype.str.encode("ascii")
        shape = (ctypes.c_uint64 * arr.ndim)(*arr.shape)
        owners.append((name, dtype, shape, arr))
        entries[i] = CheckpointEntry(name, dtype, shape, arr.ndim,
                                     int(arr.flags.f_contiguous and not arr.flags.c_contiguous),
                                     arr.ctypes.data, arr.nbytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        library.check(library.symbols["pnam_checkpoint_write_v1"](
            _utf8(temp), entries, len(entries)), "native checkpoint write")
        for attempt in range(40):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(.025)
    finally:
        temp.unlink(missing_ok=True)
