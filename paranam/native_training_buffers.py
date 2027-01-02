"""Zero-copy transport for PNAM-Engine's per-member optimizer arena."""
import ctypes as C
import weakref
import numpy as np
from .native_training_state import uint64


class _Owner:
    """Retained by every exported view, including slices used by native Adam."""
    def __init__(self, library, params, handle, destroy):
        self.lib, self.params, self.handle = library, params, handle
        try:
            self._cleanup = weakref.finalize(self, destroy, handle)
        except BaseException:
            destroy(handle)
            raise


class NativeTrainingBuffers:
    def __init__(self, library, params, mode, epochs, step_ema=False):
        self.lib = library
        self.mode = mode
        self.step_ema = bool(step_ema and mode == "ema")
        params = tuple(params)
        if not params or any(p.dtype != np.float32 or not p.flags.c_contiguous
                             or not p.flags.writeable or not p.size for p in params):
            raise ValueError("Invalid live training parameter layout")
        names = ("create", "destroy", "slot", "info", "restore", "initialize_step", "update")
        self._f = dict(zip(names, library.require(
            tuple("pnam_training_buffers_" + n + "_v1" for n in names), "native training buffers")))
        pointers = (C.c_void_p * len(params))(*(p.ctypes.data for p in params))
        sizes = (C.c_size_t * len(params))(*(p.size for p in params))
        handle = self._f["create"](pointers, sizes, len(params), {"off": 0, "ema": 1, "swa": 2}[mode],
                                    uint64(epochs, "averaging epochs"), int(self.step_ema))
        if not handle:
            library.fail("native training buffer allocation")
        self._owner = _Owner(library, params, handle, self._f["destroy"])
        clock, self.start, _ = self._info()
        self.counter = self._view(clock, C.c_size_t, 1)
        self.moments = [(self._slot(i, 0), self._slot(i, 1)) for i in range(len(params))]
        self._weights = []

    def _call(self, name, *args):
        self.lib.check(self._f[name](self._owner.handle, *args), "native training buffer " + name)

    def _view(self, address, dtype, size):
        if not address:
            raise RuntimeError("Missing native training buffer address")
        raw = (dtype * size).from_address(address)
        raw._owner = self._owner
        return np.ctypeslib.as_array(raw)

    def _slot(self, index, kind):
        ptr = C.c_void_p()
        self._call("slot", index, kind, C.byref(ptr))
        p = self._owner.params[index]
        return self._view(ptr.value, C.c_float, p.size).reshape(p.shape)

    def _info(self):
        clock, start, initialized = C.c_void_p(), C.c_uint64(), C.c_int()
        self._call("info", C.byref(clock), C.byref(start), C.byref(initialized))
        return clock.value, start.value, bool(initialized.value)

    @property
    def count(self):
        return int(self.counter[0])

    @property
    def weights(self):
        if not self._weights and self._info()[2]:
            self._weights = [self._slot(i, 2) for i in range(len(self._owner.params))]
        return self._weights

    def _check_params(self, params):
        if len(params) != len(self._owner.params) or any(
                p.ctypes.data != old.ctypes.data or p.shape != old.shape
                for p, old in zip(params, self._owner.params)):
            raise ValueError("Training parameter layout changed after native binding")

    def initialize_step(self, params):
        self._check_params(params)
        self._call("initialize_step")

    def restore_count(self, count, limit):
        self._call("restore", uint64(count, "averaging clock"), uint64(limit, "averaging clock limit"))

    def update(self, epoch, params):
        self._check_params(params)
        self._call("update", uint64(epoch, "averaging epoch"))
