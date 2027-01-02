"""Zero-copy adapter to PNAM-Engine's frozen training model layout."""
import ctypes as C
import json
import weakref
import numpy as np


class _Owner:
    def __init__(self, library, handle, destroy):
        self.lib, self.handle = library, handle
        try:
            self._cleanup = weakref.finalize(self, destroy, handle)
        except BaseException:
            destroy(handle)
            raise


class NativeModelLayout:
    def __init__(self, library, template):
        names = ("create", "clone", "destroy", "info", "storage", "export")
        f = dict(zip(names, library.require(
            tuple("pnam_training_model_layout_" + n + "_v1" for n in names),
            "native model layout")))
        handle = f["create"](json.dumps(template, allow_nan=False).encode("utf-8"))
        if not handle:
            library.fail("native model layout creation")
        self._bind(library, f, handle)

    def clone(self):
        library, f = self._owner.lib, self._f
        handle = f["clone"](self._owner.handle)
        if not handle:
            library.fail("native model layout clone")
        obj = self.__class__.__new__(self.__class__)
        obj._bind(library, f, handle, self._layout)
        return obj

    def _bind(self, library, f, handle, layout=None):
        self._f = f
        self._owner = _Owner(library, handle, f["destroy"])
        if layout is None:
            data = C.c_char_p()
            library.check(f["info"](handle, C.byref(data)), "native model layout info")
            layout = json.loads(data.value)
        self._layout = layout
        self.maps = [s.get("maps") for s in layout["sides"]]
        self.static, self.film = layout["static"], layout["film"]
        self.ir_taps, self.activation = layout["ir_taps"], layout["activation"]
        self.channels = tuple(s["channels"] for s in layout["sides"])
        self.scales = [s["scale"] for s in layout["sides"]]
        self.bases, self.params, self.anchors, self.trainable = [], [], [], []
        for side, desc in enumerate(layout["sides"]):
            address, count = C.c_void_p(), C.c_size_t()
            library.check(f["storage"](handle, side, C.byref(address), C.byref(count)),
                          "native model layout storage")
            if not address.value or count.value != desc["storage_count"]:
                raise RuntimeError("Invalid native model storage view")
            raw = (C.c_float * count.value).from_address(address.value)
            raw._owner = self._owner
            storage = np.ctypeslib.as_array(raw)
            self.bases.append(storage[:desc["base_count"]])
            self.params.append([storage[t["offset"]:t["offset"]+t["count"]].reshape(t["shape"])
                                for t in desc["params"]])
            self.trainable.append(storage[:desc["trainable_count"]])
            self.anchors.append(storage[desc["trainable_count"]:])

    def export(self):
        data = C.c_char_p()
        self._owner.lib.check(self._f["export"](self._owner.handle, C.byref(data)), "native model export")
        return json.loads(data.value)
