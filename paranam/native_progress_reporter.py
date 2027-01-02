"""Temporary transport for PNAM-Engine's native progress/heartbeat owner."""
from collections.abc import Mapping
import ctypes
import json
from pathlib import Path
import time
import weakref


class _ProgressData(Mapping):
    def __init__(self, reporter):
        self._reporter = reporter

    def __getitem__(self, key):
        data = self._reporter._get(key)
        if data is None:
            raise KeyError(key)
        return json.loads(data)

    def __iter__(self):
        return iter(json.loads(self._reporter._get(None)))

    def __len__(self):
        return len(json.loads(self._reporter._get(None)))


class NativeProgressReporter:
    def __init__(self, library, job, reader, warn):
        self.lib = library
        self.warn = warn
        path = Path(job) / "progress.json"
        # Always invoke recovery, even when the file is absent.
        try:
            initial = dict(reader(path) or {})
        except FileNotFoundError:
            initial = {}
        # The old reporter accepts numeric strings and null from legacy jobs.
        if "elapsed" in initial:
            initial["elapsed"] = float(initial["elapsed"] or 0)
        names = ("create", "destroy", "start", "update", "get", "warning", "stop")
        self._f = dict(zip(names, library.require(
            tuple("pnam_training_progress_" + n + "_v1" for n in names),
            "native progress reporter")))
        self.handle = self._f["create"](str(path).encode("utf-8"), self._json(initial), time.monotonic())
        if not self.handle:
            library.fail("native progress allocation")
        try:
            self._cleanup = weakref.finalize(self, self._f["destroy"], self.handle)
        except BaseException:
            self._f["destroy"](self.handle)
            raise

    @property
    def data(self):
        return _ProgressData(self)

    @staticmethod
    def _json(data):
        return json.dumps(data, allow_nan=False).encode("utf-8")

    def _call(self, name, *args):
        self.lib.check(self._f[name](self.handle, *args), "native progress " + name)

    def _get(self, key):
        out = ctypes.c_char_p()
        self._call("get", None if key is None else key.encode("utf-8"), ctypes.byref(out))
        return out.value

    def _warn(self):
        out = ctypes.c_char_p()
        self._call("warning", ctypes.byref(out))
        if out.value is not None:
            self.warn(out.value.decode("utf-8", errors="replace"))

    def write(self, **changes):
        self._call("update", self._json(changes))
        self._warn()

    def __enter__(self):
        self._call("start")
        try:
            self._warn()
        except BaseException:
            self._call("stop", 0)
            raise
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self._call("stop", 1)
            self._warn()
        else:
            # Never mask the training exception.
            try:
                self._call("stop", 0)
            except Exception:
                pass
        return False
