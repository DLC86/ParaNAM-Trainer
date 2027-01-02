"""Temporary JSON transport to PNAM-Engine's training file transactions."""
import ctypes
import json
import os
from .native_training_state import native_selection, uint64


class TrainingFiles:
    def __init__(self, library):
        self.lib = library
        names = ("write", "candidate", "publish", "prune", "late")
        self._f = dict(zip(names, library.require(tuple("pnam_training_file_" + n + "_v1" for n in names),
                                                  "native training files")))

    @staticmethod
    def _path(path):
        return os.fspath(path).encode("utf-8")

    @staticmethod
    def _json(data):
        return json.dumps(data, allow_nan=False).encode("utf-8")

    def _call(self, name, *args):
        self.lib.check(self._f[name](*args), "native training file " + name)

    def save(self, path, data):
        payload = self._json(data)
        self._call("write", self._path(path), payload, len(payload))

    def candidate(self, directory, epoch, data):
        payload = self._json(data)
        self._call("candidate", self._path(directory), uint64(epoch, "candidate epoch"), payload, len(payload))

    def publish(self, directory, destination, frontier, method, alpha, shared):
        full = native_selection(self.lib, frontier["full"], method, alpha)[0]["epoch"]
        lite = full if shared else native_selection(self.lib, frontier["lite"], method, alpha)[0]["epoch"]
        self._call("publish", self._path(directory), self._path(destination), uint64(full, "full epoch"), uint64(lite, "lite epoch"))

    def prune(self, directory, frontier):
        retained = sorted({uint64(item["epoch"], "retained epoch") for entries in frontier.values() for item in entries})
        epochs = (ctypes.c_uint64 * len(retained))(*retained)
        self._call("prune", self._path(directory), epochs, len(epochs))

    def late(self, directory, epoch, side, value):
        self._call("late", self._path(directory), uint64(epoch, "selected epoch"), {"full": 0, "lite": 1}[side], float(value))
