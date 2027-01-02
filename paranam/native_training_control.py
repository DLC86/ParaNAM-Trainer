"""Temporary adapter for native worker request and safe-point coordination."""
import ctypes
import json
import os
import weakref
from .native_training_state import uint64


class ControlDecision(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("action", "drain", "interrupt", "switch_device")]


class TrainingControl:
    def __init__(self, library, job, static_members=False, *, recovery_reader=None):
        self.lib = library
        self.job = job
        self.static_members = static_members
        self.recovery_reader = recovery_reader
        names = ("create", "destroy", "decide", "epoch_target", "export_request", "export_result")
        self._f = dict(zip(names, library.require(tuple("pnam_training_control_" + n + "_v1" for n in names),
                                                  "native training control")))
        self.handle = self._f["create"](os.fspath(job).encode("utf-8"), int(static_members))
        if not self.handle:
            library.fail("native training control allocation")
        try:
            self._cleanup = weakref.finalize(self, self._f["destroy"], self.handle)
        except BaseException:
            self._f["destroy"](self.handle)
            raise

    def _call(self, name, *args):
        self.lib.check(self._f[name](self.handle, *args), "native training control " + name)

    def decide(self, member, stage, *, session=None, limit=0):
        if session is not None and session.lib is not self.lib:
            raise ValueError("Training control and session must use the same native library")
        command = holds = None
        if self.static_members and self.recovery_reader is not None and stage != "between":
            # Keep the existing recovery-aware workspace reader until job I/O
            # is migrated. The engine still owns global/member precedence and
            # the safe-point decision. Avoid opening an unused hold document.
            document = self.recovery_reader(self.job / "command.json", {})
            command = json.dumps(document, allow_nan=False).encode("utf-8")
            if not document.get("action"):
                holds = json.dumps(self.recovery_reader(self.job / "member-control.json", {}), allow_nan=False).encode("utf-8")
        decision = ControlDecision()
        self._call("decide", None if session is None else session.handle, uint64(member, "member"),
                   {"foreground": 0, "batch": 1, "boundary": 2, "between": 3}[stage],
                   uint64(limit, "epoch limit"), command, holds, ctypes.byref(decision))
        return decision

    def epoch_target(self, fallback):
        target = ctypes.c_uint64()
        self._call("epoch_target", uint64(fallback, "fallback epoch target"), ctypes.byref(target))
        return target.value

    def export_request(self):
        path = ctypes.c_char_p()
        self._call("export_request", ctypes.byref(path))
        return path.value.decode("utf-8") if path.value is not None else None

    def export_result(self, ok, error=None):
        self._call("export_result", int(ok), None if error is None else str(error).encode("utf-8"))
