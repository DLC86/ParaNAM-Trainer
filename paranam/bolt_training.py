"""Run Bolt, an external C++/Vulkan trainer, as an optional training engine.

Bolt is a separate program (https://github.com/IllusionFpv/bolt-trainer, GPL-3.0): the app never links or imports it.
The two only share the files of the job folder: Bolt reads spec.json and fast-cpu-template.json, obeys command.json and
writes progress.json, its checkpoint and member-0/model_parametric.pnam. This worker starts it, copies its output to the
log and publishes the final model with the same metadata as the other engines.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock

CHECKPOINT = "pnam-resume.bin"
UNAVAILABLE = "Bolt was not found. Install it, then add it to PATH or set PARANAM_BOLT to its full path."


def program():
    """The Bolt executable chosen with PARANAM_BOLT, otherwise the one on PATH; None if there is none."""
    chosen = os.environ.get("PARANAM_BOLT")
    if chosen:
        return Path(chosen).resolve() if Path(chosen).is_file() else None
    found = shutil.which("bolt")
    return Path(found).resolve() if found else None


def available():
    return program() is not None


def _stop_with_parent(process):
    """Windows: if this worker is killed, Bolt must not keep training alone. Returns a handle to keep alive."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("working_set", ctypes.c_size_t * 2),
                    ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    handle = kernel.CreateJobObjectW(None, None)
    limits = Extended()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (handle and kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(handle, int(process._handle))):
        print("Bolt: could not tie the program to this worker", flush=True)
    return handle  # closed by Windows when this process ends, however it ends


def _die_with_parent():
    """Linux: the same, asked by the child before it becomes Bolt."""
    import ctypes
    import signal
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _options():
    return dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                preexec_fn=_die_with_parent if sys.platform == "linux" else None)


def unsupported(spec):
    """Settings that Bolt does not know and would silently ignore. Whatever it knows and refuses, `bolt check` reports."""
    loss, options = spec["model"].get("loss", {}), spec["preferences"].get("advanced_training", {})
    rules = (
        (spec.get("static_captures"), "static models"),
        (spec["preferences"].get("mode") == "active_learning", "active learning"),
        (not loss.get("mrstft_weight"), "training without MRSTFT"),
        ((loss.get("mrstft_floor_dbfs") or -300.0) > -300.0, "the MRSTFT soft floor"),
        (loss.get("training_recipe", "a2") != "a2", "the mean of the Full and Lite losses"),
        (options.get("a2_activation", "LeakyReLU") != "LeakyReLU", "this A2 activation"),
        (options.get("deterministic_training"), "deterministic training"),
        (options.get("check_nonfinite_gradients"), "the check for non-finite gradients"),
    )
    return [name for condition, name in rules if condition]


def refuse_unsupported(spec):
    if names := unsupported(spec):
        raise ValueError("Bolt does not support " + ", ".join(names) + ". Change these settings or choose another training device.")


def check(executable, job, project):
    """Everything in this job that Bolt cannot train, as one readable message."""
    result = subprocess.run([str(executable), "check", str(job), "--json"], cwd=project, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", **_options())
    if result.returncode == 0:
        return None
    try:
        problems = [str(p) for p in json.loads(result.stdout).get("problems", [])]
    except (ValueError, AttributeError):
        problems = []
    return "; ".join(problems) or (result.stderr or result.stdout).strip() or f"exit code {result.returncode}"


def run(job):
    from nam.capture.project import atomic_write_json
    from .training import job_progress, requested_total_epochs
    from .workspace import read_json

    job = Path(job).resolve()
    spec = read_json(job / "spec.json")
    project = Path(spec["project"])
    executable = program()
    if executable is None:
        raise RuntimeError(UNAVAILABLE)
    refuse_unsupported(spec)

    def progress_write(**changes):
        progress = job_progress(job)
        progress.update(changes)
        atomic_write_json(job / "progress.json", progress)
        return progress

    (project / "training").mkdir(parents=True, exist_ok=True)
    with FileLock(str(project / "training" / "worker.lock"), timeout=0):
        progress_write(status="running", message="Preparing Bolt training", device="vulkan", device_name="Bolt", eta=None)
        problem = check(executable, job, project)
        if problem:
            raise ValueError(f"Bolt cannot train this job: {problem}")
        epochs = requested_total_epochs(job, spec)
        process = subprocess.Popen([str(executable), "train", str(job), "--epochs", str(epochs)], cwd=project,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", **_options())
        tied = _stop_with_parent(process)  # noqa: F841 - the handle must live as long as the training
        last = ""
        for line in process.stdout:
            print(line, end="", flush=True)
            last = line.strip() or last
        code = process.wait()
        progress = job_progress(job)
        state = progress.get("status")
        if code or state not in ("completed", "paused", "stopped"):
            raise RuntimeError(progress.get("error") or last or f"Bolt ended with code {code}")
        if state != "completed":
            return
        publish(job, spec, progress_write)


def publish(job, spec, progress_write):
    """Export the best model like the native engines do: same name, folder, loudness, gain and provenance."""
    from .export_metadata import finalize_native_export
    from .fast_cpu_training import save
    from .model_names import model_basename
    from .workspace import read_json

    progress_write(status="running", message="Calculating export loudness and gain")
    best = job / "member-0" / "model_parametric.pnam"
    model = read_json(best)
    model["metadata"].setdefault("training", {})["backend"] = "Bolt"
    root = Path(spec.get("models_directory") or Path(spec["project"]) / "models" / job.name)
    target = root / (model_basename(model["metadata"].get("name") or "ParaNAM", "ParaNAM") + best.suffix)
    save(target, finalize_native_export(model, spec, 0))
    progress = read_json(job / "progress.json", {})
    result = dict(completed_at=time.time(), completed_epoch=progress.get("completed_epoch"),
                  best_esr=progress.get("best_esr"), best_train_esr=None, esr_history=progress.get("esr_history", []))
    progress_write(status="completed", completed_at=time.time(), eta=0, message="Bolt training completed",
                   completed_members=[0], member_results={"0": result}, export=str(target),
                   member_exports={"0": str(target)}, exports=[str(target)])
